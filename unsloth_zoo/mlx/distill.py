# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Knowledge distillation (GKD) for the MLX trainer: a frozen teacher scores the student's batch, or with gkd_lmbda the
student's own completions, and the student trains on TRL's generalized JSD."""

# Bound at import: a deferred `import mlx.core` would resolve to the tests/mlx_simulation stub once that has replaced sys.modules["mlx.core"].
import functools
import os
import re
from collections.abc import Mapping
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .utils import (
    _RAW_INPUT_IDS_FOR_LABELS,
    _mask_image_tokens,
    _mask_prompt_tokens,
    _model_logits,
    _normalize_cce_label_dtype,
)

__all__ = [
    "generalized_jsd_loss",
    "assert_tokenizers_compatible",
    "estimate_distillation_peak_bytes",
    "largest_tokens_that_fit",
    "preflight_memory",
    "validate_gkd_config",
    "TOKENIZER_PROBES",
    "DEFAULT_CHUNK_SIZE",
    "NAIVE_ACTIVATION_MULTIPLIER",
    "CHUNKED_ACTIVATION_MULTIPLIER",
    "MEMORY_SAFETY_FRACTION",
]

DEFAULT_CHUNK_SIZE = 128

# Peak fp32 batch*seq*vocab buffer fitted on Qwen2.5-0.5B <- 3B; oversized steps wedge the GPU.
NAIVE_ACTIVATION_MULTIPLIER = 16.0
CHUNKED_ACTIVATION_MULTIPLIER = 13.0
MEMORY_SAFETY_FRACTION = 0.85

TOKENIZER_PROBES = (
    "The capital of France is Paris.",
    "user\nhi\nassistant\n",
    "def f(x):\n    return x**2  # comment",
    "emoji and accents: cafe, naive, jalapeno",
    "1234567890 !@#$%^&*()",
)


def _kl_divergence_log_target(input_log_probs, target_log_probs):
    """Elementwise ``F.kl_div(input, target, log_target=True)``."""
    return mx.exp(target_log_probs) * (target_log_probs - input_log_probs)


def _jsd_per_position(student_logits, teacher_logits, beta, temperature):
    # Kept in float32: the mixture is a logaddexp of two near-equal terms that the outer combination then subtracts, which bf16 cannot resolve.
    student_log_probs = nn.log_softmax(student_logits.astype(mx.float32) / temperature, axis=-1)
    teacher_log_probs = nn.log_softmax(teacher_logits.astype(mx.float32) / temperature, axis=-1)
    return _log_prob_divergence(student_log_probs, teacher_log_probs, beta)


def _log_prob_divergence(student_log_probs, teacher_log_probs, beta):
    if beta == 0.0:
        per_token = _kl_divergence_log_target(student_log_probs, teacher_log_probs)
    elif beta == 1.0:
        per_token = _kl_divergence_log_target(teacher_log_probs, student_log_probs)
    else:
        beta_array = mx.array(beta, dtype=mx.float32)
        mixture_log_probs = mx.logaddexp(
            student_log_probs + mx.log(1 - beta_array),
            teacher_log_probs + mx.log(beta_array),
        )
        per_token = (
            beta * _kl_divergence_log_target(mixture_log_probs, teacher_log_probs)
            + (1 - beta) * _kl_divergence_log_target(mixture_log_probs, student_log_probs)
        )
    return per_token.sum(axis=-1)


@functools.lru_cache(maxsize = None)
def _jsd_chunk_kernel(beta, temperature, candidate_k = None, entropy = False):
    @mx.compile
    def chunk_value_and_grad(student_logits, teacher_logits, weights):
        full = student_logits
        if candidate_k:
            # Both distributions renormalized over the teacher's top-K ids, from the gathered logits themselves.
            ids = mx.argpartition(-teacher_logits, kth = candidate_k - 1, axis = -1)[..., :candidate_k]
            student_logits = mx.take_along_axis(student_logits, ids, axis = -1)
            teacher_logits = mx.take_along_axis(teacher_logits, ids, axis = -1)
        student_log_probs = nn.log_softmax(student_logits.astype(mx.float32) / temperature, axis=-1)
        teacher_log_probs = nn.log_softmax(teacher_logits.astype(mx.float32) / temperature, axis=-1)
        p = mx.exp(student_log_probs)
        if beta == 0.0:
            q = mx.exp(teacher_log_probs)
            per_token = q * (teacher_log_probs - student_log_probs)
            grad = p - q
        elif beta == 1.0:
            r = student_log_probs - teacher_log_probs
            per_token = p * r
            grad = p * (r - (p * r).sum(axis=-1, keepdims=True))
        else:
            beta_array = mx.array(beta, dtype=mx.float32)
            mixture_log_probs = mx.logaddexp(
                student_log_probs + mx.log(1 - beta_array),
                teacher_log_probs + mx.log(beta_array),
            )
            per_token = (
                beta * _kl_divergence_log_target(mixture_log_probs, teacher_log_probs)
                + (1 - beta) * _kl_divergence_log_target(mixture_log_probs, student_log_probs)
            )
            r = student_log_probs - mixture_log_probs
            grad = (1 - beta) * p * (r - (p * r).sum(axis=-1, keepdims=True))
        value = (per_token.sum(axis=-1) * weights).sum()
        # The tempered student's entropy over the full vocabulary, summed over weighted positions (TRL's metric).
        entropy_sum = mx.zeros(())
        if entropy:
            full_log_probs = nn.log_softmax(full.astype(mx.float32) / temperature, axis=-1) if candidate_k else student_log_probs
            entropy_sum = (-(mx.exp(full_log_probs) * full_log_probs).sum(axis=-1) * (weights > 0)).sum()
        # Most entries times weights / temperature are below float16's smallest step (6e-8), so there _scale_grad applies
        # both in the vjp, together with the loss scale that lifts them.
        if full.dtype != mx.float16:
            grad = grad * (weights.astype(mx.float32) / temperature)[..., None]
        grad = grad.astype(full.dtype)
        if candidate_k:
            grad = mx.put_along_axis(mx.zeros_like(full), ids, grad, axis = -1)
        return value, grad, entropy_sum

    return chunk_value_and_grad


def _scale_grad(grad, cotangent, weights, temperature):
    if grad.dtype != mx.float16:
        return grad * cotangent
    return (grad.astype(mx.float32) * (weights * cotangent / temperature)[..., None]).astype(mx.float16)


def _spans(chunk_size, sequence_length):
    step = chunk_size if _is_chunked(chunk_size, sequence_length) else sequence_length
    return [(start, min(start + step, sequence_length)) for start in range(0, sequence_length, step)]


@functools.lru_cache(maxsize = None)
def _chunked_jsd_sum(beta, temperature, chunk_size, candidate_k = None, entropy = False):
    """Analytic gradient: autodiff would keep every chunk's log-probs alive."""
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k, entropy)

    @mx.custom_function
    def forward(student_logits, teacher_logits, weights):
        # (loss, d loss / d student_logits as _scale_grad takes it, the student's entropy sum); the gradient stays lazy
        # unless backward asks.
        total, spread, grads = mx.zeros((), dtype=mx.float32), mx.zeros((), dtype=mx.float32), []
        for start, end in _spans(chunk_size, student_logits.shape[1]):
            chunk = student_logits[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                chunk = mx.depends(chunk, [total, grads[-1]])
            value, grad, part = chunk_value_and_grad(chunk, teacher_logits[:, start:end], weights[:, start:end])
            total, spread = total + value, spread + part
            grads.append(grad)
        return total, (grads[0] if len(grads) == 1 else mx.concatenate(grads, axis=1)), spread

    @forward.vjp
    def backward(primals, cotangents, outputs):
        student_logits, teacher_logits, weights = primals
        return (
            _scale_grad(outputs[1], cotangents[0], weights, temperature).astype(student_logits.dtype),
            mx.zeros_like(teacher_logits),
            mx.zeros_like(weights),
        )

    return forward


HIDDEN_HEAD_ENV = "UNSLOTH_MLX_GKD_HIDDEN_HEAD"


class _HeadSpec(NamedTuple):
    path: str
    scale: object
    softcap: float
    quantization: tuple
    trainable: bool
    kept: object


def _gkd_head_spec(model):
    if os.environ.get(HIDDEN_HEAD_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    from . import utils

    try:
        if utils._get_text_backbone(model) is None and not utils._has_direct_hidden_stack(model):
            return None
        if utils._is_vlm_model(model) and not hasattr(model, "get_input_embeddings"):
            return None
        desc = utils.describe_output_head(model)
        if utils._cce_head_ineligibility(desc) is not None:
            return None
        scale, problem = utils._detect_head_transform(model, desc.status)
        softcap, softcap_problem = utils._detect_logit_softcap(model)
        if problem is not None or softcap_problem is not None:
            return None
        quantization = ()
        if desc.quantized:
            # Quantized heads take no gradient (as in the CCE scorer), so they must be frozen.
            if desc.module.trainable_parameters():
                return None
            quantization = tuple(sorted(dict(
                group_size = getattr(desc.module, "group_size", 64),
                bits = getattr(desc.module, "bits", 4),
                mode = getattr(desc.module, "mode", "affine"),
            ).items()))
        return _HeadSpec(
            path = desc.path,
            scale = None if scale is None else float(scale),
            softcap = float(softcap or 0.0),
            quantization = quantization,
            trainable = (not desc.quantized) and bool(utils._is_lm_head_trainable(model)),
            kept = getattr(model, "_unsloth_logit_width", None) or utils._kept_head_rows(model, desc.module.weight.shape[0]),
        )
    except Exception:  # noqa: BLE001 - an unexpected layout keeps the logits route
        return None


def _full_width(values, inputs):
    if values.shape[1] != inputs["input_ids"].shape[1]:
        raise NotImplementedError("Unsloth: this vision model expands its image tokens inside its forward, which moves the "
                                  "completion. It is not supported for distillation on image prompts.")
    return values


def forward_logits(model, inputs):
    """``model``'s logits for token ids or a collated vision batch."""
    from . import utils

    if isinstance(inputs, Mapping):
        logits = _full_width(utils._vlm_forward_logits(model, inputs), inputs)
    elif utils._is_vlm_model(model):
        logits = utils._vlm_forward_logits(model, {"input_ids": inputs})
    else:
        logits = _model_logits(model(inputs))
    width = getattr(model, "_unsloth_logit_width", None)  # a teacher's, cut to the student's
    return logits if width is None else logits[..., :width]


def _head_inputs(model, spec, inputs):
    from . import utils

    if isinstance(inputs, Mapping):
        hidden = _full_width(utils._vlm_hidden_states(model, inputs), inputs)
    else:
        hidden = utils._forward_text_hidden_states(model, inputs)
    head = utils._resolve_module_path(model, spec.path)
    shape = hidden.shape
    hidden = utils._rotate_head_input(head, hidden.reshape((-1, shape[-1]))).reshape(shape)
    if spec.scale is not None:
        hidden = hidden * spec.scale
    weight = head.weight if spec.trainable else mx.stop_gradient(head.weight)
    if not spec.quantization:
        return hidden, utils._head_rows(spec.kept, weight)
    scales, biases = head.scales, head.get("biases")
    if biases is None and dict(spec.quantization)["mode"] == "affine":
        biases = mx.zeros_like(scales)
    arrays = utils._head_rows(spec.kept, weight, scales, biases)
    return hidden, tuple(a for a in arrays if a is not None)


def _project(rows, head, spec):
    if spec.quantization:
        weight, scales, *biases = head
        z = mx.quantized_matmul(rows, weight, scales, biases[0] if biases else None,
                                transpose = True, **dict(spec.quantization))
    else:
        z = rows @ head[0].T
    if not spec.softcap:
        return z, None
    t = mx.tanh(z / spec.softcap)
    return t * spec.softcap, t


def _project_back(grad, head, spec):
    if spec.quantization:
        weight, scales, *biases = head
        return mx.quantized_matmul(grad, weight, scales, biases[0] if biases else None,
                                   transpose = False, **dict(spec.quantization))
    return grad @ head[0]


@functools.lru_cache(maxsize = None)
def _hidden_chunked_jsd_sum(beta, temperature, chunk_size, student, teacher, candidate_k = None, entropy = False):
    chunk_value_and_grad = _jsd_chunk_kernel(beta, temperature, candidate_k, entropy)

    @mx.custom_function
    def forward(student_hidden, teacher_hidden, weights, student_head, teacher_head):
        total, spread, grads, weight_grad = mx.zeros((), dtype = mx.float32), mx.zeros((), dtype = mx.float32), [], None
        for start, end in _spans(chunk_size, student_hidden.shape[1]):
            rows = student_hidden[:, start:end]
            if grads:
                # Serialise: independent chunks would otherwise all be live at once.
                rows = mx.depends(rows, [total, grads[-1]] + ([weight_grad] if weight_grad is not None else []))
            student_logits, cap = _project(rows, student_head, student)
            teacher_logits, _ = _project(teacher_hidden[:, start:end], teacher_head, teacher)
            value, grad, part = chunk_value_and_grad(student_logits, teacher_logits, weights[:, start:end])
            spread = spread + part
            if cap is not None:
                grad = (grad.astype(mx.float32) * (1 - mx.square(cap.astype(mx.float32)))).astype(grad.dtype)
            grads.append(_project_back(grad, student_head, student))
            if student.trainable:
                if grad.dtype == mx.float16:
                    grad = grad.astype(mx.float32) * (weights[:, start:end] / temperature)[..., None]
                    rows = rows.astype(mx.float32)
                part = (grad.reshape((-1, grad.shape[-1])).T @ rows.reshape((-1, rows.shape[-1]))).astype(mx.float32)
                weight_grad = part if weight_grad is None else weight_grad + part
            total = total + value
        hidden_grad = grads[0] if len(grads) == 1 else mx.concatenate(grads, axis = 1)
        return total, hidden_grad, (mx.zeros((), dtype = mx.float32) if weight_grad is None else weight_grad), spread

    @forward.vjp
    def backward(primals, cotangents, outputs):
        student_hidden, teacher_hidden, weights, student_head, teacher_head = primals
        head_grads = [mx.zeros_like(a) for a in student_head]
        if student.trainable:
            head_grads[0] = (outputs[2] * cotangents[0]).astype(student_head[0].dtype)
        return (
            _scale_grad(outputs[1], cotangents[0], weights, temperature).astype(student_hidden.dtype),
            mx.zeros_like(teacher_hidden),
            mx.zeros_like(weights),
            tuple(head_grads),
            tuple(mx.zeros_like(a) for a in teacher_head),
        )

    return forward


def score_rows(model, spec, inputs):
    """(flattened rows, head arrays) ``row_scores`` turns into logits: head inputs, or the logits when spec is None."""
    rows, head = (forward_logits(model, inputs), ()) if spec is None else _head_inputs(model, spec, inputs)
    return rows.reshape(-1, rows.shape[-1]), head


def row_scores(rows, head, spec):
    return (rows if spec is None else _project(rows, head, spec)[0]).astype(mx.float32)


def scored_in_chunks(student, spec, chunks, score):
    """``score(logits, *rest)`` for each (positions, *rest) of ``chunks`` at those rows of ``student``, concatenated.
    One chunk's logits are alive at a time: the backward pass scores each chunk again."""
    trainable, sizes = spec is not None and spec.trainable, []

    @mx.custom_function
    def forward(rows, head):
        parts = []
        for positions, *rest in chunks:
            part = mx.depends(rows[positions], parts[-1]) if parts else rows[positions]
            parts.append(score(row_scores(part, head, spec), *rest))
        sizes[:] = [part.shape[0] for part in parts]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts)

    @forward.vjp
    def backward(primals, cotangent, _outputs):
        rows, head = primals
        grads, start = [mx.zeros(rows.shape), *(mx.zeros(a.shape) for a in head if trainable)], 0
        for (positions, *rest), size in zip(chunks, sizes):
            inputs = [rows[positions], *(head if trainable else ())]
            inputs[0] = mx.depends(inputs[0], grads)
            _, found = mx.vjp(
                lambda part, *weights, rest = rest: score(row_scores(part, weights or head, spec), *rest),
                inputs, [cotangent[start:start + size]])
            grads = [grads[0].at[positions].add(found[0]), *(a + b for a, b in zip(grads[1:], found[1:]))]
            start += size
        return grads[0].astype(rows.dtype), tuple(
            grads[1 + i].astype(a.dtype) if trainable else mx.zeros_like(a) for i, a in enumerate(head))

    return forward(*student)


def token_log_probs(temperature = 1.0):
    """A ``scored_in_chunks`` score: the log-prob of one token per row."""
    def score(logits, tokens):
        logits = logits / temperature
        return mx.take_along_axis(logits, tokens[:, None], axis = -1)[:, 0] - mx.logsumexp(logits, axis = -1)

    return score


def chunks_of(positions, *aligned, chunk_size = DEFAULT_CHUNK_SIZE):
    """Host arrays of flattened positions and values aligned with them, cut into ``scored_in_chunks`` chunks."""
    step = chunk_size or max(len(positions), 1)
    return [tuple(mx.array(a[start:start + step]) for a in (positions, *aligned)) for start in range(0, len(positions), step)]


def generalized_jsd_loss(
    student_logits,
    teacher_logits,
    labels = None,
    beta = 0.5,
    temperature = 1.0,
    chunk_size = DEFAULT_CHUNK_SIZE,
    candidate_k = None,
):
    """MLX port of TRL's GKDTrainer.generalized_jsd_loss: beta 0 is forward KL, 1 reverse KL; mean over non -100
    positions (TRL's labels=None batchmean divides by batch size); chunk_size positions at a time (0 is unchunked);
    teacher logits are constants; candidate_k K compares both distributions renormalized over each position's
    teacher top-K ids."""
    if labels is None:
        mask = mx.ones(student_logits.shape[:2])
    else:
        mask = (labels != -100)
    weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
    loss_sum = _chunked_jsd_sum(float(beta), float(temperature), int(chunk_size or 0), _candidate_k(candidate_k))
    return loss_sum(student_logits, teacher_logits, weights)[0]


def _candidate_k(candidate_k, vocab_size = None):
    if candidate_k is None:
        return None
    if isinstance(candidate_k, bool) or not float(candidate_k).is_integer() or int(candidate_k) < 1:
        raise ValueError(f"Unsloth: gkd_candidate_k must be a positive integer or None, got {candidate_k!r}.")
    count = int(candidate_k)
    return count if vocab_size is None else min(count, vocab_size)


def _is_chunked(chunk_size, sequence_length):
    return chunk_size is not None and 0 < chunk_size < sequence_length


SKIP_TOKENIZER_CHECK = "UNSLOTH_DISTILLATION_SKIP_TOKENIZER_CHECK"


def assert_tokenizers_compatible(student_tokenizer, teacher_tokenizer,
                                 student_vocab_size = None, teacher_vocab_size = None):
    """Raise unless logit widths and token ids match, as CUDA Unsloth checks; other differences warn. The skip env keeps widths."""
    import warnings

    if (student_vocab_size is not None and teacher_vocab_size is not None
            and student_vocab_size != teacher_vocab_size):
        raise ValueError(
            "Unsloth: GKD needs the teacher and student to share a tokenizer, but "
            f"their logit widths differ (student {student_vocab_size}, teacher "
            f"{teacher_vocab_size}). Cross-family distillation would need token "
            "remapping, which is not implemented. Pick a teacher from the "
            "student's family (e.g. Qwen2.5-3B for a Qwen2.5/Qwen3 student)."
        )
    if os.environ.get(SKIP_TOKENIZER_CHECK, "0").strip().lower() in ("1", "true", "yes", "on"):
        return True
    if student_tokenizer is None or teacher_tokenizer is None:
        warnings.warn(
            "Unsloth: GKD could not compare the student and teacher tokenizers "
            "(no tokenizer given); only the logit widths were checked. Token ids "
            "must mean the same thing to both models.",
            UserWarning,
            stacklevel = 2,
        )
        return True

    compared = _assert_vocab_mappings_match(student_tokenizer, teacher_tokenizer)
    notes = list(compared or ())
    for role in ("bos", "eos", "pad"):
        student_id = getattr(student_tokenizer, f"{role}_token_id", None)
        teacher_id = getattr(teacher_tokenizer, f"{role}_token_id", None)
        if student_id is not None and teacher_id is not None and student_id != teacher_id:
            notes.append(f"{role}_token_id student {student_id} vs teacher {teacher_id}")
    for probe in TOKENIZER_PROBES:
        if list(student_tokenizer.encode(probe)) != list(teacher_tokenizer.encode(probe)):
            if compared is None:
                raise ValueError(
                    f"Unsloth: GKD needs the teacher and student to share a tokenizer, but {probe!r} encodes differently. "
                    f"Set {SKIP_TOKENIZER_CHECK}=1 to skip this check.")
            notes.append(f"{probe!r} encodes differently")
            break
    if notes:
        warnings.warn(
            "Unsloth: the distillation teacher's tokenizer shares the student's vocabulary but differs in "
            f"{'; '.join(notes)}. Each token id still means the same token to both models.",
            UserWarning,
            stacklevel = 2,
        )
    return True


def _assert_vocab_mappings_match(student_tokenizer, teacher_tokenizer):
    """Every token but a student-only pad must map to the same id (Qwen3's <think> vs a Qwen2.5 teacher moves targets);
    returns notes on added-token registrations that differ, None when a vocabulary cannot be read."""
    try:
        student_vocab = student_tokenizer.get_vocab()
        teacher_vocab = teacher_tokenizer.get_vocab()
    except Exception:  # noqa: BLE001 - a tokenizer without a vocabulary: only its encodings can be compared
        return None
    pad = getattr(student_tokenizer, "pad_token", None)
    ignore = {pad} if isinstance(pad, str) and pad not in teacher_vocab else set()
    differing = sorted(
        token for token in (student_vocab.keys() | teacher_vocab.keys()) - ignore
        if student_vocab.get(token) != teacher_vocab.get(token)
    )
    if differing:
        raise ValueError(
            "Unsloth: GKD needs the teacher and student to share a tokenizer, but "
            f"{len(differing)} tokens map to different ids (e.g. {differing[:5]!r}). "
            "The divergence compares every vocabulary column, so the student "
            f"would be trained toward the teacher's probability for other tokens. Set {SKIP_TOKENIZER_CHECK}=1 to skip "
            "this check."
        )
    added = [getattr(tokenizer, "added_tokens_decoder", None) for tokenizer in (student_tokenizer, teacher_tokenizer)]
    added = [found if isinstance(found, dict) else {} for found in added]  # a method on Mistral's tokenizers
    shown = lambda token: getattr(token, "content", token)  # noqa: E731
    differ = sorted(i for i in added[0].keys() | added[1].keys()
                    if shown(added[0].get(i)) != shown(added[1].get(i)) and shown(added[0].get(i)) not in ignore)
    return [f"added tokens at ids {differ[:5]}"] if differ else []


def _backend(tokenizer):
    return getattr(tokenizer, "backend_tokenizer", None)


def backend_encoded(tokenizer, text):
    """The fast tokenizer's whole encoding: it keeps the truncation and padding of its last ``tokenizer(...)`` call."""
    backend = _backend(tokenizer)
    backend.no_truncation()
    backend.no_padding()
    return backend.encode(text, add_special_tokens = False)


def _byte_level(backend):
    return "ByteLevel" in repr(backend.pre_tokenizer) or "ByteLevel" in repr(backend.decoder)


def supports_byte_offsets(tokenizer):
    """TRL's rule: ByteLevel BPE, or byte-fallback BPE whose decoder keeps the leading space (not ``Strip``)."""
    backend = _backend(tokenizer)
    if backend is None:
        return False
    if _byte_level(backend):
        return True
    model = backend.model
    return type(model).__name__ == "BPE" and bool(getattr(model, "byte_fallback", False)) \
        and "Strip" not in repr(backend.decoder)


def _piece_bytes(piece, byte_level):
    if piece is None:  # an id the model has beyond its tokenizer, which decodes to nothing
        return 0
    if byte_level:
        return len(piece)
    if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
        return 1
    return len(piece.replace("\u2581", " ").encode("utf-8"))


@functools.lru_cache(maxsize = 1)
def _byte_level_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def _normalize_byte_offsets(offsets, tokens, text_bytes, byte_level):
    # Port of TRL's normalization: split spans several pieces share, then trim a byte-level piece's leading space.
    offsets, i = list(offsets), 0
    while i < len(offsets):
        j = i + 1
        while j < len(offsets) and offsets[j] == offsets[i]:
            j += 1
        if j - i > 1:
            start, end = offsets[i]
            lengths = [_piece_bytes(t, byte_level) for t in tokens[i:j]]
            if sum(lengths) == end - start:
                for k, length in enumerate(lengths, start = i):
                    offsets[k] = (start, start + length)
                    start += length
        i = j
    decoder, out, cursor = _byte_level_decoder(), [], 0
    for idx, (start, end) in enumerate(offsets):
        if start == end:
            out.append((cursor, cursor))
            continue
        piece_len = None
        if byte_level and all(ch in decoder for ch in tokens[idx]):
            piece = [decoder[ch] for ch in tokens[idx]]
            if piece and piece[0] == ord(" ") and text_bytes[start:start + 1] != b" ":
                piece = piece[1:]
            piece_len = len(piece)
        following = offsets[idx + 1][0] if idx + 1 < len(offsets) else None
        if piece_len is not None and (start < cursor or (following is not None and following < end)
                                      or piece_len == end - start):
            if max(start, cursor) + piece_len <= end:
                start = max(start, cursor)
                end = start + piece_len
        if start < cursor or end < start:
            raise ValueError("Unsloth: the tokenizer produced overlapping byte offsets that could not be normalized.")
        out.append((start, end))
        cursor = end
    return out


def encode_with_byte_offsets(tokenizer, text):
    """``(ids, byte offsets)`` of ``text`` without special tokens, as TRL derives them from the fast tokenizer."""
    enc = backend_encoded(tokenizer, text)
    table = [0]
    for ch in text:
        table.append(table[-1] + len(ch.encode("utf-8")))
    offsets = [(table[start], table[end]) for start, end in enc.offsets]
    return enc.ids, _normalize_byte_offsets(offsets, enc.tokens, text.encode("utf-8"), _byte_level(_backend(tokenizer)))


def chatml_row(tokenizer, messages, max_length = None, prompt_text = None):
    """TRL's DataCollatorForChatML on one messages row: ``(ids, prompt length)``. The prompt ends at the first token
    starting at or past ``messages[:-1]`` rendered with the generation prompt (its token count without byte offsets);
    rows over ``max_length`` keep their last tokens."""
    if prompt_text is None:
        prompt_text = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt = True, tokenize = False)
    text = tokenizer.apply_chat_template(messages, add_generation_prompt = False, tokenize = False)
    if supports_byte_offsets(tokenizer):
        ids, offsets = encode_with_byte_offsets(tokenizer, text)
        bound = len(prompt_text.encode("utf-8"))
        cut = next((i for i, (start, _) in enumerate(offsets) if start >= bound), len(ids))
    else:
        ids = list(tokenizer.encode(text, add_special_tokens = False))
        cut = len(tokenizer.encode(prompt_text, add_special_tokens = False))
    if max_length is not None and len(ids) > max_length:
        cut, ids = max(0, cut - (len(ids) - max_length)), ids[-max_length:]
    return [int(t) for t in ids], cut


def estimate_distillation_peak_bytes(batch_size, sequence_length, vocab_size,
                                     resident_bytes, chunked = True,
                                     bytes_per_element = 4):
    logit_buffer = batch_size * sequence_length * vocab_size * bytes_per_element
    multiplier = CHUNKED_ACTIVATION_MULTIPLIER if chunked else NAIVE_ACTIVATION_MULTIPLIER
    return int(resident_bytes + multiplier * logit_buffer)


def largest_tokens_that_fit(vocab_size, resident_bytes, budget_bytes,
                            chunked = True, bytes_per_element = 4):
    multiplier = CHUNKED_ACTIVATION_MULTIPLIER if chunked else NAIVE_ACTIVATION_MULTIPLIER
    headroom = budget_bytes - resident_bytes
    if headroom <= 0:
        return 0
    return int(headroom / (multiplier * vocab_size * bytes_per_element))


def preflight_memory(batch_size, sequence_length, vocab_size, resident_bytes,
                     system_bytes, chunked = True, bytes_per_element = 4,
                     skip = False):
    """Raise before the first step if this configuration cannot fit; `skip` downgrades the refusal to a warning since the estimate is conservative."""
    budget = int(system_bytes * MEMORY_SAFETY_FRACTION)
    estimate = estimate_distillation_peak_bytes(
        batch_size, sequence_length, vocab_size, resident_bytes,
        chunked = chunked, bytes_per_element = bytes_per_element,
    )
    if estimate <= budget:
        return estimate

    gb = 1024 ** 3
    if skip:
        import warnings
        warnings.warn(
            "Unsloth: gkd_skip_memory_preflight=True, proceeding with a GKD "
            f"configuration estimated at {estimate / gb:.2f} GB against a "
            f"{budget / gb:.2f} GB usable budget "
            f"({system_bytes / gb:.2f} GB system). If this does not fit, the "
            "process will NOT raise a recoverable error -- it aborts with "
            "'[METAL] Command buffer execution failed: Impacting Interactivity' "
            "and leaves the GPU context wedged for subsequent runs.",
            UserWarning,
            stacklevel = 2,
        )
        return estimate

    max_tokens = largest_tokens_that_fit(
        vocab_size, resident_bytes, budget,
        chunked = chunked, bytes_per_element = bytes_per_element,
    )
    raise ValueError(
        "Unsloth: this GKD configuration does not fit in memory.\n"
        f"  requested      : batch_size={batch_size} x seq_len={sequence_length} "
        f"= {batch_size * sequence_length} tokens\n"
        f"  estimated peak : {estimate / gb:.2f} GB"
        f"{'' if chunked else ' (unchunked loss)'}\n"
        f"  system memory  : {system_bytes / gb:.2f} GB "
        f"(usable budget {budget / gb:.2f} GB at "
        f"{int(MEMORY_SAFETY_FRACTION * 100)}%)\n"
        f"  largest that fits at vocab {vocab_size}: "
        f"{max_tokens} tokens (e.g. batch_size=1 x seq_len={max_tokens})\n"
        "Reduce per_device_train_batch_size or max_seq_length, or use a smaller "
        "teacher, or set gkd_skip_memory_preflight=True. Proceeding would abort "
        "the process with a Metal command-buffer failure rather than a "
        "recoverable error."
    )


def validate_gkd_config(gkd_beta, gkd_temperature, gkd_lmbda):
    if not (0.0 <= gkd_beta <= 1.0):
        raise ValueError(
            f"Unsloth: gkd_beta must be in [0, 1], got {gkd_beta}. 0 is forward KL "
            "(classic KD), 1 is reverse KL, 0.5 is symmetric JSD."
        )
    if not (0.0 < gkd_temperature < float("inf")):
        raise ValueError(
            f"Unsloth: gkd_temperature must be finite and > 0, got {gkd_temperature}."
        )
    if not (0.0 <= gkd_lmbda <= 1.0):
        raise ValueError(
            f"Unsloth: gkd_lmbda must be in [0, 1], got {gkd_lmbda}. It is the chance a step trains on the "
            "student's own completions instead of the dataset's."
        )
    return True


class GKDSpec(NamedTuple):
    """What a GKD-family run samples and minimizes, whichever config named it. ``sampling`` is a ``GRPOSampling``."""

    beta: float
    loss_temperature: float
    lmbda: float
    sampling: object
    candidate_k: int | None = None
    chunk_size: int = DEFAULT_CHUNK_SIZE
    skip_memory_preflight: bool = False
    max_seq_length: int = 512
    seed: int = 0
    seq_kd: bool = False  # on steps the student does not sample, the teacher writes the completions
    report_entropy: bool = False
    prompt_budget: int | None = None  # sample from each prompt's last this many tokens
    ce_weight: float = 0.0  # the labels' cross-entropy share of the loss


def gkd_spec(args):
    """The spec an SFT config's gkd_* fields describe; gkd_temperature both samples and tempers the loss."""
    if isinstance(args, GKDSpec):
        return args
    from .grpo import GRPOSampling

    temperature = float(getattr(args, "gkd_temperature", 1.0))
    max_new_tokens = getattr(args, "gkd_max_new_tokens", 128)
    valid = not isinstance(max_new_tokens, bool) and isinstance(max_new_tokens, int) and max_new_tokens >= 1
    if not valid and float(getattr(args, "gkd_lmbda", 0.0)) > 0:  # off-policy runs never sample
        raise ValueError(f"Unsloth: gkd_max_new_tokens must be a positive integer, got {max_new_tokens}.")
    validate_gkd_config(float(getattr(args, "gkd_beta", 0.5)), temperature, float(getattr(args, "gkd_lmbda", 0.0)))
    return GKDSpec(
        beta=float(getattr(args, "gkd_beta", 0.5)), loss_temperature=temperature,
        lmbda=float(getattr(args, "gkd_lmbda", 0.0)),
        sampling=GRPOSampling(max_tokens=max_new_tokens if valid else 1, temperature=temperature),
        candidate_k=getattr(args, "gkd_candidate_k", None),
        chunk_size=max(0, int(getattr(args, "gkd_chunk_size", DEFAULT_CHUNK_SIZE))),
        skip_memory_preflight=bool(getattr(args, "gkd_skip_memory_preflight", False)),
        max_seq_length=int(getattr(args, "max_seq_length", 512)), seed=int(getattr(args, "seed", 0) or 0),
    )


def gkd_stop_ids(tokenizer, model = None):
    """Every id generation stops on, as TRL's GKD and GRPO stop on each of generation_config.eos_token_id."""
    from .generate import _eos_stop_tokens

    # generation_config's ids, which mlx-vlm merges into model.config and mlx-lm into the config kept as model._config;
    # a tokenizer loaded on its own, or mlx-vlm's, holds one of them.
    declared = getattr(getattr(model, "config", None), "eos_token_id", None)
    if declared is None:
        declared = (getattr(model, "_config", None) or {}).get("eos_token_id")
    declared = () if declared is None else (declared,) if isinstance(declared, int) else declared
    return tuple(sorted({int(tokenizer.eos_token_id), *(token for token, in _eos_stop_tokens(tokenizer)), *declared}))


def _last_supervised_start(labels, start, end):
    """Start of the last run of supervised positions in [start, end): the completion TRL's GKD regenerates."""
    position = end
    while position > start and labels[position - 1] == -100:
        position -= 1
    if position == start:
        return None
    while position > start and labels[position - 1] != -100:
        position -= 1
    return position


class RowNotes:
    """What staged rows carry beside their ids: a row's first supervised label is its note's key."""

    def __init__(self):
        self._notes, self._next = {}, 0

    def put(self, note, once = False, unanswered = False):
        self._next += 1
        self._notes[self._next] = (note, once, unanswered)
        return self._next

    def drop(self, labels):
        """The note of each row, given its labels; a stream's is forgotten."""
        return [note for note, _ in self._pop(labels)]

    def _pop(self, labels):
        keys = [int(row[(row != -100).argmax()]) for row in map(np.asarray, labels)]
        held = [self._notes.get(key, (None, False, False)) for key in keys]
        for key, (_, once, _) in zip(keys, held):
            if once:
                self._notes.pop(key, None)
        return [(note, unanswered) for note, _, unanswered in held]

    def take(self, batch, marker = -100):
        """(each row's note, the batch with its keys replaced by the tokens they stand on, an unanswered row's by
        ``marker``)."""
        ids, _, labels = (np.array(a) for a in batch[:3])
        notes, unanswered = zip(*self._pop(labels))
        tokens = np.where(np.array(unanswered)[:, None], marker, ids)
        return list(notes), (*batch[:2], mx.array(np.where(labels == -100, -100, tokens).astype(np.int32)))


def teacher_context(teacher_model, teacher_policy):
    """model -> context manager yielding the teacher: the adapter-off student under ``teacher_policy``, else the model."""
    if teacher_policy is not None:
        return teacher_policy.activate
    return lambda model: nullcontext(teacher_model)


def samples_at(lmbda, seed, visit):
    """Whether a micro-batch draws the student's own completions."""
    return np.random.default_rng([seed, int(visit), 0x6B6B64]).random() < lmbda


def make_gkd_on_policy_sampler(model, tokenizer, args, rollout_context = nullcontext, teacher_of = None,
                               vllm_params = None, tools = None, vision = None):
    """TRL GKDTrainer's on-policy branch: with probability lmbda, a micro-batch's completions are replaced by the
    student's own (else, with seq_kd, by the teacher's), sampled from each row's prompt (the tokens before its last
    supervised span) as the spec says, through the first of the tokenizer's EOS ids; the draw is seeded per
    micro-step. ``vllm_params`` samples the student's through its vLLM engine; ``tools`` (a ToolLoop) runs the calls it
    makes. ``sample(batch, visit, images)`` returns (batch, sampled); for a ``vision`` student (its ImagePrompts), images
    are each row's ImagePrompt, updated with those its tools return."""
    from . import generate as generate_module
    from .generate import GenerationDefaults, GenerationRequest, SamplingParams
    from .grpo import _derived_seed, _rollout_sampling

    spec = gkd_spec(args)
    lmbda, sampling, max_seq_length, seed = spec.lmbda, spec.sampling, spec.max_seq_length, spec.seed
    max_new_tokens, budget = sampling.max_tokens, spec.prompt_budget
    eos_id = int(tokenizer.eos_token_id)
    stop_ids = gkd_stop_ids(tokenizer, model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    fill_id = eos_id if pad_id is None else int(pad_id)
    unsampled = vision.unsampled() if vision is not None else ()

    def withheld(logits):
        return logits.at[..., mx.array(unsampled)].add(-mx.inf)

    def shaping(prompt):  # a row's own processors, or one warp for every row: never both
        processors, warp = _rollout_sampling(sampling, prompt)
        if not unsampled:
            return processors, warp
        if processors:
            return (lambda _, logits: withheld(logits), *processors), None
        return None, lambda logits: warp(withheld(logits)) if warp else withheld(logits)

    def complete(prompts, visit, writer, images = None, budgets = None, turn = 0):
        if not prompts:
            return {}
        requests = [
            GenerationRequest(
                prompt_token_ids = prompt, max_tokens = min(
                    max_new_tokens, max_seq_length - len(prompt), max_new_tokens if budgets is None else budgets[row]),
                sampling = SamplingParams(temperature = 1.0, seed = _derived_seed(seed, visit, row, *([turn] if turn else []))),
                logits_processors = shaping(prompt)[0],
                vision_inputs = images[row].inputs if images else None,
            )
            for row, prompt in prompts.items()
        ]
        if writer is None:
            from vllm import SamplingParams as VLLMSamplingParams

            from .vllm_utils import generate_with_live_adapter

            extra = dict(vllm_params)  # the caller's keys win, as TRL updates SamplingParams with them
            eos = () if extra.get("ignore_eos") else stop_ids
            stops = list(dict.fromkeys([*eos, *(extra.pop("stop_token_ids", None) or ())]))
            cap = extra.pop("max_tokens", None)
            params = [VLLMSamplingParams(**{"seed": request.sampling.seed, **extra}, stop_token_ids=stops, max_tokens=(
                request.max_tokens if cap is None else min(cap, max_seq_length - len(request.prompt_token_ids))))
                for request in requests]
            with rollout_context():  # an in-process engine runs its MLX layers on this thread
                return dict(zip(prompts, generate_with_live_adapter(model, [r.prompt_token_ids for r in requests], params)))
        with rollout_context(), writer() as writing_model:
            from .utils import _is_vlm_model

            reader = vision.processor if vision is not None and _is_vlm_model(writing_model) else tokenizer
            results = generate_module.generate_batch(writing_model, reader, requests, defaults=GenerationDefaults(
                stop_token_ids=stop_ids, token_ids_only=True, completion_batch_size=len(requests),
                logits_warp=shaping(())[1],
                prefill_batch_size=min(len(requests), GenerationDefaults.prefill_batch_size),  # mlx-vlm needs <=
            ))
        return {row: list(result.token_ids) + ([] if result.finish_reason != "stop" else [
            eos_id if result.stop_token_id is None else result.stop_token_id]) for row, result in zip(prompts, results)}

    def sample(batch, visit, images = None):
        student = samples_at(lmbda, seed, visit)
        if student:
            writer = (lambda: nullcontext(model)) if vllm_params is None else None
        elif spec.seq_kd and teacher_of is not None:
            writer = lambda: teacher_of(model)  # noqa: E731
        else:
            return batch, False
        ids, lengths, labels = batch
        ids, lengths = np.array(ids), np.array(lengths)
        labels = None if labels is None else np.array(labels)
        prompts = []
        for row in range(ids.shape[0]):
            offset, length = int(lengths[row, 0]), int(lengths[row, 1])
            if length == 0:
                prompts.append(None)
                continue
            if labels is None:
                boundary = offset if 0 < offset < length else None
            else:
                boundary = _last_supervised_start(labels[row], max(offset, 1), length)
                if boundary == 1 and labels[row, 0] != -100:
                    boundary = None  # supervised from its first token: there is no prompt
            if boundary is None:
                raise ValueError(
                    "Unsloth: GKD's sampled completions (lmbda > 0 or seq_kd) come from each row's prompt, but a "
                    "row has no prompt before its supervised tokens. Use a prompt/completion or conversational "
                    "dataset trained on completions only."
                )
            prompts.append(ids[row, max(0, boundary - budget) if budget and not images else 0:boundary].tolist())
        live = {row: prompt for row, prompt in enumerate(prompts) if prompt is not None and len(prompt) < max_seq_length}
        completions, trained = complete(live, visit, writer, images), {}
        if tools is not None:
            completions, trained = tools.run(
                live, completions, lambda asked, budgets, turn: complete(asked, visit, writer, images, budgets, turn),
                max_seq_length, images)
        rows = [
            [] if prompt is None else prompt + completions.get(row, [])
            for row, prompt in enumerate(prompts)
        ]
        width = max(2, max(len(row) for row in rows))
        new_ids = np.full((len(rows), width), fill_id, dtype=np.int32)
        new_labels = np.full((len(rows), width), -100, dtype=np.int32)
        new_lengths = np.zeros((len(rows), 2), dtype=np.int32)
        for row, (tokens, prompt) in enumerate(zip(rows, prompts)):
            new_ids[row, :len(tokens)] = tokens
            new_lengths[row, 1] = len(tokens)
            if prompt is not None:  # TRL supervises the completion through its first EOS
                new_labels[row, len(prompt):len(tokens)] = tokens[len(prompt):]
                if row in trained:
                    new_labels[row, len(prompt):len(tokens)][np.array(trained[row]) == 0] = -100
        if not (new_labels != -100).any():  # no row had room to sample: keep the dataset rows
            return batch, False
        return (mx.array(new_ids), mx.array(new_lengths), mx.array(new_labels)), True

    return sample


def _fetch(session, url, payload, login, seconds):
    """The body of one HTTP exchange through requests, the client of TRL's server trainers: ``seconds`` bound the
    connection and each read."""
    import io
    from urllib.error import HTTPError

    reply = session.request("GET" if payload is None else "POST", url, json = payload, auth = login, timeout = seconds)
    if reply.status_code >= 400:
        raise HTTPError(url, reply.status_code, reply.reason, reply.headers, io.BytesIO(reply.content))
    return reply.content


class _DaemonPool(ThreadPoolExecutor):
    """The event loop's pool for name lookups; Python waits at exit for the threads of any other."""

    def submit(self, call, *args):
        done = Future()
        done.set_running_or_notify_cancel()

        def run():
            try:
                done.set_result(call(*args))
            except BaseException as error:
                done.set_exception(error)

        threading.Thread(target = run, daemon = True).start()
        return done


@functools.lru_cache(maxsize = 1)
def _request_loop():
    """The event loop of Async's teacher requests, on a daemon thread: a notebook's own thread already runs one."""
    import asyncio

    loop = asyncio.new_event_loop()
    loop.set_default_executor(_DaemonPool(1))
    threading.Thread(target = loop.run_forever, daemon = True).start()
    return loop


def _fetch_within(cookies, url, payload, login, seconds):
    """``_fetch`` through aiohttp, the client of TRL's async worker (``datasets`` installs it): ``seconds`` bound all of
    it, name lookup and redirects included."""
    import asyncio
    import io
    from urllib.error import HTTPError

    import aiohttp

    async def exchange():
        async with aiohttp.ClientSession(timeout = aiohttp.ClientTimeout(total = seconds), cookie_jar = cookies) as session:
            auth = login and aiohttp.BasicAuth(*login)
            async with session.request("GET" if payload is None else "POST", url, json = payload, auth = auth) as reply:
                body = await reply.read()
                if reply.status >= 400:
                    raise HTTPError(url, reply.status, reply.reason, reply.headers, io.BytesIO(body))
                return body

    try:
        return asyncio.run_coroutine_threadsafe(exchange(), _request_loop()).result()
    except asyncio.TimeoutError:
        raise TimeoutError(f"no complete reply within {seconds}s") from None
    except aiohttp.ClientError as error:
        raise OSError(f"{type(error).__name__}: {error}") from error


_URL_LOGIN = re.compile("(?<=://)[^/?#]*@")


class TeacherServer:
    """TRL's ``VLLMClient.get_sequence_logprobs`` over HTTP: a vLLM teacher server scores token sequences through
    ``/v1/completions`` with ``prompt_logprobs``."""

    def __init__(self, base_url, connection_timeout = 60.0, request_timeout = 600.0, attempts = 6, health = True,
                 total_timeout = False):
        import time
        from urllib.parse import unquote, urlparse

        import requests

        # an error may repeat the URL, so the URL's login is sent apart from it
        parsed, login = urlparse(_URL_LOGIN.sub("", base_url)), _URL_LOGIN.search(base_url)
        self.base_url = f"{parsed.scheme or 'http'}://{parsed.netloc}{parsed.path}".rstrip("/")
        self.login = login and tuple(unquote(part) for part in login[0][:-1].partition(":")[::2])
        self.request_timeout, self.attempts = request_timeout, 1
        if total_timeout:
            import aiohttp
            self.fetch = functools.partial(_fetch_within, aiohttp.CookieJar(loop = _request_loop()))
        else:
            self.fetch = functools.partial(_fetch, requests.Session())
        deadline = time.monotonic() + connection_timeout
        while health:  # without it, /v1/models and its retries are the readiness wait, as TRL's async worker
            try:
                self._request("/health")
                break
            except OSError as error:
                if time.monotonic() >= deadline:
                    raise ConnectionError(f"Unsloth: the teacher server at {self.base_url} is not up: {error}") from error
                time.sleep(2.0)
        self.attempts = attempts
        card = self._request("/v1/models")["data"][0]
        self.model, self.max_model_len = card["id"], card.get("max_model_len")

    def _request(self, path, payload = None, stop = None):
        import json
        import time
        from urllib.error import HTTPError

        for attempt in range(self.attempts):
            try:
                body = self.fetch(self.base_url + path, payload, self.login, self.request_timeout)
                return json.loads(body) if body else {}
            except OSError as error:  # TRL's retry: transport errors and 5xx back off, 4xx raise
                if attempt >= self.attempts - 1 or (isinstance(error, HTTPError) and 400 <= error.code < 500):
                    if isinstance(error, HTTPError):  # vLLM's reason, as TRL's client reports it
                        try:
                            error.msg = f"{error.msg}: {error.read().decode(errors = 'replace')[:2000]}"
                        except Exception:
                            pass
                    raise
                delay = min(2 ** min(attempt, 4), 16)
                if stop is None:
                    time.sleep(delay)
                elif stop.wait(delay):  # another request failed: no further attempt
                    raise

    def sequence_logprobs(self, sequences, prompt_lengths, top_k, temperature):
        """Per sequence, per token from its prompt length: (top-k logprobs by rank, padded with -inf; their ids;
        the logprob of the token itself, -inf when the server left it out)."""
        import math

        choices = self._request("/v1/completions", {
            "model": self.model, "prompt": [list(map(int, s)) for s in sequences], "max_tokens": 1,
            "temperature": temperature, "prompt_logprobs": top_k,
        })["choices"]
        rows = []
        for choice, sequence, start in zip(choices, sequences, prompt_lengths, strict = True):
            values, ids, actual = [], [], []
            for position in range(start, len(choice["prompt_logprobs"])):
                scored = choice["prompt_logprobs"][position] or {}
                ranked = sorted(scored.items(), key = lambda item: item[1]["rank"])[:top_k]
                lp = [-math.inf if math.isnan(v["logprob"]) else v["logprob"] for _, v in ranked]
                values.append(lp + [-math.inf] * (top_k - len(lp)))
                ids.append([int(t) for t, _ in ranked] + [0] * (top_k - len(ranked)))
                own = scored.get(str(int(sequence[position])))
                actual.append(-math.inf if own is None or math.isnan(own["logprob"]) else own["logprob"])
            rows.append((values, ids, actual))
        return rows

    def ranked_logprobs(self, sequence, start, top_k, temperature, stop = None):
        """TRL AsyncDistillation's scoring of one sequence: per token from ``start``, every (id, logprob) the server
        reports (its top-k and the token itself), by rank, NaN dropped; retries end once ``stop`` is set."""
        import math

        if self.max_model_len is not None and len(sequence) >= self.max_model_len:
            raise ValueError(
                f"Unsloth: the teacher at {self.base_url} has max_model_len={self.max_model_len}, too short to score a "
                f"{len(sequence)}-token sequence (scoring needs one position past it). Serve every teacher with a "
                "--max-model-len larger than the student's max_seq_length."
            )
        scored = self._request("/v1/completions", {
            "model": self.model, "prompt": [int(t) for t in sequence], "max_tokens": 1,
            "temperature": temperature, "prompt_logprobs": top_k,
        }, stop)["choices"][0]["prompt_logprobs"]
        return [
            [(int(t), v["logprob"]) for t, v in sorted((scored[p] or {}).items(), key = lambda item: item[1]["rank"])
             if not math.isnan(v["logprob"])]
            for p in range(start, len(scored))
        ]


def _with_tail(log_probs, valid):
    # TRL's tail bucket: the mass outside the support, log(1 - sum p), as one more entry.
    total = mx.minimum(mx.logsumexp(mx.where(valid, log_probs, -mx.inf), axis = -1, keepdims = True), -1e-7)
    return mx.concatenate([log_probs, mx.log(-mx.expm1(total))], axis = -1), \
        mx.concatenate([valid, mx.ones(valid.shape[:-1] + (1,), dtype = mx.bool_)], axis = -1)


def _renormalized(log_probs, valid):
    return log_probs - mx.logsumexp(mx.where(valid, log_probs, -mx.inf), axis = -1, keepdims = True)


def _support_divergence(student, teacher, beta, valid):
    """TRL's masked generalized JSD on a sparse support (entries outside ``valid`` contribute 0)."""
    s, t = mx.where(valid, student, 0.0), mx.where(valid, teacher, 0.0)
    ps, pt = mx.where(valid, mx.exp(s), 0.0), mx.where(valid, mx.exp(t), 0.0)
    if beta == 0:
        return pt * (t - s)
    if beta == 1:
        return ps * (s - t)
    mixture = mx.where(valid, mx.log(mx.maximum((1 - beta) * ps + beta * pt, 1.1754944e-38)), 0.0)
    return beta * pt * (t - mixture) + (1 - beta) * ps * (s - mixture)


def _support_scores(beta, temperature, add_tail, entropies = False):
    """A ``scored_in_chunks`` score: each row's divergence on the teacher's support, with a tail bucket (``add_tail``) or
    renormalized; with ``entropies``, beside the student's and the teacher's."""
    def score(logits, support, teacher, valid):
        logs = nn.log_softmax(logits / temperature, axis = -1)
        valid = valid & (support < logs.shape[-1])  # a wider teacher's padded rows
        student = mx.where(valid, mx.take_along_axis(logs, mx.where(valid, support, 0), axis = -1), -mx.inf)
        teacher = mx.where(valid, teacher, -mx.inf)
        if add_tail:
            (student, full), (teacher, _) = _with_tail(student, valid), _with_tail(teacher, valid)
        else:
            student, teacher, full = _renormalized(student, valid), _renormalized(teacher, valid), valid
        divergence = _support_divergence(student, teacher, beta, full).sum(axis = -1)
        if not entropies:
            return divergence
        logs, kept = mx.stop_gradient(logs), mx.where(full, teacher, 0.0)
        return mx.stack([divergence, -(mx.exp(logs) * logs).sum(axis = -1),
                         mx.nan_to_num(-mx.where(full, mx.exp(kept) * kept, 0.0).sum(axis = -1))], axis = -1)

    return score


def build_server_distillation_loss_fn(server, spec, top_k, add_tail, student_spec = None):
    """TRL ServerDistillationTrainer's loss: teacher logprobs from ``server`` for each row's completion; beta 0 is the
    forward KL over the teacher's top-``top_k`` tokens, beta > 0 the generalized JSD over the teacher's top-1 and the
    sampled token; each support gains a tail bucket (``add_tail``) or is renormalized. Mean over completion tokens."""
    beta, temperature = float(spec.beta), float(spec.loss_temperature)
    width, score = top_k if beta == 0 else 1, _support_scores(beta, temperature, add_tail)

    def loss_fn(model, batch, lengths, labels=None):
        ids, spans = np.array(batch), np.array(lengths)
        targets = np.array(labels) if labels is not None else None
        rows, steps = ids.shape[0], ids.shape[1] - 1
        mask = np.zeros((rows, steps), dtype = bool)
        lps = np.zeros((rows, steps, width), dtype = np.float32)
        top = np.zeros((rows, steps, width), dtype = np.int32)
        own = np.zeros((rows, steps), dtype = np.float32)
        requests = []
        for row in range(rows):
            end = int(spans[row, 1])
            supervised = np.nonzero(targets[row, :end] != -100)[0] if targets is not None else np.arange(int(spans[row, 0]), end)
            if end and len(supervised):
                requests.append((row, ids[row, :end].tolist(), int(supervised[0])))
        if requests:
            scored = server.sequence_logprobs([r[1] for r in requests], [r[2] for r in requests], width, temperature)
            for (row, sequence, start), (values, tokens, actual) in zip(requests, scored):
                if beta > 0 and len(values) < len(sequence) - start:  # TRL requires every labelled position
                    raise ValueError("Unsloth: the teacher server is missing actual-token logprobs for the reverse-KL term.")
                for offset in range(len(values)):
                    position = start + offset
                    if targets is not None and targets[row, position] == -100:
                        continue
                    mask[row, position - 1] = True
                    lps[row, position - 1], top[row, position - 1], own[row, position - 1] = values[offset], tokens[offset], actual[offset]
        if beta > 0 and not np.isfinite(own[mask]).all():
            raise ValueError("Unsloth: the teacher server is missing actual-token logprobs for the reverse-KL term.")
        if beta < 1 and not np.isfinite(lps[mask][..., 0]).all():
            raise ValueError("Unsloth: the teacher server is missing top-1 logprobs for the forward-KL term.")
        positions = np.flatnonzero(mask)
        if not positions.size:
            return mx.zeros(()), mx.array(0)
        top, lps, own, sampled = (a.reshape(rows * steps, -1)[positions] for a in (top, lps, own, ids[:, 1:]))
        if beta == 0:
            support, teacher = top, lps
        else:
            support, teacher = (sampled, own) if beta == 1 else (np.hstack([top, sampled]), np.hstack([lps, own]))
        valid = np.isfinite(teacher)
        if 0 < beta < 1:
            valid[:, 1] = sampled[:, 0] != top[:, 0]
        chunks = chunks_of(positions, support, np.where(valid, teacher, 0.0), valid, chunk_size = spec.chunk_size)
        losses = scored_in_chunks(score_rows(model, student_spec, batch[:, :-1]), student_spec, chunks, score)
        return losses.sum() / positions.size, mx.array(positions.size)

    loss_fn._unsloth_micro_batch_mean = True  # TRL weighs each micro-batch's mean equally
    loss_fn._unsloth_supervised_tokens = lambda batch: (batch[2][:, 1:] != -100).sum()
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn



class SubBatches(list):
    """One micro-batch split into parts that each get their own gradient call, accumulated by token count."""


class AsyncTeacherScores(NamedTuple):
    """Teacher support per position t (predicting token t + 1): candidate ids, their teacher logprobs, which are
    real, the scored positions, each row's teacher index, the samples dropped for exceeding the token budget, and the
    completion tokens the loss averages over (scored or not, as TRL's collator counts them)."""
    ids: mx.array
    logps: mx.array
    valid: mx.array
    mask: mx.array
    teacher: mx.array
    dropped: float
    completion: float


def _concurrently(calls, limit, stop):
    """Run ``calls`` on at most ``limit`` daemon threads; the first error sets ``stop`` (ending the others' retries)
    and is raised at once, so a request still in flight cannot hold the process after a failure."""
    import threading

    results, errors, gate = [None] * len(calls), [], threading.Semaphore(max(1, int(limit)))

    def run(index, call):
        try:
            results[index] = call()
        except BaseException as error:
            errors.append(error)
            stop.set()
        finally:
            gate.release()

    threads = []
    for index, call in enumerate(calls):
        gate.acquire()
        if errors:
            break
        threads.append(threading.Thread(target = run, args = (index, call), daemon = True))
        threads[-1].start()
    for thread in threads:
        while thread.is_alive() and not errors:
            thread.join(0.05)
    if errors:
        raise errors[0]
    return results


def make_async_distillation_sampler(sampler, teachers, tokenizer, args):
    """TRL AsyncDistillationTrainer's rollouts, synchronous: ``sampler`` replaces each row's completion with the
    student's (live weights), every row is scored concurrently on its teacher (the row's staged completion token is
    its index into ``teachers``), and the batch returns as sub-batches whose padded size stays within token_budget,
    longer samples dropped. Returns (batch with AsyncTeacherScores, True)."""
    import warnings

    beta, top_k, temperature = float(args.beta), int(args.teacher_top_k), float(args.teacher_temperature)
    budget = args.token_budget
    logged = [0]

    def sample(batch, visit):
        staged, ends, staged_labels = np.array(batch[0]), np.array(batch[1])[:, 1], np.array(batch[2])
        if any(end and staged_labels[row, end - 1] == -100 for row, end in enumerate(ends)):
            raise RuntimeError("Unsloth: a distillation row reached the sampler without its staged teacher token.")
        owner = [int(staged[row, end - 1]) if end else 0 for row, end in enumerate(ends)]
        batch, sampled = sampler(batch, visit)
        tokens, spans, labels = (np.array(a) for a in batch)
        if not sampled:
            labels = np.full(labels.shape, -100, dtype = labels.dtype)
        supervised = labels != -100
        starts = [int(np.argmax(row)) if row.any() else None for row in supervised]
        oversize = [row for row, start in enumerate(starts) if start is not None and budget and spans[row, 1] > budget]
        if oversize:
            warnings.warn(f"Unsloth: dropping {len(oversize)} rollout sample(s) longer than token_budget={budget}. "
                          "Raise token_budget to avoid dropping samples.", stacklevel = 2)
        live = [row for row, start in enumerate(starts) if start is not None and row not in oversize]
        if not live and not oversize:
            raise ValueError("Unsloth: AsyncDistillation sampled no completion in this batch.")
        if not live:  # TRL's batcher pulls other rollouts; an MLX micro-batch has none, and trains on nothing
            none = mx.zeros((1, 1, 1))
            return (mx.array(tokens[:1, :2]), mx.array([[0, 2]]), mx.full((1, 2), -100), AsyncTeacherScores(
                none.astype(mx.int32), none, none > 0, none[0] > 0, mx.array(owner[:1]), float(len(oversize)), 0.0)), True
        stop = threading.Event()
        scored = _concurrently([
            lambda row = row: teachers[owner[row]].ranked_logprobs(
                tokens[row, :spans[row, 1]].tolist(), starts[row], top_k, temperature, stop)
            for row in live
        ], args.max_concurrent_rollouts, stop)
        rows, steps = tokens.shape[0], tokens.shape[1] - 1
        width = max([top_k + 1] + [len(c) for positions in scored for c in positions])
        ids = np.full((rows, steps, width), -1, dtype = np.int32)
        lps = np.full((rows, steps, width), -np.inf, dtype = np.float32)
        mask = np.zeros((rows, steps), dtype = bool)
        for row, positions in zip(live, scored):
            for offset, candidates in enumerate(positions):
                step = starts[row] + offset - 1
                mask[row, step] = supervised[row, step + 1]
                if candidates:
                    ids[row, step, :len(candidates)] = [c[0] for c in candidates]
                    lps[row, step, :len(candidates)] = [c[1] for c in candidates]
        valid = ids >= 0
        if beta != 0:  # TRL narrows to the teacher's top-1 and the realized token, deduplicated (realized only at 1)
            actual = tokens[:, 1:].astype(np.int32)
            match = (ids == actual[..., None]) & valid
            actual_lp = np.where(match, lps, -np.inf).max(axis = -1)
            if beta == 1:
                ids, lps, valid = actual[..., None], actual_lp[..., None], match.any(axis = -1)[..., None]
            else:
                ids = np.stack([ids[..., 0], actual], axis = -1)
                lps = np.stack([lps[..., 0], actual_lp], axis = -1)
                valid = np.stack([valid[..., 0], match.any(axis = -1) & (actual != ids[..., 0])], axis = -1)
        mask &= valid.any(axis = -1)
        teacher = np.array(owner, dtype = np.int32)
        # TRL prints each rollout whose running count (dropped ones included) is a multiple of log_completions_steps
        rollouts = [row for row, start in enumerate(starts) if start is not None]
        shown = [r for count, r in enumerate(rollouts, logged[0] + 1) if count % args.log_completions_steps == 0] \
            if args.log_completions else []
        if shown:
            print("\n".join(
                f"{tokenizer.decode(tokens[r, :starts[r]].tolist())!r} | {tokenizer.decode(tokens[r, starts[r]:spans[r, 1]].tolist())!r}"
                for r in shown))
        logged[0] += len(rollouts)

        order = sorted(live, key = lambda row: -int(spans[row, 1]))
        groups = []
        for row in order:
            if groups and (not budget or (len(groups[-1]) + 1) * int(spans[groups[-1][0], 1]) <= budget):
                groups[-1].append(row)
            else:
                groups.append([row])
        lps = np.where(valid, lps, 0.0)
        parts = SubBatches()
        for index, group in enumerate(groups):
            group = sorted(group)
            cut = int(spans[group, 1].max())
            parts.append((
                mx.array(tokens[group, :cut]), mx.array(spans[group]), mx.array(labels[group, :cut]),
                AsyncTeacherScores(
                    mx.array(np.maximum(ids[group, :cut - 1], 0)), mx.array(lps[group, :cut - 1]),
                    mx.array(valid[group, :cut - 1]), mx.array(mask[group, :cut - 1]),
                    mx.array(teacher[group]), float(len(oversize)) if index == 0 else 0.0,
                    float(sum(supervised[row, 1:spans[row, 1]].sum() for row in group)),
                ),
            ))
        return (parts if len(parts) > 1 else parts[0]), True

    return sample


def build_async_distillation_loss_fn(beta, temperature, add_tail, teacher_names, ga_token_mean = True, student_spec = None,
                                     chunk_size = DEFAULT_CHUNK_SIZE):
    """TRL AsyncDistillationTrainer's loss on AsyncTeacherScores: the generalized JSD at ``temperature`` over the
    teacher's support (plus a tail bucket, or renormalized), over the completion tokens, unscored ones included; logs
    jsd, the student's tempered entropy, the teacher's entropy and, with several teachers, each one's token share, jsd
    and entropy."""
    names, score = list(teacher_names), _support_scores(float(beta), float(temperature), add_tail, entropies = True)

    def loss_fn(model, batch, lengths, labels=None, scores=None):
        positions, completion = np.flatnonzero(np.array(scores.mask)), mx.array(scores.completion, dtype = mx.int32)
        if not positions.size:
            return mx.zeros(()), completion, mx.zeros(5 + 3 * len(names)).at[4].add(scores.dropped)
        aligned = [np.array(a).reshape(-1, a.shape[-1])[positions]  # a -inf candidate has p = 0, not NaN
                   for a in (scores.ids, mx.maximum(scores.logps, -1e30), scores.valid)]
        scored = scored_in_chunks(score_rows(model, student_spec, batch[:, :-1]), student_spec,
                                  chunks_of(positions, *aligned, chunk_size = chunk_size), score)
        held = mx.stop_gradient(scored)
        owner = np.array(scores.teacher)[positions // scores.mask.shape[1], None] == np.arange(len(names))
        per_teacher = mx.array(owner.astype(np.float32)).T @ mx.stack([mx.ones(len(held)), held[:, 0], held[:, 2]], axis = -1)
        stats = mx.concatenate([held.sum(axis = 0), mx.array([positions.size, scores.dropped], dtype = mx.float32),
                                per_teacher.reshape(-1)])
        return scored[:, 0].sum() / mx.maximum(completion, 1), completion, stats

    def per_micro_batch(tokens, stats):  # TRL logs each micro-batch's means; a teacher's share pools its tokens
        mean = lambda x, n: mx.where(n > 0, x / mx.maximum(n, 1), 0.0)
        count, teachers = stats[3], stats[5:].reshape(-1, 3)
        return mx.concatenate([
            mx.stack([mean(stats[0], count), mean(stats[1], count), mean(stats[2], count),
                      (count > 0).astype(mx.float32), stats[4]]),
            mx.stack([teachers[:, 0], mean(teachers[:, 1], teachers[:, 0]), mean(teachers[:, 2], teachers[:, 0]),
                      (teachers[:, 0] > 0).astype(mx.float32), mx.broadcast_to(count, teachers[:, 0].shape)],
                     axis = -1).reshape(-1),
        ]).astype(mx.float32)

    def report(summed):  # a metric no micro-batch measured is left out, where TRL logs None
        values = {"batch/dropped_oversize_count": summed[4]}
        if summed[3] > 0:
            values.update(jsd = summed[0] / summed[3], entropy = summed[1] / summed[3],
                          teacher_entropy = summed[2] / summed[3])
        for index, name in enumerate(names if len(names) > 1 else ()):
            tokens, jsd, entropy, measured, total = summed[5 + 5 * index: 10 + 5 * index]
            if total > 0:
                values[f"teacher/{name}/token_frac"] = tokens / total
            if measured > 0:
                values[f"teacher/{name}/jsd"], values[f"teacher/{name}/entropy"] = jsd / measured, entropy / measured
        return values

    loss_fn._unsloth_micro_batch_stats = per_micro_batch
    loss_fn._unsloth_micro_batch_mean = not ga_token_mean  # CUDA Unsloth's default weighs the window's tokens
    loss_fn._unsloth_supervised_tokens = lambda batch: mx.array(sum(
        part[3].completion for part in (batch if isinstance(batch, SubBatches) else [batch])), dtype = mx.int32)
    loss_fn._unsloth_preference_metrics = ("jsd", "entropy", "teacher_entropy")
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn

ADAPTER_OFF_TEACHER = "base"


def is_adapter_off_teacher(name):
    """True for ``"base"``, the student's own base weights with its adapters off (a local folder named base is ``"./base"``)."""
    return isinstance(name, str) and name.strip().lower() == ADAPTER_OFF_TEACHER


def adapter_off_teacher(model, neftune=(), who="GKD"):
    """The student with its LoRA adapters (and NEFTune) off, as a ``ReferencePolicy`` to score the teacher under."""
    import warnings

    from .preference import build_reference_policy
    from .utils import iter_mlx_lora_modules

    if next(iter(iter_mlx_lora_modules(model)), None) is None:
        raise ValueError(
            f"Unsloth: the {who} teacher 'base' is the student's base model with its LoRA adapters off, "
            "but this model has no adapters. Load the student with LoRA, or pass a separate teacher."
        )
    try:
        with warnings.catch_warnings():
            # A loaded adapter's delta is exactly what the base teacher leaves out.
            warnings.filterwarnings("ignore", message=r".*already carries a delta.*")
            policy, _ = build_reference_policy(
                model, reference_free=False, resume_provenance=None, neftune=neftune, objective_name=who,
            )
    except ValueError as error:
        raise ValueError(f"Unsloth: the {who} teacher 'base' cannot recover the base model. {error}") from error
    return policy


_TEACHER_INIT_IGNORED = ("attn_implementation", "device_map", "low_cpu_mem_usage", "use_cache")


def teacher_load_kwargs(init_kwargs = None, revision = None):
    """mlx_lm.load options for TRL's teacher_model_init_kwargs / teacher_model_revision: revision and dtype map;
    torch placement options are ignored with a warning; anything else (quantization_config, remote code) refuses."""
    import warnings

    init_kwargs = dict(init_kwargs or {})
    revision = init_kwargs.pop("revision", None) or revision
    dtype = init_kwargs.pop("dtype", init_kwargs.pop("torch_dtype", None))
    ignored = sorted(key for key in init_kwargs if key in _TEACHER_INIT_IGNORED)
    unsupported = sorted(set(init_kwargs) - set(ignored) - {"trust_remote_code"})
    if unsupported or init_kwargs.get("trust_remote_code"):
        raise ValueError(
            f"Unsloth MLX: teacher_model_init_kwargs {unsupported or ['trust_remote_code']} have no MLX meaning; "
            "MLX teachers take revision and dtype, and never run repository code."
        )
    if ignored:
        warnings.warn(f"Unsloth MLX: teacher_model_init_kwargs {ignored} are torch placement options; ignored.", stacklevel=2)
    if dtype not in (None, "auto", "float16", "bfloat16", "float32"):
        raise ValueError(f"Unsloth MLX: teacher dtype {dtype!r} must be auto, float16, bfloat16 or float32.")
    return {"revision": revision, "dtype": None if dtype in (None, "auto") else dtype}


def load_teacher(model_name_or_path, revision = None, dtype = None, vision = False):
    """Load a teacher in eval mode (mlx_lm.load already sets it; explicit so dropout-bearing teachers stay deterministic) and freeze it;
    ``vision`` keeps a vision model's tower and returns its processor."""
    from mlx.utils import tree_flatten
    from mlx_lm import load

    from .loader import (
        _MLX_MODEL_FILE_TRUST,
        _ensure_qwen3_5_mtp_norm_sanitize,
        _install_mlx_model_file_guard,
    )

    # Teachers never opt into repository code, even inside a trusted student load.
    _install_mlx_model_file_guard()
    _ensure_qwen3_5_mtp_norm_sanitize()
    token = _MLX_MODEL_FILE_TRUST.set(False)
    try:
        if vision:
            from .loader import FastMLXModel

            teacher, teacher_tokenizer = FastMLXModel.from_pretrained(
                model_name_or_path, revision = revision, dtype = dtype, load_in_4bit = False)
        else:
            teacher, teacher_tokenizer = load(model_name_or_path, revision = revision)
    finally:
        _MLX_MODEL_FILE_TRUST.reset(token)
    if dtype is not None and not vision:
        teacher.set_dtype(getattr(mx, dtype))
    teacher.eval()
    teacher.freeze()
    trainable = tree_flatten(teacher.trainable_parameters())
    if trainable:
        raise RuntimeError(
            f"Unsloth: teacher {model_name_or_path} still reports "
            f"{len(trainable)} trainable tensors after freeze(); it would be "
            "pulled into the optimizer state."
        )
    return teacher, teacher_tokenizer


def build_gkd_loss_fn(teacher_model, args, vocab_size, batch_size,
                      resident_bytes, system_bytes, student_model = None, teacher_policy = None, vision_labels = None):
    """``teacher_policy``: score the teacher as the student under it (the adapter-off base); ``teacher_model`` is then
    unused. ``vision_labels`` (ignored token ids, assistant token id) reads collated vision batches."""
    spec = gkd_spec(args)
    beta, temperature, chunk_size = spec.beta, spec.loss_temperature, spec.chunk_size
    candidate_k = _candidate_k(spec.candidate_k, vocab_size)

    # <= max_seq_length - 1 positions; a one-chunk batch runs unchunked: budget the costlier.
    sequence_length = max(1, spec.max_seq_length - 1)
    chunked = _is_chunked(chunk_size, sequence_length)
    if chunked and NAIVE_ACTIVATION_MULTIPLIER * chunk_size > CHUNKED_ACTIVATION_MULTIPLIER * sequence_length:
        sequence_length, chunked = chunk_size, False
    preflight_memory(
        batch_size = batch_size,
        sequence_length = sequence_length,
        vocab_size = vocab_size,
        resident_bytes = resident_bytes,
        system_bytes = system_bytes,
        chunked = chunked,
        skip = spec.skip_memory_preflight,
    )

    hidden_route = None
    if student_model is not None:
        student_spec = _gkd_head_spec(student_model)
        teacher_spec = student_spec if teacher_policy is not None else _gkd_head_spec(teacher_model)
        if student_spec is not None and teacher_spec is not None:
            hidden_route = (student_spec, teacher_spec._replace(trainable = False))

    teacher_of = teacher_context(teacher_model, teacher_policy)

    def vision_loss_fn(model, batch):
        labels, seen = batch.get("labels"), batch.get("attention_mask")
        if labels is None:
            labels = batch.get(_RAW_INPUT_IDS_FOR_LABELS, batch["input_ids"])
        targets = _mask_image_tokens(_normalize_cce_label_dtype(labels[:, 1:]), vision_labels[0])
        targets = _mask_prompt_tokens(targets, vision_labels[1])
        mask = targets != -100
        if seen is not None:
            mask = mx.logical_and(mask, seen[:, 1:])
        last = mx.zeros((len(mask), 1))  # the batch runs whole, and its last position predicts nothing
        return mixed_loss(model, batch, *(mx.concatenate([a, last.astype(a.dtype)], axis = 1) for a in (targets, mask)))

    def mixed_loss(model, inputs, targets, mask):
        (student, teacher), step = hidden_route or (None, None), chunk_size * len(mask)
        with teacher_of(model) as scored:
            teacher_rows, teacher_head = score_rows(scored, teacher, inputs)
        teacher_rows, teacher_head = mx.stop_gradient(teacher_rows), tuple(map(mx.stop_gradient, teacher_head))

        def score(logits, positions, tokens):
            other = row_scores(teacher_rows[positions], teacher_head, teacher) / temperature
            ce = mx.logsumexp(logits, axis = -1) - mx.take_along_axis(logits, tokens[:, None], axis = -1)[:, 0]
            logits = logits / temperature
            if candidate_k:
                top = mx.argpartition(-other, candidate_k - 1, axis = -1)[:, :candidate_k]
                logits, other = (mx.take_along_axis(z, top, axis = -1) for z in (logits, other))
            kd = _log_prob_divergence(nn.log_softmax(logits, axis = -1), nn.log_softmax(other, axis = -1), beta)
            return spec.ce_weight * ce + (1 - spec.ce_weight) * kd

        mask, targets = mask.reshape(-1), mx.where(mask, targets, 0).reshape(-1)
        chunks = [(mx.arange(a, b), mx.arange(a, b), targets[a:b]) for a, b in _spans(step, targets.size)]
        losses = scored_in_chunks(score_rows(model, student, inputs), student, chunks, score)
        return (losses * mask).sum() / mx.maximum(mask.sum(), 1), mask.sum()

    def loss_fn(model, batch, lengths, labels=None, teacher_view=None, vision=None):
        # Same positions as make_baseline_loss_fn: lengths window AND labels != -100.
        inputs = batch[:, :-1] if vision is None else vision  # a vision batch runs whole: its last position is dropped
        teacher_inputs = inputs if teacher_view is None else teacher_view.inputs
        steps = mx.arange(1, batch.shape[1])
        mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
        if labels is not None:
            mask = mx.logical_and(mask, _normalize_cce_label_dtype(labels[:, 1:]) != -100)
        if spec.ce_weight:
            return mixed_loss(model, inputs, batch[:, 1:] if labels is None else _normalize_cce_label_dtype(labels[:, 1:]), mask)
        if hidden_route is not None:
            weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
            with teacher_of(model) as teacher:
                teacher_hidden, teacher_head = _head_inputs(teacher, hidden_route[1], teacher_inputs)
            student_hidden, student_head = _head_inputs(model, hidden_route[0], inputs)
            student_hidden = student_hidden[:, :mask.shape[1]]
            teacher_hidden = mx.stop_gradient(aligned(teacher_hidden, teacher_view, mask.shape[1]))
            teacher_head = tuple(mx.stop_gradient(a) for a in teacher_head)
            loss_sum = _hidden_chunked_jsd_sum(beta, temperature, chunk_size, *hidden_route, candidate_k, entropy)
            loss, *_, spread = loss_sum(student_hidden, teacher_hidden, weights, student_head, teacher_head)
            return finish(loss, mask.sum(), spread)
        with teacher_of(model) as teacher:
            teacher_logits = mx.stop_gradient(aligned(forward_logits(teacher, teacher_inputs), teacher_view, mask.shape[1]))
        student_logits = forward_logits(model, inputs)[:, :mask.shape[1]]
        weights = mask.astype(mx.float32) / mx.maximum(mask.sum(), 1)
        loss, _, spread = _chunked_jsd_sum(beta, temperature, int(chunk_size or 0), candidate_k, entropy)(
            student_logits, teacher_logits, weights)
        return finish(loss, mask.sum(), spread)

    def aligned(x, view, width):
        return x[:, :width] if view is None else x[mx.arange(x.shape[0])[:, None], view.align]

    def finish(loss, count, spread):
        if not entropy:
            return loss, count
        return loss, count, mx.stack([mx.stop_gradient(spread), count.astype(mx.float32)])

    entropy = spec.report_entropy
    if vision_labels is not None:
        loss_fn = vision_loss_fn
    if entropy:
        loss_fn._unsloth_preference_metrics = ("entropy",)
        loss_fn._unsloth_preference_denominators = (1,)
        loss_fn._unsloth_preference_stats_width = 2
        # TRL logs the mean of each micro-batch's token mean (evaluation pools the tokens, as for every MLX metric)
        loss_fn._unsloth_micro_batch_stats = lambda toks, stats: mx.stack(
            [mx.where(stats[1] > 0, stats[0] / mx.maximum(stats[1], 1), 0.0), (stats[1] > 0).astype(mx.float32)])
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = hidden_route is not None
    return loss_fn
