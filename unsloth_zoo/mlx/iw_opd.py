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

"""TRL's IWOPDTrainer on MLX: importance-weighted on-policy distillation over the sampled tokens, and the top-k JSD
objective it carries."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .distill import (
    DEFAULT_CHUNK_SIZE,
    _log_prob_divergence,
    _renormalized,
    _support_divergence,
    _with_tail,
    chunks_of,
    row_scores,
    score_rows,
    scored_in_chunks,
    token_log_probs,
)
from .generate import _restore_training_flags, _snapshot_training_flags
from .gold import _POLICY_METRICS, _policy_report, _policy_stats
from .grpo import hf_logits_filter
from .utils import _normalize_mlx_messages

IW_OPD_METRICS = tuple(f"iw_opd/{name}" for name in (
    "mean_advantage", "mean_abs_advantage", "mean_weight", "min_weight", "max_weight"))


def iw_opd_row(tokenizer, messages, max_length, max_prompt_length):
    """(prompt ids, completion ids) as TRL's collator cuts them: the last assistant turn, if any, is the completion."""
    messages = _normalize_mlx_messages(messages, is_vlm = False)
    ends = len(messages) > 1 and messages[-1].get("role") == "assistant"

    def encode(part, **mode):
        text = tokenizer.apply_chat_template(part, tokenize = False, **mode)
        return [int(t) for t in tokenizer.encode(text, add_special_tokens = False)]

    prompt = encode(messages[:-1] if ends else messages, add_generation_prompt = True)
    completion = encode(messages, add_generation_prompt = False)[len(prompt):] if ends else []
    if max_prompt_length is not None and len(prompt) > max_prompt_length:
        left = getattr(tokenizer, "truncation_side", "right") == "left"
        prompt = prompt[-max_prompt_length:] if left else prompt[:max_prompt_length]
    return prompt, completion[:max(0, max_length - len(prompt))] if max_length else completion


def _importance_weights(gaps, rows, count, gamma, epsilon):
    """1 + gamma * (1 - the share of the row's total |gap| already passed): 1 + gamma at a row's first token."""
    size = np.abs(gaps)
    total = np.bincount(rows, weights = size, minlength = count)
    passed = np.cumsum(size, dtype = np.float64) - size
    before = np.concatenate([[0.0], np.cumsum(total)[:-1]])  # rows are laid out one after another
    return 1 + gamma * (1 - (passed - before[rows]) / np.maximum(total, epsilon)[rows])


def _filtered_log_probs(sampling):
    def score(logits, tokens):
        return token_log_probs()(hf_logits_filter(sampling, logits.astype(mx.float32)), tokens)

    return score


def build_iw_opd_loss_fn(teacher_log_probs, student_spec, temperature, gamma, epsilon, chunk_size = DEFAULT_CHUNK_SIZE,
                         sampling = None, noisy = False):
    """TRL's IW-OPD: each sampled token's teacher/student log-ratio, weighted down as its row's discrepancy accumulates,
    is that token's REINFORCE advantage. Mean over completion tokens. With ``sampling`` a rollout's log-probs are those
    after its top-k and top-p, as vLLM reports them to TRL; ``noisy`` training forwards are scored again without noise."""

    def loss_fn(model, batch, lengths, labels = None, view = None):
        inputs = batch if view is None or view.student is None else view.student
        labels = np.array(labels)
        rows, columns = np.nonzero(labels[:, 1:] != -100)
        if not len(rows):
            return mx.zeros(()), mx.array(0), mx.zeros(10)
        tokens, positions = labels[rows, columns + 1], rows * batch.shape[1] + columns
        teacher = np.array(teacher_log_probs(model, inputs, rows, positions, tokens))
        if not np.isfinite(teacher).all():
            raise ValueError(
                "Unsloth: teacher logprobs are missing for required IW-OPD positions: "
                f"{int((~np.isfinite(teacher)).sum())}/{len(teacher)}."
            )
        chunks = chunks_of(positions, tokens, chunk_size = chunk_size)
        read = score_rows(model, student_spec, inputs)
        student = scored_in_chunks(read, student_spec, chunks, token_log_probs(temperature))
        rollout = mx.stop_gradient(student)
        if sampling is not None and view is not None and view.on_policy:  # sampled from the weights scored here
            if noisy:
                flags = _snapshot_training_flags([module for _, module in model.named_modules()])
                try:
                    model.eval()
                    read = score_rows(model, student_spec, inputs)
                    rollout = scored_in_chunks(read, student_spec, chunks, token_log_probs(temperature))
                finally:
                    _restore_training_flags(flags)
            kept = scored_in_chunks(read, student_spec, chunks, _filtered_log_probs(sampling))
            rollout = mx.stop_gradient(mx.where(mx.isfinite(kept), kept, rollout))  # rounding can drop a token at the cutoff
        gaps = teacher - np.array(rollout)
        weights = _importance_weights(gaps, rows, len(labels), gamma, epsilon)
        advantages = weights * gaps
        loss = -(student * mx.array(advantages.astype(np.float32))).mean()
        measured = [advantages.mean(), np.abs(gaps).mean(), weights.mean(), weights.min(), weights.max(), 1.0]
        return loss, mx.array(len(rows)), mx.concatenate([_policy_stats(loss, view), mx.array(np.array(measured, np.float32))])

    def report(summed):
        steps = summed[-1]
        return {**_policy_report(summed), **{name: v / steps for name, v in zip(IW_OPD_METRICS, summed[4:]) if steps > 0}}

    loss_fn._unsloth_preference_metrics = (*_POLICY_METRICS, *IW_OPD_METRICS)
    loss_fn._unsloth_preference_stats_width = 10
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn


def local_token_log_probs(teacher_of, spec, temperature, chunk_size = DEFAULT_CHUNK_SIZE):
    def score(model, batch, _rows, positions, tokens):
        with teacher_of(model) as teacher:
            scored = score_rows(teacher, spec, batch)
        return mx.stop_gradient(scored_in_chunks(
            scored, spec, chunks_of(positions, tokens, chunk_size = chunk_size), token_log_probs(temperature)))

    return score


def server_token_log_probs(server, top_k, temperature):
    def score(_model, batch, rows, positions, _tokens):
        ids, width = np.array(batch), batch.shape[1]
        spans = {row: positions[rows == row] - row * width + 1 for row in dict.fromkeys(rows.tolist())}
        scored = server.sequence_logprobs(
            [ids[row, :span[-1] + 1].tolist() for row, span in spans.items()], [int(span[0]) for span in spans.values()],
            top_k, temperature)
        found = []
        for span, (_, _, own) in zip(spans.values(), scored):
            offsets = span - span[0]
            if offsets[-1] >= len(own):
                raise ValueError(
                    "Unsloth: the teacher server returned fewer completion logprobs than the student completion length; "
                    "IW-OPD requires teacher logprobs for every completion token."
                )
            found.append(np.array(own)[offsets])
        return np.concatenate(found)

    return score


def top_k_divergence(student, teacher, tokens, beta, top_k, add_tail, argmax):
    """TRL's generalized JSD of two rows of logits over a sparse support: the teacher's top-k at beta 0, the student's
    at 1, else both; with top_k 1 and beta > 0 the student's side is the sampled token, or its top one with ``argmax``."""
    student, teacher = nn.log_softmax(student, axis = -1), nn.log_softmax(teacher, axis = -1)
    if not 0 < top_k < student.shape[-1]:
        return _log_prob_divergence(student, teacher, beta)
    top = lambda scores: mx.argpartition(-scores, top_k - 1, axis = -1)[:, :top_k]  # noqa: E731
    held = mx.stop_gradient(student)
    own = tokens[:, None] if top_k == 1 and beta > 0 and not argmax else top(held) if beta > 0 else None
    if beta == 1:
        support = own
    elif beta == 0:
        support = top(teacher)
    else:
        support = mx.concatenate([top(teacher), own], axis = -1)
    valid = mx.ones(support.shape, dtype = mx.bool_)
    if 0 < beta < 1:
        repeated = (own[:, :, None] == support[:, None, :top_k]).any(axis = -1)
        valid = mx.concatenate([valid[:, :top_k], ~repeated], axis = -1)
    student, teacher = (mx.where(valid, mx.take_along_axis(p, support, axis = -1), -mx.inf) for p in (student, teacher))
    if add_tail:
        (student, full), (teacher, _) = _with_tail(student, valid), _with_tail(teacher, valid)
    else:
        student, teacher, full = _renormalized(student, valid), _renormalized(teacher, valid), valid
    return _support_divergence(student, teacher, beta, full).sum(axis = -1)


def build_top_k_loss_fn(teacher_of, student_spec, teacher_spec, temperature, beta, top_k, add_tail, argmax,
                        chunk_size = DEFAULT_CHUNK_SIZE):
    """``top_k_divergence`` against a local teacher, averaged over completion tokens."""

    def loss_fn(model, batch, lengths, labels = None, view = None):
        inputs = batch if view is None or view.student is None else view.student
        labels = np.array(labels)
        rows, columns = np.nonzero(labels[:, 1:] != -100)
        if not len(rows):
            return mx.zeros(()), mx.array(0), mx.zeros(4)
        with teacher_of(model) as teacher:
            teacher_rows, teacher_head = score_rows(teacher, teacher_spec, inputs)
        teacher_rows, teacher_head = mx.stop_gradient(teacher_rows), tuple(mx.stop_gradient(a) for a in teacher_head)

        def score(logits, positions, tokens):
            other = row_scores(teacher_rows[positions], teacher_head, teacher_spec)
            return top_k_divergence(logits / temperature, other / temperature, tokens, beta, top_k, add_tail, argmax)

        positions = rows * batch.shape[1] + columns
        chunks = chunks_of(positions, positions, labels[rows, columns + 1], chunk_size = chunk_size)
        loss = scored_in_chunks(score_rows(model, student_spec, inputs), student_spec, chunks, score).mean()
        return loss, mx.array(len(rows)), _policy_stats(loss, view)

    loss_fn._unsloth_preference_metrics = _POLICY_METRICS
    loss_fn._unsloth_preference_stats_width = 4
    loss_fn._unsloth_preference_report = _policy_report
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn
