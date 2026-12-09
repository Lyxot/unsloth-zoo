# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""REAP expert pruning for MLX MoE models, layer by layer on already-pruned inputs.

Same saliency, selection and calibration as Unsloth's torch ``reap_prune``; MLX installs ship
without torch, so the calibration helpers are restated here."""

import inspect
import json
import os
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

__all__ = ["reap_prune"]

_NUM_EXPERTS_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
_NUM_EXPERTS_MODULE_KEYS = ("num_experts", "n_experts", "n_routed_experts", "num_local_experts")
# Torch reads the raw spellings after the first four through transformers' attribute_map.
_TOP_K_KEYS = (
    "num_experts_per_tok", "top_k", "moe_top_k", "top_k_experts", "moe_topk", "moe_k", "num_experts_per_token",
)
_MTP_KEYS = ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_layers", "mtp_num_hidden_layers")
_ROUTER_ATTRS = ("gate", "router")
_BLOCK_EXPERT_ARRAYS = ("e_score_correction_bias", "expert_bias")
_DEFAULT_DATASET = "mlabonne/open-perfectblend"
REAP_PROVENANCE_FILE = "unsloth_reap.json"
_STATEFUL_LAYERS = (
    "Unsloth: REAP calibrates one decoder layer at a time, so it does not support decoder layers "
    "that hand extra state to the next layer (GLM-5 / HY-V4 sparse-attention top-k indices, ZAYA "
    "router states, Kimi K3 attention residuals)."
)
# mlx-vlm's glm_moe_dsa hands top-k indices on and is refused by the layer-handoff check; mlx-lm's recomputes them.
_REFUSED_MODEL_TYPES = {
    "glm5_next": _STATEFUL_LAYERS,
    "glm5_next_text": _STATEFUL_LAYERS,
    "hy_v4": _STATEFUL_LAYERS,
    "zaya": _STATEFUL_LAYERS,
    "deepseek_v4": "Unsloth: REAP does not support hash-routed MoE layers (fixed token to expert "
    "tables, e.g. DeepSeek-V4), since dropped experts cannot be remapped.",
    # The block output is an exact weighted sum, but of f_j(g_j * x) rather than g_j * f_j(x).
    "llama4": "Unsloth: REAP does not support Llama 4, whose router scales the expert input, so "
    "expert outputs carry no separate router weight to score.",
    "llama4_text": "Unsloth: REAP does not support Llama 4, whose router scales the expert input, so "
    "expert outputs carry no separate router weight to score.",
    # A per-token coefficient scales the whole routed sum, which the probe would fold into g.
    "klear": "Unsloth: REAP does not support Klear, which rescales the routed experts' sum per token, "
    "so the probed weights would not be the router's.",
}
# Power of two: the probe reads router weights scaled by it, exactly in any float dtype.
_PROBE_SCALE = 1024.0
_DEFAULT_CHAT_TEMPLATE = (
    "{% for message in messages %}\n"
    "{% if message['role'] == 'user' %}\n"
    "{{ '<|user|>\n' + message['content'] + eos_token }}\n"
    "{% elif message['role'] == 'system' %}\n"
    "{{ '<|system|>\n' + message['content'] + eos_token }}\n"
    "{% elif message['role'] == 'assistant' %}\n"
    "{{ '<|assistant|>\n'  + message['content'] + eos_token }}\n"
    "{% endif %}\n"
    "{% if loop.last and add_generation_prompt %}\n"
    "{{ '<|assistant|>' }}\n{% endif %}\n{% endfor %}"
)


class _StopForward(Exception):
    pass


def _get(holder, key):
    return holder.get(key) if isinstance(holder, dict) else getattr(holder, key, None)


def _set(holder, key, value):
    if isinstance(holder, dict):
        holder[key] = value
    else:
        setattr(holder, key, value)


def _configs(model):
    """Config holders, text config first: the saved dict and the constructor's args."""
    holders = []
    for base in (getattr(model, "_config", None), getattr(model, "config", None), getattr(model, "args", None)):
        for holder in (_get(base, "text_config") if base is not None else None, base):
            if holder is not None and not isinstance(holder, (str, int, float)) and not any(
                holder is h for h in holders
            ):
                holders.append(holder)
    return holders


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _first_attr(configs, keys, per_layer = False):
    for config in configs:
        for key in keys:
            value = _get(config, key)
            if _is_int(value):
                return value
            if per_layer and isinstance(value, (list, tuple)) and value and all(map(_is_int, value)):
                return max(value)
    return None


def _arrays(module):
    """The module's own arrays (private ones too), by key."""
    return {k: v for k, v in module.items() if isinstance(v, mx.array)}


def _children(module):
    return [(k, v) for k, v in module.items() if isinstance(v, nn.Module)]


def _expert_leading(module, num_experts):
    return any(
        v.ndim == 3 and v.shape[0] == num_experts
        for m in _walk(module)
        for v in _arrays(m).values()
    )


def _stacked_child(module, num_experts):
    try:
        params = [p for p in inspect.signature(module.__call__).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    except (TypeError, ValueError):
        return None
    if len(params) < 3:
        return None
    return next((k for k, c in _children(module) if _expert_leading(c, num_experts)), None)


def _walk(module):
    yield module
    for _, child in module.items():
        children = child if isinstance(child, (list, tuple)) else [child]
        for c in children:
            if isinstance(c, nn.Module):
                yield from _walk(c)


def _moe_parts(module, num_experts):
    """(experts key, experts, router) when ``module`` is a stacked-experts MoE block, else None."""
    router = next(
        (module[a] for a in _ROUTER_ATTRS if isinstance(module.get(a), nn.Module)), None
    )
    if router is None or not any(
        v.shape[0] == num_experts or v.shape[-1] == num_experts
        for m in _walk(router)
        for v in _arrays(m).values()
        if v.ndim
    ):
        return None
    for key, child in _children(module):
        if child is router or key in _ROUTER_ATTRS:
            continue
        if _expert_leading(child, num_experts):
            return key, child, router
    return None


def _layer_moes(layer, num_experts):
    found = []
    for name, module in layer.named_modules():
        parts = _moe_parts(module, num_experts)
        if parts is not None and not any(parts[1] is f[3] for f in found):
            found.append((name, module, parts[0], parts[1], parts[2]))
    return found


def _find_layers(model, num_experts):
    """The decoder layer list holding the MoE blocks."""
    stacks = {}
    for _, module in model.named_modules():
        layers = module.get("layers")
        if not isinstance(layers, list) or not layers or not all(isinstance(l, nn.Module) for l in layers):
            continue
        if any(_layer_moes(layer, num_experts) for layer in layers):
            stacks[id(layers)] = layers
    if len(stacks) > 1:
        raise ValueError(
            "Unsloth: REAP found MoE layers in several decoder stacks (e.g. separate multimodal "
            "decoders); it prunes models with one MoE decoder stack."
        )
    return next(iter(stacks.values()), None)


def _check_weights(experts, router, layer_name):
    for owner, kind in ((experts, "experts"), (router, "router")):
        for m in _walk(owner):
            # Quantized layers pack their weights into integers.
            for v in _arrays(m).values():
                if not mx.issubdtype(v.dtype, mx.floating) or v.dtype.size < 2:
                    raise RuntimeError(
                        f"Unsloth: REAP needs 16-bit or 32-bit MoE weights, but {layer_name} {kind} "
                        f"holds {v.dtype} (quantized?). Load an unquantized checkpoint with "
                        "`load_in_4bit = False`, then run REAP."
                    )


def _text_tokenizer(tokenizer):
    """The HF tokenizer behind mlx-lm's TokenizerWrapper or a processor."""
    inner = getattr(tokenizer, "_tokenizer", None)
    if callable(inner):   # not a fast tokenizer's Rust backend
        tokenizer = inner
    from transformers import ProcessorMixin

    return tokenizer.tokenizer if isinstance(tokenizer, ProcessorMixin) else tokenizer


def _row_text(row, chat):
    if "text" in row and isinstance(row["text"], str):
        return row["text"]
    messages = row.get("messages", row.get("conversations"))
    if not isinstance(messages, list):
        raise ValueError(
            "Unsloth: each REAP calibration row needs `input_ids`, `text`, `messages` or "
            f"`conversations`; got columns {list(row)}."
        )
    messages = [
        {
            "role": {"human": "user", "gpt": "assistant"}.get(
                m.get("role", m.get("from")), m.get("role", m.get("from"))
            ),
            "content": m.get("content", m.get("value")),
        }
        for m in messages
    ]
    kwargs = {} if getattr(chat, "chat_template", None) else {"chat_template": _DEFAULT_CHAT_TEMPLATE}
    return chat.apply_chat_template(messages, tokenize = False, add_generation_prompt = False, **kwargs)


def _resolve_dataset(dataset, tokenizer):
    if isinstance(dataset, dict):
        if "train" in dataset or len(dataset) == 1:
            dataset = dataset["train"] if "train" in dataset else next(iter(dataset.values()))
        else:
            raise ValueError(
                f"Unsloth: REAP got a dataset with the splits {sorted(dataset)}; pass one of them, "
                "e.g. `dataset['validation']`."
            )
    if (dataset is None or isinstance(dataset, str)) and tokenizer is None:
        raise ValueError("Unsloth: REAP needs a tokenizer unless the dataset has `input_ids`.")
    return dataset


def _calibration_ids(dataset, tokenizer, num_samples, max_seq_length):
    """Token id lists, truncated to ``max_seq_length`` like llm-compressor's tokenize step."""
    text_tokenizer = _text_tokenizer(tokenizer) if tokenizer is not None else None
    chat = tokenizer if getattr(tokenizer, "chat_template", None) else text_tokenizer
    if dataset is None:
        dataset = _DEFAULT_DATASET
    if isinstance(dataset, str):
        from datasets import load_dataset
        dataset = load_dataset(dataset, split = "train", streaming = True)
    ids = []
    for row in dataset:
        if len(ids) >= num_samples:
            break
        if isinstance(row, str):
            row = {"text": row}
        elif isinstance(row, (list, tuple)):
            row = {"input_ids": row}
        if "input_ids" in row:
            sample = list(row["input_ids"])
            mask = row.get("attention_mask")
            if mask is not None:
                sample = [t for t, m in zip(sample, list(mask)) if m]
            sample = sample[:max_seq_length]
        else:
            if tokenizer is None:
                raise ValueError("Unsloth: REAP needs a tokenizer unless the dataset has `input_ids`.")
            sample = text_tokenizer(
                _row_text(row, chat), truncation = True, max_length = max_seq_length
            )["input_ids"]
        if len(sample):
            ids.append([int(t) for t in sample])
    if not ids:
        raise ValueError("Unsloth: REAP got no calibration samples from the dataset.")
    return ids


def _batches(ids, max_batch_tokens, pad_id):
    """Right padding cannot change causal outputs, so no attention mask; saliency masks pads."""
    order = sorted(range(len(ids)), key = lambda i: -len(ids[i]))
    batches, current = [], []
    for i in order:
        width = len(ids[current[0]]) if current else len(ids[i])
        if current and (len(current) + 1) * width > max_batch_tokens:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    out = []
    for batch in batches:
        width = len(ids[batch[0]])
        input_ids = np.full((len(batch), width), pad_id, dtype = np.int32)
        valid = np.zeros((len(batch), width), dtype = bool)
        for row, i in enumerate(batch):
            input_ids[row, : len(ids[i])] = ids[i]
            valid[row, : len(ids[i])] = True
        out.append((mx.array(input_ids), valid.reshape(-1)))
    return out


def _hidden(out):
    return out[0] if isinstance(out, (tuple, list)) else out


def _snapshot(value):
    """What a layer was called with, by array identity. Objects that cannot be compared this way
    (Kimi K3's attention residual blocks) are state the layers share."""
    if isinstance(value, mx.array):
        return id(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (tuple, list)):
        return tuple(map(_snapshot, value))
    if isinstance(value, dict):
        return tuple((k, _snapshot(v)) for k, v in value.items())
    raise ValueError(_STATEFUL_LAYERS)


def _arrays_in(values):
    for value in values:
        if isinstance(value, mx.array):
            yield value
        elif isinstance(value, (tuple, list)):
            yield from _arrays_in(value)
        elif isinstance(value, dict):
            yield from _arrays_in(value.values())


class _CaptureLayer:
    """Stands in for a decoder layer while the stack runs once: records its inputs and runs the real
    layer, so stacks that unpack extra outputs (HunYuan's shared KV) keep working; attribute reads
    (layer types, masks) go to the real layer."""

    def __init__(self, layer, index, capture):
        self._layer, self._index, self._capture = layer, index, capture

    def __getattr__(self, name):
        return getattr(self._layer, name)

    def __call__(self, *args, **kwargs):
        if args:
            hidden, args = args[0], args[1:]
        else:
            key = next(k for k in ("x", "hidden_states", "h", "inputs") if k in kwargs)
            hidden = kwargs.pop(key)
        capture = self._capture
        if self._index == 0:
            capture["first"] = hidden
        capture["inputs"][self._index] = (tuple(args), kwargs)
        capture["snapshots"][self._index] = _snapshot((args, kwargs))
        capture["alive"].extend(_arrays_in((args, kwargs)))
        # An earlier layer's extra output reaching this one would be stale once that layer is pruned.
        handed = capture["handed"]
        if any(id(a) in handed for a in _arrays_in((args, kwargs))):
            raise ValueError(_STATEFUL_LAYERS)
        if self._index == len(capture["inputs"]) - 1:
            raise _StopForward
        out = self._layer(hidden, *args, **kwargs)
        if isinstance(out, (tuple, list)):
            passed = {id(a) for a in _arrays_in((args, kwargs))}
            handed.update((id(a), a) for a in _arrays_in(out[1:]) if id(a) not in passed)
        return out


def _text_forward(model, input_ids):
    # mlx-vlm wrappers such as Mistral 3 take pixel_values and mask positionally.
    try:
        params = inspect.signature(model.__call__).parameters.values()
    except (TypeError, ValueError):
        params = ()
    images = {p.name: None for p in params if p.name in ("pixel_values", "mask") and p.default is p.empty}
    return model(input_ids, **images)


def _capture_inputs(model, layers, input_ids):
    """Embedding output and per-layer call arguments. The whole model runs, since VLM wrappers
    compute position ids (M-RoPE) above the decoder stack."""
    capture = {"first": None, "inputs": [None] * len(layers), "snapshots": [None] * len(layers),
               "handed": {}, "alive": []}
    originals = list(layers)
    for i, layer in enumerate(originals):
        layers[i] = _CaptureLayer(layer, i, capture)
    try:
        _text_forward(model, input_ids)
    except _StopForward:
        pass
    finally:
        layers[:] = originals
    if capture["first"] is None or any(c is None for c in capture["inputs"]):
        raise ValueError(_STATEFUL_LAYERS)
    # A list or dict a later layer wrote into (Mistral Large 4's shared latents) would be replayed
    # with values computed from unpruned layers.
    if any(_snapshot(c) != s for c, s in zip(capture["inputs"], capture["snapshots"])):
        raise ValueError(_STATEFUL_LAYERS)
    return capture["first"], capture["inputs"]


class _Recorder(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self._experts = experts
        self._seen = None

    def __call__(self, x, indices, *args, **kwargs):
        y = self._experts(x, indices, *args, **kwargs)
        self._seen = (indices, y)
        return y


class _Probe(nn.Module):
    """Unit (or zero) per-slot expert outputs: the block's output then holds its router weights."""

    def __init__(self, width, scale):
        super().__init__()
        self._width, self._scale = width, scale

    def __call__(self, x, indices, *args, **kwargs):
        k = indices.shape[-1]
        unit = mx.eye(k, self._width, dtype = mx.float32) * self._scale
        return mx.broadcast_to(unit, (*indices.shape, self._width))


class _BlockTap(nn.Module):
    """Replaces an MoE block for the scoring pass: records ``g * ||f||`` per routed (token, slot)
    and stops the layer. ``g`` is read by running the block with probe expert outputs, which is
    exact when the block returns ``rest + sum_k g_k * f_k``; that identity is checked per batch."""

    def __init__(self, block, key, num_experts, block_name, normalized = False):
        super().__init__()
        self._block, self._key, self._block_name = block, key, block_name
        self._normalized = normalized
        self._sums = [np.inf, -np.inf, 0.0, 0]   # min, max, total, count of the per-token sums
        self._experts = block[key]
        self.num_experts = num_experts
        self.valid = None
        self.total = np.zeros(num_experts, dtype = np.float64)
        self.count = np.zeros(num_experts, dtype = np.float64)

    def _run(self, experts, x, args, kwargs):
        setattr(self._block, self._key, experts)
        try:
            return _hidden(self._block(x, *args, **kwargs))
        finally:
            setattr(self._block, self._key, self._experts)

    def _refuse(self, why):
        raise ValueError(
            f"Unsloth: REAP cannot score {self._block_name}: {why}. It supports MoE blocks that "
            "return a router-weighted sum of the stacked experts' outputs."
        )

    def __call__(self, x, *args, **kwargs):
        recorder = _Recorder(self._experts)
        out = self._run(recorder, x, args, kwargs)
        if recorder._seen is None:
            self._refuse("its forward never calls the stacked experts module")
        indices, y = recorder._seen
        k = indices.shape[-1]
        width = out.shape[-1]
        if y.shape != (*indices.shape, width):
            self._refuse(
                f"the experts return {tuple(y.shape)} for indices {tuple(indices.shape)} and a "
                f"block output width {width}, not one output per routed slot"
            )
        if width < k:
            self._refuse("the hidden size is below top_k")
        probed = self._run(_Probe(width, _PROBE_SCALE), x, args, kwargs)
        rest = self._run(_Probe(width, 0.0), x, args, kwargs)
        out, probed, rest = (a.astype(mx.float32).reshape(-1, width) for a in (out, probed, rest))
        indices = indices.reshape(-1, k)
        y = y.astype(mx.float32).reshape(-1, k, width)
        if out.shape[0] != indices.shape[0]:
            self._refuse("its output tokens do not line up with the routed tokens")
        gate = (probed[:, :k] - rest[:, :k]) / _PROBE_SCALE
        routed = (gate[..., None] * y).sum(axis = 1)
        error = mx.linalg.norm(out - rest - routed)
        bound = 2e-2 * mx.linalg.norm(out - rest) + 2**-7 * mx.linalg.norm(out) + 1e-6
        norms = mx.sqrt((y * y).sum(axis = -1))
        mask = mx.ones(indices.shape, dtype = mx.float32)
        if self.valid is not None and self.valid.size == indices.shape[0]:
            mask = mx.broadcast_to(mx.array(self.valid, dtype = mx.float32)[:, None], indices.shape)
        flat = indices.reshape(-1).astype(mx.int32)
        total = mx.zeros(self.num_experts, dtype = mx.float32).at[flat].add((gate * norms * mask).reshape(-1))
        count = mx.zeros(self.num_experts, dtype = mx.float32).at[flat].add(mask.reshape(-1))
        mx.eval(error, bound, total, count)
        if not error.item() <= bound.item():
            self._refuse(
                "its output is not the router-weighted sum of the expert outputs "
                f"(residual {error.item():.3g} against {bound.item():.3g})"
            )
        if self._normalized:
            # The top-k weights the config renormalizes sum to one constant (any routed scaling) per
            # token; pooled across batches, which may hold one token each.
            sums = np.array((gate * mask).sum(axis = 1))[np.array(mask[:, 0]) > 0]
            lo, hi, acc, n = self._sums
            if sums.size:
                lo, hi, acc, n = min(lo, sums.min()), max(hi, sums.max()), acc + sums.sum(), n + sums.size
                self._sums = [lo, hi, acc, n]
            if n > 1 and hi - lo > 5e-2 * abs(acc / n):
                raise ValueError(
                    f"Unsloth: REAP cannot prune {self._block_name} on MLX: the config sets "
                    "`norm_topk_prob = true`, but the MLX router does not renormalize its top-k weights "
                    "(mlx-lm's own loader builds Qwen2-MoE and HunYuan that way), so it would score other "
                    "weights than the checkpoint uses. Load it with Unsloth's `from_pretrained`."
                )
        self.total += np.array(total, dtype = np.float64)
        self.count += np.array(count, dtype = np.float64)
        raise _StopForward

    def mean(self):
        return self.total / np.maximum(self.count, 1.0)


def _retained(saliency, n_drop, n_drop_per_group, n_group):
    """Experts kept after dropping the lowest saliency ones (per group for group-limited routers)."""
    num_experts = saliency.shape[0]
    if n_drop_per_group is None:
        drop = set(np.argsort(saliency, kind = "stable")[:n_drop].tolist())
        return [i for i in range(num_experts) if i not in drop]
    group_size = num_experts // n_group
    kept = []
    for g in range(n_group):
        lo = g * group_size
        part = saliency[lo : lo + group_size]
        drop = {lo + int(i) for i in np.argsort(part, kind = "stable")[:n_drop_per_group]}
        kept.extend(i for i in range(lo, lo + group_size) if i not in drop)
    return kept


def _is_property(module, key):
    return isinstance(getattr(type(module), key, None), property)


def _prune_block(block, experts, router, retained, num_experts):
    index = mx.array(retained, dtype = mx.int32)
    kept = len(retained)
    # Experts on dim 0; per expert router arrays (dim 0 or -1); block routing biases, incl. ERNIE's moe_statics.
    targets = [(m, False, None) for m in _walk(experts)]
    targets += [(m, True, None) for m in _walk(router)]
    seen = {id(m) for m, _, _ in targets}
    targets += [(m, True, _BLOCK_EXPERT_ARRAYS) for m in _walk(block) if id(m) not in seen]
    for module, last_axis, only in targets:
        for name, value in _arrays(module).items():
            if only is not None and name not in only or not value.ndim:
                continue
            if value.shape[0] == num_experts:
                module[name] = mx.take(value, index, axis = 0)
            elif last_axis and value.shape[-1] == num_experts:
                module[name] = mx.take(value, index, axis = -1)
    for module in (*_walk(experts), *_walk(router), block):
        for key in _NUM_EXPERTS_MODULE_KEYS:
            if _is_property(module, key):
                continue
            if getattr(module, key, None) == num_experts and _is_int(getattr(module, key)):
                setattr(module, key, kept)
    mx.eval(block.parameters())


def _asks_normalized(model, configs):
    """The checkpoint's norm_topk_prob: some ModelArgs drop it, so the raw config the loader keeps comes first."""
    raw = getattr(model, "_config", None)
    if isinstance(raw, dict):
        text = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {}
        return bool(raw.get("norm_topk_prob") or text.get("norm_topk_prob"))
    return any(not isinstance(c, dict) and bool(getattr(c, "norm_topk_prob", False)) for c in configs)


def _restore_modes(modes):
    # Parent first, so each child's own call undoes its parent's recursion.
    for module, training in modes:
        module.train(training)


def _parallel_layout(model):
    """Unsloth's loader marks a distributed load; mlx-lm's own pipeline() / shard() leave a pipeline
    size or a distributed group on the modules."""
    mode = getattr(model, "_unsloth_mlx_distributed_parallel_mode", None)
    if mode:
        return mode
    for _, module in model.named_modules():
        if getattr(module, "pipeline_size", 1) > 1:
            return "pipeline"
        for key in ("group", "sharding_group"):
            size = getattr(getattr(module, key, None), "size", None)
            if callable(size) and size() > 1:
                return "tensor"
    return None


def _check_causal(model, sample):
    """Calibration pads on the right, which only a causal model ignores: changing the last token
    must leave every earlier position's logits alone (LLaDA2 or Privacy Filter attend both ways)."""
    ids = [int(t) for t in sample[:16]]
    if len(ids) < 2:
        return
    other = ids[0] if ids[0] != ids[-1] else (ids[-1] - 1 if ids[-1] > 0 else 1)
    logits = []
    for row in (ids, ids[:-1] + [other]):
        out = _text_forward(model, mx.array([row]))
        out = getattr(out, "logits", out)
        logits.append((out[0] if isinstance(out, (tuple, list)) else out)[:, :-1].astype(mx.float32))
    if not mx.allclose(*logits, rtol = 1e-3, atol = 1e-4).item():
        raise ValueError(
            "Unsloth: REAP supports causal language models, not bidirectional or diffusion ones."
        )


def _has_lora(model):
    return any(hasattr(m, "fuse") for _, m in model.named_modules())


def reap_prune(
    model,
    tokenizer = None,
    sparsity = 0.25,
    dataset = None,
    num_calibration_samples = 512,
    max_seq_length = 2048,
    max_batch_tokens = 16384,
    report_path = None,
    save_directory = None,
):
    """Prune ``sparsity`` of the routed experts in every MoE layer of an MLX model with REAP, in place.

    Mirrors Unsloth's torch ``reap_prune`` (llm-compressor's ``REAPPruningModifier``): saliency
    ``S_j = mean(g_j * ||f_j||)`` over the tokens routed to expert ``j``, the lowest ``sparsity``
    dropped per layer (per router group for group-limited routers), calibrated layer by layer on
    the already-pruned layers' outputs.

    Args:
        model: an unquantized MLX MoE model, before ``get_peft_model`` or after fusing its adapters.
        tokenizer: tokenizer (or processor) used to format and tokenize calibration text.
        sparsity: fraction of experts removed per MoE layer, in (0, 1).
        dataset: Hugging Face dataset name, ``datasets`` dataset, or list of strings / token id lists.
            Defaults to ``mlabonne/open-perfectblend``.
        num_calibration_samples, max_seq_length, max_batch_tokens: calibration size per row / batch.
        report_path: optional ``.json`` file for ``{layer name: [kept expert ids]}``.
        save_directory: also save the pruned model (and tokenizer) here, and make later saves read
            their source files from it.

    Returns:
        The pruned model; its config carries the new expert count.
    """
    if not 0.0 < float(sparsity) < 1.0:
        raise ValueError(f"Unsloth: REAP sparsity must be in (0, 1), got {sparsity}.")
    raise_if_partial_reap(model)
    if _has_lora(model):
        raise RuntimeError(
            "Unsloth: run REAP on the base model before `get_peft_model`, or fuse the LoRA "
            "adapters first (`unsloth_zoo.mlx.utils.fuse_lora_adapters(model)`)."
        )
    from .loader import _refuse_offloaded
    from .utils import _refuse_foreign_weights

    _refuse_offloaded(model, "REAP pruning", needs_vision = False)
    if save_directory is not None:
        _refuse_foreign_weights(save_directory)   # before pruning, so a refused folder leaves the model intact
    layout = _parallel_layout(model)
    if layout:
        # Each rank holds a slice of the experts or of the layers.
        raise RuntimeError(
            f"Unsloth: REAP does not support {layout} parallel models. Load the model on one "
            "device to prune it."
        )
    if getattr(model, "vllm_engine", None) is not None:
        raise RuntimeError(
            "Unsloth: REAP cannot update the attached vLLM engine. Load the model without "
            "`fast_inference = True` to prune it."
        )
    configs = _configs(model)
    for config in configs:
        refusal = _REFUSED_MODEL_TYPES.get(str(_get(config, "model_type") or "").lower())
        if refusal:
            raise ValueError(refusal)
        if _get(config, "use_bidirectional_attention") == "all" or str(
            _get(config, "model_type") or ""
        ).startswith("diffusion"):
            raise ValueError(
                "Unsloth: REAP supports causal language models, not bidirectional or diffusion ones."
            )
        if _get(config, "zero_expert_num"):
            raise ValueError("Unsloth: REAP does not support MoE routers with zero (identity) experts.")
        if (_get(config, "model_type") == "ernie4_5_moe" and _get(config, "moe_use_aux_free")
                and not any("moe_statics" in m for _, m in model.named_modules())):
            raise ValueError(
                "Unsloth: REAP cannot prune this ERNIE 4.5 MoE model: it was built without the "
                "`moe_statics` routing bias its router selects experts with (`moe_use_aux_free`), as "
                "mlx-lm's own loader builds it. Load it with Unsloth's `from_pretrained`."
            )
    normalized = _asks_normalized(model, configs)
    num_experts = _first_attr(configs, _NUM_EXPERTS_KEYS)
    top_k = _first_attr(configs, _TOP_K_KEYS, per_layer = True)
    if num_experts is None or top_k is None:
        raise ValueError("Unsloth: REAP needs an MoE model with an expert count and top_k in its config.")
    n_group = _first_attr(configs, ("n_group", "num_expert_group"))
    topk_group = _first_attr(configs, ("topk_group", "top_k_group"))
    if n_group is not None and n_group > 1 and topk_group is None:
        raise ValueError(
            f"Unsloth: REAP found n_group = {n_group} but no topk_group in the config, so it cannot "
            "prune per router group."
        )
    if n_group is None or n_group <= 1 or topk_group is None:
        n_group = topk_group = None

    if (repack := sys.modules.get(f"{__package__}.repack")) is not None:
        repack.restore_model(model)   # Fast Verify layouts hold the expert stacks in another form
    layers = _find_layers(model, num_experts)
    if layers is None:
        raise RuntimeError(
            "Unsloth: REAP found no MoE layers with stacked experts (a SwitchGLU / experts module "
            f"with {num_experts} experts next to a `gate` / `router`)."
        )
    layer_names = {id(m): n for n, m in model.named_modules()}
    for layer in layers:
        moes = _layer_moes(layer, num_experts)
        if len(moes) > 1:
            raise ValueError(
                "Unsloth: REAP supports one MoE block per decoder layer; "
                f"{layer_names[id(layer)]} has {len(moes)} (e.g. separate text and vision experts)."
            )
        if moes:
            if not moes[0][0] and _stacked_child(moes[0][3], num_experts) is None:
                raise ValueError(
                    f"Unsloth: REAP cannot score {layer_names[id(layer)]}: its router and experts sit "
                    "on the decoder layer itself and its experts module does not take the router's weights."
                )
            _check_weights(moes[0][3], moes[0][4], layer_names[id(moes[0][1])])

    n_drop = int(num_experts * float(sparsity))
    if n_drop == 0:
        raise ValueError(
            f"Unsloth: REAP sparsity={sparsity} drops 0 of {num_experts} experts; raise the sparsity."
        )
    n_drop_per_group = None
    if n_group is not None:
        if num_experts % n_group:
            raise ValueError(f"Unsloth: {num_experts} experts are not divisible by n_group={n_group}.")
        n_drop_per_group = round(n_drop / n_group)
        if n_drop_per_group == 0:
            raise ValueError(
                f"Unsloth: REAP sparsity={sparsity} drops 0 experts per router group "
                f"({num_experts // n_group} experts in each of {n_group} groups); raise the sparsity."
            )
        if n_drop_per_group * n_group != n_drop:
            print(
                f"Unsloth: REAP group-limited routing drops {n_drop_per_group} experts per group, "
                f"{n_drop_per_group * n_group} in total instead of {n_drop}."
            )
        n_drop = n_drop_per_group * n_group
        if num_experts // n_group - n_drop_per_group < 2:
            raise ValueError(
                f"Unsloth: REAP sparsity={sparsity} leaves fewer than 2 experts in each of the "
                f"{n_group} router groups; lower the sparsity."
            )
        available = topk_group * (num_experts // n_group - n_drop_per_group)
    else:
        available = num_experts - n_drop
    if top_k > available:
        raise ValueError(
            f"Unsloth: REAP sparsity={sparsity} is too aggressive: the router picks top_k={top_k} "
            f"experts per token but only {available} would stay reachable. Lower the sparsity."
        )
    kept_count = num_experts - n_drop
    if kept_count < 2:
        # Families such as HunYuan rebuild a one-expert config as a dense MLP, so it could not reload.
        raise ValueError(
            f"Unsloth: REAP sparsity={sparsity} leaves fewer than 2 of {num_experts} experts; "
            "lower the sparsity."
        )

    text_tokenizer = _text_tokenizer(tokenizer) if tokenizer is not None else None
    pad_id = 0
    if text_tokenizer is not None:
        pad_id = getattr(text_tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(text_tokenizer, "eos_token_id", None) or 0
    dataset = _resolve_dataset(dataset, tokenizer)
    ids = _calibration_ids(dataset, tokenizer, num_calibration_samples, max_seq_length)
    batches = _batches(ids, max(max_batch_tokens, max(len(x) for x in ids)), pad_id)
    n_tokens = sum(len(x) for x in ids)

    report, saliencies = {}, {}
    pruning = None
    modes = [(m, m.training) for _, m in model.named_modules()]
    model.eval()
    start = time.time()
    try:
        _check_causal(model, max(ids, key = len))   # no padding when even the longest row is one token
        hidden, args_per_batch, valid_per_batch = [], [], []
        for input_ids, valid in batches:
            h, captured = _capture_inputs(model, layers, input_ids)
            mx.eval(h)
            hidden.append(h)
            args_per_batch.append(captured)
            valid_per_batch.append(valid)
        print(
            f"Unsloth: REAP pruning {n_drop} of {num_experts} experts per MoE layer "
            f"({len(ids)} samples, {n_tokens} tokens, {len(batches)} batches, hidden {hidden[0].shape[-1]})."
        )
        for index, layer in enumerate(layers):

            def run(b, h):
                args, kwargs = args_per_batch[b][index]
                return _hidden(layer(h, *args, **kwargs))

            moes = _layer_moes(layer, num_experts)
            if moes:
                path, block, key, experts, router = moes[0]
                block_name = layer_names[id(block)]
                if path:
                    parent, _, attr = path.rpartition(".")
                    parent, tapped = layer if not parent else dict(layer.named_modules())[parent], block
                    tap = _BlockTap(block, key, num_experts, block_name, normalized)
                else:
                    # Gemma 4: experts(x, indices, weights) returns the weighted sum, so it is the block to tap.
                    parent, attr, tapped = layer, key, experts
                    tap = _BlockTap(experts, _stacked_child(experts, num_experts), num_experts, block_name, normalized)
                setattr(parent, attr, tap)
                try:
                    for b in range(len(batches)):
                        tap.valid = valid_per_batch[b]
                        try:
                            run(b, hidden[b])
                        except _StopForward:
                            pass
                finally:
                    setattr(parent, attr, tapped)
                if not tap.count.sum():
                    raise RuntimeError(f"Unsloth: REAP saw no tokens reach {block_name}'s experts.")
                scores = tap.mean()
                saliencies[block_name] = scores.tolist()
                retained = _retained(scores, n_drop, n_drop_per_group, n_group)
                assert len(retained) == kept_count
                model._unsloth_reap_saved = None
                pruning = block_name
                _prune_block(block, experts, router, retained, num_experts)
                report[block_name] = retained
                pruning = None
            for b in range(len(batches)):
                hidden[b] = run(b, hidden[b])
                mx.eval(hidden[b])
            print(f"Unsloth: REAP layer {index + 1}/{len(layers)} done ({time.time() - start:.1f}s).")
    except BaseException:
        if report or pruning is not None:
            partial = dict(report)
            if pruning is not None:
                partial.setdefault(pruning, [])
            model._unsloth_reap_report = partial
            model._unsloth_reap_partial = True
            model._unsloth_reap_saved = None
            print(
                f"Unsloth: REAP stopped after pruning {len(report)} MoE layers, so the model now mixes "
                "pruned and unpruned layers. Reload it before running REAP again."
            )
        raise
    finally:
        _restore_modes(modes)

    for config in configs:
        for key in _NUM_EXPERTS_KEYS:
            if _get(config, key) == num_experts:
                _set(config, key, kept_count)
        for key in _MTP_KEYS:
            value = _get(config, key)
            if _is_int(value) and value > 0:
                _set(config, key, 0)
                print(f"Unsloth: REAP set {key} = 0, since the MTP layers keep the old expert count.")
    for _, module in model.named_modules():
        for key in _NUM_EXPERTS_MODULE_KEYS:
            if not _is_property(module, key) and getattr(module, key, None) == num_experts:
                setattr(module, key, kept_count)
    model._unsloth_reap_report = report
    model._unsloth_reap_saliency = saliencies
    model._unsloth_reap_source = _public_source(getattr(model, "_hf_repo", None) or getattr(model, "_src_path", None))
    if save_directory is not None:
        from .utils import save_merged_model

        save_directory = os.path.abspath(save_directory)
        try:
            save_merged_model(model, tokenizer, save_directory)
        finally:
            _restore_modes(modes)   # the merged save switches the model to eval
        # Later saves, merges and adapters build on the pruned copy, as torch repoints _name_or_path.
        model._src_path = model._hf_repo = save_directory
        model._unsloth_base_revision = model._unsloth_base_commit_hash = None
    model._unsloth_reap_saved = save_directory
    if report_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok = True)
        with open(report_path, "w", encoding = "utf-8") as f:
            json.dump(report, f)
    print(
        f"Unsloth: REAP kept {kept_count} of {num_experts} experts in {len(report)} MoE layers "
        f"in {time.time() - start:.1f}s."
    )
    return model


def _public_source(source):
    """A Hub id as is; a local path by its folder name only, since the saved folder may be pushed."""
    path = str(source or "")
    if path and (os.path.isabs(path) or os.path.exists(path) or path.startswith((".", "~")) or path.count("/") > 1):
        return os.path.basename(os.path.normpath(path))
    return source


def write_reap_provenance(model, path):
    """Every merged save records a pruned model's kept experts, from its prune or the folder it was loaded from."""
    from .utils import _asset_link_stays_in_the_model

    report = getattr(model, "_unsloth_reap_report", None)
    src = getattr(model, "_unsloth_reap_source", None) if report else getattr(model, "_src_path", None)
    if report:
        record = json.dumps({"source_model": _public_source(src), "kept_experts": report}, indent = 1).encode()
    else:
        loaded = Path(str(src), REAP_PROVENANCE_FILE) if src else None
        keep = loaded is not None and loaded.is_file() and _asset_link_stays_in_the_model(loaded, src)
        record = loaded.read_bytes() if keep else None
    target = Path(path, REAP_PROVENANCE_FILE)
    target.unlink(missing_ok = True)   # never written through a link
    if record is not None:
        target.write_bytes(record)


def raise_if_unsaved_reap(model):
    """Adapters record the base checkpoint, which keeps every expert after an in-memory prune."""
    if getattr(model, "_unsloth_reap_report", None) and not getattr(model, "_unsloth_reap_saved", None):
        raise RuntimeError(
            "Unsloth: this model was REAP pruned in memory only, but LoRA adapters would point at "
            f"the base checkpoint `{getattr(model, '_hf_repo', None) or getattr(model, '_src_path', None)}`, "
            'which still has every expert. Call `reap_prune(..., save_directory = "pruned_model")` '
            "(or save the pruned model and load it again) before `get_peft_model`."
        )


def raise_if_partial_reap(model):
    if getattr(model, "_unsloth_reap_partial", False):
        raise RuntimeError(
            "Unsloth: an earlier REAP run stopped after pruning some layers, so the model mixes "
            "pruned and unpruned layers and its config no longer matches them; reload the model."
        )


def raise_if_local_reap_base(model):
    """An adapter pushed against a pruned base that exists only in a local folder cannot be loaded elsewhere."""
    base = str(getattr(model, "_hf_repo", None) or "")
    if getattr(model, "_unsloth_reap_saved", None) or os.path.isfile(os.path.join(base, REAP_PROVENANCE_FILE)):
        raise RuntimeError(
            "Unsloth: this adapter's base is a REAP pruned model saved to a local folder, so a pushed "
            "adapter could not be loaded anywhere else. Nothing was uploaded. Push the pruned base to "
            "the Hub first and load it from there before finetuning, or push a merged model "
            '(`save_method = "merged_16bit"`).'
        )
