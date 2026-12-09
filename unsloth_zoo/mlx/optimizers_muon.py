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

"""Muon as core Unsloth runs it on CUDA (unsloth/optimizers/muon.py): Newton-Schulz orthogonalized momentum on 2-D
weights and per expert on 3-D stacks, learning rate scaled by adjust_lr_fn, AdamW on everything else. Weight decay
is left to the trainer."""

import math
import os

import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map_with_path

__all__ = ["Muon", "muon_adamw_paths", "muon_fused_blocks", "muon_kwargs_from_optim_args"]

ADJUST_LR_FNS = ("original", "match_rms_adamw", "match_rms_adamw_unit", "spectral_unclamped")
_ADAMW_NAME_HINTS = ("embed", "lm_head", "wte", "wpe", "modules_to_save")
# CUDA-only kernel knobs: validated as on CUDA and ignored, so a CUDA optim_args string runs unchanged.
_CUDA_ONLY_BOOL_KEYS = ("batched", "ns_fp16_accumulate", "distributed_ns", "momentum_8bit")
_BOOL_KEYS = ("nesterov", "split_fused", *_CUDA_ONLY_BOOL_KEYS)
_NS_DTYPES = ("bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "auto")


def muon_kwargs_from_optim_args(optim_args):
    out = {}
    for item in str(optim_args or "").replace(" ", "").split(","):
        key, _, value = item.partition("=")
        if not key or key == "unsloth_muon":
            continue
        if key in _BOOL_KEYS and value.lower() not in ("true", "1", "yes", "false", "0", "no"):
            raise ValueError(f"Unsloth: optim = 'muon' optim_args {key}={value!r} is not a boolean. "
                             "Use true / false, 1 / 0 or yes / no.")
        if key == "ns_dtype" and value.lower() not in _NS_DTYPES:
            raise ValueError(f"Unsloth: optim = 'muon' optim_args ns_dtype={value!r} is not bf16, fp16, fp32 or auto.")
        if key == "ns_dtype" or key in _CUDA_ONLY_BOOL_KEYS:
            continue
        if key == "momentum":
            out[key] = float(value)
        elif key == "ns_steps":
            out[key] = int(value)
        elif key in ("nesterov", "split_fused"):
            out[key] = value.lower() in ("true", "1", "yes")
        elif key == "adjust_lr_fn":
            out[key] = "original" if value.lower() in ("", "none") else value
        else:
            raise ValueError(
                f"Unsloth: optim = 'muon' does not understand optim_args key {key!r}. "
                "Supported on MLX: momentum, nesterov, ns_steps, adjust_lr_fn, split_fused."
            )
    return out


def muon_adamw_paths(model):
    """Embeddings, output heads (a Linear as wide as the vocabulary) and norms' own weights, whatever the model names
    them: core Unsloth's Muon finds these by module type and get_output_embeddings, so mlx-lm's `output` heads go to
    AdamW too. The vocabulary is the largest embedding, not a position table."""
    import mlx.nn as nn

    modules = model.named_modules()
    embeddings = (nn.Embedding, nn.QuantizedEmbedding)
    vocab = max((m.weight.shape[0] for _, m in modules if isinstance(m, embeddings)), default=None)
    keep = lambda m: isinstance(m, embeddings) or "norm" in type(m).__name__.lower() or (
        isinstance(m, (nn.Linear, nn.QuantizedLinear)) and m.weight.shape[0] == vocab)
    return frozenset(f"{name}.{key}" if name else key for name, m in modules if keep(m)
                     for key, value in m.parameters().items() if isinstance(value, mx.array))


def muon_fused_blocks(model):
    """Where core Unsloth's Muon splits the rows of a weight that fuses several projections, by parameter path."""
    blocks = {}
    if os.environ.get("UNSLOTH_MUON_SPLIT_FUSED", "1").strip().lower() in ("0", "false", "no", "off"):
        return blocks
    attrs = ("qkv_proj", "gate_up_proj", "kv_a_proj_with_mqa", "in_proj_qkv")
    if os.environ.get("UNSLOTH_MUON_SPLIT_PACKED", "0").strip().lower() in ("1", "true", "yes", "on"):
        attrs += ("c_attn", "Wqkv")
    for name, module in model.named_modules():
        of = lambda attr: getattr(module, attr, 0)
        for attr in attrs:
            weight = getattr(getattr(module, attr, None), "weight", None)
            if weight is None or weight.ndim != 2:
                continue
            rows = weight.shape[0]
            if attr == "gate_up_proj":
                sizes = (rows // 2, rows // 2)
            elif attr == "kv_a_proj_with_mqa":
                sizes = (of("kv_lora_rank"), of("qk_rope_head_dim"))
            elif attr == "in_proj_qkv":
                sizes = (of("key_dim"), of("key_dim"), of("value_dim"))
            elif attr in ("c_attn", "Wqkv"):
                family = type(module).__module__.rsplit(".", 1)[-1]
                if family not in ("gpt2", "dbrx") and not (family == "gpt_bigcode" and of("n_kv_heads") == 1):
                    continue
                width = weight.shape[1]
                sizes = (width, *((rows - width) // 2,) * 2)
            elif "phi" in type(module).__module__:
                sizes = (of("n_heads") * of("head_dim"), *(of("n_kv_heads") * of("head_dim"),) * 2)
            else:
                continue
            if min(sizes) > 0 and sum(sizes) == rows:
                blocks[f"{name}.{attr}.weight"] = [sum(sizes[:i]) for i in range(1, len(sizes))]
    return blocks


def _uses_muon(path, parameter, adamw_paths=frozenset()):
    lowered = path.lower()
    module = lowered.rsplit(".", 2)[-2] if lowered.count(".") else ""
    return (
        parameter.ndim in (2, 3)
        and path not in adamw_paths
        and not any(hint in lowered for hint in _ADAMW_NAME_HINTS)
        and "norm" not in module
        and not lowered.endswith("bias")
    )


def _leaf(tree, path):
    for key in path.split("."):
        tree = tree[int(key)] if isinstance(tree, (list, tuple)) else tree[key]
    return tree


class Muon(optim.Optimizer):
    def __init__(
        self,
        learning_rate,
        momentum = 0.95,
        nesterov = True,
        ns_steps = 5,
        adjust_lr_fn = "match_rms_adamw",
        betas = (0.9, 0.999),
        eps = 1e-8,
        adamw_paths = frozenset(),
        fused_blocks = None,
        split_fused = True,
    ):
        super().__init__()
        self.adamw_paths = frozenset(adamw_paths)
        self.fused_blocks = dict(fused_blocks or {}) if split_fused else {}
        if adjust_lr_fn not in ADJUST_LR_FNS:
            raise ValueError(f"Unsloth: Muon adjust_lr_fn={adjust_lr_fn!r} is not one of {', '.join(ADJUST_LR_FNS)}.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Unsloth: Muon momentum must be in [0, 1), got {momentum}.")
        self._maybe_schedule("learning_rate", learning_rate)
        self.momentum = float(momentum)
        self.nesterov = bool(nesterov)
        self.ns_steps = int(ns_steps)
        self.adjust_lr_fn = adjust_lr_fn
        self.betas = tuple(float(beta) for beta in betas)
        self.eps = float(eps)

    def init_single(self, parameter, state):
        pass

    def init(self, parameters):
        # Routing needs the parameter's name, which init_single never sees. Entries a resumed state already holds are kept.
        super().init(parameters)
        for path, parameter in tree_flatten(parameters):
            state = _leaf(self.state, path)
            if not state:
                if _uses_muon(path, parameter, self.adamw_paths):
                    state["v"] = mx.zeros_like(parameter)
                else:  # float32: b2 = 0.999 rounds to 1 in bfloat16, so v would never decay
                    state["v"], state["m"] = (mx.zeros(parameter.shape, mx.float32) for _ in range(2))

    def apply_gradients(self, gradients, parameters):
        if not self._initialized:
            self.init(gradients)
        for name, scheduler in self._schedulers.items():
            self.state[name] = scheduler(self.step)
        self.state["step"] = self.step + 1
        return tree_map_with_path(self._apply, gradients, parameters, self.state)

    def _apply(self, path, gradient, parameter, state):
        lr = self.learning_rate.astype(mx.float32)
        if "m" in state:
            b1, b2 = self.betas
            step = self.step.astype(mx.float32)
            gradient = gradient.astype(mx.float32)
            m = b1 * state["m"].astype(mx.float32) + (1 - b1) * gradient
            v = b2 * state["v"].astype(mx.float32) + (1 - b2) * mx.square(gradient)
            state["m"], state["v"] = m, v
            update = (m / (1 - b1**step)) / (mx.sqrt(v / (1 - b2**step)) + self.eps)
            return (parameter.astype(mx.float32) - lr * update).astype(parameter.dtype)
        mu = self.momentum
        v = mu * state["v"] + (1 - mu) * gradient
        state["v"] = v
        update = (1 - mu) * gradient + mu * v if self.nesterov else v
        if update.ndim < 2:
            # A 1-D entry from a checkpoint of MLX's own Muon, which ran momentum SGD there.
            return parameter - (lr * update).astype(parameter.dtype)
        if path in self.fused_blocks:
            update = mx.concatenate([
                self._lr_ratio(*block.shape) * self._orthogonalize(block)
                for block in mx.split(update, self.fused_blocks[path])
            ])
            return parameter - (lr * update).astype(parameter.dtype)
        shape = update.shape
        lora = path.endswith(("lora_a", "lora_b"))
        if lora and update.ndim == 3:
            # LoRASwitchLinear keeps (experts, r, in) and (experts, out, r); PEFT, which the CUDA path steps, keeps one
            # (experts * r, in) and one (out, experts * r) matrix per layer.
            if path.endswith("lora_a"):
                update = self._orthogonalize(update.reshape(-1, shape[-1]))
                rows, cols = update.shape
                update = update.reshape(shape)
            else:
                update = self._orthogonalize(update.swapaxes(0, 1).reshape(shape[1], -1))
                rows, cols = update.shape
                update = update.reshape(shape[1], shape[0], shape[2]).swapaxes(0, 1)
            return parameter - (lr * self._lr_ratio(rows, cols) * update).astype(parameter.dtype)
        if update.ndim > 3:
            update = update.reshape(shape[0], -1)
        rows, cols = update.shape[-2:]
        if lora:
            # mlx-lm stores dense LoRA factors transposed relative to PEFT's (out, in), which the CUDA ratio is written for.
            rows, cols = cols, rows
        update = self._orthogonalize(update).reshape(shape)
        return parameter - (lr * self._lr_ratio(rows, cols) * update).astype(parameter.dtype)

    def _lr_ratio(self, rows, cols):
        if self.adjust_lr_fn == "match_rms_adamw":
            return 0.2 * math.sqrt(max(rows, cols))
        if self.adjust_lr_fn == "match_rms_adamw_unit":
            return math.sqrt(max(rows, cols))
        if self.adjust_lr_fn == "spectral_unclamped":
            return math.sqrt(rows / cols)
        return math.sqrt(max(1.0, rows / cols))

    def _orthogonalize(self, update):
        a, b, c = 3.4445, -4.7750, 2.0315
        x = update.astype(mx.float32)
        wide = x.shape[-2] <= x.shape[-1]
        if not wide:
            x = x.swapaxes(-1, -2)
        x = x / (mx.sqrt(mx.sum(mx.square(x), axis = (-2, -1), keepdims = True)) + 1e-7)
        for _ in range(self.ns_steps):
            gram = x @ x.swapaxes(-1, -2)
            x = a * x + (b * gram + c * (gram @ gram)) @ x
        return x if wide else x.swapaxes(-1, -2)
