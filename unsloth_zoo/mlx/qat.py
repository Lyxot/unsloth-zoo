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

"""MLX LoRA QAT: forward is quantize(dequantize(W) + BA), what merged_4bit saves (unlike torchao, which fake-quantizes W only), with a straight-through gradient."""

import contextlib
import json
import math
import os

_SCHEME_BITS = {"auto": None, "int4": 4, "int8": 8}
_QAT_FLAG = "_unsloth_mlx_qat_active"
_QAT_CLASSES = {}
_STE_QMM = {}
_DISTILL_DEFAULTS = {"coef": 1.0, "beta": 0.0, "temperature": 1.0, "candidate_k": None, "teacher": None}


def parse_qat_distill(value):
    """CUDA Unsloth's qat_distill (None reads UNSLOTH_QAT_DISTILL): False, True, a coef, or a dict of coef, beta,
    temperature and candidate_k. MLX adds teacher: the 16-bit model or its path, for a pre-quantized checkpoint."""
    if value is None:
        text = os.environ.get("UNSLOTH_QAT_DISTILL", "").strip().lower()
        if text in ("", "0", "false", "off", "no"):
            return None
        if "=" in text:
            value = {k.strip(): float(v) for k, _, v in (part.partition("=") for part in text.split(","))}
        else:
            value = True if text in ("1", "true", "on", "yes") else float(text)
    if value is False:
        return None
    if value is True:
        value = {}
    elif isinstance(value, (int, float)):
        value = {"coef": value}
    elif not isinstance(value, dict):
        raise TypeError(f"Unsloth: qat_distill must be a float, bool or dict, got {type(value).__name__}.")
    unknown = sorted(set(value) - set(_DISTILL_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsloth: qat_distill has unknown keys {unknown}; use {', '.join(_DISTILL_DEFAULTS)}.")
    config = {**_DISTILL_DEFAULTS, **value}
    for key in ("coef", "beta"):
        config[key] = float(config[key])
        if not 0.0 <= config[key] <= 1.0:
            raise ValueError(f"Unsloth: qat_distill {key} must be in [0, 1], got {config[key]}.")
    config["temperature"] = float(config["temperature"])
    if not 0.0 < config["temperature"] < math.inf:
        raise ValueError(f"Unsloth: qat_distill temperature must be finite and > 0, got {config['temperature']}.")
    k = config["candidate_k"]
    if k is not None:
        if isinstance(k, bool) or not float(k).is_integer() or float(k) < 1:
            raise ValueError(f"Unsloth: qat_distill candidate_k must be a positive integer, got {k!r}.")
        config["candidate_k"] = int(float(k))
    return config


def resolve_qat_distill(model, value, qat_scheme):
    """The parsed config with its teacher filled in, or None: the checkpoint the student was quantized from while
    loading. The student's own base is already quantized, so unlike on CUDA it cannot be the 16-bit teacher."""
    if qat_scheme in (None, False):
        if value in (None, False):
            return None
        raise ValueError("Unsloth: qat_distill distills a QAT model from its 16-bit base; pass qat_scheme too.")
    config = parse_qat_distill(value)
    if config is None or not config["coef"]:
        return None
    if config["teacher"] is not None:
        return config
    source = getattr(model, "_src_path", None)
    if getattr(model, "_unsloth_quantized_source", None) == "runtime" and source is not None:
        with contextlib.suppress(OSError, ValueError), open(os.path.join(source, "config.json")) as file:
            saved = json.load(file)
            if not (saved.get("quantization") or saved.get("quantization_config")):
                return {**config, "teacher": str(source)}
    raise ValueError(
        "Unsloth: qat_distill needs the 16-bit weights as the teacher, but this model was loaded from a quantized "
        "checkpoint. Load the 16-bit repo with load_in_4bit=True, or name it: qat_distill={'teacher': 'org/model'}.")


def check_qat_teacher(teacher):
    """Refuse a quantized ``teacher``; None is the student's own base, which is quantized too."""
    if teacher is None or any(hasattr(module, "bits") for module in teacher.modules()):
        raise ValueError(
            "Unsloth: qat_distill needs the 16-bit weights as the teacher, but its teacher is quantized ('base' is the "
            "quantized student without its adapters). Name the 16-bit repo, or distill from any other model with "
            "SFTConfig(teacher_model_name_or_path=...).")


def _quantization_grid(module):
    # mlx-community configs and older layers omit `mode`.
    return module.group_size, module.bits, getattr(module, "mode", None) or "affine"


def _requested_bits(qat_scheme):
    if qat_scheme is True:
        return None
    if not isinstance(qat_scheme, str):
        raise TypeError(f"Unsloth: qat_scheme must be a string or True, got {type(qat_scheme).__name__}.")
    scheme = qat_scheme.strip().lower()
    if scheme not in _SCHEME_BITS:
        raise NotImplementedError(
            f"Unsloth: qat_scheme={qat_scheme!r} is not supported on MLX, whose quantizer is "
            "weight-only affine. Use 'auto' (inherit the base grid), 'int4' or 'int8'."
        )
    return _SCHEME_BITS[scheme]


def validate_mlx_qat_request(model, qat_scheme, *, lora_dropout=0, use_dora=False):
    _requested_bits(qat_scheme)
    refusal = (
        "full_finetuning=True (QAT simulates the LoRA merge)" if getattr(model, "_unsloth_full_finetuning", False)
        else "DoRA (fuse() rescales by m / ||W + BA|| before quantizing)" if use_dora
        else "lora_dropout > 0 (the adapter is folded into the weight)" if lora_dropout and float(lora_dropout) > 0
        else None
    )
    if refusal:
        raise NotImplementedError(f"Unsloth: qat_scheme is not supported on MLX with {refusal}.")


def validate_mlx_qat_towers(named_modules, qat_scheme):
    import mlx.nn as nn

    requested = _requested_bits(qat_scheme)
    for name, module in named_modules:
        if isinstance(module, nn.QuantizedLinear):
            _, bits, mode = _quantization_grid(module)
            if mode != "affine":
                raise NotImplementedError(f"Unsloth: MLX QAT needs affine-quantized LoRA targets; {name} is {mode}.")
            if requested not in (None, bits):
                raise ValueError(f"Unsloth: qat_scheme requests {requested}-bit but {name} is {bits}-bit. Use qat_scheme='auto'.")


def validate_mlx_qat_targets(named_modules, qat_scheme, towers=()):
    """Every language target must be quantized; without any, the vision ``towers``' quantized ones stand in, since
    their dense layers train as plain LoRA."""
    import mlx.nn as nn

    towers = list(towers)
    validate_mlx_qat_towers(towers, qat_scheme)
    named_modules = list(named_modules) or [pair for pair in towers if isinstance(pair[1], nn.QuantizedLinear)]
    if not named_modules:
        raise ValueError("Unsloth: qat_scheme needs quantized LoRA targets; none were selected.")
    bad = [n for n, m in named_modules if not isinstance(m, nn.QuantizedLinear)]
    if bad:
        raise ValueError(
            f"Unsloth: qat_scheme needs quantized LoRA targets; {len(bad)} are not ({', '.join(bad[:3])}). "
            "Load with load_in_4bit=True or a pre-quantized repo."
        )
    grids = {_quantization_grid(m) for _, m in named_modules}
    if len(grids) != 1 or next(iter(grids))[2] != "affine":
        raise NotImplementedError(f"Unsloth: MLX QAT needs one affine grid across LoRA targets, found {sorted(grids)}.")
    bits = next(iter(grids))[1]
    requested = _requested_bits(qat_scheme)
    if requested is not None and requested != bits:
        raise ValueError(
            f"Unsloth: qat_scheme requests {requested}-bit but the LoRA targets are {bits}-bit; "
            "QAT must simulate the grid merged_4bit writes. Use qat_scheme='auto'."
        )


def _ste_quantized_matmul(group_size, bits, mode):
    key = (group_size, bits, mode)
    if key in _STE_QMM:
        return _STE_QMM[key]
    import mlx.core as mx

    grid = {"group_size": group_size, "bits": bits, "mode": mode}

    # Not a dense GEMM: it rounds differently from the saved quantized_matmul (0.017 drift on Metal).
    @mx.custom_function
    def fn(x, merged, packed, scales, biases):
        return mx.quantized_matmul(x, packed, scales, biases, transpose=True, **grid)

    @fn.vjp
    def fn_vjp(primals, cotangent, output):
        x, merged, packed, scales, biases = primals
        dx = cotangent @ mx.dequantize(packed, scales, biases, **grid).astype(x.dtype)
        d_merged = cotangent.reshape(-1, cotangent.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        return dx, d_merged.astype(merged.dtype), mx.zeros_like(packed), mx.zeros_like(scales), mx.zeros_like(biases)

    _STE_QMM[key] = fn
    return fn


def _qat_call(self, x):
    import mlx.core as mx

    base = self.linear
    group_size, bits, mode = _quantization_grid(base)
    grid = {"group_size": group_size, "bits": bits, "mode": mode}
    weight = mx.dequantize(base.weight, base.scales, base.biases, **grid)
    merged = weight + ((self.scale * self.lora_b.T) @ self.lora_a.T).astype(weight.dtype)
    # a constant group's scale has a NaN gradient, even under the zero cotangent it gets
    y = _ste_quantized_matmul(group_size, bits, mode)(x, merged, *mx.quantize(mx.stop_gradient(merged), **grid))
    return y + base.bias if "bias" in base else y


def apply_mlx_qat(model):
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRALinear

    patched = 0
    for _, module in model.named_modules():
        if (not isinstance(module, LoRALinear) or getattr(module, _QAT_FLAG, False)
                or not isinstance(module.linear, nn.QuantizedLinear)):
            continue
        original = type(module)
        if original not in _QAT_CLASSES:
            # Same name and MRO: the save path keys on type(module).__name__ and isinstance.
            _QAT_CLASSES[original] = type(original.__name__, (original,), {
                "__call__": lambda self, x: _qat_call(self, x),
                "__module__": original.__module__, "__qualname__": original.__qualname__, _QAT_FLAG: True,
            })
        module.__class__ = _QAT_CLASSES[original]
        patched += 1
    if not patched:
        raise ValueError("Unsloth: qat_scheme found no LoRA layer over a quantized base to train.")
    print(f"Unsloth: QAT on {patched} LoRA layers; the training loss is what merged_4bit will ship.")
    return patched
