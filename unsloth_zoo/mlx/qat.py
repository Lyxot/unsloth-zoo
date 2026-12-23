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

# (bits, mode) of the grid each scheme simulates; nvfp4 and mxfp8 are weight-only here, as MLX serves them.
_SCHEME_GRIDS = {"auto": None, "int4": (4, "affine"), "int8": (8, "affine"), "nvfp4": (4, "nvfp4"), "mxfp8": (8, "mxfp8")}
SUPPORTED_SCHEMES = tuple(_SCHEME_GRIDS)
_QAT_FLAG = "_unsloth_mlx_qat_active"
# Also on the adapters of a reloaded QAT run: merged_4bit rounds these to nearest, as they trained.
_QAT_TRAINED = "_unsloth_mlx_qat_trained"
_QAT_CLASSES = {}
_STE_QMM = {}


def _quantization_grid(module):
    # mlx-community configs and older layers omit `mode`.
    return module.group_size, module.bits, getattr(module, "mode", None) or "affine"


def _requested_grid(qat_scheme):
    if qat_scheme is True:
        return None
    if not isinstance(qat_scheme, str):
        raise TypeError(f"Unsloth: qat_scheme must be a string or True, got {type(qat_scheme).__name__}.")
    scheme = qat_scheme.strip().lower()
    if scheme not in _SCHEME_GRIDS:
        raise NotImplementedError(
            f"Unsloth: qat_scheme={qat_scheme!r} is not supported on MLX, which quantizes weights only and has no "
            "per-row fp8 or int8-activation format to export to. Use 'auto' (inherit the base grid), 'int4', "
            "'int8', 'nvfp4' or 'mxfp8'."
        )
    return _SCHEME_GRIDS[scheme]


def validate_mlx_qat_request(model, qat_scheme, *, lora_dropout=0, use_dora=False):
    """Raises for what MLX QAT cannot run; returns why QAT falls back to plain QLoRA, else None."""
    _requested_grid(qat_scheme)
    from .utils import _is_vlm_model
    refusal = (
        "a full_finetuning=True model in get_peft_model (pass qat_scheme to from_pretrained)"
        if getattr(model, "_unsloth_full_finetuning", False)
        else "VLMs (merge path not validated yet)" if _is_vlm_model(model)
        else None
    )
    if refusal:
        raise NotImplementedError(f"Unsloth: qat_scheme is not supported on MLX with {refusal}.")
    # CUDA's qat_lora_mode="auto" leaves an adapter it cannot fold into the weight out of QAT and fake-quantizes the
    # base alone; an MLX base is already quantized, so that is plain QLoRA.
    if use_dora:
        return "DoRA, which fuse() rescales by m / ||W + BA|| before quantizing"
    if lora_dropout and float(lora_dropout) > 0:
        return "lora_dropout > 0, which keeps the adapter out of the weight while training"
    return None


def validate_mlx_qat_targets(named_modules, qat_scheme, *, merged=True):
    """Without merged, as under the dropout or DoRA fallback, the targets only need to be quantized on the scheme."""
    import mlx.nn as nn

    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    named_modules = list(named_modules)
    if not named_modules:
        raise ValueError("Unsloth: qat_scheme needs LoRA targets on the language layers; none were selected.")
    merges = lambda m: isinstance(m, nn.QuantizedLinear) or type(m) is QuantizedSwitchLinear
    quantized = lambda m: all(hasattr(m, a) for a in ("scales", "group_size", "bits"))
    bad = [n for n, m in named_modules if not (merges(m) if merged else quantized(m))]
    if bad:
        raise ValueError(
            f"Unsloth: qat_scheme needs quantized LoRA targets; {len(bad)} are not ({', '.join(bad[:3])}). "
            "Load with load_in_4bit=True or a pre-quantized repo."
        )
    # Each target simulates, and merged_4bit's fuse requantizes it on, its own grid, so a layer a model's
    # quant_predicate keeps wider (Granite's o_proj, a MoE router) needs no refusal; the scheme names the main grid.
    per_target = [_quantization_grid(m)[1:] for _, m in named_modules]
    grids, requested = set(per_target), _requested_grid(qat_scheme)
    if merged and len(grids) > 1:
        main = requested or max(grids, key=per_target.count)
        print(f"Unsloth: {sum(g != main for g in per_target)} of {len(per_target)} QAT targets load on another grid than "
              f"{main[1]} {main[0]}-bit, as the model's quantization keeps them; each trains and saves on its own grid.")
    if requested is not None and requested not in grids:
        grid = sorted(grids)[0]
        raise ValueError(
            f"Unsloth: qat_scheme={qat_scheme!r} requests {requested[0]}-bit {requested[1]} but the LoRA targets "
            f"load as {grid[0]}-bit {grid[1]}; QAT must simulate the grid merged_4bit writes. Use qat_scheme='auto'."
        )


def _ste_quantized_matmul(group_size, bits, mode):
    key = (group_size, bits, mode)
    if key in _STE_QMM:
        return _STE_QMM[key]
    import mlx.core as mx

    grid = {"group_size": group_size, "bits": bits, "mode": mode}

    # Not a dense GEMM: it rounds differently from the saved quantized_matmul (0.017 drift on Metal). `quantized` is
    # mx.quantize's output: (packed, scales, biases) for affine, (packed, scales) for the floating-point modes.
    @mx.custom_function
    def fn(x, merged, *quantized):
        return mx.quantized_matmul(x, *quantized, transpose=True, **grid)

    @fn.vjp
    def fn_vjp(primals, cotangent, output):
        x, merged, *quantized = primals
        dx = (cotangent @ mx.dequantize(*quantized, **grid)).astype(x.dtype)
        d_merged = cotangent.reshape(-1, cotangent.shape[-1]).T @ x.reshape(-1, x.shape[-1])
        return (dx, d_merged.astype(merged.dtype), *map(mx.zeros_like, quantized))

    _STE_QMM[key] = fn
    return fn


def _ste_multi_qmm(group_size, bits, mode, transpose):
    key = ("multi", group_size, bits, mode, transpose)
    if key in _STE_QMM:
        return _STE_QMM[key]
    import mlx.core as mx

    grid = {"group_size": group_size, "bits": bits, "mode": mode}

    @mx.custom_function
    def fn(x, weight, *quantized):
        return mx.quantized_matmul(x, *quantized, transpose=transpose, **grid)

    @fn.vjp
    def fn_vjp(primals, cotangent, output):
        x, weight, *quantized = primals
        dense = lambda x, w: x @ (w.swapaxes(-1, -2) if transpose else w)
        _, (dx, dw) = mx.vjp(dense, [x, mx.dequantize(*quantized, **grid)], [cotangent])
        return (dx.astype(x.dtype), dw.astype(weight.dtype), *map(mx.zeros_like, quantized))

    _STE_QMM[key] = fn
    return fn


def _dequantized_experts(packed, scales, global_scale, grid):
    """mlx dequantizes with one global scale at a time."""
    import mlx.core as mx

    return mx.stack([mx.dequantize(packed[i], scales[i], global_scale=global_scale[i], **grid) for i in range(len(packed))])


def _ste_gather_qmm(group_size, bits, mode, sorted_indices, per_expert_scale=False):
    key = ("gather", group_size, bits, mode, sorted_indices, per_expert_scale)
    if key in _STE_QMM:
        return _STE_QMM[key]
    import mlx.core as mx

    grid = {"group_size": group_size, "bits": bits, "mode": mode}

    @mx.custom_function
    def fn(x, merged, indices, *quantized):
        scale = {"global_scale": quantized[2]} if per_expert_scale else {}
        return mx.gather_qmm(x, *quantized[:2 if per_expert_scale else None], rhs_indices=indices, transpose=True,
                             sorted_indices=sorted_indices, **grid, **scale)

    @fn.vjp
    def fn_vjp(primals, cotangent, output):
        x, merged, indices, *quantized = primals
        dense = lambda xx, w: mx.gather_mm(xx, w.swapaxes(-1, -2), rhs_indices=indices, sorted_indices=sorted_indices)
        weight = _dequantized_experts(*quantized, grid) if per_expert_scale else mx.dequantize(*quantized, **grid)
        _, (dx, d_merged) = mx.vjp(dense, [x, weight], [cotangent])
        return (dx.astype(x.dtype), d_merged.astype(merged.dtype), mx.zeros_like(indices), *map(mx.zeros_like, quantized))

    _STE_QMM[key] = fn
    return fn


def _qat_switch_call(self, x, indices, sorted_indices=False):
    import mlx.core as mx

    base = self.linear
    group_size, bits, mode = _quantization_grid(base)
    grid = {"group_size": group_size, "bits": bits, "mode": mode}
    scaled = getattr(base, "global_scale", None) is not None
    weight = (_dequantized_experts(base.weight, base.scales, base.global_scale, grid) if scaled else
              mx.dequantize(base.weight, base.scales, base.get("biases"), **grid))
    lora_a = self.lora_a.reshape(self.num_experts, -1, weight.shape[-1])
    merged = weight + ((self.scale * self.lora_b) @ lora_a).astype(weight.dtype)
    if scaled:
        from mlx_lm.models.switch_layers import _quantize_experts as quantize
    else:
        quantize = mx.quantize
    y = _ste_gather_qmm(group_size, bits, mode, sorted_indices, scaled)(
        x, merged, indices, *quantize(mx.stop_gradient(merged), **grid))
    return y + mx.expand_dims(base.bias[indices], -2) if "bias" in base else y


def _qat_call(self, x):
    import mlx.core as mx

    base = self.linear
    group_size, bits, mode = _quantization_grid(base)
    grid = {"group_size": group_size, "bits": bits, "mode": mode}
    weight = mx.dequantize(base.weight, base.scales, base.get("biases"), **grid)
    merged = weight + ((self.scale * self.lora_b.T) @ self.lora_a.T).astype(weight.dtype)
    y = _ste_quantized_matmul(group_size, bits, mode)(x, merged, *mx.quantize(mx.stop_gradient(merged), **grid))
    return y + base.bias if "bias" in base else y


def apply_mlx_qat(model):
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear
    from mlx_lm.tuner.lora import LoRALinear, LoRASwitchLinear

    patched = 0
    for _, module in model.named_modules():
        if getattr(module, _QAT_FLAG, False):
            continue
        if isinstance(module, LoRALinear) and isinstance(module.linear, nn.QuantizedLinear):
            call = lambda self, x: _qat_call(self, x)
        elif type(module) is LoRASwitchLinear and type(module.linear) is QuantizedSwitchLinear:
            call = lambda self, *args, **kwargs: _qat_switch_call(self, *args, **kwargs)
        else:
            continue
        original = type(module)
        if original not in _QAT_CLASSES:
            # Same name and MRO: the save path keys on type(module).__name__ and isinstance.
            _QAT_CLASSES[original] = type(original.__name__, (original,), {
                "__call__": call,
                "__module__": original.__module__, "__qualname__": original.__qualname__, _QAT_FLAG: True,
                _QAT_TRAINED: True,
            })
        module.__class__ = _QAT_CLASSES[original]
        patched += 1
    if not patched:
        raise ValueError("Unsloth: qat_scheme found no LoRA layer over a quantized base to train.")
    print(f"Unsloth: QAT on {patched} LoRA layers; the training loss is what merged_4bit will ship.")
    return patched


def mark_mlx_qat_adapters(model):
    from .utils import iter_mlx_lora_modules

    for _, module in iter_mlx_lora_modules(model):
        setattr(module, _QAT_TRAINED, True)


# (group_size, bits) mlx uses for a mode it is not given them for, as quantize_model and so merged_4bit do.
_MODE_DEFAULTS = {"affine": (64, 4), "nvfp4": (16, 4), "mxfp8": (32, 8), "mxfp4": (32, 4)}
# Recorded in the model config, so a saved full fine-tune exports on the grid it trained against.
QAT_SCHEME_CONFIG_KEY = "unsloth_mlx_qat_scheme"


def full_finetuning_qat_grid(qat_scheme):
    """(group_size, bits, mode) a full fine-tune trains against and merged_4bit saves; 'auto' is 4-bit affine."""
    bits, mode = _requested_grid(qat_scheme) or (4, "affine")
    return _MODE_DEFAULTS[mode][0], bits, mode


def _layer_grid(chosen, grid):
    if not isinstance(chosen, dict):
        return grid
    # A predicate's dict goes to to_quantized as is, whose mode defaults to affine.
    mode = chosen.get("mode", "affine")
    group_size, bits = _MODE_DEFAULTS[mode]
    return chosen.get("group_size") or group_size, chosen.get("bits") or bits, mode


def _fake_quantized(self):
    import mlx.core as mx

    group_size, bits, mode = self._unsloth_qat_grid
    weight = self.weight.astype(self._unsloth_qat_dtype)
    # The gradient is straight through; mx.quantize has no vjp for the floating-point modes.
    return weight, mx.quantize(mx.stop_gradient(weight), group_size=group_size, bits=bits, mode=mode)


def _saved_activations(self, x, weight):
    # Activations in the training dtype run in the saved one, as in the export; ones a model casts itself (MiniMax's
    # float32 router input) keep theirs there too.
    return x.astype(weight.dtype) if x.dtype == self.weight.dtype else x


def _full_qat_call(self, x):
    weight, quantized = _fake_quantized(self)
    y = _ste_quantized_matmul(*self._unsloth_qat_grid)(_saved_activations(self, x, weight), weight, *quantized)
    return y + self.bias.astype(weight.dtype) if "bias" in self else y


def _full_qat_switch_call(self, x, indices, sorted_indices=False):
    import mlx.core as mx

    weight, quantized = _fake_quantized(self)
    y = _ste_gather_qmm(*self._unsloth_qat_grid, sorted_indices)(_saved_activations(self, x, weight), weight, indices,
                                                                 *quantized)
    return y + mx.expand_dims(self.bias.astype(weight.dtype)[indices], -2) if "bias" in self else y


def _full_qat_multi_call(self, x, transpose=True):
    weight, quantized = _fake_quantized(self)
    return _ste_multi_qmm(*self._unsloth_qat_grid, transpose)(_saved_activations(self, x, weight), weight, *quantized)


def apply_mlx_full_finetuning_qat(model, qat_scheme):
    """Fake-quantizes, with a straight-through gradient, every Linear, expert and multi-head layer merged_4bit
    quantizes, on the grid and in the dtype it quantizes them in."""
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear
    from .loader import _MLXQuantizationSpec, _compose_mlx_quant_predicate
    from .utils import _get_model_config, _has_vision_config, _is_vlm_model, _merged_save_cast_dtype

    scheme = "auto" if qat_scheme is True else str(qat_scheme).strip().lower()
    group_size, bits, mode = full_finetuning_qat_grid(qat_scheme)
    if _is_vlm_model(model) or _has_vision_config(_get_model_config(model)):
        raise NotImplementedError("Unsloth: full fine-tune QAT is not supported on MLX VLMs, also loaded text-only; "
                                  "merged_4bit saves an unquantized VLM at full precision.")
    spec = _MLXQuantizationSpec(enabled=True, bits=bits, group_size=group_size, mode=mode, source="qat_scheme")
    predicate = _compose_mlx_quant_predicate(model, spec, is_vlm=False)
    save_dtype = _merged_save_cast_dtype(_get_model_config(model) or {})
    calls = {nn.Linear: lambda self, x: _full_qat_call(self, x),
             SwitchLinear: lambda self, *args, **kwargs: _full_qat_switch_call(self, *args, **kwargs)}
    try:  # the multi-head projection of DeepSeek-V3-style attention
        from mlx_lm.models.mla import MultiLinear
        calls[MultiLinear] = lambda self, *args, **kwargs: _full_qat_multi_call(self, *args, **kwargs)
    except ImportError:
        pass
    cast = getattr(model, "cast_predicate", lambda key: True)
    patched = 0
    for path, module in model.named_modules():
        if type(module) not in calls:
            continue
        chosen = predicate(path, module)
        grid = _layer_grid(chosen, (group_size, bits, mode))
        # merged_4bit checks the global group size before a layer's own, and keeps cast_predicate's dtype exceptions.
        if not chosen or module.weight.shape[-1] % grid[0] or module.weight.shape[-1] % group_size:
            continue
        dtype = save_dtype if save_dtype and cast(f"{path}.weight") else module.weight.dtype
        key = (type(module), grid, dtype)
        if key not in _QAT_CLASSES:
            _QAT_CLASSES[key] = type(type(module).__name__, (type(module),), {
                "__call__": calls[type(module)], "__module__": type(module).__module__,
                "_unsloth_qat_grid": grid, "_unsloth_qat_dtype": dtype, _QAT_FLAG: True,
            })
        module.__class__ = _QAT_CLASSES[key]
        patched += 1
    if not patched:
        raise ValueError(f"Unsloth: qat_scheme={qat_scheme!r} found no layer that merged_4bit quantizes.")
    model._config = {**(getattr(model, "_config", None) or {}), QAT_SCHEME_CONFIG_KEY: scheme}
    print(f"Unsloth: QAT on {patched} layers ({mode} {bits}-bit, group_size={group_size}); "
          "save with save_method='merged_4bit' to ship the trained grid.")
    return patched
