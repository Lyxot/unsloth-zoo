# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""MLX QAT: the trained forward is exactly what merged_4bit ships; refusals mutate nothing; runs on real mlx (CPU or Metal) with no downloads."""

import hashlib
import importlib
import sys
from functools import partial

import pytest


def _real_mlx_runtime():
    try:
        importlib.import_module("mlx_lm.tuner.lora")
    except Exception:
        return False
    return "mlx_simulation" not in (getattr(sys.modules.get("mlx.core"), "__file__", "") or "")


if not _real_mlx_runtime():
    pytest.skip("needs the real mlx runtime (tests/mlx_simulation is active or mlx absent)",
                allow_module_level=True)

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner.lora import LoRALinear

from unsloth_zoo.mlx.loader import FastMLXModel


def _lora(bias, dtype, dims=128, grid=(64, 4, "affine")):
    mx.random.seed(1)
    lin = nn.Linear(dims, dims, bias=bias)
    lin.set_dtype(dtype)
    layer = LoRALinear.from_base(nn.QuantizedLinear.from_linear(lin, *grid), r=8, scale=2.0)
    layer.lora_b = (mx.random.normal(layer.lora_b.shape) * 0.05).astype(dtype)
    layer.lora_a = layer.lora_a.astype(dtype)
    return layer


def _tiny_llama(quantized=True, o_proj_bits=4):
    from mlx_lm.models import llama
    args = llama.ModelArgs(
        model_type="llama", hidden_size=128, num_hidden_layers=2, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=512,
    )
    mx.random.seed(0)
    model = llama.Model(args)
    model.update(tree_map(lambda v: v.astype(mx.bfloat16), model.parameters()))
    wide = {"group_size": 64, "bits": o_proj_bits}  # 8: kept wider by the model's quant_predicate, as Granite does
    if quantized:
        nn.quantize(model, group_size=64, bits=4, class_predicate=lambda p, m: hasattr(m, "to_quantized") and (wide if p.endswith("o_proj") else True))
    model._config = {**vars(args), "torch_dtype": "bfloat16"}
    if quantized:
        model._config["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine", **{f"model.layers.{i}.self_attn.o_proj": wide for i in range(2) if o_proj_bits != 4}}
    return model


def _peft(model, **kwargs):
    kwargs = {"r": 8, "lora_alpha": 16, "lora_dropout": 0, "qat_scheme": "auto",
              "use_gradient_checkpointing": False, **kwargs}
    return FastMLXModel.get_peft_model(model, **kwargs)


@pytest.mark.parametrize("grid", [(64, 4, "affine"), (16, 4, "nvfp4"), (32, 8, "mxfp8")], ids=lambda g: g[2])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("bias", [False, True], ids=["nobias", "bias"])
def test_qat_forward_is_bit_exact_to_the_fused_module(bias, dtype, grid):
    # bf16 is where a dense GEMM and quantized_matmul round differently.
    from unsloth_zoo.mlx import qat

    layer = _lora(bias, dtype, grid=grid)
    fused = layer.fuse(dequantize=False)
    qat.apply_mlx_qat(layer)
    x = mx.random.normal((64, 128)).astype(dtype)
    assert mx.array_equal(layer(x), fused(x)).item()


def test_straight_through_gradients_match_the_dense_reference():
    from unsloth_zoo.mlx import qat

    layer = _lora(True, mx.float32)
    layer.linear.scales[0, 0] = layer.linear.biases[0, 0] = layer.lora_a[:64] = 0
    x = mx.random.normal((3, 5, 128))

    def dense_ste(a, b, xx):
        base = layer.linear
        w = mx.dequantize(base.weight, base.scales, base.biases, group_size=64, bits=4)
        merged = w + (layer.scale * b.T) @ a.T
        fake = mx.dequantize(*mx.quantize(merged, group_size=64, bits=4), group_size=64, bits=4)
        return (xx @ (merged + mx.stop_gradient(fake - merged)).T + base.bias).square().sum()

    def ours(a, b, xx):
        layer.lora_a, layer.lora_b = a, b
        return layer(xx).square().sum()

    ref = mx.grad(dense_ste, argnums=(0, 1, 2))(layer.lora_a, layer.lora_b, x)
    qat.apply_mlx_qat(layer)
    got = mx.grad(ours, argnums=(0, 1, 2))(layer.lora_a, layer.lora_b, x)
    for g, r in zip(got, ref):
        assert mx.allclose(g, r, rtol=1e-4, atol=1e-4).item()
        assert float(mx.abs(g).max()) > 0


@pytest.mark.parametrize("scaled", [False, "vlm", pytest.param(True, marks=pytest.mark.skipif(
    mx.default_device() != mx.gpu, reason="mlx multiplies with a global scale on the GPU only"))])
def test_moe_expert_qat_forward_is_the_fused_module_and_its_gradients_are_straight_through(scaled):
    from mlx_lm.models.switch_layers import _quantize_experts
    from mlx_lm.models.switch_layers import SwitchLinear
    from mlx_lm.tuner.lora import LoRASwitchLinear
    from unsloth_zoo.mlx import qat
    from unsloth_zoo.mlx.utils import _fuse_mlx_module

    if scaled == "vlm":
        from mlx_vlm.models.switch_layers import SwitchLinear
        from unsloth_zoo.mlx.loader import _mlx_lora_type_specs
        LoRASwitchLinear = next(s.wrapper_type for s in _mlx_lora_type_specs() if SwitchLinear in s.base_types)
        scaled = False
    mx.random.seed(2)
    grid = dict(group_size=16, bits=4, mode="nvfp4") if scaled else dict(group_size=64, bits=4)
    dense = SwitchLinear(128, 64, 4)
    dense.weight = dense.weight * mx.array([1.0, 9.0, 0.2, 3.0])[:, None, None]
    layer = LoRASwitchLinear.from_base(dense.to_quantized(**grid, **({"global_scale": True} if scaled else {})), r=4, scale=2.0)
    layer.lora_b = mx.random.normal(layer.lora_b.shape) * 0.05

    def unpacked(packed, scales, third):
        if not scaled:
            return mx.dequantize(packed, scales, third, **grid)
        return mx.stack([mx.dequantize(packed[i], scales[i], global_scale=third[i], **grid) for i in range(4)])

    x, indices = mx.random.normal((5, 1, 1, 128)), mx.array([[0, 3], [1, 1], [2, 0], [3, 2], [1, 3]])

    def dense_ste(a, b, base=layer.linear):
        merged = unpacked(base.weight, base.scales, base.global_scale if scaled else base.biases)
        merged = merged + ((2.0 * b) @ a).astype(merged.dtype)
        fake = unpacked(*(_quantize_experts if scaled else mx.quantize)(mx.stop_gradient(merged), **grid))
        return mx.gather_mm(x, (merged + mx.stop_gradient(fake - merged)).swapaxes(-1, -2), rhs_indices=indices).sum()

    def ours(a, b):
        layer.lora_a, layer.lora_b = a, b
        return layer(x, indices).sum()

    ref = mx.grad(dense_ste, argnums=(0, 1))(layer.lora_a, layer.lora_b)
    qat.validate_mlx_qat_targets([("experts", layer.linear)], "nvfp4" if scaled else "int4")
    qat.apply_mlx_qat(layer)
    fused = _fuse_mlx_module(layer, False)
    assert mx.array_equal(layer(x, indices), fused(x, indices)).item()
    got = mx.grad(ours, argnums=(0, 1))(layer.lora_a, layer.lora_b)
    assert all(mx.allclose(g, r, rtol=1e-4, atol=1e-4).item() and float(mx.abs(g).max()) > 0 for g, r in zip(got, ref))


@pytest.mark.parametrize("o_proj_bits,scheme", [(4, "auto"), (8, "int4")])
def test_get_peft_model_qat_trains_compiled_and_survives_the_merged_4bit_save(tmp_path, o_proj_bits, scheme, capsys):
    from mlx_lm.utils import load_model

    from unsloth_zoo.mlx.utils import save_merged_model

    model = _peft(_tiny_llama(o_proj_bits=o_proj_bits), qat_scheme=scheme)
    assert ("2 of 14 QAT targets load on another grid than affine 4-bit" in capsys.readouterr().out) == (o_proj_bits == 8)
    assert sum(getattr(m, "_unsloth_mlx_qat_active", False) for _, m in model.named_modules()) == 14

    ids = mx.array([[3, 11, 19, 27, 35, 43, 51, 59] * 4])

    def loss(m):
        return nn.losses.cross_entropy(m(ids[:, :-1]).astype(mx.float32), ids[:, 1:]).mean()

    opt = optim.Adam(learning_rate=1e-2)
    grad_fn = nn.value_and_grad(model, loss)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step():
        value, grads = grad_fn(model)
        opt.update(model, grads)
        return value

    first = None
    for _ in range(5):
        value = step()
        mx.eval(state, value)
        first = first if first is not None else float(value)
    assert float(loss(model)) < first

    logits = model(ids)
    mx.eval(logits)

    class _Tok:
        def save_pretrained(self, path):
            pass

    save_merged_model(model, _Tok(), tmp_path, dequantize=False, quantize_unquantized=True)
    reloaded, _ = load_model(tmp_path)
    assert mx.array_equal(reloaded(ids), logits).item()


@pytest.mark.parametrize("grid, o_proj_bits", [((64, 4, "affine"), 8), ((64, 8, "affine"), 4), ((16, 4, "nvfp4"), 4)])
def test_merged_4bit_after_a_16bit_save_returns_to_the_qat_grids(tmp_path, grid, o_proj_bits):
    from mlx_lm.utils import load_model
    from unsloth_zoo.mlx.utils import save_merged_model

    model, keys = _tiny_llama(quantized=False), ("group_size", "bits", "mode")
    own = {"group_size": 64, "bits": o_proj_bits, "mode": "affine"}
    nn.quantize(model, *grid[:2], mode=grid[2], class_predicate=lambda p, m: hasattr(m, "to_quantized") and (own if p.endswith("o_proj") else True))
    grids = lambda m: {n: tuple(getattr(x, k) for k in keys) for n, x in m.named_modules() if hasattr(x, "bits")}
    model._config["quantization"] = {**dict(zip(keys, grid)), **{f"model.layers.{i}.self_attn.o_proj": own for i in range(2)}}
    trained = grids(model)
    assert len(set(trained.values())) == 2
    model, tok = _peft(model, target_modules=["q_proj", "o_proj"]), type("Tok", (), {"save_pretrained": lambda self, path: None})()
    save_merged_model(model, tok, tmp_path / "dense", dequantize=True)
    assert not grids(load_model(tmp_path / "dense")[0])
    if o_proj_bits == 8:  # a language tower trained through mlx-vlm keeps its grids too
        model._config["vision_config"] = {}
    save_merged_model(model, tok, tmp_path / "packed", quantize_unquantized=True)
    assert grids(load_model(tmp_path / "packed")[0]) == trained


def test_a_16bit_save_unpacks_multi_head_layers_and_keeps_expert_scales(tmp_path):
    from mlx_lm.models.mla import MultiLinear, QuantizedMultiLinear
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear, SwitchLinear
    from unsloth_zoo.mlx.loader import _quant_config_from_resolved_map
    from unsloth_zoo.mlx.utils import _effective_mlx_quantization_map, save_merged_model

    model, tok = _tiny_llama(), type("Tok", (), {"save_pretrained": lambda self, path: None})()
    model.heads = MultiLinear(128, 64, 2).to_quantized(64, 4)
    model.block = nn.Module()
    model.block.linear = nn.QuantizedLinear(128, 64, group_size=64, bits=4)
    model.experts = SwitchLinear(128, 64, 3, bias=False).to_quantized(16, 4, "nvfp4", global_scale=True)
    recorded, plain = _effective_mlx_quantization_map(model)["experts"], {"group_size": 16, "bits": 4, "mode": "nvfp4"}
    # An adapter cannot have its base rebuilt with these scales, so its reload asks for the quant_predicate instead.
    assert _quant_config_from_resolved_map({"experts": recorded}) is None and _quant_config_from_resolved_map({"experts": plain})
    want = mx.dequantize(model.heads.weight, model.heads.scales, model.heads.biases, 64, 4)
    model = _peft(model, target_modules=["q_proj"])
    save_merged_model(model, tok, tmp_path / "dense", dequantize=True)
    dense = mx.load(str(tmp_path / "dense" / "model.safetensors"))
    assert not any(k.endswith(".scales") for k in dense) and mx.array_equal(dense["heads.weight"], want).item()
    packed = model
    assert type(packed.block.linear) is nn.QuantizedLinear and type(packed.heads) is QuantizedMultiLinear and packed.heads.group_size == 64
    assert type(packed.experts) is QuantizedSwitchLinear and packed.experts.global_scale.shape == (3,)
    assert recorded == {**plain, "global_scale": True}


@pytest.mark.parametrize("scheme", [True, "nvfp4"])
def test_full_finetuning_qat_trains_and_merged_4bit_ships_its_forward(tmp_path, scheme):
    from mlx_lm.utils import load_model
    from unsloth_zoo.mlx.loader import _with_full_finetuning_qat
    from unsloth_zoo.mlx.utils import _enrich_mlx_adapter_config, save_merged_model

    model = _set_full_finetuning(_tiny_llama(quantized=False))
    _with_full_finetuning_qat(lambda **kwargs: (model, None))(qat_scheme=scheme)
    ids = mx.array([[3, 11, 19, 27, 35, 43, 51, 59] * 4])
    loss = lambda m: nn.losses.cross_entropy(m(ids[:, :-1]).astype(mx.float32), ids[:, 1:]).mean()
    opt, grad_fn, first = optim.Adam(learning_rate=1e-3), nn.value_and_grad(model, loss), float(loss(model))
    for _ in range(3):
        opt.update(model, grad_fn(model)[1])
    assert float(loss(model)) < first
    mx.eval(logits := model(ids))
    save_merged_model(model, type("Tok", (), {"save_pretrained": lambda self, path: None})(), tmp_path, dequantize=False, quantize_unquantized=True)
    reloaded, config = load_model(tmp_path)
    assert mx.array_equal(reloaded(ids), logits).item()
    assert config["unsloth_mlx_qat_scheme"] == _enrich_mlx_adapter_config(model, {})["unsloth_mlx_qat_scheme"] == ("auto" if scheme is True else scheme)


def test_full_finetuning_qat_covers_the_expert_and_multi_head_layers_merged_4bit_quantizes():
    from mlx_lm.models.mla import MultiLinear
    from mlx_lm.models.switch_layers import SwitchLinear
    from unsloth_zoo.mlx.qat import apply_mlx_full_finetuning_qat
    from unsloth_zoo.mlx.utils import _quantize_merged_model_for_save

    mx.random.seed(3)
    model, gate = nn.Module(), nn.Module()
    model.experts, model.heads, model._config = SwitchLinear(128, 64, 4), MultiLinear(128, 64, 2), {}
    x, indices = mx.random.normal((5, 1, 1, 128)), mx.array([[0, 3], [1, 1], [2, 0], [3, 2], [1, 3]])
    h, h_out = mx.random.normal((3, 2, 5, 128)), mx.random.normal((3, 2, 5, 64))
    experts, heads = model.experts.to_quantized(group_size=64, bits=4), model.heads.to_quantized(64, 4)
    assert apply_mlx_full_finetuning_qat(model, "int4") == 2
    assert all(mx.array_equal(a, b).item() for a, b in [(model.experts(x, indices), experts(x, indices)), (model.heads(h), heads(h))])
    assert mx.array_equal(model.heads(h_out, transpose=False), heads(h_out, transpose=False)).item()
    grad = nn.value_and_grad(model, lambda m: (m.heads(h_out, transpose=False) ** 2).sum())(model)[1]["heads"]["weight"]
    assert mx.allclose(grad, mx.grad(lambda w: ((h_out @ w) ** 2).sum())(mx.dequantize(heads.weight, heads.scales, heads.biases, group_size=64, bits=4)), rtol=1e-3, atol=1e-3).item()
    gate.proj, gate._config = nn.Linear(128, 64), {"torch_dtype": "bfloat16"}  # a float32 input a bfloat16 model casts itself stays float32
    gate.set_dtype(mx.bfloat16)
    exported, _ = gate.proj.to_quantized(group_size=64, bits=4), apply_mlx_full_finetuning_qat(gate, "int4")
    assert mx.array_equal(gate.proj(h), exported(h)).item() and gate.proj(h).dtype == mx.float32
    from mlx_lm.models.afm7 import FusedLinear
    model = nn.Module()  # a width the global or the layer's own group size does not divide stays dense in both, as does AFM7's fused layer
    model.fused = FusedLinear(128, [64, 32])
    model.narrow, model.odd, model.wide, model.kept = nn.Linear(96, 32), nn.Linear(192, 32), nn.Linear(128, 64), nn.Linear(128, 64)
    model._config, model.cast_predicate = {"torch_dtype": "bfloat16"}, lambda key: key != "kept.weight"
    model.quant_predicate = lambda path, module: {"narrow": {"group_size": 32, "bits": 8}, "odd": {"group_size": 128, "bits": 8}}.get(path, True)
    assert apply_mlx_full_finetuning_qat(model, "int4") == 2 and (model.wide._unsloth_qat_dtype, model.kept._unsloth_qat_dtype) == (mx.bfloat16, mx.float32)
    model = _quantize_merged_model_for_save(model)
    assert type(model.narrow) is nn.Linear and type(model.odd) is nn.Linear and type(model.fused) is FusedLinear and isinstance(model.wide, nn.QuantizedLinear)


@pytest.mark.parametrize("text_only", [True, False])
def test_full_qat_vlm_saves_only_simulated_layers(tmp_path, text_only):
    from unsloth_zoo.mlx.qat import apply_mlx_full_finetuning_qat
    from unsloth_zoo.mlx.utils import save_merged_model

    model = _text_only_vlm(quantized=False)
    model._unsloth_text_only_vlm = text_only
    model._config = {"model_type": "llama", "vision_config": {}}
    model.vision_tower, model.audio_tower, model.connector = (nn.Linear(128, 128) for _ in range(3))
    apply_mlx_full_finetuning_qat(model, "int8")
    trained = {n for n, m in model.named_modules() if hasattr(m, "_unsloth_qat_grid")}
    assert trained and all(n.startswith("language_model.") for n in trained)
    save_merged_model(model, type("Tok", (), {"save_pretrained": lambda self, path: None})(), tmp_path, quantize_unquantized=True)
    import json
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["unsloth_mlx_qat_scheme"] == "int8"
    assert config["quantization"]["bits"] == 8 and config["quantization"]["mode"] == "affine"
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert {n.removesuffix(".scales") for n in saved if n.endswith(".scales")} == trained


def test_peft_format_adapter_save_matches_plain_lora(tmp_path):
    from unsloth_zoo.mlx.utils import save_lora_adapters

    files = {}
    for scheme in ("auto", None):
        out = tmp_path / str(scheme)
        save_lora_adapters(_peft(_tiny_llama(), qat_scheme=scheme, random_state=3407), out, adapter_format="peft")
        # Digests, not bytes: pytest's diff of two large byte dicts runs for many minutes.
        files[scheme] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    assert files["auto"] == files[None]


def _set_full_finetuning(model):
    model._unsloth_full_finetuning = True
    return model


@pytest.mark.parametrize("kwargs", [{"lora_dropout": 0.1}, {"use_dora": True}], ids=["dropout", "dora"])
def test_an_adapter_qat_cannot_fold_trains_as_plain_qlora(kwargs, capsys):
    model = _peft(_tiny_llama(), **kwargs)
    assert not any(getattr(m, "_unsloth_mlx_qat_active", False) for _, m in model.named_modules())
    assert "trains as plain QLoRA" in capsys.readouterr().out


def test_the_float32_merge_takes_qat_layers():
    from unsloth_zoo.mlx import qat, utils

    qat.apply_mlx_qat(layer := _lora(False, mx.float32))
    assert isinstance(utils._fuse_mlx_lora_float32(layer, True, "q_proj"), nn.Linear)


_REFUSALS = [
    ("torchao scheme", {"qat_scheme": "fp8-int4"}, NotImplementedError, None),
    ("unknown scheme", {"qat_scheme": "int3"}, NotImplementedError, None),
    ("non-string scheme", {"qat_scheme": 4}, TypeError, None),
    ("bit mismatch", {"qat_scheme": "int8"}, ValueError, None),
    ("mode mismatch", {"qat_scheme": "nvfp4"}, ValueError, None),
    ("no targets", {"finetune_language_layers": False}, ValueError, None),
    ("unquantized base", {}, ValueError, lambda: _tiny_llama(quantized=False)),
    ("dropout on an unquantized base", {"lora_dropout": 0.1}, ValueError, lambda: _tiny_llama(quantized=False)),
    ("full_finetuning", {}, NotImplementedError, lambda: _set_full_finetuning(_tiny_llama())),
]


@pytest.mark.parametrize("kwargs,error,make", [r[1:] for r in _REFUSALS], ids=[r[0] for r in _REFUSALS])
def test_refused_requests_leave_the_model_untouched(kwargs, error, make):
    model = make() if make else _tiny_llama()
    before = tree_flatten(model.trainable_parameters())
    with pytest.raises(error):
        _peft(model, **kwargs)
    assert not any(isinstance(m, LoRALinear) for _, m in model.named_modules())
    assert [k for k, _ in tree_flatten(model.trainable_parameters())] == [k for k, _ in before]


def _text_only_vlm(quantized=True):
    # A text model loaded through mlx-vlm: get_peft_model takes the VLM branch.
    model = nn.Module()
    model.language_model = _tiny_llama(quantized)
    model.config = type("C", (), {"hidden_size": 128})()
    model._is_vlm_model = True
    model._unsloth_text_only_vlm = True
    return model


@pytest.mark.parametrize("kwargs,make", [
    ({"qat_scheme": "int8"}, _text_only_vlm),
    ({}, lambda: _text_only_vlm(quantized=False)),
], ids=["bit mismatch", "unquantized base"])
def test_text_only_vlm_is_validated_before_mutation(kwargs, make):
    model = make()
    with pytest.raises(ValueError):
        _peft(model, **kwargs)
    assert not any(isinstance(m, LoRALinear) for _, m in model.named_modules())
    assert tree_flatten(model.trainable_parameters())


def test_the_fallback_needs_only_targets_quantized_on_the_scheme():
    from mlx_lm.models.switch_layers import SwitchLinear
    from mlx_vlm.quantization.nvfp4 import ScaledQuantizedLinear
    from unsloth_zoo.mlx.qat import validate_mlx_qat_targets

    expert = SwitchLinear(64, 32, 2).to_quantized(group_size=16, bits=4, mode="nvfp4")
    expert.global_scale = mx.ones((2,))
    scaled = ScaledQuantizedLinear(nn.QuantizedLinear(64, 32, group_size=16, bits=4, mode="nvfp4"), mx.ones(()), "weight_global_scale")
    validate_mlx_qat_targets([("experts", expert), ("q", scaled)], "nvfp4", merged=False)
    for rest, scheme, merged, error in (([("q", scaled)], "nvfp4", True, "1 are not"), ([("q", nn.QuantizedLinear(64, 32))], "mxfp8", False, "load as 4-bit affine")):
        with pytest.raises(ValueError, match=error):
            validate_mlx_qat_targets([("experts", expert), *rest], scheme, merged=merged)


def test_text_only_vlm_trains_the_language_tower_with_qat():
    model = _peft(_text_only_vlm())
    patched = [n for n, m in model.named_modules() if getattr(m, "_unsloth_mlx_qat_active", False)]
    assert len(patched) == 14 and all(n.startswith("language_model.") for n in patched)


@pytest.mark.parametrize("language", [True, False])
def test_vlm_trains_every_quantized_tower_with_qat(language):
    model = _text_only_vlm()
    model._unsloth_text_only_vlm, model.vision_tower = False, nn.Module()
    peft = partial(_peft, target_modules=["q_proj", "fc1", "fc2"], finetune_vision_layers=True, finetune_language_layers=language)
    refused = [nn.QuantizedLinear(128, 128, group_size=32, bits=4, mode="mxfp4"), nn.QuantizedLinear(128, 128, bits=8)]
    for model.vision_tower.fc1 in refused:
        with pytest.raises((NotImplementedError, ValueError), match="fc1 is"):
            peft(model, qat_scheme="int4")
        assert not any(isinstance(m, LoRALinear) for _, m in model.named_modules())
    model.vision_tower.fc1, model.vision_tower.fc2 = nn.QuantizedLinear(128, 128), nn.Linear(128, 128)
    for _ in range(2):
        model = peft(model)
        patched = [n for n, m in model.named_modules() if getattr(m, "_unsloth_mlx_qat_active", False)]
        assert sorted(n.rpartition(".")[2] for n in patched) == ["fc1", *["q_proj"] * (2 * language)]
    for model.vision_tower.fc1.linear in refused:
        with pytest.raises((NotImplementedError, ValueError), match="fc1 is"):
            peft(model, qat_scheme="int4")


@pytest.mark.parametrize("language", [False, True])
def test_vision_targets_keep_their_own_grids_without_decoder_matches(language):
    model = _text_only_vlm()
    model._unsloth_text_only_vlm = False
    model.vision_tower = nn.Module()
    model.vision_tower.fc1 = nn.QuantizedLinear(128, 128, bits=4)
    model.multi_modal_projector = nn.QuantizedLinear(128, 128, bits=8)
    peft = partial(_peft, target_modules=["fc1"], train_projector=True,
                   finetune_vision_layers=True, finetune_language_layers=language)
    with pytest.raises(ValueError, match="multi_modal_projector is 8-bit"):
        peft(model, qat_scheme="int4")
    assert not any(isinstance(m, LoRALinear) for _, m in model.named_modules())
    for _ in range(2):
        model = peft(model)
        x = mx.random.normal((4, 128))
        for layer in (model.vision_tower.fc1, model.multi_modal_projector):
            assert layer._unsloth_mlx_qat_active
            assert mx.array_equal(layer(x), layer.fuse()(x)).item()
            _, grads = nn.value_and_grad(layer, lambda m: m(x).square().mean())(layer)
            assert 0 < mx.linalg.norm(grads["lora_b"]).item() < float("inf")


def test_quantized_experts_never_silently_fall_back_to_plain_lora():
    from mlx_lm.models.switch_layers import QuantizedSwitchLinear

    model = _text_only_vlm()
    model._unsloth_text_only_vlm = False
    model.vision_tower = nn.Module()
    model.vision_tower.fc1 = QuantizedSwitchLinear(128, 128, 2)
    peft = partial(_peft, target_modules=["q_proj", "fc1"], finetune_vision_layers=True)
    with pytest.raises(NotImplementedError, match="vision_tower.fc1"):
        peft(model)
    assert isinstance(model.vision_tower.fc1, QuantizedSwitchLinear)
    model = peft(model, qat_scheme=None)
    with pytest.raises(NotImplementedError, match="vision_tower.fc1"):
        peft(model)
