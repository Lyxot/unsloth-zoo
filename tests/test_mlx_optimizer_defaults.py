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

"""Real-mlx optimizer defaults vs installed torch; the shim cannot answer these."""

import inspect
import math
import types

import numpy as np
import pytest

_SKIP = "Requires a real mlx runtime (Apple Silicon Metal, or Linux mlx-cpu)"

mx = pytest.importorskip("mlx.core", reason=_SKIP)
optim = pytest.importorskip("mlx.optimizers", reason=_SKIP)
# Another module may have installed the shim first; its **kw signatures lie.
if "mlx_simulation" in (getattr(mx, "__file__", "") or ""):
    pytest.skip(_SKIP, allow_module_level=True)

from unsloth_zoo.mlx.optimizers_ademamix import AdEMAMix
from unsloth_zoo.mlx.optimizers_muon import Muon


@pytest.fixture(autouse=True)
def _real_mlx_still_bound():
    # A shim installed by an earlier module at run time rebinds sys.modules and the trainer's `optim`.
    import sys
    trainer = sys.modules.get("unsloth_zoo.mlx.trainer")
    bound = [sys.modules.get("mlx.core"), sys.modules.get("mlx.optimizers"), getattr(trainer, "optim", None)]
    if any("mlx_simulation" in (getattr(m, "__file__", "") or "") for m in bound if m is not None):
        pytest.skip(_SKIP)


def _torch_default(torch_class_name, parameter):
    import torch

    cls = getattr(torch.optim, torch_class_name)
    default = inspect.signature(cls).parameters[parameter].default
    assert default is not inspect.Parameter.empty
    return default


def _mlx_default(mlx_class_name, parameter):
    cls = getattr(optim, mlx_class_name)
    default = inspect.signature(cls).parameters[parameter].default
    assert default is not inspect.Parameter.empty
    return default


def _build(optim_name, **config_kwargs):
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    class DummyModel:
        def trainable_parameters(self):
            return {}

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model = DummyModel()
    trainer.args = MLXTrainingConfig(optim=optim_name, **config_kwargs)
    return trainer._build_optimizer(total_steps=4)


def test_real_mlx_adagrad_is_built_with_the_torch_epsilon():
    expected = _torch_default("Adagrad", "eps")
    mlx_own_default = _mlx_default("Adagrad", "eps")
    assert mlx_own_default != expected, (
        "MLX now defaults Adagrad eps to torch's value, so this test no longer "
        "distinguishes a pinned epsilon from an unpinned one -- re-derive it"
    )

    optimizer = _build("adagrad")

    assert optimizer.eps == pytest.approx(expected, rel=1e-12), (
        f"real MLX Adagrad was left on {optimizer.eps!r}; an `optim='adagrad'` "
        f"recipe gets torch's {expected!r} on the HF backend"
    )


@pytest.mark.parametrize("optim_name,mlx_class,torch_class,parameter", [
    ("rmsprop",  "RMSprop",  "RMSprop",  "eps"),
    ("rmsprop",  "RMSprop",  "RMSprop",  "alpha"),
    ("adadelta", "AdaDelta", "Adadelta", "eps"),
    ("adadelta", "AdaDelta", "Adadelta", "rho"),
    ("adamax",   "Adamax",   "Adamax",   "eps"),
])
def test_remaining_defaults_still_agree_with_torch(
    optim_name, mlx_class, torch_class, parameter,
):
    mlx_value = _mlx_default(mlx_class, parameter)
    torch_value = _torch_default(torch_class, parameter)

    assert mlx_value == pytest.approx(torch_value, rel=1e-12), (
        f"MLX {mlx_class} default {parameter}={mlx_value!r} no longer matches "
        f"torch's {torch_value!r}; _build_optimizer must now pin {parameter} "
        f"explicitly for {optim_name}, the way it already pins Adagrad's eps"
    )


_ADAMAX_LR = 1e-2
_ADAMAX_BETAS = (0.9, 0.999)
_ADAMAX_EPS = 1e-8


def _adamax_case():
    initial = np.arange(4, dtype=np.float32).reshape(2, 2) / 4.0
    base = np.array([[0.3, -0.7], [0.05, 0.9]], dtype=np.float32)
    return initial, [base * (1 + i) for i in range(5)]


def _mlx_adamax_trajectory(cls, initial_weight, gradients):
    import mlx.nn as nn

    model = nn.Linear(2, 2, bias=False)
    model.update({"weight": mx.array(initial_weight)})
    optimizer = cls(
        learning_rate=_ADAMAX_LR, betas=_ADAMAX_BETAS, eps=_ADAMAX_EPS,
    )
    trajectory = []
    for gradient in gradients:
        optimizer.update(model, {"weight": mx.array(gradient)})
        mx.eval(model.parameters(), optimizer.state)
        trajectory.append(np.array(model.parameters()["weight"], copy=True))
    return trajectory


def _torch_adamax_trajectory(initial_weight, gradients):
    import torch

    parameter = torch.nn.Parameter(torch.tensor(initial_weight))
    optimizer = torch.optim.Adamax(
        [parameter], lr=_ADAMAX_LR, betas=_ADAMAX_BETAS, eps=_ADAMAX_EPS,
    )
    trajectory = []
    for gradient in gradients:
        parameter.grad = torch.tensor(gradient)
        optimizer.step()
        optimizer.zero_grad()
        trajectory.append(parameter.detach().numpy().copy())
    return trajectory


def test_adamax_tracks_torch_adamax_step_for_step():
    # Tolerance: fp32 rounding plus eps placement (denominator vs torch's max).
    from unsloth_zoo.mlx.trainer import _BiasCorrectedAdamax

    initial, gradients = _adamax_case()
    expected = _torch_adamax_trajectory(initial, gradients)
    got = _mlx_adamax_trajectory(_BiasCorrectedAdamax, initial, gradients)

    for step, (mlx_weight, torch_weight) in enumerate(zip(got, expected), start=1):
        assert np.abs(mlx_weight - torch_weight).max() < 1e-6, (
            f"step {step} diverged from torch.optim.Adamax: "
            f"{mlx_weight} vs {torch_weight}"
        )


def test_plain_mlx_adamax_still_needs_the_correction():
    # Canary: if MLX adds the correction upstream, drop _BiasCorrectedAdamax.
    initial, gradients = _adamax_case()
    expected = _torch_adamax_trajectory(initial, gradients)
    got = _mlx_adamax_trajectory(optim.Adamax, initial, gradients)

    ratio = np.abs(got[0] - initial).max() / np.abs(expected[0] - initial).max()
    assert ratio == pytest.approx(1.0 - _ADAMAX_BETAS[0], rel=1e-4), (
        "stock MLX Adamax no longer scales its first step by (1 - beta1); "
        f"ratio to torch is {ratio}, so re-derive _BiasCorrectedAdamax"
    )


def test_adagrad_step_stays_bounded_by_the_learning_rate():
    import mlx.nn as nn

    lr = 1e-3
    for scale in (0.0, 1e-12, 1e-10, 1e-9, 1e-8, 1e-6, 1.0):
        model = nn.Linear(2, 2, bias=False)
        model.update({"weight": mx.zeros((2, 2))})
        optimizer = optim.Adagrad(learning_rate=lr, eps=1e-10)
        gradient = {"weight": mx.full((2, 2), scale)}
        for _ in range(3):
            optimizer.update(model, gradient)
            mx.eval(model.parameters(), optimizer.state)
        moved = mx.abs(model.parameters()["weight"]).max().item()
        assert moved == moved, f"NaN at gradient scale {scale}"
        assert moved <= 3 * lr + 1e-12, (
            f"gradient scale {scale} moved the weight {moved} past the "
            f"{3 * lr} bound Adagrad's own denominator guarantees"
        )


def _bnb_ademamix(p, grads, lr, betas, alpha, eps, t_alpha, t_beta3):
    (b1, b2, b3_max), p = betas, p.astype(np.float64)
    m1, m2, nu = np.zeros_like(p), np.zeros_like(p), np.zeros_like(p)
    for t, g in enumerate(grads, start=1):
        a, b3 = (alpha if not t_alpha else min(t * alpha / t_alpha, alpha)), b3_max
        if t_beta3:
            l1, l3, s = math.log(b1), math.log(b3_max), t / t_beta3
            b3 = min(math.exp(l1 * l3 / ((1 - s) * l3 + s * l1)), b3_max)
        m1, m2, nu = b1 * m1 + (1 - b1) * g, b3 * m2 + (1 - b3) * g, b2 * nu + (1 - b2) * g * g
        p = p - lr * (m1 / (1 - b1**t) + a * m2) / (np.sqrt(nu) / math.sqrt(1 - b2**t) + eps)
    return p


@pytest.mark.parametrize("t_alpha,t_beta3", [(None, None), (7, 11), (0, 0)])
def test_ademamix_matches_bitsandbytes_reference(t_alpha, t_beta3):
    param, *grads = np.random.default_rng(0).standard_normal((21, 4, 6)).astype(np.float32)
    kwargs = dict(betas=(0.9, 0.999, 0.9999), alpha=5.0, eps=1e-8, t_alpha=t_alpha, t_beta3=t_beta3)
    optimizer, weights = AdEMAMix(learning_rate=1e-3, **kwargs), {"w": mx.array(param)}
    # Compiled, as the trainer runs it: the warmups must stay on the step array.
    update = mx.compile(lambda w, g: optimizer.apply_gradients(g, w), inputs=optimizer.state, outputs=optimizer.state)
    for grad in grads:
        weights = update(weights, {"w": mx.array(grad)})
        mx.eval(weights, optimizer.state)
    np.testing.assert_allclose(np.array(weights["w"]), _bnb_ademamix(param, grads, 1e-3, **kwargs), rtol=0, atol=2e-6)


def test_ademamix_beta3_warmup_moves_the_slow_moment_of_bfloat16_weights():
    # The step-1 warmup beta3 is ~0.999, which bfloat16 rounds to 1.
    optimizer = AdEMAMix(learning_rate=1e-3, t_beta3=10)
    optimizer.apply_gradients({"w": mx.ones((2, 3), dtype=mx.bfloat16)}, {"w": mx.zeros((2, 3), dtype=mx.bfloat16)})
    expected = 1 - math.exp(math.log(0.9) * math.log(0.9999) / (0.9 * math.log(0.9999) + 0.1 * math.log(0.9)))
    np.testing.assert_allclose(np.array(optimizer.state["w"]["m2"].astype(mx.float32)), expected, rtol=0.01)
    for _ in range(10):
        optimizer.apply_gradients({"w": mx.zeros((2, 3), dtype=mx.bfloat16)}, {"w": mx.zeros((2, 3), dtype=mx.bfloat16)})
    assert float(optimizer.state["w"]["nu"].max()) < 0.000995


def test_trainer_builds_ademamix_and_lion_for_the_cuda_names():
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    trainer = MLXTrainer.__new__(MLXTrainer)
    trainer.model = None
    trainer.args = MLXTrainingConfig(optim="paged_ademamix_8bit", weight_decay=0.1, optim_args="alpha=8,beta3=0.999,t_alpha=5")
    optimizer = trainer._build_optimizer(total_steps=4)
    assert isinstance(optimizer, AdEMAMix) and (optimizer.alpha, optimizer.betas[2], optimizer.t_alpha) == (8.0, 0.999, 5)
    assert trainer._manual_weight_decay == pytest.approx(0.1)
    trainer.args = MLXTrainingConfig(optim="paged_lion_8bit", learning_rate=0.0)
    optimizer, weights = trainer._build_optimizer(total_steps=4), {"w": mx.zeros((4,), mx.bfloat16)}
    for _ in range(1000):
        mx.eval(weights := optimizer.apply_gradients({"w": mx.ones((4,), mx.bfloat16)}, weights), optimizer.state)
    assert weights["w"].dtype == mx.bfloat16 and float(optimizer.state["w"]["m"][0]) == pytest.approx(1 - 0.999**1000, rel=1e-4)


def _cuda_muon(p, grads, lr, ratio, mu=0.95):
    def orthogonalize(x):
        tall = x.shape[-2] > x.shape[-1]
        x = x.swapaxes(-1, -2) if tall else x
        x = x / (np.linalg.norm(x, axis=(-2, -1), keepdims=True) + 1e-7)
        for _ in range(5):
            x = 3.4445 * x + (-4.7750 * (gram := x @ x.swapaxes(-1, -2)) + 2.0315 * gram @ gram) @ x
        return x.swapaxes(-1, -2) if tall else x
    p, buf = p.astype(np.float64), np.zeros_like(p, dtype=np.float64)
    for g in grads:
        buf = mu * buf + (1 - mu) * g
        p = p - lr * ratio * orthogonalize((1 - mu) * g + mu * buf)
    return p


# CUDA's (out, in) shapes: LoRA A (8, 64), mlx-lm (64, 8); experts (16, 24); PEFT expert LoRA A (8, 24), B (16, 8).
_PEFT = {"experts.lora_a": (lambda w: w.reshape(8, 24), lambda w: w.reshape(4, 2, 24)),
         "experts.lora_b": (lambda w: w.transpose(1, 0, 2).reshape(16, 8), lambda w: w.reshape(16, 4, 2).transpose(1, 0, 2))}


@pytest.mark.parametrize("adjust_lr_fn,ratios", [("match_rms_adamw", (0.2 * 8, 0.2 * math.sqrt(24), 0.2 * math.sqrt(24), 0.8)),
                                                 ("original", (1, 1, 1, math.sqrt(2)))])
def test_muon_scales_and_routes_like_cuda_unsloth_muon(adjust_lr_fn, ratios):
    from mlx.utils import tree_flatten, tree_unflatten

    shapes = {"q_proj.lora_a": (64, 8), "mlp.experts.weight": (4, 16, 24), "experts.lora_a": (4, 2, 24),
              "experts.lora_b": (4, 16, 2), "embed_tokens.weight": (100, 64)}
    rng = np.random.default_rng(0)
    weights, *grads = [{k: rng.standard_normal(s).astype(np.float32) for k, s in shapes.items()} for _ in range(4)]
    as_tree = lambda flat: tree_unflatten([(k, mx.array(v)) for k, v in flat.items()])
    optimizer, tree = Muon(learning_rate=1e-3, adjust_lr_fn=adjust_lr_fn), as_tree(weights)
    update = mx.compile(lambda w, g: optimizer.apply_gradients(g, w), inputs=optimizer.state, outputs=optimizer.state)
    for grad in grads:
        tree = update(tree, as_tree(grad))
        mx.eval(tree, optimizer.state)
    tree, adamw, embed = dict(tree_flatten(tree)), optim.AdamW(learning_rate=1e-3, weight_decay=0.0, bias_correction=True), {"w": mx.array(weights["embed_tokens.weight"])}
    for key, ratio in zip(("q_proj.lora_a", "mlp.experts.weight", "experts.lora_a", "experts.lora_b"), ratios):
        to, back = _PEFT.get(key, (lambda w: w, lambda w: w))
        expected = back(_cuda_muon(to(weights[key]), [to(g[key]) for g in grads], 1e-3, ratio))
        np.testing.assert_allclose(np.array(tree[key]), expected, rtol=0, atol=2e-6)
    for grad in grads:
        embed = adamw.apply_gradients({"w": mx.array(grad["embed_tokens.weight"])}, embed)
    np.testing.assert_allclose(np.array(tree["embed_tokens.weight"]), np.array(embed["w"]), rtol=0, atol=1e-6)


def test_muon_steps_each_projection_of_a_fused_weight_as_cuda_does(monkeypatch):
    import mlx.nn as nn
    from mlx_lm.models import phi3
    from unsloth_zoo.mlx.optimizers_muon import muon_fused_blocks

    args = phi3.ModelArgs(model_type="phi3", hidden_size=16, num_hidden_layers=1, intermediate_size=24, num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=32, num_key_value_heads=2)
    model, mla, gdn, tree = nn.Module(), nn.Module(), nn.Module(), lambda value: {"attn": {"qkv_proj": {"weight": mx.array(value)}}}
    mla.kv_a_proj_with_mqa, mla.kv_lora_rank, mla.qk_rope_head_dim = nn.Linear(16, 12), 8, 4
    gdn.in_proj_qkv, gdn.key_dim, gdn.value_dim = nn.Linear(16, 20), 6, 8
    model.attn, model.mlp, model.mla, model.gdn = phi3.Attention(args), phi3.MLP(16, 24), mla, gdn
    key, blocks = "attn.qkv_proj.weight", muon_fused_blocks(model)
    assert blocks == {key: [16, 24], "mlp.gate_up_proj.weight": [24], "mla.kv_a_proj_with_mqa.weight": [8], "gdn.in_proj_qkv.weight": [6, 12]}
    w, g = np.random.default_rng(0).standard_normal((2, 32, 16)).astype(np.float32)
    for split, cuts in ((True, blocks[key]), (False, [])):
        got = Muon(learning_rate=1e-3, fused_blocks=blocks, split_fused=split).apply_gradients(tree(g), tree(w))["attn"]["qkv_proj"]["weight"]
        expected = [_cuda_muon(p, [d], 1e-3, 0.2 * math.sqrt(max(p.shape))) for p, d in zip(np.split(w, cuts), np.split(g, cuts))]
        np.testing.assert_allclose(np.array(got), np.concatenate(expected), rtol=0, atol=2e-6)
    monkeypatch.setenv("UNSLOTH_MUON_SPLIT_FUSED", "off")
    assert muon_fused_blocks(model) == {}


def test_muon_splits_packed_projections_on_request_as_cuda_does(monkeypatch):
    import mlx.nn as nn
    from mlx_lm.models import dbrx, gpt2, gpt_bigcode, qwen
    from unsloth_zoo.mlx.optimizers_muon import muon_fused_blocks

    model, size = nn.Module(), dict(n_embd=16, n_head=4)
    big = lambda multi_query: gpt_bigcode.Attention(types.SimpleNamespace(**size, multi_query=multi_query, attn_pdrop=0))
    model.gpt2, model.shared, model.whole = gpt2.Attention(types.SimpleNamespace(**size)), big(True), big(False)
    model.dbrx = dbrx.Attention(types.SimpleNamespace(n_heads=4, d_model=16, attn_config=dict(kv_n_heads=2, clip_qkv=8, rope_theta=1e4)))
    model.qwen = qwen.Attention(types.SimpleNamespace(hidden_size=16, num_attention_heads=4, kv_channels=4, no_bias=True, rotary_emb_base=1e4))
    assert muon_fused_blocks(model) == {}
    monkeypatch.setenv("UNSLOTH_MUON_SPLIT_PACKED", "1")
    assert muon_fused_blocks(model) == {"gpt2.c_attn.weight": [16, 32], "shared.c_attn.weight": [16, 20], "dbrx.Wqkv.weight": [16, 24]}


def test_trainer_builds_muon_for_muon_8bit_with_the_cuda_optim_args():
    import mlx.nn as nn

    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    trainer, model = MLXTrainer.__new__(MLXTrainer), nn.Module()
    # By structure: an mlx-lm `output` head, a position table as wide as proj, DBRX's norm-named NormAttnNorm block.
    model.tok, model.output, model.ln, model.proj = nn.Embedding(100, 8), nn.Linear(8, 100, bias=False), nn.RMSNorm(8), nn.Linear(8, 8)
    model.pos, model.blk = nn.Embedding(8, 8), type("NormAttnNorm", (nn.Module,), {})()
    model.blk.norm, model.blk.attn, model.blk.gate_up_proj = nn.RMSNorm(8), nn.Linear(8, 8), nn.Linear(8, 8)
    trainer.model, trainer.args = model, MLXTrainingConfig(optim="muon_8bit", optim_args="adjust_lr_fn=match_rms_adamw_unit,batched=true", adam_beta2=0.95, weight_decay=0.05)
    optimizer = trainer._build_optimizer(total_steps=4)
    assert isinstance(optimizer, Muon) and (optimizer.adjust_lr_fn, optimizer.betas, optimizer.fused_blocks) == ("match_rms_adamw_unit", (0.9, 0.95), {"blk.gate_up_proj.weight": [4]})
    assert trainer._manual_weight_decay == pytest.approx(0.05) and optimizer.adamw_paths == {"tok.weight", "output.weight", "ln.weight", "pos.weight", "blk.norm.weight"}
    optimizer.init(model.trainable_parameters())
    assert "m" in optimizer.state["output"]["weight"] and "m" not in optimizer.state["proj"]["weight"]
    for optim_args, error in (("ns_coefficients=1", "does not understand optim_args key 'ns_coefficients'"), ("nesterov=ture", "is not a boolean"),
                              ("batched=maybe", "batched='maybe' is not a boolean"), ("ns_dtype=fp8", "is not bf16")):
        trainer.args = MLXTrainingConfig(optim="muon", optim_args=optim_args)
        with pytest.raises(ValueError, match=error):
            trainer._build_optimizer(total_steps=4)


def test_muon_adamw_weights_in_bfloat16_forget_an_old_gradient():
    optimizer, params = Muon(learning_rate=1e-3, adamw_paths={"w"}), {"w": mx.zeros((2, 3), dtype=mx.bfloat16)}
    params = optimizer.apply_gradients({"w": mx.ones((2, 3), dtype=mx.bfloat16)}, params)
    for _ in range(1000):
        params = optimizer.apply_gradients({"w": mx.zeros((2, 3), dtype=mx.bfloat16)}, params)
    np.testing.assert_allclose(np.array(optimizer.state["w"]["v"]), 0.001 * 0.999**1000, rtol=0.01)
    assert params["w"].dtype == mx.bfloat16


def test_muon_resumes_the_state_of_mlx_own_muon():
    weights = {"norm": {"weight": mx.ones((8,))}, "proj": {"weight": mx.ones((8, 8))}}
    optimizer = Muon(learning_rate=1e-3)
    optimizer.state = {"step": mx.array(3), "learning_rate": mx.array(1e-3), **{k: {"weight": {"v": v["weight"]}} for k, v in weights.items()}}
    optimizer.init(weights)
    updated = optimizer.apply_gradients(weights, weights)
    assert all(sorted(optimizer.state[k]["weight"]) == ["v"] and bool(mx.all(updated[k]["weight"] < 1)) for k in weights)
