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

"""Real-runtime: MLX REAP scores, prunes and saves stacked-expert MoE models."""

import json

import numpy as np
import pytest
try:
    import mlx.core as mx
    import mlx.nn as nn
    _METAL = mx.metal.is_available()
except Exception:
    pytest.skip("requires mlx", allow_module_level=True)
pytestmark = pytest.mark.skipif(not _METAL, reason="requires Apple Silicon Metal")

QWEN3_MOE = dict(
    model_type="qwen3_moe", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
    moe_intermediate_size=32, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
    rms_norm_eps=1e-6, vocab_size=128, num_experts=8, num_experts_per_tok=2,
    decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, rope_theta=1e6,
    tie_word_embeddings=False, max_position_embeddings=512,
)
# A shared expert adds to the routed sum, so reading the router weights must subtract it.
QWEN2_MOE = dict(
    model_type="qwen2_moe", hidden_size=64, num_hidden_layers=2, intermediate_size=128,
    moe_intermediate_size=32, shared_expert_intermediate_size=32, num_attention_heads=4,
    num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=128, num_experts=8, num_experts_per_tok=2,
    norm_topk_prob=False,   # as Qwen1.5-MoE publishes it; mlx-lm's router has no renormalization
)
# Rows of different lengths, so padded positions must be masked out of the saliency.
ROWS = [[(7 * i + 3 * j) % 128 for j in range(5 + 3 * i)] for i in range(6)]


def _model(module, config, seed=0):
    import importlib
    models = importlib.import_module(f"mlx_lm.models.{module}")
    mx.random.seed(seed)
    model = models.Model(models.ModelArgs.from_dict(config))
    model._config = dict(config)   # the raw config.json Unsloth's loader keeps
    for name, layer in model.named_modules():
        if name.endswith(".mlp.gate") and "weight" in layer:
            layer.weight = mx.random.normal(layer.weight.shape) * 0.5
    mx.eval(model.parameters())
    return model


def _prune(model, **kwargs):
    from unsloth_zoo.mlx.reap import reap_prune
    kwargs.setdefault("sparsity", 0.25)
    return reap_prune(model, None, dataset=ROWS, max_batch_tokens=40, **kwargs)


def _qwen2_moe():
    model = _model("qwen2_moe", QWEN2_MOE)
    shared = model.model.layers[0].mlp.shared_expert.down_proj
    shared.weight = shared.weight * 1000
    return model


def _qwen2_saliency(model, index):
    """g * ||f|| per expert of one layer from the qwen2_moe router math itself, one unpadded row at a time."""
    layer, block = model.model.layers[index], model.model.layers[index].mlp
    total, count = np.zeros(8), np.zeros(8)
    for row in ROWS:
        h = model.model.embed_tokens(mx.array([row]))
        for earlier in model.model.layers[:index]:
            h = earlier(h, mask="causal")
        h = h + layer.self_attn(layer.input_layernorm(h), mask="causal")
        x = layer.post_attention_layernorm(h)
        gates = mx.softmax(block.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(gates, kth=-2, axis=-1)[..., -2:]
        g = mx.take_along_axis(gates, inds, axis=-1)
        f = mx.linalg.norm(block.switch_mlp(x, inds), axis=-1)
        for j, s in zip(np.array(inds).reshape(-1), np.array(g * f).reshape(-1)):
            total[j] += s
            count[j] += 1
    return total / np.maximum(count, 1)


def test_saliency_matches_router_math_and_pruned_checkpoint_reloads(tmp_path, monkeypatch):
    import mlx_lm.utils
    from mlx_lm.utils import load_model
    from unsloth_zoo.mlx.reap import _prune_block
    model = _qwen2_moe()
    # A Hub load: the repo id and the cache snapshot folder it was read from.
    model._hf_repo, model._src_path = "org/tiny-moe", str(tmp_path / "snapshot")
    model._unsloth_base_revision = "main"
    (tmp_path / "snapshot").mkdir()
    monkeypatch.setattr(mlx_lm.utils, "create_model_card", lambda *a, **k: None)
    block = model.model.layers[0].mlp
    experts = {p: np.array(block.switch_mlp[p].weight) for p in ("gate_proj", "up_proj", "down_proj")}
    router = np.array(block.gate.weight)
    expected = _qwen2_saliency(model, 0)
    (tmp_path / "pruned").mkdir()   # a folder holding an earlier, sharded checkpoint
    (tmp_path / "pruned" / "model-00002-of-00002.safetensors").write_bytes(b"stale")
    model.train()
    model.model.layers[1].eval()
    _prune(model, report_path=str(tmp_path / "report.json"), save_directory=str(tmp_path / "pruned"))
    assert (model.training, model.model.layers[1].training) == (True, False)   # the merged save's eval() does not stick
    assert not (tmp_path / "pruned" / "model-00002-of-00002.safetensors").exists()

    np.testing.assert_allclose(model._unsloth_reap_saliency["model.layers.0.mlp"], expected, rtol=1e-4)
    kept = model._unsloth_reap_report["model.layers.0.mlp"]
    assert kept == sorted(np.argsort(-expected, kind="stable")[:6].tolist())
    for name, weight in experts.items():
        np.testing.assert_array_equal(np.array(block.switch_mlp[name].weight), weight[kept])
    np.testing.assert_array_equal(np.array(block.gate.weight), router[kept])
    # Layer 1 is scored on the outputs of the already-pruned layer 0.
    reference = _qwen2_moe()
    ref_block = reference.model.layers[0].mlp
    _prune_block(ref_block, ref_block.switch_mlp, ref_block.gate, kept, 8)
    np.testing.assert_allclose(model._unsloth_reap_saliency["model.layers.1.mlp"],
                               _qwen2_saliency(reference, 1), rtol=1e-4)

    assert json.loads((tmp_path / "report.json").read_text()) == model._unsloth_reap_report
    provenance = json.loads((tmp_path / "pruned" / "unsloth_reap.json").read_text())
    assert provenance == {"source_model": "org/tiny-moe", "kept_experts": model._unsloth_reap_report}
    assert model._src_path == model._hf_repo == str(tmp_path / "pruned")
    from unsloth_zoo.mlx.utils import _enrich_mlx_adapter_config
    assert _enrich_mlx_adapter_config(model, {})["base_model_name_or_path"] == str(tmp_path / "pruned")
    assert model._unsloth_base_revision is None
    from unsloth_zoo.mlx.reap import raise_if_unsaved_reap
    raise_if_unsaved_reap(model)   # a saved prune may be LoRA trained
    from unsloth_zoo.mlx.utils import save_pretrained_merged
    for reloaded in (False, True):   # a pruned checkpoint loaded again names its folder too
        model._unsloth_reap_saved = None if reloaded else model._unsloth_reap_saved
        with pytest.raises(RuntimeError, match="Nothing was uploaded"):   # but its adapters not pushed
            save_pretrained_merged(model, None, str(tmp_path / "adapter"), push_to_hub=True, repo_id="me/x")
    assert model._config["num_experts"] == model.args.num_experts == 6
    assert json.loads((tmp_path / "pruned" / "config.json").read_text())["num_experts"] == 6
    reloaded, _ = load_model(tmp_path / "pruned")
    probe = mx.array([[1, 2, 3, 4, 5]])
    np.testing.assert_allclose(np.array(reloaded(probe)), np.array(model(probe)), atol=1e-5)


def test_group_limited_router_prunes_per_group():
    config = dict(
        model_type="deepseek_v3", vocab_size=128, hidden_size=64, intermediate_size=128,
        moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
        n_shared_experts=1, n_routed_experts=16, routed_scaling_factor=2.5, kv_lora_rank=16,
        q_lora_rank=32, qk_rope_head_dim=8, v_head_dim=16, qk_nope_head_dim=16, n_group=4,
        topk_group=2, num_experts_per_tok=4, first_k_dense_replace=1, max_position_embeddings=512,
        norm_topk_prob=True,   # normalized, then scaled by 2.5: a constant per-token sum
    )
    model = _model("deepseek_v3", config)
    gate = model.model.layers[1].mlp.gate
    gate.e_score_correction_bias = mx.random.normal((16,)) * 0.1
    bias = np.array(gate.e_score_correction_bias)
    model.train()
    model.model.layers[0].eval()   # per-module modes survive the prune
    _prune(model, sparsity=0.375)   # 6 drops over 4 groups round to 2 per group, as on torch
    assert (model.training, model.model.layers[0].training, model.model.layers[1].training) == (True, False, True)

    kept = model._unsloth_reap_report["model.layers.1.mlp"]
    saliency = model._unsloth_reap_saliency["model.layers.1.mlp"]
    assert kept == sorted(i for g in range(4) for i in sorted(range(4 * g, 4 * g + 4), key=saliency.__getitem__)[2:])
    np.testing.assert_array_equal(np.array(gate.e_score_correction_bias), bias[kept])
    assert model.args.n_routed_experts == 8
    from unsloth_zoo.mlx.loader import FastMLXModel
    with pytest.raises(RuntimeError, match="pruned in memory only"):   # adapters would name the full base
        FastMLXModel.get_peft_model(model)
    assert model(mx.array([[1, 2, 3]])).shape == (1, 3, 128)


def test_layers_returning_extra_state_are_pruned_unless_they_hand_it_on():
    config = dict(
        model_type="hunyuan", vocab_size=128, hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, attention_bias=False, moe_topk=2, num_experts=8,
        num_shared_expert=1, use_mixed_mlp_moe=True, use_qk_norm=True, rms_norm_eps=1e-6, rope_theta=1e4,
        use_cla=False, cla_share_factor=2, moe_intermediate_size=32,
        rope_scaling={"alpha": 1.0, "factor": 1.0, "type": "dynamic"},
    )
    model = _model("hunyuan", config)   # layers return (hidden, shared KV) and the stack unpacks it
    _prune(model)
    assert model.model.layers[1].mlp.gate.wg.weight.shape == (6, 64)
    # Cross-layer attention hands one layer's KV to the next, which pruning the first would make stale.
    with pytest.raises(ValueError, match="extra state"):
        _prune(_model("hunyuan", dict(config, use_cla=True)))

    # State the layers share by reference: an object (Kimi K3 residual blocks) or a dict they write into.
    from unsloth_zoo.mlx.reap import _capture_inputs

    class Layer(nn.Linear):
        def __call__(self, x, state=None):
            return super().__call__(x)

    class Stack(nn.Module):
        def __init__(self, state, write):
            super().__init__()
            self.layers, self.make, self.write = [Layer(4, 4) for _ in range(3)], state, write

        def __call__(self, x):
            state = self.make()
            for i, layer in enumerate(self.layers):
                x = layer(x, state=state)
                if self.write:
                    state[i] = x
            return x

    x = mx.ones((1, 2, 4))
    stack = Stack(dict, write=False)
    _capture_inputs(stack, stack.layers, x)
    for stack in (Stack(lambda: type("Blocks", (), {})(), write=False), Stack(dict, write=True)):
        with pytest.raises(ValueError, match="extra state"):
            _capture_inputs(stack, stack.layers, x)


def test_refuses_blocks_it_cannot_score(tmp_path, monkeypatch):
    import mlx_lm.utils
    from mlx_lm.models.qwen3_moe import Qwen3MoeSparseMoeBlock
    from unsloth_zoo.mlx.reap import reap_prune

    class SquashedMoe(Qwen3MoeSparseMoeBlock):
        def __call__(self, x):
            return mx.tanh(4 * super().__call__(x))

    model = _model("qwen3_moe", QWEN3_MOE)
    squashed = SquashedMoe(model.args)
    squashed.update(model.model.layers[1].mlp.parameters())
    model.model.layers[1].mlp = squashed
    with pytest.raises(ValueError, match="router-weighted sum"):
        _prune(model)
    assert model.model.layers[1].mlp is squashed   # the scoring tap is removed again
    from unsloth_zoo.mlx.utils import save_merged_model
    for retry in (_prune, lambda m: save_merged_model(m, None, tmp_path)):   # layer 0 is already pruned
        with pytest.raises(RuntimeError, match="reload the model"):
            retry(model)
    assert not list(tmp_path.iterdir())

    quantized = _model("qwen3_moe", QWEN3_MOE)
    nn.quantize(quantized, group_size=32, bits=4)
    with pytest.raises(RuntimeError, match="16-bit or 32-bit"):
        _prune(quantized)

    bidirectional = _model("qwen3_moe", QWEN3_MOE)

    class Bidirectional(type(bidirectional)):   # every position sees the whole row, like LLaDA2
        def __call__(self, inputs, *args, **kwargs):
            out = super().__call__(inputs, *args, **kwargs)
            return out + out.mean(axis=1, keepdims=True)

    bidirectional.__class__ = Bidirectional
    with pytest.raises(ValueError, match="causal language models"):   # a one-token first row too
        reap_prune(bidirectional, None, dataset=[[5], *ROWS], max_batch_tokens=40)
    for marker, size in (("pipeline", 1), ("tensor", 1), (None, 2)):   # Unsloth's loader marks it; mlx-lm's pipeline() sizes it
        piped = _model("qwen3_moe", QWEN3_MOE)
        piped._unsloth_mlx_distributed_parallel_mode, piped.model.pipeline_size = marker, size
        with pytest.raises(RuntimeError, match=f"{marker or 'pipeline'} parallel"):
            _prune(piped)
    group = lambda n: type("Group", (), {"size": lambda self: n})()   # mlx-lm's shard() leaves it on the layers
    for key in ("group", "sharding_group"):
        sharded = _model("qwen3_moe", QWEN3_MOE)
        setattr(sharded.model.layers[0].self_attn.o_proj, key, group(2))
        with pytest.raises(RuntimeError, match="tensor parallel"):
            _prune(sharded)
    single = _model("qwen3_moe", QWEN3_MOE)
    single.model.layers[0].self_attn.o_proj.group = group(1)   # one rank holds everything
    _prune(single)

    top1 = dict(QWEN3_MOE, num_experts_per_tok=1)
    with pytest.raises(ValueError, match="fewer than 2 of 8 experts"):
        _prune(_model("qwen3_moe", top1), sparsity=0.9)
    two = _model("qwen3_moe", top1)
    two.train()
    two.model.layers[0].eval()
    with monkeypatch.context() as m:   # a save that fails after save_merged_model's eval()
        m.setattr(mlx_lm.utils, "save_model", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            _prune(two, sparsity=0.75, save_directory=str(tmp_path / "failed"))
    assert two.args.num_experts == 2
    assert (two.training, two.model.layers[0].training, two.model.layers[1].training) == (True, False, True)

    renorm = _model("qwen2_moe", QWEN2_MOE)
    renorm._config = dict(QWEN2_MOE, norm_topk_prob=True)   # built as mlx-lm's own loader builds it
    with pytest.raises(ValueError, match="does not renormalize"):
        _prune(renorm)
    with pytest.raises(ValueError, match="does not renormalize"):   # one token per batch too
        reap_prune(renorm, None, dataset=[[t] for t in range(1, 30, 3)], max_batch_tokens=1, sparsity=0.25)
    assert renorm.args.num_experts == 8

    klear = _model("qwen3_moe", QWEN3_MOE)
    klear.args.model_type = "Klear"   # rescales the routed sum per token
    with pytest.raises(ValueError, match="Klear"):
        _prune(klear)

    flat = _model("qwen3_moe", QWEN3_MOE)   # router and experts on the layer itself, like Gemma 4
    block = flat.model.layers[0].pop("mlp")
    flat.model.layers[0].gate, flat.model.layers[0].switch_mlp = block.gate, block.switch_mlp
    with pytest.raises(ValueError, match="decoder layer itself"):
        _prune(flat)

    adapted = _model("qwen3_moe", QWEN3_MOE)
    adapted.model.layers[0].mlp.gate.fuse = lambda **_: None
    with pytest.raises(RuntimeError, match="fuse the LoRA adapters"):
        _prune(adapted)


def test_calibration_text_goes_through_the_hf_tokenizer():
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from unsloth_zoo.mlx.reap import _calibration_ids

    vocab = {"[UNK]": 0, "hello": 1, "world": 2}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    for tokenizer in (fast, TokenizerWrapper(fast)):
        assert _calibration_ids(["hello world", "world"], tokenizer, 8, 16) == [[1, 2], [2]]


def test_merged_save_replaces_the_shards_of_an_earlier_checkpoint(tmp_path, monkeypatch):
    import mlx_lm.utils
    from unsloth_zoo.mlx.utils import _drop_stale_shards, save_merged_model

    monkeypatch.setattr(mlx_lm.utils, "create_model_card", lambda *a, **k: None)
    shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for name in (*shards, "model.fp16.safetensors"):
        (tmp_path / name).write_bytes(b"old")
    model = _model("qwen3_moe", QWEN3_MOE)
    with pytest.raises(ValueError, match="model.fp16.safetensors"):   # mlx-lm would load it beside the save
        save_merged_model(model, None, tmp_path)
    with pytest.raises(ValueError, match="model.fp16.safetensors"):
        _prune(model, save_directory=str(tmp_path))
    assert model.model.layers[0].mlp.gate.weight.shape[0] == 8
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([*shards, "model.fp16.safetensors"])
    (tmp_path / "model.fp16.safetensors").unlink()
    source = tmp_path / "pruned"   # a reloaded REAP save carries its provenance on
    source.mkdir()
    for name in ("unsloth_reap.json", "generation_config.json"):
        (source / name).write_text('{"kept_experts": {}}')
    model._src_path = str(source)
    (tmp_path / "unsloth_reap.json").write_text('{"kept_experts": {"old": []}}')   # an earlier, different prune
    save_merged_model(model, None, tmp_path)   # one file, so both old shards go
    assert (tmp_path / "generation_config.json").exists()
    assert (tmp_path / "unsloth_reap.json").read_text() == '{"kept_experts": {}}'
    save_merged_model(model, None, source)
    assert (source / "unsloth_reap.json").read_text() == '{"kept_experts": {}}'
    assert sorted(p.name for p in tmp_path.glob("*.safetensors")) == ["model.safetensors"]
    model._unsloth_reap_report = {"model.layers.0.mlp": [0, 2]}
    model._unsloth_reap_source = "../pruned"   # a local source that no longer exists
    save_merged_model(model, None, tmp_path / "plain")
    assert json.loads((tmp_path / "plain" / "unsloth_reap.json").read_text()) == {
        "source_model": "pruned", "kept_experts": {"model.layers.0.mlp": [0, 2]}}
    model._unsloth_reap_report, model._src_path = None, str(tmp_path / "unpruned")
    save_merged_model(model, None, tmp_path / "plain")   # an unpruned save over it drops the old record
    assert not (tmp_path / "plain" / "unsloth_reap.json").exists()
    # A sharded save keeps every shard its index names.
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", shards))}))
    for name in shards:
        (tmp_path / name).write_bytes(b"new")
    _drop_stale_shards(tmp_path)
    assert sorted(p.name for p in tmp_path.glob("*.safetensors")) == sorted(shards)


class _Constant(nn.Module):   # every expert outputs its own index, so the block returns its weighted index sum
    def __call__(self, x, inds):
        return mx.broadcast_to(inds[..., None].astype(mx.float32), (*inds.shape, x.shape[-1]))


ERNIE = dict(model_type="ernie4_5_moe", hidden_size=64, intermediate_size=128, max_position_embeddings=512,
             num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_hidden_layers=2, rms_norm_eps=1e-6,
             vocab_size=128, rope_theta=1e4, use_bias=False, tie_word_embeddings=False, moe_num_experts=8,
             moe_layer_start_index=0, moe_intermediate_size=32, moe_k=2, moe_num_shared_experts=0)


def test_routers_follow_the_reference_implementations(tmp_path, monkeypatch):
    import mlx_lm.utils
    from unsloth_zoo.mlx.moe_reference import ensure_reference_moe
    from unsloth_zoo.mlx.utils import save_merged_model

    for model_type in ("qwen2_moe", "hunyuan_v1_moe", "ernie4_5_moe"):
        ensure_reference_moe(model_type)
    x = mx.random.normal((1, 5, 64))
    hunyuan = dict(QWEN2_MOE, model_type="hunyuan_v1_moe", attention_bias=False, moe_topk=2, num_shared_expert=1,
                   use_mixed_mlp_moe=True, use_qk_norm=True, use_cla=False, cla_share_factor=2, rope_theta=1e4,
                   rope_scaling={"alpha": 1.0, "factor": 1.0, "type": "dynamic"})
    assert not _model("hunyuan", hunyuan).cast_predicate("model.layers.0.mlp.gate.wg.weight")
    for module, config, shared in (("qwen2_moe", dict(QWEN2_MOE, norm_topk_prob=True), "shared_expert"),
                                   ("hunyuan", hunyuan, "shared_mlp")):
        block = _model(module, config).model.layers[0].mlp
        block[shared].down_proj.weight = mx.zeros_like(block[shared].down_proj.weight)
        block.switch_mlp = _Constant()
        weights = block.gate(x) if module == "qwen2_moe" else block.gate.wg(x)
        top = np.argsort(-np.array(mx.softmax(weights, axis=-1)), axis=-1)[..., :2]
        probs = np.take_along_axis(np.array(mx.softmax(weights, axis=-1)), top, axis=-1)
        expected = (probs * top).sum(-1) / probs.sum(-1)
        np.testing.assert_allclose(np.array(block(x))[..., 0], expected, rtol=1e-5)

    ernie = _model("ernie4_5_moe", ERNIE)
    bias = mx.random.normal((1, 8)) * 0.2
    statics = {f"model.layers.{i}.mlp.moe_statics.e_score_correction_bias": bias for i in range(2)}
    ernie.load_weights(list(ernie.sanitize(statics).items()), strict=False)
    assert [ernie.cast_predicate(f"layers.0.mlp.{k}") for k in ("gate.weight", "moe_statics.b", "up.w")] == [0, 0, 1]
    block = ernie.model.layers[0].mlp
    statics_module = block.moe_statics
    assert len(ernie.sanitize(statics)) == 2 and block.moe_statics is statics_module
    switch = block.switch_mlp
    block.switch_mlp = _Constant()
    probs = np.array(mx.softmax(block.gate(x).astype(mx.float32), axis=-1))
    top = np.argsort(-(probs + np.array(bias)), axis=-1)[..., :2]
    picked = np.take_along_axis(probs, top, axis=-1)
    np.testing.assert_allclose(np.array(block(x))[..., 0], (picked * top).sum(-1) / picked.sum(-1), rtol=1e-5)
    block.switch_mlp = switch

    monkeypatch.setattr(mlx_lm.utils, "create_model_card", lambda *a, **k: None)
    _prune(ernie)
    kept = ernie._unsloth_reap_report["model.layers.0.mlp"]
    np.testing.assert_array_equal(np.array(block.moe_statics.e_score_correction_bias), np.array(bias)[:, kept])
    save_merged_model(ernie, None, tmp_path)
    reloaded, _ = mlx_lm.utils.load_model(tmp_path)
    np.testing.assert_allclose(*(np.array(m(mx.array([[1, 2, 3]]))) for m in (reloaded, ernie)), atol=1e-5)
    with pytest.raises(ValueError, match="moe_statics"):   # built as mlx-lm's own loader builds it
        _prune(_model("ernie4_5_moe", dict(ERNIE, moe_use_aux_free=True)))


def test_gpt_oss_loads_the_unquantized_transformers_layout():
    from mlx.utils import tree_flatten, tree_map
    from unsloth_zoo.mlx.moe_reference import ensure_reference_moe

    ensure_reference_moe("gpt_oss")
    model = _model("gpt_oss", dict(
        model_type="gpt_oss", hidden_size=64, num_hidden_layers=2, intermediate_size=32, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=2, sliding_window=8,
        vocab_size=128, rms_norm_eps=1e-5, rope_theta=150000, layer_types=["sliding_attention", "full_attention"]))
    model.update(tree_map(lambda a: mx.random.normal(a.shape), model.parameters()))
    mlx = dict(tree_flatten(model.parameters()))
    hf = {k: v for k, v in mlx.items() if ".experts." not in k}
    interleave = lambda gate, up: mx.stack([gate, up], axis=-1).reshape(*gate.shape[:-1], -1)
    for i in range(2):
        e = f"model.layers.{i}.mlp.experts"
        hf[f"{e}.gate_up_proj"] = interleave(mlx[f"{e}.gate_proj.weight"].swapaxes(-1, -2),
                                             mlx[f"{e}.up_proj.weight"].swapaxes(-1, -2))
        hf[f"{e}.gate_up_proj_bias"] = interleave(mlx[f"{e}.gate_proj.bias"], mlx[f"{e}.up_proj.bias"])
        hf[f"{e}.down_proj"] = mlx[f"{e}.down_proj.weight"].swapaxes(-1, -2)
        hf[f"{e}.down_proj_bias"] = mlx[f"{e}.down_proj.bias"]
    sanitized = model.sanitize(hf)
    assert sorted(sanitized) == sorted(mlx)
    from unsloth_zoo.mlx.utils import _MLX_GGUF_SOURCE_LAYOUTS
    back = {k: v for k, (_, v) in _MLX_GGUF_SOURCE_LAYOUTS["gpt_oss"](mlx).items() if "down_proj" in k}
    assert all(mx.array_equal(back[k], hf[k]).item() for k in back) and len(back) == 4
    for key, value in mlx.items():
        np.testing.assert_array_equal(np.array(sanitized[key]), np.array(value), err_msg=key)
