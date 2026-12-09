"""MLX GRPO MoE routing replay: rollout routes captured from mlx-lm's batch generator (R3) and old-policy routes (R2)
are the experts the trainer's forward runs, once the router has moved away from them."""
import gc
import inspect
import platform
import weakref

import pytest

if platform.system() != "Darwin" or platform.machine() != "arm64":
    pytest.skip("MLX routing replay needs Apple Silicon", allow_module_level=True)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.generate import BatchGenerator
from mlx_lm.models import deepseek_v3, qwen3_moe, switch_layers

from unsloth_zoo.mlx import routing_replay as rr
from unsloth_zoo.mlx.utils import apply_gradient_checkpointing, remove_gradient_checkpointing


def _qwen3_moe():
    mx.random.seed(0)
    return qwen3_moe.Model(qwen3_moe.ModelArgs(
        model_type="qwen3_moe", hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4,
        num_experts=16, num_experts_per_tok=4, decoder_sparse_step=1, mlp_only_layers=[], moe_intermediate_size=32,
        rms_norm_eps=1e-6, vocab_size=97, num_key_value_heads=2, head_dim=16, rope_theta=1e4,
        tie_word_embeddings=False, max_position_embeddings=256, norm_topk_prob=True))


def _deepseek_v3():
    mx.random.seed(0)
    return deepseek_v3.Model(deepseek_v3.ModelArgs(
        model_type="deepseek_v3", vocab_size=97, hidden_size=64, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, n_shared_experts=1, n_routed_experts=16,
        routed_scaling_factor=2.5, kv_lora_rank=16, q_lora_rank=None, qk_rope_head_dim=8, v_head_dim=16,
        qk_nope_head_dim=16, topk_method="noaux_tc", scoring_func="sigmoid", norm_topk_prob=True, n_group=4,
        topk_group=2, num_experts_per_tok=4, moe_layer_freq=1, first_k_dense_replace=0, max_position_embeddings=256,
        rms_norm_eps=1e-6, rope_theta=1e4, rope_scaling=None, attention_bias=False))


class _GroupedUpperBlock(qwen3_moe.Qwen3MoeSparseMoeBlock):
    """DeepSeek-OCR's routing shape, in a method as Mistral Large 4 routes: groups picked on the last axis, then kth=E-k
    keeping the upper block."""

    def __call__(self, x):
        inds, scores = self.route(x)
        return (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)

    def route(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        groups = mx.argpartition(gates.reshape(*gates.shape[:-1], 8, 2).max(-1), kth=4, axis=-1)[..., -4:]
        keep = (mx.arange(8) == groups[..., None]).any(-2)
        masked = mx.where(mx.repeat(keep, 2, -1), gates, 0.0)
        inds = mx.stop_gradient(mx.argpartition(masked, kth=self.num_experts - self.top_k, axis=-1)[..., -self.top_k:])
        return inds, mx.take_along_axis(gates, inds, axis=-1)


class _MaybeHashedBlock(qwen3_moe.Qwen3MoeSparseMoeBlock):
    """DeepSeek-V4's shape: one router class whose first layers pick fixed (hashed) experts without argpartition."""

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        if self.hashed:
            inds = mx.broadcast_to(mx.arange(self.top_k), (*x.shape[:-1], self.top_k))
        else:
            inds = mx.stop_gradient(mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:])
        scores = mx.take_along_axis(gates, inds, axis=-1)
        return (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)


def _first_layer_hashed():
    model = _qwen3_moe()
    for index, layer in enumerate(model.model.layers):
        layer.mlp.__class__, layer.mlp.hashed = _MaybeHashedBlock, index == 0
    return model


def _grouped_upper():
    model = _qwen3_moe()
    for layer in model.model.layers:
        layer.mlp.__class__ = _GroupedUpperBlock
    return model


@pytest.fixture
def experts_used(monkeypatch):
    """Expert ids each MoE layer's expert stack receives, in call order."""
    used = []
    call = switch_layers.SwitchGLU.__call__
    monkeypatch.setattr(switch_layers.SwitchGLU, "__call__", lambda self, x, indices: used.append(
        np.sort(np.array(indices), -1).reshape(-1, indices.shape[-1])) or call(self, x, indices))
    return used


def _move_routers(model):
    for layer in model.model.layers:
        gate = layer.mlp.gate
        gate.weight = gate.weight + 2.0 * mx.random.normal(gate.weight.shape)


def _forward(model, sequences, owner=None, width=None):
    width = width or max(map(len, sequences))
    batch = np.zeros((len(sequences), width), np.int32)
    for row, sequence in enumerate(sequences):
        batch[row, :len(sequence)] = sequence
    if owner is not None:
        rr.bind_rows(model, owner, sequences, width)
    mx.eval(model(mx.array(batch)[:, :-1]))
    return width


def test_rollout_routes_are_replayed_after_the_router_moves(monkeypatch, experts_used):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    model, owner = _qwen3_moe(), object()
    assert rr.install_routing_replay(model) == 2
    prompts = [[5, 9, 11, 3, 7], [8, 2, 2, 6, 1, 4, 12, 30]]  # ragged and longer than a prefill step: right padding
    with rr.rollout(model, owner) as capturing:
        assert capturing
        generator = BatchGenerator(model, max_tokens=6, prefill_step_size=3)
        uids = generator.insert(prompts)
        generated = {uid: [] for uid in uids}
        while any(len(tokens) < 6 for tokens in generated.values()):
            for response in generator.next_generated():
                generated[response.uid].append(response.token)
        generator.close()
    sequences = [tuple(prompt + generated[uid]) for prompt, uid in zip(prompts, uids)]
    table = rr._state(model).rollouts[id(owner)]
    assert rr.routing_replay_stats(model)["missing_captures"] == 0 and len(table) == 2
    for key, routes in table.items():
        assert any(sequence[:len(key)] == key and len(key) >= len(sequence) - 1 for sequence in sequences)
        assert (routes >= 0).all() and routes.shape == (len(key), 2, 4)
    matches = [rr._state(model).r3_match(id(owner), sequence) for sequence in sequences]
    assert [covered for _, covered in matches] == [len(sequence) for sequence in sequences]  # every emitted token
    captured = [routes for routes, _ in matches]
    width = _forward(model, sequences)  # the unmoved router picks what the rollout ran
    for layer, used in enumerate(experts_used[-2:]):
        used = used.reshape(len(sequences), width - 1, 4)
        for row, routes in enumerate(captured):
            n = min(len(routes), width - 1)
            assert np.array_equal(used[row, :n], np.sort(routes[:n, layer], -1))

    _move_routers(model)
    width = _forward(model, sequences)
    natural = experts_used[-2:]
    experts_used.clear()
    _forward(model, sequences, owner, width)
    for layer, used in enumerate(experts_used):
        used = used.reshape(len(sequences), width - 1, 4)
        for row, routes in enumerate(captured):
            n = min(len(routes), width - 1)
            assert np.array_equal(used[row, :n], np.sort(routes[:n, layer], -1))
    assert any(not np.array_equal(a, b) for a, b in zip(natural, experts_used))
    assert rr.routing_replay_stats(model)["changed_selections"] > 0
    with rr.rollout(model, owner, capture=False):  # an uncaptured rollout leaves nothing of the last one to replay
        pass
    assert rr._state(model).r3_match(id(owner), sequences[0]) == (None, 0)
    monkeypatch.delenv(rr.ROUTING_REPLAY_ENV)  # a later run with the switch off takes replay off the model
    assert rr.install_routing_replay(model) == 0 and not rr.replay_installed(model)
    assert type(model.model.layers[0].mlp) is qwen3_moe.Qwen3MoeSparseMoeBlock


@pytest.mark.parametrize("family", [_qwen3_moe, _deepseek_v3, _grouped_upper, _first_layer_hashed])
def test_old_policy_routes_replay_with_the_router_gradient(monkeypatch, experts_used, family):
    """R2 forces the first forward's experts (DeepSeek-V3 picks them in a compiled helper), the router keeps its
    gradient, and the gradient checkpointing recompute replays them too."""
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    model, owner = family(), type("Plan", (), {})()
    assert rr.install_routing_replay(model) == 2
    sequences = [(3, 14, 15, 9, 26, 5), (35, 8, 9, 7, 9)]
    with rr.rollout(model, owner, capture=False):
        pass
    width = _forward(model, sequences, owner)  # the first forward after the rollout records
    first = experts_used[:]
    _move_routers(model)
    rr.bind_rows(model, owner, sequences, width)
    assert rr.routing_replay_stats(model)["r2_recorded"] == 2

    batch = mx.array([list(s) + [0] * (width - len(s)) for s in sequences])
    loss = lambda: model.model(batch[:, :-1]).astype(mx.float32).square().mean()  # noqa: E731  (CCE calls the stack)
    experts_used.clear()
    value, grads = nn.value_and_grad(model, loss)()
    mx.eval(value, grads)
    assert all(np.array_equal(a, b) for a, b in zip(first, experts_used))
    gate = dict(nn.utils.tree_flatten(grads))
    assert any(float(mx.abs(v).sum()) > 0 for k, v in gate.items() if k.endswith("gate.weight"))
    replayed = rr.routing_replay_stats(model)["router_calls_replayed"]
    if "input_embeddings" in inspect.signature(model.model.__call__).parameters:  # a stack call without token ids
        mx.eval(model.model(None, input_embeddings=model.model.embed_tokens(batch[:, :-1])))
    _forward(model, [s[::-1] for s in sequences], width=width)  # other rows of the bound shape route naturally
    assert rr.routing_replay_stats(model)["router_calls_replayed"] == replayed

    apply_gradient_checkpointing(model)
    try:
        experts_used.clear()
        again, regrads = nn.value_and_grad(model, loss)()
        mx.eval(again, regrads)
    finally:
        remove_gradient_checkpointing(model)
    # The recompute ran each layer's router again, in reverse, with that layer's replayed experts.
    assert len(experts_used) == 2 * len(first)
    recomputed = experts_used[len(first):][::-1]
    assert all(np.array_equal(a, b) for a, b in zip(experts_used[:len(first)] + recomputed, first * 2))
    flat = dict(nn.utils.tree_flatten(regrads))
    assert all(mx.allclose(v, flat[k], atol=1e-5).item() for k, v in nn.utils.tree_flatten(grads))

    state, other = weakref.ref(rr._state(model)), type("Plan", (), {})()
    with rr.rollout(model, other, capture=False):
        pass
    rr.bind_rows(model, other, sequences, width)
    _forward(model, sequences)  # the other plan records its routes, then replays them when it is collected
    rr.bind_rows(model, other, sequences, width)
    assert len(state().r2_tables) == 2
    del other
    gc.collect()
    assert state().binding is None and len(state().r2_tables) == 1
    kept = type(model.model.layers[0].mlp)  # as the inference router cache keeps every class it saw
    rr.uninstall_routing_replay(model)  # the trainer keeps its plan alive; uninstalling frees the replay state
    gc.collect()
    assert state() is None and kept is not None


def test_layers_picking_different_numbers_of_experts_are_refused(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    model = _qwen3_moe()
    model.model.layers[1].mlp.top_k = 2  # HunYuan's per-layer moe_topk
    with pytest.warns(UserWarning, match="different numbers of experts"):
        assert rr.install_routing_replay(model) == 0


def test_disagreeing_captures_of_one_sequence_route_naturally():
    a, b = np.array([[[1, 2]], [[3, 4]]], np.int16), np.array([[[2, 1]], [[3, 5]]], np.int16)
    assert rr._agreed(a, b).tolist() == [[[1, 2]], [[-1, -1]]]
    state = rr._Replay([0], [16], [2], True, False, 0, 0)  # a row's own capture wins over a longer row's
    state.rollouts[1] = {(7, 8, 9): np.concatenate([b, b[:1]]), (7, 8): a}
    assert state.r3_match(1, (7, 8))[0].tolist() == a.tolist()


def test_r2_records_what_a_prefix_capture_misses_and_keeps_its_prefix(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    model, owner, row = _qwen3_moe(), type("Plan", (), {})(), (5, 6, 7, 8, 9, 10)
    rr.install_routing_replay(model)
    state, captured = rr._state(model), np.tile(np.array([0, 1, 2, 3], np.int16), (6, 2, 1))
    for capture, records in ((row, False), (row[:5], True)):  # only a capture short of the row is a prefix match
        state.rollouts[id(owner)] = {capture: captured[:len(capture)]}
        rr.bind_rows(model, owner, [row], len(row))
        assert (state.binding[4] is not None) == records
        model(mx.array([row]))
    rr.bind_rows(model, owner, [row], len(row))
    table = state.r2_tables[id(owner)][row]
    assert (table[:5] == captured[:5]).all() and (table[5] >= 0).all() and state.binding[4] is None
    assert np.array_equal(np.array(state.binding[2][0])[0], table[:, 0])  # the table, tail included, is replayed


def test_switches_match_the_torch_module():
    torch_rr = pytest.importorskip("unsloth_zoo.routing_replay")
    names = ("ROUTING_REPLAY_ENV", "ROUTING_REPLAY_R2_ENV", "ROUTING_REPLAY_WEIGHTS_ENV", "ROUTING_REPLAY_TURNS_ENV")
    assert [getattr(rr, name) for name in names] == [getattr(torch_rr, name) for name in names]
