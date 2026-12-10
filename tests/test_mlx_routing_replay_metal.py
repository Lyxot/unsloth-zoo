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
from mlx_lm.models.base import create_attention_mask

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


class _TwiceStack(qwen3_moe.Qwen3MoeModel):
    """A looped model's shape (Inkling 2): every decoder layer runs twice per forward."""

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings
        mask = create_attention_mask(h, None)
        for layer in [*self.layers, *self.layers]:
            h = layer(h, mask, None)
        return self.norm(h)


def _looped():
    model = _qwen3_moe()
    model.model.__class__, model.config = _TwiceStack, {"loop_num_passes": 2}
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
        gate.weight = gate.weight + 0.3 * mx.random.normal(gate.weight.shape)  # moves picks, keeps their mass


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


@pytest.mark.parametrize("family", [_qwen3_moe, _deepseek_v3, _grouped_upper, _first_layer_hashed, _looped])
def test_old_policy_routes_replay_with_the_router_gradient(monkeypatch, experts_used, family):
    """R2 forces the first forward's experts (DeepSeek-V3 picks them in a compiled helper), the router keeps its
    gradient, and the gradient checkpointing recompute replays them too."""
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    model, owner = family(), type("Plan", (), {})()
    assert rr.install_routing_replay(model) == 2
    rr.release_routes(model, owner)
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
    experts_used.clear()
    with rr.natural_routes(model):  # a reference forward of the bound rows routes with the moved routers
        mx.eval(loss())
    assert rr.routing_replay_stats(model)["router_calls_replayed"] == replayed
    assert not all(np.array_equal(a, b) for a, b in zip(first, experts_used))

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
    stats = rr.routing_replay_stats(model)
    assert stats["router_calls_recomputed"] == stats["router_calls_replayed"] - replayed > 0

    state, other = weakref.ref(rr._state(model)), type("Plan", (), {})()
    with rr.rollout(model, other, capture=False):
        pass
    rr.bind_rows(model, other, sequences, width)
    _forward(model, sequences)  # the other plan records its routes, then replays them when it is collected
    rr.bind_rows(model, other, sequences, width)
    assert len(state().r2_tables) == 2
    rr.release_routes(model, owner)  # a finished evaluation drops its own tables only, and stays registered
    assert state().binding is not None and len(state().r2_tables) == 1 and id(owner) in state().owners
    del other
    gc.collect()
    assert state().binding is None and not state().r2_tables
    kept = type(model.model.layers[0].mlp)  # as the inference router cache keeps every class it saw
    rr.uninstall_routing_replay(model)  # the trainer keeps its plan alive; uninstalling frees the replay state
    gc.collect()
    assert state() is None and kept is not None


def test_layers_picking_different_numbers_of_experts_replay_their_own(monkeypatch, experts_used):
    monkeypatch.setenv(rr.ROUTING_REPLAY_R2_ENV, "1")
    model, owner, sequences = _qwen3_moe(), type("Plan", (), {})(), [(3, 14, 15, 9, 26, 5)]
    model.model.layers[1].mlp.top_k = 2  # HunYuan's per-layer moe_topk
    assert rr.install_routing_replay(model) == 2
    width = _forward(model, sequences, owner)
    first = experts_used[:]
    _move_routers(model)
    experts_used.clear()
    _forward(model, sequences, owner, width)
    assert [a.shape[-1] for a in first] == [4, 2] and all(map(np.array_equal, first, experts_used))
    assert rr.routing_replay_stats(model)["router_calls_replayed"] == 2


def test_replayed_tokens_see_their_scores_without_the_group_limit():
    """DeepSeek-V2 zeroes the scores outside this forward's groups and weights the forced experts from them; the
    trainer's own pick, and the change count, keep the limit."""
    state = rr._Replay([0], [16], [2], [1], False, True, 0, 0)
    proxy, scale = rr._Mx(weakref.ref(state)), mx.array([1.0, 2.0])

    def bind(*valid):
        state.flush()
        forced = mx.array([[[7, 6], [7, 6]]], mx.int32)
        state.binding = rr._Binding(1, [(1, 2)], 2, [forced], [mx.array([[[v] for v in valid]])], [True], [])
        state.live, state.layer, state.slot, state.recorded_call, state.masked = True, 0, 0, False, None
    bind(True, False)
    probs = mx.softmax(mx.arange(16, dtype=mx.float32), -1).reshape(1, 1, 2, 8)
    scores = proxy.put_along_axis(probs, mx.ones((1, 1, 1, 1), mx.int32), mx.array(0.0), axis=-2)
    assert scores.min().item() > 0  # the forced token's second group stays unmasked
    picked = proxy.argpartition(-scores.reshape(1, 1, 16), kth=1)[..., :2]
    state.flush()
    assert sorted(np.array(picked).ravel().tolist()) == [6, 7] and state.stats["changed_selections"] == 0
    for dtype, rest in ((mx.float32, 1e-30), (mx.float32, 0.0), (mx.float16, 0.0), (mx.float16, 1e-5)):
        starved = mx.where(mx.arange(16) >= 8, 0.7, rest).reshape(1, 1, 16).astype(dtype)  # sigmoid-like scores
        bind(True, True)
        ids = proxy.argpartition(-starved, kth=1)[..., :2]
        def normalised(p):
            proxy.take_along_axis(p - 1, ids, axis=-1)  # a ranking gather first, as Kolibri's
            weights = proxy.take_along_axis(p, ids, axis=-1)
            return (weights / weights.sum(-1, keepdims=True) * scale).sum()
        value, grad = mx.value_and_grad(normalised)(starved)
        assert sorted(np.array(ids).ravel().tolist()) == [6, 7] and value.item() == 1.5 and mx.isfinite(grad).all()
        native, tiny = mx.take_along_axis(starved, ids, axis=-1), mx.finfo(dtype).smallest_normal
        lifted = native if native.sum().item() >= tiny else mx.maximum(native, mx.array(tiny, dtype))
        assert mx.array_equal(proxy.take_along_axis(starved, ids, axis=-1), lifted).item()  # by at most one floor
        g = mx.grad(lambda p: (proxy.take_along_axis(p, ids, axis=-1) * scale).sum())(starved).reshape(-1)
        assert g[7].item() == 1 and g[6].item() == 2 and g.sum().item() == 3  # finite gradients pass a lifted row
    healthy = mx.where(mx.arange(16) < 8, 1e-3, 0.124).at[6].add(1e-3).reshape(1, 1, 16).astype(mx.float16)
    for x in (healthy, healthy - 0.5):
        for use in (lambda w: (mx.softmax(w, -1) * scale).sum(), lambda w: (w * scale).sum()):
            hooked = mx.value_and_grad(lambda x: use(proxy.take_along_axis(x, ids, axis=-1)))(x)
            native = mx.value_and_grad(lambda x: use(mx.take_along_axis(x, ids, axis=-1)))(x)
            assert all(mx.array_equal(h, n).item() for h, n in zip(hooked, native))
    scaled = lambda x: (proxy.take_along_axis(x, ids, axis=-1) * scale).sum().astype(mx.float32) * 1e6  # noqa: E731
    for row in (healthy + 0.1, healthy.at[..., 0].add(-1.0)):  # enough mass, and raw logits summing to little
        assert not mx.isfinite(mx.grad(scaled)(row)).all().item()  # an overflow the loss scaler must see
    zeros = mx.zeros((1, 1, 16))
    assert proxy.take_along_axis(zeros, ids, axis=-1).min().item() > 0
    state.layer = None  # a pick outside a layer visit drops the forced mark
    assert proxy.take_along_axis(zeros, proxy.argpartition(zeros, kth=1)[..., :2], axis=-1).sum().item() == 0
    # DeepSeek-V3's biased scores may be negative, so a token that is not forced keeps the router's own pick of zeros.
    bind(True, False)
    biased = -1.0 - 0.1 * mx.arange(32, dtype=mx.float32).reshape(1, 2, 2, 8)
    scores = proxy.put_along_axis(biased, mx.ones((1, 2, 1, 1), mx.int32), mx.array(0.0), axis=-2)
    picked = np.array(proxy.argpartition(scores.reshape(1, 2, 16), kth=-2)[..., -2:])
    assert sorted(picked[0, 0].tolist()) == [6, 7] and min(picked[0, 1].tolist()) >= 8


def test_disagreeing_captures_of_one_sequence_route_naturally():
    a, b = np.array([[[1, 2]], [[3, 4]]], np.int16), np.array([[[2, 1]], [[3, 5]]], np.int16)
    assert rr._agreed(a, b).tolist() == [[[1, 2]], [[-1, -1]]]
    state = rr._Replay([0], [16], [2], [1], True, False, 0, 0)  # a row's own capture beats a longer row's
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
        assert bool(state.binding.wanted) == records
        model(mx.array([row]))
    rr.bind_rows(model, owner, [row], len(row))
    table = state.r2_tables[id(owner)][row]
    assert (table[:5] == captured[:5]).all() and (table[5] >= 0).all() and not state.binding.wanted
    assert np.array_equal(np.array(state.binding.forced[0])[0], table[:, 0])  # the table, tail included, replays


def test_switches_match_the_torch_module():
    torch_rr = pytest.importorskip("unsloth_zoo.routing_replay")
    names = ("ROUTING_REPLAY_ENV", "ROUTING_REPLAY_R2_ENV", "ROUTING_REPLAY_WEIGHTS_ENV", "ROUTING_REPLAY_TURNS_ENV")
    assert [getattr(rr, name) for name in names] == [getattr(torch_rr, name) for name in names]
