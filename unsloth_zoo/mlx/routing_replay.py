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

"""MoE routing replay for MLX GRPO, with the switches of the torch `unsloth_zoo.routing_replay`.

UNSLOTH_GRPO_ROUTING_REPLAY=1 (R3) forces the experts the rollout routed each token to in the trainer's forwards of that
row (old, reference and policy log-probs, and the gradient checkpointing recompute). UNSLOTH_GRPO_ROUTING_REPLAY_R2=1
records the first trainer forward of a row without an exact rollout capture and replays it in later ones.

MLX MoE routers pick experts with `mx.argpartition`, in their `__call__` or a helper it calls. Each router runs a copy
of that code whose `argpartition` returns the forced ids, so the family's own code recomputes the routing weights and
the router's gradient from the trainer's scores (rollout weights are not replayed). Rows are matched by their tokens,
and a binding applies only to a model call whose token ids are those rows; media rows and tokens without routes route
naturally. Routes are bound per forward in Python, which a compiled trace
would freeze, so GRPO trains and scores eagerly while replay is on. Only mlx-lm text rollouts are captured for R3.
"""

__all__ = [
    "ROUTING_REPLAY_ENV",
    "ROUTING_REPLAY_R2_ENV",
    "install_routing_replay",
    "uninstall_routing_replay",
    "replay_installed",
    "captures_rollouts",
    "rollout",
    "bind_rows",
    "routing_replay_stats",
]

import inspect
import os
import re
import sys
import types
import warnings
import weakref
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

ROUTING_REPLAY_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY"
ROUTING_REPLAY_WEIGHTS_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_WEIGHTS"
ROUTING_REPLAY_R2_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_R2"
ROUTING_REPLAY_TURNS_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_TURNS"
ROUTING_REPLAY_PROMPT_START_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_PROMPT_START"
_LAYER_INDEX_RE = re.compile(r"\.[A-Za-z_]\w*\.(\d+)\.")  # the decoder stack's list: layers.3, Phixtral's h.3
_EXPERT_CHILDREN = ("switch_mlp", "experts")
_MAX_R2_ROWS = 8192


def routing_replay_requested():
    return os.environ.get(ROUTING_REPLAY_ENV, "0") == "1"


def old_policy_replay_requested():
    return os.environ.get(ROUTING_REPLAY_R2_ENV, "0") == "1"


def _reaches_argpartition(fn):
    code = getattr(fn, "__code__", None)
    if code is None or "argpartition" not in code.co_names:
        return False
    return any(_namespace(fn).get(name) is mx for name in code.co_names)


def _namespace(fn):
    # An mx.compile'd function keeps its body's code but not its globals.
    return getattr(fn, "__globals__", None) or vars(sys.modules.get(getattr(fn, "__module__", None), types))


def _helpers(fn):
    namespace = _namespace(fn)
    return {name: value for name in fn.__code__.co_names if (value := namespace.get(name)) is not None
            and value is not fn and not isinstance(value, type) and _reaches_argpartition(value)}


def _routing_code(cls):
    """__call__ and the methods it names, by name, when one of them routes by argpartition, else None."""
    call = getattr(cls, "__call__", None)
    if getattr(call, "__code__", None) is None:
        return None
    methods = {"__call__": call}
    for name in call.__code__.co_names:
        method = inspect.getattr_static(cls, name, None)
        if isinstance(method, types.FunctionType):
            methods[name] = method
    routing = {name: fn for name, fn in methods.items() if _reaches_argpartition(fn) or _helpers(fn)}
    return dict(routing, __call__=call) if routing else None


def _stacked_experts(module):
    stacked = [value for _, value in tree_flatten(module.parameters()) if value.ndim == 3]
    return int(stacked[0].shape[0]) if stacked else None


def _named_int(holders, names):
    for holder in holders:
        for name in names:
            value = getattr(holder, name, None) if holder is not None else None
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


def _expert_count(module, parent):
    """Stacked experts beside this router, else its own (Moondream3) or its count (DBRX); never a parent's config,
    since sparse attention indexers argpartition too."""
    owners = [owner for owner in (module, parent) if isinstance(owner, dict)]
    for found in [owner.get(child) for owner in owners for child in _EXPERT_CHILDREN] + [module]:
        if isinstance(found, dict) and (count := _stacked_experts(found)):
            return count
    return _named_int([module], ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"))


_TOP_K_NAMES = ("top_k", "num_experts_per_tok", "top_k_experts", "experts_per_token", "n_activated_experts", "topk")


def _top_k(module, parent):
    holders = [holder for owner in (module, parent)
               for holder in (owner, getattr(owner, "config", None), getattr(owner, "args", None))]
    return _named_int(holders, _TOP_K_NAMES)


def _copy_function(fn, namespace):
    copy = types.FunctionType(fn.__code__, namespace, fn.__code__.co_name,
                              getattr(fn, "__defaults__", None), getattr(fn, "__closure__", None))
    copy.__kwdefaults__ = getattr(fn, "__kwdefaults__", None)
    return copy


def _loop_passes(config):
    for sub in (config, getattr(config, "text_config", None)):
        if sub is None:
            continue
        get = sub.get if isinstance(sub, dict) else lambda name, default=None, sub=sub: getattr(sub, name, default)
        loop = get("loop_config")
        for value in (get("loop_num_passes"), get("num_loop_passes"),
                      loop.get("num_passes") if isinstance(loop, dict) else getattr(loop, "num_passes", None)):
            if isinstance(value, int) and not isinstance(value, bool):
                return max(value, 1)
    return 1


def _agreed(a, b):
    """Rows two captures of the same tokens disagree on become natural (-1)."""
    if a.shape != b.shape:
        return a
    same = (np.sort(a, -1) == np.sort(b, -1)).all(-1, keepdims=True)
    return np.where(same, a, -1).astype(a.dtype)


class _Replay:
    def __init__(self, layers, experts, top_k, r3, r2, model, stack):
        self.model, self.stack = model, stack  # ids of the model and of its decoder stack
        self.layers = layers            # MoE index -> decoder layer index
        self.experts = experts          # MoE index -> expert count, which tells expert picks from group picks
        self.top_k = top_k              # MoE index -> experts per token, None when the router does not name it
        self.r3, self.r2 = r3, r2
        self.layer = None               # MoE index of the router running now
        self.recorded_call = False
        self.binding = None             # (rows, width, forced, valid, record rows, records, sequences)
        self.bound = None               # the owner of the binding
        self.live = False               # the forward running now is over the bound rows
        self.checked = None             # the token ids `live` was decided from
        self.capture = None             # uid -> [tokens, [routes per MoE layer]]
        self.capture_broken = False
        self.capture_layer = None       # the first MoE layer that picks experts (DeepSeek-V4 hashes its first layers)
        self.rollouts = {}              # owner -> {tokens: routes} of its latest rollout
        self.r2_tables = {}             # owner -> {tokens: routes}
        self.owners = set()             # owners whose tables are dropped when they are collected
        self.changed = []
        self.warned = set()
        self.stats = dict(
            recorded=0, forwards=0, replayed_tokens=0, unmatched_tokens=0, router_calls_replayed=0,
            router_calls_natural=0, r2_recorded=0, r2_replayed_tokens=0, missing_captures=0,
        )

    def warn(self, key, message):
        if key not in self.warned:
            self.warned.add(key)
            warnings.warn(message, stacklevel=3)

    def argpartition(self, a, kth, axis=-1):
        natural = mx.argpartition(a, kth=kth, axis=axis)
        size = a.shape[-1]
        # Groups hold two or more experts; MiniMax M3 stacks a shared expert and LongCat routes to zero experts.
        group = 2 * size <= self.experts[self.layer] if self.layer is not None else True
        if self.layer is None or self.recorded_call or axis not in (-1, a.ndim - 1) or group:
            return natural
        # kth=-k keeps [-k:] and kth=k-1 keeps [:k]; DeepSeek-OCR's kth=E-k keeps [-k:], told apart by the top-k.
        top_k = self.top_k[self.layer]
        upper = kth < 0 or (top_k == size - kth and top_k != kth + 1)
        k = -kth if kth < 0 else size - kth if upper else kth + 1
        picked = natural[..., -k:] if upper else natural[..., :k]
        self.recorded_call = True
        if self.capture is not None:
            self._capture(picked)
            return natural
        if self.binding is None or not self.live:
            return natural
        rows, width, forced, valid, record, records, _ = self.binding
        tokens = int(np.prod(a.shape[:-1]))
        columns = width if tokens == rows * width else width - 1 if tokens == rows * (width - 1) else None
        if columns is None or forced is not None and forced[self.layer].shape[-1] != k:
            self.stats["router_calls_natural"] += 1
            return natural
        chosen = picked
        if forced is not None:
            lead = a.shape[:-1]
            f = forced[self.layer][:, :columns].reshape(*lead, k)
            ok = valid[self.layer][:, :columns].reshape(*lead, 1)
            chosen = mx.where(ok, f.astype(picked.dtype), picked)
            moved = (mx.sort(chosen, -1) != mx.sort(picked, -1)).any(-1)
            self.changed.append(mx.stop_gradient(moved.sum()))
            self.stats["router_calls_replayed"] += 1
        if record is not None and self.layer not in records:
            records[self.layer] = mx.stop_gradient(chosen).reshape(rows, columns, k)
        if forced is None:
            return natural
        return mx.concatenate([natural[..., :-k], chosen], -1) if upper \
            else mx.concatenate([chosen, natural[..., k:]], -1)

    def refresh(self):
        """Decide `live` from the token ids the decoder stack (or the model) was called with. A gradient checkpointing
        recompute runs the layers with neither call above them and keeps the forward's decision."""
        frame, seen = sys._getframe(2), False
        while frame is not None:
            code = frame.f_code
            owner = frame.f_locals.get("self") if code.co_argcount > 1 else None
            if owner is not None and id(owner) in (self.stack, self.model):
                seen = True
                ids = frame.f_locals.get(code.co_varnames[1])
                if isinstance(ids, mx.array) and ids.ndim == 2 and mx.issubdtype(ids.dtype, mx.integer):
                    if ids is not self.checked:
                        self.checked, self.live = ids, self._bound(ids)
                    return
            frame = frame.f_back
        if seen:
            self.checked, self.live = None, False

    def _bound(self, ids):
        rows, width, *_, sequences = self.binding
        if not isinstance(ids, mx.array) or ids.ndim != 2 or ids.shape[0] != rows \
                or ids.shape[1] not in (width, width - 1):
            return False
        try:
            ids = np.array(ids)
        except Exception:  # a compiled trace
            return False
        return all(np.array_equal(ids[row, :len(s[:ids.shape[1]])], s[:ids.shape[1]])
                   for row, s in enumerate(sequences))

    def _capture(self, picked):
        """Rollout forward: attribute this router's picks to the rows mlx-lm is running."""
        self.recorded_call = True
        if self.capture_broken:
            return
        found = _batch_frame()
        if found is None or picked.size != len(found[0]) * found[1].shape[1] * picked.shape[-1]:
            self.capture_broken = True
            self.warn("unattributed", "Unsloth: MLX routing replay saw a rollout forward it could not match to "
                                      "its rows; this rollout's routes are not replayed.")
            return
        uids, chunk, real = found
        picked = np.array(picked.reshape(len(uids), chunk.shape[1], picked.shape[-1]).astype(mx.int16))
        if self.capture_layer is None:
            self.capture_layer = self.layer
        first = self.layer == self.capture_layer
        for row, uid in enumerate(uids):
            columns = real[row]
            stream = self.capture.setdefault(uid, [[], [[] for _ in self.layers]])
            if first:
                stream[0].extend(int(t) for t in chunk[row, :columns])
            stream[1][self.layer].extend(picked[row, :columns])

    def flush(self):
        """Store the R2 routes the last bound forward recorded."""
        binding, self.binding, self.live, self.checked, self.bound = self.binding, None, False, None, None
        if self.changed:
            mx.eval(self.changed)
            total = int(sum(int(x.item()) for x in self.changed))
            self.stats["changed_selections"] = self.stats.get("changed_selections", 0) + total
            self.changed = []
        if binding is None or binding[4] is None:
            return
        rows, width, forced, valid, (owner, sequences, wanted), records, _ = binding
        if not records:
            return
        shape = next(iter(records.values())).shape
        stacked = np.stack([np.array(records[i].astype(mx.int16)) if i in records else np.full(shape, -1, np.int16)
                            for i in range(len(self.layers))], axis=2)
        table = self.r2_tables.setdefault(owner, {})
        for row in wanted:
            sequence = sequences[row]
            routes = np.full((len(sequence), len(self.layers), stacked.shape[-1]), -1, np.int16)
            n = min(len(sequence), stacked.shape[1])
            routes[:n] = stacked[row, :n]
            if table.setdefault(sequence, routes) is routes:
                self.stats["r2_recorded"] += 1
        while len(table) > _MAX_R2_ROWS:
            table.pop(next(iter(table)))

    def forget(self, owner):
        self.rollouts.pop(owner, None)
        self.r2_tables.pop(owner, None)
        self.owners.discard(owner)
        if self.bound == owner:
            self.binding, self.live, self.checked = None, False, None

    def finish_capture(self, owner):
        streams, self.capture = self.capture, None
        if streams is None:
            return
        broken, self.capture_broken, self.capture_layer = self.capture_broken, False, None
        table = self.rollouts[owner] = {}
        for tokens, layers in streams.values():
            if broken or not tokens or any(len(routes) not in (0, len(tokens)) for routes in layers):
                self.stats["missing_captures"] += 1
                continue
            k = next(len(routes[0]) for routes in layers if routes)
            routes = np.stack([np.stack(routes) if routes else np.full((len(tokens), k), -1, np.int16)
                               for routes in layers], axis=1).astype(np.int16)
            key = tuple(tokens)
            table[key] = _agreed(table[key], routes) if key in table else routes
            self.stats["recorded"] += 1

    def r3_match(self, owner, sequence):
        """The latest rollout's longest capture sharing this row's start, and the tokens it covers (ties: the row's)."""
        best, best_rank = None, (0, False)
        for key, routes in self.rollouts.get(owner, {}).items():
            n = min(len(key), len(sequence))
            rank = (n, len(key) <= len(sequence))
            if n == 0 or rank < best_rank or key[:n] != sequence[:n]:
                continue
            found = routes[:n]
            best = found if rank > best_rank or best is None else _agreed(best, found)
            best_rank = rank
        best_len = best_rank[0]
        if best is not None and best_len < len(sequence):
            best = np.concatenate([best, np.full((len(sequence) - best_len, *best.shape[1:]), -1, np.int16)])
        return best, best_len


_STATES = {}


def _forget(state, owner):
    state = state()
    if state is not None:
        state.forget(owner)


class _Mx:
    """`mx` as a router copy sees it: live attributes (training patches included), the replay's argpartition. It holds
    the replay state weakly: other code may keep the router class (a functools.cache) after uninstall."""

    def __init__(self, state):
        self.state = state

    def argpartition(self, a, kth, axis=-1):
        state = self.state()
        return mx.argpartition(a, kth=kth, axis=axis) if state is None else state.argpartition(a, kth, axis)

    def __getattr__(self, name):
        return getattr(mx, name)


def _state(model):
    return _STATES.get(id(model)) if getattr(model, "_unsloth_routing_replay", None) is not None else None


def _batch_frame():
    """(uids, token chunk [rows, columns], real columns per row) of the mlx-lm batch calling the model now."""
    frame = sys._getframe(2)
    while frame is not None:
        local = frame.f_locals
        batch = local.get("self")
        uids = getattr(batch, "uids", None)
        if isinstance(uids, list) and frame.f_code.co_name == "_step" and "inputs" in local:
            chunk = np.array(local["inputs"]).reshape(len(uids), 1)
            return uids, chunk, [1] * len(uids)
        if isinstance(uids, list) and frame.f_code.co_name == "prompt" and "lengths" in local and "tokens" in local:
            tokens, n = local["tokens"], local.get("n_to_process")
            if not isinstance(tokens, mx.array) or n is None:
                return None
            done = local["max_length"] - tokens.shape[1]
            chunk = np.array(tokens[:, :n])
            return uids, chunk, [max(0, min(length - done, n)) for length in local["lengths"]]
        frame = frame.f_back
    return None


def _router_class(base, state, methods):
    state_ref = weakref.ref(state)
    proxy = _Mx(state_ref)
    del state

    def proxied(fn, helpers=True):
        namespace = {name: proxy if value is mx else value for name, value in _namespace(fn).items()}
        for name, helper in (_helpers(fn) if helpers else {}).items():
            namespace[name] = proxied(helper, helpers=False)
        return _copy_function(fn, namespace)

    call = methods["__call__"]
    replay_call = proxied(call)
    copies = {name: proxied(fn) for name, fn in methods.items() if name != "__call__"}

    def __call__(self, *args, **kwargs):
        state = state_ref()
        if state is None or state.capture is None and state.binding is None:
            return call(self, *args, **kwargs)
        state.layer, state.recorded_call = self._unsloth_replay_layer, False
        if state.capture is None:
            state.refresh()
        try:
            return replay_call(self, *args, **kwargs)
        finally:
            if not state.recorded_call and (state.capture is not None or state.live):
                state.warn(("unreached", base), f"Unsloth: a {base.__name__} layer picks its experts without "
                           "mx.argpartition (hashed routing or a fused kernel); MLX routing replay leaves it natural.")
            state.layer = None

    return type(base.__name__, (base,), {**copies, "__call__": __call__, "__module__": base.__module__,
                                         "_unsloth_replay_base": base})


def replay_installed(model):
    return _state(model) is not None


def captures_rollouts(model):
    state = _state(model)
    return state is not None and state.r3


def install_routing_replay(model):
    """Replay routes on every MoE router of `model`; returns the number of routers (0 when off or unsupported)."""
    r3, r2 = routing_replay_requested(), old_policy_replay_requested()
    state = _state(model)
    if state is not None:
        if (r3, r2) == (state.r3, state.r2):
            return len(state.layers)
        uninstall_routing_replay(model)
    if not (r3 or r2):
        return 0
    if os.environ.get(ROUTING_REPLAY_WEIGHTS_ENV) == "1":
        warnings.warn(f"Unsloth: {ROUTING_REPLAY_WEIGHTS_ENV}=1 has no MLX rollout weights to replay; the "
                      "replayed experts' weights are recomputed from the trainer's router.", stacklevel=2)
    if os.environ.get(ROUTING_REPLAY_PROMPT_START_ENV) == "1":
        warnings.warn(f"Unsloth: {ROUTING_REPLAY_PROMPT_START_ENV} is a vLLM option; MLX ignores it.", stacklevel=2)
    configs = [getattr(model, "config", None), getattr(getattr(model, "language_model", None), "config", None)]
    passes = max(_loop_passes(c) for c in configs if c is not None) if any(configs) else 1
    if passes > 1:
        warnings.warn(f"Unsloth: MLX routing replay is off for this looped model (loop_num_passes = {passes}): "
                      "every pass reruns the same routers.", stacklevel=2)
        return 0
    modules = dict(model.named_modules())
    routers = {}
    for name, module in modules.items():
        found = _routing_code(type(module))
        if found is None:
            continue
        parent = modules.get(name.rpartition(".")[0]) if "." in name else None
        experts = _expert_count(module, parent)
        match = _LAYER_INDEX_RE.search(f".{name}.")
        if experts and match is not None:
            stack = routers.setdefault(name[:max(match.start() - 1, 0)], {})
            stack.setdefault(int(match.group(1)), []).append((module, found, experts, _top_k(module, parent)))
    # The decoder stack with the most routers (an omni model's talker has its own); one router per layer.
    stack, routers = max(routers.items(), key=lambda item: len(item[1]), default=(None, {}))
    routers = {layer: found[0] for layer, found in routers.items() if len(found) == 1}
    if not routers:
        warnings.warn("Unsloth: MLX routing replay found no MoE router it can replay on this model; it is off.",
                      stacklevel=2)
        return 0
    layers = sorted(routers)
    # DeepSeek-V2's group-limited router weights experts from scores it zeroed outside this forward's groups.
    if any(getattr(routers[layer][0], "topk_method", None) == "group_limited_greedy"
           and (getattr(routers[layer][0], "n_group", 1) or 1) > 1 for layer in layers):
        warnings.warn("Unsloth: MLX routing replay is off for group-limited routing, which gives a replayed expert "
                      "outside the current groups no weight.", stacklevel=2)
        return 0
    if len({routers[layer][3] for layer in layers} - {None}) > 1:
        warnings.warn("Unsloth: MLX routing replay is off for a model whose layers pick different numbers of experts.",
                      stacklevel=2)
        return 0
    state = _Replay(layers, [routers[layer][2] for layer in layers], [routers[layer][3] for layer in layers], r3, r2,
                    id(model), id(modules.get(stack)))
    classes = {}
    for index, layer in enumerate(layers):
        module, methods, *_ = routers[layer]
        base = type(module)
        if base not in classes:
            classes[base] = _router_class(base, state, methods)
        module.__class__ = classes[base]
        object.__setattr__(module, "_unsloth_replay_layer", index)
    _STATES[id(model)] = state
    weakref.finalize(model, _STATES.pop, id(model), None)
    object.__setattr__(model, "_unsloth_routing_replay", tuple(found[0] for found in routers.values()))
    kinds = (["rollout ids"] if r3 else []) + (["old-policy routes (R2)"] if r2 else [])
    print(f"Unsloth: MLX MoE routing replay is on for {len(layers)} routers ({', '.join(kinds)}); "
          "GRPO trains and scores eagerly while it is on.")
    return len(layers)


def uninstall_routing_replay(model):
    for module in getattr(model, "_unsloth_routing_replay", None) or ():
        module.__class__ = type(module)._unsloth_replay_base
    _STATES.pop(id(model), None)
    if getattr(model, "_unsloth_routing_replay", None) is not None:
        object.__setattr__(model, "_unsloth_routing_replay", None)


@contextmanager
def rollout(model, owner, capture=True):
    """A rollout of `owner`'s rows: R2 starts afresh, and the text engine's forwards are captured for R3."""
    state = _state(model)
    if state is None:
        yield False
        return
    state.flush()
    state.rollouts.pop(id(owner), None)
    state.r2_tables.pop(id(owner), None)
    if id(owner) not in state.owners:
        try:
            weakref.finalize(owner, _forget, weakref.ref(state), id(owner))
            state.owners.add(id(owner))
        except TypeError:  # an owner without weak references keeps its tables until its next rollout
            pass
    capturing = state.r3 and capture
    if state.r3 and not capture:
        state.warn("uncaptured", "Unsloth: MLX routing replay captures rollout routes from mlx-lm text generation "
                                 "only; rollouts of vision models, with images or from vLLM route naturally.")
    if capturing:
        state.capture = {}
    try:
        yield capturing
    finally:
        if capturing:
            state.finish_capture(id(owner))


def bind_rows(model, owner, sequences, width, natural=()):
    """Force the routes of these rows (token tuples, padded to `width`) in the next forwards over them; rows in
    `natural` (media) keep the trainer's routing. None unbinds."""
    state = _state(model)
    if state is None:
        return
    state.flush()
    if sequences is None:
        return
    owner = id(owner)
    sequences = [tuple(int(t) for t in sequence) for sequence in sequences]
    found, wanted = [], []
    replayed = r2_replayed = unmatched = 0
    for row, sequence in enumerate(sequences):
        routes = stored = None
        if row not in natural:
            stored = state.r2_tables.get(owner, {}).get(sequence) if state.r2 else None
            routes, covered = state.r3_match(owner, sequence) if state.r3 and stored is None else (stored, 0)
            # As on torch, R2 records over a prefix capture only; mlx-lm feeds every token, so exact covers the row.
            if state.r2 and stored is None and covered < len(sequence):
                wanted.append(row)
        if stored is not None:
            r2_replayed += int((stored >= 0).all(-1).any(-1).sum())
        if routes is None:
            unmatched += len(sequence)
        else:
            replayed += int((routes >= 0).all(-1).any(-1).sum())
        found.append(routes)
    state.stats["forwards"] += 1
    state.stats["replayed_tokens"] += replayed
    state.stats["unmatched_tokens"] += unmatched
    state.stats["r2_replayed_tokens"] += r2_replayed
    known = [routes for routes in found if routes is not None]
    if not known and not wanted:
        return
    forced = valid = None
    if known:
        table = np.full((len(sequences), width, *known[0].shape[1:]), -1, np.int32)
        for row, routes in enumerate(found):
            if routes is not None and routes.shape[1:] == table.shape[2:]:
                n = min(width, len(routes))
                table[row, :n] = routes[:n]
        forced = [mx.array(table[:, :, i]) for i in range(len(state.layers))]
        valid = [mx.array((table[:, :, i] >= 0).all(-1, keepdims=True)) for i in range(len(state.layers))]
    state.bound = owner
    state.binding = (len(sequences), width, forced, valid,
                     (owner, sequences, wanted) if wanted else None, {}, sequences)


def routing_replay_stats(model):
    state = _state(model)
    if state is None:
        return {}
    if state.changed:
        mx.eval(state.changed)
        state.stats["changed_selections"] = state.stats.get("changed_selections", 0) + int(
            sum(int(x.item()) for x in state.changed))
        state.changed = []
    out = dict(state.stats)
    out.setdefault("changed_selections", 0)
    return out
