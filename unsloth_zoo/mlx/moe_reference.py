"""mlx-lm MoE models made to load and route checkpoints as transformers does."""

import importlib
from functools import wraps

import mlx.core as mx
import mlx.nn as nn

__all__ = ["ensure_reference_moe"]


def _softmax(logits):   # in float32 before ranking, as every reference router does
    return mx.softmax(logits.astype(mx.float32), axis = -1)


def _keep_float32(model_cls, *names):
    # Routers transformers keeps in float32; Unsloth's dtype cast honors cast_predicate.
    model_cls.cast_predicate = property(lambda self: lambda key: not any(n in key for n in names))


def _top_k(gates, k, bias = None, normalize = True):
    select = gates if bias is None else gates + bias
    inds = mx.stop_gradient(mx.argpartition(-select, kth = k - 1, axis = -1)[..., :k])
    scores = mx.take_along_axis(gates, inds, axis = -1)
    if normalize:
        scores = scores / mx.maximum(scores.sum(axis = -1, keepdims = True), 1e-12)
    return inds, scores


def _patch(cls, name, make):
    original = getattr(cls, name)
    bound = getattr(original, "__func__", None)   # a classmethod
    if not getattr(original, "_unsloth_reference_routing", False):
        patched = wraps(bound or original)(make(bound or original))
        patched._unsloth_reference_routing = True
        setattr(cls, name, classmethod(patched) if bound else patched)


def _keep_norm_topk_prob(module, always = ()):
    # ModelArgs.from_dict drops config keys the dataclass does not declare.
    def make(original):
        def from_dict(cls, params):
            args = original(cls, params)
            args.norm_topk_prob = bool(params.get("norm_topk_prob")) or params.get("model_type") in always
            return args
        return from_dict
    _patch(module.ModelArgs, "from_dict", make)


def _norm_flag_init(original):
    def __init__(self, args, *rest, **kwargs):
        original(self, args, *rest, **kwargs)
        self.norm_topk_prob = bool(getattr(args, "norm_topk_prob", False))
    return __init__


def _qwen2_moe(module):
    _keep_norm_topk_prob(module)
    cls = module.Qwen2MoeSparseMoeBlock
    _patch(cls, "__init__", _norm_flag_init)

    def make(original):
        def __call__(self, x):
            if not getattr(self, "norm_topk_prob", False):
                return original(self, x)
            inds, scores = _top_k(_softmax(self.gate(x)), self.top_k)
            y = (self.switch_mlp(x, inds) * scores[..., None].astype(x.dtype)).sum(axis = -2)
            return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return __call__
    _patch(cls, "__call__", make)


def _hunyuan(module):
    # Hunyuan-A13B's reference topkgating and transformers' HunYuanMoEV1 always renormalize the top-k weights.
    _keep_norm_topk_prob(module, always = ("hunyuan_v1_moe",))
    _keep_float32(module.Model, ".mlp.gate.wg.")
    cls = module.MoeBlock
    _patch(cls, "__init__", _norm_flag_init)

    def make(original):
        def __call__(self, x):
            if not getattr(self, "norm_topk_prob", False):
                return original(self, x)
            inds, scores = _top_k(_softmax(self.gate(x)), self.top_k)
            y = (self.switch_mlp(x, inds) * scores[..., None].astype(x.dtype)).sum(axis = -2)
            return y + self.shared_mlp(x) if self.use_shared_mlp else y
        return __call__
    _patch(cls, "__call__", make)


class _MoeStatics(nn.Module):
    def __init__(self, num_experts):
        super().__init__()
        self.e_score_correction_bias = mx.zeros((1, num_experts))


def _ernie4_5_moe(module):
    # transformers and llama.cpp select by softmax + the checkpoint's moe_statics bias, weigh unbiased; mlx-lm drops it.
    cls = module.Ernie4_5_MoeMLP

    def make_call(original):
        def __call__(self, x):
            if "moe_statics" not in self:
                return original(self, x)
            gates = self.gate_act(self.gate(x.astype(mx.float32)))
            inds, scores = _top_k(gates, self.k, self.moe_statics.e_score_correction_bias[0])
            y = (self.switch_mlp(x, inds) * scores[..., None].astype(x.dtype)).sum(axis = -2)
            return y + self.shared_experts(x) if self.shared_experts is not None else y
        return __call__
    _patch(cls, "__call__", make_call)

    def make_sanitize(original):
        def sanitize(self, weights):
            keep = {}
            for key, value in weights.items():
                parts = key.split(".")
                if key.endswith(".mlp.moe_statics.e_score_correction_bias") and parts[:2] == ["model", "layers"]:
                    mlp = self.model.layers[int(parts[2])].mlp
                    if isinstance(mlp, cls):
                        if "moe_statics" not in mlp:   # GGUF export replays this on a loaded model
                            mlp.moe_statics = _MoeStatics(value.shape[-1])
                        keep[key] = value
            return {**original(self, weights), **keep}
        return sanitize
    _patch(module.Model, "sanitize", make_sanitize)
    _keep_float32(module.Model, ".mlp.gate.", "moe_statics")


def _jamba(module):
    # transformers weighs the top-k by the softmax over every expert; mlx-lm softmaxes the top-k logits only.
    def make(original):
        def __call__(self, x):
            inds, scores = _top_k(_softmax(self.router(x)), self.num_experts_per_tok, normalize = False)
            return (self.switch_mlp(x, inds) * scores[..., None].astype(x.dtype)).sum(axis = -2)
        return __call__
    _patch(module.JambaSparseMoeBlock, "__call__", make)


def _gpt_oss(module):
    # transformers' bf16 experts are input-major; mlx-lm's sanitize splits gate/up from output-major ones.
    def make(original):
        def sanitize(self, weights):
            out = {}
            for key, value in weights.items():
                if key.endswith(("experts.gate_up_proj", "experts.down_proj")) and value.ndim == 3:
                    key, value = key + ".weight", mx.contiguous(value.swapaxes(-1, -2))
                out[key] = value
            return original(self, out)
        return sanitize
    _patch(module.Model, "sanitize", make)


_PATCHES = {
    "qwen2_moe": _qwen2_moe, "hunyuan": _hunyuan, "ernie4_5_moe": _ernie4_5_moe, "jamba": _jamba, "gpt_oss": _gpt_oss,
}


# Hunyuan-A13B's published config spells the architecture mlx-lm implements as `hunyuan`.
_ALIASES = {"hunyuan_v1_moe": "hunyuan"}


def ensure_reference_moe(model_type) -> None:
    """Patch the mlx-lm module a model type loads through, before the model is built."""
    model_type = str(model_type or "")
    name = _ALIASES.get(model_type, model_type)
    if name not in _PATCHES:
        return
    if name != model_type:
        from mlx_lm.utils import MODEL_REMAPPING

        MODEL_REMAPPING.setdefault(model_type, name)
    _PATCHES[name](importlib.import_module(f"mlx_lm.models.{name}"))
