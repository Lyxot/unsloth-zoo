"""MLX RLOO: TRL's RLOOTrainer on the GRPO rollout, reward and reference machinery."""

import warnings
from dataclasses import dataclass, field
from functools import partial

import mlx.core as mx
import numpy as np

from .grpo import (
    GRPO_LOSS_OPTIONS, GRPOBatchPlan, GRPOObjective, create_grpo_eval_plan, grpo_layout_options, grpo_logps,
    refuse_grpo_options,
)
from .preference import _make_preference_cce_scorer, _preference_ids, _response_mask, _supervised_tokens
from .trainer import MLXGRPOConfig, MLXGRPOTrainer

# log(float32 max) / 2, so exp of it squared (in the gradient) stays finite, as CUDA Unsloth caps it.
_LOG_RATIO_CAP = 44.361419677734375


@dataclass(init=False)
class MLXRLOOConfig(MLXGRPOConfig):
    """TRL's RLOOConfig: GRPO's rollout fields with RLOO's defaults; beta penalizes each reward by its summed
    first-order KL. loss_type is read only through the epsilon_high it resolves (dapo raises it, as for GRPO); GRPO's
    other loss options are refused, as TRL's RLOOConfig refuses them."""

    trains_grpo_loss = False
    num_generations: int = field(default=2, kw_only=True)
    beta: float | None = field(default=0.05, kw_only=True)
    loss_type: str | None = "grpo"
    mask_truncated_completions: bool | None = field(default=False, kw_only=True)
    normalize_advantages: bool = field(default=False, kw_only=True)
    reward_clip_range: tuple[float, float] | None = field(default=None, kw_only=True)

    def __init__(self, *args, **kwargs):
        refuse_grpo_options("RLOO", kwargs, GRPO_LOSS_OPTIONS)
        super().__init__(*args, **kwargs)
        GRPOObjective(loss_type=self.loss_type)  # checks the name


def rloo_advantages(rewards_per_func, reward_weights, num_generations, *, kl=None, beta=0.0,
                    reward_clip_range=None, normalize=False):
    """TRL's RLOO advantages: unscorable rows (every reward None) leave the leave-one-out baseline and get 0."""
    rewards_per_func = np.asarray(rewards_per_func, dtype=np.float64)
    raw = np.nansum(rewards_per_func * np.asarray(reward_weights, dtype=np.float64)[None, :], axis=1)
    raw[np.isnan(rewards_per_func).all(axis=1)] = np.nan
    rewards = raw if reward_clip_range is None else np.clip(raw, *reward_clip_range)
    if kl is not None:
        rewards = rewards - beta * np.asarray(kl, dtype=np.float64)
    groups = rewards.reshape(-1, num_generations)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        counts = (~np.isnan(groups)).sum(axis=1, keepdims=True)
        baselines = (np.nansum(groups, axis=1, keepdims=True) - groups) / (counts - 1)
        advantages = (groups - baselines).reshape(-1)
        if normalize:
            advantages = (advantages - np.nanmean(advantages)) / (np.nanstd(advantages, ddof=1) + 1e-4)
        group_std = np.nanstd(groups, axis=1, ddof=1) if num_generations > 1 else np.zeros(len(groups))
        stats = {
            "reward": float(np.nanmean(raw)),
            "reward_std": float(np.nanstd(raw, ddof=1)),
            "frac_reward_zero_std": float(np.isclose(group_std, 0.0).mean()),
        }
    return np.nan_to_num(advantages, nan=0.0).astype(np.float32), stats


class RLOOBatchPlan(GRPOBatchPlan):
    """A GRPO plan whose advantages are RLOO's; beta scores the policy and reference before advantages need them."""

    def __init__(self, *args, beta=0.0, reward_clip_range=None, normalize_advantages=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.reward_clip_range = reward_clip_range
        self.normalize_advantages = bool(normalize_advantages)
        self._kl = None

    def _finish_generation(self, visit, prompts, read, encoded, results):
        self._kl = self._sequence_kl(visit, prompts, encoded, results) if self.beta else None
        return super()._finish_generation(visit, prompts, read, encoded, results)

    def _sequence_kl(self, visit, prompts, encoded, results):
        cut = self._cut(results)
        sequences = [tuple(self._prompt_ids[prompt]) + tuple(ids) for prompt, (ids, _) in zip(prompts, cut)]
        prompt_lengths = np.array([len(self._prompt_ids[prompt]) for prompt in prompts])
        media = [encoded[prompt][1:3] for prompt in prompts] if encoded else None
        # Rows are still in generation order, not the layout a vision family's compiled step was surveyed for.
        self._eager_generation = self._families is not None
        try:
            policy = self._score(
                lambda batch, lengths, indices, prefix: mx.stop_gradient(
                    self._logps(self._model, batch, lengths, indices, prefix)),
                visit, sequences, prompt_lengths, media,
            )
            reference = self._score(
                lambda batch, lengths, indices, prefix: self._reference_policy.forward(
                    self._model, batch, lengths,
                    response_scorer=lambda model, batch, lengths: self._reference_logps(
                        model, batch, lengths, indices, prefix),
                ),
                visit, sequences, prompt_lengths, media,
            )
        finally:
            self._eager_generation = False
        kept = [not (self.mask_truncated_completions and truncated) for _, truncated in cut]
        kl = np.array([
            float((p[start - 1:] - r[start - 1:]).sum()) if keep else 0.0
            for p, r, start, keep in zip(policy, reference, prompt_lengths, kept)
        ])
        tokens = sum(len(ids) for (ids, _), keep in zip(cut, kept) if keep)
        self._record("kl", kl.sum() / max(tokens, 1))
        return kl

    def _warn_truncation(self, rate):
        pass  # GRPO's only, as in CUDA Unsloth

    def _advantages(self, rewards, truncated):
        return rloo_advantages(
            rewards, self._reward_weights, self.num_generations, kl=self._kl, beta=self.beta,
            reward_clip_range=self.reward_clip_range, normalize=self.normalize_advantages,
        )


def rloo_terms(objective, new, advantages, mask, old=None):
    """TRL's RLOO clipped objective on the sequence-summed log-ratio, per sequence; also the uncapped ratio."""
    keep = mask > 0
    zero = mx.array(0.0, mx.float32)
    new = mx.where(keep, new, zero)
    if isinstance(old, tuple):  # old log-probs not yet known are the step's own
        old = mx.where(old[1], old[0], mx.stop_gradient(new))
    old = mx.stop_gradient(new) if old is None else mx.where(keep, old, zero)
    log_ratio = ((new - old) * mask).sum(-1)
    cap = mx.where(advantages > 0, mx.array(np.log1p(objective.epsilon_high), mx.float32), mx.array(_LOG_RATIO_CAP))
    coef_1 = mx.exp(mx.minimum(log_ratio, cap))
    coef_2 = mx.clip(coef_1, 1 - objective.epsilon, 1 + objective.epsilon_high)
    per_sequence = -mx.minimum(coef_1 * advantages, coef_2 * advantages)
    return per_sequence, mx.exp(mx.stop_gradient(log_ratio))


RLOO_CLIP_METRICS = (
    "clip_ratio/low_mean", "clip_ratio/low_min", "clip_ratio/high_mean", "clip_ratio/high_max",
    "clip_ratio/region_mean",
)


def rloo_stats(objective, coef_1, advantages, mask, entropies=None):
    """TRL's RLOO micro-batch metrics: clipping per sequence (min / max over sequences), entropy per token."""
    low = ((coef_1 < 1 - objective.epsilon) & (advantages < 0)).astype(mx.float32)
    high = ((coef_1 > 1 + objective.epsilon_high) & (advantages > 0)).astype(mx.float32)
    values = [mask.sum(-1).mean(), low.mean(), low.min(), high.mean(), high.max(), mx.maximum(low, high).mean()]
    if entropies is not None:
        values.append((entropies * mask).sum() / mx.maximum(mask.sum(), mx.array(1.0)))
    return mx.stop_gradient(mx.stack([*values, mx.array(1.0)]).astype(mx.float32))


def make_rloo_loss_fn(objective, *, scorer=None, report_logps=False, differentiated=True):
    """RLOO's mean per-sequence loss over a GRPO micro-batch; entropy is logged on the logits path only (not CCE)."""
    entropy = False if scorer is None else None
    logps = grpo_logps(objective.temperature, scorer, differentiated=differentiated, entropy=entropy)
    names = ("completion_length", *RLOO_CLIP_METRICS, *(("entropy",) if entropy is not None else ()))

    def loss_fn(
        model, batch, lengths, normalizers, advantages, kept, old=None, ref=None, cce_indices=None, weights=None,
        prefix=None,
    ):
        new, entropies = logps(model, batch, lengths, cce_indices, prefix), None
        if entropy is not None:
            new, entropies = new
        mask = _response_mask(_preference_ids(batch)[:, 1:], lengths) * kept[:, None].astype(mx.float32)
        per_sequence, coef_1 = rloo_terms(objective, new, advantages, mask, old=old)
        stats = rloo_stats(objective, coef_1, advantages, mask, entropies)
        stats = (stats, mx.stop_gradient(new)) if report_logps else stats
        return per_sequence.mean(), mx.array(1, dtype=mx.int32), stats

    loss_fn._unsloth_supervised_tokens = _supervised_tokens
    loss_fn._unsloth_preference_metrics = names
    loss_fn._unsloth_preference_stats_width = len(names) + 1
    loss_fn._unsloth_preference_report = lambda summed: {
        name: summed[index] / summed[len(names)] for index, name in enumerate(names)
    }
    loss_fn._unsloth_cce_compaction = bool(getattr(scorer, "compaction", False))
    loss_fn._unsloth_grpo_scorer = scorer
    if scorer is not None:
        loss_fn._unsloth_cce_backend = "runtime-cce"
    return loss_fn


def make_rloo_eval_fn(objective, *, scorer=None):
    loss_fn = make_rloo_loss_fn(objective, scorer=scorer, differentiated=False)

    def eval_fn(model, batch, *rest):
        loss, _, stats = loss_fn(model, batch, *rest)
        return loss, mx.array(_preference_ids(batch).shape[0], dtype=mx.int32), stats

    eval_fn.__dict__.update(loss_fn.__dict__)
    return eval_fn


class MLXRLOOTrainer(MLXGRPOTrainer):
    """MLX RLOO trainer matching TRL's RLOOTrainer; reward_funcs, reference and rollouts as MLXGRPOTrainer."""

    config_class = MLXRLOOConfig
    checkpoint_objective = "rloo"

    def _objective(self, args):
        return GRPOObjective(
            loss_type="grpo", beta=0.0, epsilon=args.epsilon, epsilon_high=args.epsilon_high,
            temperature=args.temperature, max_completion_length=args.max_completion_length,
        )

    def _grpo_loss_fns(self, model, args, plan):
        objective = self._objective(args)
        scorer = _make_preference_cce_scorer(model, temperature=objective.temperature) if args.use_cce else None
        loss_fn = make_rloo_loss_fn(objective, scorer=scorer, report_logps=plan.needs_step_logps)
        if scorer is None:  # entropy is logged over every completion, so no zero-advantage micro-step skips its forward
            plan.forward_zero_advantage = True
        return (
            loss_fn, make_rloo_eval_fn(objective, scorer=scorer),
            f"RLOO loss (beta={args.beta}, num_generations={args.num_generations})",
        )

    def _rloo_plan_class(self, args):
        return partial(
            RLOOBatchPlan, beta=args.beta, reward_clip_range=args.reward_clip_range,
            normalize_advantages=args.normalize_advantages,
        )

    def _grpo_plan_options(self, args):
        # The plan scores its reference itself, before advantages.
        return {**super()._grpo_plan_options(args), "with_reference": False, "plan_class": self._rloo_plan_class(args)}

    def _grpo_loss_plan_options(self, args):
        # beta is not in the loss, so a zero-advantage row carries no gradient whatever beta is.
        return dict(
            **self._grpo_sampling_options(args), score_temperature=args.temperature,
            prefix_grouping=self._grpo_prefix_grouping(args, objective=self._objective(args)), **grpo_layout_options(
                self._objective(args), distributed=getattr(self, "distributed_world_size", 1) > 1,
            ),
        )

    def _create_grpo_eval_plan(self, dataset, batch_size, train_plan):
        args = self.args
        return create_grpo_eval_plan(
            dataset, self.tokenizer, num_generations=args.num_generations_eval or args.num_generations,
            batch_size=batch_size,
            **self._grpo_sampling_options(args), score_temperature=args.temperature, max_seq_length=args.max_seq_length,
            mask_truncated_completions=args.mask_truncated_completions, max_prompt_length=args.max_prompt_length,
            chat_template_kwargs=args.chat_template_kwargs,
            seed=args.seed, plan_class=self._rloo_plan_class(args), **self._grpo_vision_options(),
        )
