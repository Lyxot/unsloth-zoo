"""MLX AsyncGRPO: TRL's AsyncGRPOTrainer with the in-process MLX engine as its sampler, whose log-probs are pi_old.
Each generation is sampled right before the first optimizer step that trains it, by that step's weights; a generation
of whole groups larger than a step trains over the next steps too, so its samples lag by fewer steps than it spans."""

import math
from dataclasses import dataclass, field, fields, replace
from functools import cache, partial

import mlx.core as mx
import numpy as np

from .grpo import (
    GRPO_LOSS_OPTIONS, GRPOBatchPlan, _filtered, _grpo_prompt_has_parts, calculate_rewards,
    grpo_logps, grpo_sampling, refuse_grpo_options, reward_function_name,
)
from .preference import _make_preference_cce_scorer, _preference_ids, _response_mask, _supervised_tokens
from .trainer import MLXGRPOConfig, MLXGRPOTrainer, MLXTrainingConfig
from .utils import _AUDIO_PART_TYPES, _VIDEO_PART_TYPES

# TRL's AsyncGRPOConfig fields beyond TrainingArguments; every other GRPO field keeps the value a default config holds.
ASYNC_GRPO_TRL_FIELDS = frozenset((
    "model_init_kwargs", "dtype", "trust_remote_code", "router_aux_loss_coef", "num_generations",
    "max_completion_length", "temperature", "top_p", "top_k", "min_p", "chat_template_kwargs",
    "max_tool_calling_iterations", "vllm_server_base_url", "vllm_server_timeout", "epsilon", "epsilon_high",
    "score_centering", "vllm_importance_sampling_clip_min", "vllm_importance_sampling_clip_max", "num_sampler_logprobs",
    "token_budget", "max_concurrent_rollouts", "max_staleness", "weight_sync_steps", "rollout_worker_timeout",
    "log_completions", "num_completions_to_print",
))

ASYNC_GRPO_REFUSED_OPTIONS = {
    **{name: off for name, off in GRPO_LOSS_OPTIONS.items() if name != "rollout_logprobs_as_old"},
    "rollout_logprobs_as_old": (None, True), "scale_rewards": ("group", True), "loss_type": (None,),
    "beta": (None, 0, 0.0),
    "num_iterations": (1,), "steps_per_generation": (None,), "generation_batch_size": (None,),
    "mask_truncated_completions": (None, False), "reward_weights": (None,), "shuffle_dataset": (False,),
    "repetition_penalty": (1.0,),
    "use_vllm": (False,), "vllm_sampling_params": (None,), "vllm_importance_sampling_mode": (None,),
    "prefix_grouper": (None, False), "sync_ref_model": (False,), "num_generations_eval": (None,),
    "token_budget": (None,), "router_aux_loss_coef": (None, 0, 0.0), "max_tool_calling_iterations": (None,),
}

_MEDIA_PART_TYPES = ("image", "image_url", "input_image", *_VIDEO_PART_TYPES, *_AUDIO_PART_TYPES)

ASYNC_GRPO_CUDA_LOSS_OPTIONS = {
    "importance_sampling_mask": (False,), "unsloth_sampler_kl_coef": (0.0, None),
    "unsloth_sampler_kl_estimator": ("k1",), "unsloth_topr": (False,),
}


@cache
def _async_grpo_refused_options():
    default = MLXAsyncGRPOConfig()
    grpo_only = {f.name for f in fields(MLXGRPOConfig)} - {f.name for f in fields(MLXTrainingConfig)}
    options = {name: (getattr(default, name),) for name in grpo_only - ASYNC_GRPO_TRL_FIELDS}
    options.update({name: (*off, getattr(default, name)) for name, off in ASYNC_GRPO_REFUSED_OPTIONS.items()})
    return options


@dataclass(init=False)
class MLXAsyncGRPOConfig(MLXGRPOConfig):
    """TRL's AsyncGRPOConfig. Micro-batches hold per_device_train_batch_size completions (TRL packs them by
    token_budget), max_completion_length keeps MLX GRPO's default 256, and the vLLM server fields are inert."""

    trains_grpo_loss = False
    learning_rate: float = 1e-6
    lr_scheduler_type: str = "constant"
    num_generations: int = field(default=8, kw_only=True)
    beta: float | None = field(default=0.0, kw_only=True)
    shuffle_dataset: bool = field(default=False, kw_only=True)
    score_centering: bool = field(default=True, kw_only=True)
    num_sampler_logprobs: int = field(default=8, kw_only=True)
    vllm_importance_sampling_clip_min: float | None = field(default=0.5, kw_only=True)
    vllm_importance_sampling_clip_max: float | None = field(default=5.0, kw_only=True)
    max_staleness: int = field(default=4, kw_only=True)
    weight_sync_steps: int = field(default=1, kw_only=True)
    token_budget: int | None = field(default=None, kw_only=True)
    router_aux_loss_coef: float | None = field(default=None, kw_only=True)
    max_tool_calling_iterations: int | None = field(default=None, kw_only=True)
    max_concurrent_rollouts: int = field(default=512, kw_only=True)
    vllm_server_base_url: str = field(default="http://localhost:8000", kw_only=True)
    vllm_server_timeout: float = field(default=1800.0, kw_only=True)
    rollout_worker_timeout: float = field(default=300.0, kw_only=True)
    dtype: str | None = field(default="float32", kw_only=True)

    def _default_generation_batch_size(self):
        # TRL trains a group's rows over as many steps as they fill (CUDA Unsloth keeps the batch size).
        return math.lcm(self.per_device_train_batch_size * self.gradient_accumulation_steps, max(self.num_generations, 1))

    def __init__(self, *args, **kwargs):
        if kwargs:
            refuse_grpo_options("AsyncGRPO", kwargs, _async_grpo_refused_options())
        kwargs["prefix_grouper"] = False  # unused, so its environment default is not read
        epsilon_high = kwargs.get("epsilon_high")
        super().__init__(*args, **kwargs)
        steps, partial = divmod(self.steps_per_generation, self.gradient_accumulation_steps)
        if partial or steps - 1 > self.max_staleness:
            raise ValueError(
                f"Unsloth MLX AsyncGRPO: a generation of {self.generation_batch_size} completions must fill whole "
                f"optimizer steps, at most max_staleness + 1 = {self.max_staleness + 1} of them; raise "
                "per_device_train_batch_size or gradient_accumulation_steps."
            )
        self.epsilon_high = self.epsilon if epsilon_high is None else float(epsilon_high)
        self.rollout_logprobs_as_old, self.mask_truncated_completions = True, False
        low, high = self.vllm_importance_sampling_clip_min, self.vllm_importance_sampling_clip_max
        if not all(isinstance(bound, (int, float)) and not isinstance(bound, bool) for bound in (low, high)) or low >= high:
            raise ValueError(
                "Unsloth MLX AsyncGRPO: vllm_importance_sampling_clip_min and vllm_importance_sampling_clip_max must "
                f"be numbers with min < max, not {low!r} and {high!r}."
            )
        sampling = grpo_sampling(self)
        if (sampling.top_p < 1.0 or sampling.min_p) and not sampling.top_k:
            raise ValueError("Unsloth MLX AsyncGRPO: top_p < 1 or min_p > 0 needs top_k > 0, as in TRL.")
        if self.num_generations < 2:
            raise ValueError("Unsloth MLX AsyncGRPO: num_generations must be at least 2, as in TRL.")
        if self.score_centering and self.num_sampler_logprobs < 1:
            raise ValueError("Unsloth MLX AsyncGRPO: score_centering needs num_sampler_logprobs >= 1, as in TRL.")


def async_grpo_advantages(rewards_per_func, num_generations):
    """TRL's AsyncGRPO advantages (unweighted rewards standardized over each group's scored rows, 0 for unscored ones),
    which rows lie in groups TRL drops (all scored rewards equal), and the reward statistics."""
    rewards = np.nansum(rewards_per_func, axis=1).astype(np.float64)
    rewards[np.isnan(rewards_per_func).all(axis=1)] = np.nan
    groups = rewards.reshape(-1, num_generations)
    advantages, dropped, stuck = np.zeros_like(groups), np.zeros(len(groups), dtype=bool), []
    for index, group in enumerate(groups):
        scored = group[~np.isnan(group)]
        if len(scored):
            advantages[index, ~np.isnan(group)] = (scored - scored.mean()) / (scored.std() + 1e-8)
            stuck.extend([scored.mean()] if np.all(scored == scored[0]) else [])
        dropped[index] = np.all(scored == scored[:1])
    scored = rewards[~np.isnan(rewards)]  # TRL's rates: (sum, count) over a logging window
    stats = {"reward": (float(scored.sum()), len(scored)), "frac_zero_std_groups": (float(dropped.sum()), len(dropped)),
             "reward_zero_std_groups": (float(np.sum(stuck)), len(stuck))}
    return advantages.reshape(-1).astype(np.float32), np.repeat(dropped, num_generations), stats


class AsyncGRPOBatchPlan(GRPOBatchPlan):
    """Groups in generation order; a dropped group's rows are never weighed or measured, as TRL never trains them, and a
    window of only those makes no update (it still takes a step, which TRL's would not)."""

    def __init__(self, *args, max_dropped_groups=None, centering=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_dropped_groups, self.centering = max_dropped_groups, centering
        self.forward_zero_advantage = False  # score centering forwards GRPO's for its metrics; TRL never forwards these
        self._dropped = None
        self._dropped_in_a_row = self._resumed_at = 0
        self.sampler_head += bool(self.sampler_head)  # TRL's vLLM head: the best, and the sampled token outside them

    @property
    def replays_candidates(self):
        return _filtered(self.sampling)

    @property
    def _engine_head(self):
        return max(self.sampler_head - 1, 0)

    def _rollout_heads(self, prompts, results):
        mx.eval([result.logprob_array for result in results])
        rows = []
        for (ids, logps), (sampled, _), result in zip(super()._rollout_heads(prompts, results), self._cut(results), results):
            pad = len(ids) - len(sampled)
            token = np.concatenate([np.full(pad, -1), sampled]).astype(np.int32)
            best = np.argsort(-logps, axis=1, kind="stable")
            ids, logps = np.take_along_axis(ids, best, axis=1), np.take_along_axis(logps, best, axis=1)
            logp = np.concatenate([np.zeros(pad, np.float32), np.array(result.logprob_array.astype(mx.float32))])
            outside = (token >= 0) & ~(ids[:, :self.centering] == token[:, None]).any(axis=1)
            ids = np.where(outside[:, None] & (ids == token[:, None]), -1, ids)  # moved to the last column
            rows.append((np.concatenate([ids, np.where(outside, token, -1)[:, None]], axis=1),
                         np.concatenate([logps, np.where(outside, logp, 0)[:, None]], axis=1)))
        return rows

    def _shuffled(self, visit, rows):
        return np.arange(rows)

    def _rewards(self, rows, prompts, completions, completion_ids, extra, logged):
        groups = range(0, len(completion_ids), self.num_generations)
        distinct = sum(len(set(map(tuple, completion_ids[start:start + self.num_generations]))) for start in groups)
        self._metrics.setdefault("completions/duplicate_frac", []).append(
            (len(completion_ids) - distinct, len(completion_ids))
        )
        return calculate_rewards(
            self._reward_funcs, rows, prompts=prompts, completions=completions, completion_ids=completion_ids,
            trainer_state=None, excluded=self.reward_excluded_columns, group_size=self.num_generations,
        )

    def _dead(self, advantages, kept):
        return ~kept

    def _skipped_stats(self, completion_length):
        return async_grpo_empty_stats(self._loss_metrics)

    def start_at(self, visit):
        # The prompt stream is fixed: a resumed run regenerates the generation it stopped in and trains its other slots.
        super().start_at(visit - visit % self._repeats)
        self._resumed_at = visit

    def _warn_truncation(self, rate):
        pass

    def _record_generation(self, lengths, truncated, rewards, reward_stats):
        super()._record_generation(lengths, truncated, rewards, {})
        for column, reward_func in enumerate(self._reward_funcs):
            scored = rewards[:, column][~np.isnan(rewards[:, column])]
            means = f"rewards/{reward_function_name(reward_func)}/mean"
            reward_stats[means] = tuple(np.add(reward_stats.get(means, (0.0, 0)), (scored.sum(), len(scored))))
            self._metrics[means].pop()
        for name, rate in reward_stats.items():
            self._metrics.setdefault(name, []).append(rate)
        terminated = lengths[~truncated]  # TRL's length rates; terminated extrema only of terminated replies
        for name, values in (("mean_length", lengths), ("mean_terminated_length", terminated)):
            self._metrics[f"completions/{name}"][-1] = (float(values.sum()), len(values))
        for name in ("min", "max") if not len(terminated) else ():
            self._metrics[f"completions/{name}_terminated_length"].pop()

    def pop_metrics(self):
        recorded, self._metrics, values = self._metrics, {}, {}
        for name, entries in recorded.items():
            if entries and isinstance(entries[0], tuple):
                total, count = map(sum, zip(*entries))
                if count:
                    values[name] = total / count
            elif valid := [value for value in entries if not np.isnan(value)]:
                values[name] = float({"max": max, "min": min}.get(_extremum(name), np.mean)(valid))
        return values

    def _finish_generation(self, visit, *args):
        # Only groups with a slot this run trains count: not those before a resume, nor past the last step.
        first = max(self._resumed_at - visit, 0) * self.batch_size
        end = min(self._repeats, len(self._schedule) - visit) * self.batch_size
        self._trained_groups = slice(first // self.num_generations, -(-end // self.num_generations))
        return super()._finish_generation(visit, *args)

    def _advantages(self, rewards, truncated):
        advantages, self._dropped, stats = async_grpo_advantages(rewards, self.num_generations)
        for dropped in self._dropped[::self.num_generations][self._trained_groups]:
            self._dropped_in_a_row = self._dropped_in_a_row + 1 if dropped else 0
            if self.max_dropped_groups is not None and self._dropped_in_a_row >= self.max_dropped_groups:
                raise RuntimeError(
                    f"Unsloth MLX AsyncGRPO: the last {self._dropped_in_a_row} generated groups were all dropped, "
                    "because the rewards of each group were equal, so nothing can be trained. Check that the reward "
                    "functions return different rewards for different completions."
                )
        return advantages, stats

    def _kept(self, truncated):
        return ~self._dropped


ASYNC_GRPO_METRICS = (
    "sampling/importance_sampling_ratio/min", "sampling/importance_sampling_ratio/mean",
    "sampling/importance_sampling_ratio/max", "sampling/sampling_logp_difference/mean",
    "sampling/sampling_logp_difference/max", "clip_ratio/low_mean", "clip_ratio/high_mean", "clip_ratio/region_mean",
    "clip_ratio/low_min", "clip_ratio/high_max", "sampling/masked_mean",
)


def async_grpo_terms(new, old, advantages, mask, *, low, high, epsilon_low, epsilon_high, head=None, train_head=None):
    """TRL's AsyncGRPO per-token loss against the sampler's log-probs old (score centering given the sampler's top-k
    head and the trainer's log-probs at it, else clipped; a ratio outside [low, high] masked), log-ratio, head mass."""
    zero = mx.array(0.0, mx.float32)
    log_ratio = mx.where(mask > 0, new - old, zero)
    coef_1 = mx.exp(log_ratio)
    is_masked = (coef_1 < low) | (coef_1 > high)
    advantages = advantages[:, None]
    if head is None:
        coef_2 = mx.clip(coef_1, 1 - epsilon_low, 1 + epsilon_high)
        per_token = -mx.minimum(coef_1 * advantages, coef_2 * advantages) * (~is_masked)
        return per_token, log_ratio, None
    q = mx.where(head[0] >= 0, mx.exp(head[1]), zero)
    member = q > 0
    p = mx.where(member, mx.exp(mx.stop_gradient(train_head)), zero)
    kept_head = mx.where((p >= low * q) & (p <= high * q), p, zero)
    tail_ratio = mx.maximum(1 - p.sum(-1), zero) / mx.maximum(1 - q.sum(-1), mx.array(np.finfo(np.float32).tiny))
    tail = ((tail_ratio >= low) & (tail_ratio <= high)).astype(mx.float32)
    residual = mx.stop_gradient(kept_head - tail[..., None] * p)
    weight = mx.stop_gradient(mx.where(is_masked, zero, coef_1))
    correction = (residual * mx.where(member, train_head, zero)).sum(-1)
    return -advantages * (weight * new - correction), log_ratio, q.sum(-1)


def replay_candidates(new, train_head, old, head):
    """The policy's (new, train_head) and the sampler's (old, head) log-probs, each renormalized over the candidates
    top-k / top-p / min-p left the token's draw: the head's entries of nonzero probability."""
    member = (head[0] >= 0) & (head[1] > -mx.inf)
    drawn = member.any(-1)

    def mass(logps):
        kept = mx.where(drawn[..., None], mx.where(member, logps, -mx.inf), mx.array(0.0, mx.float32))
        return mx.where(drawn, mx.logsumexp(kept, axis=-1), mx.array(0.0, mx.float32))

    policy, sampler = mass(train_head), mass(head[1])
    return new - policy, train_head - policy[..., None], old - sampler, (head[0], head[1] - sampler[..., None])


def _extremum(name):
    """TRL's reduction of a logged metric: "max" or "min" when its last part names one, else its mean."""
    words = name.split("/")[-1].split("_")
    return "max" if "max" in words else "min" if "min" in words else None


def async_grpo_empty_stats(names):
    """A micro-batch with no trained token: no count, and extrema any trained one replaces."""
    return np.array([{"max": -np.inf, "min": np.inf}.get(_extremum(name), 0.0) for name in names] + [0.0], np.float32)


def async_grpo_stats(log_ratio, advantages, mask, epsilon_low, epsilon_high, low, high, mass=None, entropies=None):
    """A micro-batch's metrics over its trained tokens, as TRL logs them per micro-batch; one with none counts 0."""
    keep = mask > 0
    coef_1 = mx.exp(log_ratio)
    count = mx.maximum(mask.sum(), mx.array(1.0))
    tokens = lambda values: (values * mask).sum() / count  # noqa: E731
    advantages = advantages[:, None]
    low_clip = ((coef_1 < 1 - epsilon_low) & (advantages < 0)).astype(mx.float32)
    high_clip = ((coef_1 > 1 + epsilon_high) & (advantages > 0)).astype(mx.float32)
    rows = mask.sum(-1) > 0
    per_row = lambda values: (values * mask).sum(-1) / mx.maximum(mask.sum(-1), mx.array(1.0))  # noqa: E731
    difference = mx.abs(log_ratio)
    values = [
        mx.where(keep, coef_1, mx.inf).min(), tokens(coef_1), mx.where(keep, coef_1, -mx.inf).max(),
        tokens(difference), mx.where(keep, difference, -mx.inf).max(),
        tokens(low_clip), tokens(high_clip), tokens(mx.maximum(low_clip, high_clip)),
        mx.where(rows, per_row(low_clip), mx.inf).min(), mx.where(rows, per_row(high_clip), -mx.inf).max(),
        tokens(((coef_1 < low) | (coef_1 > high)).astype(mx.float32)),
    ]
    values += [] if mass is None else [tokens(mass)]
    values += [] if entropies is None else [tokens(entropies)]
    return mx.stop_gradient(mx.stack([*values, rows.any().astype(mx.float32)]).astype(mx.float32))


def make_async_grpo_loss_fn(args, *, sampler_head, scorer=None, differentiated=True, ga_token_mean=True):
    """AsyncGRPO's per-micro-batch token-mean loss, weighed by its trained tokens (CUDA Unsloth's default token mean over
    the accumulation window) or, without ga_token_mean, equally (TRL's before 1.20); one with none weighs nothing. Score
    centering, filtered sampling and entropy need the full logits, so CCE scores only the plain clipped objective."""
    scorer = None if sampler_head else scorer
    centering, replays = args.num_sampler_logprobs if args.score_centering else 0, _filtered(grpo_sampling(args))
    entropy = False if scorer is None else None
    logps = grpo_logps(args.temperature, scorer, differentiated=differentiated, entropy=entropy)
    low, high = args.vllm_importance_sampling_clip_min, args.vllm_importance_sampling_clip_max
    bounds = dict(low=low, high=high, epsilon_low=args.epsilon, epsilon_high=args.epsilon_high)
    names = (*ASYNC_GRPO_METRICS, *(("sampling/sampler_mass",) if centering else ()),
             *(("entropy",) if entropy is not None else ()))

    def loss_fn(
        model, batch, lengths, normalizers, advantages, kept, old=None, ref=None, cce_indices=None, weights=None,
        prefix=None, sampling=None, head=None,
    ):
        new = logps(model, batch, lengths, cce_indices, prefix, **({} if head is None else {"head": head[0]}))
        train_head = entropies = None
        if head is not None:
            new, train_head = new
        if entropy is not None:
            new, entropies = new
        if replays:
            new, train_head, old, head = replay_candidates(new, train_head, old, head)
        if not centering:
            head = None
        elif head[0].shape[-1] > centering + 1:  # TRL centers on the sampler's num_sampler_logprobs best, and the sampled token
            top = mx.array([*range(centering), -1])
            head, train_head = (head[0][..., top], head[1][..., top]), train_head[..., top]
        mask = _response_mask(_preference_ids(batch)[:, 1:], lengths) * kept[:, None].astype(mx.float32)
        per_token, log_ratio, mass = async_grpo_terms(
            new, old, advantages, mask, head=head, train_head=train_head, **bounds,
        )
        tokens = mask.sum()
        loss = (per_token * mask).sum() / mx.maximum(tokens, mx.array(1.0))
        stats = async_grpo_stats(
            log_ratio, advantages, mask, args.epsilon, args.epsilon_high, low, high, mass, entropies,
        )
        return loss, (tokens if ga_token_mean else tokens > 0).astype(mx.int32), stats

    loss_fn._unsloth_supervised_tokens = lambda batch_data: _supervised_tokens((None, batch_data[1] * batch_data[4][:, None]))  # kept rows'  # noqa: E501
    loss_fn._unsloth_preference_metrics = names
    loss_fn._unsloth_preference_stats_width = len(names) + 1
    kinds = [_extremum(name) for name in names] + [None]
    is_max, is_min = mx.array([kind == "max" for kind in kinds]), mx.array([kind == "min" for kind in kinds])
    loss_fn._unsloth_preference_combine = lambda total, stats: mx.where(
        is_max, mx.maximum(total, stats), mx.where(is_min, mx.minimum(total, stats), total + stats),
    )
    loss_fn._unsloth_preference_report = lambda summed: {  # TRL logs no window without a trained token
        name: summed[index] if kinds[index] else summed[index] / summed[len(names)]
        for index, name in enumerate(names) if summed[len(names)]
    }
    loss_fn._unsloth_skipped_weight = 0
    loss_fn._unsloth_cce_compaction = bool(getattr(scorer, "compaction", False))
    loss_fn._unsloth_grpo_scorer = scorer
    if scorer is not None:
        loss_fn._unsloth_cce_backend = "runtime-cce"
    return loss_fn


class MLXAsyncGRPOTrainer(MLXGRPOTrainer):
    """MLX trainer matching TRL's AsyncGRPOTrainer for reward functions; tools and environments are refused, as are
    image prompts and evaluation, which TRL's AsyncGRPO does not have."""

    config_class = MLXAsyncGRPOConfig
    checkpoint_objective = "async_grpo"

    def __init__(self, *args, tools=None, environment_factory=None, unsloth_ga_token_mean=True, **kwargs):
        if tools or environment_factory is not None:
            raise ValueError(
                "Unsloth MLX AsyncGRPO: tool calling and environment_factory rollouts are not supported on MLX; "
                "rewards come from reward_funcs."
            )
        refuse_grpo_options("AsyncGRPO", kwargs, ASYNC_GRPO_CUDA_LOSS_OPTIONS)
        kwargs = {name: value for name, value in kwargs.items() if name not in ASYNC_GRPO_CUDA_LOSS_OPTIONS}
        super().__init__(*args, **kwargs)
        self._grpo_vllm = False  # vLLM's top_k keeps ties, so its head may miss candidates; TRL samples from its own server
        self._ga_token_mean = bool(unsloth_ga_token_mean)
        if self.eval_dataset is not None:
            raise ValueError("Unsloth MLX AsyncGRPO: TRL's AsyncGRPOTrainer does not evaluate; pass no eval_dataset.")
        if getattr(self, "distributed_world_size", 1) > 1:
            raise ValueError("Unsloth MLX AsyncGRPO: training runs in one process.")
        data = self.train_dataset
        rows = (data[index] for index in range(len(data) if hasattr(data, "__len__") else 0))
        if any({"image", "images"} & set(row) or _grpo_prompt_has_parts(row, _MEDIA_PART_TYPES) for row in rows):
            raise ValueError("Unsloth MLX AsyncGRPO: prompts are text only, vision-language models included, as in TRL.")

    def _uses_reference(self, args):
        return False

    def _grpo_reward_weights(self, args):
        return None

    def _grpo_plan_options(self, args):
        centering = args.num_sampler_logprobs if args.score_centering else 0
        return {
            **super()._grpo_plan_options(args),
            "num_iterations": 1, "shuffle": False, "stream": True,
            "mask_truncated_completions": False, "first_pass_old_logps": False,
            "plan_class": partial(AsyncGRPOBatchPlan, max_dropped_groups=len(self.train_dataset), centering=centering),
        }

    def _grpo_loss_plan_options(self, args):
        sampling, centering = grpo_sampling(args), args.num_sampler_logprobs if args.score_centering else 0
        return dict(
            # The recorded head holds every candidate only if ties at the cutoff leave the draw at most top_k tokens.
            sampler_head=max(centering, sampling.top_k or 0), sampling=replace(sampling, strict_top_k=True),
            score_temperature=args.temperature, rollout_logprobs_as_old=True, skip_zero_advantage=True,
        )

    def _grpo_loss_fns(self, model, args, plan):
        if not plan.rollout_old:
            raise ValueError("Unsloth MLX AsyncGRPO: the sampler's log-probs are pi_old, and these rollouts have none.")
        scorer = None
        if args.use_cce and not plan.sampler_head:
            scorer = _make_preference_cce_scorer(model, temperature=args.temperature)
        options = dict(sampler_head=plan.sampler_head, scorer=scorer, ga_token_mean=self._ga_token_mean)
        loss_fn = make_async_grpo_loss_fn(args, **options)
        eval_fn = make_async_grpo_loss_fn(args, **options, differentiated=False)
        mode = "score centering" if args.score_centering else "clipped"
        return loss_fn, eval_fn, f"AsyncGRPO loss ({mode}, num_generations={args.num_generations})"
