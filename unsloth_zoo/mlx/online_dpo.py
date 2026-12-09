"""MLX Online DPO: TRL's OnlineDPOTrainer on the GRPO rollout, reward and reference machinery; each prompt's two
completions sit next to each other in one micro-batch, and their signs mark which one the reward or judge chose."""

from dataclasses import dataclass, field
from functools import partial
import json
import warnings

import mlx.core as mx
import numpy as np

from .grpo import (
    GRPOBatchPlan, _is_conversational_prompt, create_grpo_eval_plan, grpo_logps, grpo_sampling,
)
from .preference import (
    _log_sigmoid, _make_preference_cce_scorer, _preference_ids, _response_mask, _supervised_tokens,
)
from .trainer import MLXGRPOTrainer, MLXTrainingConfig

ONLINE_DPO_LOSS_TYPES = ("sigmoid", "ipo")
ONLINE_DPO_METRICS = (
    "rewards/chosen", "rewards/rejected", "rewards/margins", "rewards/accuracies",
    "logps/chosen", "logps/rejected", "objective/kl", "objective/entropy", "objective/non_score_reward",
)
# TRL renders conversations for a judge with this instead of the model's chat template.
SIMPLE_CHAT_TEMPLATE = (
    "{% for message in messages %}{{message['role'].capitalize() + ': ' + message['content'] + '\n\n'}}{% endfor %}"
    "{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"
)


@dataclass(init=False)
class MLXOnlineDPOConfig(MLXTrainingConfig):
    """TRL's OnlineDPOConfig; per_device_train_batch_size counts prompts, each sampled twice. Prompts are sampled one
    optimizer step at a time, so an epoch's last partial step is dropped, as for GRPO."""

    trains_grpo_loss = False
    reward_model_path: str | None = field(default=None, kw_only=True)
    max_new_tokens: int = field(default=64, kw_only=True)
    max_length: int = field(default=512, kw_only=True)
    temperature: float = field(default=0.9, kw_only=True)
    top_p: float = field(default=1.0, kw_only=True)
    top_k: int | None = field(default=0, kw_only=True)
    min_p: float | None = field(default=None, kw_only=True)
    repetition_penalty: float = field(default=1.0, kw_only=True)
    generation_kwargs: dict | None = field(default=None, kw_only=True)
    missing_eos_penalty: float | None = field(default=None, kw_only=True)
    beta: list[float] = field(default_factory=lambda: [0.1], kw_only=True)
    loss_type: str = "sigmoid"
    disable_dropout: bool = field(default=True, kw_only=True)
    use_vllm: bool = field(default=False, kw_only=True)
    reward_weights: list[float] | None = field(default=None, kw_only=True)
    model_init_kwargs: dict | str | None = field(default=None, kw_only=True)
    trust_remote_code: bool = field(default=False, kw_only=True)
    vllm_sampling_params: object = field(default=None, kw_only=True)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.model_init_kwargs, str) and self.model_init_kwargs.startswith("{"):
            self.model_init_kwargs = json.loads(self.model_init_kwargs)
        if isinstance(self.beta, (list, tuple)):
            if len(self.beta) != 1:
                raise ValueError(
                    "Unsloth MLX Online DPO: a per-epoch beta list is not supported; pass one beta."
                )
            self.beta = self.beta[0]
        self.beta = float(self.beta)
        if self.loss_type not in ONLINE_DPO_LOSS_TYPES:
            raise ValueError(
                f"Unsloth MLX Online DPO: loss_type must be one of {', '.join(ONLINE_DPO_LOSS_TYPES)}, "
                f"got {self.loss_type!r}."
            )
        if not 0 < self.temperature < 10:
            raise ValueError(f"Unsloth MLX Online DPO: temperature={self.temperature} must lie between 0 and 10.")
        # What the GRPO trainer reads outside the plan options below.
        self.sync_ref_model = False
        self.log_completions = False
        self.num_completions_to_print = None
        grpo_sampling(self)

    @property
    def max_completion_length(self):  # GRPO's name, read live so a later max_new_tokens edit reaches the rollout
        return self.max_new_tokens


class OnlineDPOBatchPlan(GRPOBatchPlan):
    """Rows stay in generation order, so a prompt's two completions share a micro-batch; +1 marks the chosen one."""

    reward_excluded_columns = ("prompt", "completion_ids")  # TRL hands Online DPO rewards a reference completion
    vllm_appends_eos = True  # TRL's Online DPO gives every vLLM reply shorter than max_tokens an unscored EOS

    def __init__(self, *args, missing_eos_penalty=None, judged=False, max_length=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.missing_eos_penalty = missing_eos_penalty
        self.judged = judged
        self.max_length = max_length

    def _shuffled(self, visit, rows):
        return np.arange(rows)

    def _scored_sequences(self, sequences, prompt_lengths, media):
        """TRL's cut: each row keeps its last max_length - (micro-batch's longest completion) prompt tokens; images whole."""
        if self.max_length is None or media is not None:
            return sequences, prompt_lengths
        sequences, prompt_lengths = list(sequences), np.array(prompt_lengths)
        for start in range(0, len(sequences), self.batch_size):
            rows = range(start, min(start + self.batch_size, len(sequences)))
            room = max(self.max_length - max(len(sequences[row]) - prompt_lengths[row] for row in rows), 1)
            for row in rows:
                cut = max(int(prompt_lengths[row]) - room, 0)
                sequences[row], prompt_lengths[row] = sequences[row][cut:], prompt_lengths[row] - cut
        return sequences, prompt_lengths

    def _scored_prompt_length(self, prompt):
        length = len(self._prompt_ids[prompt])
        return length if self.max_length is None else min(length, max(self.max_length - self._max_tokens[prompt], 1))

    def _warn_truncation(self, rate):
        pass  # GRPO's only, as in CUDA Unsloth

    def _advantages(self, rewards, truncated):
        rewards = np.nansum(rewards * np.asarray(self._reward_weights, dtype=np.float32)[None, :], axis=1)
        if self.missing_eos_penalty is not None:
            rewards = rewards - np.float32(self.missing_eos_penalty) * truncated
        first, second = rewards[0::2], rewards[1::2]
        signs = np.where(first >= second, 1.0, -1.0).astype(np.float32)
        margin = np.where(first >= second, first - second, second - first)
        stats = {"val/contain_eos_token": float(1 - truncated.mean())}
        if not self.judged:  # a judge's 1/0 picks are not scores
            stats.update({"objective/scores": float(rewards.mean()), "objective/scores_margin": float(margin.mean())})
        return np.stack([signs, -signs], axis=1).reshape(-1), stats


def judge_reward(judge):
    """A pairwise judge as a reward function over consecutive completion pairs: 1 for its pick, 0 for the other."""
    import jinja2

    template = jinja2.Environment().from_string(SIMPLE_CHAT_TEMPLATE)

    def text(content):  # a vision prompt's messages hold image and text parts
        if isinstance(content, str):
            return content
        return "".join(part.get("text", "") for part in content if part.get("type") == "text")

    def render(messages):
        if not _is_conversational_prompt(messages):
            return messages
        return template.render(messages=[{**message, "content": text(message["content"])} for message in messages])

    def reward(prompts, completions, **_):
        texts = [render(completion) for completion in completions]
        ranks = judge.judge([render(prompt) for prompt in prompts[0::2]], list(zip(texts[0::2], texts[1::2])))
        return [float(value) for rank in ranks for value in ((1, 0) if rank == 0 else (0, 1))]

    reward.__name__ = type(judge).__name__
    return reward


def _pairs(values, signs):
    """Each pair's (chosen, rejected) values."""
    return (values * (signs > 0)).reshape(-1, 2).sum(-1), (values * (signs < 0)).reshape(-1, 2).sum(-1)


def make_online_dpo_loss_fn(beta, loss_type, *, scorer=None, differentiated=True):
    """TRL's Online DPO loss over a micro-batch of completion pairs, scored on raw logits; the mean over pairs."""
    logps = grpo_logps(1.0, scorer, differentiated=differentiated)

    def loss_fn(
        model, batch, lengths, normalizers, advantages, kept, old=None, ref=None, cce_indices=None, weights=None,
        prefix=None,
    ):
        mask = _response_mask(_preference_ids(batch)[:, 1:], lengths)
        sequence = (logps(model, batch, lengths, cce_indices, prefix) * mask).sum(-1)
        reference = (ref * mask).sum(-1)
        chosen, rejected = _pairs(sequence, advantages)
        ref_chosen, ref_rejected = _pairs(reference, advantages)
        logits = (chosen - rejected) - (ref_chosen - ref_rejected)
        if loss_type == "sigmoid":
            losses = -_log_sigmoid(beta * logits)
        else:
            losses = (logits - 1 / (2 * beta)) ** 2
        chosen_reward = beta * mx.stop_gradient(chosen - ref_chosen)
        rejected_reward = beta * mx.stop_gradient(rejected - ref_rejected)
        kl = mx.stop_gradient(sequence - reference)
        stats = mx.stack([
            chosen_reward.mean(), rejected_reward.mean(), (chosen_reward - rejected_reward).mean(),
            (chosen_reward > rejected_reward).astype(mx.float32).mean(),
            mx.stop_gradient(chosen).mean(), mx.stop_gradient(rejected).mean(), kl.mean(),
            -mx.stop_gradient(sequence).mean(), -beta * kl.mean(), mx.array(1.0),
        ]).astype(mx.float32)
        # An evaluation weighs each batch by its pairs; training averages micro-steps alike.
        weight = losses.shape[0] if not differentiated else 1
        return losses.mean(), mx.array(weight, dtype=mx.int32), stats

    def report(summed):
        count = summed[len(ONLINE_DPO_METRICS)]
        return {**{name: summed[i] / count for i, name in enumerate(ONLINE_DPO_METRICS)}, "beta": beta}

    loss_fn._unsloth_supervised_tokens = _supervised_tokens
    loss_fn._unsloth_preference_metrics = ONLINE_DPO_METRICS
    loss_fn._unsloth_preference_stats_width = len(ONLINE_DPO_METRICS) + 1
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_cce_compaction = bool(getattr(scorer, "compaction", False))
    loss_fn._unsloth_grpo_scorer = scorer
    if scorer is not None:
        loss_fn._unsloth_cce_backend = "runtime-cce"
    return loss_fn


class MLXOnlineDPOTrainer(MLXGRPOTrainer):
    """MLX Online DPO trainer matching TRL's OnlineDPOTrainer: two samples per prompt from the current policy, ranked by
    reward_funcs (functions, reward models or reward_model_path) or a pairwise judge; the reference is ref_model, the
    adapters-disabled model or the starting weights."""

    config_class = MLXOnlineDPOConfig
    checkpoint_objective = "online_dpo"

    def __init__(
        self, *args, ref_model=None, reward_funcs=None, judge=None, reward_processing_classes=None,
        reward_model=None, reward_processing_class=None, **kwargs,
    ):
        self.ref_model = ref_model
        self.judge = judge
        if reward_funcs is None:
            reward_funcs = reward_model
        if reward_processing_classes is None:
            reward_processing_classes = reward_processing_class
        if judge is not None:
            if reward_funcs is not None:
                warnings.warn("Unsloth MLX Online DPO: both a judge and reward functions were given; using the judge.")
            reward_funcs, reward_processing_classes = [judge_reward(judge)], None
        if reward_funcs is None:
            config = kwargs.get("args") or next((a for a in args if isinstance(a, MLXOnlineDPOConfig)), None)
            path = getattr(config, "reward_model_path", None)
            if path is None:
                raise ValueError("Unsloth MLX Online DPO: pass reward_funcs, a judge or reward_model_path.")
            reward_funcs = path
        super().__init__(
            *args, reward_funcs=reward_funcs, reward_processing_classes=reward_processing_classes, **kwargs,
        )

    def _uses_reference(self, args):
        return True

    def _derived_metrics(self, logs):
        # TRL's rlhf_reward is the per-row mean of score plus non-score reward, so the sum of their means.
        if "objective/scores" in logs and "objective/non_score_reward" in logs:
            return {"objective/rlhf_reward": logs["objective/scores"] + logs["objective/non_score_reward"]}
        return {}

    def _grpo_reward_weights(self, args):
        return None if self.judge is not None else args.reward_weights  # a judge ignores them, as in TRL

    def _check_grpo_eval_batch(self, args):
        pass  # each prompt brings both of its completions

    def _grpo_loss_fns(self, model, args, plan):
        scorer = _make_preference_cce_scorer(model, temperature=1.0) if args.use_cce else None
        loss_fn = make_online_dpo_loss_fn(args.beta, args.loss_type, scorer=scorer)
        eval_loss = make_online_dpo_loss_fn(args.beta, args.loss_type, scorer=scorer, differentiated=False)
        return loss_fn, eval_loss, f"Online DPO loss (beta={args.beta}, loss_type={args.loss_type})"

    def _plan_class(self, args):
        return partial(
            OnlineDPOBatchPlan, missing_eos_penalty=None if self.judge is not None else args.missing_eos_penalty,
            judged=self.judge is not None, max_length=args.max_length,
        )

    def _grpo_plan_options(self, args):
        return dict(
            num_generations=2, batch_size=2 * args.per_device_train_batch_size,
            steps_per_generation=args.gradient_accumulation_steps, num_iterations=1,
            grad_accum=args.gradient_accumulation_steps, **self._grpo_sampling_options(args), score_temperature=1.0,
            max_seq_length=args.max_seq_length, with_reference=True, seed=args.seed,
            plan_class=self._plan_class(args), **self._grpo_vision_options(),
        )

    def _create_grpo_eval_plan(self, dataset, batch_size, train_plan):
        args = self.args
        return create_grpo_eval_plan(
            dataset, self.tokenizer, num_generations=2, batch_size=2 * batch_size, **self._grpo_sampling_options(args),
            score_temperature=1.0, max_seq_length=args.max_seq_length, with_reference=True, seed=args.seed,
            plan_class=self._plan_class(args), **self._grpo_vision_options(),
        )
