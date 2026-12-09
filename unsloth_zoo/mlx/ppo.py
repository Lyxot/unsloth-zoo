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

"""TRL's PPOTrainer on MLX: reward-model scores with a KL penalty, GAE over a value model, clipped objectives."""

import contextlib
import math
import random
import time
import types
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from .reward import (
    MLXRewardModel, _absolute_base, _apply_peft_config, _hf_tokenizer, _replacing_saved_model, _save_language_model, build_optimizer,
    report_scalars,
)
from .trainer import (
    MLXDecisionTrainer,
    MLXTrainer,
    MLXTrainingConfig,
    _MLXCallbackHandler,
    _MLXTrainerControl,
    _MLXTrainerState,
    _no_decay_names,
    _prune_stale_checkpoints,
    _resolve_interval_steps,
    _training_patches_paused,
)

__all__ = ["MLXPPOConfig", "MLXPPOTrainer", "gae_advantages", "masked_whiten", "ppo_losses"]

INVALID_LOGPROB = 1.0


@dataclass(init=False)
class MLXPPOConfig(MLXTrainingConfig):
    """TRL PPOConfig's fields; without ``total_episodes`` or ``num_train_epochs``, ``max_steps`` counts updates."""

    num_ppo_epochs: int = field(default=4, kw_only=True)
    whiten_rewards: bool = field(default=False, kw_only=True)
    kl_coef: float = field(default=0.05, kw_only=True)
    kl_estimator: str = field(default="k1", kw_only=True)
    cliprange: float = field(default=0.2, kw_only=True)
    vf_coef: float = field(default=0.1, kw_only=True)
    cliprange_value: float = field(default=0.2, kw_only=True)
    gamma: float = field(default=1.0, kw_only=True)
    lam: float = field(default=0.95, kw_only=True)
    response_length: int = field(default=53, kw_only=True)
    stop_token: str | None = field(default=None, kw_only=True)
    stop_token_id: int | None = field(default=None, kw_only=True)
    temperature: float = field(default=0.7, kw_only=True)
    missing_eos_penalty: float | None = field(default=None, kw_only=True)
    total_episodes: int | None = field(default=None, kw_only=True)
    num_mini_batches: int = field(default=1, kw_only=True)
    local_rollout_forward_batch_size: int = field(default=64, kw_only=True)
    num_sample_generations: int = field(default=10, kw_only=True)
    per_device_eval_batch_size: int | None = field(default=8, kw_only=True)
    model_adapter_name: str | None = field(default=None, kw_only=True)
    ref_adapter_name: str | None = field(default=None, kw_only=True)
    dataset_num_proc: int | None = field(default=None, kw_only=True)
    sft_model_path: str | None = field(default=None, kw_only=True)
    reward_model_path: str | None = field(default=None, kw_only=True)
    exp_name: str | None = field(default=None, kw_only=True)


def masked_mean(values, mask, axis=None):
    return (values * mask).sum(axis=axis) / mask.sum(axis=axis)


def masked_whiten(values, mask, shift_mean=True):
    """TRL's whitening: unbiased masked variance, mean added back when ``shift_mean`` is False."""
    mean = masked_mean(values, mask)
    variance = masked_mean((values - mean) ** 2, mask)
    count = mask.sum()
    if count.item() <= 1:
        raise ValueError(
            "Unsloth MLX PPO: whitening needs more than one token; raise per_device_train_batch_size or "
            "gradient_accumulation_steps."
        )
    variance = variance * count / (count - 1)
    whitened = (values - mean) * mx.rsqrt(variance + 1e-8)
    return whitened if shift_mean else whitened + mean


def gae_advantages(rewards, values, gamma, lam):
    """Generalized advantage estimates [rows, steps] from per-token rewards and values, as TRL computes them."""
    last = mx.zeros((rewards.shape[0],), mx.float32)
    reversed_steps = []
    for t in reversed(range(rewards.shape[1])):
        following = values[:, t + 1] if t < rewards.shape[1] - 1 else 0.0
        delta = rewards[:, t] + gamma * following - values[:, t]
        last = delta + gamma * lam * last
        reversed_steps.append(last)
    return mx.stack(reversed_steps[::-1], axis=1)


def ppo_losses(new_logprobs, old_logprobs, advantages, vpred, old_values, returns, mask, value_mask, args):
    """Clipped policy loss and clipped value loss with their statistics; masks are True on tokens that count."""
    mask, value_mask = mask.astype(mx.float32), value_mask.astype(mx.float32)
    vclipped = mx.clip(vpred, old_values - args.cliprange_value, old_values + args.cliprange_value)
    vf_losses1, vf_losses2 = (vpred - returns) ** 2, (vclipped - returns) ** 2
    vf_loss = 0.5 * masked_mean(mx.maximum(vf_losses1, vf_losses2), value_mask)
    difference = new_logprobs - old_logprobs
    ratio = mx.exp(difference)
    pg_losses1 = -advantages * ratio
    pg_losses2 = -advantages * mx.clip(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
    pg_loss = masked_mean(mx.maximum(pg_losses1, pg_losses2), mask)
    stats = {
        "pg_loss": pg_loss,
        "vf_loss": vf_loss,
        "vf_clipfrac": masked_mean((vf_losses2 > vf_losses1).astype(mx.float32), value_mask),
        "pg_clipfrac": masked_mean((pg_losses2 > pg_losses1).astype(mx.float32), mask),
        "approxkl": 0.5 * (difference ** 2).mean(),
        "ratio": ratio.mean(),
    }
    return pg_loss + args.vf_coef * vf_loss, stats


class _PolicyAndValue(nn.Module):
    def __init__(self, policy, value_model):
        super().__init__()
        self.policy = policy
        self.value_model = value_model


def _response_positions(prompt_lengths, response_width):
    starts = mx.array(prompt_lengths, dtype=mx.int32)[:, None] - 1
    return starts + mx.arange(response_width, dtype=mx.int32)[None, :]


def _response_logprobs(policy, ids, positions, responses, temperature, with_entropy=False):
    from .utils import _model_logits

    logits = _model_logits(policy(ids))
    logits = logits[mx.arange(ids.shape[0])[:, None], positions].astype(mx.float32) / (temperature + 1e-7)
    logprobs = nn.log_softmax(logits, axis=-1)
    taken = mx.take_along_axis(logprobs, responses[..., None], axis=-1)[..., 0]
    if not with_entropy:
        return taken, None
    entropy = mx.logsumexp(logits, axis=-1) - (mx.softmax(logits, axis=-1) * logits).sum(-1)
    return taken, entropy


def _token_values(value_model, ids, positions):
    scores = value_model.token_scores(ids)[..., 0]
    return scores[mx.arange(ids.shape[0])[:, None], positions]


def _first_true(mask):
    width = mask.shape[1]
    positions = mx.arange(width, dtype=mx.int32)[None, :]
    return mx.where(mask, positions, width).min(axis=1)


def _as_reward_model(model, what):
    if isinstance(model, MLXRewardModel):
        return model
    raise TypeError(
        f"Unsloth MLX PPO: {what} must be an MLXRewardModel (RewardTrainer's model, or load_reward_model's), "
        f"not {type(model).__name__}."
    )


class MLXPPOTrainer:
    """TRL's PPOTrainer on MLX, with its arguments: the policy `model` (LoRA or full), an optional `ref_model`
    (adapters-off policy, else the starting weights, when None), a frozen `reward_model` and a trained `value_model`,
    both `MLXRewardModel`s (`load_reward_model` reads a saved one), and prompts in `train_dataset`
    as ``input_ids`` (or a ``prompt`` text or message list, rendered with the generation prompt).

    Each update samples ``per_device_train_batch_size * gradient_accumulation_steps`` responses, then trains
    ``num_ppo_epochs`` passes over them in ``num_mini_batches`` mini-batches, stepping every
    ``gradient_accumulation_steps`` micro-batches as TRL does. Rows are right-padded, so
    each row's response starts after its own prompt; scoring indices, masks and the reward position follow TRL.
    """

    def __init__(
        self,
        args,
        processing_class,
        model,
        ref_model,
        reward_model,
        train_dataset,
        value_model=None,
        data_collator=None,
        eval_dataset=None,
        optimizers=(None, None),
        callbacks=None,
        peft_config=None,
    ):
        if train_dataset is None:
            raise ValueError("Unsloth MLX PPO: `train_dataset` is required.")
        if ref_model is not None and ref_model is model:
            raise ValueError(
                "Unsloth MLX PPO: `model` and `ref_model` cannot be the same object; pass None to score against "
                "the adapters-off policy or its starting weights."
            )
        if value_model is None:
            raise ValueError("Unsloth MLX PPO: `value_model` is required, as in TRL; an MLXRewardModel is one.")
        if tuple(optimizers or (None, None)) != (None, None):
            raise NotImplementedError("Unsloth MLX PPO: torch optimizers cannot step MLX parameters; choose one with args.optim.")
        args = args if args is not None else MLXPPOConfig()
        if args.kl_estimator not in ("k1", "k3"):
            raise ValueError("Unsloth MLX PPO: kl_estimator must be 'k1' or 'k3'.")
        self.args = args
        self.processing_class = processing_class
        tokenizer = _hf_tokenizer(processing_class)
        self.tokenizer = tokenizer
        if args.stop_token and args.stop_token_id is not None:
            raise ValueError("Unsloth MLX PPO: you cannot set both `stop_token` and `stop_token_id`.")
        if args.stop_token not in (None, "eos"):
            raise ValueError(f"Unsloth MLX PPO: unknown stop_token {args.stop_token!r}; use 'eos' or None.")
        self.stop_token_id = tokenizer.eos_token_id if args.stop_token == "eos" else args.stop_token_id
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.eos_token_id = tokenizer.eos_token_id

        if peft_config is not None:
            model = _apply_peft_config(model, peft_config, merge_existing=True)
        self.policy = _absolute_base(model)
        # TRL's default collator only pads, which batching here does; another one's input_ids are the prompts.
        self.data_collator = None if type(data_collator).__name__ in ("NoneType", "DataCollatorWithPadding") else data_collator
        self.reward_model = _as_reward_model(reward_model, "reward_model")
        self.value_model = value_model if isinstance(value_model, MLXRewardModel) else MLXRewardModel(
            value_model, seed=args.seed)
        if self.value_model is self.reward_model or self.value_model.model is self.reward_model.model:
            raise ValueError(
                "Unsloth MLX PPO: value_model and reward_model share a model; training the value model would change "
                "the rewards. Load the reward model a second time for the value model."
            )
        if self.reward_model.model is model or self.value_model.model is model:
            raise ValueError("Unsloth MLX PPO: the policy cannot also be the reward or value model.")
        self.reward_model.eval()

        from .preference import build_reference_policy

        self.reference, _ = build_reference_policy(
            model, reference_free=False, resume_provenance=None, ref_model=ref_model,
            ref_adapter_name=args.ref_adapter_name, model_adapter_name=args.model_adapter_name,
            objective_name="PPO",
        )
        rows = list(train_dataset)
        self.train_dataset = [self._prompt_ids(row) for row in rows] if self.data_collator is None else rows
        self.eval_dataset = eval_dataset

        args.local_batch_size = args.per_device_train_batch_size * max(1, args.gradient_accumulation_steps)
        if args.local_batch_size % args.num_mini_batches:
            raise ValueError("Unsloth MLX PPO: `local_batch_size` must be a multiple of `num_mini_batches`.")
        args.local_mini_batch_size = args.local_batch_size // args.num_mini_batches
        args.batch_size, args.mini_batch_size, args.world_size = args.local_batch_size, args.local_mini_batch_size, 1
        if args.whiten_rewards and args.local_mini_batch_size < 8:
            raise ValueError(
                f"Unsloth MLX PPO: per-rank minibatch size {args.local_mini_batch_size} is insufficient for whitening."
            )
        if len(self.train_dataset) < args.local_batch_size:
            raise ValueError(
                f"Unsloth MLX PPO: {len(self.train_dataset)} prompts cannot fill one batch of {args.local_batch_size}."
            )
        if args.total_episodes is None:
            if (args.num_train_epochs or 0) > 0:
                args.total_episodes = int(args.num_train_epochs * len(self.train_dataset))
            else:
                args.total_episodes = max(1, args.max_steps) * args.batch_size
        args.num_total_batches = math.ceil(args.total_episodes / args.batch_size)

        self.model = _PolicyAndValue(model, self.value_model)
        self.state = _MLXTrainerState()
        self.control = _MLXTrainerControl()
        self.callback_handler = _MLXCallbackHandler(callbacks or [], self.model, processing_class, None, None)
        self._report_to = (None, None)

    _ensure_callback_args_compat = MLXTrainer._ensure_callback_args_compat
    _sync_synthesized_arg = MLXTrainer._sync_synthesized_arg
    _strategy = MLXDecisionTrainer._strategy

    def _default_callback_eval_strategy(self):
        return "no"

    def _prompt_ids(self, row):
        if "input_ids" in row:
            # TRL masks PAD anywhere in tokenized prompts; ones tokenized below keep EOS delimiters when PAD is EOS.
            return [int(token) for token in row["input_ids"] if int(token) != self.pad_token_id]
        prompt = row.get("prompt")
        if prompt is None:
            raise ValueError("Unsloth MLX PPO: each row needs input_ids, or a prompt to tokenize.")
        if isinstance(prompt, list):
            prompt = self.tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
            return list(self.tokenizer(prompt, add_special_tokens=False)["input_ids"])
        return list(self.tokenizer(prompt)["input_ids"])

    def _event(self, name, **kwargs):
        self.control = self.callback_handler.call_event(name, self.args, self.state, self.control, **kwargs)

    def _log(self, logs):
        self.state.log_history.append({**logs, "step": self.state.global_step})
        self._event("on_log", logs=logs)
        report_scalars(self._report_to, logs, self.state.global_step)

    def _collate(self, rows):
        """Prompt ids of `rows`, through the data collator when one is set: its input_ids less PAD, which TRL masks."""
        if self.data_collator is None:
            return [row if isinstance(row, list) else self._prompt_ids(row) for row in rows]
        ids = self.data_collator([dict(row) for row in rows])["input_ids"]
        ids = np.asarray(ids.detach().cpu() if hasattr(ids, "detach") else ids)
        return [[int(token) for token in row if int(token) != self.pad_token_id] for row in ids]

    def _batches(self):
        args, epoch = self.args, 0
        while True:
            order = list(range(len(self.train_dataset)))
            random.Random(args.seed + epoch).shuffle(order)
            starts = range(0, len(order) - args.local_batch_size + 1, args.local_batch_size)
            for start in starts:
                rows = [self.train_dataset[i] for i in order[start:start + args.local_batch_size]]
                yield self._collate(rows), start == starts[0], start == starts[-1]
            epoch += 1

    def generate_completions(self, sampling=False):
        """TRL's sample table: near-greedy responses to `eval_dataset` prompts with their scores, printed and sent to
        W&B; `sampling` stops after the first batch."""
        args, table = self.args, {"query": [], "model response": [], "score": []}
        rows, size = list(self.eval_dataset or ()), args.per_device_eval_batch_size or args.per_device_train_batch_size
        was_training = self.policy.training
        for start in range(0, len(rows) - size + 1, size):
            prompts = self._collate(rows[start:start + size])
            self.policy.eval()
            try:
                responses = self._generate(prompts, 0, temperature=0.01)
            finally:
                self.policy.train(was_training)
            ids, responses, positions = self._pad(prompts, responses)
            processed, lengths = self._postprocess(responses)
            scores = self.reward_model(_scatter_rows(ids, positions + 1, processed), positions[:, 0] + 1 + lengths)[:, 0]
            table["query"] += self.tokenizer.batch_decode(prompts, skip_special_tokens=True)
            table["model response"] += self.tokenizer.batch_decode(np.array(processed).tolist())
            table["score"] += np.array(scores.astype(mx.float32)).tolist()
            if sampling:
                # accelerate leaves TRL's eval dataloader active after this break, until the next training pass.
                self._eval_loader_ended = len(rows) < 2 * size
                break
        for query, response, score in list(zip(*table.values()))[:5]:
            print(f"{score:+.4f} | {query!r} -> {response!r}")
        wandb_run = self._report_to[0]
        if wandb_run is not None and table["query"]:
            with contextlib.suppress(Exception):
                import wandb

                wandb_run.log({"completions": wandb.Table(columns=list(table), data=list(zip(*table.values())))})
        return table

    def _generate(self, prompts, update, temperature=None):
        from .generate import GenerationDefaults, GenerationRequest, SamplingParams, generate_batch

        args = self.args
        # No stop token: TRL clears the model's EOS, so responses run to response_length.
        stop = () if self.stop_token_id is None else (int(self.stop_token_id),)
        requests = [
            GenerationRequest(
                prompt_token_ids=prompt, max_tokens=args.response_length,
                sampling=SamplingParams(
                    temperature=(args.temperature if temperature is None else temperature) + 1e-7,
                    seed=args.seed * 100003 + update * 4099 + row,
                ),
            )
            for row, prompt in enumerate(prompts)
        ]
        width = max(1, min(len(prompts), args.local_rollout_forward_batch_size))
        defaults = GenerationDefaults(
            max_tokens=args.response_length, stop_token_ids=stop, token_ids_only=True,
            prefill_batch_size=width, completion_batch_size=width,
        )
        # Chunked as TRL's rollout: mlx-lm can merge finished prefills past completion_batch_size.
        with _training_patches_paused():
            results = [result for start in range(0, len(requests), width)
                       for result in generate_batch(self.policy, self.processing_class, requests[start:start + width], defaults=defaults)]
        responses = []
        for result in results:
            ids = [int(token) for token in result.token_ids]
            # The engine leaves the stopping id out of token_ids.
            if result.finish_reason == "stop" and stop:
                ids.append(stop[0])
            responses.append(ids[:args.response_length])
        return responses

    def _pad(self, prompts, responses):
        width = max(len(response) for response in responses)
        responses = [response + [self.pad_token_id] * (width - len(response)) for response in responses]
        rows = [prompt + response for prompt, response in zip(prompts, responses)]
        total = max(map(len, rows))
        ids = mx.array([row + [self.pad_token_id] * (total - len(row)) for row in rows], dtype=mx.int32)
        return ids, mx.array(responses, dtype=mx.int32), _response_positions([len(p) for p in prompts], width)

    def _postprocess(self, responses):
        processed = responses
        if self.stop_token_id is not None:
            after = mx.arange(responses.shape[1])[None, :] > _first_true(responses == self.stop_token_id)[:, None]
            processed = mx.where(after, self.pad_token_id, responses)
        return processed, _first_true(processed == self.pad_token_id) - 1

    def _rollout(self, prompts, update):
        args = self.args
        responses = self._generate(prompts, update)
        ids, responses, positions = self._pad(prompts, responses)
        rows = ids.shape[0]
        chunk = max(1, args.local_rollout_forward_batch_size)
        logprobs, ref_logprobs, values, scores = [], [], [], []
        processed, sequence_lengths = self._postprocess(responses)
        prompt_lengths = positions[:, 0] + 1
        processed_ids = mx.array(ids)
        response_slots = positions + 1
        processed_ids = _scatter_rows(processed_ids, response_slots, processed)
        for start in range(0, rows, chunk):
            part = slice(start, start + chunk)
            logprob, _ = _response_logprobs(self.policy, ids[part], positions[part], responses[part], args.temperature)
            with self.reference.activate(self.policy) as reference:
                ref_logprob, _ = _response_logprobs(reference, ids[part], positions[part], responses[part], args.temperature)
            value = _token_values(self.value_model, ids[part], positions[part])
            score = self.reward_model(processed_ids[part], prompt_lengths[part] + sequence_lengths[part])[:, 0]
            mx.eval(logprob, ref_logprob, value, score)
            logprobs.append(logprob)
            ref_logprobs.append(ref_logprob)
            values.append(value)
            scores.append(score)
        logprobs, ref_logprobs = mx.concatenate(logprobs), mx.concatenate(ref_logprobs)
        values, scores = mx.concatenate(values), mx.concatenate(scores)
        contain_eos = (processed == self.eos_token_id).any(axis=1)
        if args.missing_eos_penalty is not None:
            scores = mx.where(contain_eos, scores, scores - args.missing_eos_penalty)
        steps = mx.arange(responses.shape[1])[None, :]
        padding_mask = steps > sequence_lengths[:, None]
        padding_mask_p1 = steps > (sequence_lengths + 1)[:, None]
        logprobs = mx.where(padding_mask, INVALID_LOGPROB, logprobs)
        ref_logprobs = mx.where(padding_mask, INVALID_LOGPROB, ref_logprobs)
        values = mx.where(padding_mask_p1, 0.0, values)

        rewards, kl, non_score_reward = _ppo_rewards(
            logprobs, ref_logprobs, scores, sequence_lengths, args.kl_coef, args.kl_estimator,
        )
        if args.whiten_rewards:
            rewards = mx.where(padding_mask_p1, 0.0, masked_whiten(rewards, mx.logical_not(padding_mask_p1), shift_mean=False))
        advantages = gae_advantages(rewards, values, args.gamma, args.lam)
        returns = advantages + values
        advantages = mx.where(padding_mask, 0.0, masked_whiten(advantages, mx.logical_not(padding_mask)))
        mx.eval(advantages, returns, rewards)
        return types.SimpleNamespace(
            ids=ids, responses=responses, positions=positions, logprobs=logprobs, values=values,
            advantages=advantages, returns=returns, padding_mask=padding_mask, padding_mask_p1=padding_mask_p1,
            scores=scores, kl=kl, non_score_reward=non_score_reward,
        )

    def _loss(self, container, batch):
        args = self.args
        new_logprobs, entropy = _response_logprobs(
            container.policy, batch.ids, batch.positions, batch.responses, args.temperature, with_entropy=True,
        )
        new_logprobs = mx.where(batch.padding_mask, INVALID_LOGPROB, new_logprobs)
        vpred = mx.where(batch.padding_mask_p1, 0.0, _token_values(container.value_model, batch.ids, batch.positions))
        loss, stats = ppo_losses(
            new_logprobs, batch.logprobs, batch.advantages, vpred, batch.values, batch.returns,
            mx.logical_not(batch.padding_mask), mx.logical_not(batch.padding_mask_p1), args,
        )
        stats["entropy"] = entropy.mean()
        return loss, stats

    def _schedule(self):
        host = types.SimpleNamespace(args=self.args)
        host._resolve_warmup_steps = lambda total: MLXTrainer._resolve_warmup_steps(host, total)
        schedule = MLXTrainer._build_schedule(host, self.args.num_total_batches)
        return lambda update: float(MLXTrainer._schedule_value(schedule, update))

    def _optimizers(self):
        """[(names, optimizer)]: biases and norms train without weight decay, as transformers groups them."""
        no_decay = _no_decay_names(self.model)
        names = [name for name, _ in tree_flatten(self.model.trainable_parameters())]
        groups = [({n for n in names if n not in no_decay}, self.args.weight_decay), ({n for n in names if n in no_decay}, 0.0)]
        return [(group, build_optimizer(self.args, decay)) for group, decay in groups if group]

    def train(self):
        from .decision import _decoder_training
        from .preference import PreferenceRunContext

        contexts = [PreferenceRunContext(module) for module in (self.policy, self.value_model, self.reward_model)]
        reporters = types.SimpleNamespace(
            args=self.args, _last_eval_metrics=None, _report_to_handles=(None, None), _report_to_callbacks=(None, None),
            add_step_callback=id, add_eval_callback=id,
        )
        limits = types.SimpleNamespace(args=self.args, _bytes_to_gb=MLXTrainer._bytes_to_gb)
        follows_peak = getattr(self.args, "cache_limit_gb", None) is None and not getattr(self.args, "disable_memory_limits", False)
        prior = None
        try:
            MLXTrainer._configure_memory_limits(limits)
            if follows_peak:
                prior = mx.set_cache_limit(mx.get_peak_memory())
            MLXTrainer._setup_report_to_callbacks(reporters)
            self._report_to = reporters._report_to_handles
            with contextlib.ExitStack() as stack:
                for module in (self.policy, self.value_model.model):
                    stack.enter_context(_decoder_training(module, bool(getattr(self.args, "gradient_checkpointing", True))))
                return self._train()
        finally:
            self._report_to = (None, None)
            for handle, close in zip(reporters._report_to_handles, ("finish", "close")):
                if handle is not None:
                    with contextlib.suppress(Exception):
                        getattr(handle, close)()
            if prior is not None:
                mx.set_cache_limit(prior)
            MLXTrainer._restore_memory_limits(limits)
            for context in contexts:
                context.restore()

    def _train(self):
        args, state = self.args, _MLXTrainerState()
        self.state, self.control = state, _MLXTrainerControl()
        self._ensure_callback_args_compat()
        schedule, optimizers = self._schedule(), self._optimizers()
        step = nn.value_and_grad(self.model, self._loss)
        state.max_steps, state.num_train_epochs = args.num_total_batches, args.total_episodes / len(self.train_dataset)
        save_steps = _resolve_interval_steps(args.save_steps, args.num_total_batches)
        state.logging_steps = state.eval_steps = 1
        state.save_steps = save_steps or args.num_total_batches + 1
        save_on_steps = self._strategy("save_strategy", "steps" if save_steps else "no") == "steps"
        state.train_batch_size = args.per_device_train_batch_size
        mx.random.seed(args.seed)
        rng = np.random.default_rng(args.seed)
        batches, self._eval_loader_ended = self._batches(), None
        started, episode = time.time(), 0
        accumulation, micro_batches, accumulated = max(1, args.gradient_accumulation_steps), 0, None
        sample_every = max(1, args.num_total_batches // args.num_sample_generations) if args.num_sample_generations > 0 else 0
        follows_peak = getattr(args, "cache_limit_gb", None) is None and not getattr(args, "disable_memory_limits", False)
        state.episode = 0
        self._event("on_train_begin")
        for update in range(args.num_total_batches):
            episode += args.batch_size
            state.episode = episode
            self.model.eval()
            prompts, starts_pass, ends_pass = next(batches)
            if starts_pass:
                self._eval_loader_ended = None
            rollout = self._rollout(prompts, update)
            self.model.train()
            learning_rate = schedule(update)
            # TRL's slots: one per (epoch, mini-batch, accumulation index); those a mini-batch leaves empty count as 0.
            stats = {}
            for epoch in range(args.num_ppo_epochs):
                order = rng.permutation(args.local_batch_size)
                for mini_index, mini_start in enumerate(range(0, args.local_batch_size, args.local_mini_batch_size)):
                    mini = order[mini_start:mini_start + args.local_mini_batch_size]
                    for micro_index, micro_start in enumerate(range(0, len(mini), args.per_device_train_batch_size)):
                        index = mx.array(mini[micro_start:micro_start + args.per_device_train_batch_size])
                        batch = types.SimpleNamespace(**{
                            name: getattr(rollout, name)[index]
                            for name in ("ids", "responses", "positions", "logprobs", "values", "advantages",
                                         "returns", "padding_mask", "padding_mask_p1")
                        })
                        (_, stat), grads = step(self.model, batch)
                        accumulated = grads if accumulated is None else tree_map(mx.add, accumulated, grads)
                        mx.eval(accumulated, stat)
                        for name, value in stat.items():
                            if name not in stats:
                                stats[name] = np.zeros((args.num_ppo_epochs, args.num_mini_batches, accumulation))
                            stats[name][epoch, mini_index, micro_index] = value.item()
                        # As accelerate's accumulate under TRL: a step every gradient_accumulation_steps micro-batches,
                        # counted across mini-batches, and every micro-batch while the active dataloader has ended (the
                        # training one after a pass's last batch, or a one-batch eval one); gradients are summed /
                        # gradient_accumulation_steps.
                        ended = ends_pass if self._eval_loader_ended is None else self._eval_loader_ended
                        micro_batches = 0 if ended else micro_batches + 1
                        if micro_batches % accumulation:
                            continue
                        flat = tree_flatten(tree_map(lambda g: g / accumulation, accumulated))
                        for names, optimizer in optimizers:
                            optimizer.learning_rate = learning_rate
                            optimizer.update(self.model, tree_unflatten([(n, g) for n, g in flat if n in names]))
                        mx.eval(self.model.parameters(), [optimizer.state for _, optimizer in optimizers])
                        accumulated = None
            if follows_peak:
                mx.set_cache_limit(mx.get_peak_memory())
            state.global_step += 1
            state.epoch = episode / len(self.train_dataset)
            mean = lambda name: float(stats[name].mean())
            kl_sum = rollout.kl.sum(axis=1).mean().item()
            non_score = rollout.non_score_reward.sum(axis=1).mean().item()
            score = rollout.scores.mean().item()
            # TRL's objective/entropy sums the padded positions' INVALID_LOGPROB too.
            entropy = (-rollout.logprobs).sum(axis=1).mean().item()
            self._log({
                "eps": int(episode / max(time.time() - started, 1e-9)),
                "objective/kl": kl_sum,
                "objective/entropy": entropy,
                "objective/non_score_reward": non_score,
                "objective/rlhf_reward": non_score + score,
                "objective/scores": score,
                "policy/approxkl_avg": mean("approxkl"),
                "policy/clipfrac_avg": mean("pg_clipfrac"),
                "loss/policy_avg": mean("pg_loss"),
                "loss/value_avg": mean("vf_loss"),
                "val/clipfrac_avg": mean("vf_clipfrac"),
                "policy/entropy_avg": mean("entropy"),
                "val/ratio": mean("ratio"),
                "val/ratio_var": float(stats["ratio"].var(ddof=1)) if stats["ratio"].size > 1 else 0.0,
                "val/num_eos_tokens": int((rollout.responses == self.eos_token_id).sum().item()),
                "lr": float(learning_rate),
                "episode": episode,
                "epoch": state.epoch,
            })
            self._event("on_step_end")
            if sample_every and update % sample_every == 0:
                self.generate_completions(sampling=True)
            at_interval = save_steps and state.global_step % save_steps == 0 or state.global_step >= args.num_total_batches
            if save_on_steps and at_interval or self.control.should_save:
                self._save_checkpoint()
            self.control.should_save = False
            if self.control.should_training_stop:
                break
        self._event("on_train_end")
        if self.control.should_save:
            self._save_checkpoint()
        return state

    def _save_checkpoint(self):
        self.save_model(str(Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"))
        _prune_stale_checkpoints(self.args.output_dir, getattr(self.args, "save_total_limit", None))
        self._event("on_save")

    def save_model(self, output_dir=None):
        """The policy alone, as TRL saves it: its LoRA adapters, or its weights when it has none."""
        with _replacing_saved_model(output_dir or self.args.output_dir, self.policy) as scratch:
            _save_language_model(self.policy, scratch, self.processing_class)


def _scatter_rows(ids, positions, values):
    ids = np.array(ids)
    rows = np.arange(ids.shape[0])[:, None]
    ids[rows, np.array(positions)] = np.array(values)
    return mx.array(ids)


def _ppo_rewards(logprobs, ref_logprobs, scores, sequence_lengths, kl_coef, kl_estimator):
    """Per-token rewards: -kl_coef * KL everywhere, plus the score one token after the response's last (TRL's)."""
    logr = ref_logprobs - logprobs
    kl = -logr if kl_estimator == "k1" else (mx.exp(logr) - 1) - logr
    non_score_reward = -kl_coef * kl
    width = logprobs.shape[1]
    lengths_p1 = sequence_lengths + 1
    end = mx.where(lengths_p1 < width, lengths_p1, sequence_lengths)
    at_end = mx.arange(width)[None, :] == end[:, None]
    rewards = non_score_reward + mx.where(at_end, scores[:, None], 0.0)
    return rewards, kl, non_score_reward
