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

"""TRL's SDFTTrainer and SDPOTrainer on MLX: GRPO's rollouts, each completion scored again after a teacher prompt that
holds privileged context, by the same model, its base, or its moving average."""

import re
import warnings
from collections import Counter
from contextlib import nullcontext
from typing import NamedTuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .distill import (
    DEFAULT_CHUNK_SIZE,
    _log_prob_divergence,
    _renormalized,
    _with_tail,
    chunks_of,
    row_scores,
    score_rows,
    scored_in_chunks,
)
from .grpo import GRPOBatchPlan, _is_conversational_prompt, reward_function_name
from .preference import _preference_ids, _supervised_tokens
from .utils import _apply_mlx_chat_template_ids, _normalize_mlx_messages, encode_mlx_text

DISTILLATION_MODES = ("sampled_token", "full_logits", "topk_logits")
TEACHER_KINDS = ("base", "live", "ema")


def prompt_ids(tokenizer, prompt, limit = None, chat_template_kwargs = None):
    """TRL's SDFT / SDPO prompt ids: the chat template with a generation prompt, or the text with one BOS;
    the last ``limit`` of them."""
    if _is_conversational_prompt(prompt):
        mode = dict(chat_template_kwargs or {})
        mode.pop("add_generation_prompt", None)
        mode.pop("continue_final_message", None)
        mode["continue_final_message" if prompt[-1]["role"] == "assistant" else "add_generation_prompt"] = True
        ids = _apply_mlx_chat_template_ids(
            tokenizer, _normalize_mlx_messages(prompt, is_vlm = False), None, tokenize = True,
            **mode,
        )
    else:
        ids = encode_mlx_text(tokenizer, prompt)
    return tuple(int(token) for token in (ids[-limit:] if limit else ids))


def rewritten_prompt(prompt, rewrite):
    """``prompt`` with ``rewrite`` applied to its text, or to the text of its closing user message."""
    if not _is_conversational_prompt(prompt):
        return rewrite(prompt)
    if len(prompt) > 1 and prompt[-1].get("role") == "assistant" and prompt[-2].get("role") == "user":
        return [*rewritten_prompt(prompt[:-1], rewrite), prompt[-1]]
    if prompt[-1].get("role") != "user":
        raise ValueError(
            f"Unsloth: self-distillation prompts must end with a user message, got {prompt[-1].get('role')!r}.")
    content = prompt[-1].get("content", "")
    if isinstance(content, list):
        parts = _normalize_mlx_messages([prompt[-1]], is_vlm = True)[0]["content"]
        if all(part.get("type") == "text" for part in parts):
            content = rewrite("".join(part.get("text", "") for part in parts))
        else:
            marker = "\x00"
            before, _, after = rewrite(marker).partition(marker)
            content = list(parts)
            if before:
                if content[0].get("type") == "text":
                    content[0] = {**content[0], "text": before + content[0]["text"]}
                else:
                    content.insert(0, {"type": "text", "text": before})
            if after:
                if content[-1].get("type") == "text":
                    content[-1] = {**content[-1], "text": content[-1]["text"] + after}
                else:
                    content.append({"type": "text", "text": after})
    else:
        content = rewrite(content)
    return [*prompt[:-1], {**prompt[-1], "content": content}]


def privileged_text(context):
    if context is None:
        raise ValueError("Unsloth: SDFT needs a privileged_context on every row.")
    if isinstance(context, list) and context and isinstance(context[0], dict):
        texts = [message["content"] for message in _normalize_mlx_messages(context)]
        return "\n".join(str(text) for text in texts if text)
    return str(context)


class TeacherView(NamedTuple):
    """A micro-batch's completions after their teacher prompts; ``active`` marks the rows that distill."""

    inputs: mx.array
    prompt_lengths: np.ndarray
    active: np.ndarray


class SelfDistillationPlan(GRPOBatchPlan):
    """GRPO rollouts in dataset order as TRL's SDFT and SDPO train them, each micro-batch with its ``TeacherView``."""

    options = None  # the trainer's config

    def _shuffled(self, visit, rows):
        return np.arange(rows)

    def runs_eager(self, index):
        return True

    def _record(self, name, value):
        if not np.isnan(value):
            super()._record(name, value)

    def _record_generation(self, lengths, truncated, rewards, reward_stats):
        self._record_lengths(lengths, truncated)

    def _finish_generation(self, visit, prompts, read, encoded, results):
        generation = super()._finish_generation(visit, prompts, read, encoded, results)
        completions = [s[n:] for s, n in zip(generation.sequences, generation.prompt_lengths)]
        contexts, active = self._teacher_prompts(prompts, [read[prompt] for prompt in prompts], completions)
        if self.vision:
            generation.teacher_media = [(context.text, encoded[prompt][2]) for prompt, context in zip(prompts, contexts)]
            contexts = [context.ids for context in contexts]
        generation.teacher = [(*ids, *completion) for ids, completion in zip(contexts, completions)], active
        return generation

    def materialize(self, index, *, phase = None):
        batch = super().materialize(index, phase = phase)
        generation = self._current
        first = ((index - generation.visit) % self.steps_per_generation) * self.batch_size
        rows = slice(first, first + batch[1].shape[0])
        sequences, active = (part[rows] for part in generation.teacher)
        ids = np.full((len(sequences), max(map(len, sequences))), self.pad_id, dtype = np.int32)
        for row, sequence in enumerate(sequences):
            ids[row, :len(sequence)] = sequence
        spans = np.array(batch[1])
        starts = np.array([len(sequence) for sequence in sequences]) - (spans[:, 1] - spans[:, 0])
        lengths = np.column_stack((starts, list(map(len, sequences))))
        inputs = self._inputs(ids, lengths, generation.teacher_media[rows]) if self.vision else mx.array(ids)
        return (*batch[:6], TeacherView(inputs, starts, active))


class SDFTPlan(SelfDistillationPlan):
    def _vllm_prompt(self, prompt, encoded):
        if self.rollout_ids is self.teacher_ids and encoded and encoded[prompt].images:
            encoded = {prompt: encoded[prompt]._replace(text = self._teacher_text[prompt])}
        return super()._vllm_prompt(prompt, encoded)

    def _reencode(self, prompt, row):
        encoded = super()._reencode(prompt, row)
        if self.rollout_ids is self.teacher_ids:
            teacher = self._encode_media(_sdft_row(row, self.options), self.options.max_prompt_length)
            if teacher.ids != self.teacher_ids[prompt]:
                raise ValueError("Unsloth: the SDFT teacher prompt changed since the dataset was staged.")
            if self._vllm_params is not None:
                self._teacher_text[prompt] = teacher.text
            return encoded._replace(inputs = teacher.inputs)
        return encoded

    def _teacher_prompts(self, prompts, rows, completions):
        if self.rollout_ids is self.teacher_ids:
            self._teacher_text.clear()
        contexts = ([self._encode_media(_sdft_row(row, self.options), self.options.max_prompt_length) for row in rows] if self.vision
                    else [self.teacher_ids[prompt] for prompt in prompts])
        return contexts, np.ones(len(prompts), dtype = bool)


def _sdft_row(row, args):
    context = privileged_text(row.get("privileged_context"))
    prompt = rewritten_prompt(
        row["prompt"], lambda text: args.teacher_prompt_template.format(prompt = text, privileged_context = context))
    return {**row, "prompt": prompt}


def sdft_teacher_ids(tokenizer, dataset, args, media = None):
    """Each row's prompt with its privileged context, through teacher_prompt_template."""
    def encode(row):
        teacher = _sdft_row(row, args)
        if media is not None:
            return media(teacher, args.max_prompt_length).ids
        return prompt_ids(tokenizer, teacher["prompt"], args.max_prompt_length, args.chat_template_kwargs)

    return [encode(dataset[index]) for index in range(len(dataset))]


class SDPOPlan(SelfDistillationPlan):
    """SDPO's teacher prompts: a successful rollout of the same group, and the environment's feedback."""

    def _reward_inputs(self, prompts, texts):  # an assistant prefill stays in the prompt, unlike GRPO's
        chat = _is_conversational_prompt(prompts[0])
        return list(prompts), [[{"role": "assistant", "content": text}] for text in texts] if chat else list(texts)

    def _group_advantages(self, rewards):
        """TRL SDPO's: "none" still divides by 1 + 1e-4, and a NaN reward counts 0."""
        summed = np.nansum(rewards * np.asarray(self._reward_weights, dtype = np.float32)[None], axis = 1).astype(np.float32)
        groups = summed.reshape(-1, self.num_generations)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # one generation has no deviation
            spread = np.ones(len(groups)) if self.scale_rewards == "none" else groups.std(axis = 1, ddof = 1)
        std = np.repeat(spread, self.num_generations)
        if self.scale_rewards == "batch":
            std = np.full(len(summed), summed.std(ddof = 1) if len(summed) > 1 else 0.0)
        self._summed, self._spread = summed, spread
        return ((summed - np.repeat(groups.mean(axis = 1), self.num_generations)) / (std + 1e-4)).astype(np.float32), {}

    def _record_generation(self, lengths, truncated, rewards, reward_stats):
        super()._record_generation(lengths, truncated, rewards, reward_stats)
        summed, tolerance = self._summed, self.options.diagnostics_flat_tolerance
        std, flat = summed.std(ddof = 1) if len(summed) > 1 else 0.0, np.mean(self._spread <= tolerance)
        values = {"reward_mean": summed.mean(), "reward_std": std, "reward_min": summed.min(), "reward_max": summed.max(),
                  "group_reward_std_mean": self._spread.mean(), "flat_group_fraction": flat}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for column, func in enumerate(self._reward_funcs):
                values[f"rewards/{reward_function_name(func)}"] = np.nanmean(rewards[:, column])
        for name, value in values.items():
            self._record(f"self_distillation/{name}", value)
        self._warn_repeated(std <= tolerance and flat >= 1 - tolerance, "flat_rewards", (
            "SDPO rewards are flat across all sampled generations, so policy advantages are zero. Check the reward "
            "functions or success_reward_threshold."))

    def _warn_repeated(self, degenerate, key, message):
        counts = self.__dict__.setdefault("_degenerate", Counter())
        counts[key] = counts[key] + 1 if degenerate else 0
        interval = self.options.diagnostics_warning_interval
        if degenerate and interval and (counts[key] == 1 or counts[key] % interval == 0):
            warnings.warn(f"Unsloth: {message} Consecutive degenerate steps: {counts[key]}.", stacklevel = 2)

    def _teacher_prompts(self, prompts, rows, completions):
        args, size, count = self.options, self.num_generations, len(rows)
        won = self._summed >= args.success_reward_threshold
        demos = [
            next((j for j in range(i - i % size, i - i % size + size)
                  if won[j] and args.use_successful_as_teacher and not (args.dont_reprompt_on_self_success and j == i)), None)
            for i in range(count)]
        given = [row.get("privileged_context") for row in rows]
        given = [text if isinstance(text, str) and text.strip() else None for text in given]
        used = [text if args.include_environment_feedback and not (
            args.environment_feedback_only_without_solution and demo is not None) else None for text, demo in zip(given, demos)]
        if any(given) and not args.include_environment_feedback:
            warnings.warn("Unsloth: SDPO ignores privileged_context unless include_environment_feedback=True.", stacklevel = 2)
        contexts = []
        for row, demo, feedback in zip(rows, demos, used):
            prompt = row["prompt"]
            if demo is not None or feedback is not None:
                solution = "" if demo is None else args.solution_template.format(
                    successful_previous_attempt = self._demonstration(completions[demo]))
                feedback = "" if feedback is None else args.feedback_template.format(feedback_raw = feedback)
                prompt = rewritten_prompt(prompt, lambda text, solution = solution, feedback = feedback:
                                          args.reprompt_template.format(prompt = text, solution = solution, feedback = feedback))
            contexts.append(self._encode_media({**row, "prompt": prompt}, args.max_reprompt_len) if getattr(self, "vision", False) else
                            prompt_ids(self._tokenizer, prompt, args.max_reprompt_len, args.chat_template_kwargs))
        solved, fed = np.array([d is not None for d in demos]), np.array([f is not None for f in used])
        success, active = won.reshape(-1, size).any(axis = 1).mean(), solved | fed
        for name, value in (
            ("success_group_fraction", success), ("success_sample_fraction", solved.mean()),
            ("feedback_available_fraction", np.mean([g is not None for g in given])),
            ("feedback_used_fraction", fed.mean()), ("reprompt_sample_fraction", active.mean()),
        ):
            self._record(f"self_distillation/{name}", value)
        tolerance = args.diagnostics_flat_tolerance
        self._warn_repeated(active.mean() <= tolerance, "inactive", (
            "SDPO self-distillation is inactive: no rollout reached success_reward_threshold and no feedback was usable."))
        self._warn_repeated(success <= tolerance, "unsolved", (
            "SDPO found no successful rollout. Reduce task difficulty, adjust the rewards or lower success_reward_threshold."))
        return contexts, active

    def _demonstration(self, ids):
        text = self._decode([token for token in ids if token != self.pad_id])
        if self.options.remove_thinking_from_demonstration:
            text = re.sub(r"<think>.*?</think>", "", text, flags = re.DOTALL).strip()
        return text


class SelfDistillation(NamedTuple):
    mode: str
    alpha: float
    top_k: int | None
    add_tail: bool
    is_clip: float | None
    temperature: float
    skip: int = 0
    weight: float = 1.0
    policy: object = None  # the GRPOObjective of SDPO's policy term


def _token_losses(options, student, teacher, tokens):
    if options.mode == "sampled_token":
        student, teacher = (
            mx.take_along_axis(z, tokens[:, None], axis = -1)[:, 0] - mx.logsumexp(z, axis = -1) for z in (student, teacher))
        return mx.stop_gradient(student - teacher) * student
    student, teacher = nn.log_softmax(student, axis = -1), nn.log_softmax(teacher, axis = -1)
    if options.mode == "topk_logits":
        k = min(options.top_k, student.shape[-1])
        top = mx.argpartition(-mx.stop_gradient(student), k - 1, axis = -1)[:, :k]
        valid = mx.ones(top.shape, dtype = mx.bool_)
        student, teacher = (mx.take_along_axis(p, top, axis = -1) for p in (student, teacher))
        student, teacher = (
            _with_tail(p, valid)[0] if options.add_tail else _renormalized(p, valid) for p in (student, teacher))
    return _log_prob_divergence(student, teacher, options.alpha)


def _policy_loss(objective, new, old, advantages, mask):
    """TRL SDPO's clipped policy term; its dapo is bnpo's token mean over the micro-batch."""
    ratio = mx.where(mask > 0, new - (mx.stop_gradient(new) if old is None else old), 0.0)  # old may cover the prompt
    counts = mx.maximum(mask.sum(axis = -1), 1)
    if objective.importance_sampling_level == "sequence":
        ratio = ((ratio * mask).sum(axis = -1) / counts)[:, None]
    ratio, advantages = mx.exp(ratio), advantages[:, None]
    clipped = mx.clip(ratio, 1 - objective.epsilon, 1 + objective.epsilon_high)
    losses = -mx.minimum(ratio * advantages, clipped * advantages) * mask
    if objective.loss_type == "grpo":
        return (losses.sum(axis = -1) / counts).mean()
    if objective.loss_type == "dr_grpo":
        return losses.sum() / (len(mask) * objective.max_completion_length)
    return losses.sum() / mx.maximum(mask.sum(), 1)


def build_self_distillation_loss_fn(options, teacher_of, spec, name, chunk_size = DEFAULT_CHUNK_SIZE, scorer = None):
    """The mean over rows of each row's mean token divergence from its teacher view, mixed with SDPO's policy term;
    ``teacher_of(model)`` yields the teacher's model, and ``scorer`` scores the plan's old log-probs."""
    teacher_spec = None if spec is None else spec._replace(trainable = False)

    def loss_fn(model, batch, lengths, normalizers, advantages, kept, old = None, view = None):
        spans, width = np.array(lengths), _preference_ids(batch).shape[1]
        steps = np.arange(1, width)[None]  # each target's position
        mask = (steps >= spans[:, :1]) & (steps < spans[:, 1:]) & np.array(kept, dtype = bool)[:, None]
        distilled = mask & (steps >= spans[:, :1] + options.skip) & view.active[:, None]
        if options.weight == 0:
            distilled = np.zeros_like(mask)
        rows, columns = np.nonzero(mask if options.policy is not None else distilled)
        if not len(rows):
            return mx.zeros(()), mx.array(1), mx.array([0.0, 0.0, 1.0])
        positions, tokens = rows * width + columns, np.array(_preference_ids(batch))[rows, columns + 1]
        aligned, teacher_rows = [positions, tokens], None
        if distilled.any():
            with teacher_of(model) as teacher:
                teacher_rows, teacher_head = score_rows(teacher, teacher_spec, view.inputs)
            teacher_rows, teacher_head = mx.stop_gradient(teacher_rows), tuple(map(mx.stop_gradient, teacher_head))
            aligned.append(rows * _preference_ids(view.inputs).shape[1] + columns + (view.prompt_lengths - spans[:, 0])[rows])
        clips = options.is_clip is not None and old is not None
        if clips:
            aligned.append(np.array(old)[rows, columns])

        def score(logits, tokens, *rest):
            logits = logits / options.temperature
            logps = mx.take_along_axis(logits, tokens[:, None], axis = -1)[:, 0] - mx.logsumexp(logits, axis = -1)
            if teacher_rows is None:
                return mx.stack([mx.zeros_like(logps), logps], axis = -1)
            other = row_scores(teacher_rows[rest[0]], teacher_head, teacher_spec) / options.temperature
            losses = _token_losses(options, logits, other, tokens)
            if clips:
                ratio = mx.exp(mx.clip(mx.stop_gradient(logps) - rest[1], -20, 20))
                losses = losses * mx.minimum(ratio, options.is_clip)
            return mx.stack([losses, logps], axis = -1)

        scored = scored_in_chunks(score_rows(model, spec, batch), spec, chunks_of(*aligned, chunk_size = chunk_size), score)
        taken = distilled[rows, columns]
        share = taken / np.maximum(distilled.sum(axis = 1), 1)[rows] / len(spans)
        loss = distillation = (scored[:, 0] * mx.array(share.astype(np.float32))).sum()
        policy = mx.zeros(())
        if options.policy is not None:
            table = mx.zeros(mask.shape).at[mx.array(rows), mx.array(columns)].add(scored[:, 1])
            policy = _policy_loss(options.policy, table, old, advantages, mx.array(mask.astype(np.float32)))
            loss = policy if options.weight == 0 else (1 - options.weight) * policy + options.weight * distillation
        mean = (scored[:, 0] * mx.array(taken.astype(np.float32))).sum() / max(int(taken.sum()), 1)
        return loss, mx.array(1), mx.stop_gradient(mx.stack([mean, policy, mx.array(1.0)]))

    def report(summed):
        mean = summed[0] / summed[2]
        values = {"self_distillation/distillation_loss": mean, f"{name}/distillation_loss": mean} if options.weight else {}
        if options.policy is not None:
            values["self_distillation/policy_loss"] = summed[1] / summed[2]
        return values

    loss_fn._unsloth_supervised_tokens = _supervised_tokens
    loss_fn._unsloth_preference_metrics = ("self_distillation/distillation_loss",)
    loss_fn._unsloth_preference_stats_width = 3
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_grpo_scorer = scorer
    return loss_fn


def resolve_self_distillation_config(config, foreign):
    """TRL's SDFTConfig / SDPOConfig checks and rollout plan."""
    if foreign:
        raise TypeError(f"{type(config).__name__} got unexpected arguments: {', '.join(sorted(foreign))}")
    if config.distillation_mode not in DISTILLATION_MODES:
        raise ValueError(f"distillation_mode must be one of {DISTILLATION_MODES}, got {config.distillation_mode!r}.")
    if config.distillation_mode == "sampled_token" and config.distillation_alpha != 1.0:
        raise ValueError("distillation_mode='sampled_token' requires distillation_alpha=1.0.")
    if config.distillation_mode == "topk_logits" and not config.distillation_topk:
        raise ValueError("distillation_mode='topk_logits' requires distillation_topk.")
    if not 0 <= config.distillation_alpha <= 1:
        raise ValueError(f"distillation_alpha must be in [0, 1], got {config.distillation_alpha}.")
    if not config.temperature > 0:  # which divides the logits of both models
        raise ValueError(f"temperature must be positive, got {config.temperature}. Pass generation_kwargs={{'do_sample': False}} "
                         "to sample greedily.")
    if config.teacher_model_kind not in TEACHER_KINDS:
        raise ValueError(f"teacher_model_kind must be one of {TEACHER_KINDS}, got {config.teacher_model_kind!r}.")
    if config.use_teacher_server:
        raise NotImplementedError(
            "Unsloth MLX: use_teacher_server needs a vLLM server that receives the student's weights over NCCL, which "
            "runs on CUDA only. Leave it off: the teacher is scored in process.")
    if config.compile_mode == "strict":
        raise ValueError("Unsloth MLX: self-distillation steps run eagerly, so compile_mode='strict' is not supported.")
    config.compile_mode = "eager"
    config.sync_ref_model = config.teacher_model_kind == "ema"
    config.ref_model_mixup_alpha, config.ref_model_sync_steps = config.teacher_update_rate, config.teacher_sync_steps
    size, generations = config.per_device_train_batch_size, config.num_generations
    if config.generation_batch_size is not None and config.steps_per_generation is not None:
        raise ValueError("'generation_batch_size' and 'steps_per_generation' can not be both configured at the same time")
    if config.generation_batch_size is None:
        config.steps_per_generation = config.steps_per_generation or config.gradient_accumulation_steps
        config.generation_batch_size = size * config.steps_per_generation
    if config.generation_batch_size % size or config.generation_batch_size % generations:
        raise ValueError(
            f"generation_batch_size ({config.generation_batch_size}) must be divisible by per_device_train_batch_size "
            f"({size}) and by num_generations ({generations}).")
    config.steps_per_generation = config.generation_batch_size // size
    if config.per_device_eval_batch_size is None:  # the fewest whole groups that hold a train batch
        group = config.num_generations_eval or generations
        config.per_device_eval_batch_size = -(-size // group) * group
    config.scale_rewards = {True: "group", False: "none"}.get(config.scale_rewards, config.scale_rewards)
    config.mask_truncated_completions = bool(config.mask_truncated_completions)


def as_eval_loss(loss_fn):
    """``loss_fn`` weighted by rows, as HF's eval_loss."""
    def eval_fn(model, batch, *rest):
        loss, _, stats = loss_fn(model, batch, *rest)
        return loss, mx.array(_preference_ids(batch).shape[0]), stats

    eval_fn.__dict__.update(loss_fn.__dict__)
    return eval_fn


def live_teacher(model):
    return nullcontext(model)


def ema_adapter_teacher(model, resume_provenance, neftune, who):
    """TRL's moving-average teacher of a LoRA model: a second adapter whose A and B both start at zero."""
    from mlx.utils import tree_flatten

    from .preference import _check_provenance, _snapshot_policy

    trainable = dict(tree_flatten(model.trainable_parameters()))
    if any(".lora_" not in path for path in trainable):
        raise ValueError(
            f"Unsloth: teacher_model_kind='ema' on a LoRA model needs LoRA A/B to be all that trains; "
            f"{next(path for path in trainable if '.lora_' not in path)!r} trains too. Use 'base' or 'live'.")
    provenance = {"kind": "ema_adapter", "adapter_modules": sorted(trainable)}
    _check_provenance(resume_provenance, provenance, who)
    return _snapshot_policy(
        dict(model.named_modules()), {path: mx.zeros_like(value) for path, value in trainable.items()},
        neftune = neftune, synced = True, objective_name = who), provenance
