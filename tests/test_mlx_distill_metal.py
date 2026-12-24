# SPDX-License-Identifier: AGPL-3.0-only

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
llama = pytest.importorskip("mlx_lm.models.llama", reason="needs mlx-lm")

from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from unsloth_zoo.mlx.distill import adapter_off_teacher  # noqa: E402
from unsloth_zoo.mlx.grpo import (  # noqa: E402
    GRPOSampling, completion_logps, create_grpo_batch_plan, grpo_distillation_teacher, grpo_terminal_logps, scalerl_sample_weights,
)
from unsloth_zoo.mlx.trainer import MLXGRPOConfig, MLXGRPOTrainer  # noqa: E402
from test_mlx_on_policy_trainers import _tokenizer  # noqa: E402

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Apple Silicon Metal")


def _lora_llama(dropout=0.0, vocab=64):
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                                        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=vocab))
    model.freeze()
    linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": dropout, "keys": ["self_attn.q_proj"]})
    return model


def _perturb(model, seed=1):
    mx.random.seed(seed)
    return model.update(tree_unflatten([(k, 0.05 * mx.random.normal(v.shape)) for k, v in
                                        tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")]))


_TOKENIZER = SimpleNamespace(eos_token_id=2, pad_token_id=0, encode=lambda text, **_: [3 + ord(c) % 61 for c in text],
                             decode=lambda ids, **_: "".join(chr(97 + int(i) % 26) for i in ids))


def _grpo_plan(model, distillation, temperature=1.0, rewards=(), **options):
    plan = create_grpo_batch_plan(
        [{"prompt": "abc", **({} if rewards else {"answer": 1})}, {"prompt": "hello"}], _TOKENIZER, num_generations=2, batch_size=2, steps_per_generation=2,
        num_iterations=1, grad_accum=2, sampling=GRPOSampling(max_tokens=6, temperature=temperature), max_seq_length=32,
        shuffle=False, num_batches=2, token_advantages=True, **options)
    plan.bind(model, list(rewards), trainer_state=SimpleNamespace(num_input_tokens_seen=0), distillation=distillation)
    return plan


def test_grpo_distillation_advantages_are_the_teacher_gap():
    model = _lora_llama(dropout=0.5)  # q is rescored as the sampler ran: in eval mode
    distillation = (0.5, grpo_distillation_teacher(teacher_policy=(policy := adapter_off_teacher(model, who="GRPO"))), None)
    # A fresh adapter samples from the teacher itself: every term is zero, whatever the plan's own scorer (CCE).
    plan = _grpo_plan(model, distillation, sample_weighting=(True, False))
    plan._logps = lambda *args, own=plan._logps: own(*args) + 1.0
    batch, _, _, advantages, *_, weights = plan.materialize(0)
    assert (weights > 0).all().item()  # rows without rewards are no zero-variance groups
    plan = _grpo_plan(model, distillation, sample_weighting=(True, False), rewards=[lambda completions, **_: [0, None] * (len(completions) // 2)])
    assert not plan.materialize(0)[-1].any().item()  # beside a score, a missing one is 0, as in the advantages
    assert scalerl_sample_weights(np.float32([0, 1, np.nan, np.nan]), 2, np.array([1, 1, 0, 0]), True, True)[0][:2].tolist() == [0.5, 0.5]
    assert advantages.shape == (2, batch.shape[1] - 1) and mx.all(advantages == 0).item() and model.training
    # q at the sampling temperature, the teacher untempered; no rewards leave only the teacher term, no row skipped.
    plan = _grpo_plan(_perturb(model), distillation, temperature=0.7, skip_zero_advantage=True)
    for index in (0, 1):
        batch, lengths, _, advantages, *_ = plan.materialize(index)
        assert plan.skipped_stats(index) is None
        q = completion_logps(model.eval(), batch, 0.7)
        with policy.activate(model) as teacher:
            gap = np.array(q - completion_logps(teacher, batch, 1.0))
        steps = np.arange(gap.shape[1])
        expected = -0.5 * gap * [(steps >= prompt - 1) & (steps < end - 1) for prompt, end in np.array(lengths)]
        assert np.abs(np.array(advantages) - expected).max() < 1e-5 and np.abs(expected[1]).max() > 1e-4
    assert plan.pop_metrics()["distillation/teacher_kl"] > 0


def test_grpo_terminal_set_and_separate_teacher():
    model, teacher = _perturb(_lora_llama()), _perturb(_lora_llama(), seed=2)  # a teacher unlike student and base
    tokens = mx.array([[1, 5, 2, 7, 9, 2], [1, 9, 9, 3, 2, 4]])
    probs = np.array(mx.softmax(model(tokens[:, :-1]) / 0.7, axis=-1))
    got = np.array(grpo_terminal_logps(model, tokens, 0.7, (2, 9)))
    for (row, step), target in np.ndenumerate(np.array(tokens)[:, 1:]):
        assert abs(got[row, step] - np.log(probs[row, step, [2, 9] if target in (2, 9) else [target]].sum())) < 1e-5
    with pytest.raises(ValueError, match="past the model's 64 logits"):
        grpo_terminal_logps(model, tokens, 0.7, (2, 64))
    stops = tuple(range(2, 34))  # half the vocabulary, so sampled rows surely contain its tokens
    plan = _grpo_plan(model, (1.0, grpo_distillation_teacher(teacher_policy=adapter_off_teacher(model)), stops))
    plan.materialize(0)
    rows = (plan._current.visit, plan._current.sequences, plan._current.prompt_lengths)
    score = lambda t: plan._score(lambda b, *_: grpo_terminal_logps(model, b, 1.0, t), *rows, None)  # noqa: E731
    # Rollout log-probs of the tokens themselves get the student's terminal gap added: the rescored term.
    tokens_only = score(None)
    assert any(np.abs(a - b).max() > 1e-4 for a, b in zip(tokens_only, score(stops)))
    for a, b in zip(plan._distillation_advantages(*rows), plan._distillation_advantages(*rows, tokens_only)):
        assert np.abs(a - b).max() < 1e-5
    at = lambda t, vllm: (vars(plan).update(score_temperature=t, _vllm_params=vllm), np.concatenate(plan._distillation_advantages(*rows)))[1]  # noqa: E731
    assert (at(0.005, {}) == at(0.01, None)).all() and (at(0.005, None) != at(0.01, None)).any()
    assert not MLXGRPOTrainer(model, _TOKENIZER, [{"prompt": "a"}], args=MLXGRPOConfig(output_dir="o", unsloth_distillation_coef=1.0)).reward_funcs
    validate = lambda t: MLXGRPOTrainer._grpo_distillation_teacher(SimpleNamespace(  # noqa: E731
        _is_vlm=False, tokenizer=_TOKENIZER, model=model), SimpleNamespace(unsloth_distillation_coef=1.0), t)
    assert validate(teacher) is teacher and not teacher.training and validate("base") is None
    with pytest.raises(ValueError, match="being trained"):
        validate(model)
    separate = np.array(grpo_distillation_teacher(teacher_model=teacher)(model, tokens))
    assert np.abs(separate - np.array(grpo_terminal_logps(teacher, tokens, 1.0))).max() < 1e-5
    assert np.abs(separate - np.array(grpo_terminal_logps(model, tokens, 1.0))).max() > 1e-4


_CORPUS = "the cat sat there and the cat sat here"
_ROWS = [{"prompt": f"the {word}", "completion": f" {word} sat", "privileged_context": word,
          "messages": [{"role": "user", "content": f"the {word}"}, {"role": "assistant", "content": f"{word} sat"}]}
         for word in ("cat", "hat", "there", "here")]


def _policy_run(tmp_path, stem, teacher, rows=_ROWS, trainer_options=None, **options):
    """Two steps of a trainer on a tiny LoRA model: its log, and how far each adapter weight moved."""
    from unsloth_zoo.mlx import trainer as module

    model = _perturb(_lora_llama(vocab=300))
    before = {name: value + 0 for name, value in tree_flatten(model.trainable_parameters())}
    config = getattr(module, f"MLX{stem}Config")(output_dir=str(tmp_path), **{**dict(
        per_device_train_batch_size=2, gradient_accumulation_steps=1, max_steps=2, logging_steps=1, learning_rate=1e-2,
        max_seq_length=48, max_completion_length=4, report_to="none", seed=0), **options})
    trainer = getattr(module, f"MLX{stem}Trainer")(
        model, _tokenizer(_CORPUS, 280), rows, args=config, **({} if teacher is None else {"teacher_model": teacher}),
        **(trainer_options or {}))
    trainer.train()
    logs = [entry for entry in trainer.state.log_history if "loss" in entry]
    assert len(logs) == 2 and all(np.isfinite(entry["loss"]) for entry in logs)
    moved = {name: mx.abs(value - before[name]).max().item() for name, value in tree_flatten(model.trainable_parameters())}
    assert min(moved.values()) > 0
    return {name for entry in logs for name in entry}, trainer


@pytest.mark.parametrize("options, metrics", [
    ({"lmbda": 1.0}, {"on_policy_loss"}),
    ({"lmbda": 0.0, "num_generations": 2}, {"off_policy_loss"}),
    ({"lmbda": 0.0, "num_generations": 2, "streaming": True}, {"off_policy_loss"}),
    ({"lmbda": 0.0, "num_generations": 2, "streaming": 1}, {"off_policy_loss"}),  # with a list of rows
    ({"lmbda": 0.0, "use_privileged_context": True}, {"off_policy_loss"}),
])
def test_gold_trains_on_and_off_policy(tmp_path, monkeypatch, options, metrics):
    from unsloth_zoo.mlx import trainer as module
    plans, windows, build, lazy = [], [], module._create_ordered_text_plan, module.iterate_training_batches
    stream, copies = options.get("streaming") is True, options.get("num_generations", 1)
    monkeypatch.setattr(module, "iterate_training_batches", lambda *a, **kw: windows.append(kw["whole_windows"]) or lazy(*a, **kw))
    monkeypatch.setattr(module, "_create_ordered_text_plan", lambda **kw: plans.append(build(**kw)) or plans[-1])
    rows = type("Rows", (), {"__iter__": lambda self: iter(_ROWS)})() if stream else _ROWS
    logged, _ = _policy_run(tmp_path, "GOLD", "base", rows, **options)
    assert logged & {"on_policy_loss", "off_policy_loss"} == metrics
    assert (len(plans), windows) == ((0, [1]) if stream else (copies > 1, []))
    assert all(ids[0].tolist() == ids[1].tolist() for plan in plans for ids, *_ in plan.materialize_all())


def _teacher(vocab=290, size=270):
    teacher = _perturb(_lora_llama(vocab=vocab), seed=2)
    teacher._tokenizer = _tokenizer(_CORPUS, size)  # which, at 270, spells the rows with other tokens than the student's
    return teacher


@pytest.mark.parametrize("options, metrics", [
    ({"lmbda": 1.0}, {"on_policy_loss"}),
    ({"lmbda": 0.0, "uld_use_hybrid_loss": True, "gradient_accumulation_steps": 2}, {"off_policy_loss", "matched_loss"}),
    ({"lmbda": 0.0, "streaming": True}, {"off_policy_loss"}),
])
def test_gold_trains_on_a_teacher_with_its_own_tokenizer(tmp_path, monkeypatch, options, metrics):
    from unsloth_zoo.mlx import trainer as module
    seen, plan, stream = [], module._create_ordered_text_plan, module.iterate_training_batches
    monkeypatch.setattr(module, "_create_ordered_text_plan", lambda **kw: seen.append(kw["length_sorted_windows"]) or plan(**kw))
    monkeypatch.setattr(module, "iterate_training_batches", lambda **kw: seen.append(kw["dataset_order"]) or stream(**kw))
    rows = type("Stream", (), {"__iter__": lambda self: iter(_ROWS)})() if "streaming" in options else _ROWS
    logged, _ = _policy_run(tmp_path, "GOLD", _teacher(), rows, use_uld_loss=True, **options)
    assert metrics <= logged and seen == ["sequential" if "streaming" in options else False]  # batches stay as drawn


@pytest.mark.parametrize("options", [{}, {"use_uld_loss": True, "use_extended_uld": True}])
def test_gold_off_policy_steps_skip_unanswered_rows(tmp_path, options):
    turns = _ROWS[0]["messages"]
    rows = [{"prompt": turns[:1], "completion": turns[1:]}, {"prompt": turns[:1], "completion": []}]
    _, trainer = _policy_run(tmp_path, "GOLD", _teacher() if options else "base", rows, lmbda=1e-9,  # never drawn, but could be
                             per_device_train_batch_size=1, dataset_order="sequential", **options)
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert losses[0] > 0 == losses[1]


def test_iw_opd_off_policy_steps_skip_prompt_only_rows(tmp_path):
    rows = [{"messages": _ROWS[0]["messages"]}, {"messages": _ROWS[1]["messages"][:1]}]
    _, trainer = _policy_run(tmp_path, "IWOPD", "base", rows, distillation_objective="jsd", lmbda=0.0, beta=0.5,
                             per_device_train_batch_size=1, dataset_order="sequential")
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert losses[0] > 0 == losses[1]
    lengths = [entry["completions/off_policy_mean_length"] for entry in trainer.state.log_history if "loss" in entry]
    assert lengths[0] > 0 == lengths[1]
    trainer._distillation_completions = [("prompt", "completion")]
    trainer._save_distillation_completions(1, list(trainer._distillation_completions))
    assert not trainer._distillation_completions  # logged once
    trainer._record_lengths(np.array([[-100, 5, 6, 7, 2], [-100, 5, -100, -100, -100]]), True)  # at the cap of 4, and below
    assert trainer._pop_distillation_metrics("train") == {
        "completions/on_policy_mean_length": 2.5, "completions/on_policy_max_length": 4, "completions/on_policy_min_length": 1,
        "completions/truncated_fraction": 0.5}


@pytest.mark.parametrize("options, metric", [({}, "iw_opd/mean_weight"), ({"distillation_objective": "jsd", "beta": 0.5}, "on_policy_loss")])
def test_iw_opd_trains_on_sampled_completions(tmp_path, options, metric):
    logged, _ = _policy_run(tmp_path, "IWOPD", "base", [{"messages": row["messages"][:1]} for row in _ROWS], **options)
    assert {metric, "completions/on_policy_mean_length"} <= logged


def test_a_teachers_extra_padded_logits_are_cut(tmp_path, monkeypatch):
    for stem, hidden in (("GOLD", "0"), ("GOLD", "1"), ("IWOPD", "0"), ("IWOPD", "1")):
        monkeypatch.setenv("UNSLOTH_MLX_GKD_HIDDEN_HEAD", hidden)
        _policy_run(tmp_path, stem, teacher := _teacher(304, 280))  # as Qwen2.5-7B's 152064 beside a 0.5B student's 151936
        assert teacher._unsloth_logit_width is None  # the caller's model is whole again


def test_a_vllm_completion_is_kept_past_an_eos():
    from unsloth_zoo.mlx.grpo import _VLLMRollout

    model = _lora_llama()
    plan = _grpo_plan(model, (1.0, grpo_distillation_teacher(teacher_policy=adapter_off_teacher(model)), None))
    plan._vllm_params, tokens = {}, [5, plan.stop_ids[0], 7]  # as with ignore_eos
    plan._generate_vllm = lambda visit, prompts: [_VLLMRollout(SimpleNamespace(token_ids=tokens)) for _ in prompts]
    plan.materialize(0)
    assert all(list(row[-3:]) == tokens for row in plan._current.sequences)


def test_qat_distill_refuses_the_quantized_student_as_its_teacher(tmp_path):
    from unsloth_zoo.mlx.qat import parse_qat_distill
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    model = _lora_llama(vocab=300)
    object.__setattr__(model, "_unsloth_qat_distill", parse_qat_distill({"teacher": "base"}))
    config = MLXTrainingConfig(output_dir=str(tmp_path), max_steps=1, max_seq_length=48, report_to="none")
    with pytest.raises(ValueError, match="its teacher is quantized"):
        MLXTrainer(model, _tokenizer(_CORPUS, 280), [{"text": _CORPUS}] * 4, args=config).train()


@pytest.mark.parametrize("kind", ["base", "ema"])
def test_sdft_and_sdpo_train_from_the_model_itself(tmp_path, monkeypatch, kind):
    from unsloth_zoo.mlx.trainer import MLXSDFTTrainer

    built, build = [], MLXSDFTTrainer._build_reference
    monkeypatch.setattr(MLXSDFTTrainer, "_build_reference", lambda *args, **kwargs: built.append(build(*args, **kwargs)) or built[-1])
    logged, trainer = _policy_run(tmp_path, "SDFT", None, teacher_model_kind=kind, num_generations=2, per_device_eval_batch_size=3,
                                  trainer_options={"eval_dataset": _ROWS},  # uneven groups, but nothing evaluates it
                                  teacher_update_rate=0.25, teacher_sync_steps=2)
    assert "sdft/distillation_loss" in logged
    if kind == "ema":  # from zero adapters, one sync after both steps
        teacher, student = built[0][0], dict(tree_flatten(trainer.model.trainable_parameters()))
        assert all(mx.allclose(value, 0.25 * student[path], atol=1e-6).item() for path, value in zip(teacher.paths, teacher.values))
    logged, _ = _policy_run(
        tmp_path, "SDPO", None, teacher_model_kind=kind, num_generations=2, distillation_weight=0.5,
        include_environment_feedback=True, trainer_options={"reward_funcs": lambda completions, **_: [len(c) % 3 for c in completions]})
    assert {"self_distillation/policy_loss", "self_distillation/distillation_loss", "self_distillation/reward_mean"} <= logged
