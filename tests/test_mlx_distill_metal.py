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

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Apple Silicon Metal")


def _lora_llama(dropout=0.0):
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                                        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=64))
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
