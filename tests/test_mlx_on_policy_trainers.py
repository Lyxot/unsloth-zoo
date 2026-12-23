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

"""GOLD, IW-OPD, SDFT, SDPO, qat_distill and tool-calling distillation on real MLX, each loss against its definition."""

import numpy as np
from types import SimpleNamespace
import pytest

mx = pytest.importorskip("mlx.core", reason="needs real MLX")
nn = pytest.importorskip("mlx.nn", reason="needs real MLX")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX, the torch shim is installed", allow_module_level=True)

from unsloth_zoo.mlx import distill, gold  # noqa: E402


class _Table(nn.Module):
    """Logits from the token and its position, so a misaligned score shows."""

    def __init__(self, vocab, seed):
        super().__init__()
        self.table = 2.0 * mx.random.normal((vocab, vocab), key=mx.random.key(seed))
        self.places = mx.random.normal((32, vocab), key=mx.random.key(seed + 50))

    def __call__(self, ids):
        return self.table[ids] + self.places[:ids.shape[1]]


def _agree(loss_fn, reference, model, *batch):
    """Value and gradient of a loss against a reference taking the student's logits."""
    got, grads = nn.value_and_grad(model, lambda m: loss_fn(m, *batch)[0])(model)
    want, expected = nn.value_and_grad(model, lambda m: reference(m(batch[0])))(model)
    assert abs(got.item() - want.item()) < 1e-5 * max(1, abs(want.item())), (got, want)
    assert mx.abs(expected["table"]).max().item() > 1e-4
    for name in grads:
        assert mx.abs(grads[name] - expected[name]).max().item() < 1e-5


def _batch(*rows):
    """(ids, lengths, labels) of (ids, completion start) rows, right-padded with 0."""
    ids, labels = np.zeros((len(rows), max(len(r) for r, _ in rows)), np.int32), None
    labels = np.full_like(ids, -100)
    for i, (row, cut) in enumerate(rows):
        ids[i, :len(row)], labels[i, cut:len(row)] = row, row[cut:]
    return mx.array(ids), mx.array([[0, len(r)] for r, _ in rows]), mx.array(labels)


def _tokenizer(corpus, size):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer, backend.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    backend.train_from_iterator([corpus], trainers.BpeTrainer(
        vocab_size=size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<eos>"], show_progress=False))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<eos>")
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'][0] + ':' + m['content'] + eos_token }}{% endfor %}"
        "{% if add_generation_prompt %}a:{% endif %}")
    return tokenizer


def _spec(**options):
    return distill.GKDSpec(**{**dict(beta=0.5, loss_temperature=1.0, lmbda=0.0, sampling=None,
                                     skip_memory_preflight=True, max_seq_length=16), **options})


def _gkd_loss(teacher, spec, vocab):
    return distill.build_gkd_loss_fn(teacher, spec, vocab_size=vocab, batch_size=2, resident_bytes=0, system_bytes=1 << 50)


def test_gold_rows_split_at_the_prompts_bytes():
    tokenizer = _tokenizer("the café and the naïve cat sat there", 280)
    row = {"prompt": "the café", "completion": " naïve cat"}
    got = gold.gold_row(tokenizer, row)
    assert (got.prompt, got.completion) == tuple(row.values()) and got.ids[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(got.ids[:got.cut]) == "the café" and got.ends[-2:] == [len(" naïve cat".encode())] * 2
    slow = SimpleNamespace(eos_token_id=9, encode=lambda text, **_: {"a ": [1, 3], "a b": [1, 2]}[text])  # no fast backend
    assert gold.gold_row(slow, {"prompt": "a ", "completion": "b"})[:2] == ([1, 2, 9], 1)
    short = gold.gold_row(tokenizer, row, max_length=len(got.ids) - 1)  # keeps the end
    assert (short.ids, short.cut) == (got.ids[1:], got.cut - 1)
    turns = [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "sat"}]
    chat = gold.gold_row(tokenizer, {"messages": [*turns, {"role": "user", "content": "and"}]})  # up to the last answer
    shared = [{"from": turn["role"], "value": turn["content"]} for turn in turns]  # ShareGPT's names
    assert gold.gold_row(tokenizer, {"conversations": shared}) == gold.gold_row(tokenizer, {"messages": turns})
    assert (chat.prompt, chat.completion) == ("u:the cat<eos>a:", "sat<eos>")
    with pytest.raises(ValueError, match="no prompt tokens left"):
        gold.gold_row(tokenizer, row, max_length=2)
    hint = {**row, "prompt": turns[:1], "completion": turns[1:], "hint": "a fact"}
    ids = gold.privileged_prompt_ids(tokenizer, hint, "{privileged_context}|{prompt}", "hint")
    assert tokenizer.decode(ids) == "u:a fact|the cat<eos>a:"
    with pytest.raises(ValueError, match="missing the `other` column"):
        gold.privileged_prompt_ids(tokenizer, hint, "{prompt}", "other")


@pytest.mark.parametrize("chunk_size", [0, 2])
def test_gold_teacher_reads_its_own_privileged_prompt(chunk_size):
    student, teacher = _Table(12, 0), _Table(12, 1)
    rows = [([1, 2, 3, 4, 5], 2), ([6, 7, 8, 9], 3)]
    batch, prompts, notes = _batch(*rows), [[10, 11, 1, 2], [6]], distill.RowNotes()
    keyed = np.array(batch[2])
    keyed[[0, 1], [2, 3]] = [notes.put(prompt, once) for prompt, once in zip(prompts, (True, False))]
    taken, batch = notes.take((*batch[:2], mx.array(keyed)))
    assert [note for note, _ in notes._notes.values()] == prompts[1:]  # a stream's note is read once
    assert taken == prompts and np.array(batch[2]).tolist() == [[-100, -100, 3, 4, 5], [-100, -100, -100, 9, -100]]
    view = gold.privileged_view(batch, taken, 0)
    loss_fn = gold.build_gold_loss_fn(_gkd_loss(teacher, _spec(chunk_size=chunk_size), 12))

    def reference(logits):
        kl = []
        for i, (ids, cut) in enumerate(rows):
            own = teacher(mx.array([prompts[i] + ids[cut:]]))[0]
            for k in range(len(ids) - cut):
                s, t = nn.log_softmax(logits[i, cut - 1 + k]), nn.log_softmax(own[len(prompts[i]) - 1 + k])
                mix = mx.logaddexp(s, t) - np.log(2)
                kl.append(0.5 * (mx.exp(s) * (s - mix)).sum() + 0.5 * (mx.exp(t) * (t - mix)).sum())
        return mx.stack(kl).mean()

    _agree(loss_fn, reference, student, *batch, gold.GOLDView(view, False))
    loss, count, on = loss_fn(student, *batch, gold.GOLDView(view, True))
    off = loss_fn(student, *batch, gold.GOLDView(view, False))[2]
    report = loss_fn._unsloth_preference_report((on + on + off).tolist())
    assert count.item() == 4 and report == pytest.approx({"on_policy_loss": loss.item(), "off_policy_loss": loss.item()})


@pytest.mark.parametrize("order", ["default", "torch_randperm", "length_grouped", "sequential"])
def test_a_prompts_copies_share_an_optimizer_window(order):
    from unsloth_zoo.mlx.utils import _create_ordered_text_plan, iterate_training_batches

    sizes = 7, 3, 4, 5, 9, 6, 2  # the last prompt fills no generation batch of two
    rows = [{"input_ids": [n] * size, "labels": [-100] + [n] * (size - 1)} for n, size in enumerate(sizes, 1) for _ in range(3)]
    plan = _create_ordered_text_plan(rows, _tokenizer("ab", 260), 2, 16, dataset_order=order, num_epochs=1, grad_accum=3, row_copies=3)
    seen = [row[0] for ids, *_ in plan.materialize_all() for row in ids.tolist()]
    assert seen[::3] == seen[1::3] == seen[2::3] and len(seen) == 18 and len(set(seen)) == 6
    assert order != "length_grouped" or seen[0] == 5  # the longest comes first
    stream = type("Stream", (), {"__iter__": lambda self: iter([*rows[:3], {"input_ids": [9], "labels": [9]}, *rows[3:9]])})()
    dropped, lazy = [], dict(dataset_order="sequential", whole_windows=3)
    batches = iterate_training_batches(stream, _tokenizer("ab", 260), 2, 16, **lazy, on_dropped=dropped.extend)
    seen = [row[0] for _, (ids, *_) in zip(range(6), batches) for row in ids.tolist()]
    assert seen == [1, 1, 1, 2, 2, 2] * 2  # an untrainable row is dropped, and then the third prompt
    assert [list(row) for row in dropped] == [row["labels"] for row in rows[6:9]]  # which frees its notes
    next(iterate_training_batches(stream, _tokenizer("ab", 260), 2, 16, **lazy, on_dropped=dropped.extend, prefetch_batches=1,
                                  prefetch_skip_batches=1))
    assert [list(row[row != 0]) for row in map(np.array, dropped[3:5])] == [row["labels"] for row in rows[:2]]
    for short in (lambda: next(iterate_training_batches(stream, _tokenizer("ab", 260), 2, 16, **{**lazy, "whole_windows": 6})),
                  lambda: _create_ordered_text_plan(rows[:9], _tokenizer("ab", 260), 2, 16, num_epochs=1, grad_accum=6, row_copies=3)):
        with pytest.raises(ValueError, match="only 9 trainable rows"):
            short()


def test_gold_takes_a_tokenized_stream():
    from datasets import Dataset
    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer, _repeated_rows

    stream = Dataset.from_list([{"prompt": "a", "input_ids": [5, n, 8], "completion_mask": [0, 1, 1]} for n in (6, 7)]).to_iterable_dataset()
    trainer = object.__new__(MLXGOLDTrainer)
    trainer._image_prompts = None
    encoded = trainer._distillation_dataset(_repeated_rows(stream, 2), None, MLXGOLDConfig(output_dir="o", max_length=2))
    assert list(encoded) == [{"input_ids": [5, n], "labels": [-100, n]} for n in (6, 6, 7, 7)]


def test_gold_config_checks():
    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, _validate_gold_config

    for bad, match in (({"use_privileged_context": True}, "lmbda=0"), ({"num_generations": 3}, "partition"),
                       ({"max_completion_length": 1024}, "smaller than max_length")):
        with pytest.raises(ValueError, match=match):
            _validate_gold_config(MLXGOLDConfig(output_dir="o", per_device_train_batch_size=4, **bad))
    _validate_gold_config(config := MLXGOLDConfig(output_dir="o", per_device_train_batch_size=4, num_generations=2))
    assert config.generation_batch_size == 2 * config.gradient_accumulation_steps
    config.vllm_sync_frequency = 4
    with pytest.warns(UserWarning, match="live weights"):
        _validate_gold_config(config)


@pytest.mark.parametrize("objective, server, drawn", [("jsd", True, True), ("jsd", False, False), ("iw_opd", True, False)])
def test_iw_opd_batches_stay_as_drawn_where_micro_batches_are_averaged(objective, server, drawn):
    from unsloth_zoo.mlx.trainer import MLXIWOPDConfig, MLXIWOPDTrainer

    trainer = object.__new__(MLXIWOPDTrainer)
    trainer.args = MLXIWOPDConfig(output_dir="o", distillation_objective=objective, use_teacher_server=server)
    assert trainer._averages_micro_batches is drawn
    if drawn:
        from unsloth_zoo.mlx.trainer import _micro_batch_weighted
        loss_fn = trainer._build_distillation_loss(None, SimpleNamespace(beta=0.5, loss_temperature=1.0), **dict.fromkeys((
            "vocab_size", "batch_size", "resident_bytes", "system_bytes", "student_model", "teacher_policy")))
        assert [_micro_batch_weighted(loss_fn, 0, mx.array(count), None, None)[1].item() for count in (3, 0)] == [1, 1]


def test_iw_opd_scores_a_rollout_at_the_temperature_vllm_drew_it(monkeypatch):
    from unsloth_zoo.mlx import iw_opd
    from unsloth_zoo.mlx.trainer import MLXIWOPDConfig, MLXIWOPDTrainer

    seen, trainer = [], object.__new__(MLXIWOPDTrainer)
    monkeypatch.setattr(iw_opd, "build_iw_opd_loss_fn", lambda *args: seen.append((args[2], args[6] and args[6].temperature)))
    for temperature, use_vllm in ((0.005, True), (0.7, True), (0.005, False)):
        trainer.args = MLXIWOPDConfig(output_dir="o", use_teacher_server=True, teacher_model_server_url="http://t", use_vllm=use_vllm,
                                      temperature=temperature)
        trainer._build_distillation_loss(None, trainer._distillation_spec(), vocab_size=8, batch_size=1, resident_bytes=0,
                                         system_bytes=1 << 40, student_model=None, teacher_policy=None)
    assert seen == [(0.005, 0.01), (0.7, 0.7), (0.005, None)]


@pytest.mark.filterwarnings("error")
def test_vllm_engine_options_warn_only_when_set():
    from unsloth_zoo.mlx import trainer as module, vllm_utils

    for stem in ("Distillation", "GOLD", "IWOPD"):  # whose defaults differ
        config = getattr(module, f"MLX{stem}Config")(output_dir="o", use_vllm=True)
        with pytest.raises(ValueError, match="this model has none"):
            vllm_utils.rollout_engine(None, config, stem)
        config.vllm_gpu_memory_utilization = 0.5
        with pytest.raises(UserWarning, match="vllm_gpu_memory_utilization.*no effect"):
            vllm_utils.rollout_engine(None, config, stem)


def test_gold_and_iw_opd_take_vllms_top_k():
    from unsloth_zoo.mlx import trainer as module

    for stem in ("GOLD", "IWOPD"):
        trainer = object.__new__(getattr(module, f"MLX{stem}Trainer"))
        for options, expected in (({"use_vllm": True, "top_k": -1}, None), ({"top_k": 5}, 5), ({"top_k": 0}, None)):
            trainer.args = getattr(module, f"MLX{stem}Config")(output_dir="o", **options)
            assert trainer._distillation_spec().sampling.top_k == expected


def _cross_batch():
    """Two rows whose tokens end on different bytes: groups ([0, 1], [0]), ([2], [1]), ([3], [2, 3]) and ([0], [0, 1])."""
    rows = [gold.CrossRow([1, 2, 3, 4, 5, 6, 0], 2, [1, 3, 4, 6, 6], [7, 8, 9, 1, 2, 3, 9], 2, [3, 4, 5, 6, 6]),
            gold.CrossRow([5, 4, 3, 0], 2, [2, 2], [3, 2, 1, 5, 9], 2, [1, 2, 2])]
    groups = [(0, [0, 1], [0]), (0, [2], [1]), (0, [3], [2, 3]), (1, [0], [0, 1])]
    ids, lengths, labels = _batch(*((row.ids, row.cut) for row in rows))
    padding = ((0, 0), (0, 2))  # a batch may be wider than its longest row
    return rows, groups, (mx.pad(ids, padding), lengths, mx.pad(labels, padding, constant_values=-100))


def _merged(probs, row, cut, ids, group, bayesian):
    base = group[-1] if bayesian else group[0]
    out = probs[row, cut + base - bayesian]
    for k in group:
        out = out if k == base else out * probs[row, cut + k - bayesian, ids[cut + k]]
    return out


@pytest.mark.parametrize("chunk_size", [0, 2])
@pytest.mark.parametrize("bayesian, hybrid", [(False, False), (True, False), (False, True)])
def test_uld_compares_sorted_probabilities_of_byte_aligned_groups(bayesian, hybrid, chunk_size):
    student, teacher, (rows, groups, batch) = _Table(8, 0), _Table(10, 1), _cross_batch()
    options = gold.ULDOptions(bayesian=bayesian, crossentropy_weight=0.3, student_temperature=2.0, distillation_weight=0.7,
                              matched=([1, 2], [3, 0]) if hybrid else None)
    view = gold.GOLDView(gold.uld_view(rows, batch[0].shape[1], options, 9, chunk_size), False)
    other = mx.softmax(teacher(_batch(*((row.teacher_ids, 0) for row in rows))[0]), axis=-1)

    def l1(a, b):
        a, b = -mx.sort(-a), -mx.sort(-b)
        return mx.abs(mx.concatenate([a, mx.zeros(len(b) - len(a))]) - b).sum()

    def reference(logits):
        probs, total = mx.softmax(logits / 2.0, axis=-1), 0.0
        for row, mine, theirs in groups:
            s = _merged(probs, row, rows[row].cut, rows[row].ids, mine, bayesian)
            t = _merged(other, row, rows[row].teacher_cut, rows[row].teacher_ids, theirs, bayesian)
            if hybrid:  # the JSD of the shared tokens at their vocabulary share, the L1 of the rest
                a, b = mx.log(s[mx.array([1, 2])]), mx.log(t[mx.array([3, 0])])
                mix = mx.logaddexp(a, b) - np.log(2)
                jsd = 0.5 * (mx.exp(a) * (a - mix) + mx.exp(b) * (b - mix)).sum()
                rest = l1(s[mx.array([0, 3, 4, 5, 6, 7])], t[mx.array([1, 2, 4, 5, 6, 7, 8, 9])])
                part = 0.2 * jsd + 0.8 * rest
            else:
                part = l1(s, t)
            total = total + part / (3 if row == 0 else 1) / 2
        logs = nn.log_softmax(logits, axis=-1)
        ce = [-logs[i, k - 1, row.ids[k]] for i, row in enumerate(rows) for k in range(row.cut, len(row.ids))]
        return 0.7 * total + 0.3 * mx.stack(ce).mean()

    loss_fn = gold.build_uld_loss_fn(options, distill.teacher_context(teacher, None), None, None, 8, 10, chunk_size)
    _agree(loss_fn, reference, student, *batch, view)
    assert loss_fn(student, *batch, view)[1].item() == 2  # eval_loss weighs rows, as the loss does


def test_gold_reads_the_teachers_tokenizer_at_the_teachers_revision(monkeypatch):
    from transformers import AutoTokenizer
    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer

    asked, trainer = [], object.__new__(MLXGOLDTrainer)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name, revision: asked.append((name, revision)) or 1 / 0)
    trainer.args = MLXGOLDConfig(output_dir="o", use_uld_loss=True, teacher_tokenizer_name_or_path="t",
                                 teacher_model_init_kwargs={"revision": "r"})
    for trainer._gkd_teacher in ("t", "other"):
        with pytest.raises(ZeroDivisionError):
            trainer._check_distillation_tokenizers(None, 8, 8)
    assert asked == [("t", "r"), ("t", None)]


def test_cross_rows_share_text_and_bytes():
    ours = _tokenizer("the café and the naïve cat sat there", 280)
    theirs = _tokenizer("a naïve café: the cat, sat. there there there", 275)
    row = gold.gold_row(ours, {"prompt": "the café", "completion": " naïve cat"})
    batch, note = _batch((row.ids, row.cut)), (row.prompt, row.completion, row.ends)
    (read,) = gold.cross_rows(batch, False, [note], ours, theirs, True)
    assert theirs.decode(read.teacher_ids) == "the café naïve cat<eos>"
    assert theirs.decode(read.teacher_ids[:read.teacher_cut]) == "the café"
    (sampled,) = gold.cross_rows(batch, True, None, ours, theirs, True)  # its text comes from its ids, EOS included
    assert sampled.teacher_ids == read.teacher_ids[:-1] + [theirs.eos_token_id] * 2
    assert sampled.ends[:-1] == read.ends[:-1]
    assert [e for _, group in gold.aligned_groups(read.ends, read.teacher_ends) for e in group] == list(range(len(read.teacher_ends)))
    assert gold.cross_rows(batch, False, [None], ours, theirs, True)[0].teacher_ids == []  # a masked row


@pytest.mark.parametrize("chunk_size", [0, 2])
@pytest.mark.parametrize("hybrid", [False, True])
def test_xtoken_reads_the_teacher_through_a_projection(tmp_path, hybrid, chunk_size):
    torch = pytest.importorskip("torch")
    student, teacher, (rows, groups, batch) = _Table(8, 0), _Table(10, 1), _cross_batch()
    weights = np.zeros((8, 10), np.float32)  # student 5 has no teacher token, 6 and 7 share one
    for s, t, w in ((0, 9, 1.0), (1, 3, 0.7), (1, 4, 0.3), (2, 0, 1.0), (3, 5, 0.5), (3, 6, 0.5), (4, 1, 1.0), (6, 2, 0.8), (7, 2, 0.9)):
        weights[s, t] = w
    order = np.argsort(-weights, axis=1, kind="stable")[:, :2]
    kept = np.take_along_axis(weights, order, 1)
    path = tmp_path / "projection.pt"
    torch.save({"indices": torch.tensor(np.where(kept > 0, order, -1)), "likelihoods": torch.tensor(kept)}, path)
    options = gold.XTokenOptions(8, 10, 0, 9, hybrid=hybrid, temperature=2.0, dynamic_scaling=False, kl_weight=0.6,
                                 ce_scale=0.3, uncommon_topk=2)
    view = gold.GOLDView(gold.xtoken_view(rows, batch[0].shape[1], options, 9, chunk_size), None)
    other = mx.softmax(teacher(_batch(*((row.teacher_ids, 0) for row in rows))[0]) / 2.0, axis=-1)
    logs_t = mx.log(other)
    common = [0, 1, 2, 4, 7], [9, 3, 0, 1, 2]

    def reference(logits):
        probs, total = mx.softmax(logits / 2.0, axis=-1), 0.0
        for row, mine, theirs in groups:
            at, there = mx.array(mine) + rows[row].cut - 1, mx.array(theirs) + rows[row].teacher_cut - 1
            t = logs_t[row, there].mean(0)
            if hybrid:
                s, (a, b) = mx.log(probs[row, at]).mean(0), map(mx.array, common)
                rest = -mx.sort(-mx.exp(s[mx.array([3, 5, 6])]))[:2], -mx.sort(-mx.exp(t[mx.array([4, 5, 6, 7, 8])]))[:2]
                total = total + (mx.exp(t[b]) * (t[b] - s[a])).sum() + mx.abs(rest[0] - rest[1]).sum()
            else:
                s = probs[row, at].mean(0) @ mx.array(weights)
                total = total + (mx.exp(t) * (t - mx.log(s / (s.sum() + 1e-10) + 1e-10))).sum()
        logs = nn.log_softmax(logits, axis=-1)
        ce = [-logs[i, k - 1, row.ids[k]] for i, row in enumerate(rows) for k in range(row.cut, len(row.ids))]
        return 0.6 * 4 * total / 4 + 0.3 * mx.stack(ce).mean()

    loss_fn = gold.build_xtoken_loss_fn(options, str(path), distill.teacher_context(teacher, None), None, None, chunk_size)
    _agree(loss_fn, reference, student, *batch, view)
    scaled = gold.build_xtoken_loss_fn(options._replace(dynamic_scaling=True), str(path),
                                       distill.teacher_context(teacher, None), None, None)
    loss, _, stats = scaled(student, *batch, view)
    report = scaled._unsloth_preference_report(stats.tolist())
    assert loss.item() == pytest.approx(2 * report["xtoken/ce_loss"], rel=1e-5) and report["xtoken/num_valid_pairs"] == 2


class _Noisy(_Table):
    def __call__(self, ids):
        return super().__call__(ids) * (1.5 if self.training else 1.0)


@pytest.mark.parametrize("top_k, noisy", [(0, False), (4, False), (4, True)])
def test_iw_opd_weighs_each_tokens_gap_by_the_discrepancy_before_it(top_k, noisy):
    from unsloth_zoo.mlx import iw_opd
    from unsloth_zoo.mlx.grpo import GRPOSampling

    student, teacher, batch = (_Noisy if noisy else _Table)(8, 0), _Table(8, 1), _batch(([1, 2, 3, 4, 5], 2), ([6, 7, 1, 2], 1))
    teacher_of = distill.teacher_context(teacher, None)
    loss_fn = iw_opd.build_iw_opd_loss_fn(
        iw_opd.local_token_log_probs(teacher_of, None, 2.0, 2), None, 2.0, 0.5, 1e-8, 2,
        GRPOSampling(max_tokens=4, temperature=2.0, top_k=top_k) if top_k else None, noisy)
    spans, ids = [(0, range(1, 4)), (1, range(0, 3))], np.array(batch[0])
    theirs = nn.log_softmax(teacher(batch[0]) / 2.0, axis=-1)

    def reference(logits):
        logs, parts = nn.log_softmax(logits / 2.0, axis=-1), []
        quiet = nn.log_softmax(logits / (3.0 if noisy else 2.0), axis=-1)  # what the engine sampled from
        for row, steps in spans:
            own = [logs[row, k, ids[row, k + 1]] for k in steps]
            held = [mx.stop_gradient(quiet[row, k, ids[row, k + 1]]).item() for k in steps]
            if top_k:  # vLLM's log-probs are renormalized over the tokens kept
                best = [np.sort(np.array(mx.stop_gradient(quiet[row, k])))[-top_k:] for k in steps]
                held = [p - np.log(np.exp(b).sum()) if p >= b[0] else p for p, b in zip(held, best)]
            gaps = [theirs[row, k, ids[row, k + 1]].item() - p for k, p in zip(steps, held)]
            total, seen = sum(map(abs, gaps)), 0.0
            for logp, gap in zip(own, gaps):
                parts.append(-logp * gap * (1 + 0.5 * (1 - seen / total)))
                seen += abs(gap)
        return mx.stack(parts).mean()

    _agree(loss_fn, reference, student, *batch, gold.GOLDView(None, True))
    assert student.training
    stats = loss_fn._unsloth_preference_report(loss_fn(student, *batch)[2].tolist())
    assert stats["iw_opd/max_weight"] == pytest.approx(1.5) and 1 < stats["iw_opd/min_weight"] < 1.5


@pytest.mark.parametrize("beta, argmax, tail", [(0.0, False, True), (0.5, False, True), (0.5, False, False), (1.0, True, True)])
def test_iw_opd_jsd_objective_is_taken_over_a_sparse_support(beta, argmax, tail):
    from unsloth_zoo.mlx import iw_opd

    student, teacher, batch = _Table(8, 0), _Table(8, 1), _batch(([1, 2, 3, 4, 5], 2), ([6, 7, 1, 2], 1))
    other, ids = nn.log_softmax(teacher(batch[0]), axis=-1), np.array(batch[0])

    def reference(logits):
        logs, parts = nn.log_softmax(logits, axis=-1), []
        for row, k in ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)):
            s, t = logs[row, k], other[row, k]
            own = int(np.argmax(np.array(mx.stop_gradient(student(batch[0])[row, k])))) if argmax else int(ids[row, k + 1])
            support = mx.array(sorted(({int(mx.argmax(t))} if beta < 1 else set()) | ({own} if beta > 0 else set())))
            s, t = mx.exp(s[support]), mx.exp(t[support])
            if tail:
                s, t = (mx.concatenate([p, 1 - p.sum(keepdims=True)]) for p in (s, t))
            else:
                s, t = s / s.sum(), t / t.sum()
            mix = beta * t + (1 - beta) * s if 0 < beta < 1 else None
            if mix is None:
                parts.append((t * mx.log(t / s)).sum() if beta == 0 else (s * mx.log(s / t)).sum())
            else:
                parts.append(beta * (t * mx.log(t / mix)).sum() + (1 - beta) * (s * mx.log(s / mix)).sum())
        return mx.stack(parts).mean()

    loss_fn = iw_opd.build_top_k_loss_fn(distill.teacher_context(teacher, None), None, None, 1.0, beta, 1, tail, argmax, 4)
    _agree(loss_fn, reference, student, *batch)


def test_iw_opd_rows_follow_trls_collator(monkeypatch):
    from unsloth_zoo.mlx.iw_opd import iw_opd_row
    from unsloth_zoo.mlx.trainer import MLXDistillationTrainer, MLXIWOPDConfig, MLXIWOPDTrainer

    tokenizer = _tokenizer("the café and the naïve cat sat there", 280)
    turns = [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "sat"}]
    prompt, completion = iw_opd_row(tokenizer, turns, None, None)
    assert (tokenizer.decode(prompt), tokenizer.decode(completion)) == ("u:the cat<eos>a:", "sat<eos>")
    assert iw_opd_row(tokenizer, turns[:1], None, None) == (prompt, [])
    assert iw_opd_row(tokenizer, turns, 4, 3) == (prompt[:3], completion[:1])
    config = MLXIWOPDConfig(output_dir="o", max_seq_length=4)
    with pytest.warns(UserWarning, match="almost no room"):
        (row,) = object.__new__(MLXIWOPDTrainer)._distillation_dataset([{"messages": turns[:1]}], tokenizer, config)
    assert row == {"input_ids": [*prompt[:3], tokenizer.eos_token_id], "labels": [-100] * 3 + [-101]}
    tight = MLXIWOPDConfig(output_dir="o", max_seq_length=12, max_completion_length=9)
    (roomy,) = object.__new__(MLXIWOPDTrainer)._distillation_dataset([{"messages": turns[:1]}], tokenizer, tight)
    assert roomy["input_ids"] == [*prompt[:3], tokenizer.eos_token_id]  # 12 tokens hold the prompt and 9 more
    trainer, empty = object.__new__(MLXIWOPDTrainer), {"messages": [turns[0], {"role": "assistant", "content": ""}]}
    (answered,) = trainer._distillation_dataset([empty], tokenizer, config)  # an EOS alone, which is an answer
    monkeypatch.setattr(MLXDistillationTrainer, "_distillation_batch_hook", lambda *_: None)
    batch = mx.array([row["input_ids"], answered["input_ids"]]), None, mx.array([row["labels"], answered["labels"]])
    (_, _, kept, _), _ = trainer._distillation_batch_hook(None, None)(batch, 0)
    assert kept.tolist() == [[-100] * 4, [-100] * 3 + [tokenizer.eos_token_id]]
