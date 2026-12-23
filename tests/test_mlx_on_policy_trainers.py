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

from types import SimpleNamespace

import numpy as np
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
    assert [note for note, *_ in notes._notes.values()] == prompts[1:]  # a stream's note is read once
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
    for temperature, use_vllm, trainer._image_prompts in ((0.005, True, None), (0.7, True, None), (0.005, False, None), (0.005, True, "vision")):
        trainer.args = MLXIWOPDConfig(output_dir="o", use_teacher_server=True, teacher_model_server_url="http://t", use_vllm=use_vllm,
                                      temperature=temperature)
        trainer._build_distillation_loss(None, trainer._distillation_spec(), vocab_size=8, batch_size=1, resident_bytes=0,
                                         system_bytes=1 << 40, student_model=None, teacher_policy=None)
    assert seen == [(0.005, 0.01), (0.7, 0.7), (0.005, None), (0.005, None)]  # a vision student samples on MLX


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


def _self_distilled(mode, chunk_size=2, **options):
    from unsloth_zoo.mlx import self_distill

    fields = dict(mode=mode, alpha=1.0 if mode == "sampled_token" else 0.3, top_k=3, add_tail=False, is_clip=None, temperature=2.0)
    settings = self_distill.SelfDistillation(**{**fields, **options})
    teacher = _Table(8, 1)
    loss_fn = self_distill.build_self_distillation_loss_fn(settings, lambda model: distill.teacher_context(teacher, None)(model),
                                                           None, "sdft", chunk_size)
    rows, prompts = [([1, 2, 3, 4, 5], 2), ([6, 7, 1], 1)], [[7, 1, 2], [6, 5, 4, 3]]
    ids, _, _ = _batch(*rows)
    view_ids, _, _ = _batch(*((prompt + row[cut:], 0) for prompt, (row, cut) in zip(prompts, rows)))
    view = self_distill.TeacherView(view_ids, np.array([3, 4]), np.array([True, True]))
    lengths = mx.array([[cut, len(row)] for row, cut in rows])
    return loss_fn, teacher, view, (ids, lengths, None, mx.array([1.0, -0.5]), mx.array([True, True]))


@pytest.mark.parametrize("mode, options", [
    ("sampled_token", {}), ("full_logits", {}), ("topk_logits", {}), ("topk_logits", {"add_tail": True}),
    ("full_logits", {"is_clip": 1.1}), ("full_logits", {"skip": 1}),
])
def test_self_distillation_reads_the_teachers_own_prompt(mode, options):
    student = _Table(8, 0)
    loss_fn, teacher, view, batch = _self_distilled(mode, **options)
    ids, logs_t = np.array(batch[0]), nn.log_softmax(teacher(view.inputs) / 2.0, axis=-1)
    old = nn.log_softmax(student(batch[0]) / 2.0, axis=-1) - 0.2  # the clip's ratio is e^0.2
    old = mx.take_along_axis(old[:, :-1], batch[0][:, 1:, None], axis=-1)[..., 0] if "is_clip" in options else None
    skip = options.get("skip", 0)

    def reference(logits):
        logs, means = nn.log_softmax(logits / 2.0, axis=-1), []
        for row, start, end, shift in ((0, 2, 5, 1), (1, 1, 3, 3)):
            parts = []
            for k in range(start + skip, end):
                s, t = logs[row, k - 1], logs_t[row, k - 1 + shift]
                if mode == "sampled_token":
                    s, t = s[ids[row, k]], t[ids[row, k]]
                    parts.append(mx.stop_gradient(s - t) * s)
                    continue
                if mode == "topk_logits":
                    top = mx.argsort(-mx.stop_gradient(s))[:3]
                    s, t = mx.exp(s[top]), mx.exp(t[top])
                    if options:
                        s, t = (mx.concatenate([p, 1 - p.sum(keepdims=True)]) for p in (s, t))
                    s, t = mx.log(s / s.sum()), mx.log(t / t.sum())
                mix = mx.logaddexp(s + np.log(0.7), t + np.log(0.3))
                parts.append((0.3 * mx.exp(t) * (t - mix) + 0.7 * mx.exp(s) * (s - mix)).sum())
            means.append(mx.stack(parts).mean())
        return mx.stack(means).mean() * min(np.exp(0.2), options.get("is_clip", 9.0)) ** ("is_clip" in options)

    _agree(loss_fn, reference, student, *batch, old, view)


def test_sdpo_mixes_a_clipped_policy_term_with_distillation_of_active_rows():
    from unsloth_zoo.mlx.trainer import MLXSDPOConfig, grpo_objective

    config = MLXSDPOConfig(output_dir="o", per_device_train_batch_size=2, num_generations=2, distillation_weight=0.25)
    student = _Table(8, 0)
    loss_fn, teacher, view, batch = _self_distilled("full_logits", policy=grpo_objective(config), weight=0.25)
    alone = _self_distilled("full_logits")[0]
    view = view._replace(active=np.array([False, True]))
    logs = nn.log_softmax(student(batch[0]) / 2.0, axis=-1)
    ids = np.array(batch[0])
    old = mx.zeros((2, 4)) + mx.take_along_axis(logs[:, :-1], batch[0][:, 1:, None], axis=-1)[..., 0] - 0.4
    old = old.at[1, 3].add(-100)  # a reused rollout's cover positions outside the completion, here with a negative advantage

    def reference(logits):
        new, parts = nn.log_softmax(logits / 2.0, axis=-1), []
        for row, steps, advantage in ((0, range(1, 4), 1.0), (1, range(0, 2), -0.5)):
            for k in steps:
                ratio = mx.exp(new[row, k, ids[row, k + 1]] - old[row, k])
                parts.append(-mx.minimum(ratio * advantage, mx.clip(ratio, 1 - config.epsilon, 1 + (
                    config.epsilon if config.epsilon_high is None else config.epsilon_high)) * advantage))
        return 0.75 * mx.stack(parts).mean() + 0.25 * alone(
            _Given(logits), *batch[:4], mx.array([False, True]), old, view._replace(active=np.array([True, True])))[0]

    _agree(loss_fn, reference, student, *batch, old, view)


class _Given(nn.Module):
    """A model whose logits are already known."""

    def __init__(self, logits):
        super().__init__()
        object.__setattr__(self, "logits", logits)

    def __call__(self, ids):
        return self.logits


def test_self_distillation_prompts_keep_one_bos():
    from unsloth_zoo.mlx.self_distill import prompt_ids

    tokenizer = SimpleNamespace(bos_token="^", encode=lambda text, add_special_tokens: list(b"^" * add_special_tokens + text.encode()))
    assert prompt_ids(tokenizer, "a") == prompt_ids(tokenizer, "^a") == tuple(b"^a")


def test_sdpo_teacher_prompts_hold_a_groups_success_and_feedback():
    from unsloth_zoo.mlx import self_distill
    from unsloth_zoo.mlx.trainer import MLXSDPOConfig

    plan = self_distill.SDPOPlan.__new__(self_distill.SDPOPlan)
    plan.options = MLXSDPOConfig(output_dir="o", per_device_train_batch_size=2, num_generations=2, include_environment_feedback=True)
    plan.num_generations, plan.scale_rewards, plan._reward_weights, plan.pad_id = 2, "group", [1.0, 0.5], 0
    values = {}
    plan._record, plan._decode = values.__setitem__, lambda ids: "".join(map(chr, ids))
    plan._tokenizer = SimpleNamespace(encode=lambda text, **_: [ord(c) for c in text], bos_token=None)
    rewards = np.array([[1.0, 0.0], [0.0, 0.0], [0.2, np.nan], [0.0, 0.4]], np.float32)
    advantages, _ = plan._group_advantages(rewards)
    assert advantages[0] == pytest.approx(0.5 / (np.std([1.0, 0.0], ddof=1) + 1e-4)) and advantages[2] == pytest.approx(0, abs=1e-5)
    rows = [{"prompt": "Q"}, {"prompt": "Q"}, {"prompt": "R"}, {"prompt": "R", "privileged_context": "bad"}]
    contexts, active = plan._teacher_prompts([0, 0, 1, 1], rows, [[72, 105, 0], [111], [112], [113]])
    texts = ["".join(map(chr, ids)) for ids in contexts]
    assert active.tolist() == [False, True, False, True]  # a success does not teach itself
    assert texts[0] == "Q" and texts[2] == "R" and "Correct solution:\n\nHi\n" in texts[1] and "\n\nbad\n" in texts[3]
    chat = [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "It is "}]
    assert plan._reward_inputs([chat], ["4"]) == ([chat], [[{"role": "assistant", "content": "4"}]])
    assert plan._reward_inputs(["2+2"], ["4"]) == (["2+2"], ["4"])
    assert values["self_distillation/success_group_fraction"] == 0.5 and values["self_distillation/feedback_used_fraction"] == 0.25


def test_sdpo_judges_as_trl_and_refuses_streams(monkeypatch):
    from datasets import Dataset

    from unsloth_zoo.mlx import grpo, trainer as trainers

    def built(self, train, held, *, args, reward_funcs):
        self.args, self.reward_funcs, self.train_dataset, self.eval_dataset = args, reward_funcs, train, held
        self.model, self.tokenizer, self._is_vlm = None, None, False

    with pytest.raises(ValueError, match="whole groups"):  # however the evaluation came about
        grpo.create_grpo_eval_plan(None, None, batch_size=3, num_generations=2, sampling=None, max_seq_length=8)
    monkeypatch.setattr(trainers.MLXGRPOTrainer, "__init__", built)
    monkeypatch.setattr(trainers, "create_grpo_eval_plan", lambda *_, **__: SimpleNamespace(with_old_logps=False))
    judge, own = object.__new__(grpo._RewardModel), SimpleNamespace(template_kwargs="its own")
    rows, splits = Dataset.from_list([{"prompt": "a"}] * 2), {"a": [{"prompt": "b"}]}
    for clip, iterations, scored in ((0.5, 2, True), (2.0, 2, False), (0.5, 1, False)):
        config = trainers.MLXSDPOConfig(output_dir="o", per_device_train_batch_size=4, num_generations=2, distillation_is_clip=clip,
                                        num_iterations=iterations, chat_template_kwargs={"style": 1})
        trainer = trainers.MLXSDPOTrainer(rows, splits, args=config, reward_funcs=[judge, own])
        assert trainer.train_dataset is rows and trainer.eval_dataset is splits
        assert judge.template_kwargs == {"style": 1} and own.template_kwargs == "its own"
        assert trainer._create_grpo_eval_plan(None, 2).with_old_logps is scored  # TRL caps the ratio of 1 at a clip below it
    planned = []
    for trainer.args.eval_steps in (0, 5):
        trainer._static_cadence_enabled = lambda _: True
        planned.append(trainer._plans_eval())
    assert planned == [False, True] and trainers.MLXGRPOTrainer._plans_eval(None)
    with pytest.raises(ValueError, match="its own length"):
        trainers.MLXSDPOTrainer(rows.to_iterable_dataset(), None, args=config, reward_funcs=[judge])


def test_sdft_prompts_and_config_checks():
    from unsloth_zoo.mlx import grpo
    from unsloth_zoo.mlx.self_distill import sdft_teacher_ids
    from unsloth_zoo.mlx.trainer import MLXSDFTConfig, MLXSDFTTrainer

    tokenizer = _tokenizer("the café and the naïve cat sat there", 280)
    turns = [{"role": "user", "content": "the cat"}]
    config = MLXSDFTConfig(output_dir="o", per_device_train_batch_size=2, num_generations=2)
    (ids,) = sdft_teacher_ids(tokenizer, [{"prompt": turns, "privileged_context": "a fact"}], config)
    assert tokenizer.decode(ids) == "u:the cat\n\na fact<eos>a:"
    with pytest.raises(ValueError, match="end with a user message"):
        sdft_teacher_ids(tokenizer, [{"prompt": [{"role": "assistant", "content": ""}], "privileged_context": "x"}], config)
    for bad, match in (({"beta": 0.1}, "unexpected arguments: beta"), ({"distillation_mode": "sampled_token"}, "distillation_alpha=1.0"),
                       ({"num_generations": 3}, "divisible"), ({"use_teacher_server": True}, "NCCL"), ({"teacher_model_kind": "x"}, "one of"),
                       ({"temperature": 0.0}, "temperature must be positive")):
        with pytest.raises((TypeError, ValueError, NotImplementedError), match=match):
            MLXSDFTConfig(output_dir="o", per_device_train_batch_size=2, **{"num_generations": 2, **bad})
    trainer = object.__new__(MLXSDFTTrainer)
    trainer._grpo_vllm = True  # the model has an engine
    vllm = {"temperature": 0, "frequency_penalty": 0.2, "max_tokens": 5, "stop_token_ids": [3]}
    for use_vllm, options in ((False, {"do_sample": False}), (True, vllm)):
        trainer.args = MLXSDFTConfig(output_dir="o", num_generations=8, gradient_accumulation_steps=8, per_device_train_batch_size=1,
                                     top_p=0.5, use_vllm=use_vllm, generation_kwargs=options)
        greedy = trainer._grpo_sampling()
        assert mx.argmax(grpo.hf_logits_filter(greedy, mx.array([[2.0, 2.0, 0.0]]))).item() == 0  # one of a tie
        params = trainer._grpo_vllm_params(SimpleNamespace(stop_ids=(2,)))
        assert greedy.max_tokens == (5 if use_vllm else trainer.args.max_completion_length)
        assert [params[k] for k in ("temperature", "frequency_penalty", "stop_token_ids")] == [0, 0.2, [2, 3]] if use_vllm else params is None
        assert trainer.args.per_device_eval_batch_size == 8  # one whole group
    trainer.args = MLXSDFTConfig(output_dir="o", num_generations=2, per_device_train_batch_size=2, use_vllm=True,
                                 max_seq_length=len(ids) + 5, generate_from_teacher=True, generation_kwargs={"ignore_eos": True})
    trainer.tokenizer, rows = tokenizer, [{"prompt": turns, "privileged_context": "a fact"}] * 2
    plan = trainer._with_teacher(SimpleNamespace(_max_tokens=[9, 3], stop_ids=(2,)), rows)
    assert plan._max_tokens == [5, 3] and trainer._grpo_vllm_params(plan)["stop_token_ids"] == []
    class Params:  # vLLM's SamplingParams
        def __init__(self, stop_token_ids=None, ignore_eos=False, top_p=1.0):
            self.stop_token_ids, self.ignore_eos, self.top_p = stop_token_ids, ignore_eos, top_p

    trainer.args.vllm_sampling_params = Params([2], True, 0.9)
    trainer.args.generation_kwargs = {"stop_token_ids": [43], "temperature": 0}
    params = trainer._grpo_vllm_params(plan)
    assert [params[k] for k in ("stop_token_ids", "temperature", "top_p")] == [[2, 43], 0, 1]  # the caller's stop, though an EOS
    trainer.args.vllm_sampling_params = Params(None, True)
    params = trainer._grpo_vllm_params(plan)
    assert params["ignore_eos"] and params["stop_token_ids"] == [43]  # no EOS of the model's either
    trainer.args.max_seq_length = len(ids)
    with pytest.raises(ValueError, match="no room to generate"):
        trainer._with_teacher(SimpleNamespace(_max_tokens=[9, 3]), rows)
    for tokens, truncated in (([7, 2, 8, 2], False), ([7, 2, 8], True)):  # through an EOS, which still ends a whole one
        assert grpo.cut_completion(tokens, "length", eos_id=(2,), pad_id=0, whole=True) == (tokens, truncated)
    rows = [{"prompt": "a", "source": "x"}, {"prompt": "b"}]  # no reward function reads the uneven column
    assert grpo.calculate_rewards([], rows, prompts=[], completions=[], completion_ids=[], trainer_state=None).shape == (2, 0)


@pytest.mark.parametrize("candidate_k", [None, 3])
def test_qat_distill_mixes_the_labels_with_a_tempered_divergence(candidate_k):
    student, teacher, batch = _Table(8, 0), _Table(8, 1), _batch(([1, 2, 3, 4, 5], 2), ([6, 7, 1, 2], 1))
    spec = _spec(beta=0.0, loss_temperature=2.0, ce_weight=0.4, candidate_k=candidate_k, chunk_size=2)
    other = teacher(batch[0]) / 2.0

    def reference(logits):
        logs, parts = nn.log_softmax(logits, axis=-1), []
        for row, k in ((0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)):
            top = mx.argsort(-other[row, k])[:candidate_k or 8]
            s, t = nn.log_softmax(logits[row, k][top] / 2.0), nn.log_softmax(other[row, k][top])
            parts.append(-0.4 * logs[row, k, batch[0][row, k + 1]] + 0.6 * (mx.exp(t) * (t - s)).sum())
        return mx.stack(parts).mean()

    _agree(_gkd_loss(teacher, spec, 8), reference, student, *batch)


def test_qat_distill_config_and_teacher(monkeypatch, tmp_path):
    from unsloth_zoo.mlx.qat import check_qat_teacher, parse_qat_distill, resolve_qat_distill

    dense, mixed = (nn.Sequential(nn.Linear(64, 64), nn.Embedding(8, 64)) for _ in range(2))
    nn.quantize(mixed, class_predicate=lambda path, _: path.endswith("1"))
    check_qat_teacher(dense)
    for quantized in (mixed, None):
        with pytest.raises(ValueError, match="its teacher is quantized"):
            check_qat_teacher(quantized)

    monkeypatch.delenv("UNSLOTH_QAT_DISTILL", raising=False)
    assert parse_qat_distill(None) is None and parse_qat_distill(0.5)["coef"] == 0.5 and parse_qat_distill({"candidate_k": "8"})["candidate_k"] == 8
    monkeypatch.setenv("UNSLOTH_QAT_DISTILL", "coef=0.4,candidate_k=8")
    assert {k: parse_qat_distill(None)[k] for k in ("coef", "candidate_k", "beta")} == {"coef": 0.4, "candidate_k": 8, "beta": 0.0}
    for bad in ({"coef": 2.0}, {"temperature": 0.0}, {"candidate_k": 1.5}, {"nope": 1}):
        with pytest.raises((TypeError, ValueError)):
            parse_qat_distill(bad)
    (tmp_path / "config.json").write_text("{}")
    model = SimpleNamespace(_src_path=str(tmp_path), _unsloth_quantized_source="runtime")
    assert resolve_qat_distill(model, True, "int4")["teacher"] == str(tmp_path)
    (tmp_path / "config.json").write_text('{"quantization": {"bits": 4}}')
    assert resolve_qat_distill(model, 0.0, "int4") is None
    for given, scheme, match in ((True, "int4", "16-bit weights"), (True, None, "pass qat_scheme too")):
        with pytest.raises(ValueError, match=match):
            resolve_qat_distill(model, given, scheme)


def _tool_loop(monkeypatch, tools, closes=True, **options):
    import sys

    from unsloth_zoo.mlx.tool_loop import ToolLoop

    def parse(_tokenizer, ids, prefix, tools):
        text = "".join(map(chr, ids))
        call = {"type": "function", "function": {"name": text[1:-1], "arguments": {}}}
        return {"tool_calls": [call]} if text[0] == "!" else {}

    monkeypatch.setitem(sys.modules, "trl.chat_template_utils", SimpleNamespace(
        add_response_schema=lambda t: t, get_training_chat_template=None, parse_response=parse,
        is_chat_template_prefix_preserving=lambda t: True, supports_tool_calling=lambda t: True))

    def render(messages, add_generation_prompt, tokenize, **_):
        text = "".join(f"{m['role'][0]}{m['content']}" + "$\n" * (closes or "tool_calls" not in m) for m in messages)
        text += "a" * add_generation_prompt
        return [ord(c) for c in text] if tokenize else text

    tokenizer = SimpleNamespace(eos_token_id=ord("$"), response_template="", apply_chat_template=render,
                                encode=lambda text, **_: [ord(c) for c in text],
                                decode=lambda ids: "".join(map(chr, ids)))
    return ToolLoop(tokenizer, tools, **{"max_completion_length": 40, **options})


def test_tool_results_extend_a_completion_and_are_not_trained_on(monkeypatch):
    def add():
        return 3

    loop, asked = _tool_loop(monkeypatch, [add]), []
    answers = iter(["!gone$", "yes$"])

    def generate(rows, budgets, turn):
        asked.append((dict(budgets), turn))
        return {row: [ord(c) for c in next(answers)] for row in rows}

    text = lambda s: [ord(c) for c in s]  # noqa: E731
    completions, masks = loop.run({0: text("P"), 1: text("Q")}, {0: text("!add$"), 1: text("ok$")}, generate, 99)
    result, missing = "\nt3$\na", "\nt{'error': 'Tool gone not found.'}$\na"
    room = 40 - len("!add$" + result)
    assert "".join(map(chr, completions[1])) == "ok$" and masks[1] == [1] * 3
    assert "".join(map(chr, completions[0])) == "!add$" + result + "!gone$"  # the second result does not fit
    assert masks[0] == [1] * 5 + [0] * len(result) + [1] * 6 and asked == [({0: room}, 1)]
    assert (loop.calls, loop.failures) == (2, 1)
    loop, answers = _tool_loop(monkeypatch, [add], max_completion_length=99), iter(["!gone$", "yes$"])
    completions, _ = loop.run({0: text("P")}, {0: text("!add$")}, generate, 99)
    assert "".join(map(chr, completions[0])) == "!add$" + result + "!gone$" + missing + "yes$"
    capped = _tool_loop(monkeypatch, [add], max_iterations=0).run({0: text("P")}, {0: text("!add$")}, None, 99)
    assert capped[0] == {0: text("!add$")}


@pytest.mark.parametrize("closes, suffix", [(True, "\nt3$\na"), (False, "t3$\na")])
def test_a_tool_result_follows_the_call_itself(monkeypatch, closes, suffix):
    def add():
        return 3

    loop = _tool_loop(monkeypatch, [add], closes=closes)  # Gemma 4 writes no EOS after a call
    ids, _ = loop._suffix([{"role": "tool", "name": "add", "content": "3"}], [])
    assert "".join(map(chr, ids)) == suffix


def test_a_tools_image_joins_its_row_before_the_next_sample(monkeypatch):
    loop, text = _tool_loop(monkeypatch, [look := lambda: [{"type": "image", "image": "new"}, {"type": "image_url", "image_url": "too"}]], max_completion_length=200), "!<lambda>$"
    loop.vision = SimpleNamespace(encode=lambda text, images: SimpleNamespace(ids=[ord(c) for c in text]),
                                  extended=lambda prompt, ids, text, shown: (*prompt, *shown))
    images, seen, rows = {0: ("old",)}, [], ({0: [ord("P")]}, {0: [ord(c) for c in text]})
    loop.run(*rows, lambda *_: seen.append(images[0]) or {0: [ord("$")]}, 999, images)
    assert look and seen == [("old", "new", "too")]
    names, _ = _tool_loop(monkeypatch, [lambda: ["Rome", "Oslo"]], max_completion_length=200).run(*rows, lambda *_: {0: []}, 999)
    assert "t['Rome', 'Oslo']" in "".join(map(chr, names[0]))
    for kind, match in (("image", "takes a vision student"), ("image_url", "takes a vision student"), ("input_audio", "audio or video")):
        loop._named["<lambda>"] = lambda kind=kind: [{"type": kind, "image": "new"}]
        with pytest.raises(ValueError, match=match):
            loop.run(*rows, None, 999)


def test_tools_read_the_chat_template_of_a_processor(monkeypatch):
    from unsloth_zoo.mlx.trainer import MLXDistillationConfig, MLXDistillationTrainer

    seen = []
    monkeypatch.setattr("unsloth_zoo.mlx.tool_loop.ToolLoop", lambda tokenizer, *_: seen.append(tokenizer.chat_template) or 1 / 0)
    own = {"args": MLXDistillationConfig(output_dir="o", chat_template="{{ 'own' }}")}
    for given, options in (("T", {}), (None, {"processor": SimpleNamespace(chat_template="T")}), ("T", own)):
        tokenizer = _tokenizer("ab", 260)
        tokenizer.chat_template = None
        with pytest.raises(ZeroDivisionError):
            MLXDistillationTrainer(None, SimpleNamespace(tokenizer=tokenizer, chat_template=given), tools=[print], **options)
    assert seen == ["T", "T", "{{ 'own' }}"]


def test_async_tools_are_refused(monkeypatch):
    async def look():
        pass

    with pytest.raises(ValueError, match="Async tools"):
        _tool_loop(monkeypatch, [look])


def test_image_prompts_keep_their_token_marks_over_a_longer_row(monkeypatch):
    from PIL import Image

    from unsloth_zoo.mlx.distill_vision import ImagePrompt, ImagePrompts, check_vision_teacher, row_images
    from unsloth_zoo.mlx.trainer import MLXDistillationTrainer

    prompts = ImagePrompts(SimpleNamespace(tokenizer=lambda: None), {"image_token_id": 9, "vision_start_token_id": 8})
    marks, pixels, rendered = np.array([[0, 1, 1]]), np.ones((2, 3)), []
    prompt = ImagePrompt((5, 9, 9), "x", ("image",), {"token_type_ids": marks, "pixel_values": pixels})
    longer = prompts.extended(prompt, [5, 9, 9, 6, 9, 7])  # a tool's image token is marked too
    assert longer.inputs["token_type_ids"].tolist() == [[0, 1, 1, 0, 1, 0]] and longer.inputs["pixel_values"] is pixels
    prompts.tokenizer = SimpleNamespace(encode=lambda text, **_: [int(c) for c in text])
    monkeypatch.setattr("unsloth_zoo.mlx.distill_vision._encode_grpo_text", lambda _, text, images, __: (tuple(map(int, text)), text, images, {}))
    assert prompts.encode("59", ("image",)).ids == (5, 9) and prompts.unsampled() == [9, 8]
    with pytest.raises(ValueError, match="no image token"):
        prompts.encode("56", ("image",))
    monkeypatch.setattr(prompts, "encode", lambda text, images: ImagePrompt((), text, images, {"pixel_values": len(images)}))
    assert prompts.extended(prompt, [5, 9, 9, 6, 9, 7], "y", ("new",)) == ((5, 9, 9), "xy", ("image", "new"), {"pixel_values": 2})
    old, new, more = (Image.new("RGB", (8, 8), color) for color in ("red", "green", "blue"))
    seen = [{"role": "tool", "content": [{"type": "image", "image": old}]}, {"role": "user", "content": "now"}]
    assert row_images({"prompt": seen, "images": [new, more]}) == (old, new, more) and row_images({"prompt": seen}) == (old,)
    monkeypatch.setattr("unsloth_zoo.mlx.distill_vision._chat_template", lambda _, turns, **options: rendered.append((turns, options["kwargs"])) or "")
    row = {"prompt": seen, "images": [new, more], "chat_template_kwargs": {"enable_thinking": False}}
    assert prompts.render(row, seen) == "" and prompts.render(row, seen, [{"role": "assistant", "content": "ok"}]) == ("", "")
    assert [options for _, options in rendered] == [{}, {"enable_thinking": False}, {"enable_thinking": False}]
    assert [part["type"] for turn in rendered[0][0] for part in turn["content"]] == ["image", "image", "image", "text"]
    for images, match in (([new, more], "no place for 1"), ([], "marks more")):
        with pytest.raises(ValueError, match=match):
            row_images({"prompt": [{"role": "user", "content": [{"type": "image"}]}], "images": images})
    assert row_images({"prompt": "text"}) == () and row_images({"prompt": "text", "image": "one", "images": []}) == ("one",)
    model = lambda kind, **more: SimpleNamespace(config={"model_type": kind}, **more)  # noqa: E731
    for teacher, match in ((model("a"), "both student and teacher"), (model("b", _is_vlm_model=True), "cannot read the images")):
        with pytest.raises(ValueError, match=match):
            check_vision_teacher(model("a", _is_vlm_model=True), teacher, False)
    for kind, crosses in (("b", True), ("a_moe", False)):
        check_vision_teacher(model("a", _is_vlm_model=True), model(kind, _is_vlm_model=True), crosses)
    (trainer := object.__new__(MLXDistillationTrainer)).__dict__.update(model=model("a", _is_vlm_model=True), _image_prompts=prompts)
    with pytest.raises(ValueError, match="both student and teacher"):  # an image a tool returned to a text teacher
        trainer._vision_batch(model("a"), (None, None), [prompt])
    own, given = SimpleNamespace(image_processor=1, tokenizer=lambda: None, chat_template="t"), {"processor": lambda: None}  # a tokenizer
    trainer._take_processor(SimpleNamespace(_processor=own), None, SimpleNamespace(vlm_chat_template=None, compile_mode="auto"), (), given)
    assert given["processor"] is own and trainer._image_prompts.processor is own


def test_hidden_state_scoring_keeps_qwen3s_deepstack_features_in_eval_mode():
    from mlx_vlm.models.base import InputEmbeddingsFeatures
    from unsloth_zoo.mlx import compile as mc, utils

    seen, levels = mx.array([[False, True, True]]), [mx.ones((2, 4)), mx.zeros((2, 4))]
    embed = mc._qwen3_batch_embedding_adapter(lambda *_, **__: InputEmbeddingsFeatures(mx.zeros((1, 3, 4)), None, seen, levels))
    features = embed(SimpleNamespace(training=False))
    assert utils._unpack_embed_result(features, None)[1]["deepstack_visual_embeds"] is levels
    assert features.to_dict()["deepstack_visual_embeds"] is None  # a generation prompt carries the compact state instead


def test_a_vision_students_plain_prompt_keeps_its_bos():
    from unsloth_zoo.mlx.distill_vision import ImagePrompts
    from unsloth_zoo.mlx.trainer import MLXDistillationTrainer

    # as Llama's, it reads text after a BOS it is given ("^") otherwise than after the BOS it adds
    tokenizer = SimpleNamespace(bos_token="^", decode=lambda ids, **_: "^" * len(ids), encode=lambda text, add_special_tokens:
                                [ord("^")] * add_special_tokens + [ord(c) for c in (text.upper() if "^" in text else text)])
    vars(trainer := object.__new__(MLXDistillationTrainer)).update(_tool_loop=None, _row_notes=distill.RowNotes(), _image_prompts=ImagePrompts(SimpleNamespace(tokenizer=tokenizer), {}))
    trainer._image_prompts.tokenizer = tokenizer
    (row,) = trainer._distillation_dataset([{"prompt": "ab"}], None, SimpleNamespace(max_seq_length=9, max_completion_length=2, streaming=False))
    assert row["input_ids"][:-1] == [ord(c) for c in "^ab"]
    assert trainer._image_prompts.plain("ab", ()).text == trainer._image_prompts.plain("^ab", ()).text == "^ab"


def test_streamed_image_rows_without_room_are_not_held():
    from unsloth_zoo.mlx.trainer import MLXDistillationTrainer

    vars(trainer := object.__new__(MLXDistillationTrainer)).update(_tool_loop=None, _row_notes=distill.RowNotes())
    trainer._image_prompts = SimpleNamespace(render=lambda row, prompt: prompt, plain=lambda text, images: SimpleNamespace(ids=text, text=text))
    with pytest.warns(UserWarning, match="streamed prompt"):
        list(trainer._distillation_dataset(iter([{"prompt": "abcd"}, {"prompt": "abc"}]), None, SimpleNamespace(max_seq_length=4, streaming=True)))
    assert [note[0] for note, *_ in trainer._row_notes._notes.values()] == ["abc"]
    trainer._skip_batch(iter([(None, None, mx.array([[-100, 1]]))]))  # nor one whose batch a resume skips
    trainer._skip_batch(iter([(None, None, None)]))
    assert not trainer._row_notes._notes
    (row,) = trainer._distillation_dataset(iter([{"prompt": "abc"}]), None, SimpleNamespace(max_seq_length=4, streaming=False))
    for _ in range(2):  # read into a list, a stream's rows serve every epoch
        assert trainer._row_notes.drop([row["labels"]])[0][0] == "abc"


def test_image_prompts_carry_earlier_tool_turns():
    from unsloth_zoo.mlx.grpo import _trl_multimodal_messages

    call = {"role": "assistant", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]}
    turns = _trl_multimodal_messages([{"role": "user", "content": "see"}, call, {"role": "tool", "content": "a cat"}], 1)
    assert turns[0]["content"] == [{"type": "image"}, {"type": "text", "text": "see"}]
    assert turns[1] == call and turns[2] == {"role": "tool", "content": [{"type": "text", "text": "a cat"}]}


def test_gold_image_rows_encode_the_completion_after_the_prompt(monkeypatch):
    from PIL import Image

    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer, MLXSDFTConfig, MLXSDFTTrainer, MLXTrainer, _chatml_rows

    seen, tokenizer = [], _tokenizer("the café and the naïve cat sat there", 280)
    clip = [{"role": "user", "content": [{"type": "audio", "audio": "a"}]}]
    asked = {"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (8, 8))}, {"type": "text", "text": "what"}]}
    for media in ({"pixel_values": 0}, {"images": ["a"]}, {"messages": clip}, {"conversations": [{"from": "user", "value": asked["content"]}]}):
        with pytest.raises(ValueError, match="holds images"):
            _chatml_rows([{"input_ids": [1, 2], "labels": [-100, 2], **media}], tokenizer)
    pair, table = {"prompt": "a", "completion": "b"}, __import__("datasets").Dataset.from_list
    assert list(_chatml_rows(table([pair]), tokenizer)) == [pair]
    with pytest.raises(ValueError, match="holds images"):  # left to SFT's preparation, which would drop the image
        _chatml_rows(table([{**pair, "prompt": [{"role": "user", "content": [{"type": "image", "image": "a"}]}]}]), tokenizer)
    for media in ({"audio": "a"}, {"video": "a"}, {"prompt": clip}, {"completion": [asked]}, {"image_url": "a"}, {"prompt": [{"value": asked["content"]}]}):
        with pytest.raises((NotImplementedError, ValueError), match="media in completions|not read there"):
            gold.row_images({"prompt": "a", **media})
    images = SimpleNamespace(
        tokenizer=tokenizer, render=lambda row, prompt, completion: (f"<{len(row['images'])}>the", "a:" + completion[0]["content"]),
        encode=lambda text, held: seen.append(held) or SimpleNamespace(ids=(1, 2, 3)))
    gold.image_gold_row(images, {"images": [], "messages": [asked, {"role": "assistant", "content": "naïve cat"}]})
    assert seen == [(asked["content"][0]["image"],)]  # an image inside the messages is read
    vars(text := object.__new__(MLXGOLDTrainer)).update(_image_prompts=None)
    turns = {"conversations": [{"from": "user", "value": asked["content"]}, {"from": "assistant", "value": "a"}]}
    for row in ({"messages": [asked]}, turns):  # and refused where images are
        with pytest.raises(ValueError, match="holds images"):
            text._distillation_dataset([row], tokenizer, MLXGOLDConfig(output_dir="o"))
    turn, staged = [{"role": "user", "content": "the cat"}], {}
    with monkeypatch.context() as patched, pytest.raises(ZeroDivisionError):
        patched.setattr(MLXTrainer, "__init__", lambda self, _model, _tokenizer, *rows, **_: staged.update(zip(("train", "eval"), rows)) or 1 / 0)
        MLXGOLDTrainer(None, tokenizer, *[[{"prompt": turn, "completion": []}]] * 2, args=MLXGOLDConfig(output_dir="o", lmbda=1.0))
    ((train,), (held,)) = staged.values()
    assert tokenizer.decode(train["input_ids"]) == "u:the cat<eos>a:<eos>" and train["labels"][-2] == -100  # sampled from its end
    assert set(held["labels"]) == {-100}  # an evaluation row is not, and has nothing to score
    for crosses in (False, True):  # its note rides on the marker
        text.args, text._row_notes, text._gold_cross = MLXGOLDConfig(output_dir="o", lmbda=0.5, use_uld_loss=crosses), distill.RowNotes(), None
        text.tokenizer, text._recorded_sampler = tokenizer, lambda sampler, mode: sampler
        (open_row,) = text._distillation_dataset([{"prompt": turn, "completion": []}], tokenizer, text.args)
        ids, labels = mx.array([open_row["input_ids"]]), mx.array([open_row["labels"]])
        start = len(tokenizer.encode("u:the cat<eos>a:", add_special_tokens=False))
        for drawn in (True, False):  # sampled from its end; an off-policy step has nothing to score
            seen = []
            hook = text._distillation_batch_hook(lambda batch, *_: seen.append(np.array(batch[2])) or (batch, drawn), None)
            got = np.array(hook((ids, mx.array([[0, ids.shape[1]]]), labels), 0)[0][2])
            assert np.flatnonzero(seen[0][0] != -100).tolist() == [start] and (got == -100).all() == (not drawn)
    text._recorded_sampler, text._notes_rows = lambda *_: None, lambda args: False
    assert text._distillation_batch_hook(None, None, "eval")((ids, mx.array([[0, 2]]), None), 0)[0][2] is None  # ids without labels
    trainer = object.__new__(MLXSDFTTrainer)
    trainer.args = MLXSDFTConfig(output_dir="o", num_generations=2, per_device_train_batch_size=2)
    trainer.model = SimpleNamespace(_config={"eos_token_id": 3})  # its plans stop where it says
    assert trainer._plan_options()["model"] is trainer.model
    with pytest.raises(ValueError, match="holds images"):
        trainer._plan_options()["encode"]({"prompt": [asked]})
    row = {"prompt": [], "images": ["a", "b"], "completion": [{"role": "assistant", "content": "naïve cat"}]}
    got = gold.image_gold_row(images, row)
    assert (got.ids[:3], got.cut, got.prompt, got.completion) == ([1, 2, 3], 3, "<2>the", "naïve cat")
    assert tokenizer.decode(got.ids[3:]) == "a:naïve cat" and got.ends[-1] == len("a:naïve cat".encode())
    assert gold.image_gold_row(images, row, 5).ids == got.ids[:5]  # the start is kept
    slow = SimpleNamespace(encode=tokenizer.encode, convert_ids_to_tokens=tokenizer.convert_ids_to_tokens)  # as ERNIE 4.5 VL's
    assert gold.image_gold_row(SimpleNamespace(**{**vars(images), "tokenizer": slow}), row).ids == got.ids
    with pytest.raises(ValueError, match="leaves no completion"):
        gold.image_gold_row(images, row, 3)
    unanswered = SimpleNamespace(tokenizer=tokenizer, render=lambda *_: ("the", ""), encode=images.encode)
    bare = gold.image_gold_row(unanswered, {**row, "completion": []}, 9)
    assert (bare.cut, bare.ids) == (3, [1, 2, 3])  # nothing to score, as TRL
    vars(vision := object.__new__(MLXGOLDTrainer)).update(_image_prompts=unanswered, _row_notes=distill.RowNotes())
    for vision._stages_eval_rows in (False, True):  # an on-policy training row is still sampled over
        (kept,) = vision._distillation_dataset([{"prompt": "the", "completion": ""}], tokenizer, MLXGOLDConfig(output_dir="o", lmbda=1.0))
        assert sum(label != -100 for label in kept["labels"]) == (not vision._stages_eval_rows)


def test_gold_refuses_a_vision_teacher_that_cannot_read_images(monkeypatch):
    from unsloth_zoo.mlx import trainer as module

    trainer, teacher = object.__new__(module.MLXGOLDTrainer), SimpleNamespace(_is_vlm_model=True)
    trainer.args, trainer._image_prompts = module.MLXGOLDConfig(output_dir="o", use_uld_loss=True), object()
    monkeypatch.setattr(module.MLXDistillationTrainer, "_resolve_distillation_teacher", lambda self, _: (
        setattr(self, "_gold_cross", SimpleNamespace(processor=None)), (teacher, None, 8, "t"))[1])
    with pytest.raises(ValueError, match="came without its processor"):
        trainer._resolve_distillation_teacher(None)


def test_gold_vision_rollouts_start_where_trl_starts_them(monkeypatch):
    from unsloth_zoo.mlx import distill_vision
    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer

    def template(_, messages, tools, kwargs, is_vlm, add_generation_prompt, continue_final_message=False):
        said = lambda m: m["content"][0]["text"] or "<think>" * (m["role"] == "assistant")  # noqa: E731 - as Qwen3.5's empty turn
        text = "".join(f"<{m['role']}>{said(m)}|" for m in messages)
        return text[:-1] if continue_final_message else text + "<assistant><think>" * add_generation_prompt

    monkeypatch.setattr(distill_vision, "_chat_template", template)
    turn = lambda role, text: {"role": role, "content": [{"type": "text", "text": text}]}  # noqa: E731
    prompts = distill_vision.ImagePrompts(SimpleNamespace(tokenizer=None), {})
    prefilled = prompts.render({}, [turn("user", "q"), turn("assistant", "The")], [turn("assistant", "cat")])
    assert prefilled == ("<user>q|<assistant>The", "|<assistant>cat|")  # a prefilled answer is continued
    prompts.encode = lambda text, held: reads.append(text) or distill_vision.ImagePrompt(tuple(map(ord, text)), text, (), None)
    rows = [{"prompt": [turn("user", asked)], "completion": [turn("assistant", "why")]} for asked in ("q", "")]
    own, seen, reads = ["<user>q|<assistant>", "<user>|<assistant>"], [], []
    vars(trainer := object.__new__(MLXGOLDTrainer)).update(
        tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=9), _image_prompts=prompts, _gold_cross=None,
        _recorded_sampler=lambda sampler, mode: sampler, _vision_batch=lambda *_: None)
    staged = _batch(*(([*map(ord, text), 9], len(text)) for text in own))
    for lmbda, room, starts in ((1.0, 99, [text + "<think>" for text in own]), (0.0, 99, own), (1.0, 26, own)):
        trainer.args = MLXGOLDConfig(output_dir="o", lmbda=lmbda, max_seq_length=room)
        notes = [(text, "", [], lambda row=row: row) for text, row in zip(own, rows)]
        trainer._row_notes = SimpleNamespace(take=lambda batch, _: (notes, batch))  # noqa: B023
        trainer._distillation_batch_hook(lambda batch, visit, images: seen.append((batch, images)) or (batch, True), None)(staged, 0)
        batch, images = seen.pop()
        assert [image.text for image in images] == starts  # at 26 one row would have no room, so both keep their own
        assert all(len(start) < room for start in starts)  # and both are sampled
        assert [("".join(map(chr, ids[:cut])), len(ids) - cut) for ids, cut in gold.batch_rows(batch)] == [(start, 1) for start in starts]
        assert len(reads) == (4 if room == 26 else 2)  # images are processed once
        reads.clear()


def test_qat_distill_reads_collated_image_batches(monkeypatch):
    from unsloth_zoo.mlx import utils

    monkeypatch.setattr(utils, "_vlm_forward_logits", lambda model, batch: model(batch["input_ids"]) * batch["pixel_values"])
    student, teacher, spec = _Table(8, 0), _Table(8, 1), _spec(ce_weight=0.4, chunk_size=2)
    ids, mask = mx.array([[7, 1, 2, 7, 3], [7, 4, 2, 5, 0]]), mx.array([[1] * 5, [1, 1, 1, 1, 0]])
    pixels = mx.random.uniform(shape=(2, 1, 1), key=mx.random.key(3))  # both models must see them
    got = distill.build_gkd_loss_fn(teacher, spec, vocab_size=8, batch_size=2, resident_bytes=0, system_bytes=1 << 50,
                                    vision_labels=((7,), 2))(student, {"input_ids": ids, "attention_mask": mask, "pixel_values": pixels})
    labels = mx.array([[-100, -100, 2, -100, 3], [-100, -100, 2, 5, -100]])  # no image token, nor any before the assistant's (2)
    seeing = lambda model: lambda ids: model(ids) * pixels  # noqa: E731
    text = _gkd_loss(seeing(teacher), spec, 8)(seeing(student), ids, mx.array([[0, 5], [0, 4]]), labels)
    assert got[1].item() == text[1].item() == 4 and got[0].item() == pytest.approx(text[0].item(), rel=1e-5)
