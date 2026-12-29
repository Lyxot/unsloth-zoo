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

"""On-policy MLX training with real arrays."""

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
    assert gold.gold_row(tokenizer, {"text": "the cat"}, require_prompt=False).cut == 0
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


def test_gold_sequence_teacher_uses_the_students_token_space():
    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer

    trainer = object.__new__(MLXGOLDTrainer)
    trainer.args = MLXGOLDConfig(output_dir="o", lmbda=0., seq_kd=True)
    assert trainer._distillation_spec().seq_kd
    trainer.args.use_uld_loss = True
    with pytest.raises(ValueError, match="shared tokenizer"):
        trainer._distillation_spec()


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


    trainer.args.use_vllm = True
    trainer.args.distillation_objective = "iw_opd"
    trainer.args.lmbda = 1.0
    trainer.args.generation_kwargs = {"presence_penalty": 0.2}
    with pytest.raises(ValueError, match="logprobs"):
        trainer._distillation_spec()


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
    options = gold.ULDOptions(eos_token_id=0, teacher_eos_token_id=9, bayesian=bayesian,
                              crossentropy_weight=0.3, student_temperature=2.0, distillation_weight=0.7,
                              matched=([1, 2], [3, 0]) if hybrid else None)
    short = gold.CrossRow([1, 2], 1, [1], [3, 4, 9], 1, [1, 1])
    assert gold.uld_view([short], 2, options, 9).scored_rows == 1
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


def test_sft_distillation_stages_eval_like_train(monkeypatch):
    from unsloth_zoo.mlx import trainer

    data = [object()]
    instance = object.__new__(trainer.MLXTrainer)
    instance.args = trainer.MLXTrainingConfig(output_dir="o", teacher_model_name_or_path="base", gkd_lmbda=1.)
    instance.train_dataset, instance.eval_dataset = data, {"held": data[::-1]}
    instance.model = instance.tokenizer = instance.processor = instance.formatting_func = None
    instance._image_prompts = SimpleNamespace()
    instance.args.image_size = 128
    monkeypatch.setattr(trainer.MLXGKDTrainer, "_take_processor", lambda *a: None)
    monkeypatch.setattr(trainer, "_vision_distillation_rows", lambda _, rows, *a: tuple(rows))
    instance._stage_sampled_vision_rows(None)
    assert instance.train_dataset == instance._mlx_train_dataset_for_batches == tuple(data)
    assert instance.eval_dataset == {"held": tuple(data)} and not instance._is_vlm
    assert instance._image_prompts.image_size == 128


def test_vision_distillation_labels_follow_drawn_rows():
    from unsloth_zoo.mlx.trainer import _vision_distillation_batch, _vision_distillation_rows

    tokenizer = _tokenizer("the cat sat", 280)
    prompts = SimpleNamespace(
        tokenizer=tokenizer, processor=None, render=lambda row, prompt, *answer: ("abc", "cat") if answer else "xyz",
        encode=lambda text, media: SimpleNamespace(ids=(1, 2, 3), images=(), text=text),
        batch=lambda ids, lengths, rows: [r.text for r in rows])
    trainer = SimpleNamespace(_image_prompts=prompts, _row_notes=distill.RowNotes())
    turns = [{"role": "user", "content": "the"}, {"role": "assistant", "content": "cat"}]
    data = [{"messages": turns}, {"messages": turns[:1]}]
    rows = _vision_distillation_rows(trainer, data, SimpleNamespace(streaming=False), 32)
    for order in ((0, 1), (1, 0)):
        lengths = [len(rows[i]["input_ids"]) for i in order]
        def pad(key, fill):
            return mx.array([rows[i][key] + [fill] * (max(lengths) - len(rows[i][key])) for i in order])
        batch = pad("input_ids", 0), mx.array([[0, n] for n in lengths]), pad("labels", -100)
        restored, _, inputs = _vision_distillation_batch(trainer, batch, 0, None, None)
        assert inputs == [("abc", "xyz")[i] for i in order]
        assert restored[2][order.index(0), 3:].tolist() == rows[0]["input_ids"][3:]
        assert set(restored[2][order.index(1)].tolist()) == {-100}
        assert _vision_distillation_batch(trainer, batch, 0, None, _Table(8, 2))[2] is None
        plain = _vision_distillation_batch(trainer, restored, 0, None, None)
        assert plain[0] is restored and plain[2] is None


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
    assert trainer._distillation_dataset([empty], tokenizer, tight, lambda _: turns[:1]) == [roomy]
    (answered,) = trainer._distillation_dataset([empty], tokenizer, config)  # an EOS alone, which is an answer
    monkeypatch.setattr(MLXDistillationTrainer, "_distillation_batch_hook", lambda *_: None)
    batch = mx.array([row["input_ids"], answered["input_ids"]]), None, mx.array([row["labels"], answered["labels"]])
    (_, _, kept, _), _ = trainer._distillation_batch_hook(None, None)(batch, 0)
    assert kept.tolist() == [[-100] * 4, [-100] * 3 + [tokenizer.eos_token_id]]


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
    loop._named["cities"] = lambda: ["Rome", "Oslo"]
    reply = loop._message({"id": "cities001", "type": "function", "function": {"name": "cities", "arguments": {}}})
    assert isinstance(reply["content"], str)
    render = loop.tokenizer.apply_chat_template
    def checked(turns, **options):
        names = {call["id"]: call["function"]["name"] for call in turns[1]["tool_calls"]}
        assert names["cities001"] == "cities"
        assert [names[m["tool_call_id"]] for m in turns[2:]] == [m["name"] for m in turns[2:]]
        return render(turns, **options)
    loop.tokenizer.apply_chat_template = checked
    loop._suffix([reply, {"role": "tool", "name": "add", "content": "3"}], [])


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


def test_tool_clip_reaches_the_next_turn(monkeypatch):
    from unsloth_zoo.mlx import distill_vision

    frames = np.ones((4, 32, 32, 3), dtype=np.uint8)
    clip = distill_vision._AudioClip(np.ones(16), 16000)
    from unsloth_zoo.mlx import preference
    monkeypatch.setattr(preference, "_extract_vlm_audio", lambda row, *a:
                        [clip] if row["prompt"][0]["content"][0]["type"] == "audio" else [])
    for kind, data in (("audio", clip), ("video", frames)):
        loop = _tool_loop(monkeypatch, [lambda: [{"type": kind, kind: data}]], max_completion_length=200)
        seen = []
        loop.vision = SimpleNamespace(processor=SimpleNamespace(), extended=lambda p, ids, text, shown: shown)
        loop._suffix = lambda messages, shown: ([9], "suffix")
        images = {0: ()}
        loop.run({0: [1]}, {0: list(map(ord, "!<lambda>$"))}, lambda *_: seen.append(images[0]) or {0: []}, 999, images)
        assert len(seen[0]) == 1 and np.array_equal(np.asarray(seen[0][0]), data)
    prompts = distill_vision.ImagePrompts(None, {"audio_token_id": 7})
    first = distill_vision.ImagePrompt((1,), "p", (clip,), {"token_type_ids": np.array([[0, 0, 2]])})
    later = prompts.extended(first, [1, 3, 7, 5])
    assert later.inputs["token_type_ids"].tolist() == [[0, 0, 2, 0]]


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
    nested = {"thinker_config": {"image_token_index": -200, "audio_token_id": 7, "video_token_id": 8}}
    assert set(ImagePrompts(None, nested).unsampled()) == {7, 8}
    marks, pixels, rendered = np.array([[0, 1, 1]]), np.ones((2, 3)), []
    prompt = ImagePrompt((5, 9, 9), "x", ("image",), {"token_type_ids": marks, "pixel_values": pixels})
    longer = prompts.extended(prompt, [5, 9, 9, 6, 9, 7])  # a tool's image token is marked too
    assert longer.inputs["token_type_ids"].tolist() == [[0, 1, 1, 0, 1, 0]] and longer.inputs["pixel_values"] is pixels
    prompts.tokenizer = SimpleNamespace(encode=lambda text, **_: [int(c) for c in text])
    monkeypatch.setattr("unsloth_zoo.mlx.distill_vision._encode_grpo_text", lambda _, text, images, __: (tuple(map(int, text)), text, images, {}))
    assert prompts.encode("59", ("image",)).ids == (5, 9) and prompts.unsampled() == [8, 9]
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
    assert [options for _, options in rendered] == [{"enable_thinking": False}] * 3
    assert [part["type"] for turn in rendered[0][0] for part in turn["content"]] == ["image", "image", "image", "text"]
    for images, match in (([new, more], "bare image"), ([], "marks more")):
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


def test_distillation_media_stays_with_its_row(monkeypatch):
    from unsloth_zoo.mlx import distill_vision as vision, grpo
    from unsloth_zoo.mlx.preference import _media_inputs

    clip = vision._AudioClip(np.ones(16), 16000)
    frames = np.zeros((4, 32, 32, 3), dtype=np.uint8)
    monkeypatch.setattr("unsloth_zoo.mlx.preference._extract_vlm_audio", lambda row, *a: [clip] if "audio" in row else [])
    video = {"prompt": [{"role": "user", "content": [{"type": "video", "video": frames, "fps": 2}]}]}
    audio = {"prompt": [{"role": "user", "content": [{"type": "audio"}]}], "audio": clip}
    for unused in ({"pixel_values": 1}, {"messages": audio["prompt"]}):
        with pytest.raises(ValueError, match="not read there"):
            vision.row_images({**video, **unused}, SimpleNamespace())
    for rates in ((4, None), (None, 4)):
        parts = [{"type": "video", "video": frames, "fps": fps} for fps in rates]
        clips = vision.row_images({"prompt": [{"role": "user", "content": parts}]}, SimpleNamespace(fps=2))
        assert [clip.fps for clip in clips] == [fps or 2 for fps in rates]
    rows = [vision.row_images(row, SimpleNamespace()) for row in (video, audio)]
    fields = _media_inputs(rows)
    assert fields["all_images"] == [[], []] and not fields["all_videos"][1]
    assert np.array_equal(fields["all_videos"][0][0], frames)
    ids, timing = np.array([[2, 3]]), "_unsloth_second_per_grid_ts"

    def inputs(*args, **kwargs):
        if len(args[1]) == 2:
            assert kwargs["all_audio"] == [[], [clip]]
            raise RuntimeError("both rows")
        return {"input_ids": ids, timing: (0.5,)}

    monkeypatch.setattr("unsloth_zoo.mlx.preference._processor_vlm_inputs", inputs)
    with pytest.raises(RuntimeError, match="both rows"):
        grpo._prompt_inputs(None, ["video", "audio"], rows)
    assert grpo._encode_grpo_text(None, "video", rows[0], None)[3]["second_per_grid_ts"].tolist() == [0.5]
    monkeypatch.setattr("unsloth_zoo.mlx.preference._prepare_vlm_batch_for_compile", lambda batch, _, **kw: batch)
    assert grpo._grpo_vision_batch(None, {}, ids, np.array([[2, 2]]), [("video", rows[0])])[timing] == (0.5,)


def test_distillation_slots():
    from PIL import Image
    from unsloth_zoo.mlx.distill_vision import place_column_images, row_images

    from unsloth_zoo.mlx.grpo import _trl_multimodal_messages

    prompt = [{"role": "user", "content": [{"image": "old"}]}]
    assert _trl_multimodal_messages(prompt, 1) == prompt
    slot = {"type": "image", "resized_height": 112, "resized_width": 112}
    bare = {"prompt": [{"role": "user", "content": [slot]}], "image": Image.new("RGB", (56, 56))}
    assert row_images(bare)[0].size == (112, 112)
    turns = [{"role": "user", "content": "look"}, {"role": "tool", "content": [{"type": "image"}]}]
    bound = place_column_images({"messages": turns, "images": ["user", "tool"]})
    assert [t["content"][0]["image"] for t in bound["messages"]] == ["user", "tool"]
    for kind in ("image", "video"):
        shape = (8, 8, 3) if kind == "image" else (4, 3, 8, 8)
        items = [np.full(shape, n, np.uint8) for n in (1, 2, 3)]
        if kind == "image":
            items = list(map(Image.fromarray, items))
        slots = [{"type": kind, kind: items[0]}, {"type": kind}]
        for role, order in (("assistant", slots), ("assistant", slots[::-1]), ("tool", slots)):
            for column in (items[1:], items[1:2], items):
                turns = [{"role": role, "content": order}, {"role": "user", "content": "what?"}]
                row = {"prompt": turns, "completion": "a", kind + "s": tuple(column) if kind == "image" else column}
                if len(column) == 3:
                    with pytest.raises(ValueError, match=kind):
                        row_images(row, SimpleNamespace())
                    continue
                want = [2, 3] if len(column) == 2 else [1, 2] if order is slots else [2, 1]
                assert [np.asarray(x).flat[0] for x in row_images(row, SimpleNamespace())] == want
                parts = place_column_images(row)["prompt"][0]["content"]
                assert [np.asarray(x[kind]).flat[0] for x in parts] == want


def test_distillation_preserves_both_media():
    from PIL import Image
    from unsloth_zoo.mlx.distill_vision import row_images

    for color, value in (("red", 1), ("blue", 1), ("red", 2)):
        image = Image.new("RGB", (32, 32), color)
        frames = np.full((4, 32, 32, 3), value, dtype=np.uint8)
        parts = [{"type": "video", "video": frames}, {"type": "image", "image": image}]
        row = {"prompt": [{"role": "user", "content": parts}]}
        still, clip = row_images(row, SimpleNamespace(model_type="gemma4"))
        assert np.array_equal(still, image) and np.array_equal(clip.frames, frames)
        earlier = {"role": "tool", "content": [parts[1]]}
        later = Image.new("RGB", (32, 32), "green")
        both = {"prompt": [earlier, {"role": "user", "content": parts[:1]}], "images": [later]}
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        both["prompt"][1]["content"].append({"type": "text", "text": "<image>"})
        assert row_images(both, SimpleNamespace(model_type="gemma4"))[:2] == (image, later)
        with pytest.raises(ValueError, match="cannot encode both"):
            row_images(row, SimpleNamespace(model_type="phi4mm"))


@pytest.mark.parametrize("family", ["gemma4", "gemma4_unified"])
def test_gemma4_checks_each_image_count_before_expansion(family):
    from unsloth_zoo.mlx.utils import _processor_vlm_inputs

    processor = SimpleNamespace(image_token="<i>", model_type=family)
    for n in (1, 2):
        with pytest.raises(ValueError, match="row 1 .*image markers"):
            _processor_vlm_inputs(processor, ["ok", "<i>" * n, "<i>" * (3 - n)], [[], [1] * (3 - n), [2] * n], None)


def test_image_prompts_carry_earlier_tool_turns():
    from unsloth_zoo.mlx.grpo import _trl_multimodal_messages

    call = {"role": "assistant", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]}
    turns = _trl_multimodal_messages([{"role": "user", "content": "see"}, call, {"role": "tool", "content": "a cat"}], 1)
    assert turns[0]["content"] == [{"type": "image"}, {"type": "text", "text": "see"}]
    assert turns[1] == call and turns[2] == {"role": "tool", "content": [{"type": "text", "text": "a cat"}]}


def test_gold_image_rows_encode_the_completion_after_the_prompt(monkeypatch):
    from PIL import Image

    from unsloth_zoo.mlx.trainer import MLXGOLDConfig, MLXGOLDTrainer, MLXTrainer

    seen, tokenizer = [], _tokenizer("the café and the naïve cat sat there", 280)
    clip = [{"role": "user", "content": [{"type": "audio", "audio": "a"}]}]
    asked = {"role": "user", "content": [{"type": "image", "image": Image.new("RGB", (8, 8))}, {"type": "text", "text": "what"}]}
    for media in ({"audio": "a"}, {"video": "a"}, {"prompt": clip}, {"completion": [asked]}, {"image_url": "a"}, {"prompt": [{"value": asked["content"]}]}):
        with pytest.raises((NotImplementedError, ValueError), match="media in completions|not read there"):
            gold.row_images({"prompt": "a", **media})
    images = SimpleNamespace(
        tokenizer=tokenizer, render=lambda row, prompt, completion: (f"<{len(row['images'])}>the", "a:" + completion[0]["content"]),
        encode=lambda text, held: seen.append(held) or SimpleNamespace(ids=(1, 2, 3)))
    gold.image_gold_row(images, {"images": [], "messages": [asked, {"role": "assistant", "content": "naïve cat"}]})
    assert seen == [(asked["content"][0]["image"],)]  # an image inside the messages is read
    vars(text := object.__new__(MLXGOLDTrainer)).update(_image_prompts=None)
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
    row = {"prompt": [], "images": ["a", "b"], "completion": [{"role": "assistant", "content": "naïve cat"}]}
    got = gold.image_gold_row(images, row)
    assert (got.ids[:3], got.cut, got.prompt, got.completion) == ([1, 2, 3], 3, "<2>the", "naïve cat")
    assert tokenizer.decode(got.ids[3:]) == "a:naïve cat" and got.ends[-1] == len("a:naïve cat".encode())
    short = gold.image_gold_row(images, row, 5)
    assert short.ids == got.ids[:5] and short.completion == tokenizer.decode(got.ids[3:5])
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
        trainer.args = MLXGOLDConfig(output_dir="o", lmbda=lmbda, max_seq_length=128, max_length=room, max_completion_length=2)
        assert trainer._distillation_spec().max_seq_length == room
        notes = [(text, "", [], lambda row=row: row) for text, row in zip(own, rows)]
        trainer._row_notes = SimpleNamespace(take=lambda batch, _: (notes, batch))  # noqa: B023
        trainer._distillation_batch_hook(lambda batch, visit, images: seen.append((batch, images)) or (batch, True), None)(staged, 0)
        batch, images = seen.pop()
        assert [image.text for image in images] == starts  # at 26 one row would have no room, so both keep their own
        assert all(len(start) < room for start in starts)  # and both are sampled
        assert [("".join(map(chr, ids[:cut])), len(ids) - cut) for ids, cut in gold.batch_rows(batch)] == [(start, 1) for start in starts]
        assert len(reads) == (4 if room == 26 else 2)  # images are processed once
        reads.clear()


def test_collated_distillation_places_column_images():
    from unsloth_zoo.mlx.distill_vision import place_column_images

    turns = [{"role": "system", "content": "ask"}, {"role": "user", "content": "describe"}]
    for key in ("messages", "prompt", "conversations"):
        extra = {"completion": "answer"} if key == "prompt" else {"prompt": turns[:1]}
        for order in (["left", "right"], ["right", "left"]):
            row = place_column_images({**extra, key: turns, "images": order})
            assert row[key][0] == turns[0] and "images" not in row
            assert [p["image"] for p in row[key][1]["content"][:-1]] == order
            assert turns[1]["content"] == "describe"
    literal = {"messages": [{"role": "user", "content": "<|image_pad|> describe"}], "image": "x"}
    assert place_column_images(literal, SimpleNamespace(image_token="<|image_pad|>")) is literal
    bare = {"messages": [{"role": "user", "content": [{"image": None, "text": "describe"}]}], "images": [None]}
    assert place_column_images(bare) is bare
    single = {"messages": turns, "image": ["red", None]}
    assert place_column_images(single)["messages"][1]["content"][:-1] == [{"type": "image", "image": "red"}]
    tool = {"role": "tool", "content": [{"type": "image", "image": "previous"}]}
    mixed = place_column_images({"prompt": [tool, turns[1]], "completion": "ok", "images": ["new", None]})
    assert [turn["content"][0]["image"] for turn in mixed["prompt"]] == ["previous", "new"]
    slots = [{"role": role, "content": [{"type": "image"}]} for role in ("user", "tool")]
    bound = place_column_images({"messages": slots, "images": ["a", "b"]})
    assert [turn["content"][0]["image"] for turn in bound["messages"]] == ["a", "b"]
    held = place_column_images({"messages": [turns[1], slots[1]], "image": "tool"})
    assert held["messages"][1]["content"][0]["image"] == "tool"
    empty = place_column_images({"messages": [{"role": "user", "content": None}], "image": "x"})
    assert empty["messages"][0]["content"][0]["image"] == "x"
