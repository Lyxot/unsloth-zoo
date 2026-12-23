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
    assert got.ids[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(got.ids[:got.cut]) == "the café"
    slow = SimpleNamespace(eos_token_id=9, encode=lambda text, **_: {"a ": [1, 3], "a b": [1, 2]}[text])  # no fast backend
    assert gold.gold_row(slow, {"prompt": "a ", "completion": "b"})[:2] == ([1, 2, 9], 1)
    short = gold.gold_row(tokenizer, row, max_length=len(got.ids) - 1)  # keeps the end
    assert (short.ids, short.cut) == (got.ids[1:], got.cut - 1)
    turns = [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "sat"}]
    chat = gold.gold_row(tokenizer, {"messages": [*turns, {"role": "user", "content": "and"}]})  # up to the last answer
    shared = [{"from": turn["role"], "value": turn["content"]} for turn in turns]  # ShareGPT's names
    assert gold.gold_row(tokenizer, {"conversations": shared}) == gold.gold_row(tokenizer, {"messages": turns})
    assert [tokenizer.decode(part) for part in (chat.ids[:chat.cut], chat.ids[chat.cut:])] == ["u:the cat<eos>a:", "sat<eos>"]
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
