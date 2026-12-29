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

from unsloth_zoo.mlx import distill  # noqa: E402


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


def test_self_distillation_keeps_media_in_teacher_turn():
    from unsloth_zoo.mlx.self_distill import rewritten_prompt

    image, audio = {"type": "image"}, {"type": "audio"}
    for media in ([image, audio], [audio, image]):
        parts = [*media, {"type": "text", "text": "what?"}]
        result = rewritten_prompt([{"role": "user", "content": parts}], lambda text: text + " answer")
        assert result[0]["content"] == [*media, {"type": "text", "text": "what? answer"}]
        parts = [parts[-1], *media, parts[-1]]
        result = rewritten_prompt([{"role": "user", "content": parts}], lambda text: "ask " + text + "\n\nanswer")
        assert "".join(p.get("text", "").strip() for p in result[0]["content"]) == "ask what?what?\n\nanswer"
        assert parts[-1]["text"] == "what?"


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

    def built(self, train, held, *, args):
        self.args, self.train_dataset, self.eval_dataset = args, train, held
        self.model, self.tokenizer, self._is_vlm = nn.Module(), SimpleNamespace(eos_token_id=2), False

    with pytest.raises(ValueError, match="whole groups"):  # however the evaluation came about
        grpo.create_grpo_eval_plan(None, None, batch_size=3, num_generations=2, sampling=None, max_seq_length=8)
    monkeypatch.setattr(trainers.MLXTrainer, "__init__", built)
    monkeypatch.setattr(trainers, "grpo_reward_funcs", lambda funcs, *a, **kw: funcs)
    monkeypatch.setattr(trainers, "create_grpo_eval_plan", lambda *_, **__: SimpleNamespace(with_old_logps=False))
    judge, own = object.__new__(grpo._RewardModel), SimpleNamespace(template_kwargs="its own")
    rows, splits = Dataset.from_list([{"prompt": "a"}] * 2), {"a": [{"prompt": "b"}]}
    for clip, iterations, scored in ((0.5, 2, True), (2.0, 2, False), (0.5, 1, False)):
        config = trainers.MLXSDPOConfig(output_dir="o", per_device_train_batch_size=4, num_generations=2, distillation_is_clip=clip,
                                        num_iterations=iterations, chat_template_kwargs={"style": 1})
        trainer = trainers.MLXSDPOTrainer(rows, splits, args=config, reward_funcs=[judge, own])
        assert trainer.train_dataset is rows and trainer.eval_dataset is splits
        assert judge.chat_template_kwargs == {"style": 1} and own.template_kwargs == "its own"
        assert trainer._create_grpo_eval_plan(None, 2).with_old_logps is scored  # TRL caps the ratio of 1 at a clip below it
    planned = []
    for trainer.args.eval_steps in (0, 5):
        trainer._static_eval_cadence_enabled = lambda: True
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
    with pytest.raises(TypeError, match="unsloth_sampler_kl_coef"):
        MLXSDFTConfig(unsloth_sampler_kl_coef=0.1)
    from unsloth_zoo.mlx.trainer import MLXSDPOConfig
    with pytest.raises(ValueError, match="loss_type"):
        MLXSDPOConfig(loss_type="sapo", per_device_train_batch_size=8)
    trainer = object.__new__(MLXSDFTTrainer)
    trainer._grpo_vllm = True  # the model has an engine
    trainer.model = object()
    vllm = {"temperature": 0, "frequency_penalty": 0.2, "max_tokens": 5, "stop_token_ids": [3]}
    for use_vllm, options in ((False, {"do_sample": False}), (True, vllm)):
        trainer.args = MLXSDFTConfig(output_dir="o", num_generations=8, gradient_accumulation_steps=8, per_device_train_batch_size=1,
                                     top_p=0.5, use_vllm=use_vllm, generation_kwargs=options)
        greedy = trainer._grpo_sampling()
        assert mx.argmax(grpo.hf_logits_filter(greedy, mx.array([[2.0, 2.0, 0.0]]))).item() == 0  # one of a tie
        params = trainer._grpo_vllm_params(SimpleNamespace(stop_ids_for=lambda model: (2,)))
        assert greedy.max_tokens == (5 if use_vllm else trainer.args.max_completion_length)
        assert [params[k] for k in ("temperature", "frequency_penalty", "stop_token_ids")] == [0, 0.2, [2, 3]] if use_vllm else params is None
        assert trainer.args.per_device_eval_batch_size == 8  # one whole group
    trainer.args = MLXSDFTConfig(output_dir="o", num_generations=2, per_device_train_batch_size=2, use_vllm=True,
                                 max_seq_length=len(ids) + 5, generate_from_teacher=True, generation_kwargs={"ignore_eos": True})
    trainer.tokenizer, rows = tokenizer, [{"prompt": turns, "privileged_context": "a fact"}] * 2
    plan = trainer._with_teacher(SimpleNamespace(_max_tokens=[9, 3], stop_ids_for=lambda model: (2,)), rows)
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
