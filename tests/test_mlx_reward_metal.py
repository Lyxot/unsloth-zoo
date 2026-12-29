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

"""On real MLX: the reward model and trainer, and PPO's rewards, advantages and losses against TRL's torch code."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from mlx_simulation import mlx_is_simulated  # noqa: E402

if mlx_is_simulated():
    pytest.skip("needs real MLX", allow_module_level = True)

import mlx.nn as nn  # noqa: E402
import mlx.optimizers as optim  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import gpt2, gpt_neox, qwen3  # noqa: E402

from unsloth_zoo.mlx import reward  # noqa: E402
from unsloth_zoo.mlx.loader import linear_to_lora_layers  # noqa: E402
from unsloth_zoo.mlx.utils import mlx_training_patches_active  # noqa: E402
from unsloth_zoo.mlx.reward import (  # noqa: E402
    MLXRewardConfig, MLXRewardModel, MLXRewardTrainer, _sequence_ends, load_reward_model, prepare_reward_dataset, report_scalars, reward_loss,
)
from unsloth_zoo.mlx.trainer import SUPPORTED_MLX_OPTIMIZERS  # noqa: E402

PAD, EOS, VOCAB = 0, 1, 64


def _decoder(seed = 0, lora = True):
    mx.random.seed(seed)
    model = qwen3.Model(qwen3.ModelArgs(model_type = "qwen3", hidden_size = 32, num_hidden_layers = 2, intermediate_size = 64,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 16, rms_norm_eps = 1e-6, vocab_size = VOCAB,
        max_position_embeddings = 128, rope_theta = 10000.0, tie_word_embeddings = True))
    mx.eval(model.parameters())
    if lora:
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj", "mlp.up_proj"]})
    return model


def _Tokenizer(pad = True):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<pad>": PAD, "<eos>": EOS, **{f"t{i}": i for i in range(2, VOCAB)}}, unk_token = "t2"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object = backend, eos_token = "<eos>", **({"pad_token": "<pad>"} if pad else {}))


def _hf_last_token(ids, pad):
    return (torch.arange(ids.shape[-1]) * (torch.tensor(np.array(ids)) != pad).to(torch.int32)).argmax(-1).numpy()


def test_reward_reads_the_token_transformers_reads():
    # Row 1 ends with a pad-equal token and holds one inside; row 2 is padding alone.
    ids = mx.array([[5, 6, 7, PAD], [5, PAD, 7, PAD], [PAD, PAD, PAD, PAD], [9, 9, 9, 9]])
    assert _sequence_ends(ids, PAD).tolist() == _hf_last_token(ids, PAD).tolist()
    model = MLXRewardModel(_decoder(), pad_token_id = PAD)
    hidden = model.hidden_states(ids).astype(mx.float32)
    expected = hidden[mx.arange(4), mx.array(_hf_last_token(ids, PAD))] @ model.score.weight.T
    assert np.allclose(np.array(model(ids)), np.array(expected), atol = 1e-5)
    gpt = gpt2.Model(gpt2.ModelArgs("gpt2", n_ctx = 16, n_embd = VOCAB, n_head = 2, n_layer = 1, n_positions = 16, layer_norm_epsilon = 1e-5, vocab_size = VOCAB))
    assert MLXRewardModel(gpt, pad_token_id = PAD)(ids).shape == (4, 1), "GPT-2 names its width n_embd, here equal to its vocabulary"
    neox = gpt_neox.Model(gpt_neox.ModelArgs("gpt_neox", 16, 8, 2, 1, 1e-5, VOCAB, 10000.0, 1.0))
    linear_to_lora_layers(neox, 1, {"rank": 2, "scale": 1.0, "dropout": 0.5, "keys": ["mlp.dense_h_to_4h", "attention.query_key_value"]})
    [setattr(m, "lora_b", mx.ones_like(m.lora_b)) for _, m in neox.named_modules() if hasattr(m, "lora_b")]  # dropout now bites
    (frozen := next(m for _, m in neox.named_modules() if isinstance(m, nn.Dropout))).eval()
    with pytest.raises(ValueError, match = "hidden states"):  # its hidden-state path ends at the logits
        MLXRewardModel(neox)
    assert neox.training and not frozen.training, "each module's mode is restored"


@pytest.mark.parametrize("margin, center", [(None, None), ([0.5, -1.0, 2.0], 0.01)])
def test_pairwise_loss_is_trls(margin, center):
    chosen, rejected = [0.3, -1.2, 2.0], [0.1, 0.5, -0.7]
    c, r = torch.tensor(chosen), torch.tensor(rejected)
    expected = -torch.nn.functional.logsigmoid(c - r - (0 if margin is None else torch.tensor(margin))).mean()
    expected = expected + (0 if center is None else center * torch.mean((c + r) ** 2))
    got = reward_loss(mx.array(chosen), mx.array(rejected), None if margin is None else mx.array(margin), center)
    assert got.item() == pytest.approx(expected.item(), rel = 1e-6)


def test_dataset_accepts_every_trl_tokenized_column_layout_and_drops_long_pairs():
    rows = [{"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_input_ids": [2, 3, 5], "rejected_input_ids": [4], "margin": 0.5},
            {"input_ids_chosen": [2], "input_ids_rejected": [4, 4, 4, 4]}]
    assert prepare_reward_dataset(rows, _Tokenizer(), max_length = 3) == [
        {"chosen_ids": [2, 3], "rejected_ids": [4]}, {"chosen_ids": [2, 3, 5], "rejected_ids": [4], "margin": 0.5}]
    # An eos_token override reaches chat templates that render eos_token.
    tokenizer = _Tokenizer()
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}{{ eos_token }}"
    chat = [{"chosen": [{"role": "user", "content": "t5"}], "rejected": [{"role": "user", "content": "t6"}],
             "tools": "[]", "chat_template_kwargs": {"tools": None}}]
    assert prepare_reward_dataset(chat, tokenizer, eos_token = "t9") == [{"chosen_ids": [5, 9], "rejected_ids": [6, 9]}]
    chat[0]["chat_template_kwargs"] = {"truncation": True, "max_length": 1}
    assert prepare_reward_dataset(chat, tokenizer, max_length = 1) == [{"chosen_ids": [5], "rejected_ids": [6]}]



def test_media_cannot_be_discarded():
    ids = dict(chosen_ids = [5], rejected_ids = [6])
    assert prepare_reward_dataset([dict(ids, prompt = [2, 3])], _Tokenizer()) == [ids]
    assert prepare_reward_dataset([dict(ids, chosen_mm_token_type_ids = [0])], _Tokenizer()) == [ids]
    with pytest.raises(ValueError, match = "token_type_ids"):
        prepare_reward_dataset([dict(ids, rejected_mm_token_type_ids = [0, 2])], _Tokenizer())
    with pytest.raises(ValueError, match = "pretokenized"):
        prepare_reward_dataset([dict(ids, prompt = dict(role = "user", content = [dict(type = "image", image = 1)]))], _Tokenizer())
    for key in ("image", "videos", "audio"):
        with pytest.raises(ValueError, match = "pretokenized"):
            prepare_reward_dataset([dict(_pairs(1, 0)[0], **{key: [1]})], _Tokenizer())
    with pytest.raises(ValueError, match = "multimodal"):
        prepare_reward_dataset([dict(prompt = "t2", chosen = "t3", rejected = "t4", images = [1])], _Tokenizer())
    for key in ("position_ids", "sound_clips", "cached_image_features"):
        with pytest.raises(ValueError, match = key):
            reward._collated_pairs(lambda _: {key: [1]}, _pairs(1, 0))
    assert reward.has_media({"video": np.zeros((4, 3, 64, 64))})
    frames = np.zeros((4, 3, 64, 64))
    assert reward._columns({"video": list(frames)}, "video")[0].shape == frames.shape
    with pytest.raises(ValueError, match = "media"):
        reward._collated_pairs(lambda _: {"images": [1]}, _pairs(1, 0))
    clip = [{"content": [{"type": "audio", "input_audio": [1]}]}]
    reward._place(clip, "audio", [], "user")
    with pytest.raises(ValueError, match = "placeholder"):
        reward._place(clip, "audio", [2], "user")
    descriptor = dict(path = "clip.mp4", video_start = 120, video_end = 121, nframes = 8)
    messages = [dict(role = "user", content = "t2")]
    reward._place(messages, "video", [descriptor], "user")
    assert messages[0]["content"][0] == dict(descriptor, type = "video", video = "clip.mp4")
    with pytest.raises(ValueError, match = "ambiguous"):
        reward.has_media({"audio": [1], "audios": [2]})


class _MediaProcessor:
    image_token = "t60"
    chat_template = "old"

    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.tokenizer.chat_template = ("{% for m in messages %}{% if m.content is string %}{{ m.content }} {% else %}"
                                        "{% for p in m.content %}{{ 't60' if p.type == 'image' else p.text }} {% endfor %}{% endif %}{% endfor %}")

    def __call__(self, text, images, **kwargs):
        ids = self.tokenizer(text[0].replace("t60", "t62 t60 t60 t60 t60 t63"))["input_ids"]
        pixels = np.concatenate([np.full((16, 3 * 2 * 14 * 14), im.getpixel((0, 0))[0] / 255) for im in images])
        return dict(input_ids = np.array([ids]), pixel_values = pixels.astype("float32"), image_grid_thw = np.array([[1, 4, 4]] * len(images)))


def test_media_pairs_follow_both_sides_and_their_own_pixels(tmp_path):
    from PIL import Image
    from peft import LoraConfig
    from test_mlx_vlm_mixed_media_metal import _qwen25

    mx.random.seed(5)
    model, _ = _qwen25()
    red, blue = (Image.new("RGB", (56, 56), color) for color in ("red", "blue"))
    assert reward._columns({"video": [red, blue]}, "video") == [[red, blue]]
    clips = ["first.mp4", "second.mp4"]
    assert reward._columns({"video": clips}, "video") == clips
    rows = [dict(prompt = "t2", chosen = "t3", rejected = "t3", chosen_image = a, rejected_image = b)
            for a, b in ((red, blue), (blue, red))]
    template = tmp_path / "custom.jinja"
    template.write_text("t6 " + _MediaProcessor().tokenizer.chat_template)
    config = MLXRewardConfig(output_dir = str(tmp_path), pad_to_multiple_of = 16, chat_template_path = str(template))
    trainer = MLXRewardTrainer(model, args = config, processing_class = _MediaProcessor(), train_dataset = rows,
                               peft_config = LoraConfig(r = 4, target_modules = ["qkv", "q_proj", "merger.mlp.0", "embed_tokens"]))
    assert any("embed_tokens.weight" in key for key, _ in tree_flatten(model.trainable_parameters()))
    assert [key for key, _ in reward.utils.iter_mlx_lora_modules(model) if "merger" in key] == ["vision_tower.merger.mlp.0"]
    step = trainer._step()
    batch = step.collate(trainer.train_dataset)
    assert batch["input_ids"].shape == (4, 16)
    assert trainer.processing_class.chat_template == template.read_text()
    for content in batch["media"]:
        assert content["input_ids"][0, 0].item() == 6
        assert content["attention_mask"].tolist() == [[1] * 9 + [0] * 7]
    prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "t2"}]}]
    pair = dict(prompt = prompt, chosen = "t3", rejected = "t4")
    with pytest.raises(ValueError, match = "missing image"):
        trainer._prepare([pair])
    filled = trainer._prepare([dict(pair, image = red), dict(pair, image = blue)])
    assert filled[0]["chosen_ids"].count(60) == 4 and "image" not in prompt[0]["content"][0]
    assert not mx.array_equal(*(row["pixel_values"] for row in step.collate(filled)["media"][:2])).item()
    prompt[0]["content"].insert(0, {"type": "image"})
    both = trainer._prepare([dict(pair, images = [red, blue])])
    pixels = step.collate(both)["media"][0]["pixel_values"]
    assert pixels[0, 0].item() == 1 and pixels[-1, 0].item() == 0
    conversation = [dict(role = "user", content = "t2"), dict(role = "assistant", content = "t3"),
                    dict(role = "user", content = [dict(type = "image")]), dict(role = "assistant", content = "t4")]
    implicit = trainer._prepare([dict(chosen = conversation, rejected = conversation, image = red,
                                      chosen_image = red, rejected_image = blue)])
    assert implicit[0]["chosen_ids"].count(60) == implicit[0]["rejected_ids"].count(60) == 8
    assert implicit[0]["chosen_ids"][:4] == implicit[0]["rejected_ids"][:4] == [6, 2, 3, 62]
    assert [row["pixel_values"][:, 0].tolist() for row in step.collate(implicit)["media"]] == [
        [1] * 32, [1] * 16 + [0] * 16]
    _, (chosen, rejected) = step._loss(trainer.model, batch)
    assert abs((chosen[0] - chosen[1]).item()) > 1e-6
    assert mx.allclose(chosen, rejected[::-1]).item()
    _, grads = step(batch)
    assert any("vision_tower" in name and mx.abs(value).max().item() for name, value in tree_flatten(grads))
    trainer.args.max_length = 3
    with pytest.raises(ValueError, match = "max_length"):
        trainer.predict(rows)
    trainer.processing_class.tokenizer.chat_template = "t2 t3"
    with pytest.raises(ValueError, match = "placeholder"):
        trainer._prepare(rows)


def test_tokens_after_a_media_prompt_see_its_last_tokens_images_and_continue_its_positions():
    from types import SimpleNamespace

    mask = mx.array([[[[1], [0]], [[1], [1]]]])  # two prompt tokens, two images
    batch = {"input_ids": mx.array([[2, 3]]), "cross_attention_mask": mask}
    grown = reward.with_tokens(batch, mx.array([[2, 3, 4, PAD]]), SimpleNamespace(model_type = "mllama"), 3)
    assert grown["cross_attention_mask"].tolist() == [[[[1], [0]], *[[[1], [1]]] * 3]] and batch["cross_attention_mask"] is mask
    positions = mx.array([[[0, 1, 2], [0, 0, 2]]])  # as Hunyuan-VL's processor gives them, one row per axis
    grown = reward.with_tokens({"input_ids": mx.array([[2, 3, 4]]), "position_ids": positions}, mx.array([[2, 3, 4, 5, PAD]]), SimpleNamespace(model_type = "hunyuan_vl"), 4)
    assert grown["position_ids"].tolist() == [[[0, 1, 2, 3, 4], [0, 0, 2, 3, 4]]]


def _pairs(count, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(count):
        prefix = rng.integers(2, VOCAB, rng.integers(2, 6)).tolist()
        rows.append({"chosen_ids": prefix + [7, EOS], "rejected_ids": prefix + rng.integers(2, VOCAB, 2).tolist() + [8, EOS]})
    return rows


def _trainer(tmp_path, **overrides):
    config = MLXRewardConfig(**{
        "output_dir": str(tmp_path), "max_steps": 8, "per_device_train_batch_size": 4, "gradient_accumulation_steps": 1,
        "learning_rate": 3e-3, "warmup_steps": 0, "logging_steps": 2, "eval_steps": 4, "save_steps": 4,
        "weight_decay": 0.0, "seed": 3, "max_length": 32, **overrides,
    })
    return MLXRewardTrainer(_decoder(), args = config, train_dataset = _pairs(24, 0), eval_dataset = _pairs(8, 1),
                            processing_class = _Tokenizer())


def test_trainer_logs_trl_metrics_saves_and_resumes_to_the_same_weights(tmp_path, monkeypatch):
    from transformers import TrainerCallback

    seen, active, forward = [], [], MLXRewardModel.hidden_states
    monkeypatch.setattr(MLXRewardModel, "hidden_states", lambda self, ids: active.append(mlx_training_patches_active()) or forward(self, ids))

    class Record(TrainerCallback):
        on_log = lambda self, args, state, control, logs = None, **kwargs: seen.append(dict(logs))

    from types import SimpleNamespace
    charted, points = {}, []
    writer = SimpleNamespace(add_scalar = lambda name, value, step: points.append((name, step)) or charted.setdefault(name, value), close = lambda: None)
    monkeypatch.setattr("unsloth_zoo.mlx.trainer.MLXTrainer._setup_report_to_callbacks", lambda reporters: setattr(reporters, "_report_to_handles", (None, writer)) or setattr(reporters, "_report_to_callbacks", (lambda *a: points.append(("callback", a[0])),) * 2))
    trainer = _trainer(tmp_path / "full")
    reseeded = _trainer(tmp_path / "reseeded", seed = 4)
    orders = [sum(run._epoch_batches(epoch), []) for run, epoch in ((trainer, 0), (trainer, 0), (trainer, 1), (reseeded, 0))]
    assert orders[0] == orders[1] and orders[0] not in (*orders[2:4], sorted(orders[0])) and sorted(orders[2]) == list(range(24)), "each epoch shuffles by the seed"
    trainer.callback_handler.add_callback(Record())
    before = {k: np.array(v) for k, v in tree_flatten(trainer.model.trainable_parameters())}
    trainer.train()
    after = dict(tree_flatten(trainer.model.trainable_parameters()))
    assert any(np.abs(np.array(after[k]) - v).max() > 0 for k, v in before.items() if k.endswith("lora_b"))
    assert np.abs(np.array(after["score.weight"]) - before["score.weight"]).max() > 0
    train_logs, eval_logs = ([log for log in seen if key in log] for key in ("learning_rate", "eval_loss"))
    assert len(train_logs) == 4 and {"accuracy", "margin", "mean_reward", "num_tokens"} <= set(train_logs[0])
    assert len(eval_logs) == 2 and {"eval_accuracy", "eval_margin"} <= set(eval_logs[-1])
    assert charted["train/accuracy"] == train_logs[0]["accuracy"] and charted["eval/margin"] == eval_logs[0]["eval_margin"], "report_to charts every scalar"
    assert report_scalars((None, writer), {"f1": np.float32(0.5), "t": torch.tensor(0.25)}, 99) is None and all(name != "callback" for name, _ in points), "not the base reporter"
    assert {("train/f1", 99), ("train/t", 99)} <= set(points) and points.count(("train/loss", 2)) == 1, "charted once, NumPy and torch scalars too"
    score = lambda key: np.array([trainer.model(mx.array([row[key]])).item() for row in _pairs(8, 1)])
    assert (score("chosen_ids") > score("rejected_ids")).mean() > 0.5
    assert (tmp_path / "full" / "checkpoint-4" / "trainable.safetensors").is_file() and True in active and not mlx_training_patches_active()

    resumed = _trainer(tmp_path / "full")
    resumed.train(resume_from_checkpoint = str(tmp_path / "full" / "checkpoint-4"))
    again = dict(tree_flatten(resumed.model.trainable_parameters()))
    assert all(np.allclose(np.array(again[name]), np.array(value), atol = 1e-6) for name, value in after.items())
    still = _trainer(tmp_path / "still", max_steps = 1, save_steps = 0)
    still.args.learning_rate, head = 0.0, np.array(still.model.score.weight)
    still.train()
    assert np.array_equal(np.array(still.model.score.weight), head), "the head trains at args.learning_rate as set before train()"


def test_evaluate_tokenizes_raw_rows_and_reads_rewards_before_the_metrics_hook(tmp_path, monkeypatch):
    monkeypatch.setattr("unsloth_zoo.mlx.reward._trl_softmaxes_predictions", lambda: False)
    decoder = _decoder()
    decoder._tokenizer = _Tokenizer()
    rows = [{"chosen": "t5 t7", "rejected": "t5 t8"}, {"prompt": "t3 ", "chosen": "t9", "rejected": "t4 t4"},
            {"chosen": "t6", "rejected": "t11 t12 t13"}, {"chosen": "t20 t21", "rejected": "t22"}]
    trainer = MLXRewardTrainer(decoder, args = MLXRewardConfig(output_dir = str(tmp_path), max_length = 32, per_device_eval_batch_size = 4),
        eval_dataset = {"held": rows}, compute_metrics = lambda p: {"picked": float(p.label_ids == () and (p.predictions[:4] > p.predictions[4:]).mean())},
        preprocess_logits_for_metrics = lambda logits, labels: logits[:, 0] if labels == () else None)
    metrics = trainer.evaluate(eval_dataset = rows, ignore_keys = ["past_key_values"])
    assert metrics["eval_accuracy"] == metrics["eval_picked"] and metrics["eval_num_tokens"] == 0
    held = trainer.evaluate()
    assert held["eval_held_picked"] == held["eval_accuracy"] == trainer.evaluate("held")["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = lambda prediction: {"accuracy": -1.0}
    # As TRL 1.x: built-ins log as eval_* whatever the prefix, replacing a same-named custom metric only there.
    split = trainer.evaluate()
    assert split["eval_held_accuracy"] == -1.0 and split["eval_accuracy"] == metrics["eval_accuracy"]
    other = trainer.evaluate(eval_dataset = rows, metric_key_prefix = "heldout")
    assert other["heldout_accuracy"] == -1.0 and other["eval_accuracy"] == metrics["eval_accuracy"]
    trainer._update_callback_best_metric = (best := []).append
    trainer.evaluate(eval_dataset = {"a": rows, "b": rows[:2]})
    assert len(best) == 1 and {"eval_a_loss", "eval_b_loss"} <= set(best[0])
    trainer.compute_metrics = lambda prediction: (  # a metrics hook that itself predicts
        setattr(trainer, "compute_metrics", None) or {"accuracy": -1.0, "inner": trainer.predict(rows[:2]).metrics["test_accuracy"]})
    assert trainer.evaluate(eval_dataset = rows)["eval_accuracy"] == metrics["eval_accuracy"]
    trainer.compute_metrics = trainer.preprocess_logits_for_metrics = None
    trainer.args.per_device_eval_batch_size = 3
    output = trainer.predict(rows)
    batches = [np.concatenate(np.split(b, 2), axis = 1) for b in (output.predictions[:6], output.predictions[6:])]
    for key, stat in (("accuracy", lambda b: (b[:, 0] > b[:, 1]).mean()), ("max_reward", np.max), ("min_reward", np.min)):
        assert output.metrics[f"test_{key}"] == pytest.approx(np.mean([stat(b) for b in batches]), rel = 1e-5), "TRL averages per batch"
    assert output.predictions.shape == (8, 1) and output.label_ids == (), "TRL 1.x: per batch chosen then rejected, no labels"
    monkeypatch.setattr("unsloth_zoo.mlx.reward._trl_softmaxes_predictions", lambda: True)
    assert np.allclose(trainer.predict(rows).predictions, torch.tensor(np.concatenate(batches)).softmax(dim = 1).numpy(), atol = 1e-6), "TRL 0.23: softmaxed (chosen, rejected) pairs"
    trainer.args.max_length = 1
    with pytest.raises(ValueError, match = "max_length=1"):
        trainer.evaluate(eval_dataset = rows)
    # As TRL: the eos_token override lands on the tokenizer before padding falls back to EOS.
    tokenizer = _Tokenizer(pad = False)
    no_pad = MLXRewardTrainer(_decoder(), args = MLXRewardConfig(output_dir = str(tmp_path), eos_token = "t9"),
                              processing_class = tokenizer)
    assert no_pad.pad_token_id == 9 and (tokenizer.eos_token, tokenizer.pad_token) == ("t9", "t9")


def test_head_saves_need_a_tokenizer_and_leave_the_model_as_it_was(tmp_path):
    with pytest.raises(ValueError, match = "tokenizer"):
        MLXRewardModel(_decoder(lora = False)).save_pretrained(tmp_path / "untokenized")
    assert not any((tmp_path / "untokenized").iterdir()), "refused before writing"
    nn.quantize(quantized := _decoder(lora = False), group_size = 32)
    quantized.freeze()
    MLXRewardModel(quantized, pad_token_id = PAD).save_pretrained(tmp_path / "head", _Tokenizer())
    assert isinstance(quantized.layers[0].self_attn.q_proj, nn.QuantizedLinear) and quantized.training, "saving left the live model as it was"


def test_head_saves_and_refuses_a_model_of_another_width(tmp_path, monkeypatch):
    from unsloth_zoo.mlx import loader

    model = MLXRewardModel(_decoder(), pad_token_id = PAD, seed = 1)
    model.save_head(tmp_path)
    calls = []
    monkeypatch.setattr(loader.FastMLXModel, "from_pretrained", lambda path, **kwargs: calls.append(kwargs) or (_decoder(2, False), None))
    fresh, _ = load_reward_model(tmp_path)
    (tmp_path / "adapter_config.json").write_text("{}")
    load_reward_model(tmp_path)
    assert calls == [{"dtype": "float32", "text_only": True, "load_in_4bit": False}, {"dtype": "float32", "text_only": True}], "reloads as saved"
    assert np.array_equal(np.array(fresh.score.weight), np.array(model.score.weight))
    other = MLXRewardModel(_decoder(), pad_token_id = PAD)
    other.score = nn.Linear(16, 1, bias = False)
    with pytest.raises(ValueError, match = "hidden_size"):
        other.load_head(tmp_path)


def _checkpoint(folder, family = qwen3):
    from dataclasses import asdict

    model = family.Model(family.ModelArgs(model_type = family.__name__.split(".")[-1], hidden_size = 64, num_hidden_layers = 1, intermediate_size = 128,
        num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32, rms_norm_eps = 1e-6, vocab_size = VOCAB,
        max_position_embeddings = 128, rope_theta = 500.0, tie_word_embeddings = False))
    folder.mkdir()
    model.save_weights(str(folder / "model.safetensors"))
    (folder / "config.json").write_text(json.dumps(asdict(model.args)))
    _Tokenizer().save_pretrained(folder)
    return str(folder)


def test_trainer_builds_the_model_from_trls_options(tmp_path, monkeypatch):
    from peft import LoraConfig, PromptTuningConfig
    from transformers import BitsAndBytesConfig

    from unsloth_zoo.mlx import loader

    base, rows = _checkpoint(tmp_path / "base"), _pairs(4, 0)
    args = MLXRewardConfig(output_dir = str(tmp_path / "o"), max_steps = 1, save_steps = 0, model_init_kwargs = {"torch_dtype": "float32", "device_map": "auto"})
    names = lambda trainer: {k for k, _ in tree_flatten(trainer.model.trainable_parameters())}
    full = MLXRewardTrainer(base, args = args, train_dataset = rows)
    assert names(full) == {k for k, _ in tree_flatten(full.model.parameters())}, "a name with no peft_config trains every weight"
    assert full.model.model.model.embed_tokens.weight.dtype == mx.float32 and full.model.model._unsloth_full_finetuning
    lora = LoraConfig(r = 4, lora_alpha = 8, target_modules = ["q_proj"], task_type = "SEQ_CLS", modules_to_save = ["score"])
    adapted = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = lora, quantization_config = BitsAndBytesConfig(load_in_4bit = True))
    assert names(adapted) == {"score.weight"} | {k for k in names(adapted) if ".lora_" in k} and len(names(adapted)) == 3
    assert isinstance(adapted.model.model.model.layers[0].mlp.up_proj, nn.QuantizedLinear)
    adapted.train()
    adapted.save_model()
    again = MLXRewardTrainer(str(tmp_path / "o"), args = args, train_dataset = rows)
    assert np.allclose(*(np.array(m(mx.array([rows[0]["chosen_ids"]]))) for m in (again.model, adapted.model)), atol = 1e-5), "a saved reward model loads by name"
    built = MLXRewardTrainer("org/unused", args = args, train_dataset = rows, processing_class = _Tokenizer(), model_init = lambda trial: _decoder())
    assert isinstance(built.model, MLXRewardModel)
    with pytest.raises(ValueError, match = "through adapters"):
        MLXRewardTrainer(base, args = args, train_dataset = rows, quantization_config = BitsAndBytesConfig(load_in_8bit = True))
    with pytest.raises(ValueError, match = "either on the trainer"):
        MLXRewardTrainer(base, args = MLXRewardConfig(output_dir = "o", model_init_kwargs = {"quantization_config": {}}), train_dataset = rows, quantization_config = BitsAndBytesConfig(load_in_4bit = True), peft_config = lora)
    with pytest.raises(NotImplementedError, match = "layers_to_transform, bias"):
        MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4, layers_to_transform = [0], bias = "all"))
    default = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4))
    assert {k.split(".")[-2] for k in names(default) if ".lora_" in k} == {"q_proj", "v_proj"}, "PEFT's own default targets"
    pattern = MLXRewardTrainer(base, args = args, train_dataset = rows, peft_config = LoraConfig(r = 4, target_modules = r".*\.(q|o)_proj"))
    assert {k.split(".")[-2] for k in names(pattern) if ".lora_" in k} == {"q_proj", "o_proj"}, "a target_modules regex, as PEFT"
    with pytest.raises(NotImplementedError, match = "picks only some"):
        MLXRewardTrainer(_decoder(lora = False), args = args, train_dataset = rows, processing_class = _Tokenizer(), peft_config = LoraConfig(r = 4, target_modules = r".*layers\.0\..*q_proj"))
    with pytest.raises(NotImplementedError, match = "PROMPT_TUNING"):
        MLXRewardTrainer(_decoder(lora = False), args = args, train_dataset = rows, processing_class = _Tokenizer(),
                         peft_config = PromptTuningConfig(task_type = "SEQ_CLS", num_virtual_tokens = 2))
    with pytest.raises(ValueError, match = "already has LoRA"):
        MLXRewardTrainer(_decoder(), args = args, train_dataset = rows, processing_class = _Tokenizer(), peft_config = lora)
    plain, attach = _decoder(lora = False), loader.FastMLXModel.get_peft_model
    trained = [k for k, _ in tree_flatten(plain.trainable_parameters())]

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt(attach(*args, **kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(loader.FastMLXModel, "get_peft_model", interrupted)
        with pytest.raises(KeyboardInterrupt):
            reward._apply_peft_config(plain, lora)
    assert [k for k, _ in tree_flatten(plain.trainable_parameters())] == trained, "a failed attach leaves the model as it was"


def test_custom_collators_and_pad_multiples_train_as_native_batches(tmp_path):
    def left_pad(layout):
        def collate(features):
            sides = [[f["input_ids_chosen"] for f in features], [f["input_ids_rejected"] for f in features]]
            width = max(len(ids) for side in sides for ids in side)
            pad = lambda side: (np.array([[PAD] * (width - len(x)) + x for x in side]), np.array([[0] * (width - len(x)) + [1] * len(x) for x in side]))
            (chosen, chosen_mask), (rejected, rejected_mask) = map(pad, sides)
            if layout == "0.23":
                return {"input_ids_chosen": chosen, "attention_mask_chosen": chosen_mask, "input_ids_rejected": rejected,
                        "attention_mask_rejected": rejected_mask, "return_loss": True}
            return {"input_ids": np.concatenate([chosen, rejected]), "attention_mask": np.concatenate([chosen_mask, rejected_mask])}
        return collate

    def losses(name, collator = None, **overrides):
        trainer = _trainer(tmp_path / name, max_steps = 2, logging_steps = 1, save_steps = 0, eval_steps = 0, **overrides)
        trainer.data_collator = collator
        trainer.train()
        return [log["loss"] for log in trainer.state.log_history if "loss" in log]

    from trl.trainer import utils as trl_utils

    native = losses("native")
    assert np.allclose(losses("multiple", pad_to_multiple_of = 16), native, atol = 1e-5)
    assert _trainer(tmp_path / "m", pad_to_multiple_of = 16)._step().collate(_pairs(2, 0))["input_ids"].shape[1] % 16 == 0
    width = lambda name, **k: _trainer(tmp_path / name, **k)._step().collate(_pairs(2, 0))["input_ids"].shape
    assert width("auto", pad_to_multiple_of = "auto") == width("plain"), "TRL's auto pads nothing here"
    own = getattr(trl_utils, "RewardDataCollatorWithPadding", None)  # newer TRL has none
    for name, collator in (("0.23", left_pad("0.23")), ("1.x", left_pad("1.x")), *([("trl", own(_Tokenizer()))] if own else [])):
        assert np.allclose(losses(name, collator), native, atol = 1e-5), name
    weights = []
    MLXRewardTrainer(_decoder(), args = MLXRewardConfig(output_dir = str(tmp_path / "w"), max_steps = 1, save_steps = 0, remove_unused_columns = False), processing_class = _Tokenizer(),
                     train_dataset = [dict(row, weight = 2.0) for row in _pairs(4, 0)], data_collator = lambda fs: weights.extend(f["weight"] for f in fs) or left_pad("1.x")(fs)).train()
    assert weights == [2.0] * 4, "as TRL with remove_unused_columns=False, the collator sees the dataset's columns"
    constant = lambda features: {"input_ids": np.full((2 * len(features), 3), 5)}
    assert not np.allclose(losses("constant", constant), native, atol = 1e-3), "the collator's tokens are the ones scored"


def test_chat_template_path_sets_or_clones_the_template(tmp_path):
    (tmp_path / "t.jinja").write_text("{{ messages[0]['content'] }}")
    assert _trainer(tmp_path / "a", chat_template_path = str(tmp_path / "t.jinja")).processing_class.chat_template == "{{ messages[0]['content'] }}"
    source = _Tokenizer()
    source.add_special_tokens({"additional_special_tokens": ["<|im_start|>", "<|im_end|>"]})
    source.eos_token, source.chat_template = "<|im_end|>", "{{ messages[1]['content'] }}"
    source.save_pretrained(tmp_path / "source")
    trainer = _trainer(tmp_path / "b", chat_template_path = str(tmp_path / "source"))
    tokenizer, embed = trainer.processing_class, np.array(trainer.model.model.model.embed_tokens.weight)
    assert (tokenizer.chat_template, tokenizer.eos_token, len(tokenizer.get_vocab()), embed.shape[0]) == (source.chat_template, "<|im_end|>", 128, 128)
    assert np.allclose(embed[VOCAB:], embed[:VOCAB].mean(axis = 0), atol = 1e-6), "new rows start at the mean row"
    from peft import LoraConfig

    half = _decoder(lora = False)
    half.set_dtype(mx.float16)
    half = reward._apply_peft_config(half, LoraConfig(r = 4, target_modules = ["q_proj"], modules_to_save = ["embed_tokens"]))
    reward._resize_token_embeddings(half, 128)
    embed = half.model.embed_tokens
    assert (embed.weight.shape[0], embed.weight.dtype, embed(mx.array([[3]])).dtype) == (128, mx.float32, mx.float16), \
        "the grown table still trains in float32 and feeds a float16 decoder"
    assert MLXRewardModel(half)._head_config()["dtype"] == "float16", "the model reloads in its own dtype"
    adapted = MLXRewardTrainer(_decoder(lora = False), args = MLXRewardConfig(output_dir = "o", chat_template_path = str(tmp_path / "source")),
                               train_dataset = _pairs(4, 0), processing_class = _Tokenizer(), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
    assert "model.model.embed_tokens.weight" in dict(tree_flatten(adapted.model.trainable_parameters())), "TRL trains the added rows"
    from transformers import AutoModelForSequenceClassification

    named = MLXRewardTrainer(_checkpoint(tmp_path / "base"), args = MLXRewardConfig(output_dir = str(tmp_path / "c"), chat_template_path = str(tmp_path / "source")),
                             train_dataset = _pairs(4, 0), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
    named.save_model()
    named.model.save_pretrained(tmp_path / "d")
    reloaded, tokenizer = load_reward_model(str(tmp_path / "c"))
    assert len(tokenizer.get_vocab()) == len(load_reward_model(str(tmp_path / "d"))[1].get_vocab()) == 128, "the adapters reload with their tokenizer"
    for name, model in (("x", named.model), ("y", reloaded)):
        model.save_pretrained_merged(tmp_path / name)
    assert all(AutoModelForSequenceClassification.from_pretrained(tmp_path / name).config.vocab_size == 128 for name in "xy")


def test_sequence_classifiers_round_trip_with_transformers_and_peft(tmp_path, monkeypatch):
    from mlx_lm.models import llama  # its ModelArgs, unlike qwen3's, does not read transformers 5's rope_parameters
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification

    base = _checkpoint(tmp_path / "base", llama)
    ids = np.array([[5, 9, 3, 7, EOS], [6, 2, EOS, PAD, PAD]])
    torch_scores = lambda model: model(torch.tensor(ids)).logits.detach().numpy()[:, 0]
    mlx_scores = lambda model: np.array(model(mx.array(ids)))[:, 0]

    torch.manual_seed(0)
    # The classifier pads with 9, not the tokenizer's pad: its own config decides which token scores.
    classifier = AutoModelForSequenceClassification.from_pretrained(base, num_labels = 1, pad_token_id = 9).eval()
    classifier.save_pretrained(tmp_path / "hf")
    _Tokenizer().save_pretrained(tmp_path / "hf")  # as TRL's save_model writes it
    loaded, _ = load_reward_model(str(tmp_path / "hf"), dtype = "float32")
    assert np.allclose(mlx_scores(loaded), torch_scores(classifier), atol = 1e-4), "a transformers classifier loads"
    by_name = MLXRewardTrainer(str(tmp_path / "hf"), args = MLXRewardConfig(output_dir = "o", model_init_kwargs = {"dtype": "float32"}), train_dataset = _pairs(4, 0))
    classifier.config.pad_token_id = by_name.processing_class.pad_token_id  # as TRL sets it from the tokenizer when training
    assert np.allclose(mlx_scores(by_name.model), torch_scores(classifier), atol = 1e-4)
    from unsloth_zoo.mlx import loader, reward

    downloads, download = [], loader._mlx_download
    with monkeypatch.context() as patch:
        patch.setattr(loader, "_mlx_download", lambda name, revision = None, allow_patterns = None: downloads.append((revision, allow_patterns, os.environ.get("HF_TOKEN"))) or download(name))
        hub = {"dtype": "float32", "revision": "v1", "token": "t"}
        tuned = MLXRewardTrainer(str(tmp_path / "hf"), args = MLXRewardConfig(output_dir = str(tmp_path / "tuned"), model_init_kwargs = hub, max_steps = 1, save_steps = 0),
                                 train_dataset = _pairs(4, 0), peft_config = LoraConfig(r = 4, target_modules = ["q_proj"]))
        tuned.train()
        tuned.save_model()
        tuned.model.eval()
        assert json.loads((tmp_path / "tuned" / "adapter_config.json").read_text())["base_model_revision"] == "v1", "adapters record the classifier's revision"
        reloaded = load_reward_model(str(tmp_path / "tuned"), dtype = "float32", token = "t")[0]
    assert [d for d in downloads if d[1] == reward._CLASSIFIER_FILES] == [("v1", reward._CLASSIFIER_FILES, "t")] * 2, "the pinned revision and token, at load and reload"
    assert np.allclose(mlx_scores(reloaded), mlx_scores(tuned.model), atol = 1e-4), "LoRA over a classifier reloads"

    adapted = get_peft_model(classifier, LoraConfig(r = 4, target_modules = ["q_proj"], task_type = "SEQ_CLS"))
    torch.nn.init.normal_(adapted.base_model.model.model.layers[0].self_attn.q_proj.lora_B["default"].weight)
    adapted.peft_config["default"].base_model_name_or_path = base
    adapted.save_pretrained(tmp_path / "peft")
    loaded, _ = load_reward_model(str(tmp_path / "peft"), dtype = "float32")
    assert np.allclose(mlx_scores(loaded), torch_scores(adapted.eval()), atol = 1e-4), "a PEFT SEQ_CLS adapter loads"
    adapted.peft_config["default"].base_model_name_or_path, adapted.peft_config["default"].revision = str(tmp_path / "hf"), "v1"
    adapted.save_pretrained(tmp_path / "peft2")
    classifier.config.pad_token_id, downloads = 9, []  # PEFT pools at the classifier's own pad_token_id
    with monkeypatch.context() as patch:
        patch.setattr(loader, "_mlx_download", lambda name, revision = None, allow_patterns = None: downloads.append(revision) or download(name))
        peft2 = load_reward_model(str(tmp_path / "peft2"), dtype = "float32")[0]
    assert "v1" in downloads and np.allclose(mlx_scores(peft2), torch_scores(adapted), atol = 1e-4), "over a pinned classifier too"

    trainer = _trainer(tmp_path / "trained", max_steps = 2, save_steps = 0, eval_steps = 0)
    trainer.train()
    model, before = trainer.model, mlx_scores(trainer.model)
    model.train()
    model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    assert model.training and model.model.training and any(".lora_a" in k for k, _ in tree_flatten(model.trainable_parameters())), "the live model keeps its adapters"
    files, replace, failed = lambda: {f.name: f.read_bytes() for f in (tmp_path / "export").iterdir()}, reward.os.replace, []
    kept = files()
    with monkeypatch.context() as patch:
        patch.setattr(reward.os, "replace", lambda a, b: (failed.append(b) or 1 / 0) if b == tmp_path / "export" / "model.safetensors" and not failed else replace(a, b))
        with pytest.raises(ZeroDivisionError):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
        patch.setitem(sys.modules, "torch", None)
        with pytest.raises(ImportError, match = "needs torch"):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    with monkeypatch.context() as patch:
        patch.setattr(reward.os, "replace", lambda a, b: 1 / 0 if b == tmp_path / "export" / "model.safetensors" else replace(a, b))
        with pytest.raises(RuntimeError, match = "earlier save's files are in"):
            model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    for backup in (tmp_path / "export").glob(".unsloth-replaced-*"):
        [replace(item, tmp_path / "export" / item.name) for item in backup.iterdir()] and backup.rmdir()
    assert files() == kept and not list((tmp_path / "export").glob(".unsloth-*")), "a failed save keeps the earlier one, or its files when restoring fails"
    model.eval()
    assert np.array_equal(mlx_scores(model), before)
    exported = AutoModelForSequenceClassification.from_pretrained(tmp_path / "export", torch_dtype = torch.float32).eval()
    assert np.allclose(torch_scores(exported), before, atol = 1e-4), "the export loads in transformers"
    load_reward_model(str(tmp_path / "export"), dtype = "float32")[0].save_pretrained(tmp_path / "native", _Tokenizer())
    load_reward_model(str(tmp_path / "native"), dtype = "float32")[0].save_pretrained_merged(tmp_path / "native", _Tokenizer())
    assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "native"), dtype = "float32")[0]), before, atol = 1e-4), "exported over its own folder"
    model.save_pretrained(tmp_path / "export", _Tokenizer())
    assert not list((tmp_path / "export").glob("model*")) and not (tmp_path / "export" / "config.json").exists(), "the export's files go"
    model.save_pretrained_merged(tmp_path / "export", _Tokenizer())
    assert not list((tmp_path / "export").glob("*adapter*")) and not list((tmp_path / "export").glob("reward_head*"))
    loaded.score.weight = 2 * loaded.score.weight
    loaded.save_pretrained_merged(tmp_path / "peft", _Tokenizer())
    assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "peft"), dtype = "float32")[0]), mlx_scores(loaded), atol = 1e-4), "exported over its PEFT source"
    for save in (tuned.model.save_pretrained, tuned.model.save_pretrained_merged):
        save(tmp_path / "hf")
        assert np.allclose(mlx_scores(load_reward_model(str(tmp_path / "hf"), dtype = "float32")[0]), mlx_scores(tuned.model), atol = 1e-4), f"{save.__name__} over the classifier"


@pytest.mark.parametrize("name", SUPPORTED_MLX_OPTIMIZERS)
def test_every_mlx_optimizer_decays_as_torch_and_updates_float16(name):
    from unsloth_zoo.mlx.reward import build_optimizer

    weight, grad = np.array([[0.5, -1.0], [2.0, 0.25]], np.float32), np.array([[0.1, 0.0], [-0.3, 0.2]], np.float32)
    optimizer = build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
    optimizer.learning_rate, params = 0.1, {"w": mx.array(weight)}
    assert ("8bit" in name) == hasattr(optimizer, "is_quantizable"), "8-bit options keep packed moments"
    for _ in range(2):
        params = optimizer.apply_gradients({"w": mx.array(grad)}, params)
    reference = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD, "rmsprop": torch.optim.RMSprop, "adamax": torch.optim.Adamax, "adadelta": torch.optim.Adadelta, "adagrad": lambda *a, **k: torch.optim.Adagrad(*a, eps = 1e-10, **k)}
    if name in reference:
        expected = reference[name]([tensor := torch.tensor(weight, requires_grad = True)], lr = 0.1, weight_decay = 0.5)
        for _ in range(2):
            tensor.grad = torch.tensor(grad)
            expected.step()
        assert np.allclose(np.array(params["w"]), tensor.detach().numpy(), atol = 1e-5), name
    if name == "muon":
        plain, expected = optim.Muon(0.1, weight_decay = 0.0), mx.array(weight)
        for _ in range(2): expected = plain.apply_gradients({"w": mx.array(grad)}, {"w": expected * 0.95})["w"]  # noqa: E701
        assert np.allclose(np.array(params["w"]), np.array(expected), atol = 1e-5), "Muon decays decoupled, as MLX SFT"
    half = build_optimizer(MLXRewardConfig(output_dir = "o", optim = name), 0.5)
    half.learning_rate = 0.1
    updated = half.apply_gradients({"w": mx.zeros((2, 2), mx.float16)}, {"w": mx.array(weight).astype(mx.float16)})["w"]
    assert updated.dtype == mx.float16 and np.isfinite(np.array(updated)).all(), "a zero float16 gradient stays finite"


def test_reward_trainer_builds_the_configured_optimizer_without_decaying_norms(tmp_path):
    trainer = _trainer(tmp_path, optim = "lion", weight_decay = 0.5, max_steps = 1, save_steps = 0, eval_steps = 0)
    trainer.train()
    trainer.model.model.model.norm.unfreeze()
    assert {decay: (type(optimizer), optimizer.weight_decay) for (_, decay), (_, optimizer) in trainer._optimizers().items()} == {True: (optim.Lion, 0.5), False: (optim.Lion, 0.0)}


# ---- PPO -------------------------------------------------------------------------------------------------------------


def _trl_block(logprobs, ref_logprobs, values, scores, sequence_lengths, new_logprobs, vpred, args):
    """TRL 0.23's PPOTrainer.train tensor code, verbatim but for the names, on one micro-batch."""
    core = pytest.importorskip("trl.core")  # newer TRL has none
    t = lambda x: torch.tensor(np.array(x), dtype = torch.float32)
    logprobs, ref_logprobs, values, scores, new_logprobs, vpred = map(t, (logprobs, ref_logprobs, values, scores, new_logprobs, vpred))
    sequence_lengths = torch.tensor(sequence_lengths)
    response_idxs = torch.arange(logprobs.shape[1]).repeat(logprobs.shape[0], 1)
    padding_mask = response_idxs > sequence_lengths.unsqueeze(1)
    logprobs, ref_logprobs = (torch.masked_fill(x, padding_mask, 1.0) for x in (logprobs, ref_logprobs))
    sequence_lengths_p1 = sequence_lengths + 1
    padding_mask_p1 = response_idxs > (sequence_lengths_p1.unsqueeze(1))
    values = torch.masked_fill(values, padding_mask_p1, 0)
    logr = ref_logprobs - logprobs
    kl = -logr if args.kl_estimator == "k1" else (logr.exp() - 1) - logr
    non_score_reward = -args.kl_coef * kl
    rewards = non_score_reward.clone()
    actual_start = torch.arange(rewards.size(0))
    actual_end = torch.where(sequence_lengths_p1 < rewards.size(1), sequence_lengths_p1, sequence_lengths)
    rewards[actual_start, actual_end] += scores
    if args.whiten_rewards:
        rewards = core.masked_whiten(rewards, mask = ~padding_mask_p1, shift_mean = False)
        rewards = torch.masked_fill(rewards, padding_mask_p1, 0)
    lastgaelam, advantages_reversed, gen_length = 0, [], logprobs.shape[1]
    for step in reversed(range(gen_length)):
        nextvalues = values[:, step + 1] if step < gen_length - 1 else 0.0
        delta = rewards[:, step] + args.gamma * nextvalues - values[:, step]
        lastgaelam = delta + args.gamma * args.lam * lastgaelam
        advantages_reversed.append(lastgaelam)
    advantages = torch.stack(advantages_reversed[::-1], axis = 1)
    returns = advantages + values
    advantages = core.masked_whiten(advantages, ~padding_mask)
    advantages = torch.masked_fill(advantages, padding_mask, 0)

    new_logprobs = torch.masked_fill(new_logprobs, padding_mask, 1.0)
    vpred = torch.masked_fill(vpred, padding_mask_p1, 0)
    vpredclipped = torch.clamp(vpred, values - args.cliprange_value, values + args.cliprange_value)
    vf_loss = 0.5 * core.masked_mean(torch.max(torch.square(vpred - returns), torch.square(vpredclipped - returns)), ~padding_mask_p1)
    ratio = torch.exp(new_logprobs - logprobs)
    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - args.cliprange, 1.0 + args.cliprange)
    pg_loss = core.masked_mean(torch.max(pg_losses, pg_losses2), ~padding_mask)
    return {"rewards": rewards, "advantages": advantages, "returns": returns, "loss": pg_loss + args.vf_coef * vf_loss, "pg_loss": pg_loss, "vf_loss": vf_loss}


@pytest.mark.parametrize("kl_estimator, whiten_rewards", [("k1", False), ("k3", True)])
def test_rewards_advantages_and_losses_match_trl(kl_estimator, whiten_rewards):
    args = reward.MLXPPOConfig(kl_estimator = kl_estimator, whiten_rewards = whiten_rewards, kl_coef = 0.3, gamma = 0.97, lam = 0.9)
    rng, rows, width = np.random.default_rng(0), 9, 6
    # A full row (score at its own last token), short rows, and one with no valid token.
    sequence_lengths = np.array([5, 2, 0, -1, 3, 4, 1, 5, 2])
    logprobs, ref_logprobs, new_logprobs = (rng.normal(-2, 0.5, (rows, width)) for _ in range(3))
    values, vpred, scores = rng.normal(0, 1, (rows, width)), rng.normal(0, 1, (rows, width)), rng.normal(0, 2, rows)
    expected = _trl_block(logprobs, ref_logprobs, values, scores, sequence_lengths, new_logprobs, vpred, args)

    lengths, steps = mx.array(sequence_lengths), mx.arange(width)[None, :]
    padding_mask, padding_mask_p1 = steps > lengths[:, None], steps > (lengths + 1)[:, None]
    lp = mx.where(padding_mask, reward.INVALID_LOGPROB, mx.array(logprobs, mx.float32))
    ref = mx.where(padding_mask, reward.INVALID_LOGPROB, mx.array(ref_logprobs, mx.float32))
    vals = mx.where(padding_mask_p1, 0.0, mx.array(values, mx.float32))
    rewards, _, _ = reward._ppo_rewards(lp, ref, mx.array(scores, mx.float32), lengths, args.kl_coef, args.kl_estimator)
    if whiten_rewards:
        rewards = mx.where(padding_mask_p1, 0.0, reward.masked_whiten(rewards, mx.logical_not(padding_mask_p1), shift_mean = False))
    advantages = reward.gae_advantages(rewards, vals, args.gamma, args.lam)
    returns = advantages + vals
    advantages = mx.where(padding_mask, 0.0, reward.masked_whiten(advantages, mx.logical_not(padding_mask)))
    new = mx.where(padding_mask, reward.INVALID_LOGPROB, mx.array(new_logprobs, mx.float32))
    vp = mx.where(padding_mask_p1, 0.0, mx.array(vpred, mx.float32))
    loss, stats = reward.ppo_losses(new, lp, advantages, vp, vals, returns, mx.logical_not(padding_mask), mx.logical_not(padding_mask_p1), args)
    assert [name for name, got in (("rewards", rewards), ("advantages", advantages), ("returns", returns)) if not np.allclose(np.array(got), expected[name].numpy(), atol = 1e-5)] == []
    for name, got in (("loss", loss), ("pg_loss", stats["pg_loss"]), ("vf_loss", stats["vf_loss"])):
        assert got.item() == pytest.approx(expected[name].item(), rel = 1e-5, abs = 1e-6), name


def test_right_padded_rows_score_each_response_as_alone():
    policy = _decoder(seed = 4, lora = False)
    value = MLXRewardModel(_decoder(seed = 5, lora = False), pad_token_id = PAD)
    prompts, responses = [[3, 4, 5, 6, 7], [9, 10]], [[11, 12, EOS], [13, 14, 15]]
    (trainer := reward.MLXPPOTrainer.__new__(reward.MLXPPOTrainer)).pad_token_id = PAD
    ids, padded, positions = trainer._pad(prompts, responses)
    logprobs, _ = reward._response_logprobs(policy, ids, positions, padded, 0.7)
    values = reward._token_values(value, ids, positions)
    for row, (prompt, response) in enumerate(zip(prompts, responses)):
        alone = mx.array([prompt + response])
        lp, _ = reward._response_logprobs(policy, alone, reward._response_positions([len(prompt)], len(response)), mx.array([response]), 0.7)
        assert np.allclose(np.array(logprobs[row]), np.array(lp[0]), atol = 1e-4), row
        # The logits before each response token score it.
        logits = policy(alone)[0, len(prompt) - 1:-1].astype(mx.float32) / 0.7
        direct = (logits - mx.logsumexp(logits, axis = -1, keepdims = True))[mx.arange(len(response)), mx.array(response)]
        assert np.allclose(np.array(lp[0]), np.array(direct), atol = 1e-4), row
        v = reward._token_values(value, alone, reward._response_positions([len(prompt)], len(response)))
        assert np.allclose(np.array(values[row]), np.array(v[0]), atol = 1e-4), row
        direct = (value.hidden_states(alone)[0, len(prompt) - 1:-1].astype(mx.float32) @ value.score.weight.T)[:, 0]
        assert np.allclose(np.array(v[0]), np.array(direct), atol = 1e-4), row


def test_one_update_starts_on_policy_and_trains_policy_and_value_only(tmp_path, monkeypatch):
    policy = _decoder(seed = 6)
    reward_model = MLXRewardModel(_decoder(seed = 7, lora = False), pad_token_id = PAD, seed = 7)
    value_model = MLXRewardModel(_decoder(seed = 8), pad_token_id = PAD, seed = 8)
    rng = np.random.default_rng(2)
    prompts = [{"input_ids": rng.integers(2, VOCAB, rng.integers(2, 7)).tolist()} for _ in range(8)]
    prompts[0]["input_ids"] = [PAD, prompts[0]["input_ids"][0], PAD, *prompts[0]["input_ids"][1:], PAD]

    def generate(self, batch, update):
        # Distinct lengths, one row without EOS, one that stops at once.
        return [[*rng.integers(2, VOCAB, n).tolist(), EOS][: 5] for n in (4, 1, 0, 6, 2, 3, 4, 1)][: len(batch)]

    monkeypatch.setattr(reward.MLXPPOTrainer, "_generate", generate)
    args = reward.MLXPPOConfig(output_dir = str(tmp_path), per_device_train_batch_size = 4, gradient_accumulation_steps = 2, num_ppo_epochs = 1, total_episodes = 8,
                            learning_rate = 1e-2, warmup_steps = 0, stop_token = "eos", missing_eos_penalty = 1.0, seed = 0, save_steps = 500)
    trainer = reward.MLXPPOTrainer(args, _Tokenizer(), policy, None, reward_model, prompts, value_model = value_model)
    assert trainer.train_dataset[0] == [token for token in prompts[0]["input_ids"] if token != PAD]
    snapshot = lambda module: {k: np.array(v) for k, v in tree_flatten(module.parameters())}
    policy_before, value_before, reward_before = snapshot(policy), snapshot(value_model), snapshot(reward_model)
    active, forward = [], MLXRewardModel.hidden_states
    monkeypatch.setattr(MLXRewardModel, "hidden_states", lambda self, ids: active.append(mlx_training_patches_active()) or forward(self, ids))
    trainer.train()
    assert True in active and not mlx_training_patches_active(), "trains under the training patches, then releases them"
    (log,) = trainer.state.log_history
    # The rollout policy starts at the reference: its LoRA B is zero.
    assert log["objective/kl"] == pytest.approx(0.0, abs = 1e-5)
    changed = lambda before, module: [k for k, v in tree_flatten(module.parameters()) if not np.array_equal(np.array(v), before[k])]
    assert changed(reward_before, reward_model) == []
    assert any(k.endswith("lora_b") for k in changed(policy_before, policy))
    assert "score.weight" in changed(value_before, value_model)
    assert set(changed(policy_before, policy)) <= {k for k, _ in tree_flatten(policy.trainable_parameters())}
    assert (tmp_path / "checkpoint-1" / "adapters.safetensors").is_file(), "a steps run saves its last update"
    assert trainer.state.episode == 8


def test_first_minibatch_ratio_is_one(tmp_path, monkeypatch):
    from types import SimpleNamespace

    seen, original = [], reward.ppo_losses

    def record(*args, **kwargs):
        loss, stats = original(*args, **kwargs)
        seen.append((stats["ratio"].item(), stats["approxkl"].item()))
        return loss, stats

    monkeypatch.setattr(reward, "ppo_losses", record)
    monkeypatch.setattr(reward.MLXPPOTrainer, "_generate", lambda self, batch, update: [[5, 6, EOS], [7], [8, 9, 10, 11]] * 2)
    args = reward.MLXPPOConfig(output_dir = str(tmp_path), per_device_train_batch_size = 6, gradient_accumulation_steps = 1, num_ppo_epochs = 2, total_episodes = 6,
                            learning_rate = 1e-2, warmup_steps = 0, seed = 0, save_steps = 1)
    args.save_strategy = "no"
    prompts = [{"input_ids": ids} for ids in ([3, 4], [3, 4, 5, 6], [9])] * 2
    trainer = reward.MLXPPOTrainer(args, _Tokenizer(), _decoder(seed = 9), None, MLXRewardModel(_decoder(seed = 10, lora = False), pad_token_id = 5), prompts, value_model = MLXRewardModel(_decoder(seed = 11), pad_token_id = PAD))
    assert trainer.reward_model.pad_token_id == 5, "the caller's reward model is left as given"
    written, caps = [], []
    failing = SimpleNamespace(log = lambda *args, **kwargs: written.append("wandb") or 1 / 0, finish = lambda: written.append("finished") or 1 / 0)  # a sink that errors stops nothing
    writer = SimpleNamespace(add_scalar = lambda *entry: written.append(entry), close = lambda: written.append("closed") or 1 / 0)
    score, scored_at = MLXRewardModel.__call__, []
    monkeypatch.setattr(MLXRewardModel, "__call__", lambda self, ids, indices = None: (
        scored_at.extend(zip(np.array(ids).tolist(), np.array(indices).tolist())) if self is trainer.reward_model else None)
        or score(self, ids, indices))
    monkeypatch.setattr(reward.MLXTrainer, "_configure_memory_limits", lambda limits: caps.append(limits.args.memory_limit_gb))
    monkeypatch.setattr(reward.MLXTrainer, "_restore_memory_limits", lambda limits: caps.append("restored"))
    monkeypatch.setattr(reward.MLXTrainer, "_setup_report_to_callbacks", lambda reporters: setattr(reporters, "_report_to_handles", (failing, writer)))
    from transformers import TrainerCallback

    saved_before_end, logs_seen = [], []

    class SaveAtEnd(TrainerCallback):
        on_log = lambda self, args, state, control, logs = None, **kwargs: logs_seen.append(dict(logs))

        def on_train_end(self, args, state, control, **kwargs):
            saved_before_end.append(any(tmp_path.iterdir()))
            control.should_save = True

    trainer.callback_handler.add_callback(SaveAtEnd())
    trainer.train()
    (first_ratio, first_kl), (second_ratio, _) = seen
    assert first_ratio == pytest.approx(1.0, abs = 1e-5) and first_kl == pytest.approx(0.0, abs = 1e-8)
    assert second_ratio != pytest.approx(1.0, abs = 1e-5)
    ratio_var = [log["val/ratio_var"] for log in logs_seen if "val/ratio_var" in log]
    assert ratio_var == [pytest.approx(np.var([first_ratio, second_ratio], ddof = 1), rel = 1e-4)], "sample variance, as TRL"
    assert ("train/val/ratio_var", ratio_var[0], 1) in written and "wandb" in written and written[-2:] == ["finished", "closed"], "report_to gets every scalar"
    assert caps == [args.memory_limit_gb, "restored"], "MLXTrainer's memory caps apply around training"
    assert len(scored_at) == 6 and all(row[i] in (EOS, 7, 11) and row[i + 1:i + 2] in ([], [PAD]) for row, i in scored_at), "the reward reads each response's last token"
    assert saved_before_end == [False], "save_strategy='no' saves nothing of its own"
    assert (tmp_path / "checkpoint-1").is_dir(), "as TRL, should_save set in on_train_end still saves"


@pytest.mark.parametrize("eval_rows", [4, 2])
def test_ppo_takes_trls_peft_collator_accumulation_and_sample_table(tmp_path, monkeypatch, eval_rows):
    from peft import LoraConfig

    from unsloth_zoo.mlx.utils import _fuse_mlx_module, iter_mlx_lora_modules

    policy, probe = _decoder(seed = 6), mx.array([[3, 4, 5, 6]])
    for _, module in iter_mlx_lora_modules(policy):
        module.lora_b = 0.1 * mx.random.normal(module.lora_b.shape, key = mx.random.key(1))
    before, state = np.array(policy(probe)), lambda: ({n for n, _ in iter_mlx_lora_modules(policy)}, {n for n, _ in tree_flatten(policy.trainable_parameters())})
    from unsloth_zoo.mlx import loader

    kept, attach = state(), loader.FastMLXModel.get_peft_model
    with monkeypatch.context() as patch:
        patch.setattr(loader.FastMLXModel, "get_peft_model", lambda *a, **k: (attach(*a, **k), 1 / 0))
        with pytest.raises(ZeroDivisionError):
            reward._apply_peft_config(policy, LoraConfig(r = 4, target_modules = ["k_proj"]), merge_existing = True)
    assert np.array_equal(np.array(policy(probe)), before) and state() == kept, "a failed attach leaves the policy as it was"
    packed = _decoder(lora = False)
    nn.quantize(packed, group_size = 32, bits = 4)
    linear_to_lora_layers(packed, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["self_attn.q_proj"]})
    for _, module in iter_mlx_lora_modules(packed):
        module.lora_b = 0.01 * mx.random.normal(module.lora_b.shape, key = mx.random.key(1))
    exported = {name: _fuse_mlx_module(module, False, key = name) for name, module in iter_mlx_lora_modules(packed)}
    reward._apply_peft_config(packed, LoraConfig(r = 4, target_modules = ["k_proj"]), merge_existing = True)
    assert all(mx.array_equal(dict(packed.named_modules())[name][part], module[part]) for name, module in exported.items() for part in ("weight", "scales", "biases")), "keyed as save_pretrained_merged"
    monkeypatch.setattr(reward.MLXPPOTrainer, "_generate", lambda self, batch, update, temperature = None: [[5, 6, EOS], [7, EOS]] * (len(batch) // 2))
    left_pad = lambda features: {"input_ids": torch.tensor([[PAD] * (4 - len(f["input_ids"])) + [2, *f["input_ids"]] for f in features])}
    args = reward.MLXPPOConfig(output_dir = str(tmp_path), per_device_train_batch_size = 2, gradient_accumulation_steps = 4, num_mini_batches = 2, num_ppo_epochs = 2, total_episodes = 32,
                            num_sample_generations = 1, per_device_eval_batch_size = 2, learning_rate = 1e-2, warmup_steps = 0, seed = 0, save_steps = 0)
    trainer = reward.MLXPPOTrainer(args, _Tokenizer(), policy, None, MLXRewardModel(_decoder(seed = 10, lora = False), pad_token_id = PAD),
                                [{"input_ids": [3, 4]}, {"input_ids": [3, 4, 5, 6]}] * 8, value_model = MLXRewardModel(_decoder(seed = 11), pad_token_id = PAD),
                                data_collator = left_pad, eval_dataset = [{"input_ids": [9, 8]}, {"input_ids": [7]}, {"input_ids": [5]}, {"input_ids": [6]}][:eval_rows],
                                peft_config = LoraConfig(r = 4, target_modules = r".*\.q_proj"))
    assert np.allclose(np.array(trainer.policy(probe)), before, atol = 1e-4), "as TRL, the policy's adapters merge before new ones"
    assert {name.rsplit(".", 1)[-1] for name, _ in iter_mlx_lora_modules(trainer.policy)} == {"q_proj"}
    assert trainer._collate(trainer.train_dataset[:2]) == [[2, 3, 4], [2, 3, 4, 5, 6]], "the collator's input_ids, less padding"
    steps, tables, peaks, micro = [], [], [], []
    build, sample, value_and_grad = trainer._optimizers, trainer.generate_completions, nn.value_and_grad
    recorded = lambda out: micro.append(dict(tree_flatten(out[1]))) or out
    monkeypatch.setattr(nn, "value_and_grad", lambda model, fn: lambda *a: recorded(value_and_grad(model, fn)(*a)))

    def counted():
        groups = build()
        for _, optimizer in groups:
            optimizer.update = lambda model, grads, update = optimizer.update: steps.append((len(micro), dict(tree_flatten(grads)))) or update(model, grads)
        return groups

    monkeypatch.setattr(trainer, "_optimizers", counted)
    monkeypatch.setattr(trainer, "generate_completions", lambda sampling = False: tables.append(sample(sampling)))
    monkeypatch.setattr(mx, "get_peak_memory", lambda: 12345)
    set_limit = mx.set_cache_limit
    monkeypatch.setattr(mx, "set_cache_limit", lambda limit: peaks.append(limit) or set_limit(limit))
    trainer.train()
    assert reward.MLXPPOConfig(output_dir = "o").per_device_eval_batch_size == 8, "TRL's default sizes the sample table"
    ends = sorted({n for n, _ in steps})
    # A one-batch eval loader left active has ended, so the rest of that pass steps every micro-batch.
    assert ends == [4, 8, *([12, 16] if eval_rows == 4 else range(9, 17)), 20, 24, *range(25, 33)], \
        "as accelerate under TRL: a step per 4 micro-batches; per micro-batch as a pass ends, unless a sample table left the eval loader active"
    for n, grads in steps:
        name, start = next(iter(grads)), ([0] + ends)[ends.index(n)]
        assert np.allclose(np.array(grads[name]), sum(np.array(micro[i][name]) for i in range(start, n)) / 4, atol = 1e-6), "summed / 4, then cleared"
    log = trainer.state.log_history[0]
    assert log["val/ratio"] == pytest.approx(0.5, abs = 0.05), "TRL's empty accumulation slots count as zeros"
    assert peaks.count(12345) == 4 + 1, "the cache limit follows the peak after each update"
    expected = [trainer.reward_model(mx.array([row]))[0, 0].item() for row in ([2, 9, 8, 5, 6, EOS], [2, 7, 7, EOS])]
    assert len(tables) == 1 and tables[0]["score"] == pytest.approx(expected, abs = 1e-4)
    assert tables[0]["query"] == trainer.tokenizer.batch_decode([[2, 9, 8], [2, 7]], skip_special_tokens = True)


def test_rollouts_stop_only_at_the_stop_token_and_keep_it(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from unsloth_zoo.mlx import generate

    seen = []

    def generate_batch(model, tokenizer, requests, defaults):
        seen.append((defaults.stop_token_ids, defaults.prefill_batch_size, defaults.completion_batch_size, len(requests)))
        outputs = {2: SimpleNamespace(token_ids = [5, 6], finish_reason = "stop"), 3: SimpleNamespace(token_ids = [5, 6, 7], finish_reason = "length")}
        return [outputs[request.prompt_token_ids[0]] for request in requests]

    monkeypatch.setattr(generate, "generate_batch", generate_batch)
    trainer = lambda tokenizer = None, **kwargs: reward.MLXPPOTrainer(
        reward.MLXPPOConfig(output_dir = str(tmp_path), response_length = 3, **kwargs), tokenizer or _Tokenizer(), _decoder(lora = False), None,
        MLXRewardModel(_decoder(lora = False), pad_token_id = PAD), [{"input_ids": [2, 3]}] * 16,
        value_model = MLXRewardModel(_decoder(), pad_token_id = PAD))
    assert trainer(stop_token = "eos")._generate([[2], [3]], 0) == [[5, 6, EOS], [5, 6, 7]]
    assert trainer(stop_token_id = 9, local_rollout_forward_batch_size = 1)._generate([[2], [3]], 0) == [[5, 6, 9], [5, 6, 7]]
    # Without one, TRL clears the model's EOS: nothing stops a response early.
    plain = trainer()
    plain._generate([[2], [3]], 0)
    assert seen == [((EOS,), 2, 2, 2), ((9,), 1, 1, 1), ((9,), 1, 1, 1), ((), 2, 2, 2)], "generation keeps to local_rollout_forward_batch_size"
    # A policy without LoRA or unsloth's savers still checkpoints.
    plain.save_model(str(tmp_path / "full"))
    assert {"config.json", "model.safetensors"} <= {path.name for path in (tmp_path / "full").iterdir()}
    plain.policy.freeze()
    plain.policy.model.embed_tokens.unfreeze()  # modules_to_save without LoRA: its tensors, not a merged model
    plain.save_model(str(tmp_path / "embed"))
    saved = {path.name for path in (tmp_path / "embed").iterdir()}
    assert "adapters.safetensors" in saved and "model.safetensors" not in saved
    # Padding falls back to EOS here; a prompt's own EOS delimiters stay.
    tokenizer = _Tokenizer(pad = False)
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }} {{ eos_token }} {% endfor %}"
    no_pad = trainer(tokenizer)
    assert no_pad._prompt_ids({"prompt": "t3 <eos> t4"}) == [3, EOS, 4]
    assert no_pad._prompt_ids({"prompt": [{"role": "user", "content": "t3"}]}) == [3, EOS]


def test_value_model_cannot_share_the_reward_model(tmp_path):
    reward_model = MLXRewardModel(_decoder(lora = False), pad_token_id = PAD)
    with pytest.raises(ValueError, match = "share a model"):
        reward.MLXPPOTrainer(reward.MLXPPOConfig(output_dir = str(tmp_path)), _Tokenizer(), _decoder(), None, reward_model, [{"input_ids": [2, 3]}] * 16, value_model = reward_model)


def test_ppo_media_follow_rollouts_and_shuffled_updates(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from PIL import Image
    from test_mlx_vlm_mixed_media_metal import _qwen25
    from unsloth_zoo.mlx import generate

    def vlm():
        model, _ = _qwen25()
        model._is_vlm_model = True
        return model

    mx.random.seed(42)
    rows = [dict(prompt = "t2", image = Image.new("RGB", (56, 56), (v, 0, 0))) for v in (255, 0, 90, 120)]
    args = reward.MLXPPOConfig(output_dir = str(tmp_path), per_device_train_batch_size = 2, gradient_accumulation_steps = 2,
                           num_mini_batches = 2, num_ppo_epochs = 1, total_episodes = 4, response_length = 2,
                           num_sample_generations = 0, learning_rate = 0.0, save_steps = 0)
    reward_model, value = MLXRewardModel(vlm()), MLXRewardModel(vlm())
    with pytest.raises(ValueError, match = "value_model must be multimodal"):
        reward.MLXPPOTrainer(args, _MediaProcessor(), vlm(), None, reward_model, rows, value_model = _decoder())
    with pytest.raises(ValueError, match = "reward_model must be multimodal"):
        reward.MLXPPOTrainer(args, _MediaProcessor(), vlm(), None, MLXRewardModel(_decoder()), rows, value_model = value)
    trainer = reward.MLXPPOTrainer(args, _MediaProcessor(), vlm(), None, reward_model, rows, value_model = value, eval_dataset = rows[:1])
    seen = []

    def generate_batch(model, processor, requests, defaults):
        seen.extend(request.vision_inputs["pixel_values"][0, 0].item() for request in requests)
        return [SimpleNamespace(token_ids = [5, 6], finish_reason = "length") for _ in requests]

    monkeypatch.setattr(generate, "generate_batch", generate_batch)
    trainer.model.eval()
    assert reward._query_tokens(reward._MediaPrompt([2, -1, 4, -2, 0], {})) == [2, 4, 0]
    with monkeypatch.context() as patch:
        original = type(trainer.policy).__call__
        patch.setattr(type(trainer.policy), "__call__", lambda m, ids, pixel_values, mask, **kw:
                      original(m, ids, pixel_values = pixel_values, mask = mask, **kw))
        ids, responses, positions = trainer._pad([[2], [3, 4]], [[5], [6]])
        assert reward._response_logprobs(trainer.policy, ids, positions, responses, 1.0)[0].shape == (2, 1)
        patch.setattr(trainer.reference, "model", vlm())
        for role, missing in trainer._media_models():
            patch.setattr(reward.utils, "_model_carries_audio_modules", lambda model: model is not missing)
            with pytest.raises(ValueError, match = role + " needs an audio tower"):
                trainer._check_components({"input_features": mx.ones((1, 4, 8))})
        patch.setattr(reward_model.model, "_tokenizer", SimpleNamespace(image_processor = SimpleNamespace(min_pixels = 123)), raising = False)
        with pytest.raises(ValueError, match = "reward_model.*min_pixels"):
            trainer._check_components({"pixel_values": mx.ones((1, 4))})
    prompt = reward._MediaPrompt([2, 3], {"input_ids": mx.array([[2, 3]]), "image_bound": [(0, 1)],
                                        "_unsloth_second_per_grid_ts": (2.0,)})
    assert prompt.generation_inputs()["second_per_grid_ts"] == (2.0,)
    assert reward._rollout_inputs([prompt], mx.array([[2, 3, 5]]), trainer.policy)[0]["image_bound"] == [(0, 1)]
    rollout = trainer._rollout(trainer._collate(rows), 0)
    assert seen == pytest.approx([1, 0, 90 / 255, 120 / 255])
    assert mx.abs(rollout.kl).max().item() < 1e-5
    for values in (rollout.logprobs, rollout.values, rollout.scores):
        assert mx.abs(values[0] - values[1]).max().item() > 1e-6
    trainer._eval_loader_ended = None
    assert trainer.generate_completions(sampling = True)["score"] == pytest.approx([rollout.scores[0].item()], abs = 1e-5)
    assert trainer._eval_loader_ended is None
    trainer.train()
    assert trainer.state.global_step == 1
    assert trainer.state.log_history[-1]["policy/approxkl_avg"] < 1e-9
