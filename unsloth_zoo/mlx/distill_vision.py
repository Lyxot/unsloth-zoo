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

"""Image prompts for MLX distillation. A staged row keeps its images in the dataset: they are read again whenever its
batch is sampled and scored."""

from typing import NamedTuple

import numpy as np

from .distill import _backend, _byte_level, _piece_bytes
from .grpo import (
    _encode_grpo_text,
    _grpo_images,
    _grpo_media,
    _place_image_column,
    _rollout_media_ids,
    _grpo_vision_batch,
    _is_conversational_prompt,
    _trl_multimodal_messages,
)
from .preference import PromptVideo, _VIDEO_KEYS, _bind_prompt_media, _chat_template, _prompt_audio, _prompt_has_part, _VIDEO_PART_TYPES
from .utils import (
    _VLM_RELOCATABLE_SIDECAR_KEYS,
    _config_get,
    _AudioClip,
    _vlm_row_template_options,
    _vlm_image_markers,
    _multimodal_config,
    _get_processor_tokenizer,
    _is_vlm_model,
    _normalize_mlx_messages,
    _raw_row_has_audio,
    _resize_vlm_images,
    _row_has_images,
    encode_mlx_text,
)


class ImagePrompt(NamedTuple):
    ids: tuple
    text: str
    images: tuple
    inputs: dict | None  # the processor's outputs beside the ids


def place_column_images(row, processor = None):
    from ..vlm_tokens import image_places

    if not isinstance(row, dict):
        return row
    images = _grpo_images(row)
    if not images and not any(row.get(k) is not None for k in ("videos", "video", "audio", "audios")):
        return row
    key = "messages" if row.get("messages") is not None else "conversations"
    if "prompt" in row and "completion" in row:
        key = "prompt"
    turns = row.get(key)
    if key == "prompt" and isinstance(turns, str) and isinstance(row["completion"], list):
        turns = [{"role": "user", "content": turns}]
    if not isinstance(turns, list):
        return row
    turns = _normalize_mlx_messages(turns, is_vlm = True)
    users = [turn for turn in turns if turn.get("role") == "user"]
    if images and not users:
        raise ValueError("Unsloth: a distillation row has images but no user turn to place them in.")
    bound = _trl_multimodal_messages(turns, len(images), processor)
    slots = [part for turn in bound for part in turn["content"] if part.get("type") == "image"]
    literal = images and image_places(bound, _vlm_image_markers(processor)) != len(slots)
    if literal and slots:
        raise ValueError("Unsloth: use typed image parts to mix literal image markers with inline images.")
    if images and not literal:
        row = {**row, "images": list(images)}
    result = _bind_prompt_media(row, bound, "image", "video", "audio")
    if images and not literal:
        _place_image_column(result, bound)
    elif literal and result.keys() == row.keys():
        return row
    return {**result, key: [new if old["role"] == "user" or isinstance(old.get("content"), list) else old for old, new in zip(turns, bound)]}


def row_images(row, processor = None):
    completion = row.get("completion")
    if _row_has_images(completion) or _raw_row_has_audio(completion):
        raise NotImplementedError("Unsloth MLX: distillation does not generate media in completions.")
    unused = ("image_url", "input_image", "pixel_values", "video_url", "input_video", "pixel_values_videos")
    if _row_has_images({key: row.get(key) for key in unused}):
        raise ValueError("Unsloth: media is not read there. Use a media part in the prompt.")
    video = _prompt_has_part(row.get("prompt"), _VIDEO_PART_TYPES) or _row_has_images({name: row.get(name) for name in _VIDEO_KEYS})
    if video or _raw_row_has_audio(row):
        prompt = row.get("prompt")
        if processor is None or not _is_conversational_prompt(prompt):
            raise ValueError("Unsloth: audio or video is not read there. Use chat messages and a processor.")
        turns = _normalize_mlx_messages(prompt, is_vlm = True)
        _, audio = _prompt_audio(row, processor)
        if not audio and _raw_row_has_audio(row):
            raise ValueError("Unsloth: audio is not read there. Include it in the prompt.")
        if not video:
            return (*_grpo_media(row, processor)[0], *audio)
        parts = [part for turn in turns if isinstance(turn.get("content"), list) for part in turn["content"]
                 if part.get("type") in ("video", "video_url", "input_video")]
        images, clips = _grpo_media(row, processor)
        if not clips or len(clips) != len(parts):
            raise ValueError("Unsloth: each video needs a video part in the prompt.")
        return (*images, *clips, *audio)
    prompt = row.get("prompt")
    if not _grpo_images(row) and not _prompt_has_part(prompt, ("image", "image_url", "input_image")):
        turns = [list(turn.values()) for turn in prompt if isinstance(turn, dict)] if isinstance(prompt, list) else []
        if _row_has_images(turns):
            raise ValueError("Unsloth: a row holds an image that is not read there: put it in 'image', 'images' or a chat message.")
        return ()
    return _grpo_media(row, processor)[0]


class ImagePrompts:
    """One vision model's processor over staged rows; ``options`` go to its chat template."""

    def __init__(self, processor, config, options = None):
        self.processor, self.tokenizer = processor, _get_processor_tokenizer(processor)
        self.config = _multimodal_config(config)
        self.options = dict(options or {})

    def render(self, row, prompt, completion = None):
        """The ``row``'s prompt's text with its generation prompt; with a completion, (prompt text, completion text)."""
        if isinstance(prompt, str):
            if not isinstance(completion, list):
                return prompt if completion is None else (prompt, completion)
            prompt = [{"role": "user", "content": prompt}]
        # TRL's GOLD collator renders a prompt/completion row with its own options
        own = _vlm_row_template_options(row, prompt)
        options = {**self.options, **(own or {})}
        options.pop("add_generation_prompt", None)
        options.pop("continue_final_message", None)
        tools = options.pop("tools", None)
        messages = _trl_multimodal_messages(prompt, len(_grpo_images(row)), self.processor)
        if _raw_row_has_audio(row):
            rendered, _ = _prompt_audio({**row, "prompt": messages}, self.processor)
            messages = rendered["prompt"]

        def text(turns, **mode):
            return _chat_template(self.processor, _normalize_mlx_messages(turns, is_vlm = True), tools = tools,
                                  kwargs = options, is_vlm = True, **mode)

        if messages and messages[-1]["role"] == "assistant":  # TRL goes on with a prefilled answer
            asked = text(messages, add_generation_prompt = False, continue_final_message = True)
        else:
            asked = text(messages, add_generation_prompt = True)
        if completion is None:
            return asked
        if isinstance(completion, str):
            return asked, completion
        full = text(messages + _trl_multimodal_messages(completion, 0), add_generation_prompt = False)
        split = next((i for i, (a, b) in enumerate(zip(asked, full)) if a != b), min(len(asked), len(full)))
        return full[:split], full[split:]

    def plain(self, text, images):
        """A prompt without a template, which would write the special tokens: those its tokenizer adds lead it."""
        bare, ids = (list(encode_mlx_text(self.tokenizer, text, add_special_tokens = add)) for add in (False, None))
        lead = ids[:len(ids) - len(bare)]
        if lead and ids == lead + bare:
            text = self.tokenizer.decode(lead, skip_special_tokens = False) + text
        prompt = self.encode(text, images)
        return prompt if images else prompt._replace(ids = tuple(ids))  # Llama's reads the text after a BOS differently

    image_size = None

    def encode(self, text, images):
        if self.image_size is not None:
            images = tuple(item if isinstance(item, (PromptVideo, _AudioClip)) else
                           _resize_vlm_images([item], self.image_size)[0] for item in images)
        prompt = ImagePrompt(*_encode_grpo_text(self.tokenizer, text, tuple(images), self.processor))
        # A processor may still return pixels, which a model would then place in another row of the batch.
        if any(not isinstance(item, (PromptVideo, _AudioClip)) for item in images) and self.image_token is not None and self.image_token not in prompt.ids \
                and len(prompt.ids) <= len(encode_mlx_text(self.tokenizer, text)):
            raise ValueError("Unsloth: a row has images, but its prompt has no image token: use chat messages, or write the token.")
        return prompt

    def extended(self, prompt, ids, text = "", images = ()):
        """``prompt`` as the head of ``ids``, which may hold ``images`` placed by ``text``."""
        original = prompt.ids
        if images:
            prompt = self.encode(prompt.text + text, (*prompt.images, *images))
        if prompt.inputs is None:
            return prompt
        inputs, row = dict(prompt.inputs), np.array([ids])
        for name, values in inputs.items():
            shape = getattr(values, "shape", ())
            if name in _VLM_RELOCATABLE_SIDECAR_KEYS and len(shape) == 2:
                kept = min(shape[1], len(original) if images else len(ids))
                marks = np.zeros(row.shape, dtype = np.array(values).dtype)
                marks[row == self.image_token] = np.array(values).max()
                for token in self.unsampled() if images else ():
                    source = np.asarray(prompt.ids) == token
                    if source.sum() and source.sum() == (row == token).sum():
                        marks[row == token] = np.array(values)[0, source]
                marks[:, :kept] = np.array(values)[:, :kept]
                inputs[name] = marks
        return prompt._replace(ids = original, inputs = inputs)

    def batch(self, ids, lengths, prompts):
        spans = np.array([(len(prompt.ids), end) for prompt, end in zip(prompts, np.array(lengths)[:, 1].tolist())])
        return _grpo_vision_batch(self.processor, self.config, np.array(ids), spans,
                                  [(prompt.text, prompt.images) for prompt in prompts], self.image_token)

    @property
    def image_token(self):
        for key in ("image_token_id", "image_token_index"):
            token = _config_get(self.config, key)
            if isinstance(token, int):
                return token
        return None

    def unsampled(self):
        """The tokens a rollout must not write: an image token without its image."""
        start = _config_get(self.config, "vision_start_token_id")
        extra = () if start is None else (start,)
        return sorted(_rollout_media_ids(self.processor, self.tokenizer, self.config, extra))


def check_vision_teacher(student, teacher, crosses):
    """TRL GOLD's rules for a teacher that reads the student's images."""
    if teacher is None:
        return
    if not _is_vlm_model(teacher):
        raise ValueError("VLM distillation requires both student and teacher to be vision-language models.")
    kinds = [_config_get(getattr(model, "config", None), "model_type") for model in (student, teacher)]
    if len({str(kind).removesuffix("_moe") for kind in kinds}) > 1 and not crosses:  # a family's dense and MoE models read alike
        raise ValueError(
            f"Unsloth: a {kinds[1]} teacher cannot read the images of a {kinds[0]} student through its processor. Use a "
            "teacher of the student's model type, or GOLDTrainer with use_uld_loss or X-Token.")


class GoldRow(NamedTuple):
    ids: list
    cut: int  # completion start
    prompt: str
    completion: str
    ends: list  # each completion token's end, from the completion's start


def _chatml(example):
    """TRL's maybe_convert_to_chatml: ``from``/``value`` turns become ``role``/``content``, ``conversations`` ``messages``."""
    names, row = {"from": "role", "value": "content"}, dict(example)
    for key in ("prompt", "completion", "messages", "conversations"):
        if isinstance(row.get(key), list):
            row[key] = [{names.get(name, name): held for name, held in turn.items()} if isinstance(turn, dict) else turn
                        for turn in row[key]]
    if row.get("conversations") is not None:
        row["messages"] = row.pop("conversations")
    return row


def _sides(example, is_vlm = False):
    """A row's (prompt, completion) before rendering: a prompt/completion pair, or its messages split at their last
    assistant turn; (None, None) without one."""
    example = _chatml(example)
    if "prompt" in example:
        return example["prompt"], example["completion"]
    messages = example.get("messages")
    if messages is None:
        return None, None
    messages = _normalize_mlx_messages(messages, is_vlm = is_vlm)
    last = max((i for i, message in enumerate(messages) if message["role"] == "assistant"), default = None)
    return (None, None) if last is None else (messages[:last], [messages[last]])


def image_row(example):
    """``example`` as a prompt and a completion, with the images its messages hold."""
    prompt, completion = _sides(example, is_vlm = True)
    if prompt is None:
        raise KeyError("GOLD on a vision student needs 'prompt' and 'completion', or messages ending with an assistant turn.")
    return {**example, "prompt": prompt, "completion": completion}


def image_gold_row(images, example, max_length = None):
    """TRL's vision collator for one row: the prompt through the processor, the completion's text encoded after it, the
    start kept over ``max_length``; ``completion`` is the message text without its template, which a cross-tokenizer
    teacher reads."""
    example = image_row(example)
    prompt, completion, held = example["prompt"], example["completion"], row_images(example, getattr(images, "processor", None))
    text, answer = images.render(example, prompt, completion)
    ids = list(images.encode(text, held).ids)
    written = [int(t) for t in images.tokenizer.encode(answer, add_special_tokens = False)]
    if max_length is not None and len(ids) + len(written) > max_length:
        written = written[:max(max_length - len(ids), 0)]
        if written:
            completion = images.tokenizer.decode(written, skip_special_tokens = False, clean_up_tokenization_spaces = False)
    if not written and max_length is not None and len(ids) >= max_length:
        raise ValueError(f"Unsloth: a GOLD image prompt of {len(ids)} tokens leaves no completion under max_length={max_length}.")
    if isinstance(completion, list):
        completion = "\n".join(filter(None, (_message_text(message) for message in completion)))
    return GoldRow(ids + written, len(ids), text, completion, _byte_ends(images.tokenizer, written, _backend(images.tokenizer) is not None))


def _message_text(message):
    return _normalize_mlx_messages([message])[0]["content"]


def _byte_ends(tokenizer, ids, extended):
    level = extended and _byte_level(_backend(tokenizer))
    return np.cumsum([_piece_bytes(piece, level) for piece in tokenizer.convert_ids_to_tokens(ids)]).tolist()
