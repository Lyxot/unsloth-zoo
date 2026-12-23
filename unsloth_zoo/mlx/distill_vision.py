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

from .grpo import (
    _encode_grpo_text,
    _grpo_images,
    _grpo_prompt_has_parts,
    _grpo_vision_batch,
    _is_conversational_prompt,
    _trl_multimodal_messages,
)
from .preference import _VIDEO_KEYS, _chat_template
from .utils import (
    _VLM_RELOCATABLE_SIDECAR_KEYS,
    _config_get,
    _extract_vlm_media,
    _get_processor_tokenizer,
    _is_vlm_model,
    _normalize_mlx_messages,
    _raw_row_has_audio,
    _row_has_images,
    encode_mlx_text,
)


class ImagePrompt(NamedTuple):
    ids: tuple
    text: str
    images: tuple
    inputs: dict | None  # the processor's outputs beside the ids


def row_images(row):
    video = _grpo_prompt_has_parts(row) or _row_has_images({name: row.get(name) for name in _VIDEO_KEYS})
    if video or _raw_row_has_audio(row) or _row_has_images(row.get("completion")):
        raise NotImplementedError("Unsloth MLX: distillation takes images in prompts, not video or audio, nor media in completions.")
    given = _grpo_images(row)
    prompt = row.get("prompt")
    if not _is_conversational_prompt(prompt) or not (given or _grpo_prompt_has_parts(row, ("image",))):
        unread = {name: row.get(name) for name in ("pixel_values", "image_url", "input_image")}
        turns = [list(turn.values()) for turn in prompt if isinstance(turn, dict)] if isinstance(prompt, list) else []
        if not given and (_row_has_images(unread) or _row_has_images(turns)):
            raise ValueError("Unsloth: a row holds an image that is not read there: put it in `image`, `images` or a chat message.")
        return given
    # The template marks images in message order: the row's fill the placeholders among those the messages hold.
    left, turns = list(given), []
    for turn in _normalize_mlx_messages(_trl_multimodal_messages(row["prompt"], len(given)), is_vlm = True):
        if isinstance(turn.get("content"), list):
            parts = [dict(part) for part in turn["content"]]
            for part in parts:
                if part.get("type") == "image" and part.get("image") is None:
                    if not left:
                        raise ValueError(f"Unsloth: a prompt marks more images than the {len(given)} its row provides.")
                    part["image"] = left.pop(0)
            turn = {**turn, "content": parts}
        turns.append(turn)
    if left:
        raise ValueError(f"Unsloth: a row provides {len(given)} images, but its prompt has no place for {len(left)}.")
    return tuple(_extract_vlm_media({}, turns, None)[0])


class ImagePrompts:
    """One vision model's processor over staged rows; ``options`` go to its chat template."""

    def __init__(self, processor, config, options = None):
        self.processor, self.tokenizer, self.config = processor, _get_processor_tokenizer(processor), config
        self.options = dict(options or {})

    def render(self, row, prompt, completion = None):
        """The ``row``'s prompt's text with its generation prompt; with a completion, (prompt text, completion text)."""
        if isinstance(prompt, str):
            return prompt if completion is None else (prompt, completion)
        # TRL's GOLD collator renders a prompt/completion row with its own options
        own = None if completion is None else row.get("chat_template_kwargs")
        options = {**self.options, **(own or {})}
        tools = options.pop("tools", None)
        messages = _trl_multimodal_messages(prompt, len(_grpo_images(row)))

        def text(turns, **mode):
            return _chat_template(self.processor, _normalize_mlx_messages(turns, is_vlm = True), tools = tools,
                                  kwargs = options, is_vlm = True, **mode)

        if completion is not None and messages[-1]["role"] == "assistant":  # TRL goes on with a prefilled answer
            asked = text(messages, add_generation_prompt = False, continue_final_message = True)
        else:
            asked = text(messages, add_generation_prompt = True)
        if completion is None:
            return asked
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

    def encode(self, text, images):
        prompt = ImagePrompt(*_encode_grpo_text(self.tokenizer, text, tuple(images), self.processor))
        # A processor may still return pixels, which a model would then place in another row of the batch.
        if images and self.image_token is not None and self.image_token not in prompt.ids \
                and len(prompt.ids) <= len(encode_mlx_text(self.tokenizer, text)):
            raise ValueError("Unsloth: a row has images, but its prompt has no image token: use chat messages, or write the token.")
        return prompt

    def extended(self, prompt, ids, text = "", images = ()):
        """``prompt`` as the head of ``ids``, which may hold ``images`` placed by ``text``."""
        if images:
            prompt = self.encode(prompt.text + text, (*prompt.images, *images))._replace(ids = prompt.ids)
        if prompt.inputs is None:
            return prompt
        inputs, row = dict(prompt.inputs), np.array([ids])
        for name, values in inputs.items():
            shape = getattr(values, "shape", ())
            if name in _VLM_RELOCATABLE_SIDECAR_KEYS and len(shape) == 2:
                marks, kept = np.zeros(row.shape, dtype = np.array(values).dtype), min(shape[1], len(prompt.ids))
                marks[row == self.image_token] = np.array(values).max()
                marks[:, :kept] = np.array(values)[:, :kept]
                inputs[name] = marks
        return prompt._replace(inputs = inputs)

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
        tokens = self.image_token, _config_get(self.config, "vision_start_token_id")
        return [token for token in tokens if isinstance(token, int)]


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
