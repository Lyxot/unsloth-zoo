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

"""TRL's tool-calling rollouts on MLX: its parsers and chat templates, with the generation supplied by the caller."""

import importlib.util
import inspect

from .utils import _is_vlm_audio_part, _normalize_mlx_messages, _row_has_images


class ToolLoop:
    """Runs each completion's tool calls and samples again after their results, whose tokens are not trained on."""

    def __init__(self, tokenizer, tools, max_completion_length, max_iterations = None, template_kwargs = None):
        try:
            from trl.chat_template_utils import (
                add_response_schema, get_training_chat_template, is_chat_template_prefix_preserving, parse_response,
                supports_tool_calling,
            )
        except ImportError as error:
            raise ImportError(
                "Unsloth MLX: tools need TRL's tool-call parsers. Install them with `pip install 'trl>=1.18'`.") from error
        if any(inspect.iscoroutinefunction(tool) for tool in tools):
            raise ValueError("Async tools are not yet supported by `DistillationTrainer`. Pass synchronous tools.")
        if not supports_tool_calling(tokenizer):
            raise ValueError(
                "The provided chat template does not support tool calling. The template must be able to render a full "
                "tool-calling conversation (user -> assistant with tool_calls -> tool).")
        if all(getattr(tokenizer, name, None) is None for name in ("response_template", "response_schema")):
            tokenizer = add_response_schema(tokenizer)
        if getattr(tokenizer, "response_template", None) is None and importlib.util.find_spec("jmespath") is None:
            raise ImportError("Using tools with this transformers version requires jmespath: `pip install jmespath`.")
        self.tokenizer, self.tools, self._parse = tokenizer, list(tools), parse_response
        self.max_completion_length, self.max_iterations = max_completion_length, max_iterations
        self.template_kwargs = dict(template_kwargs or {})
        if not is_chat_template_prefix_preserving(tokenizer):
            self.template_kwargs["chat_template"] = get_training_chat_template(tokenizer)
        self._named = {tool.__name__: tool for tool in tools}
        self.vision = None  # a vision student's ImagePrompts
        self.calls = self.failures = 0  # since the caller last read them

    def _tool_calls(self, prompt, completion):
        if not completion:
            return None
        return self._parse(self.tokenizer, completion, prefix = prompt, tools = self.tools).get("tool_calls")

    def _message(self, call):
        self.calls += 1
        name = call.get("name", "unknown")
        if call["type"] != "function":
            self.failures += 1
            result = {"error": f"Unsupported tool call type: {call['type']}"}
        else:
            name = call["function"]["name"]
            try:
                if name not in self._named:
                    raise ValueError(f"Tool {name} not found.")
                result = self._named[name](**call["function"]["arguments"])
            except Exception as error:  # the model reads what its call raised
                self.failures += 1
                result = {"error": str(error)}
        parts = isinstance(result, list) and all(isinstance(item, dict) and "type" in item for item in result)
        message = {"role": "tool", "name": name, "content": result if parts else str(result)}
        if call.get("id") is not None:
            message["tool_call_id"] = call["id"]
        return _normalize_mlx_messages([message], is_vlm = True)[0] if _row_has_images(message["content"]) else message

    def _suffix(self, messages, images):
        """What tool messages add after an assistant turn, through the next generation prompt: (tokens, text)."""
        messages = [dict(message, tool_call_id=message.get("tool_call_id", f"{i:09d}")) for i, message in enumerate(messages)]
        calls = [{"type": "function", "id": message["tool_call_id"], "function": {"name": message["name"], "arguments": {}}}
                 for message in messages]
        turn = [{"role": "user", "content": "dummy"}, {"role": "assistant", "content": "", "tool_calls": calls}]
        texts = [self.tokenizer.apply_chat_template(part, add_generation_prompt = more, tokenize = False, **self.template_kwargs)
                 for part, more in ((turn, False), (turn + messages, True))]
        before = list(self.tokenizer.encode(texts[0], add_special_tokens = False))
        after = list(self.vision.encode(texts[1], images).ids if images
                     else self.tokenizer.encode(texts[1], add_special_tokens = False))
        eos = self.tokenizer.eos_token_id
        if eos in before:  # a completion ends at its EOS, not at the newline a template writes after it
            end = len(before) - before[::-1].index(eos)
            if not self.tokenizer.decode(before[end:]).strip():  # else (Gemma 4) no EOS closes a tool call
                before = before[:end]
        if after[:len(before)] != before:
            raise ValueError("Unexpected tokenization: the EOS-trimmed prefix IDs are not a prefix of the full IDs.")
        return after[len(before):], texts[1][len(texts[0]):]

    def run(self, prompts, completions, generate, max_length, images = None):
        """(completions, masks) by row, extended by tool results (mask 0) and what ``generate({row: ids}, {row: budget},
        turn)`` samples after them, within max_completion_length and max_length. ``images`` (each row's ImagePrompt) gain
        those the tools return."""
        completions = {row: list(ids) for row, ids in completions.items()}
        masks, turn = {row: [1] * len(ids) for row, ids in completions.items()}, 0
        asked, pending = prompts, completions
        while self.max_iterations is None or turn < self.max_iterations:
            asked, called = {}, {row: self._tool_calls(asked[row], ids) for row, ids in pending.items()}
            for row, calls in called.items():
                if not calls:
                    continue
                messages = [self._message(call) for call in calls]
                parts = [part for message in messages if isinstance(message["content"], list)
                         for part in message["content"] if isinstance(part, dict)]
                if any(_is_vlm_audio_part(part) or "video" in str(part.get("type")) for part in parts):
                    from .distill_vision import row_images
                    from .preference import _prompt_audio

                    if images is None:
                        raise ValueError("Unsloth: a tool returning audio or video needs a vision student.")
                    processor = self.vision.processor
                    messages = _normalize_mlx_messages(messages, is_vlm = True)
                    shown = row_images({"prompt": messages}, processor)
                    rendered, _ = _prompt_audio({"prompt": messages}, processor)
                    messages = rendered["prompt"]
                else:
                    shown = [part["image"] for part in parts if part.get("type") == "image"]
                if shown and images is None:
                    raise ValueError("Unsloth: a tool returned an image, which takes a vision student and a dataset with images.")
                suffix, text = self._suffix(messages, shown)
                full = completions[row] + suffix
                if len(full) <= self.max_completion_length and len(prompts[row]) + len(full) < max_length:
                    asked[row] = prompts[row] + full
                    if images is not None:
                        images[row] = self.vision.extended(images[row], asked[row], text, shown)
            if not asked:
                break
            turn += 1
            budgets = {row: self.max_completion_length - len(ids) + len(prompts[row]) for row, ids in asked.items()}
            pending = generate({row: ids for row, ids in asked.items() if budgets[row]}, budgets, turn)
            for row, ids in asked.items():
                written, full = pending.setdefault(row, [])[:budgets[row]], ids[len(prompts[row]):]
                pending[row] = written
                masks[row] += [0] * (len(full) - len(completions[row])) + [1] * len(written)
                completions[row] = full + written
        return completions, masks
