"""TRL's GOLDTrainer on MLX: its row preparation, and its losses on a teacher reading other ids than the student's."""

from typing import NamedTuple

import mlx.core as mx
import numpy as np

from .distill import (
    _backend,
    backend_encoded,
    encode_with_byte_offsets,
    supports_byte_offsets,
)
from .distill_vision import (ImagePrompts, row_images as row_images, image_gold_row as image_gold_row,
                             image_row as image_row, GoldRow, _sides, _byte_ends, _message_text)


def _render(tokenizer, example, prompt, completion):
    """(prompt text, completion text), split where the generation-prompt render stops agreeing with the full render."""
    def turns(messages):
        return [
            {**m, "content": _message_text(m)}
            if isinstance(m.get("content"), list) and any(isinstance(part, str) for part in m["content"]) else m
            for m in messages
        ]

    prompt, completion = turns(prompt), turns(completion)
    kwargs = dict(example.get("chat_template_kwargs") or {})
    full = tokenizer.apply_chat_template(prompt + completion, tokenize = False, **kwargs)
    if not prompt:
        return "", full
    text = tokenizer.apply_chat_template(prompt, add_generation_prompt = True, tokenize = False, **kwargs)
    split = next((i for i, (a, b) in enumerate(zip(text, full)) if a != b), min(len(text), len(full)))
    return full[:split], full[split:]


def gold_row(tokenizer, example, max_length = None, text_field = "text", require_prompt = True):
    """TRL GOLDTrainer's preparation of one row: the completion starts at the first token ending past the prompt text,
    raw text ends in EOS, and a row over ``max_length`` keeps its last tokens."""
    prompt, completion = _sides(example)
    conversational = isinstance(prompt, list)
    if conversational:
        prompt, completion = _render(tokenizer, example, prompt, completion)
    elif prompt is None:
        prompt, completion = "", example.get(text_field, example.get("text", ""))
    if supports_byte_offsets(tokenizer):
        (ids, offsets), bound = encode_with_byte_offsets(tokenizer, prompt + completion), len(prompt.encode("utf-8"))
    elif _backend(tokenizer) is not None:  # TRL's character offsets
        encoded, bound = backend_encoded(tokenizer, prompt + completion), len(prompt)
        ids, offsets = encoded.ids, encoded.offsets
    else:
        head, ids = (tokenizer.encode(part, add_special_tokens = False) for part in (prompt, prompt + completion))
        offsets = [(i, i + 1) for i in range(len(ids))]
        bound = next((i for i, (a, b) in enumerate(zip(head, ids)) if a != b), min(len(head), len(ids)))
    ids, offsets, eos = [int(t) for t in ids], list(offsets), tokenizer.eos_token_id
    cut = next((i for i, (_, end) in enumerate(offsets) if end > bound), len(ids))
    added = not conversational and eos is not None and ids[-1:] != [eos]
    if added:
        ids.append(int(eos))
        offsets.append((bound + len(completion.encode("utf-8")),) * 2)
    if max_length is not None and len(ids) > max_length:
        drop = len(ids) - max_length
        cut, ids, offsets = max(0, cut - drop), ids[drop:], offsets[drop:]
        bound = max(bound, offsets[cut][0]) if cut < len(ids) else bound
        prompt, completion = (_decode(tokenizer, part) for part in (ids[:cut], ids[cut:len(ids) - added]))
    if not cut and require_prompt:
        raise ValueError(
            f"Unsloth: a GOLD example has no prompt tokens left (max_length={max_length}). GOLD trains on prompt/completion "
            "pairs or messages ending with an assistant turn; longer completions need a higher max_length and max_seq_length."
        )
    return GoldRow(ids, cut, prompt, completion, [end - bound for _, end in offsets[cut:]])


EMPTY_ANSWER = [{"role": "assistant", "content": [{"type": "text", "text": ""}]}]


def _decode(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens = False, clean_up_tokenization_spaces = False)


def privileged_prompt_ids(tokenizer, example, template, column):
    """The teacher's own prompt: the row's final user turn (or raw prompt) rewritten by ``template`` with ``column``,
    rendered as the student's is and encoded without a trailing EOS."""
    if column not in example:
        raise ValueError(f"Dataset is missing the `{column}` column required when `use_privileged_context=True`.")
    if example[column] is None:
        raise ValueError(f"`{column}` must not be None when `use_privileged_context=True`.")
    prompt, completion = _sides(example)
    if prompt is None:
        raise ValueError(
            "Privileged-context distillation requires a prompt/completion dataset or messages ending with an assistant "
            "completion."
        )
    context = str(example[column])
    if isinstance(prompt, list):
        if not prompt or prompt[-1].get("role") != "user":
            raise ValueError(
                "Privileged-context teacher prompt construction expects the conversation to end with a user turn, but "
                + (f"the last message has role '{prompt[-1].get('role')}'." if prompt else "the prompt is empty.")
            )
        asked = prompt[-1].get("content") or ""
        if isinstance(asked, list):
            asked = _message_text(prompt[-1]) if any(isinstance(part, str) for part in asked) else " ".join(part.get("text", "") for part in asked if part.get("type") == "text")
        turn = {**prompt[-1], "content": template.format(prompt = str(asked), privileged_context = context)}
        text = _render(tokenizer, example, [*prompt[:-1], turn], completion)[0]
    else:
        text = template.format(prompt = prompt, privileged_context = context)
    ids = [int(t) for t in tokenizer.encode(text, add_special_tokens = False)]
    return ids[:-1] if ids[-1:] == [tokenizer.eos_token_id] else ids


class TeacherView(NamedTuple):
    """The teacher's own inputs, and per student position the teacher position that predicts the same token."""

    inputs: object
    align: object


class GOLDView(NamedTuple):
    """A GOLD batch's fourth slot; ``on_policy`` is None in evaluation, ``student`` a vision student's inputs."""

    teacher: object
    on_policy: bool | None
    student: object = None


def batch_rows(batch):
    """Each row's (ids, completion start), as lists; an empty padding row gives ([], 0)."""
    ids, lengths, labels = (np.array(a) for a in batch[:3])
    rows = []
    for row, end in enumerate(lengths[:, 1].tolist()):
        supervised = np.flatnonzero(labels[row, :end] != -100)
        rows.append((ids[row, :end].tolist(), int(supervised[0]) if supervised.size else end))
    return rows


def _padded(rows, fill):
    out = np.full((len(rows), max(2, max(len(row) for row in rows))), fill, dtype = np.int32)
    for row, tokens in enumerate(rows):
        out[row, :len(tokens)] = tokens
    return out


def privileged_view(batch, notes, fill_id):
    """The teacher reads each row's privileged prompt, then the row's own completion."""
    rows = batch_rows(batch)
    prompts = [note or [] for note in notes]
    teacher = _padded([prompt + ids[cut:] for prompt, (ids, cut) in zip(prompts, rows)], fill_id)
    shift = np.array([len(prompt) - cut for prompt, (_, cut) in zip(prompts, rows)])
    align = np.clip(np.arange(batch[0].shape[1] - 1)[None] + shift[:, None], 0, teacher.shape[1] - 2)
    return TeacherView(mx.array(teacher[:, :-1]), mx.array(align, dtype = mx.int32))


def build_gold_loss_fn(base):
    """``base`` (the GKD loss) on each batch's teacher view, logging TRL's mean loss of the on- and off-policy
    micro-batches."""

    def loss_fn(model, batch, lengths, labels = None, view = None):
        given = {} if view is None else {"teacher_view": view.teacher, "vision": view.student}
        given = {name: held for name, held in given.items() if held is not None}  # a server's loss takes neither
        loss, count = base(model, batch, lengths, labels, **given)[:2]
        return loss, count, _policy_stats(loss, view)

    loss_fn.__dict__.update(base.__dict__)
    loss_fn._unsloth_preference_metrics = _POLICY_METRICS
    loss_fn._unsloth_preference_stats_width = 4
    loss_fn._unsloth_preference_report = _policy_report
    return loss_fn


_POLICY_METRICS = ("on_policy_loss", "off_policy_loss")


def _policy_stats(loss, view):
    on = False if view is None else view.on_policy  # no view: a training batch as the dataset gave it
    on, off = (0.0, 0.0) if on is None else (float(on), float(not on))
    held = mx.stop_gradient(loss).astype(mx.float32)
    return mx.stack([held * on, mx.array(on), held * off, mx.array(off)])


def _policy_report(summed):
    return {name: summed[i] / summed[i + 1]
            for name, i in zip(_POLICY_METRICS, (0, 2)) if summed[i + 1] > 0}
