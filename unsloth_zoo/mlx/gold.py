"""TRL's GOLDTrainer on MLX: its row preparation, and its losses on a teacher reading other ids than the student's."""

import os
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from .distill import (
    DEFAULT_CHUNK_SIZE,
    _backend,
    _byte_level,
    _gkd_head_spec,
    _log_prob_divergence,
    _piece_bytes,
    backend_encoded,
    chunks_of,
    encode_with_byte_offsets,
    preflight_memory,
    row_scores,
    score_rows,
    scored_in_chunks,
    supports_byte_offsets,
    teacher_context,
    token_log_probs,
)
from .distill_vision import ImagePrompts, row_images
from .utils import _normalize_mlx_messages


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


def _render(tokenizer, example, prompt, completion):
    """(prompt text, completion text), split where the generation-prompt render stops agreeing with the full render."""
    kwargs = dict(example.get("chat_template_kwargs") or {})
    full = tokenizer.apply_chat_template(prompt + completion, tokenize = False, **kwargs)
    if not prompt:
        return "", full
    text = tokenizer.apply_chat_template(prompt, add_generation_prompt = True, tokenize = False, **kwargs)
    split = next((i for i, (a, b) in enumerate(zip(text, full)) if a != b), min(len(text), len(full)))
    return full[:split], full[split:]


def gold_row(tokenizer, example, max_length = None, text_field = "text"):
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
    if not cut:
        raise ValueError(
            f"Unsloth: a GOLD example has no prompt tokens left (max_length={max_length}). GOLD trains on prompt/completion "
            "pairs or messages ending with an assistant turn; longer completions need a higher max_length and max_seq_length."
        )
    return GoldRow(ids, cut, prompt, completion, [end - bound for _, end in offsets[cut:]])


EMPTY_ANSWER = [{"role": "assistant", "content": [{"type": "text", "text": ""}]}]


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
    prompt, completion, held = example["prompt"], example["completion"], row_images(example)
    text, answer = images.render(example, prompt, completion)
    ids = list(images.encode(text, held).ids)
    written = [int(t) for t in images.tokenizer.encode(answer, add_special_tokens = False)]
    written = written[:None if max_length is None else max(max_length - len(ids), 0)]
    if not written and max_length is not None and len(ids) >= max_length:
        raise ValueError(f"Unsloth: a GOLD image prompt of {len(ids)} tokens leaves no completion under max_length={max_length}.")
    if isinstance(completion, list):
        completion = "\n".join(filter(None, (_message_text(message) for message in completion)))
    return GoldRow(ids + written, len(ids), text, completion, _byte_ends(images.tokenizer, written, _backend(images.tokenizer) is not None))


def _message_text(message):
    content = message.get("content") or ""
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text" and part.get("text"))


def _byte_ends(tokenizer, ids, extended):
    level = extended and _byte_level(_backend(tokenizer))
    return np.cumsum([_piece_bytes(piece, level) for piece in tokenizer.convert_ids_to_tokens(ids)]).tolist()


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
        asked = prompt[-1].get("content", "")
        if isinstance(asked, list):
            asked = " ".join(part.get("text", "") for part in asked if part.get("type") == "text")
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


class CrossRow(NamedTuple):
    """One row as each tokenizer reads it: ids, completion start, and each completion token's byte end."""

    ids: list
    cut: int
    ends: list
    teacher_ids: list
    teacher_cut: int
    teacher_ends: list


def cross_rows(batch, sampled, notes, tokenizer, teacher_tokenizer, extended, teacher_prompts = None):
    """The batch re-encoded for a teacher with its own tokenizer: the student's prompt and completion text, then the
    teacher's EOS. ``notes`` carry a dataset row's (prompt, completion, byte ends); a sampled row's come from its ids.
    ``teacher_prompts`` are the prompts a vision teacher's processor already encoded."""
    out, eos = [], teacher_tokenizer.eos_token_id
    for index, (ids, cut) in enumerate(batch_rows(batch)):
        if not ids or not (sampled or notes[index]):
            out.append(CrossRow([], 0, [], [], 0, []))
            continue
        if sampled:
            prompt, completion = _decode(tokenizer, ids[:cut]), _decode(tokenizer, ids[cut:])
            ends = _byte_ends(tokenizer, ids[cut:], extended)
        else:
            prompt, completion, ends = notes[index][:3]
        teacher = [int(t) for t in (teacher_prompts[index].ids if teacher_prompts else teacher_tokenizer.encode(prompt))]
        teacher = teacher[:-1] if teacher[-1:] == [eos] else teacher
        if extended:
            tokens, offsets = encode_with_byte_offsets(teacher_tokenizer, completion)
        else:
            tokens, offsets = teacher_tokenizer.encode(completion, add_special_tokens = False), []
        teacher_ends = [end for _, end in offsets]
        if eos is not None:
            tokens, teacher_ends = [*tokens, eos], [*teacher_ends, len(completion.encode("utf-8"))]
        out.append(CrossRow(ids, cut, ends, teacher + [int(t) for t in tokens], len(teacher), teacher_ends))
    return out


def aligned_groups(student_ends, teacher_ends):
    """[(student tokens, teacher tokens)] spanning the same bytes, closed wherever both tokenizers end a token; what is
    left past the last common end is one more group. Groups empty on either side are dropped."""
    groups, s, t, s_start, t_start = [], 0, 0, 0, 0
    while s < len(student_ends) and t < len(teacher_ends):
        s_end, t_end = student_ends[s], teacher_ends[t]
        s, t = s + (s_end <= t_end), t + (t_end <= s_end)
        if s_end == t_end:
            groups.append((range(s_start, s), range(t_start, t)))
            s_start, t_start = s, t
    groups.append((range(s_start, len(student_ends)), range(t_start, len(teacher_ends))))
    return [(a, b) for a, b in groups if a and b]


class ULDOptions(NamedTuple):
    """GOLDConfig's uld_* fields; ``matched`` is (student ids, teacher ids) of the tokens both vocabularies spell alike."""

    extended: bool = True
    bayesian: bool = False
    skip_student_eos: bool = True
    skip_teacher_eos: bool = True
    student_temperature: float = 1.0
    teacher_temperature: float = 1.0
    crossentropy_weight: float = 0.0
    distillation_weight: float = 1.0
    beta: float = 0.5
    matched: tuple | None = None
    matched_weight: float | None = None
    unmatched_weight: float | None = None


def shared_vocabulary(tokenizer, teacher_tokenizer, vocab_size, teacher_vocab_size):
    student = tokenizer.get_vocab()
    pairs = sorted((teacher_id, student[token]) for token, teacher_id in teacher_tokenizer.get_vocab().items()
                   if student.get(token, vocab_size) < vocab_size and teacher_id < teacher_vocab_size)
    if not pairs:
        raise ValueError("Unsloth: uld_use_hybrid_loss needs tokens both tokenizers spell alike; these share none.")
    return [s for _, s in pairs], [t for t, _ in pairs]


class _Side(NamedTuple):
    """Flattened positions of one model's scores: each group's distribution, then the tokens merged into it."""

    positions: object
    tokens: object
    groups: object


class ULDView(NamedTuple):
    inputs: object  # the teacher's
    chunks: list  # (student _Side, teacher _Side)
    weights: object  # one per group, across the chunks
    scored_rows: int


def uld_view(rows, width, options, fill_id, chunk_size = DEFAULT_CHUNK_SIZE):
    """TRL ULDLoss's spans, alignment and merging as index arrays: a group of several tokens keeps its first (observed)
    or last (bayesian) token's distribution times the probability of each other token. ``width`` is the batch's."""
    teacher = _padded([row.teacher_ids for row in rows], fill_id)
    groups, scored = [], 0
    for index, row in enumerate(rows):
        size = len(row.ids) - row.cut - options.skip_student_eos
        teacher_size = len(row.teacher_ids) - row.teacher_cut - options.skip_teacher_eos
        if size <= 0 or teacher_size <= 0:
            continue
        pairs = aligned_groups(row.ends[:size], row.teacher_ends[:teacher_size]) if options.extended \
            else [([k], [k]) for k in range(min(size, teacher_size))]
        if options.bayesian and not row.teacher_cut:
            pairs = pairs[1:]  # nothing predicts a sequence's first token
        scored += bool(pairs)
        sides = ((index * width + row.cut, row.ids[row.cut:]),
                 (index * teacher.shape[1] + row.teacher_cut, row.teacher_ids[row.teacher_cut:]))
        groups += [(1 / (len(pairs) * len(rows)), *(
            (start - options.bayesian, tokens, group) for (start, tokens), group in zip(sides, pair)
        )) for pair in pairs]
    chunks = []
    step = chunk_size or len(groups) or 1
    for start in range(0, len(groups), step):
        part = groups[start:start + step]
        chunks.append(tuple(_side([group[s] for group in part], options.bayesian) for s in (1, 2)))
    return ULDView(mx.array(teacher), chunks, mx.array([group[0] for group in groups], dtype = mx.float32), scored)


def _side(groups, bayesian):
    kept, merged = [], []
    for index, (start, tokens, group) in enumerate(groups):
        base = group[-1] if bayesian else group[0]
        kept.append(start + base)
        merged += [(start + k, tokens[k], index) for k in group if k != base]
    positions, tokens, owners = zip(*merged) if merged else ((), (), ())
    return _Side(mx.array([*kept, *positions]), mx.array(tokens, dtype = mx.int32), mx.array(owners, dtype = mx.int32))


def _log_softmax(scores):
    return scores - mx.logsumexp(scores, axis = -1, keepdims = True)


def _merged_probs(scores, side, temperature):
    count = side.positions.size - side.tokens.size
    log_probs = _log_softmax(scores / temperature)
    probs = mx.exp(log_probs[:count])
    if not side.tokens.size:
        return probs
    others = mx.maximum(mx.take_along_axis(mx.exp(log_probs[count:]), side.tokens[:, None], axis = -1)[:, 0], 1e-8)
    return probs * mx.exp(mx.zeros(count).at[side.groups].add(mx.log(others)))[:, None]


def _sorted_l1(student, teacher):
    student, teacher = -mx.sort(-student, axis = -1), -mx.sort(-teacher, axis = -1)
    both = min(student.shape[-1], teacher.shape[-1])  # past it, TRL pads the smaller vocabulary with zeros
    return mx.abs(student[:, :both] - teacher[:, :both]).sum(-1) + student[:, both:].sum(-1) + teacher[:, both:].sum(-1)


def _supervised_chunks(batch, labels, chunk_size):
    """(flattened position predicting it, label) of every supervised token, in chunks, and their count."""
    labels = np.array(labels)
    rows, columns = np.nonzero(labels[:, 1:] != -100)
    return chunks_of(rows * batch.shape[1] + columns, labels[rows, columns + 1], chunk_size = chunk_size), len(rows)


def _frozen_rows(teacher_of, model, spec, inputs):
    with teacher_of(model) as teacher:
        rows, head = score_rows(teacher, spec, inputs)
    return mx.stop_gradient(rows), tuple(mx.stop_gradient(a) for a in head)


def build_uld_loss_fn(options, teacher_of, student_spec, teacher_spec, vocab_size, teacher_vocab_size,
                      chunk_size = DEFAULT_CHUNK_SIZE):
    """TRL's ULDLoss over ``uld_view``: per row the mean over aligned groups of the L1 between sorted probabilities (with
    ``matched``, the JSD of the shared vocabulary plus that L1 over the rest), averaged over the batch's rows."""
    hybrid = options.matched is not None
    if hybrid:
        shared = [mx.array(ids) for ids in options.matched]
        rest = [mx.array(np.setdiff1d(np.arange(size), ids).astype(np.int32))
                for ids, size in zip(options.matched, (vocab_size, teacher_vocab_size))]
        matched_weight, unmatched_weight = options.matched_weight, options.unmatched_weight
        if matched_weight is None:
            matched_weight = len(options.matched[1]) / teacher_vocab_size
            unmatched_weight = 1 - matched_weight

    def distances(student, teacher):
        if not hybrid:
            return mx.zeros(student.shape[0]), _sorted_l1(student, teacher)
        logs = [mx.log(mx.maximum(probs[:, ids], 1e-8)) for probs, ids in zip((student, teacher), shared)]
        left = [probs[:, ids] for probs, ids in zip((student, teacher), rest)]
        return _log_prob_divergence(*logs, options.beta), \
            _sorted_l1(*left) if all(ids.size for ids in rest) else mx.zeros(student.shape[0])

    def loss_fn(model, batch, lengths, labels = None, view = None):
        plan = view.teacher
        teacher_rows, teacher_head = _frozen_rows(teacher_of, model, teacher_spec, plan.inputs)
        rows = score_rows(model, student_spec, batch if view.student is None else view.student)

        def score(logits, student_side, teacher_side):
            other = row_scores(teacher_rows[teacher_side.positions], teacher_head, teacher_spec)
            return mx.stack(distances(_merged_probs(logits, student_side, options.student_temperature),
                                      _merged_probs(other, teacher_side, options.teacher_temperature)), axis = -1)

        matched = unmatched = mx.zeros(())
        if plan.chunks:
            chunks = [(student.positions, student, teacher) for student, teacher in plan.chunks]
            matched, unmatched = (scored_in_chunks(rows, student_spec, chunks, score) * plan.weights[:, None]).sum(0)
        loss = matched_weight * matched + unmatched_weight * unmatched if hybrid else unmatched
        loss = options.distillation_weight * loss
        tokens, count = _supervised_chunks(batch, labels, chunk_size)
        if options.crossentropy_weight > 0 and count:
            loss = loss - options.crossentropy_weight * scored_in_chunks(rows, student_spec, tokens, token_log_probs()).mean()
        stats = [_policy_stats(loss, view)]
        if hybrid:  # the mean over the scored rows
            parts = mx.stop_gradient(mx.stack([matched, unmatched])) * (len(batch) / max(plan.scored_rows, 1))
            stats.append(mx.concatenate([parts, mx.ones(1)]))
        return loss, mx.array(len(batch) if count else 0), mx.concatenate(stats)  # the loss is a mean over rows

    def report(summed):
        parts = {"matched_loss": summed[4] / summed[6], "unmatched_loss": summed[5] / summed[6]} if hybrid else {}
        return {**_policy_report(summed), **parts}

    loss_fn._unsloth_preference_metrics = (*_POLICY_METRICS, *(("matched_loss", "unmatched_loss") if hybrid else ()))
    loss_fn._unsloth_preference_stats_width = 7 if hybrid else 4
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_micro_batch_mean = True
    loss_fn._unsloth_supervised_tokens = lambda batch: (batch[2][:, 1:] != -100).sum()
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn


class XTokenOptions(NamedTuple):
    """GOLDConfig's xtoken_* fields; the sizes are the vocabulary each tokenizer and model share."""

    vocab_size: int
    teacher_vocab_size: int
    eos_token_id: int | None = None
    teacher_eos_token_id: int | None = None
    skip_student_eos: bool = True
    skip_teacher_eos: bool = True
    hybrid: bool = False
    temperature: float = 1.0
    dynamic_scaling: bool = True
    uncommon_topk: int = 8192
    vocab_topk: int = 8192
    kl_weight: float = 1.0
    ce_scale: float = 0.1


def _load_projection(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Projection matrix not found: {path}")
    try:
        import torch
    except ImportError as error:
        raise ImportError("Unsloth: xtoken_projection_matrix_path is a torch.save file; install torch to read it.") from error
    data = torch.load(path, map_location = "cpu", weights_only = True)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Unrecognised projection matrix format at {path}.")
    if "indices" in data and "likelihoods" in data:
        indices, likelihoods = data["indices"].numpy().astype(np.int64), data["likelihoods"].float().numpy()
        if indices.shape != likelihoods.shape:
            raise ValueError(f"indices/likelihoods shape mismatch in {path}: {indices.shape} vs {likelihoods.shape}")
        return indices, likelihoods
    if all(isinstance(key, tuple) and len(key) == 2 for key in data):
        return data
    raise ValueError(
        f"Unrecognised projection matrix format at {path}. Expected dict with 'indices'/'likelihoods' tensors or "
        "dict[(s_id, t_id)] -> count."
    )


def projection_entries(path, vocab_size, teacher_vocab_size):
    """(student id, teacher id, weight) of the sparse student-to-teacher projection, from either NeMo-RL format; counts
    are normalized per student token."""
    data = _load_projection(path)
    if isinstance(data, dict):
        rows, columns = np.array(list(data), dtype = np.int64).T
        values = np.array([float(v) for v in data.values()], dtype = np.float32)
    else:
        rows, columns = np.repeat(np.arange(len(data[0])), data[0].shape[1]), data[0].reshape(-1)
        values = data[1].reshape(-1)
    keep = (rows >= 0) & (rows < vocab_size) & (columns >= 0) & (columns < teacher_vocab_size)
    rows, columns, values = rows[keep], columns[keep], values[keep]
    if isinstance(data, dict):
        totals = np.bincount(rows, weights = values, minlength = vocab_size)
        values = values / np.maximum(totals, np.finfo(np.float32).eps)[rows]
    return rows, columns, values.astype(np.float32)


def common_tokens(path, vocab_size, teacher_vocab_size):
    """H-KL's shared vocabulary, (student ids, teacher ids): student tokens whose top projection weight is at least 0.6;
    of several with one teacher token, the heaviest, then the lowest id."""
    data = _load_projection(path)
    if isinstance(data, dict):
        raise ValueError(f"H-KL requires the dense top-k projection format ('indices'/'likelihoods'). Got: {path}")
    indices, likelihoods = (a[:vocab_size] for a in data)
    top = likelihoods.argmax(-1)
    students = np.arange(len(indices))
    weights, teachers = likelihoods[students, top], indices[students, top]
    keep = (weights >= 0.6) & (teachers >= 0) & (teachers < teacher_vocab_size)
    students, teachers, weights = students[keep], teachers[keep], weights[keep]
    order = np.lexsort((students, -weights, teachers))
    order = np.sort(order[np.unique(teachers[order], return_index = True)[1]])
    return students[order], teachers[order]


class XTokenView(NamedTuple):
    inputs: object
    chunks: list  # ((student _Side, teacher _Side), group count): ``groups`` holds each position's group
    pairs: int
    teacher_rows: object  # flattened real teacher positions


def xtoken_view(rows, width, options, fill_id, chunk_size = DEFAULT_CHUNK_SIZE):
    teacher = _padded([row.teacher_ids for row in rows], fill_id)
    groups = []
    for index, row in enumerate(rows):
        spans = []
        for ids, start, ends, skip, eos, size in (
            (row.ids, row.cut, row.ends, options.skip_student_eos, options.eos_token_id, width),
            (row.teacher_ids, row.teacher_cut, row.teacher_ends, options.skip_teacher_eos, options.teacher_eos_token_id,
             teacher.shape[1]),
        ):
            first = max(start, 1)  # nothing predicts a sequence's first token
            last = len(ids) - (skip and ids[-1:] == [eos])
            spans.append((index * size + first - 1, ends[first - start:last - start]))
        groups += [[(start, group) for (start, _), group in zip(spans, pair)]
                   for pair in aligned_groups(spans[0][1], spans[1][1])]
    chunks, step = [], chunk_size or len(groups) or 1
    for start in range(0, len(groups), step):
        part = groups[start:start + step]
        chunks.append((tuple(_Side(
            mx.array([first + k for first, group in (pair[side] for pair in part) for k in group]), None,
            mx.array([i for i, pair in enumerate(part) for _ in pair[side][1]]),
        ) for side in (0, 1)), len(part)))
    real = np.concatenate([index * teacher.shape[1] + np.arange(len(row.teacher_ids)) for index, row in enumerate(rows)])
    return XTokenView(mx.array(teacher), chunks, len(groups), mx.array(real))


def _group_means(values, owners, count):
    sizes = mx.zeros(count).at[owners].add(1.0)
    return mx.zeros((count, values.shape[-1])).at[owners].add(values) / sizes[:, None]


def build_xtoken_loss_fn(options, path, teacher_of, student_spec, teacher_spec, chunk_size = DEFAULT_CHUNK_SIZE):
    """TRL's XTokenLoss: the completion's cross-entropy plus, per aligned group, P-KL (forward KL over the teacher's top
    tokens after projecting the student onto its vocabulary) or H-KL (forward KL over the tokens the projection pairs,
    and the L1 of the sorted rest), scaled by temperature squared."""
    sizes = options.vocab_size, options.teacher_vocab_size
    if options.hybrid:
        common = common_tokens(path, *sizes)
        rest = [mx.array(np.setdiff1d(np.arange(size), ids).astype(np.int32)) for ids, size in zip(common, sizes)]
        common = [mx.array(ids.astype(np.int32)) for ids in common]
    else:
        projection = projection_entries(path, *sizes)

    def hybrid_kl(student, teacher):
        kl = (mx.exp(teacher[:, common[1]]) * (teacher[:, common[1]] - student[:, common[0]])).sum(-1)
        left = [-mx.sort(-mx.exp(logs[:, ids]), axis = -1) for logs, ids in zip((student, teacher), rest)]
        cap = min(options.uncommon_topk or max(sizes), *(part.shape[-1] for part in left))
        return kl + mx.abs(left[0][:, :cap] - left[1][:, :cap]).sum(-1)

    def projected_kl(student, teacher, entries):
        rows, columns, weights = entries
        step = max(1, 2 ** 26 // max(weights.size, 1))  # each row gathers every entry
        mass = mx.concatenate([
            mx.zeros((len(part), teacher.shape[-1])).at[:, columns].add(part[:, rows] * weights)
            for part in (student[i:i + step] for i in range(0, len(student), step))])
        mass = mass / (mass.sum(-1, keepdims = True) + 1e-10)
        agree = mx.stop_gradient(mass).argmax(-1) == teacher.argmax(-1)
        kl = (mx.exp(teacher) * (teacher - mx.log(mass + 1e-10))).sum(-1)
        return mx.stack([kl, agree.astype(mx.float32)], axis = -1)

    def restricted_projection(teacher_rows, teacher_head, real):
        """The teacher's top tokens by their largest score in the batch, and the projection onto them."""
        vocab, step, best = options.teacher_vocab_size, chunk_size or real.size, None
        for start in range(0, real.size, step):
            scores = row_scores(teacher_rows[real[start:start + step]], teacher_head, teacher_spec)[:, :vocab].max(0)
            best = scores if best is None else mx.maximum(best, scores)
            mx.eval(best)
        top = np.sort(np.argsort(-np.array(best), kind = "stable")[:options.vocab_topk or vocab])
        place = np.full(vocab, -1, dtype = np.int64)
        place[top] = np.arange(top.size)
        rows, columns, weights = projection
        keep = place[columns] >= 0
        return mx.array(top), tuple(mx.array(a[keep]) for a in (rows, place[columns], weights))

    def loss_fn(model, batch, lengths, labels = None, view = None):
        plan, scale = view.teacher, options.temperature
        teacher_rows, teacher_head = _frozen_rows(teacher_of, model, teacher_spec, plan.inputs)
        rows = score_rows(model, student_spec, batch if view.student is None else view.student)
        top, entries = slice(options.teacher_vocab_size), None
        if not options.hybrid and plan.chunks:
            top, entries = restricted_projection(teacher_rows, teacher_head, plan.teacher_rows)

        def score(logits, sides, count):
            student, other = sides
            student_logs = _log_softmax(logits[:, :options.vocab_size] / scale)
            other_logs = row_scores(teacher_rows[other.positions], teacher_head, teacher_spec)[:, top]
            other_logs = _group_means(_log_softmax(other_logs / scale), other.groups, count)
            if options.hybrid:
                kl = hybrid_kl(_group_means(student_logs, student.groups, count), other_logs)
                return mx.stack([kl, mx.zeros(count)], axis = -1)
            return projected_kl(_group_means(mx.exp(student_logs), student.groups, count), other_logs, entries)

        def nll(logits, targets):
            logits = logits[:, :options.vocab_size]
            correct = mx.stop_gradient(logits).argmax(-1) == targets
            return mx.stack([-token_log_probs()(logits, targets), correct.astype(mx.float32)], axis = -1)

        kd, agree, ce, correct = (mx.zeros(()) for _ in range(4))
        if plan.chunks:
            chunks = [(sides[0].positions, sides, count) for sides, count in plan.chunks]
            kd, agree = scored_in_chunks(rows, student_spec, chunks, score).sum(0)
            kd = kd * scale * scale / plan.pairs
        tokens, count = _supervised_chunks(batch, labels, chunk_size)
        if count:
            ce, correct = scored_in_chunks(rows, student_spec, tokens, nll).sum(0)
            ce = ce / count
        if options.dynamic_scaling:
            held = mx.abs(mx.stop_gradient(kd))
            loss = mx.where(held > 0, mx.abs(mx.stop_gradient(ce)) / mx.where(held > 0, held, 1.0), 1.0) * kd + ce
        else:
            loss = options.kl_weight * kd + options.ce_scale * ce
        stats = mx.stop_gradient(mx.stack([
            kd, ce, mx.array(plan.pairs / len(batch)), mx.array(1.0), correct, mx.array(float(count)),
            agree, mx.array(float(0 if options.hybrid else plan.pairs))]))
        return loss, mx.array(count), mx.concatenate([_policy_stats(loss, view), stats])

    def report(summed):
        kd, ce, pairs, steps, correct, tokens, agree, projected = summed[4:]
        values = {"kl_loss": (kd, steps), "ce_loss": (ce, steps), "num_valid_pairs": (pairs, steps),
                  "accuracy": (correct, tokens), "proj_accuracy": (agree, projected)}
        return {**_policy_report(summed), **{f"xtoken/{name}": a / b for name, (a, b) in values.items() if b > 0}}

    loss_fn._unsloth_preference_metrics = (*_POLICY_METRICS, *(f"xtoken/{name}" for name in (
        "kl_loss", "ce_loss", "num_valid_pairs", "accuracy", "proj_accuracy")))
    loss_fn._unsloth_preference_stats_width = 12
    loss_fn._unsloth_preference_report = report
    loss_fn._unsloth_gkd = True
    loss_fn._unsloth_gkd_hidden_route = student_spec is not None
    return loss_fn


class CrossTokenizer:
    """GOLD's teacher with its own tokenizer: builds each batch's view and the loss that reads it."""

    def __init__(self, args, tokenizer, teacher_tokenizer, vocab_size, teacher_vocab_size):
        self.tokenizer, self.teacher_tokenizer, self.processor, self.config = tokenizer, teacher_tokenizer, None, None
        self.vocab_sizes = vocab_size, teacher_vocab_size
        self.extended = bool(args.use_extended_uld) or args.xtoken_loss_type != "none"
        for side in (tokenizer, teacher_tokenizer) if self.extended else ():
            if not supports_byte_offsets(side):
                raise NotImplementedError(
                    "Unsloth: extended ULD aligns tokens by their bytes, which needs a ByteLevel or byte-fallback BPE fast "
                    f"tokenizer; {type(side).__name__} is neither. use_uld_loss with use_extended_uld=False aligns by position."
                )
        self.projection_path = args.xtoken_projection_matrix_path
        if args.xtoken_loss_type != "none":
            shared = [min(size, len(side.get_vocab())) for size, side in zip(self.vocab_sizes, (tokenizer, teacher_tokenizer))]
            self.options = XTokenOptions(
                *shared, eos_token_id = tokenizer.eos_token_id, teacher_eos_token_id = teacher_tokenizer.eos_token_id,
                skip_student_eos = bool(args.uld_skip_student_eos), skip_teacher_eos = bool(args.uld_skip_teacher_eos),
                hybrid = args.xtoken_loss_type == "h_kl", temperature = float(args.xtoken_temperature),
                dynamic_scaling = bool(args.xtoken_dynamic_scaling), uncommon_topk = int(args.xtoken_uncommon_topk),
                vocab_topk = int(args.xtoken_vocab_topk), kl_weight = float(args.xtoken_kl_weight),
                ce_scale = float(args.xtoken_ce_scale),
            )
            return
        self.options = ULDOptions(
            extended = self.extended, bayesian = args.uld_token_merge_strategy == "bayesian",
            skip_student_eos = bool(args.uld_skip_student_eos), skip_teacher_eos = bool(args.uld_skip_teacher_eos),
            student_temperature = float(args.uld_student_temperature),
            teacher_temperature = float(args.uld_teacher_temperature),
            crossentropy_weight = float(args.uld_crossentropy_weight),
            distillation_weight = float(args.uld_distillation_weight), beta = float(args.beta),
            matched = shared_vocabulary(tokenizer, teacher_tokenizer, *self.vocab_sizes) if args.uld_use_hybrid_loss else None,
            matched_weight = args.uld_hybrid_matched_weight, unmatched_weight = args.uld_hybrid_unmatched_weight,
        )

    def view(self, batch, sampled, notes, sources = None, images = None):
        """``images``, a vision student's, are read again through the teacher's processor from the rows in ``sources``."""
        reader = prompts = None
        if self.processor is not None and images is not None:
            reader = ImagePrompts(self.processor, self.config)
            prompts = [reader.encode(reader.render(row, _sides(row)[0]), image.images)
                       for row, image in zip(sources, images)]
        rows = cross_rows(batch, sampled, notes, self.tokenizer, self.teacher_tokenizer, self.extended, prompts)
        pad = getattr(self.teacher_tokenizer, "pad_token_id", None)
        build = xtoken_view if isinstance(self.options, XTokenOptions) else uld_view
        view = build(rows, batch[0].shape[1], self.options, 0 if pad is None else pad, self.chunk_size)
        if reader is None:
            return view
        prompts = [prompt._replace(ids = prompt.ids[:row.teacher_cut]) for prompt, row in zip(prompts, rows)]
        return view._replace(inputs = reader.batch(view.inputs, [(0, len(row.teacher_ids)) for row in rows], prompts))

    def loss(self, teacher, spec, vocab_size, batch_size, resident_bytes, system_bytes, student_model, teacher_policy):
        self.chunk_size = spec.chunk_size
        preflight_memory(
            batch_size = batch_size, sequence_length = spec.max_seq_length, vocab_size = max(self.vocab_sizes),
            resident_bytes = resident_bytes, system_bytes = system_bytes, skip = spec.skip_memory_preflight)
        student_spec = _gkd_head_spec(student_model)
        teacher_spec = student_spec if teacher_policy is not None else _gkd_head_spec(teacher)
        teacher_spec = None if teacher_spec is None else teacher_spec._replace(trainable = False)
        scorers = teacher_context(teacher, teacher_policy), student_spec, teacher_spec
        if isinstance(self.options, XTokenOptions):
            return build_xtoken_loss_fn(self.options, self.projection_path, *scorers, spec.chunk_size)
        return build_uld_loss_fn(self.options, *scorers, *self.vocab_sizes, spec.chunk_size)
