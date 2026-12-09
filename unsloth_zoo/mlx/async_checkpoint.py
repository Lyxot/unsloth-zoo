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

"""MLXTrainer's side of UNSLOTH_ASYNC_CHECKPOINT=1: a step checkpoint is written by a background thread while
training continues, into a hidden sibling folder renamed to checkpoint-N once complete."""

import json
import os
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

import mlx.core as mx

__all__ = [
    "async_checkpoint_enabled",
    "pending_checkpoint",
    "remove_stale_staging",
    "start_async_checkpoint",
    "wait_for_async_checkpoint",
    "ASYNC_CHECKPOINT_STATS",
]

_ENV = "UNSLOTH_ASYNC_CHECKPOINT"
_RAM_ENV = "UNSLOTH_ASYNC_CHECKPOINT_RAM_FRACTION"
_PENDING = "_unsloth_async_checkpoint_pending"
# Callbacks whose on_save does not read the checkpoint folder.
_INERT_ON_SAVE = {"TrackioCallback", "SwanLabCallback", "UnslothMFUCallback", "EvalLossEarlyStopping"}

ASYNC_CHECKPOINT_STATS = {
    "deferred_saves": 0,
    "deferred_files": 0,
    "sync_saves": 0,
    "snapshot_s": 0.0,  # training stall: collecting and evaluating the arrays
    "write_s": 0.0,
    "last_stall_s": 0.0,
    "last_write_s": 0.0,
}


def async_checkpoint_enabled():
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _ram_budget():
    try:
        fraction = float(os.environ.get(_RAM_ENV, "0.5"))
    except ValueError:
        fraction = 0.5
    try:
        import psutil
        available = psutil.virtual_memory().available
    except Exception:
        return None
    return int(max(0.0, min(fraction, 0.9)) * available)


def _value(x):
    return str(getattr(x, "value", x)).lower()


def _reads_checkpoint(callback):
    from transformers import TrainerCallback

    cls = type(callback)
    if getattr(cls, "on_save", None) is TrainerCallback.on_save or cls.__name__ in _INERT_ON_SAVE:
        return False
    a = lambda name: getattr(callback, name, None)
    # Integrations that upload the checkpoint folder only when configured to.
    known = {
        "WandbCallback": lambda: _value(a("_log_model")) == "checkpoint",
        "MLflowCallback": lambda: bool(a("_log_artifacts")),
        "NeptuneCallback": lambda: bool(a("_should_upload_checkpoint")),
        "ClearMLCallback": lambda: bool(a("_log_model")),
        "FlyteCallback": lambda: bool(a("sync_checkpoints")),
        "DVCLiveCallback": lambda: _value(a("_log_model")) == "all",
        "MergeModelCallback": lambda: bool(a("merge_at_every_checkpoint")),
    }.get(cls.__name__)
    return True if known is None else known()


def _saves_synchronously(trainer, folder):
    # An existing folder, a hub upload and an on_save callback all read the checkpoint as soon as save returns.
    handler = getattr(trainer, "callback_handler", None)
    return (
        os.path.exists(folder)
        or getattr(trainer.args, "push_to_hub", False)
        or any(_reads_checkpoint(cb) for cb in getattr(handler, "callbacks", ()))
    )


class _Pending:
    def __init__(self, folder):
        self.folder = folder
        self.thread = None
        self.error = None
        self.done = threading.Event()
        self.go = threading.Event()
        # "waiting" until the writer claims "writing" or a failed start claims "cancelled"; the claim owns staging.
        self.state = "waiting"
        self.lock = threading.Lock()


def pending_checkpoint(trainer):
    pending = trainer.__dict__.get(_PENDING)
    return None if pending is None else pending.folder


def remove_stale_staging(output_dir):
    """Removes the staging folders a run that crashed mid-write left behind; called before a run's first save."""
    for child in Path(output_dir).glob(".checkpoint-*-*"):
        if re.fullmatch(r"\.checkpoint-\d+-[0-9a-f]{8}", child.name) and child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors = True)


def wait_for_async_checkpoint(trainer):
    pending = trainer.__dict__.get(_PENDING)
    if pending is None:
        return
    # Kept pending until the writer is done, so an interrupted wait is drained again on the way out. An Event, not
    # join(): on Python 3.12 a join retried after KeyboardInterrupt can return while the thread still runs.
    pending.done.wait()
    pending.thread.join()
    trainer.__dict__.pop(_PENDING, None)
    if pending.error is not None:
        raise RuntimeError(
            "Unsloth: the background checkpoint write failed (UNSLOTH_ASYNC_CHECKPOINT=1)."
        ) from pending.error


def _snapshot(arrays):
    # Fresh handles on evaluated buffers: they share memory with the live arrays, which keeps MLX from donating them
    # to the next update, and leave the writer thread nothing to compute.
    out = {key: mx.contiguous(value) for key, value in arrays.items()}
    mx.eval(list(out.values()))
    return out


def start_async_checkpoint(trainer, folder, model, optimizer, trainer_state, force_sync, after):
    """Start writing checkpoint `folder` in the background and return True, or return False to have the caller save
    it synchronously. `trainer_state()` gives trainer_state.json; `after` runs on the writer thread once the folder
    is in place (checkpoint rotation)."""
    from .utils import _adapter_artifacts, _optimizer_state_arrays, _trainable_adapter_tensors
    from .utils import _write_adapter_artifacts, _write_optimizer_state, save_trainer_state

    folder = os.path.normpath(os.fspath(folder))
    if not async_checkpoint_enabled() or force_sync or _saves_synchronously(trainer, folder):
        if async_checkpoint_enabled():
            ASYNC_CHECKPOINT_STATS["sync_saves"] += 1
        return False
    start = time.time()
    try:
        tensors, adapter_config = _adapter_artifacts(model, _trainable_adapter_tensors(model))
        moments, metadata = _optimizer_state_arrays(optimizer)
        # Serialized now: the log history keeps growing while the thread writes.
        state = json.loads(json.dumps(trainer_state()))
    except Exception:
        # The synchronous save reports it as it always has.
        ASYNC_CHECKPOINT_STATS["sync_saves"] += 1
        return False
    budget = _ram_budget()
    nbytes = sum(value.nbytes for value in (*tensors.values(), *moments.values()))
    if budget is None or nbytes > budget:
        ASYNC_CHECKPOINT_STATS["sync_saves"] += 1
        return False
    tensors, moments = _snapshot(tensors), _snapshot(moments)
    Path(folder).parent.mkdir(parents = True, exist_ok = True)
    # os.mkdir, not tempfile.mkdtemp: the checkpoint keeps the umask's permissions, as a synchronous save does.
    staging = os.path.join(os.path.dirname(folder), f".{os.path.basename(folder)}-{secrets.token_hex(4)}")
    os.mkdir(staging)
    pending = _Pending(folder)

    def run():
        # go is set right after registration; the timeout keeps an interrupt before go.set() from stranding the writer.
        pending.go.wait(1.0)
        began = time.time()
        try:
            with pending.lock:
                if pending.state == "cancelled":
                    return
                pending.state = "writing"
            # No mx.stream(mx.cpu) here: the default device is process-wide, so it would move training to the CPU.
            _write_adapter_artifacts(staging, tensors, adapter_config)
            _write_optimizer_state(staging, moments, metadata)
            save_trainer_state(state, staging)
            os.replace(staging, folder)
            after()
        except BaseException as exc:
            pending.error = exc
        finally:
            shutil.rmtree(staging, ignore_errors = True)
            ASYNC_CHECKPOINT_STATS["write_s"] += time.time() - began
            ASYNC_CHECKPOINT_STATS["last_write_s"] = time.time() - began
            pending.done.set()

    pending.thread = threading.Thread(target = run, name = "unsloth-async-checkpoint", daemon = False)
    # A writer that start() launched before an error (Ctrl-C) is cancelled unless it already claimed staging, in which
    # case it finishes a complete checkpoint on its own.
    registered = False
    try:
        pending.thread.start()
        trainer.__dict__[_PENDING] = pending
        registered = True
    finally:
        if not registered:
            with pending.lock:
                if pending.state == "waiting":
                    pending.state = "cancelled"
            if pending.state == "cancelled":
                shutil.rmtree(staging, ignore_errors = True)
        pending.go.set()
    stall = time.time() - start
    ASYNC_CHECKPOINT_STATS["snapshot_s"] += stall
    ASYNC_CHECKPOINT_STATS["last_stall_s"] = stall
    ASYNC_CHECKPOINT_STATS["deferred_saves"] += 1
    ASYNC_CHECKPOINT_STATS["deferred_files"] += 3 + bool(adapter_config)
    return True
