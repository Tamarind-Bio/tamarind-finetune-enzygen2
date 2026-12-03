"""Run an upstream EnzyGen2 / fairseq entry script with its progress bar and checkpoint saver observed.

    python enzygen2_hooks.py /opt/EnzyGen2/fairseq_cli/finetune.py <the script's own arguments>

This file runs in the `enzygen2` conda environment (Python 3.9, torch 1.13), which cannot import the Tamarind SDK (it needs
Python 3.10+), so it uses only the standard library and writes JSON lines to the file named by ENZYGEN2_EVENTS_FILE. train.py
runs in the base Python with the SDK, tails that file, and turns the lines into `tm.log` and `tm.checkpoint` calls.

What it observes, without changing any upstream file:

- `fairseq.logging.progress_bar.progress_bar(...)` returns the object the training loop calls `.log(stats, tag="train_inner", step=)`
  and `.print(stats, tag="train" | "valid", step=)` on (fairseq_cli/finetune.py:307, :324, :479). Both are wrapped to emit the stats
  first and then call the original, so the usual stderr log lines are unchanged.
- `fairseq.checkpoint_utils.save_checkpoint` is wrapped. After it returns, if `checkpoint_best.pt` was (re)written, a `best` event is
  emitted and the process WAITS (up to ENZYGEN2_ACK_TIMEOUT seconds) until train.py acknowledges it, because train.py moves that file
  into a `tm.checkpoint` directory and the next improvement must not overwrite it first. If that event cannot be written the process
  raises (ends non-zero) rather than carry on with a model train.py was never told about.

For tests only, ENZYGEN2_PRELOAD may name a Python file that is run before the script (the CPU smoke uses it to point two hard-coded
`torch.device("cuda")` module variables of the upstream model code at the CPU).
"""

from __future__ import annotations

import json
import os
import runpy
import sys
import time

EVENTS_FILE = os.environ.get("ENZYGEN2_EVENTS_FILE", "")
ACK_TIMEOUT = float(os.environ.get("ENZYGEN2_ACK_TIMEOUT", "3600"))
BEST_FILE = "checkpoint_best.pt"

_seq = 0


def _plain(value):
    """A JSON-friendly number or string for one fairseq stat (they are floats, ints, strings or 0-d tensors/meters)."""
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:  # noqa: BLE001 - a tensor with several values: fall through to str
            return str(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def emit(event, required=False):
    """Append one event line; returns its sequence number.

    A stats event that cannot be written is only reported: observing must not end a training run. A `required` event (a new best
    checkpoint) raises instead. If it were only reported, train.py would never hear that fairseq found a better model, the wrapper would wait
    out the acknowledgement timeout for an event that does not exist, and the run would end "successfully" with the older checkpoint
    registered under its stale objective."""
    global _seq
    _seq += 1
    if EVENTS_FILE:
        try:
            with open(EVENTS_FILE, "a") as handle:
                handle.write(json.dumps({"seq": _seq, **event}, default=str) + "\n")
        except OSError as exc:
            print(f"[enzygen2_hooks] could not write an event: {exc}", file=sys.stderr, flush=True)
            if required:
                raise
    return _seq


def _wait_for_ack(seq):
    """Block until train.py has written `seq` (or more) into the .ack file, or the timeout passes."""
    if not EVENTS_FILE:
        return
    ack = EVENTS_FILE + ".ack"
    deadline = time.time() + ACK_TIMEOUT
    while time.time() < deadline:
        try:
            with open(ack) as handle:
                if int(handle.read().strip() or 0) >= seq:
                    return
        except (OSError, ValueError):
            pass
        time.sleep(0.2)
    print(f"[enzygen2_hooks] no acknowledgement of event {seq} after {ACK_TIMEOUT:.0f}s; continuing", file=sys.stderr, flush=True)


def _stamp(path):
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_mtime_ns, info.st_size, info.st_ino)


def install():
    from fairseq import checkpoint_utils
    from fairseq.logging import progress_bar

    original_bar = progress_bar.progress_bar

    def observe(method, kind):
        def observed(stats, tag=None, step=None):
            try:
                emit({"kind": kind, "tag": tag, "step": step, "stats": {str(k): _plain(v) for k, v in dict(stats).items()}})
            except Exception as exc:  # noqa: BLE001
                print(f"[enzygen2_hooks] could not observe {kind}: {exc}", file=sys.stderr, flush=True)
            return method(stats, tag=tag, step=step)

        return observed

    def observed_progress_bar(*args, **kwargs):
        bar = original_bar(*args, **kwargs)
        bar.log = observe(bar.log, "log")
        bar.print = observe(bar.print, "print")
        return bar

    progress_bar.progress_bar = observed_progress_bar

    original_save = checkpoint_utils.save_checkpoint

    def observed_save_checkpoint(cfg, trainer, epoch_itr, val_loss, *args, **kwargs):
        path = os.path.join(cfg.save_dir, BEST_FILE)
        before = _stamp(path)
        result = original_save(cfg, trainer, epoch_itr, val_loss, *args, **kwargs)
        if _stamp(path) not in (None, before):
            seq = emit(
                {
                    "kind": "best",
                    "epoch": epoch_itr.epoch,
                    "updates": trainer.get_num_updates(),
                    "val_loss": None if val_loss is None else _plain(val_loss),
                    "path": path,
                },
                required=True,
            )
            _wait_for_ack(seq)
        return result

    # The original reads and writes `save_checkpoint.best` through its own module-global name, which is now this wrapper, so
    # fairseq's "best so far" bookkeeping (and the `best_loss` it prints) keeps working on the wrapper's attribute.
    checkpoint_utils.save_checkpoint = observed_save_checkpoint


def main(argv):
    if not argv:
        sys.exit("usage: enzygen2_hooks.py <fairseq entry script> [its arguments]")
    script = os.path.abspath(argv[0])
    preload = os.environ.get("ENZYGEN2_PRELOAD")
    if preload:
        runpy.run_path(preload, run_name="enzygen2_preload")
    install()
    emit({"kind": "ready"})
    # Import exactly as `python script.py` would: the script's own directory first (generate.py imports a sibling module,
    # generate_pdb_file), and not this runner's directory.
    sys.path[0] = os.path.dirname(script)
    sys.argv = [script, *argv[1:]]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
