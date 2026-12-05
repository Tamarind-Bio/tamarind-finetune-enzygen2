"""EnzyGen2 finetuning on Tamarind: the built-in `enzygen2-finetune` tool as a custom tool with live tracking.

Runs upstream `fairseq_cli/finetune.py` (LeiLiLab/EnzyGen2 @ 76957c0f, built into the image at /opt/EnzyGen2) with exactly the flags
the built-in tool's runner passes (tamarind-utils run_scripts/run_enzygen2.py `run_finetune`), in the `enzygen2` conda
environment (Python 3.9, torch 1.13, CUDA 11.6). That environment cannot import the Tamarind SDK (Python 3.10+), so this file, which
runs in the base Python with the SDK, starts the trainer through enzygen2_hooks.py and follows the events it writes: every stats line
the trainer logs and every time it writes a new `checkpoint_best.pt`.

There are no @tm decorators here on purpose: the platform refuses a hand-written predictor output block (a standalone `pdb` output,
the `lead` tag) next to decorators, so the whole `finetune` block is hand-written in config.json. run.sh serves predictions itself.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import tamarind as tm

import data_prep
import tm_track

ROOT = Path(__file__).resolve().parent
UPSTREAM = "LeiLiLab/EnzyGen2@76957c0f34ac287060570bf21b09f0466800f2d6"

# Where the image puts things (outside /app, which the uploaded source replaces). Overridable for the local smoke.
ENZYGEN2_DIR = Path(os.environ.get("ENZYGEN2_DIR", "/opt/EnzyGen2"))
ENZYGEN2_PYTHON = os.environ.get("ENZYGEN2_PYTHON", "/opt/miniconda3/envs/enzygen2/bin/python")
PRETRAINED_CHECKPOINT = Path(os.environ.get("ENZYGEN2_PRETRAINED_CHECKPOINT") or ENZYGEN2_DIR / "models" / "EnzyGen2" / "checkpoint_best.pt")
# Test seams for the CPU smoke only (the real run uses the 650M ESM-2 encoder, width 1280, and the pretrained checkpoint).
ESM_MODEL = os.environ.get("ENZYGEN2_ESM_MODEL") or "esm2_t33_650M_UR50D"
ENCODER_EMBED_DIM = os.environ.get("ENZYGEN2_ENCODER_EMBED_DIM") or "1280"
FROM_SCRATCH = os.environ.get("ENZYGEN2_FROM_SCRATCH") == "1"

BEST_FILE = "checkpoint_best.pt"
OBJECTIVE_METRIC = "val/loss"

# Defaults of the built-in form (web job_settings.js `enzygen2-finetune`).
DEFAULTS = {"epochs": 50, "learningRate": 5e-5, "maxUpdate": 300000, "dropout": 0.3}
CASTS: dict[str, Callable[[Any], Any]] = {
    "epochs": lambda v: data_prep.whole_number("epochs", v, minimum=1, maximum=200),  # config.json min and max
    "learningRate": lambda v: data_prep.non_negative_number("learningRate", v),
    "maxUpdate": lambda v: data_prep.whole_number("maxUpdate", v, minimum=1),  # config.json min
    "dropout": float,
}

# The stats worth a curve. fairseq also prints sample size, wps, ups, wpb, bsz, wall, train_wall and more.
TRAIN_STATS = ("loss", "sequence loss", "coordinate loss", "lr", "gnorm", "clip")
VALID_STATS = ("loss", "sequence loss", "coordinate loss", "best_loss")
# fairseq prints one `train_inner` line per LOG_INTERVAL updates, and a metric series may hold 20,000 points in the UI (and the worker reads at
# most finetune_contract.MAX_LOG_BYTES = 50 MiB of metrics.jsonl, about 285,000 lines of ~185 bytes, tamarind-utils 902329d6f:
# finetune_contract.py:354). The stride below keeps each series at MAX_SERIES_POINTS inner points however long the run is allowed to go; the
# `train` and `valid` lines add at most one point per epoch (200).
LOG_INTERVAL = 10
MAX_SERIES_POINTS = 10000


def series_stride(max_update: int, epochs: int, train_proteins: int) -> tm_track.Stride:
    """Keep every Nth inner line, N from the most updates the run can take: `maxUpdate`, or `epochs` passes of one update per protein
    (a batch holds at least one protein, so no pass takes more updates than the training set has proteins).

    A run of up to MAX_SERIES_POINTS * LOG_INTERVAL = 100,000 updates keeps every line. The earlier fixed rule (every line for the first
    10,000, then every 10th) went past 20,000 points once a run could pass about 1.1 million updates, and `maxUpdate` has no upper bound."""
    updates = max(1, min(int(max_update), int(epochs) * max(1, int(train_proteins))))
    return tm_track.Stride(total_steps=math.ceil(updates / LOG_INTERVAL), max_points=MAX_SERIES_POINTS)


def settings() -> dict[str, Any]:
    """The four hyperparameters: the platform's typed file first, then the environment variable of the same name, then the default."""
    declared = tm.hyperparameters()
    out: dict[str, Any] = {}
    for name, default in DEFAULTS.items():
        raw = declared.get(name)
        if raw is None or raw == "":
            raw = os.environ.get(name)
        out[name] = default if raw is None or raw == "" else CASTS[name](raw)
    return out


def finetune_command(data_path: Path, protein_task: str, save_dir: Path, hp: dict[str, Any]) -> list[str]:
    """The fairseq finetune command of the built-in runner (run_enzygen2.py `run_finetune`), flag for flag, behind the hook runner."""
    cmd = [
        ENZYGEN2_PYTHON, str(ROOT / "enzygen2_hooks.py"), str(ENZYGEN2_DIR / "fairseq_cli" / "finetune.py"),
        str(data_path),
    ]  # fmt: skip
    if not FROM_SCRATCH:
        cmd += ["--finetune-from-model", str(PRETRAINED_CHECKPOINT)]
    cmd += [
        "--save-dir", str(save_dir),
        "--task", "geometric_protein_design",
        "--protein-task", protein_task,
        "--dataset-impl-source", "raw",
        "--dataset-impl-target", "coor",
        "--data-stage", "finetuning",
        "--criterion", "geometric_protein_ncbi_loss",
        "--encoder-factor", "1.0",
        "--decoder-factor", "1e-2",
        "--arch", "geometric_protein_model_ncbi_esm",
        "--encoder-embed-dim", ENCODER_EMBED_DIM,
        "--pretrained-esm-model", ESM_MODEL,
        "--egnn-mode", "rm-node",
        "--decoder-layers", "3",
        "--knn", "30",
        "--dropout", str(hp["dropout"]),
        "--optimizer", "adam",
        "--adam-betas", "(0.9,0.98)",
        "--lr", str(hp["learningRate"]),
        "--lr-scheduler", "inverse_sqrt",
        "--stop-min-lr", "1e-10",
        "--warmup-updates", "4000",
        "--warmup-init-lr", "1e-5",
        "--clip-norm", "0.0001",
        "--ddp-backend", "legacy_ddp",
        "--log-format", "simple",
        "--log-interval", str(LOG_INTERVAL),
        "--max-tokens", "1024",
        "--update-freq", "1",
        "--max-update", str(hp["maxUpdate"]),
        "--max-epoch", str(hp["epochs"]),
        "--validate-after-updates", "0",
        "--validate-interval-updates", "0",
        "--save-interval-updates", "0",
        "--valid-subset", "valid",
        "--max-sentences-valid", "8",
        "--validate-interval", "1",
        "--no-epoch-checkpoints",
        "--no-last-checkpoints",
        "--keep-interval-updates", "1",
        "--skip-invalid-size-inputs-valid-test",
    ]  # fmt: skip
    return cmd


class EventTailer:
    """Follows the JSON-lines events file the hook runner writes and hands each complete line to `handler`, from a thread."""

    def __init__(self, path: Path, handler: Callable[[dict], None], poll_seconds: float = 0.5) -> None:
        self.path = Path(path)
        self.handler = handler
        self.poll_seconds = poll_seconds
        self._offset = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()  # the thread and stop()'s last pass must not read the same lines twice
        self.error: BaseException | None = None

    def poll(self) -> int:
        with self._lock:
            return self._poll()

    def _poll(self) -> int:
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
        except OSError:
            return 0
        end = chunk.rfind(b"\n")
        if end < 0:
            return 0  # a half-written line: wait for the rest
        self._offset += end + 1
        count = 0
        for line in chunk[: end + 1].splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                print(f"[enzygen2] unreadable event line: {line[:200]!r}", file=sys.stderr, flush=True)
                continue
            try:
                self.handler(event)
            except Exception as exc:  # noqa: BLE001 - a reporting problem must not stop the training that is running
                self.error = exc
                print(f"[enzygen2] handling an event failed: {exc!r}", file=sys.stderr, flush=True)
            count += 1
        return count

    def _run(self) -> None:
        while not self._stop.wait(self.poll_seconds):
            self.poll()

    def start(self) -> EventTailer:
        self._thread = threading.Thread(target=self._run, name="enzygen2-events", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.poll()


class Reporter:
    """Turns hook events into curves and checkpoints.

    One step axis: the trainer's update count. Train stats arrive every 10 updates (`train_inner`) and at the end of each epoch
    (`train`); validation stats arrive at the end of each epoch (`valid`), and a `best` event follows when the validation loss
    produced a new checkpoint_best.pt. That file is MOVED into a `tm.checkpoint` directory (no copy: it can be several GB) with the
    sidecar, and only then is the trainer let go on."""

    def __init__(self, *, events_file: Path, sidecar: dict[str, Any], stride: Callable[[int], bool] | None = None) -> None:
        self.ack_file = Path(str(events_file) + ".ack")
        self.sidecar = dict(sidecar)
        self.best = tm_track.Best(OBJECTIVE_METRIC, mode="min")
        self.epoch = 0
        self.saved = False
        self.skipped = 0  # best-checkpoint events whose validation loss was not a finite number: not recorded
        self.failed: BaseException | None = None  # the first best checkpoint that could not be recorded; finish() fails the run on it
        self.stride = stride or tm_track.Stride()  # called with the count of inner lines seen; True keeps this one
        self.logged_inner = 0
        self.last_valid: dict[str, float] = {}
        self.last_valid_step: int | None = None  # the update count that `last_valid` was printed at

    def handle(self, event: dict) -> None:
        kind = event.get("kind")
        if kind in ("log", "print"):
            self.on_stats(event)
        elif kind == "best":
            try:
                try:
                    self.on_best(event)
                finally:
                    self.ack(int(event["seq"]))  # always release the trainer, whatever happened above
            except Exception as exc:
                if self.failed is None:
                    self.failed = exc  # the tailer logs and swallows it; without this the run would still end "successfully"
                raise

    def ack(self, seq: int) -> None:
        self.ack_file.write_text(str(seq))

    def on_stats(self, event: dict) -> None:
        tag, step, stats = event.get("tag"), event.get("step"), event.get("stats") or {}
        if step is None:
            return
        if tag == "train_inner":
            self.logged_inner += 1
            if not self.stride(self.logged_inner):
                return
            tm_track.log(select(stats, TRAIN_STATS), step=step, prefix="train/")
        elif tag == "train":
            self.epoch += 1
            tm_track.log({**select(stats, TRAIN_STATS)}, step=step, prefix="train/")
            tm_track.log({"epoch": self.epoch}, step=step)
        elif tag == "valid":
            self.last_valid = tm_track.numeric(select(stats, VALID_STATS), prefix="val/")
            self.last_valid_step = step
            tm_track.log(select(stats, VALID_STATS), step=step, prefix="val/")

    def on_best(self, event: dict) -> None:
        step = int(event["updates"])
        # Only the validation stats: fairseq prints the epoch's train summary AFTER it has validated and saved, so the train stats
        # seen so far are the previous epoch's. (The epoch's own train/* are logged at this same step a moment later.)
        # The best event carries the loss fairseq compared, so it is the objective of this checkpoint; the validation line is the same epoch's
        # only if it was printed at this update count. When that line was lost (a stats event that could not be written is only reported) the
        # previous epoch's numbers must not be recorded under this checkpoint, or the registered best and the reported final loss would differ.
        metrics = dict(self.last_valid) if self.last_valid_step == step else {}
        if event.get("val_loss") is not None:
            metrics[OBJECTIVE_METRIC] = event["val_loss"]
        objective = metrics.get(OBJECTIVE_METRIC)
        if isinstance(objective, bool) or not isinstance(objective, (int, float)) or not math.isfinite(objective):
            # fairseq saves checkpoint_best.pt for an inf loss on the first epoch (inf <= inf), and tm_track drops a non-finite objective:
            # recording it would register a checkpoint with no objective, and `saved` would let a run with no usable model pass. The
            # file stays where fairseq wrote it, and the next real best overwrites it; finish() fails the run if none ever comes.
            self.skipped += 1
            print(f"[enzygen2] best checkpoint at update {step} not recorded: {OBJECTIVE_METRIC} is {objective!r}, not a finite number",
                  file=sys.stderr, flush=True)
            return
        source = Path(event["path"])

        def save_fn(path: Path) -> None:
            shutil.move(str(source), str(path / BEST_FILE))

        tm_track.save_checkpoint(
            step, metrics, save_fn,
            sidecar={**self.sidecar, "step": step, "epoch": event.get("epoch"), "valLoss": metrics.get(OBJECTIVE_METRIC)},
        )  # fmt: skip
        self.best.update(metrics, step)
        self.saved = True

    def finish(self) -> None:
        if self.failed is not None:
            # An earlier best checkpoint may be recorded, so `saved` is true; but the trainer found a better one this run could not
            # keep, and the platform would register the older, worse model under a stale objective.
            raise RuntimeError(
                f"a new best checkpoint could not be recorded ({self.failed!r}); the registered model would not be the best one found"
            ) from self.failed
        if not self.saved:
            detail = f" ({self.skipped} best-checkpoint event(s) had no finite {OBJECTIVE_METRIC})" if self.skipped else ""
            raise RuntimeError("training finished without writing a best checkpoint; no model to register" + detail)
        tm_track.log_final({OBJECTIVE_METRIC: self.best.value}, self.best.step)


def select(stats: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    """The named fairseq stats (some have spaces, which tm_track.metric_name turns into underscores)."""
    return {name: stats[name] for name in names if name in stats}


def main() -> None:
    hp = settings()
    protein_task = (os.environ.get("proteinTask") or "").strip()
    data_file = os.environ.get("dataFile")
    if not data_file or not Path(data_file).is_file():
        raise FileNotFoundError(f"training data not found (dataFile={data_file!r})")
    # upstream reads data/ncbi2id.json from its own directory (the cwd of the run); a taxonomy key that is not in it is a KeyError mid-start
    taxonomy = data_prep.load_taxonomy_table(ENZYGEN2_DIR / "data" / "ncbi2id.json")
    data = data_prep.load_training_data(data_file, protein_task, taxonomy)
    tm_track.log_dataset_safe(data_prep.dataset_rows(data, "train"), "train", name="train")
    tm_track.log_dataset_safe(data_prep.dataset_rows(data, "valid"), "validation", name="valid")
    counts = data_prep.protein_counts(data)
    for split, (total, too_long) in counts.items():
        if too_long:
            print(
                f"[enzygen2] NOTE: {too_long} of {total} proteins in the '{split}' split have more than {data_prep.MAX_RESIDUES} residues; "
                "fairseq skips them (its limit is 1,024 positions including the start and end tokens), as in the built-in tool.",
                file=sys.stderr, flush=True,
            )  # fmt: skip
    del data
    train_proteins = counts["train"][0] - counts["train"][1]  # the ones fairseq will not skip

    if not FROM_SCRATCH and not PRETRAINED_CHECKPOINT.is_file():
        raise FileNotFoundError(f"the pretrained EnzyGen2 checkpoint is not in this image: {PRETRAINED_CHECKPOINT}")
    if not FROM_SCRATCH:
        # The weights --finetune-from-model starts from; the 650M ESM-2 encoder is architecture, not the base model.
        tm.base_model("LeiLiLab/EnzyGen2")

    run_dir = tm.run_dir()
    save_dir = run_dir / ".fairseq-save"  # fairseq writes checkpoint_best.pt here; each best one is moved out as it is recorded
    shutil.rmtree(save_dir, ignore_errors=True)
    save_dir.mkdir(parents=True)
    events_file = run_dir / ".enzygen2-events.jsonl"
    events_file.unlink(missing_ok=True)
    Path(str(events_file) + ".ack").unlink(missing_ok=True)

    reporter = Reporter(
        events_file=events_file,
        stride=series_stride(hp["maxUpdate"], hp["epochs"], train_proteins),
        sidecar={
            "tool": "enzygen2-finetune",
            "upstream": UPSTREAM,
            # What the built-in inference tool made the user type again; the predictor uses it when ncbiId is left blank.
            "proteinTask": protein_task,
            "ncbiId": protein_task,
            "esmModel": ESM_MODEL,
            "encoderEmbedDim": int(ENCODER_EMBED_DIM),
            "pretrainedFrom": None if FROM_SCRATCH else "EnzyGen2 pretrained checkpoint (models/EnzyGen2/checkpoint_best.pt)",
            "hyperparameters": hp,
        },
    )
    tailer = EventTailer(events_file, reporter.handle).start()
    env = {**os.environ, "ENZYGEN2_EVENTS_FILE": str(events_file), "PYTHONPATH": str(ENZYGEN2_DIR), "PYTHONUNBUFFERED": "1"}
    cmd = finetune_command(Path(data_file), protein_task, save_dir, hp)
    print(f"Running finetune.py with protein_task={protein_task}, epochs={hp['epochs']}, lr={hp['learningRate']}", flush=True)
    try:
        returncode = subprocess.run(cmd, cwd=ENZYGEN2_DIR, env=env, check=False).returncode
    finally:
        tailer.stop()
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, cmd[:3])
    reporter.finish()
    shutil.rmtree(save_dir, ignore_errors=True)
    events_file.unlink(missing_ok=True)
    Path(str(events_file) + ".ack").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
