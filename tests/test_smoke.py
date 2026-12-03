"""Smoke: the REAL training path (train.py -> enzygen2_hooks.py -> upstream fairseq_cli/finetune.py) and the REAL predictor
(python -m tamarind.finetune predict -> upstream fairseq_cli/generate.py) on CPU, then the conformance checker.

Needs what the image has, so it runs only when ENZYGEN2_DIR (an upstream EnzyGen2 checkout at the pinned commit with its
Cython extensions built and data/ncbi2id.json present) and ENZYGEN2_PYTHON (a Python 3.9 environment with torch 1.13 that can
import it) are set. CI builds both; see .github/workflows/ci.yml and the README.

What is STUBBED, exactly:
- the encoder is ESM-2 8M (esm2_t6_8M_UR50D, width 320, 6 layers, 30 MB) instead of the 650M model: ENZYGEN2_ESM_MODEL and
  ENZYGEN2_ENCODER_EMBED_DIM replace the two flags that name it;
- the model trains from scratch: the 650M-parameter pretrained EnzyGen2 checkpoint (a Google Drive download) is not used
  (ENZYGEN2_FROM_SCRATCH=1 drops --finetune-from-model);
- upstream's hard-coded `torch.device("cuda")` is pointed at the CPU by tests/cpu_preload.py;
- the data are 6 + 3 random 24-residue "proteins" on a random-walk backbone.
Everything else (the fairseq task, model, criterion, optimizer flags, validation, checkpointing, the hooks, the tailer, tm_track, the SDK,
generate.py and the output conversion) is the real code.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest
from conftest import ROOT, TAXON, write_structure, write_training_json

ENZYGEN2_DIR = os.environ.get("ENZYGEN2_DIR")
ENZYGEN2_PYTHON = os.environ.get("ENZYGEN2_PYTHON")
pytestmark = pytest.mark.skipif(not (ENZYGEN2_DIR and ENZYGEN2_PYTHON), reason="needs ENZYGEN2_DIR and ENZYGEN2_PYTHON (see README)")

ESM_SMALL = "esm2_t6_8M_UR50D"
ESM_URLS = (
    f"https://dl.fbaipublicfiles.com/fair-esm/models/{ESM_SMALL}.pt",
    f"https://dl.fbaipublicfiles.com/fair-esm/regression/{ESM_SMALL}-contact-regression.pt",
)
EPOCHS = 3


@pytest.fixture(scope="module")
def torch_home(tmp_path_factory) -> Path:
    """A torch hub cache holding the 30 MB ESM-2 8M weights (downloaded once, from the same public URL upstream uses)."""
    home = Path(os.environ.get("ENZYGEN2_TEST_TORCH_HOME") or tmp_path_factory.mktemp("torch_home"))
    checkpoints = home / "hub" / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for url in ESM_URLS:
        target = checkpoints / url.rsplit("/", 1)[1]
        if not target.is_file():
            urllib.request.urlretrieve(url, target)
    return home


def smoke_env(run_dir: Path, torch_home: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "TAMARIND_RUN_DIR": str(run_dir),
            "TAMARIND_HYPERPARAMETERS": "",
            "TAMARIND_OBJECTIVE": json.dumps({"metric": "val/loss", "mode": "min"}),  # the platform exports this for a hand-written block
            "ENZYGEN2_ESM_MODEL": ESM_SMALL,
            "ENZYGEN2_ENCODER_EMBED_DIM": "320",
            "ENZYGEN2_FROM_SCRATCH": "1",
            "ENZYGEN2_PRELOAD": str(ROOT / "tests" / "cpu_preload.py"),
            "TORCH_HOME": str(torch_home),
            "CUDA_VISIBLE_DEVICES": "",
        }
    )
    return env


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, torch_home):
    tmp = tmp_path_factory.mktemp("train")
    hyper = tmp / "hp.json"
    hyper.write_text(json.dumps({"epochs": EPOCHS, "learningRate": 5e-5, "maxUpdate": 300000, "dropout": 0.3}))
    env = smoke_env(tmp / "run", torch_home)
    env.update({"TAMARIND_HYPERPARAMETERS": str(hyper), "dataFile": str(write_training_json(tmp / "data.json")), "proteinTask": TAXON})
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1500, check=False)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-4000:]
    return tmp / "run", done


def test_training_reports_what_the_platform_reads(trained):
    run_dir, _ = trained
    out = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(run_dir),
            "--objective", "val/loss:min",
            "--require-file", "checkpoint_best.pt", "--require-file", "tamarind_sidecar.json",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stdout + out.stderr


def test_curves_come_from_the_trainers_own_stats(trained):
    run_dir, done = trained
    metrics = records(run_dir / "metrics.jsonl")
    names = {k for m in metrics for k in m if k not in ("step", "time")}
    # fairseq's "sequence loss" and "coordinate loss" have spaces; they are sanitised, not dropped
    assert {"train/loss", "train/sequence_loss", "train/coordinate_loss", "val/loss", "val/sequence_loss", "val/coordinate_loss"} <= names
    assert {"epoch", "final/val/loss", "final/best_step"} <= names
    assert not [n for n in names if " " in n]
    valid = [m for m in metrics if "val/loss" in m and m.get("step") is not None]
    assert len(valid) >= EPOCHS  # one per epoch, plus log_final's repeat at the best step
    # the number logged is the number fairseq printed for the validation set (its logging goes to stdout)
    printed = [line for line in (done.stdout + done.stderr).splitlines() if "valid on 'valid' subset" in line]
    assert len(printed) == EPOCHS, done.stdout[-1500:]
    shown = [float(re.search(r"\| loss ([0-9.]+)", line).group(1)) for line in printed]
    assert {round(m["val/loss"], 3) for m in valid} == {round(v, 3) for v in shown}


def test_the_best_checkpoint_was_moved_into_the_registered_directory(trained):
    run_dir, _ = trained
    ckpts = records(run_dir / "checkpoints.jsonl")
    assert ckpts and all(c["metrics"].get("val/loss") is not None for c in ckpts)
    # the validation line of the epoch is matched to its best event by the update count: both parts of the loss are recorded with it
    assert all({"val/sequence_loss", "val/coordinate_loss"} <= set(c["metrics"]) for c in ckpts)
    best = min((c for c in ckpts if Path(c["path"]).is_dir()), key=lambda c: c["metrics"]["val/loss"])
    directory = Path(best["path"])
    assert (directory / "checkpoint_best.pt").stat().st_size > 1_000_000
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["ncbiId"] == TAXON and sidecar["proteinTask"] == TAXON and sidecar["encoderEmbedDim"] == 320
    # fairseq's own save directory is empty again: nothing is copied, the file is moved
    assert not list((run_dir / ".fairseq-save").glob("*.pt")) if (run_dir / ".fairseq-save").exists() else True


def registered_directory(run_dir: Path) -> Path:
    ckpts = [c for c in records(run_dir / "checkpoints.jsonl") if Path(c["path"]).is_dir()]
    return Path(min(ckpts, key=lambda c: c["metrics"]["val/loss"])["path"])


def predict(trained, tmp_path, torch_home, structure: Path, **settings):
    run_dir, _ = trained
    out_dir = tmp_path / "out"
    out_dir.mkdir(exist_ok=True)
    inputs = {"pdbFile": str(structure), "chain": "A", "motif": "5,7,9", "numDesigns": 2, "decodingStrategy": "top-p", "toppProbability": "0.4"}
    inputs.update(settings)
    inputs_file = tmp_path / "inputs.json"
    inputs_file.write_text(json.dumps(inputs))
    env = smoke_env(out_dir, torch_home)
    env.update(
        {
            "TAMARIND_MODE": "predict",
            "TAMARIND_WEIGHTS_DIR": str(registered_directory(run_dir)),
            "TAMARIND_PREDICTOR": "predictor.py:Enzygen2Predictor",
            "TAMARIND_INPUTS_FILE": str(inputs_file),
            "TAMARIND_PREDICTIONS_FILE": str(out_dir / "predictions.csv"),
        }
    )
    # what run.sh does when the platform sets TAMARIND_MODE=predict
    done = subprocess.run([sys.executable, "-m", "tamarind.finetune", "predict"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False)
    return done, out_dir


def test_predictor_returns_rows_and_one_backbone_pdb_per_design(trained, tmp_path, torch_home):
    structure = write_structure(tmp_path / "pdbFile.pdb")
    done, out_dir = predict(trained, tmp_path, torch_home, structure)  # ncbiId left blank: the model's sidecar supplies it
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    rows = list(csv.DictReader((out_dir / "predictions.csv").open()))
    assert [r["design_id"] for r in rows] == ["design_1", "design_2"]
    assert set(rows[0]) >= {"design_id", "sequence", "source_sequence", "log_likelihood", "sequence_length"}
    for r in rows:
        assert int(r["sequence_length"]) == len(r["sequence"]) == len(r["source_sequence"]) == 24
        assert 0.0 <= float(r["log_likelihood"]) <= 1.0
        pdb = out_dir / f"{r['design_id']}_A.pdb"  # the structurePath of the design_id column
        assert pdb.is_file() and pdb.read_text().count(" CA ") == 24
    check = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(trained[0]), "--objective", "val/loss:min",
            "--predictions", str(out_dir / "predictions.csv"),
            "--columns", "design_id,sequence,source_sequence,log_likelihood,sequence_length",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )  # fmt: skip
    assert check.returncode == 0, check.stdout + check.stderr


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"motif": "5,x"}, "Invalid motif format"),
        ({"motif": "99"}, "Residue 99 not found in chain A"),
        ({"chain": "B"}, "No amino acid residues with C-alpha atoms found in chain B"),
        ({"decodingStrategy": "beam"}, "decodingStrategy must be one of"),
    ],
)
def test_predictor_refuses_bad_input_with_the_builtin_messages(trained, tmp_path, torch_home, settings, message):
    structure = write_structure(tmp_path / "pdbFile.pdb")
    done, out_dir = predict(trained, tmp_path, torch_home, structure, **settings)
    assert done.returncode != 0
    assert message in done.stderr
    assert not (out_dir / "predictions.csv").exists()
