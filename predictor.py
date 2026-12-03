"""Serve a model trained by this tool: the built-in `enzygen2-inference` tool as a predictor class.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:

- run_scripts/run_enzygen2.py `run_inference` and `run_generate`: PDB residue numbers -> 0-indexed positions among the chain's
  C-alpha residues, the structure -> a one-split EnzyGen2 JSON replicated `numDesigns` times, then upstream `fairseq_cli/generate.py`
  (batch size 1, `--data-stage finetuning`, `--protein-task <taxonomy id>`) run from the EnzyGen2 directory, because upstream reads
  `data/ncbi2id.json` from a path relative to the working directory.
- run_scripts/enzygen2_utils.py (vendored as enzygen2_utils.py): the structure parsing, the JSON conversion and the result rows.
- get_inputs.py `_enzygen2_validate_and_download_structure`: motif, taxonomy id and chain checks (data_prep.py).

Output: `predictions.csv` rows (`design_id`, `sequence`, `source_sequence`, `log_likelihood`, `sequence_length`) plus one backbone PDB per
design, `<design_id>_A.pdb`, written next to the CSV. The platform links each row to its file through the `structurePath` of the
`design_id` column declared by hand in config.json.

`generate.py` needs the `enzygen2` conda environment (fairseq, torch 1.13), which cannot import the Tamarind SDK, so it runs as a
subprocess like it does in the built-in tool. Everything else here runs in the base Python with the SDK.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import data_prep
import enzygen2_utils

# Same locations as train.py (the image bakes everything outside /app); overridable for the local smoke.
ENZYGEN2_DIR = Path(os.environ.get("ENZYGEN2_DIR", "/opt/EnzyGen2"))
ENZYGEN2_PYTHON = os.environ.get("ENZYGEN2_PYTHON", "/opt/miniconda3/envs/enzygen2/bin/python")
ROOT = Path(__file__).resolve().parent
BEST_FILE = "checkpoint_best.pt"
SIDECAR = "tamarind_sidecar.json"
# Form defaults of enzygen2-inference (web job_settings.js).
DEFAULT_NUM_DESIGNS = 1
DEFAULT_DECODING = "top-p"
DEFAULT_TOPP = 0.4
DECODING_STRATEGIES = ("greedy", "top-k", "top-p")


def _setting(inputs: dict[str, Any], name: str, default: Any = None) -> Any:
    """inputs.json first, then the environment variable of the same name (the platform exports every setting)."""
    value = inputs.get(name)
    if value is None or value == "":
        value = os.environ.get(name)
    return default if value is None or value == "" else value


def generate_command(data_path: Path, checkpoint: Path, protein_task: str, results_path: Path, decoding: str, topp: str) -> list[str]:
    """run_enzygen2.py `run_generate` with data_stage "finetuning", flag for flag.

    It goes through enzygen2_hooks.py like training does. With no events file set the hooks observe nothing; the runner is used so
    the CPU smoke's preload (ENZYGEN2_PRELOAD) applies to generation as well."""
    cmd = [
        ENZYGEN2_PYTHON, str(ROOT / "enzygen2_hooks.py"), str(ENZYGEN2_DIR / "fairseq_cli" / "generate.py"),
        str(data_path),
        "--task", "geometric_protein_design",
        "--protein-task", protein_task,
        "--dataset-impl-source", "raw",
        "--dataset-impl-target", "coor",
        "--data-stage", "finetuning",
        "--path", str(checkpoint),
        "--batch-size", "1",
        "--results-path", str(results_path),
        "--skip-invalid-size-inputs-valid-test",
        "--valid-subset", "test",
        "--generation",
        "--decoding-strategy", decoding,
    ]  # fmt: skip
    if decoding == "top-p":
        cmd.extend(["--topp-probability", topp])
    return cmd


class Enzygen2Predictor:
    taxonomy: dict[str, Any] | None = None  # upstream's data/ncbi2id.json, read in load(); None skips the taxonomy check

    def load(self, artifact_dir: str | os.PathLike[str]) -> None:
        path = Path(artifact_dir)
        self.checkpoint = path / BEST_FILE
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"{BEST_FILE} is missing from the model directory {path}")
        sidecar = path / SIDECAR
        self.sidecar: dict[str, Any] = json.loads(sidecar.read_text()) if sidecar.is_file() else {}
        for needed in (ENZYGEN2_DIR / "fairseq_cli" / "generate.py", ENZYGEN2_DIR / "data" / "ncbi2id.json"):
            if not needed.is_file():
                raise FileNotFoundError(f"{needed} is not in this image")
        self.taxonomy = data_prep.load_taxonomy_table(ENZYGEN2_DIR / "data" / "ncbi2id.json")

    def predict(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        structure = _setting(inputs, "pdbFile")
        if not structure or not Path(structure).is_file():
            raise FileNotFoundError(f"structure file not found (pdbFile={structure!r}). Please upload a PDB or CIF structure file.")
        structure = str(structure)
        chain = str(_setting(inputs, "chain", "A")).strip()
        pdb_numbers = data_prep.parse_motif(str(_setting(inputs, "motif", "")))
        # The built-in tool made the user type the taxonomy id again. It is also in the model's sidecar, so a blank field uses that.
        ncbi_id = str(_setting(inputs, "ncbiId", "") or self.sidecar.get("ncbiId") or "").strip()
        if not ncbi_id:
            raise data_prep.InputError(
                "Missing required field 'ncbiId'. Please provide an NCBI taxonomy id "
                "(e.g. '83332' for M. tuberculosis, '562' for E. coli)."
            )
        if self.taxonomy is not None:
            data_prep.check_taxonomy([ncbi_id], ncbi_id, self.taxonomy, "ncbiId")
        num_designs = data_prep.whole_number("numDesigns", _setting(inputs, "numDesigns", DEFAULT_NUM_DESIGNS))
        if num_designs < 1:
            raise data_prep.InputError(f"numDesigns must be at least 1, got {num_designs}")
        decoding = str(_setting(inputs, "decodingStrategy", DEFAULT_DECODING))
        if decoding not in DECODING_STRATEGIES:
            raise data_prep.InputError(f"decodingStrategy must be one of {', '.join(DECODING_STRATEGIES)}, got {decoding!r}")
        topp = str(_setting(inputs, "toppProbability", DEFAULT_TOPP))
        try:
            topp_value = float(topp)
        except ValueError:
            raise data_prep.InputError(f"toppProbability must be a number, got {topp!r}") from None
        if decoding == "top-p" and not 0.01 <= topp_value <= 1.0:
            raise data_prep.InputError(f"toppProbability must be between 0.01 and 1.0, got {topp_value}")

        data_prep.check_structure(structure, chain)
        # a motif number that two residues carry (an insertion code, 100 and 100A) would silently mean the later one
        clash = sorted(set(pdb_numbers) & data_prep.ambiguous_residue_numbers(structure, chain))
        if clash:
            raise data_prep.InputError(
                f"Residue number(s) {', '.join(map(str, clash))} occur more than once among the amino-acid residues of chain {chain} "
                "(an insertion code, such as 100 and 100A), and the motif names residues by number alone, so it "
                "cannot say which one is meant. Choose a template without them, or renumber the chain."
            )
        # PDB residue numbers (1-indexed, may have gaps) -> 0-indexed positions among the chain's C-alpha residues
        motif = ",".join(str(i) for i in enzygen2_utils.pdb_residues_to_sequential(structure, chain, pdb_numbers))

        out_dir = _output_dir()
        with tempfile.TemporaryDirectory(prefix="enzygen2-") as tmp:
            work = Path(tmp)
            data_path = work / "input_data.json"
            enzygen2_utils.structure_to_enzygen2_json(structure, "design", motif, ncbi_id, str(data_path), num_designs, chain_id=chain)
            results = work / "generation_output"
            for sub in ("", "pred_pdbs", "tgt_pdbs"):
                (results / sub).mkdir(parents=True, exist_ok=True)
            cmd = generate_command(data_path, self.checkpoint, ncbi_id, results, decoding, topp)
            print(f"Running generate.py with data_stage=finetuning, decoding={decoding}", flush=True)
            env = {**os.environ, "PYTHONPATH": str(ENZYGEN2_DIR), "PYTHONUNBUFFERED": "1"}
            done = subprocess.run(cmd, cwd=ENZYGEN2_DIR, env=env, check=False)
            if done.returncode != 0:
                raise RuntimeError(f"fairseq generate.py failed with exit code {done.returncode}; see the log above")
            rows = enzygen2_utils.generation_rows(str(results))
            if not rows:
                raise RuntimeError("generate.py produced no designs")
            out_dir.mkdir(parents=True, exist_ok=True)
            enzygen2_utils.copy_predicted_pdbs(str(results), str(out_dir))
        missing = [r["design_id"] for r in rows if not (out_dir / f"{r['design_id']}_A.pdb").is_file()]
        if missing:
            raise RuntimeError(f"no backbone PDB was written for {', '.join(missing)}")
        return rows


def _output_dir() -> Path:
    """Where the PDBs go: next to predictions.csv (the platform's /app/out); locally the SDK's run directory."""
    target = os.environ.get("TAMARIND_PREDICTIONS_FILE")
    if target:
        return Path(target).parent
    import tamarind as tm

    return tm.run_dir()


if __name__ == "__main__":
    sys.exit("predictor.py is loaded by the Tamarind SDK (python -m tamarind.finetune predict); see run.sh")
