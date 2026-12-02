"""Input checks for enzygen2-finetune and its predictor. Pure Python (no torch, no SDK): importable in the base Python.

Ported, not redesigned. Sources (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, get_inputs.py):
- `enzygen2_finetune` (lines 40293-40340): the training JSON must hold the protein task key with `train` and `valid` splits, each an
  object with `seq`, `coor`, `motif`, `protein_id`, `pdb`.
- `_enzygen2_validate_and_download_structure` (lines 40097-40151): a non-empty comma-separated integer motif, a taxonomy id, and a
  chain with at least one C-alpha residue and at most 1,024.
"""

from __future__ import annotations

import json
import os
from typing import Any

REQUIRED_FIELDS = ("seq", "coor", "motif", "protein_id", "pdb")
MAX_RESIDUES = 1024


class InputError(ValueError):
    """The user's file or settings cannot be used. The message is shown to them."""


def load_training_data(path: str | os.PathLike[str], protein_task: str) -> dict[str, Any]:
    """Read and check the training JSON the way the built-in tool does at submit. Returns the parsed document."""
    if not protein_task or not str(protein_task).strip():
        raise InputError(
            "Missing required field 'proteinTask'. Please specify the key in your JSON file that identifies the enzyme family."
        )
    try:
        with open(path) as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, FileNotFoundError) as exc:
        raise InputError(f"Invalid or missing JSON file: {exc}") from exc
    if not isinstance(data, dict):
        raise InputError("The training JSON must be an object keyed by NCBI taxonomy id.")
    if protein_task not in data:
        raise InputError(f"Protein task '{protein_task}' not found in JSON file.\nAvailable keys: {list(data.keys())[:10]}")
    task_data = data[protein_task]
    for split in ("train", "valid"):
        if not isinstance(task_data, dict) or split not in task_data:
            raise InputError(
                f"No '{split}' split found for protein task '{protein_task}'.\n"
                "The JSON file must contain train and valid splits for finetuning."
            )
    for split in ("train", "valid"):
        if not isinstance(task_data[split], dict):
            raise InputError(
                f"The '{split}' split for protein task '{protein_task}' must be an object with "
                "seq, coor, motif, protein_id and pdb fields."
            )
        missing = [k for k in REQUIRED_FIELDS if k not in task_data[split]]
        if missing:
            raise InputError(
                f"The '{split}' split for protein task '{protein_task}' is missing required "
                f"field(s): {', '.join(repr(k) for k in missing)}."
            )
    return data


def dataset_rows(data: dict[str, Any], split: str) -> list[str]:
    """One row per training or validation protein, over EVERY key in the file (the trainer uses all of them): `<key>:<protein_id>`."""
    rows: list[str] = []
    for key, entry in data.items():
        if isinstance(entry, dict) and isinstance(entry.get(split), dict):
            rows.extend(f"{key}:{pid}" for pid in entry[split].get("protein_id", []))
    return rows


def parse_motif(motif: str) -> list[int]:
    """The motif as PDB residue numbers. Comma-separated integers only (a range such as 14-18 is refused, as at submit)."""
    if not motif or not str(motif).strip():
        raise InputError("Missing required field 'motif'. Please select functionally important residue positions.")
    try:
        return [int(frag.strip()) for frag in str(motif).split(",") if frag.strip()]
    except ValueError:
        raise InputError(
            f"Invalid motif format: '{motif}'\n"
            "Motif must be comma-separated residue numbers.\n"
            "Examples: '6,8,14,15,16,17,18,23' or '30,31,32,33'"
        ) from None


def check_structure(path: str | os.PathLike[str], chain: str) -> int:
    """The chain must exist with at least one C-alpha residue and at most 1,024. Returns the residue count."""
    from Bio.PDB import MMCIFParser, PDBParser

    parser = MMCIFParser(QUIET=True) if str(path).endswith(".cif") else PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("check", str(path))
    except Exception as exc:
        raise InputError(f"Failed to parse the uploaded structure file: {exc}") from exc
    count = sum(1 for model in structure for ch in model if ch.id == chain for res in ch if res.has_id("CA"))
    if count == 0:
        raise InputError(
            f"No amino acid residues with C-alpha atoms found in chain {chain} of the uploaded structure.\n"
            f"Please ensure the file contains chain {chain} with standard amino acid residues."
        )
    if count > MAX_RESIDUES:
        raise InputError(
            f"Protein has {count} residues in chain {chain}, which exceeds the maximum of {MAX_RESIDUES}.\n"
            "EnzyGen2 supports proteins up to 1024 residues (trained primarily on 200-600 residue proteins)."
        )
    return count
