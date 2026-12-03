"""Shared helpers. No data file is committed: the training JSON and the structure are generated here."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

AMINO = "ACDEFGHIKLMNPQRSTVWY"
THREE = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}  # fmt: skip
TAXON = "562"  # E. coli: a key of upstream's data/ncbi2id.json


def backbone(length: int, rng: random.Random) -> list[tuple[float, float, float]]:
    """A random walk of C-alpha positions, 3.8 angstrom apart: a stand-in for a protein backbone."""
    x = y = z = 0.0
    points = []
    for _ in range(length):
        theta, phi = rng.uniform(0, math.pi), rng.uniform(0, 2 * math.pi)
        x, y, z = x + 3.8 * math.sin(theta) * math.cos(phi), y + 3.8 * math.sin(theta) * math.sin(phi), z + 3.8 * math.cos(theta)
        points.append((round(x, 3), round(y, 3), round(z, 3)))
    return points


def split_entry(count: int, rng: random.Random, prefix: str, length: int = 24) -> dict[str, list]:
    entry: dict[str, list] = {"seq": [], "coor": [], "motif": [], "protein_id": [], "pdb": []}
    for i in range(count):
        entry["seq"].append("".join(rng.choice(AMINO) for _ in range(length)))
        entry["coor"].append(",".join(str(c) for p in backbone(length, rng) for c in p))
        entry["motif"].append(",".join(str(m) for m in sorted(rng.sample(range(2, length - 2), 3))))
        entry["protein_id"].append(f"{prefix}_{i}")
        entry["pdb"].append(1)
    return entry


def write_training_json(path: Path, train: int = 6, valid: int = 3, task: str = TAXON) -> Path:
    rng = random.Random(11)
    path.write_text(json.dumps({task: {"train": split_entry(train, rng, "tr"), "valid": split_entry(valid, rng, "va")}}))
    return path


def write_structure(path: Path, length: int = 24, chain: str = "A", first_residue: int = 1, models: int = 1, calcium: str = "") -> Path:
    """A CA-only PDB of one chain (residue numbers start at `first_residue`), enough for the structure parser.

    `models` > 1 repeats the chain in that many MODEL records (an NMR ensemble). `calcium` names a chain that gets one calcium ion, a HETATM
    residue whose only atom is also called CA."""
    rng = random.Random(5)
    seq = "".join(rng.choice(AMINO) for _ in range(length))
    atoms = []
    for i, (aa, (x, y, z)) in enumerate(zip(seq, backbone(length, rng))):
        atoms.append(
            f"ATOM  {i + 1:5d}  CA  {THREE[aa]} {chain}{first_residue + i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  "
        )
    if calcium:
        atoms.append(f"HETATM{length + 1:5d}  CA   CA {calcium}{first_residue + length:4d}      10.000  10.000  10.000  1.00  0.00          CA  ")
    lines = []
    for model in range(models):
        lines += ([f"MODEL     {model + 1:4d}"] if models > 1 else []) + atoms + (["ENDMDL"] if models > 1 else [])
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


def write_numbered_structure(path: Path, residues: list[tuple[int, str]], chain: str = "A") -> Path:
    """A CA-only PDB of one chain whose residues carry the given (number, insertion code) pairs, in file order."""
    rng = random.Random(5)
    lines = []
    for i, ((number, icode), (x, y, z)) in enumerate(zip(residues, backbone(len(residues), rng))):
        lines.append(
            f"ATOM  {i + 1:5d}  CA  {THREE[AMINO[i % len(AMINO)]]} {chain}{number:4d}{icode or ' '}   {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  "
        )
    path.write_text("\n".join(lines) + "\nEND\n")
    return path


@pytest.fixture
def training_json(tmp_path) -> Path:
    return write_training_json(tmp_path / "training.json")


@pytest.fixture
def structure(tmp_path) -> Path:
    return write_structure(tmp_path / "pdbFile.pdb")
