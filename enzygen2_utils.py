# Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/enzygen2_utils.py (Tamarind code).
# Changes: `collect_generation_outputs` is split so the rows can be returned (`generation_rows`) without writing results.csv or
# importing pandas; the row arithmetic is unchanged. Everything else is as published.
"""Shared utilities for EnzyGen2 tools."""
import glob
import json
import os
import shutil

from Bio.PDB import MMCIFParser, PDBParser

THREE2ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def extract_ca_from_structure(structure, chain_id="A"):
    """Extract amino acid sequence and C-alpha coordinates from a BioPython structure.

    Returns:
        tuple: (sequence_string, flat_list_of_coordinates)
               coordinates are [x1,y1,z1,x2,y2,z2,...] floats
    """
    sequence = ""
    ca_coords = []
    model = structure[0]
    for chain in model:
        if chain.id != chain_id:
            continue
        for residue in chain:
            if residue.has_id("CA") and residue.get_resname() in THREE2ONE:
                sequence += THREE2ONE[residue.get_resname()]
                ca = residue["CA"].get_coord()
                ca_coords.extend([ca[0].item(), ca[1].item(), ca[2].item()])
    return sequence, ca_coords


def parse_structure_file(file_path, chain_id="A"):
    """Parse PDB or CIF file, return (sequence, ca_coordinates).

    Raises:
        AssertionError: if sequence length doesn't match coordinate count
        ValueError: if no residues found in the specified chain
    """
    if file_path.endswith(".cif"):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", file_path)
    seq, coords = extract_ca_from_structure(structure, chain_id)
    if not seq:
        raise ValueError(
            f"No amino acid residues with C-alpha atoms found in chain {chain_id}. "
            f"Check that the structure file contains chain {chain_id}."
        )
    assert len(seq) == len(coords) // 3, (
        f"Sequence length {len(seq)} != coordinate count {len(coords) // 3}"
    )
    return seq, coords


def expand_motif(motif_str):
    """Expand motif ranges like '6,8,14-18' to '6,8,14,15,16,17,18'.

    Args:
        motif_str: comma-separated residue indices with optional ranges

    Returns:
        comma-separated string of individual indices
    """
    indices = []
    for frag in motif_str.split(","):
        parts = frag.strip().split("-")
        if len(parts) == 1:
            indices.append(int(parts[0]))
        else:
            indices.extend(range(int(parts[0]), int(parts[1]) + 1))
    return ",".join(str(i) for i in indices)


def pdb_residues_to_sequential(file_path, chain_id, pdb_residue_numbers):
    """Convert PDB residue numbers to 0-indexed sequential positions.

    The selectResidues UI gives PDB residue numbers (1-indexed, may have gaps).
    EnzyGen2 needs 0-indexed sequential positions in the extracted CA residue list.

    Args:
        file_path: path to PDB/CIF file
        chain_id: chain to use
        pdb_residue_numbers: list of ints (PDB residue numbers)

    Returns:
        list of ints (0-indexed sequential positions)
    """
    if file_path.endswith(".cif"):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", file_path)

    # Build ordered mapping: PDB residue number → 0-indexed position
    pdb_to_idx = {}
    idx = 0
    model = structure[0]
    for chain in model:
        if chain.id != chain_id:
            continue
        for residue in chain:
            if residue.has_id("CA") and residue.get_resname() in THREE2ONE:
                pdb_to_idx[residue.get_id()[1]] = idx
                idx += 1

    sequential = []
    for res_num in pdb_residue_numbers:
        if res_num not in pdb_to_idx:
            raise ValueError(
                f"Residue {res_num} not found in chain {chain_id}. "
                f"Available PDB residue numbers: {sorted(pdb_to_idx.keys())[:20]}..."
            )
        sequential.append(pdb_to_idx[res_num])
    return sequential


def structure_to_enzygen2_json(file_path, protein_id, motif_str, ncbi_tag,
                                output_path, num_designs=1, chain_id="A"):
    """Convert PDB/CIF file to EnzyGen2 JSON format.

    The JSON format expected by EnzyGen2's fairseq data loaders:
    {ncbi_tag: {"test": {"seq": [...], "coor": [...], "motif": [...],
                          "protein_id": [...], "pdb": [...]}}}

    For multiple designs, entries are replicated so stochastic decoding
    (top-p/top-k) produces different results each time.
    """
    seq, coords = parse_structure_file(file_path, chain_id)
    motif_expanded = expand_motif(motif_str)
    coord_str = ",".join(str(c) for c in coords)

    data = {
        ncbi_tag: {
            "test": {
                "seq": [seq] * num_designs,
                "coor": [coord_str] * num_designs,
                "motif": [motif_expanded] * num_designs,
                "protein_id": [f"design_{i+1}_A" for i in range(num_designs)],
                "pdb": [1] * num_designs,
            }
        }
    }

    with open(output_path, "w") as f:
        json.dump(data, f)


def generation_rows(results_path):
    """Parse EnzyGen2 generation outputs into the rows of results.csv.

    Reads protein.txt, src.seq.txt, log_likelihood.txt from results_path.
    """
    proteins_file = os.path.join(results_path, "protein.txt")
    sources_file = os.path.join(results_path, "src.seq.txt")
    log_ll_file = os.path.join(results_path, "log_likelihood.txt")

    proteins = open(proteins_file).read().strip().split("\n")
    sources = open(sources_file).read().strip().split("\n")
    log_lls = open(log_ll_file).read().strip().split("\n")

    rows = []
    for i, (prot, src, ll_line) in enumerate(zip(proteins, sources, log_lls)):
        # EnzyGen2 outputs per-position softmax probabilities (not log-likelihoods
        # despite the filename). Motif positions have 0.0 (preserved, not sampled).
        # Average only over designed (non-zero) positions for a meaningful score.
        prob_values = [float(x) for x in ll_line.strip().split()]
        designed_probs = [p for p in prob_values if p > 0.0]
        mean_score = sum(designed_probs) / len(designed_probs) if designed_probs else 0.0
        designed_seq = prot.replace(" ", "")
        source_seq = src.replace(" ", "")
        rows.append({
            "design_id": f"design_{i + 1}",
            "sequence": designed_seq,
            "source_sequence": source_seq,
            "log_likelihood": round(mean_score, 4),
            "sequence_length": len(designed_seq),
        })
    return rows


def copy_predicted_pdbs(results_path, out_dir):
    """Copy the predicted backbone PDB files (pred_pdbs/*.pdb) to the output directory; returns their paths."""
    copied = []
    pred_dir = os.path.join(results_path, "pred_pdbs")
    if os.path.isdir(pred_dir):
        for pdb_file in sorted(glob.glob(os.path.join(pred_dir, "*.pdb"))):
            copied.append(shutil.copy2(pdb_file, out_dir))
    return copied
