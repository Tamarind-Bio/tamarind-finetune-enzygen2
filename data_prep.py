"""Input checks for enzygen2-finetune and its predictor. Pure Python (no torch, no SDK): importable in the base Python.

Ported, not redesigned. Sources (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8, get_inputs.py):
- `enzygen2_finetune` (lines 40293-40340): the training JSON must hold the protein task key with `train` and `valid` splits, each an
  object with `seq`, `coor`, `motif`, `protein_id`, `pdb`.
- `_enzygen2_validate_and_download_structure` (lines 40097-40151): a non-empty comma-separated integer motif, a taxonomy id, and a
  chain with at least one C-alpha residue and (built-in: at most 1,024; here 1,022, see MAX_RESIDUES).
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Collection, Iterable, Iterator
from typing import Any

REQUIRED_FIELDS = ("seq", "coor", "motif", "protein_id", "pdb")
# What upstream's finetuning loaders read from EVERY key's train and valid objects (LeiLiLab/EnzyGen2 @ 76957c0f,
# fairseq/data/indexed_dataset.py: IndexedRawTextDataset :147-149, ProteinMotifDataset :318-320, CoordinateDataset :233-235,
# ProteinPDBDataset :411-413, NCBITaxonomyDataset :491-493). The `pdb` list is never read from the file (:399, :404, :406 are comments).
CONSUMED_FIELDS = ("seq", "coor", "motif", "protein_id")
SPLITS = ("train", "valid")
# fairseq adds a start and an end token to the sequence, and the task's position limit is 1,024 (max_source_positions and max_target_positions,
# geometric_protein_design.py:140-145), so a chain of 1,023 or 1,024 residues is dropped as too long by generate.py's
# --skip-invalid-size-inputs-valid-test and the run dies in fairseq's batch iterator (measured on the pinned upstream: 1,022 residues
# designs, 1,023 fails). The built-in's submit check said 1,024 (get_inputs.py:40143) and so reached the same failure.
MAX_RESIDUES = 1022
# When `proteinTask` is one of these four, upstream reads every taxonomy key that is not in data/ncbi2id.json as the id on the right
# (fairseq/data/indexed_dataset.py:502-511, finetuning stage: the test is on the task name, not on the key). Any other key that is missing
# from the table is a bare KeyError at :511.
TAXONOMY_FALLBACKS = {"61444": "818", "18421": "562", "20245": "99287", "Thiopurine_S_methyltransferas": "9606"}


class InputError(ValueError):
    """The user's file or settings cannot be used. The message is shown to them."""


def load_training_data(
    path: str | os.PathLike[str], protein_task: str, taxonomy: Collection[str] | None = None
) -> dict[str, Any]:
    """Read and check the training JSON the way the built-in tool does at submit. Returns the parsed document.

    `taxonomy` is the keys of upstream's data/ncbi2id.json (`load_taxonomy_table`); when given, every key that has rows is checked against it."""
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
    # The trainer reads every key of the file, not only `proteinTask`, so a malformed block under any other key would stop it
    # mid-run with a bare KeyError or TypeError. (The selected key was checked above, with the built-in's five fields.)
    for key, split, block in consumed_splits(data):
        missing = [k for k in CONSUMED_FIELDS if k not in block]
        if missing:
            raise InputError(
                f"The '{split}' split of taxonomy entry '{key}' is missing required field(s): {', '.join(repr(k) for k in missing)}.\n"
                "Training reads every entry in the file, so each entry's train and valid objects need seq, coor, motif and protein_id."
            )
        check_aligned(key, split, block)
    # fairseq stops on an empty subset with "The dataset is empty" once the data have loaded (measured on the pinned upstream for an empty
    # train, an empty valid set, and a set whose every protein is over the position limit: it skips those with a warning), and without
    # a validation loss there is no checkpoint_best.pt to register. Counted over every key, as the trainer concatenates them.
    counts = protein_counts(data)
    for split in SPLITS:
        total, too_long = counts[split]
        if total == 0:
            raise InputError(
                f"The training file has no proteins in any '{split}' split. Training needs at least one protein in the 'train' split "
                "and one in the 'valid' split (the validation loss picks the checkpoint)."
            )
        if too_long == total:
            raise InputError(
                f"Every protein in the '{split}' split of the training file has more than {MAX_RESIDUES} residues. fairseq skips a protein "
                "whose length plus its start and end tokens passes 1,024 positions, so that subset would be empty."
            )
    if taxonomy is not None:
        check_taxonomy(
            (key for key, _split, block in consumed_splits(data) if block["protein_id"]), protein_task, taxonomy, "The training file key"
        )
    return data


def protein_counts(data: dict[str, Any]) -> dict[str, tuple[int, int]]:
    """`{split: (proteins, proteins over MAX_RESIDUES)}` over every key. Needs lists of strings, as `check_aligned` has checked.

    fairseq drops a protein over the position limit from training AND from validation with only a log warning ("1 samples have invalid
    sizes and will be skipped, max_positions=(1024, 1024)", measured: 1,023 residues is dropped, 1,022 is kept), the built-in's command does
    the same, so a few long proteins are not refused here; train.py says how many are skipped."""
    counts = {split: (0, 0) for split in SPLITS}
    for _key, split, block in consumed_splits(data):
        total, too_long = counts[split]
        counts[split] = (total + len(block["seq"]), too_long + sum(1 for seq in block["seq"] if len(seq.strip()) > MAX_RESIDUES))
    return counts


def load_taxonomy_table(path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Upstream's taxonomy table (NCBI id -> embedding index), or None when the file is not there (the image bakes it; a local run may not)."""
    try:
        with open(path) as handle:
            table = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    return table if isinstance(table, dict) else None


def check_taxonomy(keys: Iterable[str], protein_task: str, taxonomy: Collection[str], label: str) -> None:
    """Every taxonomy key upstream will look up must be in its table, unless `protein_task` is one of the four it special-cases.

    Upstream's NCBITaxonomyDataset does `self.ncbi2id[key]` for the key of each protein row (indexed_dataset.py:493-511), so a key absent
    from data/ncbi2id.json stops dataset construction with a KeyError, after the model and the data have loaded. Keys with no rows are
    never looked up. The built-in tool did not check (get_inputs.py:40293-40340)."""
    fallback = TAXONOMY_FALLBACKS.get(protein_task)
    for key in dict.fromkeys(keys):
        if key in taxonomy:
            continue
        if fallback is not None and fallback in taxonomy:
            continue
        raise InputError(
            f"{label} '{key}' is not in EnzyGen2's taxonomy table (data/ncbi2id.json), so the run would stop with a KeyError.\n"
            "Use the NCBI taxonomy id of a species in that table, for example 562 for E. coli or 9606 for human."
        )


def check_aligned(key: str, split: str, block: dict[str, Any]) -> None:
    """The fields the trainer reads are lists of strings with one entry per protein, the same number in each.

    Upstream's loaders `lines.extend(data[key][split][field])` and `.strip()` each entry (fairseq/data/indexed_dataset.py: seq :149 and :156,
    coor :235 and :242, motif :320 and :328, protein_id :413 and :420; the taxonomy labels take `len(protein_id)` per key, :493). A null or
    a number therefore stops the run while it reads, and a string is read as one entry per character. The datasets are then paired by
    position, with the length taken from `seq` (ncbi_protein_finetune_dataset.py:292-312): a field with fewer entries than `seq` is an
    IndexError when an example is fetched, `coor` with more is one at read (:249), and an extra entry in any field shifts every protein after
    it in the next key's block, so ids, taxonomy labels and motifs sit on the wrong sequence. The built-in tool checked only that the fields exist."""
    where = f"The '{split}' split of taxonomy entry '{key}'"
    lengths = {}
    for field in CONSUMED_FIELDS:
        value = block[field]
        if not isinstance(value, list):
            raise InputError(f"{where} must hold '{field}' as a list with one entry per protein, got {type(value).__name__}.")
        wrong = next((i for i, item in enumerate(value) if not isinstance(item, str)), None)
        if wrong is not None:
            raise InputError(f"{where} must hold '{field}' as a list of strings, but entry {wrong} is a {type(value[wrong]).__name__}.")
        lengths[field] = len(value)
    if len(set(lengths.values())) != 1:
        counts = ", ".join(f"{field} {count}" for field, count in lengths.items())
        raise InputError(
            f"{where} must have the same number of entries in seq, coor, motif and protein_id (one per protein), got {counts}."
        )
    for index, (seq, coor, motif, protein_id) in enumerate(zip(block["seq"], block["coor"], block["motif"], block["protein_id"])):
        problem = bad_coordinates(seq, coor)
        if problem:
            raise InputError(f"{where}: the coordinates of protein {protein_id!r} (entry {index}) {problem}.")
        problem = bad_motif(seq, motif)
        if problem:
            raise InputError(f"{where}: the motif of protein {protein_id!r} (entry {index}) {problem}.")


def bad_coordinates(seq: str, coor: str) -> str | None:
    """Why a `coor` string cannot go with its `seq`, or None. Three finite numbers per residue, comma-separated.

    CoordinateDataset splits the stripped string on commas and reads x, y, z for each triple (indexed_dataset.py:242-247): a count that is
    not a multiple of 3 is an IndexError, text is a ValueError, and a count that differs from the number of residues (one token per character
    of the stripped sequence, esm_modules.py:950-961) is a tensor size mismatch against the motif mask (:249-250). All of them stop training
    at start. `nan` and `inf` parse, and a nan coordinate went through to a run with a different loss (measured), so they are refused too."""
    values = coor.strip().split(",")
    residues = len(seq.strip())
    if len(values) != 3 * residues:
        return f"has {len(values)} comma-separated values for a sequence of {residues} residues (it needs 3 per residue)"
    for value in values:
        try:
            finite = math.isfinite(float(value))
        except ValueError:
            finite = False
        if not finite:
            return f"contain {value!r}, which is not a finite number"
    return None


def consumed_splits(data: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """`(key, split, block)` for each train or valid object the trainer reads, over EVERY key in the file.

    Upstream loops over all keys and takes a split only where `split in data[key]` (a key without it is skipped, not an error), so this
    does the same, and refuses what makes that loop raise: a value `in` cannot test, or a split that is not an object."""
    for key, entry in data.items():
        for split in SPLITS:
            try:
                present = split in entry
            except TypeError:
                raise InputError(
                    f"The taxonomy entry '{key}' must be an object holding 'train' and 'valid' objects, got {type(entry).__name__}."
                ) from None
            if not present:
                continue
            if not isinstance(entry, dict) or not isinstance(entry[split], dict):
                raise InputError(
                    f"The '{split}' split of taxonomy entry '{key}' must be an object with seq, coor, motif, protein_id and pdb fields."
                )
            yield key, split, entry[split]


def dataset_rows(data: dict[str, Any], split: str) -> list[str]:
    """One row per training or validation protein, over EVERY key in the file (the trainer uses all of them): `<key>:<protein_id>`."""
    return [f"{key}:{pid}" for key, name, block in consumed_splits(data) if name == split for pid in block.get("protein_id", [])]


def ambiguous_residue_numbers(path: str | os.PathLike[str], chain: str) -> set[int]:
    """Residue numbers that more than one residue of the design carries: `100` and `100A` (an insertion code).

    The motif names residues by number alone and `enzygen2_utils.pdb_residues_to_sequential` keeps one position per number, the LAST in
    file order (`pdb_to_idx[residue.get_id()[1]] = idx`, run_scripts/enzygen2_utils.py:110 at the pin, as vendored). Measured: with residues
    99, 100, 100A, 101 the sequence holds all four, a motif of 100 keeps position 3 (the residue 100A) instead of 2, silently. The residues are
    the ones the design reads: amino-acid residues with a C-alpha atom, chain `chain` of the first model."""
    from Bio.PDB import MMCIFParser, PDBParser

    import enzygen2_utils

    parser = MMCIFParser(QUIET=True) if str(path).endswith(".cif") else PDBParser(QUIET=True)
    structure = parser.get_structure("check", str(path))
    seen: set[int] = set()
    repeated: set[int] = set()
    for ch in next(iter(structure), []):
        if ch.id != chain:
            continue
        for residue in ch:
            if residue.has_id("CA") and residue.get_resname() in enzygen2_utils.THREE2ONE:
                number = residue.get_id()[1]
                (repeated if number in seen else seen).add(number)
    return repeated


def whole_number(name: str, value: Any, minimum: int | None = None, maximum: int | None = None) -> int:
    """`value` as an int, within `minimum` and `maximum` when given. A number with a fractional part (1.9, "2.5"), a non-finite one
    (nan, inf), a boolean or text that is not a number is refused: `int(float(value))` truncated 1.9 to 1 and the run went on with fewer
    designs than asked. 2, 2.0, "2" and "2.0" all read as 2.

    The built-in's `int(os.environ[...])` (run_enzygen2.py:72, :164) raised ValueError on any decimal text; whole numbers written with a
    point, which a number field may send, are still read here.

    The bounds are the ones config.json advertises (a test keeps them equal), enforced for a value that arrives by another road than the
    form. fairseq reads `--max-update 0` and `--max-epoch 0` as "no limit" and a negative one as "stop at once" (measured), and the
    stride for the metric series is sized from these numbers."""
    refusal = InputError(f"{name} must be a whole number, got {value!r}")
    number = _read_whole(value, refusal)
    if minimum is not None and number < minimum or maximum is not None and number > maximum:
        if maximum is None:
            raise InputError(f"{name} must be at least {minimum}, got {value!r}")
        raise InputError(f"{name} must be between {minimum} and {maximum}, got {value!r}")
    return number


def _read_whole(value: Any, refusal: InputError) -> int:
    if isinstance(value, bool):
        raise refusal
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)  # exact for any length of digits
        except ValueError:
            pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise refusal from None
    if not math.isfinite(number) or number != int(number):
        raise refusal
    return int(number)


def bad_motif(seq: str, motif: str) -> str | None:
    """Why a `motif` string cannot go with its `seq`, or None. At least one position, each a whole number from 0 to len(seq) - 1.

    ProteinMotifDataset strips the string, splits it on commas and does `int(index) + 1` for each one, then sets `mask[index]` on a vector of
    len(seq) + 2 (indexed_dataset.py:326-345). Measured on the pinned upstream: text or an empty token ("3,5,") is a ValueError, a position
    past the end an IndexError, a negative position wraps round to the other end of the sequence (a different residue, silently), a position
    equal to len(seq) lands on the end token, and an empty motif (nothing to centre the coordinates on) gives a nan coordinate loss."""
    residues = len(seq.strip())
    text = motif.strip()
    if not text:
        return "is empty (it needs at least one position to centre the coordinates on)"
    for token in text.split(","):
        try:
            position = int(token)
        except ValueError:
            return f"has {token!r}, which is not a whole number"
        if not 0 <= position < residues:
            return f"has position {position}, outside the {residues} residues of its sequence (positions count from 0)"
    return None


def non_negative_number(name: str, value: Any) -> float:
    """`value` as a finite float of 0 or more. A negative, nan, inf, a boolean or text is refused at the start.

    fairseq's own Adam does not check the rate (fairseq/optim/adam.py:110), so a negative peak learning rate does not stop the run: the
    inverse-square-root schedule keeps its sign (inverse_square_root_schedule.py:63-83), the rate turns negative after the 4,000 warmup
    updates and the model is trained uphill. A run of 1 update with -0.001 completed with the same numbers as 5e-5 (measured)."""
    refusal = InputError(f"{name} must be a number of 0 or more, got {value!r}")
    if isinstance(value, bool):
        raise refusal
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise refusal from None
    if not (math.isfinite(number) and number >= 0.0):
        raise refusal
    return number


def parse_motif(motif: str) -> list[int]:
    """The motif as PDB residue numbers. Comma-separated integers only (a range such as 14-18 is refused, as at submit)."""
    if not motif or not str(motif).strip():
        raise InputError("Missing required field 'motif'. Please select functionally important residue positions.")
    refusal = InputError(
        f"Invalid motif format: '{motif}'\n"
        "Motif must be comma-separated residue numbers.\n"
        "Examples: '6,8,14,15,16,17,18,23' or '30,31,32,33'"
    )
    try:
        numbers = [int(frag.strip()) for frag in str(motif).split(",") if frag.strip()]
    except ValueError:
        raise refusal from None
    if not numbers:  # only separators (",", ", ,"): the built-in's int("") refused these at submit (get_inputs.py:40112-40114)
        raise refusal
    return numbers


def check_structure(path: str | os.PathLike[str], chain: str) -> int:
    """The chain must exist with at least one C-alpha residue and at most MAX_RESIDUES (1,022). Returns the residue count.

    The count is the number of residues the design reads: the amino-acid C-alpha residues of the chain in the FIRST model
    (`enzygen2_utils.extract_ca_from_structure`, which also builds the sequence and coordinates). The built-in's submit check counted every
    model and every residue with a C-alpha atom (get_inputs.py:40136-40137), so it refused a 100-residue NMR ensemble of 20 models as 2,000
    residues, and counted a calcium ion in the chain (also an atom named CA) as a residue."""
    from Bio.PDB import MMCIFParser, PDBParser

    import enzygen2_utils

    parser = MMCIFParser(QUIET=True) if str(path).endswith(".cif") else PDBParser(QUIET=True)
    try:
        structure = parser.get_structure("check", str(path))
    except Exception as exc:
        raise InputError(f"Failed to parse the uploaded structure file: {exc}") from exc
    try:
        count = len(enzygen2_utils.extract_ca_from_structure(structure, chain)[0])
    except KeyError:  # a file with no model at all
        count = 0
    if count == 0:
        raise InputError(
            f"No amino acid residues with C-alpha atoms found in chain {chain} of the uploaded structure.\n"
            f"Please ensure the file contains chain {chain} with standard amino acid residues."
        )
    if count > MAX_RESIDUES:
        raise InputError(
            f"Protein has {count} residues in chain {chain}, which exceeds the maximum of {MAX_RESIDUES}.\n"
            "EnzyGen2 reads at most 1,024 positions per protein including a start and an end token, so a template can have at most "
            f"{MAX_RESIDUES} residues (trained primarily on 200-600 residue proteins)."
        )
    return count
