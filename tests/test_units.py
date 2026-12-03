"""Unit tests: input checks, the command lines, the hook-event reporter and tailer (with the real SDK writing to a temp run dir)."""

from __future__ import annotations

import json
import sys
import threading
import time
import types
from pathlib import Path

import pytest
from conftest import TAXON, write_numbered_structure, write_structure, write_training_json

import data_prep
import enzygen2_utils
import predictor
import tm_track
import train

# --------------------------------------------------------------------------------------------- training data checks


def test_training_json_is_accepted(training_json):
    data = data_prep.load_training_data(training_json, TAXON)
    assert data_prep.dataset_rows(data, "train")[:2] == [f"{TAXON}:tr_0", f"{TAXON}:tr_1"]
    assert len(data_prep.dataset_rows(data, "valid")) == 3


def test_dataset_rows_cover_every_key_in_the_file(tmp_path):
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data["9606"] = data[TAXON]  # the trainer uses ALL keys of the file, not just proteinTask
    assert len(data_prep.dataset_rows(data, "train")) == 12


@pytest.mark.parametrize(
    "mutate, task, message",
    [
        (lambda d: d, "", "Missing required field 'proteinTask'"),
        (lambda d: d, "999", "Protein task '999' not found in JSON file"),
        (lambda d: d[TAXON].pop("valid"), TAXON, "No 'valid' split found"),
        (lambda d: d[TAXON].pop("train"), TAXON, "No 'train' split found"),
        (lambda d: d[TAXON].__setitem__("train", [1]), TAXON, "must be an object"),
        (lambda d: d[TAXON]["valid"].pop("motif"), TAXON, "missing required field.*'motif'"),
        # the trainer reads EVERY key of the file, so a malformed block under a key that is not proteinTask also stops it mid-run
        (lambda d: d.__setitem__("9606", {"train": {k: [] for k in ("seq", "coor", "protein_id")}}), TAXON,
         "'train' split of taxonomy entry '9606' is missing required field.*'motif'"),
        (lambda d: d.__setitem__("9606", {"valid": {k: [] for k in ("seq", "coor", "motif")}}), TAXON,
         "'valid' split of taxonomy entry '9606' is missing required field.*'protein_id'"),
        (lambda d: d.__setitem__("9606", {"valid": [1]}), TAXON, "'valid' split of taxonomy entry '9606' must be an object"),
        (lambda d: d.__setitem__("9606", "train data"), TAXON, "'train' split of taxonomy entry '9606' must be an object"),
        (lambda d: d.__setitem__("9606", 5), TAXON, "taxonomy entry '9606' must be an object.*got int"),
        (lambda d: d.__setitem__("9606", None), TAXON, "taxonomy entry '9606' must be an object.*got NoneType"),
        # the loaders extend a list with each field and pair the datasets by position: a field that is not a list of strings, or that has
        # a different number of entries from `seq`, stops training or puts ids, labels and motifs on the wrong protein
        (lambda d: d[TAXON]["train"].__setitem__("protein_id", None), TAXON, "'train' split of taxonomy entry '562' must hold 'protein_id' as a list.*got NoneType"),
        (lambda d: d[TAXON]["valid"].__setitem__("protein_id", "va_0"), TAXON, "'valid' split of taxonomy entry '562' must hold 'protein_id' as a list.*got str"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(0, 5), TAXON, "'motif' as a list of strings, but entry 0 is a int"),
        (lambda d: d[TAXON]["valid"]["coor"].pop(), TAXON, "same number of entries in seq, coor, motif and protein_id.*seq 3, coor 2, motif 3, protein_id 3"),
        (lambda d: d[TAXON]["train"]["protein_id"].append("extra"), TAXON, "same number of entries.*seq 6, coor 6, motif 6, protein_id 7"),
        (lambda d: d[TAXON]["train"]["motif"].pop(), TAXON, "same number of entries.*seq 6, coor 6, motif 5, protein_id 6"),
        (lambda d: d.__setitem__("9606", {"train": {**d[TAXON]["train"], "seq": d[TAXON]["train"]["seq"][:-1]}}), TAXON,
         "'train' split of taxonomy entry '9606' must have the same number of entries.*seq 5, coor 6"),
        # a coordinate string is three finite numbers per residue of its own sequence (24 residues here)
        (lambda d: d[TAXON]["train"]["coor"].__setitem__(0, d[TAXON]["train"]["coor"][0] + ",1.0"), TAXON,
         "coordinates of protein 'tr_0' \\(entry 0\\) has 73 comma-separated values for a sequence of 24 residues"),
        (lambda d: d[TAXON]["train"]["coor"].__setitem__(0, d[TAXON]["train"]["coor"][0] + ","), TAXON, "has 73 comma-separated values"),
        (lambda d: d[TAXON]["valid"]["coor"].__setitem__(1, ",".join(d[TAXON]["valid"]["coor"][1].split(",")[:-3])), TAXON,
         "'valid' split of taxonomy entry '562': the coordinates of protein 'va_1' \\(entry 1\\) has 69 comma-separated values"),
        (lambda d: d[TAXON]["train"]["seq"].__setitem__(2, d[TAXON]["train"]["seq"][2] + "A"), TAXON,
         "coordinates of protein 'tr_2' \\(entry 2\\) has 72 comma-separated values for a sequence of 25 residues"),
        (lambda d: d[TAXON]["train"]["coor"].__setitem__(1, "abc," + d[TAXON]["train"]["coor"][1].split(",", 1)[1]), TAXON,
         "protein 'tr_1' \\(entry 1\\) contain 'abc', which is not a finite number"),
        (lambda d: d[TAXON]["train"]["coor"].__setitem__(1, "nan," + d[TAXON]["train"]["coor"][1].split(",", 1)[1]), TAXON,
         "contain 'nan', which is not a finite number"),
        (lambda d: d[TAXON]["train"]["coor"].__setitem__(1, "inf," + d[TAXON]["train"]["coor"][1].split(",", 1)[1]), TAXON,
         "contain 'inf', which is not a finite number"),
        # a motif is whole numbers from 0 to len(seq) - 1, at least one (24 residues here); upstream's int() stops on text and on "3,5,",
        # an index past the end is an IndexError, a negative one wraps round to another residue, an empty motif gives a nan coordinate loss
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(0, "3,x"), TAXON,
         "the motif of protein 'tr_0' \\(entry 0\\) has 'x', which is not a whole number"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(0, "3,5,"), TAXON, "motif of protein 'tr_0' \\(entry 0\\) has '', which is not"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(1, ""), TAXON, "motif of protein 'tr_1' \\(entry 1\\) is empty"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(1, "  "), TAXON, "motif of protein 'tr_1' \\(entry 1\\) is empty"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(0, "3,24"), TAXON, "has position 24, outside the 24 residues of its sequence"),
        (lambda d: d[TAXON]["train"]["motif"].__setitem__(0, "3,-5"), TAXON, "has position -5, outside the 24 residues"),
        (lambda d: d[TAXON]["valid"]["motif"].__setitem__(1, "99"), TAXON,
         "'valid' split of taxonomy entry '562': the motif of protein 'va_1' \\(entry 1\\) has position 99"),
        # an empty subset stops fairseq ("The dataset is empty"), and with no validation loss there is no checkpoint to register
        (lambda d: d[TAXON].__setitem__("train", {k: [] for k in ("seq", "coor", "motif", "protein_id", "pdb")}), TAXON,
         "no proteins in any 'train' split"),
        (lambda d: d[TAXON].__setitem__("valid", {k: [] for k in ("seq", "coor", "motif", "protein_id", "pdb")}), TAXON,
         "no proteins in any 'valid' split"),
    ],
)
def test_training_json_refusals(tmp_path, mutate, task, message):
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    with pytest.raises(data_prep.InputError, match=message):
        data_prep.load_training_data(path, task)


def test_other_keys_the_trainer_skips_are_still_accepted(tmp_path):
    """Upstream takes a key's train or valid object only where `split in data[key]` and never reads the `pdb` list, so a key with one
    split, no `pdb`, no splits at all, or a value that holds neither split trains fine. Refusing them would refuse a valid run."""
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data["9606"] = {"train": {k: v for k, v in data[TAXON]["train"].items() if k != "pdb"}}
    data.update({"empty": {}, "note": "hello", "list": []})
    path.write_text(json.dumps(data))
    loaded = data_prep.load_training_data(path, TAXON)
    assert len(data_prep.dataset_rows(loaded, "train")) == 12 and len(data_prep.dataset_rows(loaded, "valid")) == 3


TABLE = {"562": 0, "9606": 1, "818": 2, "99287": 3}  # a stand-in for upstream's data/ncbi2id.json: the keys are what is checked


def training_file_with_keys(tmp_path, task, extra):
    path = write_training_json(tmp_path / "a.json", task=task)
    data = json.loads(path.read_text())
    empty = {k: [] for k in ("seq", "coor", "motif", "protein_id", "pdb")}
    for key, kind in extra.items():
        data[key] = {"train": empty, "valid": empty} if kind == "empty" else json.loads(json.dumps(data[task]))
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize(
    "task, extra, table, message",
    [
        (TAXON, {}, TABLE, None),
        ("myoglobin", {}, TABLE, "training file key 'myoglobin' is not in EnzyGen2's taxonomy table"),
        (TAXON, {"7777": "rows"}, TABLE, "training file key '7777' is not in EnzyGen2's taxonomy table"),
        # upstream looks a key up only for a protein row, so a key with no rows is never looked up
        (TAXON, {"7777": "empty"}, TABLE, None),
        # for these four tasks upstream reads EVERY key missing from the table as a fixed id (818 for 61444), so none is refused ...
        ("61444", {}, TABLE, None),
        ("61444", {"7777": "rows"}, TABLE, None),
        ("Thiopurine_S_methyltransferas", {}, TABLE, None),
        # ... unless that id is missing too, and the choice is made by the TASK, not by the key
        ("61444", {}, {"562": 0}, "training file key '61444' is not in EnzyGen2's taxonomy table"),
        (TAXON, {"61444": "rows"}, TABLE, "training file key '61444' is not in EnzyGen2's taxonomy table"),
    ],
)
def test_training_taxonomy_keys_are_checked_against_the_upstream_table(tmp_path, task, extra, table, message):
    path = training_file_with_keys(tmp_path, task, extra)
    if message is None:
        assert data_prep.load_training_data(path, task, table)
    else:
        with pytest.raises(data_prep.InputError, match=message):
            data_prep.load_training_data(path, task, table)
    assert data_prep.load_training_data(path, task)  # with no table (not in the image) nothing is checked


def test_the_taxonomy_table_is_read_or_skipped(tmp_path):
    (tmp_path / "t.json").write_text(json.dumps(TABLE))
    (tmp_path / "list.json").write_text("[1]")
    (tmp_path / "bad.json").write_text("{")
    assert data_prep.load_taxonomy_table(tmp_path / "t.json") == TABLE
    assert [data_prep.load_taxonomy_table(tmp_path / n) for n in ("list.json", "bad.json", "absent.json")] == [None] * 3


def test_main_checks_the_training_file_against_the_taxonomy_table_in_the_upstream_directory(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ncbi2id.json").write_text(json.dumps(TABLE))
    hp_file = tmp_path / "hp.json"
    hp_file.write_text("{}")
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.setenv("dataFile", str(write_training_json(tmp_path / "t.json", task="myoglobin")))
    monkeypatch.setenv("proteinTask", "myoglobin")
    monkeypatch.setattr(train, "ENZYGEN2_DIR", tmp_path)
    with pytest.raises(data_prep.InputError, match="training file key 'myoglobin' is not in EnzyGen2's taxonomy table"):
        train.main()


def test_an_empty_split_is_fine_when_another_key_has_proteins(tmp_path):
    """The trainer concatenates every key, so only the total must be above 0 for each subset."""
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data["9606"] = json.loads(json.dumps(data[TAXON]))
    data[TAXON]["train"] = data[TAXON]["valid"] = {k: [] for k in ("seq", "coor", "motif", "protein_id", "pdb")}
    path.write_text(json.dumps(data))
    loaded = data_prep.load_training_data(path, TAXON)
    assert len(data_prep.dataset_rows(loaded, "train")) == 6 and len(data_prep.dataset_rows(loaded, "valid")) == 3


def long_protein(length):
    return {"seq": "A" * length, "coor": ",".join(["0.5"] * (3 * length)), "motif": "1,2"}


def with_long_proteins(tmp_path, train=0, valid=0, length=1023):
    """The standard file with its first `train` / `valid` proteins replaced by ones of `length` residues."""
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    for split, count in (("train", train), ("valid", valid)):
        for i in range(count):
            for field, value in long_protein(length).items():
                data[TAXON][split][field][i] = value
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("length, long_ones", [(1022, 0), (1023, 1), (1024, 1)])
def test_a_protein_over_the_position_limit_is_counted_and_not_refused(tmp_path, length, long_ones):
    """fairseq skips it from training and from validation with only a log warning, as in the built-in tool (measured: 1,022 stays, 1,023
    goes), so the run goes ahead and train.py says how many were skipped."""
    path = with_long_proteins(tmp_path, train=1, valid=1, length=length)
    data = data_prep.load_training_data(path, TAXON)
    assert data_prep.protein_counts(data) == {"train": (6, long_ones), "valid": (3, long_ones)}


@pytest.mark.parametrize("split, kwargs", [("train", {"train": 6}), ("valid", {"valid": 3})])
def test_a_split_whose_every_protein_is_over_the_limit_is_refused(tmp_path, split, kwargs):
    """fairseq: 'The dataset is empty' once the data have loaded (measured for either subset)."""
    path = with_long_proteins(tmp_path, **kwargs)
    with pytest.raises(data_prep.InputError, match=f"Every protein in the '{split}' split of the training file has more than 1022 residues"):
        data_prep.load_training_data(path, TAXON)


def test_main_says_how_many_proteins_fairseq_will_skip(tmp_path, monkeypatch, capsys):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ncbi2id.json").write_text(json.dumps(TABLE))
    hp_file = tmp_path / "hp.json"
    hp_file.write_text("{}")
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.setenv("dataFile", str(with_long_proteins(tmp_path, train=2, valid=1)))
    monkeypatch.setenv("proteinTask", TAXON)
    monkeypatch.setattr(train, "ENZYGEN2_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="pretrained EnzyGen2 checkpoint"):  # the first thing main needs after the data checks
        train.main()
    err = capsys.readouterr().err
    assert "NOTE: 2 of 6 proteins in the 'train' split have more than 1022 residues" in err
    assert "NOTE: 1 of 3 proteins in the 'valid' split have more than 1022 residues" in err


def test_motif_positions_at_both_ends_of_the_sequence_are_accepted(tmp_path):
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data[TAXON]["train"]["motif"][0] = "0,23"
    data[TAXON]["train"]["motif"][1] = " 2 , 5 "
    path.write_text(json.dumps(data))
    assert data_prep.load_training_data(path, TAXON)


def test_whitespace_around_a_sequence_or_coordinates_is_what_upstream_strips(tmp_path):
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data[TAXON]["train"]["seq"][0] = " " + data[TAXON]["train"]["seq"][0] + "\n"
    data[TAXON]["train"]["coor"][0] = "  " + data[TAXON]["train"]["coor"][0] + " "
    data[TAXON]["train"]["coor"][1] = data[TAXON]["train"]["coor"][1].replace(",", " , ", 3)
    path.write_text(json.dumps(data))
    assert data_prep.load_training_data(path, TAXON)


def test_the_pdb_list_is_not_checked_because_upstream_never_reads_it(tmp_path):
    path = write_training_json(tmp_path / "a.json")
    data = json.loads(path.read_text())
    data[TAXON]["train"]["pdb"], data[TAXON]["valid"]["pdb"] = [], "anything"
    path.write_text(json.dumps(data))
    assert len(data_prep.dataset_rows(data_prep.load_training_data(path, TAXON), "train")) == 6


def test_training_json_that_is_not_json(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("{not json")
    with pytest.raises(data_prep.InputError, match="Invalid or missing JSON file"):
        data_prep.load_training_data(path, TAXON)


@pytest.mark.parametrize(
    "value, expected",
    [(2, 2), (2.0, 2), ("2", 2), ("2.0", 2), (" 7.0", 7), ("1e3", 1000), ("12345678901234567890", 12345678901234567890)],
)
def test_whole_numbers_are_read_whatever_way_they_are_written(value, expected):
    assert data_prep.whole_number("numDesigns", value) == expected


@pytest.mark.parametrize("value", [1.9, "1.9", "2.5", 0.5, "x", "", None, True, float("nan"), float("inf"), "inf", "-inf", "nan"])
def test_a_number_that_is_not_whole_is_refused_not_truncated(value):
    with pytest.raises(data_prep.InputError, match="numDesigns must be a whole number"):
        data_prep.whole_number("numDesigns", value)


@pytest.mark.parametrize("motif, expected", [("6,8,14", [6, 8, 14]), (" 6 , 8 ", [6, 8]), ("6,8,", [6, 8])])
def test_motif_is_comma_separated_integers(motif, expected):
    assert data_prep.parse_motif(motif) == expected


@pytest.mark.parametrize("motif", ["", "  ", "6,x", "14-18", "1.5", ",", ", ,", " , , "])
def test_bad_motifs(motif):
    with pytest.raises(data_prep.InputError):
        data_prep.parse_motif(motif)


def test_structure_checks(tmp_path):
    ok = write_structure(tmp_path / "a.pdb", length=24)
    assert data_prep.check_structure(ok, "A") == 24
    with pytest.raises(data_prep.InputError, match="chain B"):
        data_prep.check_structure(ok, "B")
    long = write_structure(tmp_path / "long.pdb", length=1023)
    with pytest.raises(data_prep.InputError, match="exceeds the maximum of 1022"):
        data_prep.check_structure(long, "A")


@pytest.mark.parametrize(
    "kwargs, chain, expected",
    [
        # an NMR ensemble of 3 models of 400 residues is a 400-residue template (the design reads the first model), not 1,200
        ({"length": 400, "models": 3}, "A", 400),
        ({"length": 1022, "models": 2}, "A", 1022),
        # a calcium ion in the chain is a HETATM residue with an atom named CA, but not an amino acid the design reads
        ({"length": 1022, "calcium": "A"}, "A", 1022),
        ({"length": 24, "calcium": "A"}, "A", 24),
        # a chain with only an ion has no residue the design can read
        ({"length": 24, "calcium": "B"}, "B", "No amino acid residues with C-alpha atoms found in chain B"),
        # the cut-off still applies to the first model, and it is 1,022: fairseq adds a start and an end token to the 1,024 positions
        # (measured against the pinned upstream: 1,022 designs, 1,023 and 1,024 crash generate.py)
        ({"length": 1023, "models": 2}, "A", "exceeds the maximum of 1022"),
        ({"length": 1024}, "A", "(?s)exceeds the maximum of 1022.*start and an end token"),
    ],
)
def test_structure_check_counts_the_residues_the_design_reads(tmp_path, kwargs, chain, expected):
    path = write_structure(tmp_path / "a.pdb", **kwargs)
    if isinstance(expected, str):
        with pytest.raises(data_prep.InputError, match=expected):
            data_prep.check_structure(path, chain)
    else:
        assert data_prep.check_structure(path, chain) == expected
        # and that count is the length of the sequence the design is made from
        assert len(enzygen2_utils.parse_structure_file(str(path), chain)[0]) == expected


def test_pdb_numbers_map_to_positions_among_ca_residues(tmp_path):
    structure = write_structure(tmp_path / "a.pdb", length=10, first_residue=100)  # residues 100..109
    assert enzygen2_utils.pdb_residues_to_sequential(str(structure), "A", [100, 104, 109]) == [0, 4, 9]
    with pytest.raises(ValueError, match="Residue 5 not found in chain A"):
        enzygen2_utils.pdb_residues_to_sequential(str(structure), "A", [5])


# --------------------------------------------------------------------------------------------- command lines
# The expected lists are copied from tamarind-utils @ 902329d6f run_scripts/run_enzygen2.py (run_finetune, run_generate).

BUILTIN_FINETUNE_AFTER_DATA = [
    "--finetune-from-model", "{pretrained}", "--save-dir", "{save}", "--task", "geometric_protein_design", "--protein-task", "{task}",
    "--dataset-impl-source", "raw", "--dataset-impl-target", "coor", "--data-stage", "finetuning",
    "--criterion", "geometric_protein_ncbi_loss", "--encoder-factor", "1.0", "--decoder-factor", "1e-2",
    "--arch", "geometric_protein_model_ncbi_esm", "--encoder-embed-dim", "1280", "--pretrained-esm-model", "esm2_t33_650M_UR50D",
    "--egnn-mode", "rm-node", "--decoder-layers", "3", "--knn", "30", "--dropout", "{dropout}", "--optimizer", "adam",
    "--adam-betas", "(0.9,0.98)", "--lr", "{lr}", "--lr-scheduler", "inverse_sqrt", "--stop-min-lr", "1e-10",
    "--warmup-updates", "4000", "--warmup-init-lr", "1e-5", "--clip-norm", "0.0001", "--ddp-backend", "legacy_ddp",
    "--log-format", "simple", "--log-interval", "10", "--max-tokens", "1024", "--update-freq", "1", "--max-update", "{max_update}",
    "--max-epoch", "{epochs}", "--validate-after-updates", "0", "--validate-interval-updates", "0", "--save-interval-updates", "0",
    "--valid-subset", "valid", "--max-sentences-valid", "8", "--validate-interval", "1", "--no-epoch-checkpoints",
    "--no-last-checkpoints", "--keep-interval-updates", "1", "--skip-invalid-size-inputs-valid-test",
]  # fmt: skip


def test_finetune_command_is_the_builtin_runners_flag_for_flag(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "FROM_SCRATCH", False)
    monkeypatch.setattr(train, "ESM_MODEL", "esm2_t33_650M_UR50D")
    monkeypatch.setattr(train, "ENCODER_EMBED_DIM", "1280")
    monkeypatch.setattr(train, "PRETRAINED_CHECKPOINT", Path("/pre/checkpoint_best.pt"))
    hp = {"epochs": 7, "learningRate": 3e-4, "maxUpdate": 1234, "dropout": 0.25}
    cmd = train.finetune_command(Path("/data/training.json"), "9606", Path("/save"), hp)
    expected = [
        a.format(pretrained="/pre/checkpoint_best.pt", save="/save", task="9606", dropout="0.25", lr="0.0003", max_update="1234", epochs="7")
        for a in BUILTIN_FINETUNE_AFTER_DATA
    ]
    assert cmd[3] == "/data/training.json"
    assert cmd[2].endswith("fairseq_cli/finetune.py") and cmd[1].endswith("enzygen2_hooks.py")
    assert cmd[4:] == expected


def test_generate_command_is_the_builtin_runners_flag_for_flag():
    expected = [
        "--task", "geometric_protein_design", "--protein-task", "562", "--dataset-impl-source", "raw", "--dataset-impl-target", "coor",
        "--data-stage", "finetuning", "--path", "/ckpt.pt", "--batch-size", "1", "--results-path", "/res",
        "--skip-invalid-size-inputs-valid-test", "--valid-subset", "test", "--generation", "--decoding-strategy", "top-p",
        "--topp-probability", "0.4",
    ]  # fmt: skip
    cmd = predictor.generate_command(Path("/in.json"), Path("/ckpt.pt"), "562", Path("/res"), "top-p", "0.4")
    assert cmd[3] == "/in.json" and cmd[4:] == expected
    assert "--topp-probability" not in predictor.generate_command(Path("/in.json"), Path("/c"), "562", Path("/r"), "greedy", "0.4")


@pytest.mark.parametrize(
    "file_value, env_value, expected",
    [(None, None, 50), (None, "12", 12), ("7", "12", 7), (7, None, 7), ("", "12", 12), (" 7.0", None, 7)],
)
def test_epochs_come_from_the_file_then_the_environment_then_the_default(monkeypatch, tmp_path, file_value, env_value, expected):
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({} if file_value is None else {"epochs": file_value}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.delenv("epochs", raising=False)
    if env_value is not None:
        monkeypatch.setenv("epochs", env_value)
    assert train.settings()["epochs"] == expected
    assert set(train.settings()) == {"epochs", "learningRate", "maxUpdate", "dropout"}


@pytest.mark.parametrize("name, value", [("epochs", "1.9"), ("epochs", 2.5), ("maxUpdate", "300000.5"), ("maxUpdate", "inf")])
def test_a_fractional_whole_number_hyperparameter_is_refused_not_truncated(monkeypatch, tmp_path, name, value):
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({name: value}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    with pytest.raises(data_prep.InputError, match=f"{name} must be a whole number"):
        train.settings()


@pytest.mark.parametrize("source", ["file", "env"])
@pytest.mark.parametrize("value", [-0.001, "-1e-5", "nan", "inf", "abc", True])
def test_a_negative_or_non_finite_learning_rate_is_refused(monkeypatch, tmp_path, source, value):
    """fairseq's own Adam does not check it and the schedule keeps its sign, so the run would train uphill after the warmup."""
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({"learningRate": value} if source == "file" else {}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.delenv("learningRate", raising=False)
    if source == "env":
        monkeypatch.setenv("learningRate", str(value))
    with pytest.raises(data_prep.InputError, match="learningRate must be a number of 0 or more"):
        train.settings()


@pytest.mark.parametrize("value, expected", [(0, 0.0), ("0", 0.0), (5e-5, 5e-5), ("1e-4", 1e-4), (" 3e-4 ", 3e-4), (None, 5e-5)])
def test_a_learning_rate_of_zero_or_more_is_read(monkeypatch, tmp_path, value, expected):
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({} if value is None else {"learningRate": value}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.delenv("learningRate", raising=False)
    assert train.settings()["learningRate"] == expected


def set_hyperparameter(monkeypatch, tmp_path, name, value, source):
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({name: value} if source == "file" else {}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    for other in ("epochs", "learningRate", "maxUpdate", "dropout"):
        monkeypatch.delenv(other, raising=False)
    if source == "env":
        monkeypatch.setenv(name, str(value))


@pytest.mark.parametrize("source", ["file", "env"])
@pytest.mark.parametrize(
    "name, value, message",
    [
        ("maxUpdate", 0, "maxUpdate must be at least 1"),  # fairseq reads 0 as "no limit" (measured)
        ("maxUpdate", "0", "maxUpdate must be at least 1"),
        ("maxUpdate", -5, "maxUpdate must be at least 1"),  # ... and a negative one as "stop after the first update"
        ("maxUpdate", 1.5, "maxUpdate must be a whole number"),
        ("epochs", 0, "epochs must be between 1 and 200"),  # 0 is "no limit" too
        ("epochs", -2, "epochs must be between 1 and 200"),  # a negative one trains nothing
        ("epochs", 201, "epochs must be between 1 and 200"),
    ],
)
def test_a_whole_number_setting_outside_its_range_is_refused(monkeypatch, tmp_path, source, name, value, message):
    set_hyperparameter(monkeypatch, tmp_path, name, value, source)
    with pytest.raises(data_prep.InputError, match=message):
        train.settings()


def test_every_bound_config_json_advertises_is_enforced_by_settings(monkeypatch, tmp_path):
    """The schema's min and max are what the form and the API check; settings() must hold a value that arrives another way to the same
    ones. Read from the file, so a bound added to config.json without a runtime check fails here."""
    spec = json.loads((Path(__file__).resolve().parent.parent / "config.json").read_text())["finetune"]["hyperparameters"]
    bounded = {name: entry for name, entry in spec.items() if "min" in entry or "max" in entry}
    assert set(bounded) == {"epochs", "learningRate", "maxUpdate"}  # the numeric settings the form gives a range
    for name, entry in bounded.items():
        step = 1 if entry["type"] == "int" else 1e-3
        for source in ("file", "env"):
            for key, outside in (("min", -step), ("max", step)):
                if key in entry:
                    set_hyperparameter(monkeypatch, tmp_path, name, entry[key] + outside, source)
                    with pytest.raises(data_prep.InputError):
                        train.settings()
                    set_hyperparameter(monkeypatch, tmp_path, name, entry[key], source)  # the bound itself is allowed
                    assert train.settings()[name] == entry[key]


def test_the_schema_advertises_the_enforced_learning_rate_bound():
    block = json.loads((Path(__file__).resolve().parent.parent / "config.json").read_text())["finetune"]["hyperparameters"]["learningRate"]
    assert block["min"] == 0


# --------------------------------------------------------------------------------------------- reporter and tailer


@pytest.fixture
def run_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("TAMARIND_RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("TAMARIND_OBJECTIVE", json.dumps({"metric": "val/loss", "mode": "min"}))
    return tmp_path / "run"


def metrics_lines(run_dir: Path) -> list[dict]:
    path = run_dir / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def inner(step, loss=1.0):
    return {"kind": "log", "tag": "train_inner", "step": step,
            "stats": {"loss": loss, "sequence loss": 2.0, "coordinate loss": 3.0, "sample size": 99, "lr": 1e-5, "gnorm": 0.5, "wall": 7}}  # fmt: skip


def test_trainer_stats_become_sanitised_series_on_one_step_axis(run_dir):
    reporter = train.Reporter(events_file=run_dir / "e.jsonl", sidecar={})
    reporter.handle(inner(10))
    reporter.handle({"kind": "print", "tag": "train", "step": 20, "stats": {"loss": 0.9, "sequence loss": 1.8, "coordinate loss": 2.7}})
    reporter.handle({"kind": "print", "tag": "valid", "step": 20,
                     "stats": {"loss": 0.8, "sequence loss": 1.6, "coordinate loss": 2.4, "best_loss": 0.8, "num_updates": 20}})  # fmt: skip
    lines = metrics_lines(run_dir)
    by_step = {}
    for line in lines:
        by_step.setdefault(line["step"], {}).update(line)
    assert set(by_step[10]) >= {"train/loss", "train/sequence_loss", "train/coordinate_loss", "train/lr", "train/gnorm"}
    assert "train/sample_size" not in by_step[10] and "train/wall" not in by_step[10]
    assert by_step[20]["val/loss"] == 0.8 and by_step[20]["val/sequence_loss"] == 1.6 and by_step[20]["val/best_loss"] == 0.8
    assert by_step[20]["train/loss"] == 0.9 and by_step[20]["epoch"] == 1
    assert all(" " not in k for line in lines for k in line)


def test_the_reporter_keeps_the_inner_lines_its_stride_picks(run_dir):
    reporter = train.Reporter(events_file=run_dir / "e.jsonl", sidecar={}, stride=tm_track.Stride(total_steps=300, max_points=100))
    for i in range(1, 301):
        reporter.handle(inner(i * 10))
    points = [m for m in metrics_lines(run_dir) if "train/loss" in m]
    assert len(points) == 100 and [p["step"] for p in points][:3] == [30, 60, 90]  # every 3rd of the 300
    default = train.Reporter(events_file=run_dir / "e2.jsonl", sidecar={})  # no stride given: every line
    assert all(default.stride(i) for i in range(1, 50))


@pytest.mark.parametrize(
    "max_update, epochs, train_proteins, every",
    [
        (300000, 50, 1000, 1),  # at most 50 passes of 1,000 updates = 50,000 updates = 5,000 lines: all kept
        (300000, 50, 2000, 1),  # 100,000 updates = 10,000 lines: still all
        (300000, 50, 6000, 3),  # bounded by maxUpdate: 30,000 lines
        (2_000_000, 200, 1_000_000, 20),  # the case that went over 20,000 points with the old fixed thinning
        (10_000_000, 200, 10**9, 100),
        (1, 1, 0, 1),
    ],
)
def test_the_series_stride_keeps_every_series_under_the_cap_however_long_the_run_may_go(max_update, epochs, train_proteins, every):
    stride = train.series_stride(max_update, epochs, train_proteins)
    assert stride.every == every
    lines = -(-min(max_update, epochs * max(1, train_proteins)) // train.LOG_INTERVAL)  # the most inner lines the run can print
    kept = sum(1 for i in range(1, lines + 1) if stride(i))
    assert kept <= train.MAX_SERIES_POINTS and kept + epochs <= 20000  # the UI cap, with the epoch-end points added


def test_main_gives_the_reporter_a_stride_from_the_update_bound(tmp_path, monkeypatch, run_dir):
    """6 training proteins x 200 epochs bound the run at 1,200 updates; with a series of 3 points allowed the stride is 40 lines."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "ncbi2id.json").write_text(json.dumps(TABLE))
    hp_file = tmp_path / "hp.json"
    hp_file.write_text(json.dumps({"epochs": 200}))
    monkeypatch.setenv("TAMARIND_HYPERPARAMETERS", str(hp_file))
    monkeypatch.setenv("dataFile", str(write_training_json(tmp_path / "t.json")))
    monkeypatch.setenv("proteinTask", TAXON)
    monkeypatch.setattr(train, "ENZYGEN2_DIR", tmp_path)
    monkeypatch.setattr(train, "FROM_SCRATCH", True)
    monkeypatch.setattr(train, "MAX_SERIES_POINTS", 3)
    seen = {}

    class FakeReporter:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def handle(self, event):
            pass

        def finish(self):
            pass

    monkeypatch.setattr(train, "Reporter", FakeReporter)
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **k: types.SimpleNamespace(returncode=0))
    train.main()
    assert seen["stride"].every == 40  # ceil(1200 updates / 10) = 120 lines, 3 points


def test_a_new_best_checkpoint_is_moved_recorded_and_acknowledged(run_dir, tmp_path):
    events = tmp_path / "e.jsonl"
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    reporter = train.Reporter(events_file=events, sidecar={"ncbiId": "562", "tool": "t"})
    for epoch, (step, loss) in enumerate([(100, 0.9), (200, 0.7)], start=1):
        (save_dir / "checkpoint_best.pt").write_bytes(f"epoch{epoch}".encode())
        reporter.handle({"kind": "print", "tag": "train", "step": step, "stats": {"loss": loss + 0.1}})
        reporter.handle({"kind": "print", "tag": "valid", "step": step, "stats": {"loss": loss}})
        reporter.handle({"kind": "best", "seq": epoch, "epoch": epoch, "updates": step, "val_loss": loss, "path": str(save_dir / "checkpoint_best.pt")})
        assert Path(str(events) + ".ack").read_text() == str(epoch)
        assert not (save_dir / "checkpoint_best.pt").exists()  # moved, not copied
    ckpts = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["step"], c["metrics"]["val/loss"]) for c in ckpts] == [(100, 0.9), (200, 0.7)]
    assert all(set(c["metrics"]) == {"val/loss"} for c in ckpts)  # no stale train stats: fairseq prints them after saving
    directory = Path(ckpts[-1]["path"])
    assert (directory / "checkpoint_best.pt").read_bytes() == b"epoch2"
    sidecar = json.loads((directory / "tamarind_sidecar.json").read_text())
    assert sidecar["ncbiId"] == "562" and sidecar["step"] == 200 and sidecar["valLoss"] == 0.7
    reporter.finish()
    finals = [m for m in metrics_lines(run_dir) if "final/val/loss" in m]
    assert finals and finals[0]["final/best_step"] == 200.0


def test_the_trainer_is_released_even_when_recording_fails(run_dir, tmp_path):
    events = tmp_path / "e.jsonl"
    reporter = train.Reporter(events_file=events, sidecar={})
    with pytest.raises(Exception):  # noqa: B017 - the source file does not exist: the move fails
        reporter.handle({"kind": "best", "seq": 4, "epoch": 1, "updates": 10, "val_loss": 1.0, "path": str(tmp_path / "missing.pt")})
    assert Path(str(events) + ".ack").read_text() == "4"


def test_a_best_checkpoint_that_cannot_be_recorded_fails_the_run_even_after_a_good_one(run_dir, tmp_path):
    """The tailer logs and swallows a handler error, and `saved` is already true from the earlier epoch: without a record of the
    failure finish() passes and the platform registers the older, worse model under its stale objective."""
    events = tmp_path / "e.jsonl"
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    (save_dir / "checkpoint_best.pt").write_bytes(b"epoch1")
    lines = [
        {"kind": "print", "tag": "valid", "step": 100, "stats": {"loss": 0.9}},
        {"kind": "best", "seq": 1, "epoch": 1, "updates": 100, "val_loss": 0.9, "path": str(save_dir / "checkpoint_best.pt")},
        {"kind": "print", "tag": "valid", "step": 200, "stats": {"loss": 0.7}},
        {"kind": "best", "seq": 2, "epoch": 2, "updates": 200, "val_loss": 0.7, "path": str(save_dir / "gone.pt")},  # the move fails
    ]
    events.write_text("".join(json.dumps(line) + "\n" for line in lines))
    reporter = train.Reporter(events_file=events, sidecar={})
    tailer = train.EventTailer(events, reporter.handle)
    assert tailer.poll() == 4
    assert isinstance(tailer.error, Exception) and reporter.saved  # swallowed, and the first checkpoint is recorded
    assert Path(str(events) + ".ack").read_text() == "2"  # the trainer was released all the same
    with pytest.raises(RuntimeError, match="new best checkpoint could not be recorded"):
        reporter.finish()


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), None, "inf"])
def test_a_best_event_without_a_finite_validation_loss_is_not_recorded_and_a_later_real_one_is(run_dir, tmp_path, bad):
    """fairseq writes checkpoint_best.pt for an inf loss on epoch 1 (inf <= inf). tm_track drops the non-finite objective, so recording it
    would register a checkpoint that cannot be ranked and make `saved` true for a run with no usable model."""
    events = tmp_path / "e.jsonl"
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    (save_dir / "checkpoint_best.pt").write_bytes(b"epoch1")
    reporter = train.Reporter(events_file=events, sidecar={})
    reporter.handle({"kind": "print", "tag": "valid", "step": 100, "stats": {"loss": bad} if isinstance(bad, float) else {}})
    reporter.handle({"kind": "best", "seq": 1, "epoch": 1, "updates": 100, "val_loss": bad, "path": str(save_dir / "checkpoint_best.pt")})
    assert Path(str(events) + ".ack").read_text() == "1"  # the trainer is released
    assert (save_dir / "checkpoint_best.pt").read_bytes() == b"epoch1"  # not moved
    assert not (run_dir / "checkpoints.jsonl").exists() and not reporter.saved
    with pytest.raises(RuntimeError, match=r"no model to register \(1 best-checkpoint event\(s\) had no finite val/loss\)"):
        reporter.finish()
    # a later epoch with a real loss is recorded and the run passes
    (save_dir / "checkpoint_best.pt").write_bytes(b"epoch2")
    reporter.handle({"kind": "print", "tag": "valid", "step": 200, "stats": {"loss": 0.7}})
    reporter.handle({"kind": "best", "seq": 2, "epoch": 2, "updates": 200, "val_loss": 0.7, "path": str(save_dir / "checkpoint_best.pt")})
    reporter.finish()
    ckpts = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["step"], c["metrics"]["val/loss"]) for c in ckpts] == [(200, 0.7)]
    assert reporter.failed is None


@pytest.fixture
def hooked(tmp_path, monkeypatch):
    """enzygen2_hooks.install() applied to a stand-in `fairseq` (its real one needs the Python 3.9 environment): the stand-in saver writes
    checkpoint_best.pt, as fairseq does for a new best."""
    import enzygen2_hooks as hooks

    save_dir = tmp_path / "save"
    save_dir.mkdir()
    checkpoint_utils = types.ModuleType("fairseq.checkpoint_utils")

    def original_save(cfg, trainer, epoch_itr, val_loss, *args, **kwargs):
        (Path(cfg.save_dir) / "checkpoint_best.pt").write_bytes(b"best")

    checkpoint_utils.save_checkpoint = original_save
    progress_bar = types.ModuleType("fairseq.logging.progress_bar")
    progress_bar.progress_bar = lambda *a, **k: types.SimpleNamespace(log=lambda *a, **k: None, print=lambda *a, **k: None)
    logging_module = types.ModuleType("fairseq.logging")
    logging_module.progress_bar = progress_bar
    fairseq = types.ModuleType("fairseq")
    fairseq.checkpoint_utils, fairseq.logging = checkpoint_utils, logging_module
    for name, module in (("fairseq", fairseq), ("fairseq.checkpoint_utils", checkpoint_utils), ("fairseq.logging", logging_module),
                         ("fairseq.logging.progress_bar", progress_bar)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(hooks, "_seq", 0)
    monkeypatch.setattr(hooks, "ACK_TIMEOUT", 5.0)
    hooks.install()
    cfg = types.SimpleNamespace(save_dir=str(save_dir))
    trainer = types.SimpleNamespace(get_num_updates=lambda: 7)
    epoch_itr = types.SimpleNamespace(epoch=1)
    return types.SimpleNamespace(hooks=hooks, save=lambda loss=0.5: checkpoint_utils.save_checkpoint(cfg, trainer, epoch_itr, loss), save_dir=save_dir)


def test_a_best_event_that_cannot_be_written_ends_the_run(hooked, tmp_path, monkeypatch):
    """Reported only, the saver would wait out the acknowledgement timeout for an event that was never written and carry on, and the run
    would end successfully with the earlier checkpoint registered under its stale objective."""
    events = tmp_path / "events.jsonl"
    monkeypatch.setattr(hooked.hooks, "EVENTS_FILE", str(events))
    Path(str(events) + ".ack").write_text("1")
    hooked.save()  # a writable file: the event is written, the acknowledgement is there, the saver returns
    assert [json.loads(line)["kind"] for line in events.read_text().splitlines()] == ["best"]
    monkeypatch.setattr(hooked.hooks, "EVENTS_FILE", str(tmp_path / "missing-dir" / "events.jsonl"))
    started = time.time()
    with pytest.raises(OSError):
        hooked.save(0.4)
    assert time.time() - started < 3  # it did not wait for an acknowledgement


def test_a_stats_event_that_cannot_be_written_is_only_reported(hooked, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hooked.hooks, "EVENTS_FILE", str(tmp_path / "missing-dir" / "events.jsonl"))
    assert hooked.hooks.emit({"kind": "log"}) == 1  # observing a training line never ends the run
    assert "could not write an event" in capsys.readouterr().err


def test_a_best_event_is_recorded_under_its_own_loss_when_the_validation_line_was_lost(run_dir, tmp_path):
    """A stats event that cannot be written is only reported. The best event that follows carries the loss fairseq compared: the previous
    epoch's validation line must not stand in for it (that recorded 0.9 for the new checkpoint and kept best_step at 100)."""
    events = tmp_path / "e.jsonl"
    save_dir = tmp_path / "save"
    save_dir.mkdir()
    reporter = train.Reporter(events_file=events, sidecar={})
    (save_dir / "checkpoint_best.pt").write_bytes(b"epoch1")
    reporter.handle({"kind": "print", "tag": "valid", "step": 100, "stats": {"loss": 0.9, "sequence loss": 1.0, "coordinate loss": 2.0}})
    reporter.handle({"kind": "best", "seq": 1, "epoch": 1, "updates": 100, "val_loss": 0.9, "path": str(save_dir / "checkpoint_best.pt")})
    (save_dir / "checkpoint_best.pt").write_bytes(b"epoch2")  # epoch 2: no valid line arrives
    reporter.handle({"kind": "best", "seq": 2, "epoch": 2, "updates": 200, "val_loss": 0.7, "path": str(save_dir / "checkpoint_best.pt")})
    ckpts = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
    assert [(c["step"], c["metrics"]) for c in ckpts] == [
        (100, {"val/loss": 0.9, "val/sequence_loss": 1.0, "val/coordinate_loss": 2.0}),
        (200, {"val/loss": 0.7}),  # its own loss, and none of epoch 1's other numbers
    ]
    reporter.finish()
    final = next(m for m in metrics_lines(run_dir) if "final/val/loss" in m)
    assert final["final/val/loss"] == 0.7 and final["final/best_step"] == 200.0


def test_finish_refuses_a_run_that_never_wrote_a_checkpoint(run_dir):
    with pytest.raises(RuntimeError, match="no model to register"):
        train.Reporter(events_file=run_dir / "e.jsonl", sidecar={}).finish()


def test_tailer_reads_whole_lines_once_and_waits_for_a_half_written_one(tmp_path):
    seen = []
    path = tmp_path / "e.jsonl"
    tailer = train.EventTailer(path, seen.append)
    assert tailer.poll() == 0  # no file yet
    path.write_text(json.dumps({"seq": 1}) + "\n" + '{"seq": 2')
    assert tailer.poll() == 1 and seen == [{"seq": 1}]
    with path.open("a") as handle:
        handle.write("}\n" + json.dumps({"seq": 3}) + "\n")
    assert tailer.poll() == 2 and seen == [{"seq": 1}, {"seq": 2}, {"seq": 3}]
    assert tailer.poll() == 0


def test_tailer_thread_and_the_final_pass_never_deliver_a_line_twice(tmp_path):
    seen: list[int] = []
    path = tmp_path / "e.jsonl"
    tailer = train.EventTailer(path, lambda e: (time.sleep(0.01), seen.append(e["seq"])), poll_seconds=0.01).start()
    with path.open("w") as handle:
        for i in range(1, 41):
            handle.write(json.dumps({"seq": i}) + "\n")
            handle.flush()
    stopper = threading.Thread(target=tailer.stop)
    stopper.start()
    stopper.join(timeout=30)
    assert seen == list(range(1, 41))


def test_a_handler_error_does_not_stop_the_tailer(tmp_path):
    seen = []

    def handler(event):
        if event["seq"] == 2:
            raise RuntimeError("boom")
        seen.append(event["seq"])

    path = tmp_path / "e.jsonl"
    path.write_text("".join(json.dumps({"seq": i}) + "\n" for i in (1, 2, 3)))
    tailer = train.EventTailer(path, handler)
    assert tailer.poll() == 3 and seen == [1, 3] and isinstance(tailer.error, RuntimeError)


# --------------------------------------------------------------------------------------------- predictor


def test_a_blank_taxonomy_id_falls_back_to_the_models_sidecar(tmp_path, monkeypatch):
    instance = predictor.Enzygen2Predictor()
    instance.sidecar = {"ncbiId": "9606"}
    instance.checkpoint = tmp_path / "c.pt"
    structure = write_structure(tmp_path / "a.pdb")
    captured = {}

    def fake_generate(data_path, checkpoint, protein_task, *rest):
        captured["task"] = protein_task
        raise RuntimeError("stop here")

    monkeypatch.setattr(predictor, "generate_command", fake_generate)
    with pytest.raises(RuntimeError, match="stop here"):
        instance.predict({"pdbFile": str(structure), "motif": "3,4", "ncbiId": ""})
    assert captured["task"] == "9606"
    with pytest.raises(RuntimeError, match="stop here"):
        instance.predict({"pdbFile": str(structure), "motif": "3,4", "ncbiId": "562"})
    assert captured["task"] == "562"
    instance.sidecar = {}
    with pytest.raises(data_prep.InputError, match="Missing required field 'ncbiId'"):
        instance.predict({"pdbFile": str(structure), "motif": "3,4"})


INSERTION_CODED = [(98, ""), (99, ""), (100, ""), (100, "A"), (101, ""), (102, "")]  # 100 and 100A: two residues, one number


def test_residue_numbers_that_two_residues_share_are_found(tmp_path):
    plain = write_numbered_structure(tmp_path / "plain.pdb", [(n, "") for n in range(98, 104)])
    coded = write_numbered_structure(tmp_path / "coded.pdb", INSERTION_CODED)
    assert data_prep.ambiguous_residue_numbers(plain, "A") == set()
    assert data_prep.ambiguous_residue_numbers(coded, "A") == {100}
    assert data_prep.ambiguous_residue_numbers(coded, "B") == set()  # another chain: nothing to be ambiguous about


def test_the_vendored_mapping_keeps_the_later_residue_which_is_why_the_motif_is_checked(tmp_path):
    """The behaviour that makes a motif number two residues share unusable (measured, and why predictor refuses it)."""
    coded = write_numbered_structure(tmp_path / "coded.pdb", INSERTION_CODED)
    assert len(enzygen2_utils.parse_structure_file(str(coded), "A")[0]) == 6  # all six residues are in the design
    assert enzygen2_utils.pdb_residues_to_sequential(str(coded), "A", [99, 100, 101]) == [1, 3, 4]  # 100 is position 3: the residue 100A


@pytest.mark.parametrize("motif, clash", [("100", "100"), ("99,100", "100"), ("101, 100 ,102", "100")])
def test_a_motif_number_two_residues_share_is_refused(tmp_path, monkeypatch, motif, clash):
    instance = predictor.Enzygen2Predictor()
    instance.sidecar = {"ncbiId": "562"}
    instance.checkpoint = tmp_path / "c.pt"
    structure = write_numbered_structure(tmp_path / "coded.pdb", INSERTION_CODED)
    monkeypatch.setattr(predictor, "generate_command", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop here")))
    with pytest.raises(data_prep.InputError, match=f"Residue number\\(s\\) {clash} occur more than once among the amino-acid residues of chain A"):
        instance.predict({"pdbFile": str(structure), "motif": motif})


def test_a_motif_that_avoids_the_shared_numbers_still_designs(tmp_path, monkeypatch):
    """The residues around an insertion are unambiguous: only the numbers two residues share are refused."""
    instance = predictor.Enzygen2Predictor()
    instance.sidecar = {"ncbiId": "562"}
    instance.checkpoint = tmp_path / "c.pt"
    structure = write_numbered_structure(tmp_path / "coded.pdb", INSERTION_CODED)
    monkeypatch.setattr(predictor, "generate_command", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop here")))
    with pytest.raises(RuntimeError, match="stop here"):  # got past every check
        instance.predict({"pdbFile": str(structure), "motif": "98,99,101,102"})


def test_the_design_taxonomy_id_is_checked_against_the_upstream_table(tmp_path, monkeypatch):
    instance = predictor.Enzygen2Predictor()
    instance.sidecar = {}
    instance.checkpoint = tmp_path / "c.pt"
    instance.taxonomy = TABLE
    structure = write_structure(tmp_path / "a.pdb")
    stopped = {}

    def fake_generate(data_path, checkpoint, protein_task, *rest):
        stopped["task"] = protein_task
        raise RuntimeError("stop here")

    monkeypatch.setattr(predictor, "generate_command", fake_generate)
    with pytest.raises(data_prep.InputError, match="ncbiId '83332' is not in EnzyGen2's taxonomy table"):
        instance.predict({"pdbFile": str(structure), "motif": "3,4", "ncbiId": "83332"})
    assert not stopped
    for ncbi_id in ("562", "61444"):  # in the table; and a fallback task whose stand-in id (818) is in it
        with pytest.raises(RuntimeError, match="stop here"):
            instance.predict({"pdbFile": str(structure), "motif": "3,4", "ncbiId": ncbi_id})
        assert stopped["task"] == ncbi_id


@pytest.mark.parametrize(
    "settings, message",
    [
        # a motif of only separators parsed to nothing and reached enzygen2_utils.expand_motif as int("")
        ({"motif": ","}, "Invalid motif format: ','"),
        ({"motif": " , ,"}, "Invalid motif format"),
        ({"numDesigns": 0}, "numDesigns must be at least 1"),
        ({"numDesigns": "x"}, "numDesigns must be a whole number"),
        ({"numDesigns": 1.9}, "numDesigns must be a whole number, got 1.9"),
        ({"numDesigns": "2.5"}, "numDesigns must be a whole number, got '2.5'"),
        ({"numDesigns": "inf"}, "numDesigns must be a whole number"),
        ({"toppProbability": 1.5}, "toppProbability must be between 0.01 and 1.0"),
        ({"toppProbability": "abc"}, "toppProbability must be a number"),
        ({"decodingStrategy": "beam"}, "decodingStrategy must be one of"),
    ],
)
def test_predictor_input_refusals(tmp_path, settings, message):
    instance = predictor.Enzygen2Predictor()
    instance.sidecar = {"ncbiId": "562"}
    instance.checkpoint = tmp_path / "c.pt"
    structure = write_structure(tmp_path / "a.pdb")
    with pytest.raises(data_prep.InputError, match=message):
        instance.predict({"pdbFile": str(structure), "motif": "3,4", **settings})


def test_generation_rows_average_only_the_designed_positions(tmp_path):
    (tmp_path / "protein.txt").write_text("M K T\nA A A\n")
    (tmp_path / "src.seq.txt").write_text("M G T\nA G A\n")
    # motif positions are 0.0 (kept, not sampled); only positive ones are averaged
    (tmp_path / "log_likelihood.txt").write_text("0.5 0.0 0.9\n0.0 0.0 0.0\n")
    rows = enzygen2_utils.generation_rows(str(tmp_path))
    assert rows == [
        {"design_id": "design_1", "sequence": "MKT", "source_sequence": "MGT", "log_likelihood": 0.7, "sequence_length": 3},
        {"design_id": "design_2", "sequence": "AAA", "source_sequence": "AGA", "log_likelihood": 0.0, "sequence_length": 3},
    ]


def test_tm_track_names_sanitise_fairseq_stat_names():
    assert tm_track.metric_name("sequence loss") == "sequence_loss"
