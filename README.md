# EnzyGen2 Finetuning

Finetune [EnzyGen2](https://github.com/LeiLiLab/EnzyGen2), a generative model that co-designs enzyme sequence and backbone structure,
on your own enzyme family on Tamarind. Watch the training and validation loss live, compare runs in Experiments, and design new
enzymes from the trained model: a sequence and a backbone structure for each design, conditioned on active-site residues of a template
structure and on a taxonomy id. Open source; fork it to change the training.

This is the Tamarind built-in `enzygen2-finetune` tool (and the model-serving half of `enzygen2-inference`) as a custom tool, with live
tracking added. The training is upstream's fairseq finetuning with the built-in tool's flags.

## What it trains

You supply one JSON file of enzymes with a training and a validation split. The model starts from the pretrained EnzyGen2 checkpoint
(ESM-2 650M encoder plus a 3-layer EGNN structure decoder) and is finetuned on your proteins. You supply the validation split yourself;
it is used after every epoch and to choose the checkpoint.

**Input format** (`dataFile`): a JSON object keyed by NCBI taxonomy id. Every key's `train` and `valid` objects hold equal-length lists
(a key may have only one of the two; upstream's loaders skip the missing one):

```
{
  "562": {
    "train": {
      "seq":        ["MKT...", "..."],            one amino-acid string per protein
      "coor":       ["x1,y1,z1,x2,y2,z2,...", ...], C-alpha coordinates, 3 numbers per residue, comma-separated
      "motif":      ["3,5,9", ...],                 0-indexed positions of the functionally important residues
      "protein_id": ["prot_a", ...],
      "pdb":        [1, ...]
    },
    "valid": { ...the same five lists... }
  }
}
```

Every key in the file is used for training (the file may hold several taxonomy ids). `proteinTask` names the key to finetune for; it must
be a key of upstream's taxonomy table (the NCBI id of a species in it, such as `562` for E. coli), and so must every other key that has proteins:
the run is refused at the start, naming the key, instead of stopping with a `KeyError` once the data loads. (Upstream's four special tasks
`61444`, `18421`, `20245` and `Thiopurine_S_methyltransferas` read any key missing from the table as a fixed species, so they are not refused.) The `proteinTask` key must have both
splits and all five lists; any other key that has a `train` or `valid` object needs `seq`, `coor`, `motif` and `protein_id` in it (those are
what the trainer reads), and the run is refused up front, naming the key, if one is missing. In every `train` and `valid` object, `seq`, `coor`,
`motif` and `protein_id` must be lists of strings with the same number of entries (one per protein): upstream pairs them by position, so a
shorter list stops training and an extra entry shifts the proteins after it onto the wrong ids and labels. (`pdb` is never read, so it is not checked.)
Each `coor` string must hold three finite numbers per residue of its own `seq` (so `3 x len(seq)` comma-separated values; `nan` and `inf` are refused), and
at least one protein must be in a `train` split and one in a `valid` split, counted over all keys. Each `motif` string is comma-separated whole
numbers, at least one, each from 0 to `len(seq) - 1` (text, an empty entry, a trailing comma, a position past the end or a negative one would stop
fairseq or silently mark another residue; an empty motif gives a nan coordinate loss). A protein of more than 1,022 residues is skipped by fairseq, in
training and in validation, with only a log warning (as in the built-in tool): `train.py` prints how many, and a run whose `train` or `valid` split has
nothing else is refused, because fairseq stops on an empty subset.

## Settings

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `dataFile` | input (file, `.json`) | required | | The training data above. |
| `proteinTask` | input (text) | required | | The key in your JSON that names the family: an NCBI taxonomy id. It selects the taxonomy embedding, and is stored with the model as the default taxonomy id for design. |
| `epochs` | hyperparameter (int) | 50 | 1 to 200 | Maximum number of epochs. |
| `learningRate` | hyperparameter (float) | 5e-5 | 0 or more | Peak learning rate; inverse-square-root schedule after 4,000 warmup updates from 1e-5. A run of fewer than 4,000 updates never leaves warmup. |
| `maxUpdate` | hyperparameter (int) | 300000 | 1 or more | Stop after this many updates. |
| `dropout` | hyperparameter (float) | 0.3 | none | Passed to fairseq as `--dropout`, which the pinned EnzyGen2 model never applies (the encoder is the pretrained ESM-2 with attention dropout fixed at 0.3, the decoder has none): **it has no effect on training**, any value gives the same run. Kept because the built-in tool has the field. |

Fixed, as in the built-in tool: Adam (0.9, 0.98), gradient clipping 0.0001, 1,024 tokens per batch, 3 decoder layers, 30 nearest neighbours,
encoder and decoder loss factors 1.0 and 0.01, validation after every epoch with 8 sentences per validation batch.

## What it reports

Live, on one step axis (fairseq's update count):

| Series | Meaning |
|---|---|
| `train/loss`, `train/sequence_loss`, `train/coordinate_loss` | The trainer's own loss and its two parts, every 10 updates and at the end of each epoch. |
| `train/lr`, `train/gnorm`, `train/clip` | Learning rate, gradient norm and the fraction of clipped updates. |
| `val/loss`, `val/sequence_loss`, `val/coordinate_loss`, `val/best_loss` | On your validation split, after each epoch. **`val/loss` is the objective (min).** |
| `epoch` | Epoch number. |

fairseq names two of these with spaces ("sequence loss", "coordinate loss"); they are reported with underscores. `loss` is the criterion's
`loss / sample_size / 8` (the 8 is hard-coded upstream). Inner lines are thinned from the most updates the run can take (`maxUpdate`, or `epochs` passes of one update per protein): every line is kept up to 100,000 updates, and a series never holds more than 10,000 inner points plus one per epoch, under the UI's 20,000.

Checkpoints: whenever the validation loss improves, fairseq writes `checkpoint_best.pt` and that file is **moved** (not copied: it can be several
GB) into a checkpoint directory with `tamarind_sidecar.json`; the best by `val/loss` is registered as the model. Final: `val/loss` at the best step.
Datasets: the training and validation proteins are recorded with `tm.log_dataset`. There is no separate test set: the validation split chooses the
checkpoint and is also the number reported, so the best `val/loss` is slightly optimistic.

## Serving the model

A predictor class (`predictor.py`) designs enzymes with the model trained here. Models trained by this tool only; the pretrained base model has
its own built-in tool.

| Input | Default | Meaning |
|---|---|---|
| `pdbFile` (`.pdb`) | required | Template structure. |
| `chain` | `A` | Chain to design from; at most 1,022 amino-acid residues (the first model of the file is the one used). |
| `motif` | required | PDB residue numbers on that chain to keep, comma-separated (`6,8,14,15`). No ranges; at least one number. A number that two residues of the chain share (an insertion code, `100` and `100A`) is refused: the motif cannot say which is meant. |
| `ncbiId` | blank | NCBI taxonomy id to condition on. Blank uses the id the model was finetuned with (stored in the model's sidecar). |
| `numDesigns` | 1 | Number of designs, decoded one after another. A whole number: `2` and `2.0` are read as 2, `1.9` is refused. |
| `decodingStrategy` | `top-p` | `greedy`, `top-k` or `top-p`. |
| `toppProbability` | 0.4 | 0.01 to 1.0, top-p only. |

Output: `predictions.csv` with one row per design, `design_id` (`design_N`), `sequence`, `source_sequence` (the template's), `log_likelihood` and
`sequence_length`; and one backbone structure per design, `design_N_A.pdb`, written next to it and linked by `design_id`.
`log_likelihood` is the mean per-position softmax probability over the designed (non-motif) residues, between 0 and 1, despite its name; higher is
a more confident design. Decoding is stochastic: the same inputs give different designs.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **The `finetune` block is hand-written in `config.json` and there are no `@tm` decorators.** The platform refuses a hand-written predictor block
  (the standalone PDB output, the `lead` tag on the sequence column) that adds anything the decorators do not say, so a tool that returns structure
  files cannot use decorators. As a result `run.sh` switches to `python -m tamarind.finetune predict` itself when the platform sets `TAMARIND_MODE=predict`.
- **Two Pythons.** Upstream needs Python 3.9 with torch 1.13 and CUDA 11.6; the Tamarind SDK needs Python 3.10 or later. The trainer and `generate.py`
  run in the `enzygen2` conda environment exactly as in the built-in image; `train.py` and `predictor.py` run in the base Python with the SDK and
  follow the trainer through `enzygen2_hooks.py`, which writes a JSON-lines event file (the stats fairseq logs, and each new `checkpoint_best.pt`).
  Upstream's files are not modified.
- **Metric namespaces are `train/*` and `val/*`** (fairseq calls the validation set `valid`).
- **The best checkpoint is recorded with `tm.checkpoint`**, by moving `checkpoint_best.pt` into the checkpoint directory. The trainer waits until
  the move is done before it can overwrite the file. The registered model is that same `checkpoint_best.pt` the built-in tool uploaded, plus a sidecar.
- **Every taxonomy key is checked up front.** The built-in tool checked only the `proteinTask` key and let a malformed block under another key fail
  inside training; here a train or valid object that is not an object, lacks `seq`, `coor`, `motif` or `protein_id`, or holds them as anything but lists
  of strings of equal length, whose `coor` or `motif` strings do not match their sequences, with no usable training or validation protein, or whose taxonomy key is not in
  upstream's table, is refused at the start naming its key. `ncbiId` at design time is
  checked against the same table.
  Files that train fine in both tools are accepted in both. A run whose newest best checkpoint could not be recorded now fails instead of registering an older one. A best-checkpoint event that cannot be written to the event file
  ends the trainer (non-zero exit) instead of leaving the older checkpoint registered under its stale objective. A best-checkpoint event whose
  validation loss is not a finite number (fairseq writes one for `inf` on its first epoch) is not recorded, so a checkpoint with no usable objective is never registered; if no finite one ever follows, the run fails.
- **The structure check counts the residues the design reads, and a whole-number setting must be whole.** The built-in tool's submit check counted
  every model of the file and every residue with a C-alpha atom, so a 100-residue NMR ensemble of 20 models was refused as 2,000 residues and a
  calcium ion in the chain counted as a residue; here the limit applies to the amino-acid C-alpha residues of the chain in the first model,
  the ones the design is made from, and is 1,022 rather than 1,024 because fairseq adds a start and an end token to a 1,024-position task limit
  (a 1,023 or 1,024 residue template passed the built-in check and then failed inside generation). A `learningRate` below 0 or not a number is refused too (a negative peak rate does not stop fairseq's own Adam; the schedule turns negative after the
  4,000 warmup updates and trains uphill). `numDesigns`, `epochs` and `maxUpdate` that are not whole numbers (`1.9`, `inf`) are refused with a message;
  the built-in tool's `int()` stopped on any decimal text, and truncating `1.9` to 1 would have run fewer designs than asked.
  The ranges of `epochs` (1 to 200) and `maxUpdate` (1 or more) are held for a value that arrives another way than the form too: fairseq reads 0 for either as
  "no limit" and a negative one as "stop at once", which is not what "stop after this many" says.
  A motif number that two residues of the template share (insertion codes: `100` and `100A`) is refused too; the built-in tool's mapping kept the later
  residue for that number without saying so, so the wrong residue was preserved.
- **Timeout 24 h**, the SDK's maximum; the built-in tool had the platform's 16 h default. Resources for training are unchanged (L40S, 24Gi, 3 CPUs).
- **`ncbiId` is optional when designing**: the built-in tool made you type the taxonomy id again and never checked it against the finetune; here a
  blank field uses the id stored with the model. The input is kept.
- **Predictor resources: L4 and 24Gi** (the built-in tool inherited T4 and 12Gi and could climb to a larger GPU on out-of-memory; a predictor cannot
  climb). A checkpoint that carries optimizer state is several GB to load, so the RAM is larger. Not measured.
- **Template, chain and motif are plain inputs**: a PDB file, a text chain and a text list of residue numbers; the built-in form had a chain picker
  and a residue selector. The structure input accepts `.pdb` only, as the built-in form did, although the code also reads CIF.
- **Everything is baked into the image from public sources** as in the built-in image (see below). The vulnerability-patching block of that image is not repeated.

## Upstream and licences

- Code: [LeiLiLab/EnzyGen2](https://github.com/LeiLiLab/EnzyGen2) at `76957c0f34ac287060570bf21b09f0466800f2d6`, the commit the built-in tool's
  production image was built from, downloaded at image build (not copied here). Its repository is MIT, Copyright (c) 2026 Carnegie Mellon University
  (the LICENSE file was added upstream after this commit).
- Pretrained EnzyGen2 checkpoint: the upstream authors' Google Drive share (file id `1PZMKNDDTXZPofZX8Lu-QZ7OhYEwyHhWG`, linked from their README),
  baked at build. **No licence is stated for it** anywhere we could read; the Tamarind catalogue entry says CC-BY 4.0, which could not be confirmed.
  Its checksum is not pinned. Check before making this repository public.
- ESM-2 650M (`esm2_t33_650M_UR50D`) from `dl.fbaipublicfiles.com` (facebookresearch/esm, MIT); the download's size is checked.
- `ncbi2id.json` from the EnzyGen2 dataset on Zenodo ([10.5281/zenodo.19264491](https://doi.org/10.5281/zenodo.19264491), CC-BY-4.0, md5 checked).
- `enzygen2_utils.py`, `data_prep.py` and the command lines are ported from Tamarind's `tamarind-utils` (the built-in tool's runner).
- Citation: Z. Song, H. Liu, Y. Zhao, Y. Yang, L. Li. Co-designing sequence and structure of functional de novo enzymes with EnzyGen2.
  bioRxiv (2026). https://doi.org/10.64898/2026.03.02.709205

## Develop locally (CPU, no Docker)

Unit tests (base Python only):

```bash
uv run --python 3.12 --with pytest --with biopython \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests/test_units.py -q
```

The CPU smoke (`tests/test_smoke.py`) runs the real training and prediction path. It needs an upstream checkout at the pinned commit with its
Cython extensions built (`python setup.py build_ext --inplace`) and `data/ncbi2id.json` in it, and a Python 3.9 environment with torch 1.13 that can
import it; point `ENZYGEN2_DIR` and `ENZYGEN2_PYTHON` at them (the CI job `smoke` builds both). It replaces the 650M ESM-2 encoder with the 8M one
(30 MB), trains from scratch instead of from the 650M-parameter pretrained checkpoint, and points upstream's hard-coded CUDA device at the CPU; the data
are generated in code. Those stubs are listed at the top of the file and use the environment variables `ENZYGEN2_ESM_MODEL`,
`ENZYGEN2_ENCODER_EMBED_DIM`, `ENZYGEN2_FROM_SCRATCH` and `ENZYGEN2_PRELOAD`, which are test seams and are not set in production.

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
