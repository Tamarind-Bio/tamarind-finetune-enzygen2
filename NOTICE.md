# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `third_party/EnzyGen2-LICENSE-MIT.txt` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| EnzyGen2 (LeiLiLab/EnzyGen2) | MIT, Copyright (c) 2026 Carnegie Mellon University | https://github.com/LeiLiLab/EnzyGen2 | licence text in `third_party/EnzyGen2-LICENSE-MIT.txt`. Upstream added this LICENSE file after the commit this tool pins, so the pinned tarball has none |
| ESM (facebookresearch/esm) | MIT | https://github.com/facebookresearch/esm | licence text in `third_party/ESM-LICENSE-MIT.txt` |
| EnzyGen2 training data (Zenodo, doi 10.5281/zenodo.19264491, incl. ncbi2id.json) | CC-BY-4.0 | https://doi.org/10.5281/zenodo.19264491 | attribution required |
| EnzyGen2 pretrained checkpoint (Google Drive) | MIT, assumed. Assumed the same as the tool's code (Kyle's rule, 2026-12-03: where no weights licence is stated, use the code's). Checked 2026-12-03: the upstream README opens with "This repository contains code, data and model weights" and the repository is MIT; the Drive folder carries no licence text of its own (the data on Zenodo is CC-BY-4.0, listed above) | linked from the upstream README | weights; not stored in this repository. Confirm with the authors if this goes public. |
