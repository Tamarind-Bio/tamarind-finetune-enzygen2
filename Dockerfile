# EnzyGen2 finetuning and serving. Public sources only: the CUDA base image from Docker Hub, Miniconda from repo.anaconda.com,
# the upstream code from GitHub at a pinned commit, ESM-2 from dl.fbaipublicfiles.com, the pretrained EnzyGen2 checkpoint from the
# upstream authors' Google Drive share, and the taxonomy table from Zenodo. This follows the image of the built-in tool
# (tamarind-tools-enzygen2, prod pin 76957c0f), minus the vulnerability-patching block, with everything under /opt instead of /home/ubuntu.
FROM nvidia/cuda:11.6.2-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget curl build-essential ca-certificates \
        libglib2.0-0 libsm6 libxrender1 libxext6 libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Miniconda. Its base Python (3.10+) runs the Tamarind SDK, train.py and predictor.py; the `enzygen2` environment below
# (Python 3.9, torch 1.13.1, CUDA 11.6) runs upstream fairseq and cannot import the SDK.
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p /opt/miniconda3 \
    && rm /tmp/miniconda.sh
ENV PATH=/opt/miniconda3/bin:$PATH

# Upstream EnzyGen2 at the commit the built-in tool's production image was built from (LeiLiLab/EnzyGen2, MIT).
ARG ENZYGEN2_SHA=76957c0f34ac287060570bf21b09f0466800f2d6
RUN mkdir -p /opt/EnzyGen2 \
    && wget -q -O /tmp/enzygen2.tar.gz "https://github.com/LeiLiLab/EnzyGen2/archive/${ENZYGEN2_SHA}.tar.gz" \
    && tar xzf /tmp/enzygen2.tar.gz -C /opt/EnzyGen2 --strip-components=1 \
    && rm /tmp/enzygen2.tar.gz

# The conda environment from upstream's own pinned environment file.
RUN conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main \
    && conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r \
    && conda env create -f /opt/EnzyGen2/enzygen2.yml \
    && conda clean -afy

# Build and install upstream's vendored fairseq (Cython extensions, editable install) into that environment. `setup.py develop` also
# installs its own install_requires over the environment file's pins (hydra-core 1.1.1, omegaconf 2.1.1, sacrebleu<2, bitarray);
# upstream's fairseq needs those older versions (omegaconf 2.3.0 has no `_utils.is_primitive_type`), as in the built-in image.
SHELL ["conda", "run", "-n", "enzygen2", "--no-capture-output", "/bin/bash", "-c"]
RUN cd /opt/EnzyGen2 \
    && pip install Cython "regex<2025" \
    && python setup.py build_ext --inplace \
    && python setup.py develop \
    && pip install sacremoses
SHELL ["/bin/bash", "-c"]

# The SDK (pinned commit of the public repo) and biopython (structure parsing) in the base Python.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    biopython

# ESM-2 650M: upstream loads it through torch.hub, whose cache is $TORCH_HOME/hub/checkpoints. Size (and the small file's md5) are
# checked; the 2.6 GB file's own hash is not published (S3 multipart ETag), so it is not pinned.
ENV TORCH_HOME=/opt/torch
RUN mkdir -p /opt/torch/hub/checkpoints \
    && wget -q -O /opt/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt \
       https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt \
    && test "$(stat -c %s /opt/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt)" = "2604537549" \
    && wget -q -O /opt/torch/hub/checkpoints/esm2_t33_650M_UR50D-contact-regression.pt \
       https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t33_650M_UR50D-contact-regression.pt \
    && echo "743354dd846c9460fd2fe50892033543  /opt/torch/hub/checkpoints/esm2_t33_650M_UR50D-contact-regression.pt" | md5sum -c -

# The pretrained EnzyGen2 checkpoint from the upstream authors' Google Drive share (the file is a tar.gz). Its licence is not stated
# anywhere we could read (see README). gdown is removed again after use.
RUN pip install --no-cache-dir gdown \
    && mkdir -p /opt/EnzyGen2/models/EnzyGen2 \
    && gdown 1PZMKNDDTXZPofZX8Lu-QZ7OhYEwyHhWG -O /opt/EnzyGen2/models/EnzyGen2/checkpoint_best.pt \
    && pip uninstall -y gdown \
    && cd /opt/EnzyGen2/models/EnzyGen2 \
    && mv checkpoint_best.pt checkpoint_best.pt.tar.gz \
    && tar xzf checkpoint_best.pt.tar.gz \
    && rm checkpoint_best.pt.tar.gz \
    && test -s checkpoint_best.pt

# NCBI taxonomy id mapping from the EnzyGen2 dataset on Zenodo (CC-BY-4.0, doi 10.5281/zenodo.19264491). Upstream reads it from the
# path data/ncbi2id.json relative to the working directory, so train.py and predictor.py run upstream with cwd=/opt/EnzyGen2.
RUN mkdir -p /opt/EnzyGen2/data \
    && wget -q -O /opt/EnzyGen2/data/ncbi2id.json "https://zenodo.org/records/19264491/files/ncbi2id.json?download=1" \
    && echo "76c9b2d78b168893268dd25b4e3742db  /opt/EnzyGen2/data/ncbi2id.json" | md5sum -c -

# Pin omegaconf and hydra-core for fairseq. `setup.py develop` above does NOT make them win: it adds omegaconf 2.1.1 / hydra-core 1.1.1 as eggs
# on easy-install.pth, but the environment file's pip section has already put omegaconf 2.3.0 / hydra-core 1.3.1 into site-packages,
# which shadow the eggs (the build log ends with "fairseq 1.0.0a0 requires omegaconf==2.1.1, but you have omegaconf 2.3.0"), and the
# first staging run died in fairseq with "module 'omegaconf._utils' has no attribute 'is_primitive_type'" (job ft-sweep-enzygen2-1).
# The CI smoke job installs exactly these two pins. The check fails the build, not the run, if they are not what Python imports.
RUN /opt/miniconda3/envs/enzygen2/bin/python -m pip install --no-cache-dir omegaconf==2.1.1 hydra-core==1.1.1 \
    && /opt/miniconda3/envs/enzygen2/bin/python -c "import omegaconf, hydra; from omegaconf import _utils; \
assert omegaconf.__version__ == '2.1.1' and hasattr(_utils, 'is_primitive_type'), omegaconf.__version__; \
print('omegaconf', omegaconf.__version__, 'hydra', hydra.__version__)"

ENV ENZYGEN2_DIR=/opt/EnzyGen2 \
    ENZYGEN2_PYTHON=/opt/miniconda3/envs/enzygen2/bin/python \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY . /app
