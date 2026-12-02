# video2metashape:latest -- video -> frames -> hloc (ALIKED/SuperPoint + LightGlue,
# sequential + MegaLoc retrieval pairs) -> pycolmap (CUDA build) -> Metashape export.
#
# Build (see build.sh):
#   docker build -t video2metashape:latest .
#
# CUDA 12.1 user space (host driver 535 supports up to CUDA 12.2). torch cu121
# and pycolmap-cuda12 both use the pip nvidia-cuda-runtime-cu12 12.1 libraries.
FROM nvidia/cuda:12.1.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch HF_HOME=/opt/hf MPLCONFIGDIR=/tmp/mpl

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip git ca-certificates ffmpeg libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip==24.2 setuptools==75.1.0 wheel==0.44.0 && \
    pip3 install --timeout 60 --retries 10 torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121

# pycolmap CUDA build (COLMAP 4.2: incremental + global (GLOMAP) mappers).
# cuda-toolkit 12.1.1 pins the same cudart as torch cu121.
RUN pip3 install --timeout 60 --retries 10 \
        pycolmap-cuda12==4.2.1 "cuda-toolkit[cudart,curand]==12.1.1" \
        numpy==1.26.4 scipy==1.13.1 h5py==3.11.0 kornia==0.7.3 tqdm==4.66.5 \
        opencv-python-headless==4.10.0.84 matplotlib==3.9.2 plotly==5.24.1 gdown==5.2.0 \
        huggingface_hub==0.24.6 safetensors==0.4.5 packaging==24.1 pyyaml==6.0.2

# pycolmap's _core needs libSM/libICE and the pip CUDA libs on the loader path
RUN apt-get update && apt-get install -y --no-install-recommends libsm6 libice6 libxext6 \
    && rm -rf /var/lib/apt/lists/*
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/curand/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cublas/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cusparse/lib:/usr/local/lib/python3.10/dist-packages/nvidia/cusolver/lib:/usr/local/lib/python3.10/dist-packages/nvidia/nvjitlink/lib
RUN python3 -c "import pycolmap; print('pycolmap', pycolmap.__version__, 'cuda', getattr(pycolmap, 'has_cuda', '?'))"

# LightGlue (Apache-2.0) and hloc (Apache-2.0), pinned commits
ARG LIGHTGLUE_COMMIT=5a650c444718caffc2669dc0094cde908f42dd73
ARG HLOC_COMMIT=c13273bd0ecc2917a35910fd843712a1c6243193
RUN git clone https://github.com/cvg/LightGlue.git /opt/LightGlue && cd /opt/LightGlue && \
    git checkout ${LIGHTGLUE_COMMIT} && pip3 install --no-deps /opt/LightGlue && \
    git clone https://github.com/cvg/Hierarchical-Localization.git /opt/hloc && cd /opt/hloc && \
    git checkout ${HLOC_COMMIT} && git submodule update --init --recursive third_party/SuperGluePretrainedNetwork && \
    pip3 install --no-deps -e /opt/hloc

# MegaLoc (MIT) retrieval, pinned commit. hloc loads it with
# torch.hub.load("gmberton/MegaLoc"), which uses this cached checkout offline.
ARG MEGALOC_COMMIT=5fe0dd697c4a70ba3e23607f6716ab3c606b16db
RUN mkdir -p /opt/torch/hub && \
    git clone https://github.com/gmberton/MegaLoc.git /opt/torch/hub/gmberton_MegaLoc_main && \
    cd /opt/torch/hub/gmberton_MegaLoc_main && git checkout ${MEGALOC_COMMIT} && \
    echo gmberton_MegaLoc > /opt/torch/hub/trusted_list

# Download all weights at build time (MegaLoc + its DINOv2 backbone, ALIKED-n16,
# LightGlue for aliked/superpoint; SuperPoint is in the SuperGlue submodule).
RUN python3 -c "import torch; m=torch.hub.load('gmberton/MegaLoc','get_trained_model'); \
from lightglue import LightGlue, ALIKED, DISK; LightGlue('superpoint'); LightGlue('aliked'); LightGlue('disk'); ALIKED(); DISK(); \
import torchvision; torchvision.models.detection.maskrcnn_resnet50_fpn_v2(weights='DEFAULT'); print('weights ok')" && \
    ls /opt/hloc/third_party/SuperGluePretrainedNetwork/models/weights/ && \
    chmod -R a+rwX /opt/torch /opt/hf && chmod -R a+rX /opt/hloc /opt/LightGlue

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY v2m /opt/v2m/v2m
RUN chmod -R a+rX /opt/v2m
ENV PYTHONPATH=/opt/v2m
WORKDIR /tmp
ENTRYPOINT ["python3", "-m", "v2m"]
