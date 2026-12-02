# video2metashape-droid:latest -- DROID-SLAM (princeton-vl) pose front-end, headless, CUDA 11.8, sm_86
# (same as slam_bench/algos/droidslam). Build: docker build -t video2metashape-droid:latest droid/
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9+PTX" \
    FORCE_CUDA=1 \
    MAX_JOBS=16 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-dev git wget ca-certificates ninja-build \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade pip setuptools wheel && \
    pip3 install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118 && \
    pip3 install numpy==1.26.4 scipy tqdm pyyaml opencv-python-headless==4.10.0.84 \
                 matplotlib tensorboard gdown

# Pinned DROID-SLAM commit (2025-05-04) with submodules (lietorch, pytorch_scatter, eigen)
ARG DROID_COMMIT=2dfd39f0dcad44012ca7bbb8aa70b55edbfa9c99
RUN git clone https://github.com/princeton-vl/DROID-SLAM.git /opt/DROID-SLAM && \
    cd /opt/DROID-SLAM && git checkout ${DROID_COMMIT} && \
    git submodule update --init --recursive

WORKDIR /opt/DROID-SLAM
# lietorch hard-codes gencodes up to sm_75: build sm_80/86/89 (A100, RTX 30xx/A5000, RTX 40xx)
# plus PTX so newer GPUs can JIT-compile
RUN sed -i "s/'-gencode=arch=compute_60,code=sm_60',/'-gencode=arch=compute_80,code=sm_80', '-gencode=arch=compute_86,code=sm_86', '-gencode=arch=compute_89,code=sm_89', '-gencode=arch=compute_89,code=compute_89',/; \
            /compute_6[1-9],code\|compute_7[0-9],code/d" thirdparty/lietorch/setup.py && \
    grep -n gencode thirdparty/lietorch/setup.py && \
    pip3 install --no-build-isolation ./thirdparty/lietorch && \
    pip3 install --no-build-isolation ./thirdparty/pytorch_scatter && \
    pip3 install --no-build-isolation -e .

# Weights (Google Drive id from tools/download_model.sh)
RUN gdown 1PpqVt1H4maBa_GbPJp4NwxRsd9jk-elh -O /opt/DROID-SLAM/droid.pth && \
    chmod -R a+rX /opt/DROID-SLAM && ls -la /opt/DROID-SLAM/droid.pth && \
    python3 -c "import torch; sd=torch.load('/opt/DROID-SLAM/droid.pth', map_location='cpu'); print(len(sd), 'tensors')"

COPY run_droid.py /opt/run_droid.py
ENV HOME=/tmp MPLCONFIGDIR=/tmp
ENTRYPOINT ["python3", "/opt/run_droid.py"]
