# D44 container-native measurement image.  The build context is produced only
# by rebuild_measurement_image.sh: ``minddrive`` and ``overdrive`` are clean Git
# snapshots, never a host bind mount.  Data/checkpoints arrive only as readonly
# runtime mounts.
FROM nvidia/cuda@sha256:94fd755736cb58979173d491504f0b573247b1745250249415b07fefc738e41f

ARG MINICONDA_URL=https://repo.anaconda.com/miniconda/Miniconda3-py311_26.5.3-2-Linux-x86_64.sh
ARG MINICONDA_SHA256=cdca3dd8440759bb87c60b227e26946263fe2856b30b2bcfdd964c38254fb8eb

ENV DEBIAN_FRONTEND=noninteractive
# nsight-systems-2022.4.2 is the nsys that ships with CUDA 11.8; it is required
# by avh microscope mode (D52) and comes from the base image's pinned NVIDIA
# CUDA apt repo, so production and microscope share one measurement image.
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates wget libxcb1 libgl1 libglib2.0-0 nsight-systems-2022.4.2 && \
    rm -rf /var/lib/apt/lists/*
RUN wget -q "$MINICONDA_URL" -O /tmp/miniconda.sh && \
    echo "$MINICONDA_SHA256  /tmp/miniconda.sh" | sha256sum -c - && \
    bash /tmp/miniconda.sh -b -p /opt/conda && rm /tmp/miniconda.sh

COPY minddrive /opt/MindDrive
COPY overdrive /opt/OverDrive
COPY carla_pythonapi /opt/carla_pythonapi
ENV PYTHONPATH=/opt/MindDrive:/opt/MindDrive/rl_projects:/opt/MindDrive/rl_projects/scenario_runner:/opt/carla_pythonapi

# Python 3.8 is exclusively the released MindDrive runtime.  This is the D42
# clean rebuild path, including the flash-attn SHA hard gate and MindDrive's own
# mmcv CUDA build.
RUN CONDA=/opt/conda MINDDRIVE_ROOT=/opt/MindDrive MINDDRIVE_GPU_SMOKE=0 MINDDRIVE_BUILD_EXTENSIONS=0 \
      bash /opt/OverDrive/adapters/minddrive/p0/container_build_stageA_v2.sh
RUN bash /opt/OverDrive/adapters/minddrive/p0/step4_deps.sh && \
    bash /opt/OverDrive/adapters/minddrive/p0/step4_deps_batch2.sh && \
    /opt/conda/envs/md/bin/pip install -q carla==0.9.15 && \
    /opt/conda/envs/md/bin/pip install --no-deps /opt/OverDrive/harness/sdk

# Python 3.11 is isolated for avh core/finalize.  It shares the PID namespace
# with (but never imports) the Python 3.8 MindDrive adapter.
RUN /opt/conda/bin/conda create -y -p /opt/conda/envs/avh \
      -c conda-forge --override-channels python=3.11 && \
    /opt/conda/envs/avh/bin/pip install --no-cache-dir -r \
      /opt/OverDrive/adapters/minddrive/measurement/core_py311_lock.txt && \
    /opt/conda/envs/avh/bin/pip install --no-deps \
      /opt/OverDrive/harness/sdk /opt/OverDrive/harness/core

WORKDIR /opt/OverDrive
CMD ["bash"]
