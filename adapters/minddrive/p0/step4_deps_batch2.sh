#!/usr/bin/env bash
set -euxo pipefail
PIP=/opt/conda/envs/md/bin/pip
$PIP install -q "numpy==1.23.0" \
  cython addict packaging six pycocotools prettytable terminaltables \
  nuscenes-devkit tensorboard scikit-learn open3d networkx ipython \
  casadi torchmetrics "motmetrics==1.1.3" "trimesh==2.35.39" similaritymeasures \
  "laspy==2.5.0" "lazrs==0.5.3" "py-trees==0.8.3" simple_watchdog_timer \
  tabulate ephem dictor h5py loguru cityscapesscripts imagecorruptions \
  lyft_dataset_sdk SentencePiece descartes plyfile
$PIP install -q \
  "matplotlib==3.5.3" "seaborn==0.13.2" \
  "gym==0.26.2" "gymnasium==0.29.1" "pygame==2.6.1" \
  "stable-baselines3==2.2.1" "pyzmq==27.1.0"
echo "===BATCH2 DONE==="
