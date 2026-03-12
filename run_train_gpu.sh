#!/bin/bash

cd /storage1/fs1/ftom/Active/Ouyang/cluster_learning/mini_project || exit 1

echo "Job started on: $(hostname)"
echo "Working directory: $(pwd)"
echo "Date: $(date)"

nvidia-smi

/storage1/fs1/ftom/Active/Ouyang/anaconda3/envs/mini_torch/bin/python -c "import torch; print('torch:', torch.__version__); print('cuda available:', torch.cuda.is_available()); print('gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')"

/storage1/fs1/ftom/Active/Ouyang/anaconda3/envs/mini_torch/bin/python src/train.py

echo "Job finished on: $(date)"
