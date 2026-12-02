#!/usr/bin/env bash
# Bootstrap bci-fm on an ASI box: extract payload, install deps, verify NPU training.
# Run from /root/work/bci-fm after payload extraction.
set -euo pipefail
cd /root/work/bci-fm

echo "=== 1. python deps ==="
pip install -q --no-deps braindecode==1.3.1 2>/dev/null || pip install -q braindecode
pip install -q mne safetensors scikit-learn einops

echo "=== 2. verify imports ==="
python3 -c "
import torch
print('torch:', torch.__version__)
try:
    import torch_npu
    print('torch_npu:', torch_npu.__version__)
    print('npu available:', torch.npu.is_available())
    print('npu count:', torch.npu.device_count())
except ImportError:
    print('torch_npu NOT AVAILABLE')
from braindecode.models import CBraMod
print('CBraMod import OK')
from safetensors.torch import load_file
print('safetensors OK')
"

echo "=== 3. data check ==="
python3 -c "
import numpy as np, glob
n = glob.glob('data/processed/S*_19ch.npz')
r = glob.glob('data/processed/S*_rest_*.npz')
print(f'{len(n)} MI files, {len(r)} rest files')
d = np.load(n[0])
print('sample X shape:', d['X'].shape, 'y:', d['y'].shape)
"

echo "=== 4. weights check ==="
python3 -c "
from safetensors.torch import load_file
sd = load_file('models/model.safetensors')
print('pretrained tensors:', len(sd))
"

echo "=== BOOTSTRAP DONE ==="
