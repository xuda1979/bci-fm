#!/usr/bin/env bash
# Setup bci-fm on an ASI box: download payload parts from oss, reassemble, extract.
# Usage (inside box): bash scripts/asi_setup.sh
set -euo pipefail

ROOT=/root/work/bci-fm
mkdir -p "$ROOT"
cd "$ROOT"

echo "=== downloading payload parts ==="
mc cp oss/jtdlp-21b4208dde424e96b159362ef49c9c96/bci-fm/bci_fm_payload.tar.gz.manifest ./payload.manifest
N_PARTS=$(head -1 payload.manifest | tr -d '[:space:]')
TOTAL_BYTES=$(sed -n 2p payload.manifest | tr -d '[:space:]')
echo "expecting $N_PARTS parts, $TOTAL_BYTES bytes"

for i in $(seq -f "%03g" 0 $((N_PARTS-1))); do
  if [ -f "payload.part$i" ]; then echo "part$i cached"; continue; fi
  mc cp "oss/jtdlp-21b4208dde424e96b159362ef49c9c96/bci-fm/bci_fm_payload.tar.gz.part$i" "payload.part$i"
  echo "part$i downloaded"
done

echo "=== reassembling ==="
cat payload.part* > bci_fm_payload.tar.gz
ACTUAL=$(stat -c%s bci_fm_payload.tar.gz)
echo "assembled $ACTUAL bytes (expected $TOTAL_BYTES)"
[ "$ACTUAL" = "$TOTAL_BYTES" ] || { echo "SIZE MISMATCH"; exit 1; }

echo "=== extracting ==="
tar xzf bci_fm_payload.tar.gz
ls -la src/ models/ | head -10

echo "=== cleanup parts ==="
rm -f payload.part* payload.manifest bci_fm_payload.tar.gz

echo "=== python deps ==="
pip install -q braindecode==1.3.1 mne safetensors scikit-learn einops 2>&1 | tail -2

echo "=== verify ==="
python3 -c "
import torch, torch_npu
print('npu available:', torch.npu.is_available(), 'count:', torch.npu.device_count())
from braindecode.models import CBraMod
import glob
n = len(glob.glob('data/processed/S*_19ch.npz'))
print(f'{n} MI files OK')
from safetensors.torch import load_file
sd = load_file('models/model.safetensors')
print(f'{len(sd)} pretrained tensors OK')
"
echo "=== SETUP COMPLETE ==="
