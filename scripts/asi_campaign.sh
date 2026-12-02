#!/usr/bin/env bash
# NPU campaign runner for bci-fm on ASI boxes.
# Each box runs this; jobs are sharded by fold across NPUs.
# Usage: bash scripts/asi_campaign.sh <campaign-name> [npu_count]
set -euo pipefail
cd /root/work/bci-fm

CAMPAIGN="${1:?campaign name required}"
N_NPU="${2:-8}"

mkdir -p results logs

run_fold () {
  local npu=$1 fold=$2 extra=$3
  echo "[campaign $CAMPAIGN] fold $fold on NPU $npu: $extra"
  ASCEND_RT_VISIBLE_DEVICES=$npu \
  python3 src/mtl.py --folds 4 --test-subjects 27 --epochs 40 \
    --fold-only $fold $extra \
    --tag "${CAMPAIGN}_fold${fold}" \
    > "logs/${CAMPAIGN}_fold${fold}.log" 2>&1
}

case "$CAMPAIGN" in
  # Baseline reproduction of best config (mi+exec+EA) on NPU, 40 epochs
  mtl_npu_base)
    for f in 1 2 3 4; do
      run_fold $(( (f-1) % N_NPU )) $f "--align 1 --use-exec 1 --use-rest 0" &
    done
    wait
    ;;
  # + augmentation + label smoothing + discriminative LR
  mtl_npu_aug)
    for f in 1 2 3 4; do
      run_fold $(( (f-1) % N_NPU )) $f "--align 1 --use-exec 1 --use-rest 0 --aug 1 --label-smoothing 0.1 --backbone-lr 3e-4" &
    done
    wait
    ;;
  # Full multi-task (mi+exec+rest) with augmentation
  mtl_npu_full_aug)
    for f in 1 2 3 4; do
      run_fold $(( (f-1) % N_NPU )) $f "--align 1 --use-exec 1 --use-rest 1 --aug 1 --label-smoothing 0.1 --backbone-lr 3e-4" &
    done
    wait
    ;;
  # k-shot calibration arm (runs on top of base config)
  mtl_npu_kshot)
    for f in 1 2 3 4; do
      run_fold $(( (f-1) % N_NPU )) $f "--align 1 --use-exec 1 --use-rest 0 --calibrate-k 4" &
    done
    wait
    ;;
  *)
    echo "unknown campaign $CAMPAIGN"
    exit 1
    ;;
esac

echo "=== merging fold results ==="
python3 - <<'PY'
import json, glob, os
for pattern in sorted(glob.glob("results/finetune_*_fold*.json")):
    print("fold file:", pattern)
PY
echo "campaign $CAMPAIGN complete"
