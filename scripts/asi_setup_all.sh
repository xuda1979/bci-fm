#!/usr/bin/env bash
# One-shot background setup on a box: extract payload (if needed), install deps, verify NPU.
# Runs detached on the box; results in /root/work/bci-fm/setup.log
# Usage: bash scripts/asi_setup_all.sh ASI1
set -euo pipefail
ENV_NAME="${1:?usage: asi_setup_all.sh ASI1|ASI2|ASI3}"

./scripts/asi.sh "$ENV_NAME" 'bash -c "
cat > /root/work/bci-fm/setup_worker.sh <<'\''EOS'\''
#!/usr/bin/env bash
set -uo pipefail
cd /root/work/bci-fm
echo \"=== \$(date) setup start on \$(hostname) ===\"
if [ ! -f bci_fm_payload.tar.gz ] && ! ls payload.part* >/dev/null 2>&1; then
  echo \"downloading parts...\"
  for i in \$(seq -f \"%03g\" 0 12); do
    mc cp \"oss/jtdlp-21b4208dde424e96b159362ef49c9c96/bci-fm/bci_fm_payload.tar.gz.part\$i\" \"payload.part\$i\" 2>&1 | tail -1
  done
  cat payload.part* > bci_fm_payload.tar.gz
fi
if [ -f bci_fm_payload.tar.gz ]; then
  echo \"extracting...\"
  tar xzf bci_fm_payload.tar.gz 2>&1 | grep -v provenance | head -3
fi
echo \"installing python deps...\"
pip install braindecode==1.3.1 mne safetensors scikit-learn einops --progress-bar off 2>&1 | tail -3
echo \"verify:\"
python3 -c \"
import torch, torch_npu
print(\\\"npu_count:\\\", torch.npu.device_count())
from braindecode.models import CBraMod
import glob
print(\\\"MI files:\\\", len(glob.glob(\\\"data/processed/S*_19ch.npz\\\")))
from safetensors.torch import load_file
print(\\\"tensors:\\\", len(load_file(\\\"models/model.safetensors\\\")))
\"
rm -f payload.part* payload.manifest
echo \"=== SETUP COMPLETE \$(date) ===\"
EOS
chmod +x /root/work/bci-fm/setup_worker.sh
nohup bash /root/work/bci-fm/setup_worker.sh > /root/work/bci-fm/setup.log 2>&1 &
echo LAUNCHED
"' 120000
