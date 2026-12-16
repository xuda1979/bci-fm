#!/bin/bash
# Supervisor: keep the CHB-MIT full-corpus expansion (12 -> 24 subjects)
# alive until every subject has {subj}_seizure.npz, then run the LOSO seizure
# probes (mlp + lr) on the 24-subject corpus once. Restarts reuse completed
# npz (the expander skips existing subjects), so a crash costs only the
# in-flight subject's download.
cd /Users/daxu/software/bci-fm || exit 1
EXPECT=24
MAX_RESTARTS=25
LOG=logs/chbexp_all.log

count_npz() { ls data/processed_unified/chb*_seizure.npz 2>/dev/null | wc -l | tr -d ' '; }

pass_done() {
  awk '/^\[LAUNCH/{last=NR} /^CHBEXP COMPLETE/{d=NR} END{exit (d>last)?0:1}' "$LOG" 2>/dev/null
}

restarts=0
while [ "$restarts" -le "$MAX_RESTARTS" ]; do
  n=$(count_npz)
  echo "=== CHBEXP supervisor $(date +%H:%M:%S) chb_npz=$n/$EXPECT restarts=$restarts ===" >> logs/chbexp_supervisor.log
  if [ "$n" -ge "$EXPECT" ]; then break; fi
  # if job currently running, wait for it
  if pgrep -f "expand_chbmit_stream.py" >/dev/null 2>&1; then
    sleep 60; continue
  fi
  # job not running -> did its last pass complete?
  if pass_done; then
    echo "=== last pass printed CHBEXP COMPLETE, npz=$n ===" >> logs/chbexp_supervisor.log
    break
  fi
  # else restart
  if [ "$n" -ge 1 ] && [ "$restarts" -ge "$MAX_RESTARTS" ]; then break; fi
  echo "[LAUNCH $(date +%H:%M:%S) restart=$restarts npz=$n]" >> "$LOG"
  nohup python3 scripts/expand_chbmit_stream.py >> "$LOG" 2>&1 &
  echo "restarted pid $! (restart $restarts)" >> logs/chbexp_supervisor.log
  restarts=$((restarts+1))
  sleep 30
done

echo "=== CHBEXP PREPROC PASS END $(date +%H:%M:%S) npz=$(count_npz) ===" >> logs/chbexp_supervisor.log
python3 src/probe_seizure.py --tag seizure_probe24 --clf mlp > logs/seizure_probe24.log 2>&1
echo "=== MLP probe done $(date +%H:%M:%S) ===" >> logs/chbexp_supervisor.log
python3 src/probe_seizure.py --tag seizure_probe24_lr --clf lr >> logs/seizure_probe24.log 2>&1
echo "=== LR probe done $(date +%H:%M:%S) ===" >> logs/chbexp_supervisor.log
tail -3 logs/seizure_probe24.log >> logs/chbexp_supervisor.log
