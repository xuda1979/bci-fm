#!/bin/bash
# Supervisor: keep ds008875 (resting-state EEG, Parkinson's Disease vs Control)
# streaming preprocessing alive until a full pass completes, then run the
# frozen probe once (mlp, then lr). Restarts reuse completed npz (the script
# skips existing subjects), so a crash costs only the in-flight subject.
cd /Users/daxu/software/bci-fm || exit 1
EXPECT=234
MAX_RESTARTS=25
LOG=logs/pd875_all.log

count_npz() { ls data/processed_unified/*_parkinson875.npz 2>/dev/null | wc -l | tr -d ' '; }

pass_done() {
  # a "DONE <n> subjects" line from the CURRENT run (after last launch marker)
  awk '/^\[LAUNCH/{last=NR} /^DONE/{d=NR} END{exit (d>last)?0:1}' "$LOG" 2>/dev/null
}

restarts=0
while [ "$restarts" -le "$MAX_RESTARTS" ]; do
  n=$(count_npz)
  echo "=== PD875 check $(date +%H:%M:%S) npz=$n/$EXPECT restarts=$restarts ===" >> logs/pd875_supervisor.log
  if [ "$n" -ge "$EXPECT" ]; then break; fi
  # if job currently running, wait for it
  if pgrep -f "process_ds008875_stream.py" >/dev/null 2>&1; then
    sleep 60; continue
  fi
  # job not running -> did its last pass complete (DONE after last launch)?
  if pass_done; then
    echo "=== last pass printed DONE, npz=$n ===" >> logs/pd875_supervisor.log
    break
  fi
  # else restart
  if [ "$n" -ge 1 ] && [ "$restarts" -ge "$MAX_RESTARTS" ]; then break; fi
  echo "[LAUNCH $(date +%H:%M:%S) restart=$restarts npz=$n]" >> "$LOG"
  nohup python3 scripts/process_ds008875_stream.py --max-win 180 >> "$LOG" 2>&1 &
  echo "restarted pid $! (restart $restarts)" >> logs/pd875_supervisor.log
  restarts=$((restarts+1))
  sleep 30
done

echo "=== PD875 PREPROC PASS END $(date +%H:%M:%S) npz=$(count_npz) ===" >> logs/pd875_supervisor.log
python3 src/probe_parkinson.py --suffix "*_parkinson875.npz" --folds 5 --tag parkinson875_probe --clf mlp > logs/pd875_probe.log 2>&1
echo "=== MLP probe done $(date +%H:%M:%S) ===" >> logs/pd875_supervisor.log
python3 src/probe_parkinson.py --suffix "*_parkinson875.npz" --folds 5 --tag parkinson875_probe_lr --clf lr >> logs/pd875_probe.log 2>&1
echo "=== LR probe done $(date +%H:%M:%S) ===" >> logs/pd875_supervisor.log
tail -3 logs/pd875_probe.log >> logs/pd875_supervisor.log
