#!/bin/bash
# Supervisor: keep ds004000 streaming preprocessing alive until a full pass
# completes, then run the sz probe once. Restarts reuse completed npz (the
# script skips existing subjects), so a crash costs only the in-flight subject.
cd /Users/daxu/software/bci-fm || exit 1
EXPECT=43
MAX_RESTARTS=25
LOG=logs/sz_all.log

count_npz() { ls data/processed_unified/*_sz.npz 2>/dev/null | wc -l | tr -d ' '; }

pass_done() {
  # a "DONE <n> subjects" line from the CURRENT run (after last launch marker)
  local launcher=$1
  awk -v L="$launcher" '/^\[LAUNCH/{last=NR} /^DONE/{d=NR} END{exit (d>last)?0:1}' "$LOG" 2>/dev/null
}

restarts=0
while [ "$restarts" -le "$MAX_RESTARTS" ]; do
  n=$(count_npz)
  echo "=== SUPERVISOR check $(date +%H:%M:%S) npz=$n/$EXPECT restarts=$restarts ===" >> logs/sz_supervisor.log
  if [ "$n" -ge "$EXPECT" ]; then break; fi
  # if job currently running, wait for it
  if pgrep -f "process_ds004000_stream.py" >/dev/null 2>&1; then
    sleep 60; continue
  fi
  # job not running -> did its last pass complete (DONE after last launch)?
  if pass_done x; then
    echo "=== last pass printed DONE, npz=$n ===" >> logs/sz_supervisor.log
    break
  fi
  # else restart with hardened code
  if [ "$n" -ge 1 ] && [ "$restarts" -ge "$MAX_RESTARTS" ]; then break; fi
  echo "[LAUNCH $(date +%H:%M:%S) restart=$restarts npz=$n]" >> "$LOG"
  nohup python3 scripts/process_ds004000_stream.py --max-win 180 >> "$LOG" 2>&1 &
  echo "restarted pid $! (restart $restarts)" >> logs/sz_supervisor.log
  restarts=$((restarts+1))
  sleep 30
done

echo "=== PREPROC PASS END $(date +%H:%M:%S) npz=$(count_npz) ===" >> logs/sz_supervisor.log
python3 src/probe_sz.py --folds 5 --tag sz_probe --clf mlp > logs/sz_probe.log 2>&1
echo "=== PROBE DONE $(date +%H:%M:%S) ===" >> logs/sz_supervisor.log
tail -3 logs/sz_probe.log >> logs/sz_supervisor.log
