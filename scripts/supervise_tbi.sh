#!/bin/bash
# Supervisor: keep ds005114 (sub-acute mTBI vs Control, DPX task) streaming
# preprocessing alive until a full pass completes, then run the frozen probe
# once. Restarts reuse completed npz (the script skips existing subjects), so a
# crash costs only the in-flight subject.
cd /Users/daxu/software/bci-fm || exit 1
EXPECT=91
MAX_RESTARTS=25
LOG=logs/tbi_all.log

count_npz() { ls data/processed_unified/*_tbi.npz 2>/dev/null | wc -l | tr -d ' '; }

pass_done() {
  # a "DONE <n> subjects" line from the CURRENT run (after last launch marker)
  awk '/^\[LAUNCH/{last=NR} /^DONE/{d=NR} END{exit (d>last)?0:1}' "$LOG" 2>/dev/null
}

restarts=0
while [ "$restarts" -le "$MAX_RESTARTS" ]; do
  n=$(count_npz)
  echo "=== SUPERVISOR check $(date +%H:%M:%S) npz=$n/$EXPECT restarts=$restarts ===" >> logs/tbi_supervisor.log
  if [ "$n" -ge "$EXPECT" ]; then break; fi
  # if job currently running, wait for it
  if pgrep -f "process_ds005114_stream.py" >/dev/null 2>&1; then
    sleep 60; continue
  fi
  # job not running -> did its last pass complete (DONE after last launch)?
  if pass_done; then
    echo "=== last pass printed DONE, npz=$n ===" >> logs/tbi_supervisor.log
    break
  fi
  # else restart
  if [ "$n" -ge 1 ] && [ "$restarts" -ge "$MAX_RESTARTS" ]; then break; fi
  echo "[LAUNCH $(date +%H:%M:%S) restart=$restarts npz=$n]" >> "$LOG"
  nohup python3 scripts/process_ds005114_stream.py --max-win 180 >> "$LOG" 2>&1 &
  echo "restarted pid $! (restart $restarts)" >> logs/tbi_supervisor.log
  restarts=$((restarts+1))
  sleep 30
done

echo "=== PREPROC PASS END $(date +%H:%M:%S) npz=$(count_npz) ===" >> logs/tbi_supervisor.log
python3 src/probe_tbi.py --folds 5 --tag tbi_probe --clf mlp > logs/tbi_probe.log 2>&1
echo "=== PROBE DONE $(date +%H:%M:%S) ===" >> logs/tbi_supervisor.log
tail -3 logs/tbi_probe.log >> logs/tbi_supervisor.log
