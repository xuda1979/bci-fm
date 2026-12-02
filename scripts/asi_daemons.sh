#!/usr/bin/env bash
# Restart all ASI daemons cleanly.
set -uo pipefail
cd /Users/daxu/software/quantum-gpt/browser-automation

for env in ASI1 ASI2 ASI3; do
  pidfile="/tmp/huanxin-daemon-${env}.pid"
  if [ -f "$pidfile" ]; then
    pid=$(cat "$pidfile" 2>/dev/null)
    [ -n "$pid" ] && kill "$pid" 2>/dev/null
    rm -f "$pidfile"
  fi
done
sleep 3
pkill -f "huanxin_browser_daemon" 2>/dev/null
sleep 3

for env in ASI1 ASI2 ASI3; do
  rm -f "/tmp/huanxin-daemon-${env}.pid" "/tmp/huanxin-daemon-${env}.port"
  nohup node huanxin_browser_daemon.js --env "$env" > "/tmp/huanxin-daemon-${env}.log" 2>&1 &
  echo "started $env pid=$!"
  sleep 12
done

echo "waiting for ready..."
for i in $(seq 1 30); do
  ok=0
  for env in ASI1 ASI2 ASI3; do
    port=$(cat "/tmp/huanxin-daemon-${env}.port" 2>/dev/null)
    if [ -n "$port" ]; then
      state=$(curl -s -m 3 "http://127.0.0.1:${port}/health" 2>/dev/null | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['ready'])" 2>/dev/null)
      [ "$state" = "True" ] && ok=$((ok+1))
    fi
  done
  echo "  [$i] $ok/3 ready"
  [ "$ok" = "3" ] && break
  sleep 10
done
