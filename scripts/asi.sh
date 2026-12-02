#!/usr/bin/env bash
# Run a shell command on an ASI box via the Huanxin daemon transport.
# Usage: ./scripts/asi.sh ASI1 "command" [wait_ms]
set -euo pipefail
ENV_NAME="${1:?usage: asi.sh ASI1|ASI2|ASI3 \"command\" [wait_ms]}"
COMMAND="${2:?missing command}"
WAIT_MS="${3:-120000}"

cd /Users/daxu/independent_papers/itrf_paper/browser-automation
exec node huanxin_shell_exec.js "$ENV_NAME" --command "$COMMAND" --wait-ms "$WAIT_MS"
