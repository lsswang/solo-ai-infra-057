#!/usr/bin/env bash
# 一键验收：生成 artifacts/acceptance_report.json 与全部证据。
set -euo pipefail
cd "$(dirname "$0")/.."
export COREVEIN_TORCH_THREADS="${COREVEIN_TORCH_THREADS:-1}"
exec python3 run_acceptance.py "$@"
