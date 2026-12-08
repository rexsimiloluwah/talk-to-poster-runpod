#!/usr/bin/env bash
# Zero-touch start on a fresh pod: install, prefetch models, serve.
# runpod_utils.py deploy runs this at boot; logs go to /workspace/bootstrap.log.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/setup.sh
bash scripts/download_models.sh
bash scripts/start.sh
