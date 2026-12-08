#!/usr/bin/env bash
# (Re)start the app in the background and print its public URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"

bash scripts/stop.sh > /dev/null
nohup python app.py > app.log 2>&1 &
echo $! > app.pid

port=$(python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['app']['port'])")
echo "App starting (pid $(cat app.pid)). Logs: tail -f $(pwd)/app.log"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "Public URL: https://${RUNPOD_POD_ID}-${port}.proxy.runpod.net"
fi
