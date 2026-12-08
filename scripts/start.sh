#!/usr/bin/env bash
# (Re)start the app in the background and print its public URL.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"

# SSH sessions don't see the env Runpod injects (RUNPOD_POD_ID, RUNPOD_DC_ID,
# the pod's own RUNPOD_API_KEY); load it so the Runpod Live tab can use it
if [ -f /etc/rp_environment ]; then
  set +u
  . /etc/rp_environment
  set -u
fi

bash scripts/stop.sh > /dev/null
nohup python app.py > app.log 2>&1 < /dev/null &
echo $! > app.pid

port=$(python -c "import yaml; print(yaml.safe_load(open('config.yaml'))['app']['port'])")
echo "App starting (pid $(cat app.pid)). Logs: tail -f $(pwd)/app.log"
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "Public URL: https://${RUNPOD_POD_ID}-${port}.proxy.runpod.net"
fi
