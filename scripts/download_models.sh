#!/usr/bin/env bash
# Prefetch every model in config.yaml, in parallel, onto the persistent volume.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"

models=$(python -c "import yaml; print(' '.join(m['id'] for m in yaml.safe_load(open('config.yaml'))['models'].values()))")
for model in $models; do
  echo "Downloading $model"
  python -c "from huggingface_hub import snapshot_download; snapshot_download('$model')" &
done
wait
echo "All models cached in $HF_HOME"
