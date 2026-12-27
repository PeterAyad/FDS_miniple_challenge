#!/usr/bin/env bash
# One-time setup on the vast.ai instance for the track-d-l2-only run.
set -euo pipefail
cd /root

echo "=== [1/6] conda python3.12 env ==="
if ! conda env list | grep -q py312; then
  conda create -y -n py312 python=3.12
fi
export PYTHON_BIN=/opt/conda/envs/py312/bin/python
$PYTHON_BIN --version

echo "=== [2/6] clone repo from uploaded bundle + branch ==="
if [[ ! -d miniple ]]; then
  git clone /root/l2only.bundle miniple
fi
cd miniple
git checkout track-d-l2-only
git rev-parse HEAD

echo "=== [3/6] install environment ==="
PYTHON_BIN=$PYTHON_BIN bash scripts/install.sh
source .venv/bin/activate
python -m pip freeze > environment.txt
nvidia-smi

echo "=== [4/6] CPU checks ==="
python3 scripts/check_starter.py
python3 scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v 2>&1 | tail -5

echo "=== [5/6] download prepared 3B data ==="
python scripts/download_data.py
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
python train.py --data-dir data/ultrafineweb_3b --validate-data-only

echo "=== [6/6] setup complete ==="
echo SETUP_OK
