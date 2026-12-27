#!/usr/bin/env bash
set -uo pipefail
cd /root/miniple
export PYTHON_BIN=/opt/conda/envs/py312/bin/python

echo "=== install env ==="
PYTHON_BIN=$PYTHON_BIN bash scripts/install.sh
source .venv/bin/activate
python -m pip freeze > environment.txt

echo "=== cpu checks ==="
python3 scripts/check_starter.py || echo "check_starter FAILED"
python3 scripts/verify_artifacts.py --checkpoints none || echo "verify_artifacts FAILED"
python -m unittest discover -s tests 2>&1 | tail -3

echo "=== download data ==="
python scripts/download_data.py || echo "download_data FAILED"
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256) || echo "sha256 FAILED"
python train.py --data-dir data/ultrafineweb_3b --validate-data-only || echo "validate-data-only FAILED"

echo "=== setup2 done ==="
echo SETUP2_OK
