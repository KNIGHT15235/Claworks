#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/.venv-verl/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "[data] Python not found: $PYTHON" >&2
  echo "[data] run: bash scripts/setup_env.sh" >&2
  exit 1
fi

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

"$PYTHON" -m train.tasks --root data/batches

"$PYTHON" scripts/build_sft.py \
  --batch data/batches/sft \
  --out data/sft/v2 \
  --val-every 10

"$PYTHON" scripts/build_grpo.py \
  --batch data/batches/rl \
  --out data/rl/v2 \
  --rollout-root data/rollouts_verl \
  --val-every 10

echo "[data] generated:"
echo "  data/sft/v2/train.parquet"
echo "  data/sft/v2/val.parquet"
echo "  data/rl/v2/train.parquet"
echo "  data/rl/v2/val.parquet"
echo "  held-out evaluation uses data/batches/eval/manifest.json directly"
