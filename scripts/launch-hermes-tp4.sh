#!/usr/bin/env bash
# Hermes multi-agent Ergo 1.1T (Mia 2.50 bpw EXL3 + K=7 DSpark) launcher for 4x DGX Spark.
# Usage: ./scripts/launch-hermes-tp4.sh <0|1|2|3>   (workers 3, 2, 1 first, then head 0 on spark3)
#
# Env overrides:
#   SPARK_ERGO_PROFILE  default: tp4-hermes-exl3-250
#   SPARK_ERGO_NODES    default: <repo>/config/nodes.hermes-4x-spark.json
#   SPARK_ERGO_IMAGE    default: spark-ergo-exl3:dev
set -euo pipefail

if [[ $# -ne 1 ]] || [[ ! "$1" =~ ^[0-3]$ ]]; then
  echo "Usage: $0 <0|1|2|3>" >&2
  exit 2
fi

RANK="$1"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${SPARK_ERGO_PROFILE:-tp4-hermes-exl3-250}"
NODES="${SPARK_ERGO_NODES:-$HERE/config/nodes.hermes-4x-spark.json}"
IMAGE="${SPARK_ERGO_IMAGE:-spark-ergo-exl3:dev}"
CONTAINER="spark-ergo-r${RANK}"

mkdir -p "$HOME/.cache/huggingface" "$HOME/spark-ergo-cache"

# Stop any stale container for this rank before launching.
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

CMD="$(
  python3 - "$HERE" "$PROFILE" "$NODES" "$IMAGE" "$RANK" <<'PY'
import json
import sys
from pathlib import Path

repo_root, profile, nodes_path, image, rank_s = sys.argv[1:]
sys.path.insert(0, repo_root)

from spark_ergo.config import load_cluster_config, load_json
from spark_ergo.render import render_rank_command

cfg = load_cluster_config(Path(repo_root) / "config" / "cluster.json")
nodes_cfg = load_json(Path(nodes_path))
rendered = render_rank_command(cfg, nodes_cfg, profile, rank=int(rank_s), image=image)
print(rendered["shell"])
PY
)"

echo "[spark-ergo] launching rank ${RANK} (${PROFILE}, image=${IMAGE})..."
exec bash -c "$CMD"
