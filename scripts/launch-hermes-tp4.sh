#!/usr/bin/env bash
# Hermes multi-agent Ergo 1.1T (Mia 2.50 bpw EXL3 + K=7 DSpark) launcher for 4x DGX Spark.
# Usage: ./scripts/launch-hermes-tp4.sh <0|1|2|3>   (workers 3, 2, 1 first, then head 0)
#
# Env overrides:
#   SPARK_ERGO_PROFILE  default: tp4-hermes-exl3-250
#   SPARK_ERGO_NODES    default: <repo>/config/nodes.hermes-4x-spark.json
#   SPARK_ERGO_IMAGE    pre-staged image reference (prefer a verified local digest)
#   SPARK_ERGO_API_HOST optional private IPv4 bind address on rank 0 (default: loopback)
#   SPARK_ERGO_DRY_RUN  set to 1 to print the local command without touching Docker or caches
set -euo pipefail

if [[ $# -ne 1 ]] || [[ ! "$1" =~ ^[0-3]$ ]]; then
  echo "Usage: $0 <0|1|2|3>" >&2
  exit 2
fi

case "${SPARK_ERGO_DRY_RUN:-0}" in
  0|1) ;;
  *) echo "SPARK_ERGO_DRY_RUN must be 0 or 1" >&2; exit 2 ;;
esac

RANK="$1"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${SPARK_ERGO_PROFILE:-tp4-hermes-exl3-250}"
NODES="${SPARK_ERGO_NODES:-$HERE/config/nodes.hermes-4x-spark.json}"
IMAGE="${SPARK_ERGO_IMAGE:-spark-ergo-exl3:dev}"
CMD="$(
  python3 - "$HERE" "$PROFILE" "$NODES" "$IMAGE" "$RANK" <<'PY'
from ipaddress import IPv4Address
import os
import sys
from pathlib import Path

repo_root, profile, nodes_path, image, rank_s = sys.argv[1:]
sys.path.insert(0, repo_root)

from spark_ergo.config import load_cluster_config, load_json
from spark_ergo.render import render_rank_command

cfg = load_cluster_config(Path(repo_root) / "config" / "cluster.json")
nodes_cfg = load_json(Path(nodes_path))
if rank_s == "0" and "SPARK_ERGO_API_HOST" in os.environ:
    host = IPv4Address(os.environ["SPARK_ERGO_API_HOST"])
    if host.is_unspecified or host.is_multicast or host.is_reserved or host.is_global:
        raise SystemExit("Use a private unicast or loopback API address")
    cfg["profiles"][profile]["api_host"] = str(host)
rendered = render_rank_command(cfg, nodes_cfg, profile, rank=int(rank_s), image=image)
print(rendered["shell"])
PY
)"

if [[ "${SPARK_ERGO_DRY_RUN:-0}" == 1 ]]; then
  printf '%s\n' "$CMD"
  exit 0
fi

# Docker atomically rejects a name collision. Never remove a serving rank on a retry.
mkdir -p "$HOME/.cache/huggingface" "$HOME/spark-ergo-cache"
echo "[spark-ergo] launching rank ${RANK} (${PROFILE}, image=${IMAGE})..."
exec bash -c "$CMD"
