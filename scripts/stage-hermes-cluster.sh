#!/usr/bin/env bash
# Stage spark-ergo on all 4 DGX Sparks for the `ergo-vllm` spark-lane (tp4-hermes-exl3-250):
#   1. Sync repo to ~/recipe-db/spark-ergo on spark1..4
#   2. Build docker image spark-ergo-exl3:dev on spark1..4 (in parallel)
#   3. Shard /var/tmp/models/hf-ergo/Ergo-1.1T-EXL3 -> /var/tmp/models/ergo-exl3-2.50bpw-tp4/rank-<r>
#      (only the rank owned by each Spark is needed locally; ~127 GiB/node)
#   4. Download HawkBearPig/Ergo-dspark-EXL3-4bit -> /var/tmp/models/ergo-dspark-exl3-4bit (~1.8 GiB)
#
# Safe to run from mac-mini while another lane is up?
#   - Repo sync & drafter download: safe anytime
#   - Docker build & sharding: heavy CPU/RAM, best run when no exclusive lane is active or one node at a time
set -euo pipefail

REPO_URL="${SPARK_ERGO_REPO_URL:-https://github.com/1890peachypeachy/spark-ergo.git}"
SRC_MODEL="${ERGO_SRC_MODEL:-/var/tmp/models/hf-ergo/Ergo-1.1T-EXL3}"
SHARD_DIR="${ERGO_SHARD_DIR:-/var/tmp/ergo-vllm/shards}"
DRAFTER_DIR="${ERGO_DRAFTER_DIR:-/var/tmp/ergo-vllm/dspark-exl3-4bit}"
IMAGE="${SPARK_ERGO_IMAGE:-spark-ergo-exl3:dev}"

# Node -> TP rank mapping (matches config/nodes.hermes-4x-spark.json)
NODES=("spark3:0" "spark1:1" "spark2:2" "spark4:3")

echo "=== [1/4] Syncing spark-ergo repo on all 4 Sparks ==="
for entry in "${NODES[@]}"; do
  h="${entry%%:*}"
  ssh "$h" "mkdir -p ~/recipe-db && if [ -d ~/recipe-db/spark-ergo/.git ]; then git -C ~/recipe-db/spark-ergo pull --ff-only; else git clone '$REPO_URL' ~/recipe-db/spark-ergo; fi" &
done
wait

echo "=== [2/4] Building ${IMAGE} on all 4 Sparks ==="
for entry in "${NODES[@]}"; do
  h="${entry%%:*}"
  echo "  building on $h..."
  ssh "$h" "cd ~/recipe-db/spark-ergo && docker build -f docker/Dockerfile -t '${IMAGE}' ." &
done
wait

echo "=== [3/4] Staging HawkBearPig/Ergo-dspark-EXL3-4bit (1.77 GiB) on local NVMe of all 4 Sparks ==="
for entry in "${NODES[@]}"; do
  h="${entry%%:*}"
  ssh "$h" "export PATH=\"\$HOME/.local/bin:/usr/local/bin:\$PATH\"; mkdir -p '${DRAFTER_DIR}' && if [ ! -f '${DRAFTER_DIR}/config.json' ]; then if [ -f /var/tmp/models/ergo-dspark-exl3-4bit/config.json ]; then cp -a /var/tmp/models/ergo-dspark-exl3-4bit/. '${DRAFTER_DIR}/'; else hf download HawkBearPig/Ergo-dspark-EXL3-4bit --local-dir '${DRAFTER_DIR}'; fi; fi" &
done
wait

echo "=== [4/4] Sharding Mia 2.50 bpw EXL3 into per-rank TP4 shards on each Spark ==="
for entry in "${NODES[@]}"; do
  h="${entry%%:*}"
  r="${entry##*:}"
  echo "  sharding rank ${r} on ${h} (${SRC_MODEL} -> ${SHARD_DIR}/rank-${r})..."
  ssh "$h" "export PATH=\"\$HOME/.local/bin:/usr/local/bin:\$PATH\"; mkdir -p '${SHARD_DIR}/rank-${r}' && if [ ! -f '${SHARD_DIR}/rank-${r}/spark_ergo_tp_shard.json' ]; then docker run --rm -v /var/tmp/models:/var/tmp/models:ro -v /var/tmp/ergo-vllm:/var/tmp/ergo-vllm:rw -v ~/recipe-db/spark-ergo:/opt/spark-ergo:ro --entrypoint python3 '${IMAGE}' /opt/spark-ergo/scripts/shard_ergo_tp4.py --src '${SRC_MODEL}' --dst '${SHARD_DIR}/rank-${r}' --rank ${r} --tp-size 4; fi && if [ ! -f '${SHARD_DIR}/rank-${r}/tokenizer.model' ]; then hf download Amazon-FMR/Ergo tokenizer.model --local-dir '${SHARD_DIR}/rank-${r}'; fi" &
done
wait

echo "=== Staging complete! Run: spark-lane check ergo-vllm ==="
