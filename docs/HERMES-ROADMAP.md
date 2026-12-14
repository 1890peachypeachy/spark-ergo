# Ergo 1.1T (`ergo-vllm`) — Hermes Multi-Agent Optimization Plan

**Last updated:** 2026-12-13  
**Current production baseline:** [`1890peachypeachy/spark-ergo` (`c90b166`)](https://github.com/1890peachypeachy/spark-ergo/tree/c90b166) · profile `tp4-hermes-exl3-250` (`2.50 bpw` Mia EXL3 + `K=7` DSpark, `10 GiB/rank` non-hybrid FP8 KV = `283,392` slots, `8192` batch, lossless switched 200G RoCE `TC=106`/`SL=3`).  
**Upstream reference:** [`mjjjjaazing/spark-ergo` (`e3ccaf8`, PRs #2–#6 / M23–M26)](https://github.com/mjjjjaazing/spark-ergo/tree/e3ccaf8) — already merged locally on `mac-mini` branch `merge-upstream-m26` (`b32d25d`, not yet deployed).

---

## Priority Queue for Next Lab Window

Test **one arm at a time** against the clean control (`A95c`), keeping our switched-RoCE lossless QoS fix (`SPARKNET_ROCE_TRAFFIC_CLASS=106`, `SPARK_ERGO_RDMA_TC=106`, `SPARK_ERGO_RDMA_SL=3` in `prefill_rdma_ring.cu`) intact and verifying `+0` RoCE drops (`out_of_sequence`, `packet_seq_err`, `roce_adp_retrans`) + `6/6` warm quality gate (`0` det diffs) + worst-rank `MemAvailable >= 3.4 GiB` on every arm.

- [ ] **1. Client-side Hermes prompt-header prefix-cache fix (highest ROI, helps all lanes):**
  - Move dynamic metadata (timestamp, session ID) out of the top of the Hermes system prompt (currently busts prefix matching around token 9–10) to the end of the system prompt or first user turn.
  - Verify cross-session prefix hit rate across fresh subagents sharing the ~20–30K system prompt + tool schemas.
- [ ] **2. Enable Upstream Hybrid KV (`711K` slots / `512K` ctx) + Cross-Session DSpark Prefix Cache (PRs #2 & #3):**
  - Turn on `disable_hybrid_kv_cache_manager: false`, `draft_kv_pool: true`, `prefix_cache_retention_interval: 8192`, `SPARK_ERGO_DSPARK_CACHE_BACKED_BLOCKS=1`.
  - Start at **`8 GiB/rank`** (`711,029` logical KV tokens — **2.5×** our current `283,392`-slot non-hybrid pool) so 5–7 simultaneous 100K+ Hermes agents stay resident without `Deferred: 1` queueing.
  - Verify >32K and >100K cross-session prefix hits (`0%` → `77–78%` upstream) and confirm zero swap growth on `spark1–4`.
- [ ] **3. Roll out & A/B M23 + M24A + M25 + M26 from `merge-upstream-m26` (`b32d25d`):**
  - **M23 + M24A:** Non-causal decode-only DSpark Triton + shared INT8 W8A16 LM head (`+1.4 GiB/rank` free RAM) + `shared_expert ∥ routed MoE` overlap (`-2.3 to -2.8 ms/step`).
  - **M25 (isolate `SPARK_ERGO_DSPARK_DIST_TOPK=1` first):** Distributed local top-4096 (`SPARK_ERGO_DSPARK_DIST_TOPK_MIN_REQS=2`, cuts C8×K7 draft payload from `7 MiB` → `896 KiB/rank`), SM121 INT8 tensor-core LM-head MM (`int8_mm_sm121.cu`), and **`enable_adaptive_verification: true`** (trims wasted `K=7` verification steps & GPU heat when acceptance drops on open-ended reasoning).
  - **M26:** `sm_121a` hardware `E2M1x2` PTX + call-free L2-resident `residual_norm_fp8_v2` + selective `M=4096` `shared_up` `cutlass_sm120` (requires rebuilding `spark-ergo-exl3:dev` with `-DSPARK_ERGO_HW_E2M1=1` + `libint8_mm_sm121.so` + our `prefill_rdma_ring.cu` `TC=106`/`SL=3` patch).
- [ ] **4. Optional Thermal Check:**
  - Compare GPU power/temps (`65–66 W` / `70–78°C` previously) with M25 adaptive verification enabled; if idle/decode package heat is still high, test pinning `SPARKNET_ROCE_PROXY_CPU` / `SPARK_ERGO_RDMA_PROXY_CPU` off the 3.9 GHz `fast` Cortex-X925 cores.

---

## Evaluated & Explicitly Deferred (Do Not Re-Investigate Unless Bottlenecks Change)

| Option | Verdict | Why |
|---|---|---|
| **[`huawei-csl/KVarN`](https://github.com/huawei-csl/KVarN)** (`kvarn_k4v2_g128`) | **Skip for `ergo-vllm`** | Built on a **vLLM v0.23.0 fork** (no native `ErgoForCausalLM` / `DSpark` / `ergo` parsers). Replaces attention with a `float16` Triton backend, which would lose `spark-ergo`'s `145 TFLOP/s` `sm_121a` FP8 flash-prefill kernel and conflicts with Ergo's `bfloat16` EXL3 kernels. Hybrid FP8 KV (`711K` slots in `8 GiB/rank`) already solves Ergo's KV capacity cleanly. *(Revisit only if running a KV-starved MLA model on vLLM.)* |
| **[`HawkBearPig/dgpp` v0.4.2](https://github.com/HawkBearPig/dgpp) + [`Ergo-EXL3-3.08bpw-v2`](https://huggingface.co/HawkBearPig/Ergo-EXL3-3.08bpw-v2)** (`ergoq-2`) | **Defer / Separate "Max-IQ" lane only** | `3.08bpw-v2` has 18–30% lower KL drift vs v1 3.08 bpw and `dgpp v0.4.2` fits `589,824` KV tokens + ~48–52 tok/s C1, **but** `dgpp` caps at **4 active slots** and prefills at **~550–725 tok/s** (~3× slower than `spark-ergo`'s `~1,900 tok/s`). Not ideal for 5–8+ concurrent Hermes agents. *(Future upside: port `ergoq-2` loader into `spark-ergo` if M23's `+1.4 GiB/rank` leaves ~4 GiB/rank Hybrid KV.)* |
| **`LMCache` / Disk-backed KV Offload** | **Defer** | Low ROI once `711K` in-RAM Hybrid KV is active; adds pinned staging RAM overhead on 128 GB UMA Sparks and eviction/state-corruption risk. Only revisit if production telemetry shows heavy evictions past `711K` tokens. |
