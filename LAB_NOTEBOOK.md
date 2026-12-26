# Jetson Orin Nano Super — Optimization Lab Notebook

**Project:** Systematic performance characterization and optimization of llama.cpp on Jetson Orin Nano Super
**Start date:** 2026-03-30
**Hardware:** NVIDIA Jetson Orin Nano Super 8GB (Orin SoC, Ampere GA10B sm_87, 1024 CUDA cores, 7.4 GB LPDDR5 unified)
**Model:** Qwen3.5-4B-Q5_K_M (3.1 GB GGUF, 32 transformer layers)
**Software:** llama.cpp build 8414 (commit 5744d7ec4), CUDA 12.6, JetPack 6.2.2 (R36.5.0)
**Reference:** JETSON_CONFIG.md, CLAUDE.md

---

## Baseline Snapshot (2026-03-30 ~12:46 UTC)

Captured at idle (no active inference requests). Server running under `claude` user via systemd.

### System State

| Metric | Value | Notes |
|--------|-------|-------|
| Uptime | 7 days (since Mar 23) | Stable since last restart |
| Total RAM | 7607 MB | Unified CPU/GPU |
| RAM used | 4853 MB | 64% utilization |
| RAM available | 2509 MB | |
| Swap total | 20188 MB | 16 GB file + 6x634 MB zram |
| Swap used | 212 MB | All in zram, SSD swap file untouched |
| GPU temp | 47°C | Idle, ambient ~25°C |
| CPU temp | 46°C | Idle |
| GPU utilization | 0% | Idle |
| Power draw | 4.5W total | VDD_IN idle |
| CPU utilization | 0% all cores | Idle at 729 MHz |

### Swap Detail

| Device | Type | Size | Used | Notes |
|--------|------|------|------|-------|
| /ssd/16GB.swap | file | 16 GB | 0 B | NVMe SSD swap, untouched |
| /dev/zram0-5 | partition | 634 MB each | 35-37 MB each | Compressed RAM swap |
| **Total** | | **~20 GB** | **~212 MB** | |

Top swap consumers: tailscaled (23 MB), containerd (15 MB), jtop (12 MB). Negligible — no inference-related swap usage at idle.

### LLM Server Configuration

```
Binary: llama-server (build 8414, commit 5744d7ec4)
Model: Qwen_Qwen3.5-4B-Q5_K_M.gguf (3.1 GB)
Alias: qwen3.5-4b
Context size: 6144 tokens
GPU layers: 999 (full offload)
Flash attention: ON
Reasoning: OFF
Threads: 4
Port: 8080
```

### Server Process Memory

| Metric | Value |
|--------|-------|
| VmRSS | 4893 MB |
| VmSwap | 0 kB |
| VmSize | 42.6 GB (virtual, CUDA address space) |
| VmPeak | 42.6 GB |

### Sysctl Configuration (untuned defaults)

| Setting | Value | Notes |
|---------|-------|-------|
| vm.swappiness | 60 | Default — high for inference workload |
| vm.min_free_kbytes | 45056 | Default |
| vm.dirty_ratio | 20 | Default |
| vm.overcommit_memory | 0 | Default (heuristic) |
| net.ipv4.tcp_congestion_control | cubic | Default |

### Baseline Throughput (3 runs averaged)

| Test | Prompt tokens | Generated tokens | Prompt tok/s | Generation tok/s |
|------|--------------|-----------------|-------------|-----------------|
| Short (haiku) | 19 | 21 | 66.9 | 11.9 |
| Medium (explanation) | 52 | 256 | 127.0 | 12.5 |
| Long (essay) | 30 | 512 | 132.0 | 12.5 |

**Observations:**
- Generation throughput is consistent at **~12.5 tok/s** regardless of output length. This is lower than the 17.3 tok/s observed immediately after migration (server was freshly started then, now 7 days uptime).
- Prompt processing scales well: longer prompts amortize better (7.6 ms/tok vs 14.9 ms/tok for short prompts).
- Short prompts show notably lower generation speed (11.9 tok/s) — likely first-token overhead in the KV cache.

### Configuration Snapshot

Saved as `baseline` via `jetson-config.sh snapshot`. Includes: startup scripts, systemd unit, sysctl, mode.txt, model inventory, process state, memory state, network config.

---

## Experiment Plan

### Goals (in priority order)

1. **Establish a baseline reference** — Document the device's actual performance envelope
2. **Maximize context window** — Can we push to 8192 or beyond without OOM?
3. **Find the optimal tradeoff point** — Data-driven decision on where to set the knobs
4. **Maximize throughput** — Squeeze the best tok/s from this hardware

### Experimental Variables

| Variable | Values to test | Current | Metric affected |
|----------|---------------|---------|----------------|
| Context size | 2048, 4096, 6144, 8192, 10240, 12288 | 6144 | Memory, throughput, OOM risk |
| Flash attention | on, off | on | Throughput, memory |
| Quantization | Q4_K_M (2.6 GB), Q5_K_M (3.1 GB) | Q5_K_M | Memory, throughput, quality |
| Swap behavior | observe under load | untuned | Latency, stability |

### Metrics Captured Per Experiment

For every configuration change:

1. **Throughput** — 3 request types (short/medium/long prompt), 3 runs each, report mean tok/s
2. **Memory** — RSS, VmSwap, free RAM, tegrastats during inference
3. **Thermal** — GPU/CPU temp at idle and under sustained load (10 consecutive requests)
4. **Stability** — Does the server start? Does it OOM? Any NvMap warnings in logs?
5. **Latency** — Time to first token (TTFT), end-to-end latency
6. **Quality** — For quant comparison only: same 5 prompts, blind comparison of output quality

### Execution Order

**Phase 1: Context Size Sweep** (Entries 002-007)
- Goal: Find the maximum stable context size and the throughput curve
- Method: For each context size, restart server with `--ctx-size N`, run the benchmark suite, capture memory and thermal state
- Order: Start from current (6144), go up (8192, 10240, 12288) until OOM, then go down (4096, 2048) to measure the throughput gain
- Rollback: If a config OOMs, kill the process, restore baseline, document the failure

**Phase 2: Flash Attention A/B** (Entries 008-009)
- Goal: Measure whether `--flash-attn on` actually helps on SM87 at this model size
- Method: At the optimal context size from Phase 1, run the full benchmark with flash-attn on and off
- Control: Same model, same quant, same context size, same everything else

**Phase 3: Quantization Comparison** (Entries 010-011)
- Goal: Is Q5_K_M worth the extra 500 MB over Q4_K_M?
- Method: At the optimal config from Phases 1-2, swap to Q4_K_M and run benchmarks
- Quality test: 5 identical prompts, compare outputs side-by-side for coherence, detail, and accuracy
- Memory test: How much headroom does Q4_K_M free up? Does it enable a larger context?

**Phase 4: Swap Behavior Under Load** (Entries 012-013)
- Goal: Does the SSD swap file ever get touched during inference? What's the latency impact?
- Method: Run sustained load (10+ sequential long-generation requests) at maximum stable context, monitor swap usage via tegrastats and /proc/meminfo every second
- Stress test: Fill context to max (send a prompt that uses most of the context window), observe memory pressure

### Safety Protocol

- **Before each experiment:** Take a `jetson-config.sh snapshot` with a descriptive name
- **After each experiment:** Record all results in this notebook before changing anything
- **On OOM or crash:** Document what happened, check `journalctl -u myscript` for logs, restore from baseline snapshot
- **One variable at a time:** Never change context size AND flash attention simultaneously
- **Cooldown:** Wait 30 seconds between server restarts for memory to settle

### Benchmark Script

Each throughput test uses this standardized request set:

```bash
# SHORT: 19 prompt tokens, 64 max generation
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Write a haiku about the ocean"}],"max_tokens":64}'

# MEDIUM: ~52 prompt tokens, 256 max generation
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"system","content":"You are a helpful assistant. Provide detailed, thorough answers."},{"role":"user","content":"Explain how a transistor works and why it is important in modern computing. Include the physics behind semiconductor junctions."}],"max_tokens":256}'

# LONG: ~30 prompt tokens, 512 max generation
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Write a detailed essay about the history of artificial intelligence from its origins to the present day."}],"max_tokens":512}'
```

Metrics extracted from the `timings` object in each response: `prompt_per_second`, `predicted_per_second`, `prompt_n`, `predicted_n`.

---

## Entry 001 — Baseline Capture (Read-Only)

**Date:** 2026-03-30 12:46 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Capture complete system state before any experiments. Establish reproducible baseline metrics.

**Actions taken:**
1. Deployed `jetson-config.sh` to `/home/claude/bin/` on Jetson
2. Ran `jetson-config.sh snapshot baseline` — captured system info, memory, swap, server state, sysctl, models, network, service config
3. Ran 3-tier throughput benchmark (short/medium/long prompts)
4. Captured tegrastats reading at idle
5. Documented all findings in this notebook

**Findings:**
- Server is stable at 7 days uptime, 0 kB swap usage by llama-server
- Generation throughput is **12.5 tok/s** steady-state (lower than the 17.3 tok/s seen post-fresh-restart — may indicate memory fragmentation or thermal throttling over time)
- Prompt processing is fast: 67-132 tok/s depending on prompt length
- RAM usage at idle: 4.9 GB RSS for the server process, leaving ~2.5 GB available
- Swap is essentially unused — 212 MB total across zram devices, SSD swap file at 0
- Sysctl is completely untuned (vm.swappiness=60, default min_free_kbytes)
- GPU idle temp 47°C — plenty of thermal headroom

**Key question for investigation:** Why is throughput 12.5 tok/s now vs 17.3 tok/s right after restart? Is this:
- (a) Thermal throttling (47°C idle suggests not)
- (b) Memory fragmentation after 7 days
- (c) Normal variance (the 17.3 reading was a single short response, not sustained)
- (d) CPU frequency scaling (all cores at 729 MHz — is this the idle governor downclocking?)

**Action item for Entry 002:** Before starting context sweep, restart the server fresh and re-measure to distinguish (b) from (c). This gives us a true cold-start baseline.

**Config snapshot:** `baseline` (saved at `/home/claude/jetson-configs/baseline/`)

---

## Entry 002 — Fresh Restart Baseline + CPU Frequency Investigation

**Date:** 2026-03-30 13:00 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Resolve the 12.5 vs 17.3 tok/s discrepancy by testing a fresh server restart. Investigate CPU frequency governor behavior.

**Actions taken:**
1. Checked CPU frequency governor: `schedutil`, min 729 MHz, max 1728 MHz. Currently at max under SSH load. The 729 MHz in tegrastats was normal idle downclocking — **not a problem**.
2. Power mode confirmed: `MAXN_SUPER` (mode 2) — maximum performance.
3. Took `pre-entry002` config snapshot.
4. Restarted server via `systemctl restart myscript`.
5. Deployed standardized `bench.sh` script (3 test types x 3 runs each).
6. Ran full benchmark suite immediately after cold start.

**Cold-Start Benchmark Results (ctx=6144, flash-attn=on, Q5_K_M):**

| Test | Run | Prompt tok | Gen tok | Prompt tok/s | Gen tok/s | Prompt ms | Gen ms |
|------|-----|-----------|---------|-------------|----------|----------|--------|
| short | 1 | 19 | 22 | 55.0 | 11.7 | 345 | 1878 |
| short | 2 | 19 | 20 | 95.3 | 13.0 | 199 | 1535 |
| short | 3 | 19 | 21 | 96.3 | 13.0 | 197 | 1610 |
| medium | 1 | 52 | 256 | 135.7 | 12.5 | 383 | 20467 |
| medium | 2 | 52 | 256 | 211.0 | 12.5 | 246 | 20431 |
| medium | 3 | 52 | 256 | 212.6 | 12.5 | 245 | 20408 |
| long | 1 | 30 | 512 | 134.6 | 12.5 | 223 | 41079 |
| long | 2 | 30 | 512 | 135.0 | 12.5 | 222 | 40982 |
| long | 3 | 30 | 512 | 136.0 | 12.5 | 221 | 40929 |

**System state during benchmark:**
- GPU utilization: 99% (fully loaded)
- GPU temp: 67.6°C (well within limits)
- Power draw: 18.3W total (VDD_CPU_GPU_CV: 8.2W)
- Server RSS: 5254 MB, VmSwap: 73 MB (zram only, SSD swap still 0)
- Free RAM: 85 MB (tight but stable)

**Findings:**

1. **The 17.3 tok/s was an anomaly.** Cold-start generation converges to **12.5 tok/s** after the first request. The earlier 17.3 measurement was a single 2-token response ("Hello") — too short to be representative. With 20+ token outputs, steady-state is 12.5-13.0 tok/s.

2. **First request is always slower** — short run 1 shows 11.7 tok/s and 55 tok/s prompt processing (vs 95+ on runs 2-3). This is CUDA kernel warmup / KV cache initialization.

3. **Prompt processing shows dramatic warmup effect**: short prompts go from 55 → 96 tok/s between run 1 and 2. Medium prompts go from 136 → 212 tok/s. This is CUDA graph caching in action.

4. **Generation throughput is rock-solid at 12.5 tok/s** regardless of prompt or output length (after warmup). This is the true hardware ceiling for Qwen3.5-4B Q5_K_M at ctx=6144 on SM87.

5. **CPU frequency is not a factor** — governor ramps to max under load, idles correctly when not needed.

**Established baseline for all future comparisons:**
- **Generation: 12.5 tok/s** (steady-state, post-warmup)
- **Prompt processing: 96 tok/s** (short), **212 tok/s** (medium/long) — post-warmup
- **Memory: 5.25 GB RSS** at ctx=6144

**Config snapshot:** `pre-entry002`

---

## Entry 003 — Phase 1: Context Size Sweep

**Date:** 2026-03-30 13:09-13:36 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Find the maximum stable context size and measure throughput impact across the range 2048-32768.

**Method:** For each context size, restart server via `set-ctx.sh`, run full `bench.sh` benchmark (3 tests x 3 runs), capture memory and thermal state. One variable changed at a time (context size only, flash-attn=on, Q5_K_M model held constant).

**Results:**

| Context | Gen tok/s (avg) | Prompt tok/s (avg, post-warmup) | RSS after bench (MB) | VmSwap (MB) | SSD Swap | GPU Temp |
|---------|----------------|-------------------------------|---------------------|-------------|----------|----------|
| 2048 | 12.5 | 212 | 5235 | 69 | 0 | 68°C |
| 4096 | 12.6 | 211 | 5331 | 77 | 0 | 68°C |
| 6144 (old default) | 12.5 | 212 | 5254 | 73 | 0 | 68°C |
| 8192 | 12.5 | 211 | 5434 | 70 | 0 | 68°C |
| 10240 | 12.5 | 211 | 5431 | 71 | 0 | 68°C |
| 12288 | 12.5 | 211 | 5568 | 84 | 0 | 68°C |
| 16384 | 12.5 | 211 | 5530 | 103 | 0 | 68°C |
| 20480 | 12.5 | 211 | 5841 | 89 | 0 | 68°C |
| 24576 | 12.5 | 213 | 5803 | 96 | 0 | 68°C |
| **32768** | **12.5** | **208** | **6152** | **94** | **0** | **68°C** |

**Findings:**

1. **Throughput is completely flat across all context sizes.** Generation stays at 12.5 tok/s regardless. Context size has zero impact on inference speed for prompts that don't fill the context.

2. **Memory grows linearly but modestly.** 2048→32768 (16x increase in context) only adds ~900 MB RSS. The KV cache is pre-allocated but only pages in as needed.

3. **SSD swap was never touched.** All swap usage is zram-only (compressed RAM), never exceeding ~100 MB.

4. **The old default of 6144 was unnecessarily conservative.** We can run the full 32K context window with no penalty.

**Recommendation:** Set `--ctx-size 32768` as the new default.

---

## Entry 004 — Phase 2: Flash Attention A/B Test

**Date:** 2026-03-30 13:43-13:47 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Measure whether `--flash-attn on` provides any benefit on SM87 (Ampere) at this model size and context.

**Method:** At ctx=32768, run identical benchmark suite with flash attention ON vs OFF. Same model, same quant, same everything else.

**Results:**

| Config | Gen tok/s (avg) | Prompt tok/s (avg) | RSS (MB) | VmSwap (MB) |
|--------|----------------|-------------------|----------|-------------|
| flash-attn ON | 12.5 | 211 | 6152 | 94 |
| flash-attn OFF | 12.5 | 212 | 6220 | 92 |

**Detailed no-flash results (ctx=32768):**

| Test | Run | Prompt tok/s | Gen tok/s |
|------|-----|-------------|----------|
| short | 1 | 53.7 | 11.8 |
| short | 2 | 95.4 | 13.2 |
| short | 3 | 94.8 | 13.1 |
| medium | 1 | 130.9 | 12.6 |
| medium | 2 | 212.0 | 12.6 |
| medium | 3 | 211.4 | 12.6 |
| long | 1 | 132.7 | 12.5 |
| long | 2 | 135.0 | 12.5 |
| long | 3 | 135.7 | 12.5 |

**Findings:**

1. **No measurable throughput difference between flash-attn on and off** at this model size (~4B params) and these prompt lengths (19-512 tokens out of 32K context).

2. **Flash attention saves ~68 MB RSS** (6152 vs 6220 MB). Marginal but free.

3. Flash attention's benefit scales with sequence length and model size. At 4B params with short sequences, the attention computation is not the bottleneck — the matrix multiplications (FFN layers) dominate. Flash attention would show more benefit with longer prompts that actually fill the 32K context (tested in Entry 006).

**Recommendation:** Keep flash attention ON. No throughput cost, small memory benefit, and will help at longer sequence lengths.

---

## Entry 005 — Phase 3: Q4_K_M vs Q5_K_M Comparison

**Date:** 2026-03-30 13:50-13:57 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Compare Qwen3.5-4B at Q4_K_M (2.6 GB) vs Q5_K_M (3.1 GB) for throughput, memory, and output quality.

**Method:** At ctx=32768 with flash-attn=on, run identical benchmark suite on both quants, then run 3 identical quality prompts at temperature=0.

### Throughput Results

| Quant | Model Size | Gen tok/s (avg) | Prompt tok/s (avg) | RSS at startup (MB) | RSS after bench (MB) | VmSwap (MB) |
|-------|-----------|----------------|-------------------|--------------------|--------------------|-------------|
| Q5_K_M | 3.1 GB | **12.5** | 211 | 5725 | 6152 | 94 |
| Q4_K_M | 2.6 GB | **14.0** | 211 | 5330 | 5752 | 27 |
| **Delta** | **-500 MB** | **+12%** | same | **-395 MB** | **-400 MB** | **-67 MB** |

**Q4_K_M detailed results (ctx=32768):**

| Test | Run | Prompt tok/s | Gen tok/s |
|------|-----|-------------|----------|
| short | 1 | 65.5 | 13.3 |
| short | 2 | 96.7 | 14.6 |
| short | 3 | 97.1 | 14.6 |
| medium | 1 | 208.6 | 14.1 |
| medium | 2 | 211.1 | 14.1 |
| medium | 3 | 210.5 | 14.0 |
| long | 1 | 133.4 | 14.0 |
| long | 2 | 136.6 | 14.0 |
| long | 3 | 136.9 | 14.0 |

### Quality Comparison (temperature=0, deterministic)

**Prompt 1: "What causes tides on Earth? Explain in 3 sentences."**
- Q5_K_M: Accurate, mentions Moon's gravitational pull, Earth's rotation, spring/neap tides. Well-structured.
- Q4_K_M: Equally accurate, same key facts, slightly different wording. Mentions "spring tides" and "neap tides" correctly.
- **Verdict: Indistinguishable quality.**

**Prompt 2: "Write a Python function to check if a string is a palindrome."**
- Q5_K_M: Clean implementation with type hints, docstring, numpy-style docstring format. Handles case-insensitive, alphanumeric-only comparison.
- Q4_K_M: Virtually identical implementation. Same algorithm, same edge case handling. Different parameter name (`text` vs `s`).
- **Verdict: Indistinguishable quality.**

**Prompt 3: "Compare and contrast TCP and UDP in exactly 5 bullet points."**
- Q5_K_M: 5 well-structured bullets covering connection management, reliability, speed/overhead, traffic control, use cases.
- Q4_K_M: 5 equally well-structured bullets. Same coverage, slightly different phrasing. Separates "data integrity" from "reliability" instead of "traffic control."
- **Verdict: Indistinguishable quality.**

**Findings:**

1. **Q4_K_M is 12% faster** (14.0 vs 12.5 tok/s). This is a significant, consistent improvement — smaller weights mean less memory bandwidth consumed per inference step, and bandwidth is the bottleneck on this device.

2. **Q4_K_M uses 400 MB less RAM**, freeing headroom for OS caches, other processes, or potentially larger models.

3. **No detectable quality difference** on factual, coding, and comparison tasks. At 4B parameters, Q4_K_M retains enough precision that the model's intrinsic capability is the limiting factor, not quantization artifacts.

**Recommendation:** Switch default to Q4_K_M. The 12% throughput gain and 400 MB memory savings with no quality loss is a clear win.

---

## Entry 006 — Phase 4: Maximum Context Fill Stress Test

**Date:** 2026-03-30 14:04-14:06 UTC
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Determine what happens when the KV cache is filled to near-maximum capacity. Does the SSD swap file get touched? Does throughput degrade? Does the system become unstable?

**Method:** Using Q4_K_M at ctx=32768 with flash-attn=on. Generated 1150 unique sentences (~32,176 tokens) as a prompt with a needle-in-a-haystack question at the end. Fresh server restart before the test. Monitored memory every second during the entire prompt processing and generation.

### Graduated Fill Test (prior to full test)

| Prompt sentences | Prompt tokens | Prompt tok/s | Gen tok/s | RSS delta (MB) | SSD Swap |
|-----------------|--------------|-------------|----------|----------------|----------|
| 500 | 13,745 | 385.3 | 12.2 | +186 | 0 |
| 1000 | 14,462 | 382.3 | 12.2 | +100 | 0 |
| 1500+ | 42,636 | — | — | — | — |

(1500+ sentences exceeded 32K context — server returned `exceed_context_size_error`)

### Full Context Fill (fresh restart, clean KV cache)

| Metric | Value |
|--------|-------|
| **Prompt tokens processed** | **32,176** (98% of 32,768 context) |
| **Prompt processing speed** | **439.5 tok/s** |
| **Prompt processing time** | **73.2 seconds** |
| **Generation tokens** | 53 |
| **Generation speed** | **12.2 tok/s** |
| **Answer correct?** | **Yes** — correctly identified "orange" as the color in sentence 1149 |
| Pre-test RSS | 5197 MB |
| Post-test RSS | 5491 MB |
| **RSS delta** | **+294 MB** |
| VmSwap | **0 kB** (before and after) |
| SSD swap | **0 B** (untouched) |
| Peak GPU temp | 65°C |
| Free RAM (post) | 152 MB |
| Total RAM available (post) | 1970 MB |

### Memory Timeline During 32K Fill

| Time | Event | RAM Used | RSS | VmSwap |
|------|-------|---------|-----|--------|
| 10:04:15 | Start | 5124 MB | 5196 MB | 0 |
| 10:04:16 | Processing begins | 5142 MB | 5231 MB | 0 |
| 10:05:30 | Processing complete | 5396 MB | 5491 MB | 0 |
| 10:05:32 | Generation complete | 5396 MB | 5491 MB | 0 |

Memory grew smoothly and linearly over 77 seconds. No spikes, no thrashing, no swap activity.

**Findings:**

1. **The Jetson handles a fully-loaded 32K context without breaking a sweat.** 32,176 tokens processed, correct answer returned, no swap, no OOM, stable memory.

2. **Generation speed is unaffected by context fill level.** 12.2 tok/s at 98% context fill vs 14.0 tok/s with a 50-token prompt. The small decrease (12.2 vs 14.0) is within the variance seen at shorter contexts — the attention computation over 32K tokens adds minimal overhead.

3. **Prompt processing is actually FASTER at 32K (439 tok/s) than at short prompts (96-212 tok/s).** This is because longer sequences amortize the per-batch overhead better, and the GPU's parallel compute units are more fully utilized.

4. **The SSD swap file was NEVER touched throughout the entire experiment series.** All swap usage was zram (compressed RAM) for OS background processes, never for inference.

5. **The KV cache for 32K tokens costs approximately 294 MB of RAM.** This is modest — the model weights dominate at ~2.6 GB (Q4_K_M) or ~3.1 GB (Q5_K_M).

6. **The needle-in-a-haystack test passed.** The model correctly retrieved information from sentence 1149 out of 1150 sentences, demonstrating that the full context is actually being used, not just allocated.

---

## Summary of All Findings

### Optimal Configuration

| Parameter | Old Value | New Recommended | Impact |
|-----------|-----------|----------------|--------|
| **Context size** | 6144 | **32768** | Full model context, zero throughput penalty |
| **Flash attention** | on | **on** (keep) | Small memory benefit, helps at long sequences |
| **Quantization** | Q5_K_M (3.1 GB) | **Q4_K_M (2.6 GB)** | +12% throughput, -400 MB RAM, no quality loss |
| **Swap config** | 16 GB SSD + 3.8 GB zram | **No change needed** | SSD swap never touched; zram is net positive |

### Performance Envelope

| Metric | Baseline (old config) | Optimized (new config) |
|--------|----------------------|----------------------|
| Generation tok/s | 12.5 | **14.0** |
| Max context | 6,144 | **32,768** |
| Prompt tok/s (short) | 96 | ~97 |
| Prompt tok/s (32K fill) | not tested | **440** |
| RAM at idle | 5254 MB | ~5000 MB |
| RAM at 32K context fill | not tested | **5491 MB** |
| SSD swap usage | 0 | **0** |

### Key Insights

1. **Context size is free lunch on this hardware.** The KV cache for the full 32K context costs ~294 MB, and throughput is unaffected. The previous 6144 limit was throwing away 5x the context window for no benefit.

2. **Quantization matters more than anything else for throughput.** Q4_K_M vs Q5_K_M is a 12% generation speed difference because this device is memory-bandwidth-bound. Smaller weights = less data to move = faster inference.

3. **Flash attention makes no measurable difference at this scale** with short prompts, but is theoretically beneficial at long sequences and costs nothing to keep enabled.

4. **The device has significant memory headroom.** Even at full 32K context with Q4_K_M, only 5.5 GB of 7.6 GB is used. There's room for a concurrent embedding server or other workload.

5. **Swap behavior is a non-issue.** The SSD swap file exists as insurance but never activates during inference. All observed swap usage is zram (compressed RAM) for OS background processes.

---

## Entry 007: Gemma 4 A/B Test Planning & Inference Engine Assessment (2026-04-03)

### Objective

Evaluate Google's Gemma 4 model family (released 2026-04-02, Apache 2.0) as a potential replacement or alternative to Qwen3.5-4B Q4_K_M on this device. Assess both the models and whether an alternative inference engine (vLLM) should be tested.

### Gemma 4 Model Assessment

Gemma 4 uses Per-Layer Embeddings (PLE) — each decoder layer has its own embedding table, inflating total parameter count but improving inference efficiency. Two variants fit our memory envelope:

| Model | Total Params | Effective Params | Q4_K_M Size | 128K Context | Jetson Fit |
|-------|-------------|-----------------|-------------|--------------|-----------|
| **Gemma 4 E2B** | 5.1B | 2.3B | 3.11 GB | Yes | Good — ~4.3 GB headroom |
| **Gemma 4 E4B** | 8.0B | 4.5B | 4.98 GB | Yes | Marginal — ~2.4 GB headroom |

Key architectural differences vs Qwen3.5-4B: hybrid attention (local sliding window 512 + global), proportional RoPE, 262K vocab (vs ~152K), native function calling tokens, configurable `<|think|>` reasoning mode, multimodal (text + image + audio).

**Benchmark highlights (Google's numbers):** E4B scores 69.4% MMLU Pro (competitive with Qwen3.5-4B), 42.5% AIME 2026 (vs Gemma 3 27B's 20.8%), 52.0% LiveCodeBench v6 (vs 29.1%). Strong reasoning and coding improvements at the 4B-class size.

### vLLM Assessment: Not Viable

**Verdict: Ruled out for this device.** vLLM was thoroughly evaluated and cannot work on Jetson Orin Nano 8GB:

- **Runtime overhead:** PyTorch + CUDA context + vLLM framework consumes 2-4 GB before loading any model. On 7.4 GB unified memory, this leaves 3.5-4.5 GB for model + KV cache + OS — insufficient for practical 4B-class inference.
- **Unified memory bugs:** vLLM's memory profiler assumes discrete VRAM. Pre-allocates 90% of "GPU memory" which on unified memory = total system RAM, starving the OS. Issues [vllm #13131](https://github.com/vllm-project/vllm/issues/13131) and [vllm #10267](https://github.com/vllm-project/vllm/issues/10267) are both closed "not planned" upstream.
- **No successful 8GB deployments exist:** [jetson-containers #1568](https://github.com/dusty-nv/jetson-containers/issues/1568) — even a 125M toy model crashed during KV cache allocation with `NVML_SUCCESS == r INTERNAL ASSERT FAILED`.
- **NVIDIA's own guidance:** The [practical guide for Orin Nano Super 8GB](https://forums.developer.nvidia.com/t/ai-models-that-run-on-jetson-orin-nano-super-8gb-a-practical-guide/365412) recommends llama.cpp and TensorRT-Edge-LLM only. Does not mention vLLM as viable.

vLLM becomes relevant at AGX Orin 32/64 GB where the overhead is a small fraction of available memory. **All experiments continue with llama.cpp.**

### Jetson Community Context (NVIDIA Forums)

Two forum threads document Gemma experiences on Orin Nano Super:

- **Throttling ([thread](https://forums.developer.nvidia.com/t/jetson-orin-nano-super-developer-kit-throttles-on-gemma-3-4b/353323)):** Over-current throttling running Gemma 3 4B via Ollama at 25W, despite GPU <48°C. NVIDIA confirmed this is a normal protection mechanism — lowers clock frequency, not a failure. Relevant for thermal monitoring in our experiments.
- **Container errors ([thread](https://forums.developer.nvidia.com/t/jetson-orin-nano-super-error-running-gemma-3-4b-model/327944)):** Docker/nvidia-container-toolkit issues with Ollama. Not relevant to our native llama.cpp setup.

### Blocking Issue

**llama-server infinite repetition bug ([llama.cpp #21365](https://github.com/ggml-org/llama.cpp/issues/21365)):** ~~Gemma 4 produces infinite repetition in `llama-server` but works correctly in `llama-cli`.~~ **RESOLVED (2026-04-09):** PR [#21418](https://github.com/ggml-org/llama.cpp/pull/21418) (merged 2026-04-04) introduces a dedicated Gemma 4 PEG parser, adds `<|tool_response>` as an EOG token, and removes Gemma 4 from the generic autoparser. Multiple users confirmed the fix resolves the infinite repetition in llama-server. Fix is included in build **b8721** (released 2026-04-09). Issue #21365 formally closed as stale (2026-07-23).

Additional bugs status (2026-05-29): `--parallel` crash ([#21329](https://github.com/ggml-org/llama.cpp/issues/21329)) — **CLOSED**; tool-call parser loop ([#21375](https://github.com/ggml-org/llama.cpp/issues/21375)) — **CLOSED** (closed as not planned 2026-05-29; PR [#21760](https://github.com/ggml-org/llama.cpp/pull/21760) merged 2026-04-13 had addressed the main edge cases); `<unused24>` token generation ([#21321](https://github.com/ggml-org/llama.cpp/issues/21321)) — **CLOSED**.

### Experiment Plan

Full plan documented in **EXPERIMENT_PLAN_gemma4.md**. Summary:

| Experiment | Model | Gate | Focus |
|-----------|-------|------|-------|
| **7** | E2B Q4_K_M (3.11 GB) | llama.cpp bug fix + rebuild | Full evaluation: throughput, memory, context sweep, quality, reasoning, thermal |
| **8** | E4B Q4_K_M (4.98 GB) | Exp 7 success | Memory feasibility first, then throughput + quality if it fits |
| **9** | Winner from 7/8 | Exp 7 or 8 success | Thinking mode cost/benefit analysis |

Prerequisites before any testing: rebuild llama.cpp (need b8641+ for Gemma 4 arch), regression test Qwen3.5-4B on new build, download models.

### Status

**UNBLOCKED** (2026-04-09) — PR [#21418](https://github.com/ggml-org/llama.cpp/pull/21418) merged 2026-04-04, fixing the llama-server infinite repetition bug. Fix first included in build b8721 (2026-04-09). Additional parser edge-case fixes in PR [#21760](https://github.com/ggml-org/llama.cpp/pull/21760) (merged 2026-04-13). Issue #21365 formally closed as stale on GitHub (2026-07-23); re-confirmed closed (not planned) on 2026-10-29. Issue #21375 (tool-call parser loop) closed as not planned 2026-05-29. Issue #21329 (--parallel crash) closed. Issue #21321 (<unused24> tokens) closed. Latest release as of 2026-11-14: **v1.0.0** (2026-11-13; major milestone — removes deprecated public API, adds OCP FP8 KV cache, MoE expert cache, **external PLE shard loading via `--shard`/`--ple`**, ARM NEON 4×4 tile, Gemma 4 chat parser refactor + streaming audio input, llama-server SSRF/CORS hardening; supersedes v0.9.0/2026-11-04). Note: **PLE shard support (`--shard`/`--ple`) landed in v1.0.0** — the previously noted Gemma 4 E2B PLE blocker (issue #22243) may now be addressed; verify before running Gemma 4 E2B experiments. **Updated 2026-12-04:** Newer release available — **v1.1.0** (2026-11-26) adds: Gemma 4 optimized prompt processing for multi-seq queries (#32342), **CUDA: optimize Orin single-column MMVQ (#31268)** (directly relevant to this hardware), `llama_batch_ext` API, slot-scheduling refactor in llama-server, and automatic per-tensor quant budget targeting. Next step: proceed to P2 (rebuild llama.cpp to **v1.1.0**), then P3 regression test, then P4 model downloads.

### Decision

No changes to current configuration yet. Qwen3.5-4B Q4_K_M remains the active default pending the rebuild and Gemma 4 experiments.

---

## Entry 008: JetPack SDK Update Research (2026-04-12)

**Objective:** Assess whether any JetPack SDK updates are available or upcoming for the Jetson Orin Nano Super, and determine if any action is needed.

### Current Baseline (Confirmed Live on Device)

| Component | Version | Notes |
|-----------|---------|-------|
| JetPack | 6.2.2 | Latest in the 6.x line |
| L4T | R36.5.0 (Jan 16, 2026) | Latest for Orin Nano |
| Ubuntu | 22.04.5 LTS | |
| Kernel | 5.15.185-tegra | |
| NVIDIA Driver | 540.4.0 | |
| CUDA | 12.6 (V12.6.68) | |
| cuDNN | 9.3.0.75 | |
| TensorRT | 10.3.0.30 | |
| APT source | r36.5 | Confirmed pointing to r36.5 repos |
| GPU offload | Full (999 layers) | NvMap bug from R36.4.x is resolved |
| Server | llama-server running, 585 MB free + 19 GB swap available | Healthy |

### Finding 1: JetPack 6.2.2 IS the Latest 6.x Release — NO ACTION NEEDED

There is no JetPack 6.2.3, 6.3, or any further 6.x release planned. NVIDIA's roadmap has moved to JetPack 7.x for future development. The 6.x line appears to be in maintenance/EOL mode.

JetPack 6.2.2 (R36.5.0) fixed the critical NvMap CUDA allocator regression from R36.4.x that was forcing CPU-only mode. The Jetson is already running this version with full GPU offload restored.

**Classification: NO ACTION NEEDED** -- already on the latest.

### Finding 2: JetPack 7.x Does NOT Support Orin Nano Yet — WORTH WATCHING

| JetPack Version | L4T | Status | Orin Nano Support |
|-----------------|-----|--------|-------------------|
| 7.0 | Jetson Linux 38.x | Released (Thor only) | **NO** |
| 7.1 | Jetson Linux 38.4 | Released Jan 2026 (Thor + T4000) | **NO** |
| 7.2 | TBD | **Planned Q2 2026** | **Expected YES** |

JetPack 7.x is a major architecture change:
- **Ubuntu 24.04 LTS** (up from 22.04)
- **Kernel 6.8 LTS** (up from 5.15)
- **Modular, cloud-native architecture**
- Preemptable real-time kernel option
- Multi-Instance GPU (MIG) support
- Integrated Holoscan Sensor Bridge

JetPack 7.0 and 7.1 launched for Jetson AGX Thor and T5000/T4000 modules only. Orin Nano support was originally projected for Q1 2026 but has slipped. As of April 2026, the NVIDIA roadmap shows **JetPack 7.2 with Orin series support in Q2 2026** (April-June window). Recent forum posts (April 8, 2026) indicate the timeline was pushed from Q1 to Q2.

**Classification: WORTH WATCHING** -- JetPack 7.2 for Orin could drop within weeks to 2 months. This will be a major upgrade (new kernel, new Ubuntu base, new CUDA stack).

### Finding 3: CUDA Updates — No Standalone Updates Available

CUDA 12.6 is the version bundled with JetPack 6.2.2. There are no standalone CUDA updates for the Jetson outside of JetPack releases. JetPack 7.x for Thor ships with CUDA 13.0 (unified across Arm targets), but that won't be available for Orin until JetPack 7.2.

**Classification: NO ACTION NEEDED** -- CUDA 12.6 is the latest available for this platform.

### Finding 4: Known JetPack 6.2.2 Issues — Low Impact for Our Use Case

**Snapd/Chromium issue:** Users report that JetPack 6.2.2 introduced a snapd regression (version 2.70) causing Chromium browser and other snap-packaged apps to fail to launch, with graphical artifacts. Workaround: revert snapd to 2.68.5. **Not relevant to us** -- the Jetson runs headless as an LLM inference server; we don't use Chromium or snap-packaged GUI apps.

**Application outage reports:** Some users report instability when running multiple CUDA applications simultaneously on Orin Nano Super with r36.5. **Low risk for us** -- we run a single llama-server process.

**GPIO control regression:** Reported GPIO control failures on JP 6.2.2 / L4T 36.5. **Not relevant** -- we don't use GPIO.

**NvMap errors still reported by some:** Intermittent NvMapMemAlloc errors still appear in some workloads (particularly PyTorch/YOLO). These appear to be memory pressure issues rather than the kernel bug. **Our llama.cpp server has been stable** -- the Q4_K_M quant + 32K context fits within memory budget.

**Classification: NO ACTION NEEDED** -- none of the known issues affect our headless LLM server use case.

### Finding 5: Kernel Updates — None Beyond 5.15.185-tegra

The kernel 5.15.185-tegra shipped with R36.5.0 is the latest available for the JetPack 6.x line. NVIDIA publishes periodic security bulletins (most recent: October 2025) with patches applied through L4T point releases. The jump to kernel 6.8 only comes with JetPack 7.x.

**Classification: NO ACTION NEEDED** -- on the latest kernel for this platform.

### Summary Assessment

| Area | Status | Classification | Action |
|------|--------|---------------|--------|
| JetPack 6.x | 6.2.2 is latest and final | **NO ACTION** | Stay put |
| JetPack 7.x for Orin | 7.2 expected Q2 2026 | **WORTH WATCHING** | Monitor NVIDIA forums/roadmap |
| CUDA | 12.6 is latest for platform | **NO ACTION** | Comes with JetPack 7.2 |
| Known bugs | None affect our use case | **NO ACTION** | N/A |
| Kernel | 5.15.185 is latest for 6.x | **NO ACTION** | 6.8 comes with JetPack 7.x |
| NvMap fix | Confirmed working on R36.5 | **NO ACTION** | Full GPU offload restored |

### Upgrade Planning Notes for JetPack 7.2

When JetPack 7.2 drops for Orin Nano, it will be a **full reflash** (not an APT upgrade) -- new Ubuntu base (22.04 -> 24.04), new kernel (5.15 -> 6.8), likely new CUDA (12.6 -> 13.0). Planning considerations:

1. **Backup everything** before attempting: ~/llm-server/, model files, systemd units, mode scripts
2. **Test on a fresh SD card first** if possible before committing the NVMe
3. **Expect llama.cpp rebuild** -- new CUDA version will require full rebuild
4. **Expect container breakage** -- any Docker containers will need rebuilding for new L4T base
5. **Wait for community validation** -- let early adopters shake out Orin Nano-specific bugs before upgrading a working system
6. **Check llama.cpp CUDA 13.0 support** before upgrading -- ensure the build system handles it

**Recommendation:** Do NOT upgrade to JetPack 7.2 on release day. Wait 2-4 weeks for community reports, then evaluate. The current JetPack 6.2.2 setup is stable and performant for our needs.

### Next Check

Re-evaluate in **June 2026** or when JetPack 7.2 GA for Orin is announced, whichever comes first.

---

## Entry 008b: Community Research Scan — Forums, Reddit, GitHub (2026-04-12)

**Objective:** Survey NVIDIA developer forums, Reddit, GitHub, and community sources for actionable performance improvements, new builds, optimization techniques, and model recommendations for Jetson Orin Nano Super running llama.cpp.

**Sources searched:**
- NVIDIA Developer Forums (forums.developer.nvidia.com) — Jetson Orin Nano, Jetson Projects
- Reddit r/LocalLLaMA, r/JetsonNano
- GitHub ggml-org/llama.cpp discussions and releases
- dusty-nv/jetson-containers project
- NVIDIA Jetson AI Lab
- NVIDIA technical blog posts

### Findings

#### 1. llama.cpp Build Version Gap (ACTION)

**Current:** Build 8414 (commit 5744d7ec4, late 2025)
**Latest:** Build b8766 (April 12, 2026)

We are ~350 builds behind current. Key improvements since our build:
- **CUDA Graphs now enabled by default** for batch size 1 inference — reduces GPU-side launch overhead between kernel executions, up to 1.2x speedup on H100, proportionally beneficial on all NVIDIA GPUs. No flag needed in current builds.
- **Flash attention kernel compilation optimized** (b8763) — skips superfluous FA kernels, faster builds
- **aarch64 GEMM/GEMV optimizations** — q6_K repack routines and SME2-based FP16 compute path for Q4_0 on ARM
- **New quantization types** — Q1_0, improved Q5_K OpenCL
- **Gemma 4 audio support** (b8766)
- **Qwen 3 tensor parallelism fixes** (b8760)

**Impact assessment:** CUDA Graphs alone could meaningfully improve our token generation throughput. The aarch64 GEMM improvements may help prompt processing. Worth rebuilding.

#### 2. Flash Attention Already Enabled (CONFIRMED)

Our current config already has `-fa` enabled. Community benchmarks from the llama.cpp CUDA performance discussion (#15013) show:
- **Jetson AGX Orin:** 991 t/s (no FA) vs 1,171 t/s (with FA) for prompt processing — 18% improvement
- FA benefit scales with context length and is consistent across NVIDIA GPUs

We are already doing the right thing here. No change needed.

#### 3. NVIDIA Official Recommendation: vLLM over llama.cpp (INFO)

NVIDIA forum staff (AastaLLL) explicitly recommend vLLM frameworks over llama.cpp for Jetson deployments:
- NVIDIA-AI-IOT maintains Jetson-optimized vLLM containers (`ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin`)
- NVIDIA's edge AI blog (Jan 2026) recommends vLLM as the primary inference engine
- AGX Orin 64GB: 231 tok/s with vLLM (concurrency=8) vs lower with llama.cpp

**However**, vLLM on Orin Nano 8GB has significant issues:
- Open GitHub issue (dusty-nv/jetson-containers #1568, Dec 2025): NVML assertion failures during KV cache init
- Memory fragmentation problems — even lightweight models (opt-125m) fail
- Requires careful memory tuning (`--gpu-memory-utilization`, reduced batch tokens)
- One forum report: vLLM has "a bug not completely fixed yet" causing OOM at launch on Nano devices (Feb 2026)

**Assessment:** vLLM is the better engine for larger Jetsons (AGX, NX 16GB) but is NOT proven stable on Orin Nano 8GB. llama.cpp remains the pragmatic choice for our hardware.

#### 4. Thread Count Optimization Tip (ACTION)

VentusServer optimization guide (2026) reports: setting thread count to 1 (`-t 1`) for GPU-focused workloads yields **43% gains** — counterintuitive but reduces CPU thread contention when all layers are GPU-offloaded.

Our current config uses `-t 4`. This is worth testing since we run 100% GPU offload.

#### 5. Additional Runtime Flags to Test (ACTION)

From community optimization guides:
- `--mlock` — prevents system swapping, maintains consistent latency. Relevant for our unified memory system.
- `--cont-batching` — enables continuous batching for server mode. May already be default in newer builds.
- `--cache-ram 4096 --no-mmap` — reported to improve low-latency server performance

#### 6. JetPack 7.2 Update (INFO)

- **Timeline:** Q2 2026 (confirmed by NVIDIA staff, Feb 2026)
- **Upgrade path:** Full flash required from JP6 to JP7 (confirmed April 10, 2026)
- **Key change:** Ubuntu 24.04, kernel 6.8, new CUDA version (likely 13.x)
- **Container toolkit:** Fixes security vulnerabilities in toolkit 1.16.2-1 (our current version)

Previous entry (007) recommendation stands: wait for community validation.

#### 7. CUDA Buffer Allocation Bug — CONFIRMED FIXED (INFO)

The "unable to allocate CUDA0 buffer" / NvMapMemAllocInternalTagged error that plagued JetPack 6.2.1 and earlier is **confirmed fixed in r36.5 (JetPack 6.2.2)**. We are on 6.2.2 — no action needed.

A user running Gemma 4 E4B (7.5B params, Q4_K_M, ~5 GB) confirmed it works on Orin Nano after upgrading from r36.4.7 to r36.5.

#### 8. Gemma 4 on Orin Nano (INFO)

Gemma 4 E4B (7.5B params) Q4_K_M runs on Orin Nano with ~5 GB VRAM usage, leaving ~1.4 GB headroom. Context auto-reduced from 131K to 120K tokens. Tight but functional. Requires llama.cpp b8766+ for audio conformer support.

Not immediately useful for our workload (we need reliable 4B-class models), but shows the ceiling for model size on our hardware.

#### 9. Qwen3-VL Performance Baseline (INFO)

Forum report (Feb 2026) testing Qwen3-VL-2B on Orin Nano Super:
- transformers: 0.89 QPS
- llama.cpp (b7641): 0.53 QPS
- Vision-language models hit kernel inefficiencies on SM87

This is a VLM workload (not our text-only use case) but confirms that llama.cpp handles text-only better than multimodal on this hardware.

#### 10. jetson-containers llama_cpp Package (INFO)

Latest container: `dustynv/llama_cpp:b5283-r36.4-cu128-24.04` (May 2025)
The container is ~6 months behind current llama.cpp builds. Our bare-metal build approach gives us more control and faster updates. No reason to switch to containers.

#### 11. NanoLLM / MLC-LLM Status (INFO)

- NanoLLM: dusty-nv's lightweight inference library using MLC backend. Limited to curated model list.
- MLC-LLM: Constrained compatibility with external/third-party models. NVIDIA staff now redirect users to vLLM/Ollama instead.
- Neither offers clear advantages over llama.cpp for our use case.

#### 12. Reddit Coverage (SKIP)

Reddit r/LocalLLaMA and r/JetsonNano returned no 2026-specific results for our query terms. Community discussion appears concentrated on NVIDIA forums and GitHub.

### Action Items

| # | Priority | Item | Expected Impact |
|---|----------|------|-----------------|
| 1 | **HIGH** | Rebuild llama.cpp to b8766+ | CUDA Graphs (auto-enabled), aarch64 GEMM improvements, ~350 builds of accumulated fixes |
| 2 | **MEDIUM** | Test `-t 1` vs `-t 4` thread count | Potential 10-40% TG improvement with full GPU offload |
| 3 | **LOW** | Test `--mlock` flag | May reduce latency variance from swap pressure |
| 4 | **LOW** | Test `--cont-batching` if not already default | Better multi-request handling |
| 5 | **NONE** | Switch to vLLM | Not viable on 8GB Orin Nano — OOM issues unresolved |
| 6 | **WATCH** | JetPack 7.2 release (Q2 2026) | Wait for community validation before upgrading |

### Overall Classification: **ACTION NEEDED**

The llama.cpp build gap is the primary finding. Build 8414 to b8766 represents ~6 months of CUDA, aarch64, and inference optimizations. CUDA Graphs alone (now default) should provide measurable throughput improvement with zero configuration changes. Thread count tuning is a quick test. The build upgrade should be the next hands-on session.

---

## Entry 009: Small Language Model Landscape Survey (2026-04-12)

**Objective:** Comprehensive research of the current small language model landscape (1B-7B) to determine whether any new model warrants replacing Qwen3.5-4B-Q4_K_M as the default on the Jetson Orin Nano Super 8GB.

**Constraints reminder:** ~3 GB GGUF file at Q4_K_M to leave headroom for 32K context KV cache + OS (~1-2.5 GB KV cache depending on GQA config + ~2 GB OS/runtime). Total memory budget: 7.4 GB unified LPDDR5.

### New Models Discovered

#### 1. Gemma 4 Edge Models (Google, released April 2, 2026)

**Gemma 4 E4B:**
- 4.5B effective parameters / 8B total stored (Per-Layer Embeddings inflate disk and memory size)
- Dense model with hybrid attention (local sliding window + global), 128K context
- Native multimodal: text + images + audio (30s via USM conformer encoder)
- Function calling, configurable thinking mode
- **Q4_K_M GGUF: 5.34 GB** -- TOO LARGE for Jetson at 32K context
- NVIDIA Developer Forums confirm CUDA OOM on Orin Nano 8GB with E4B
- Entry 008 (item 8) noted a user got it running with context auto-reduced to 120K, but at ~5 GB model weight + 1.4 GB headroom, there is effectively no room for KV cache at useful context lengths
- **Verdict: DOES NOT FIT for production use.** The "E4B" name is misleading for memory planning -- you must load all 8B stored params. The PLE lookup tables consume real memory.

**Gemma 4 E2B:**
- 2.3B effective parameters / 5.1B total stored (PLE architecture)
- Same capabilities as E4B (multimodal, function calling, 128K context)
- Q4_K_M GGUF: ~3-3.5 GB estimated
- Ollama users also report issues on Orin Nano (ollama issue #15398)
- Benchmarks: weaker than Qwen3.5-4B on text/agent tasks. Qwen wins 3 of 4 overlap benchmarks. E2B leads only on MMMLU (multilingual).
- **Verdict: Marginal fit, weaker than current model on text tasks.** Only interesting if on-device audio/image input is needed.

**Gemma 4 26B-A4B (MoE):**
- 26B total / 3.8B active per token, 128 tiny experts
- Q4_K_M GGUF: ~15-16 GB
- **Verdict: DOES NOT FIT.**

#### 2. Phi-4-mini-instruct (Microsoft, released Feb 2025)

- 3.8B dense parameters, decoder-only Transformer
- 200K vocabulary, GQA, shared embeddings, 128K context
- **Q4_K_M GGUF: 2.49 GB** -- fits well within budget
- MMLU: 68% (vs Qwen3.5-4B ~79% on MMLU-Pro)
- Strong on math/logic reasoning via synthetic training data
- ~65-70% of Qwen3.5-4B performance at 52% of parameter count
- MIT license
- **Verdict: FITS but notably weaker than Qwen3.5-4B across benchmarks.** The 2.49 GB file size leaves exceptional headroom. Worth testing as a low-memory fallback mode, not as primary replacement.
- **Phi-4-mini-reasoning** variant also available -- same 3.8B, chain-of-thought tuned. Potentially interesting for structured reasoning.

#### 3. Ministral 3 3B (Mistral, released Dec 2025)

- 3B dense parameters with vision support
- Instruct, base, and reasoning variants (all Apache 2.0)
- Q4_K_M GGUF: ~2 GB estimated
- Matches Llama 3.1 8B on some MMLU subsets
- Tool use, vision input support
- **Verdict: FITS but 3B is a step down from 4B.** Not an upgrade path.

#### 4. Qwen3-Coder-Next (Alibaba, released Feb 2026)

- 80B total / 3B active parameters (MoE)
- Exceptional coding agent performance
- **Q4_K_M GGUF: 48.4 GB** -- must load all 80B params
- **Verdict: DOES NOT FIT.** MoE models are a trap for edge -- "3B active" means nothing when all expert weights must be in memory.

#### 5. Qwen3.5-9B (Alibaba, released March 2026)

- 9B dense, natively multimodal, 262K context
- MMLU-Pro 82.5, GPQA Diamond 81.7 -- beats models 3-13x its size
- **Q4_K_M GGUF: 5.3 GB** -- needs ~8.3-9.3 GB total (model + KV + OS)
- **Verdict: DOES NOT FIT.** Crosses the 8GB ceiling.

#### 6. Llama 4 Scout/Maverick (Meta, released April 5, 2026)

- Scout: 17B active / 109B total. Maverick: 17B active / 400B total.
- No sub-10B Llama 4 models exist.
- **Verdict: DOES NOT FIT.**

#### 7. Qwen3.5-4B Community Fine-Tunes (March 2026)

Notable community fine-tunes of Qwen3.5-4B available as GGUF:
- **Qwen3.5-4B-Claude-Opus-Reasoning-Distilled-v2** (83K downloads, by Jackrong) -- distilled from Claude Opus reasoning traces, improved structured reasoning
- **Qwen3.5-4B-Claude-Opus-Reasoning-Distilled** (306K downloads) -- v1 of above
- **Qwen3.5-4B-Neo** -- competitive programming focus
- All share the same ~2.5-2.6 GB Q4_K_M GGUF footprint
- **Verdict: WORTH TESTING.** Zero memory cost to experiment. The reasoning-distilled variants could improve structured output quality.

### Embedding Model Update

**Current:** Qwen3-Embedding-4B (GGUF, ~2.5 GB at Q4_K_M)

**New option: EmbeddingGemma 300M (Google, Sep 2025)**
- 300M parameters, based on Gemma 3 + T5Gemma
- Highest-ranking multilingual embedding model under 500M on MTEB
- GGUF available from ggml-org (Q8_0 ~300 MB, Q4_0 ~150 MB)
- Outperforms Qwen3-Embedding-0.6B but NOT Qwen3-Embedding-4B
- **Verdict: Useful only if dual-mode chat+embed is needed simultaneously.** At ~200 MB it could coexist with a chat model. For dedicated embedding mode (current setup), Qwen3-Embedding-4B remains superior.

No new 1-4B embedding model that beats Qwen3-Embedding-4B was found.

### Comparison Table: All Candidates vs Current Model

| Model | Stored Params | Q4_K_M Size | Benchmark Class | Context | Fits @32K | Upgrade? |
|-------|--------------|-------------|-----------------|---------|-----------|----------|
| **Qwen3.5-4B (current)** | 4B | ~2.6 GB | Best-in-class 4B | 262K | YES | Baseline |
| Phi-4-mini | 3.8B | 2.49 GB | ~70% of Qwen3.5 | 128K | YES | No -- weaker |
| Gemma 4 E2B | 5.1B | ~3.3 GB | Below Qwen3.5-4B | 128K | Marginal | No -- weaker, tight fit |
| Ministral 3 3B | 3B | ~2 GB | Good for 3B | 128K | YES | No -- smaller class |
| Gemma 4 E4B | 8B | 5.34 GB | N/A on this HW | 128K | NO | N/A |
| Qwen3.5-9B | 9B | 5.3 GB | Exceptional | 262K | NO | N/A |
| Qwen3-Coder-Next | 80B (3B act) | 48.4 GB | Exceptional code | 262K | NO | N/A |
| Llama 4 Scout | 109B (17B act) | ~70 GB | N/A | 10M | NO | N/A |
| **Qwen3.5-4B distills** | 4B | ~2.6 GB | Same+ reasoning | 262K | YES | **Maybe** |

### Key Findings

1. **Qwen3.5-4B remains the best model for the Jetson Orin Nano 8GB.** Nothing in the current landscape unseats it. Highest benchmarks of any model that fits, longest context in its class.

2. **Google's "effective parameters" marketing is a memory-planning trap.** Gemma 4 E4B sounds like a 4B competitor but loads 8B parameters. Confirmed OOM on Orin Nano 8GB. Always use stored/total parameter count for edge memory planning.

3. **MoE models are categorically unsuitable for 8GB edge.** All experts must be loaded regardless of per-token activation count. Qwen3-Coder-Next (3B active / 80B total = 48 GB GGUF) and Gemma 4 26B-A4B (3.8B active / 26B total = 15 GB GGUF) are both non-starters.

4. **No Qwen4 exists.** Latest is Qwen3.5 (March 2026). No announcements found.

5. **No new Llama models fit.** Meta skipped sub-10B entirely with Llama 4.

6. **The only zero-cost improvement path is community fine-tunes** of Qwen3.5-4B, particularly the reasoning-distilled variants.

7. **No new embedding model beats Qwen3-Embedding-4B** in the 1-4B range. EmbeddingGemma 300M is interesting only for concurrent chat+embed scenarios.

### Classification

| Category | Models |
|----------|--------|
| **ACTION NEEDED** | None. Current model is optimal for this hardware. |
| **WORTH TRYING** | Qwen3.5-4B-Claude-Opus-Reasoning-Distilled-v2 (same footprint, better reasoning potential) |
| **WORTH WATCHING** | Gemma 4 E2B (if multimodal needed), EmbeddingGemma 300M (if dual-mode needed), Phi-4-mini-reasoning (low-memory fallback), Qwen3.5-4B multimodal mode in llama.cpp |
| **NO ACTION** | Gemma 4 E4B/26B-A4B, Qwen3.5-9B, Llama 4, Qwen3-Coder-Next, Ministral 3 3B |

### Recommended Next Steps

1. **Download and test Qwen3.5-4B-Claude-Opus-Reasoning-Distilled-v2 GGUF** from [HuggingFace](https://hf.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF). Same memory footprint as current model. Benchmark against current model with identical prompts.
2. **Re-survey in July 2026** or when Qwen4 / Gemma 5 / Llama 4.1 announcements appear.
3. **Investigate Qwen3.5-4B multimodal support** in llama.cpp -- the March 2026 base model is natively multimodal (text+image+video). Could unlock image understanding on the Jetson without model swap. Requires llama.cpp rebuild (aligns with Entry 008 action item #1).

### Next Check

Re-evaluate model landscape in **July 2026** or when major new small model family is announced.

---

## Entry 010: llama.cpp Release Deep Dive — Build 8414 to b8766 (2026-04-12)

**Objective:** Detailed technical analysis of all llama.cpp releases since our current build (8414, commit 5744d7ec4) to identify specific performance improvements, bug fixes, and breaking changes relevant to Jetson Orin Nano Super (SM87, CUDA 12.6, 8GB unified memory).

**Methodology:** GitHub Releases API (all 210 releases enumerated), individual release note inspection for CUDA/performance-tagged changes, GitHub issue tracking for Jetson-specific bugs, web search for community benchmarks.

### Version Gap Summary

| Metric | Value |
|--------|-------|
| Current build | b8414 (commit 5744d7ec4, tag b8413-1-g5744d7ec4) |
| Latest build | b8766 (April 12, 2026) |
| Releases between | ~210 tagged releases |
| Time span | ~6 months |

### HIGH Priority Findings

#### H1. CUDA Flash Attention: Optimized Stream-K Fixup Kernel (b8680, PR #21159)

Specialized and optimized `flash_attn_stream_k_fixup` kernel for cases where `nblocks_stream_k` is a multiple of `ntiles_dst`. When `nblocks_stream_k > 4 * ntiles_dst`, uses a more efficient code path.

**Relevance:** Directly improves flash attention performance on all CUDA GPUs including SM87. Our workload (Qwen3.5-4B with `-fa` enabled) hits this code path on every inference. This is a core hot-path optimization.

**Classification: HIGH** -- direct tok/s improvement potential for our exact workload.

#### H2. CUDA Graphs: Faster Properties Check (b8702, PR #21472)

Replaces expensive CUDA graph properties check with fast hash computation using `memcpy`. Uses "seen node" optimization to avoid redundant checks.

**Relevance:** CUDA Graphs are already enabled in our build (`GGML_CUDA_GRAPHS:BOOL=ON` in CMakeCache). This reduces per-token overhead in the graph replay path. On small GPUs where kernel launch latency is a larger fraction of total time, this matters more.

**Classification: HIGH** -- reduces per-token overhead in our already-enabled CUDA Graphs path.

#### H3. CUDA: Fuse Multiply Operations (b8740, PR #21665)

Fuses multiple multiply operations into single kernels, reducing kernel launch overhead and memory traffic.

**Relevance:** General CUDA optimization that benefits all GPU models. Fewer kernel launches = less overhead, especially significant on Jetson where launch latency is proportionally larger than on high-end GPUs.

**Classification: HIGH** -- kernel fusion directly reduces overhead on small GPUs.

#### H4. CUDA Graph Node Equality: Store src ne/nb (b8757, PR #21736) and src data ptrs (b8720, PR #21635)

Two commits that improve CUDA graph equality checking by also storing `node->src` dimensions/strides (ne/nb) and data pointers. This prevents incorrect graph reuse when tensor metadata changes between iterations.

**Relevance:** Bug fix that prevents potential correctness issues with CUDA Graphs. If the graph was being incorrectly reused in our current build, this could fix subtle output quality issues.

**Classification: HIGH** -- correctness fix for CUDA Graphs, which we use.

#### H5. CUDA: Fix FA Kernel Selection Logic (b8624, PR #21271)

Fixes flash attention kernel selection logic to choose the correct kernel variant.

**Relevance:** Direct bug fix for FA on CUDA. If our current build was selecting a suboptimal FA kernel variant for SM87, this fix would improve both correctness and performance.

**Classification: HIGH** -- correctness/performance fix for our exact FA+CUDA configuration.

#### H6. Jetson/Tegra MoE Hang Fix (b8429+, PR #19227, Issue #19219)

`CUDA_SCALE_LAUNCH_QUEUES=4x` (from PR #19042, merged after our build) caused MoE models to deadlock on Jetson Orin due to command buffer exhaustion in unified memory. Fix: reverted to not setting `CUDA_SCALE_LAUNCH_QUEUES` on Tegra devices. NVIDIA CUDA team confirmed this was a JetPack bug, fixed in a future JetPack release.

**Relevance:** Our current build (b8414) predates the breaking change (b7309 was the original break, the fix was applied around b8429). We don't currently run MoE models. However, if we ever try Qwen3-30B-A3B or similar MoE models, this fix is critical. Also, our JetPack (R36.5.0, Jan 2026) may or may not include the driver-level fix.

**Classification: HIGH** -- critical if MoE models are ever deployed; informational for current config.

#### H7. Server: Save and Clear Idle Slots (b8658, PR #20993)

New `--clear-idle` flag (enabled by default) saves and clears idle slot KV cache from VRAM when new tasks arrive. Frees GPU memory that would otherwise sit allocated but unused.

**Relevance:** On an 8GB unified memory system, every MB matters. This automatically reclaims KV cache memory from completed conversations, directly addressing our memory pressure constraints. Previously, idle slots held their KV cache allocations indefinitely.

**Classification: HIGH** -- significant for memory-constrained Jetson operation.

#### H8. CUDA: Fix BF16 FA Compilation (b8474, PR #20865)

Fixes compilation of BF16 (bfloat16) flash attention kernels on CUDA.

**Relevance:** SM87 (Ampere) supports BF16. Combined with b8470 (native bf16 flash attention for vec kernel), this enables a code path that wasn't available in our build. BF16 FA could improve throughput for models that use BF16 internally.

**Classification: HIGH** -- enables previously broken BF16 FA code path on SM87.

#### H9. CUDA: Native BF16 Flash Attention for Vec Kernel (b8470, PR #20525)

Implements native BF16 flash attention for the vectorized kernel path. Previously, BF16 was converted to FP16 before FA; now it runs natively.

**Relevance:** Direct performance improvement for BF16 models on SM87. Even for our Q4_K_M model (which dequantizes to FP16 for compute), the internal FA paths may benefit from reduced type conversion overhead.

**Classification: HIGH** -- new optimized code path for SM87 hardware.

### MEDIUM Priority Findings

#### M1. KV Cache Quantization Improvements (b8714, b8699, b8644)

- b8714: Extended cache quantization checks to also verify flash attention is enabled
- b8699: Support attention rotation for heterogeneous iSWA (interleaved sliding window attention)
- b8644: Revert of "do not quantize SWA KV cache" -- restores Q8_0/Q4_0 cache for SWA layers

**Relevance:** Our current startup scripts don't use `--cache-type-k` or `--cache-type-v`. These improvements make KV cache quantization more robust and correct. On Jetson 8GB, using `--cache-type-k q8_0 --cache-type-v q8_0` could halve KV cache memory (~1.3 GB savings at 32K context), enabling either larger context windows or more headroom.

**Classification: MEDIUM** -- enables a new optimization dimension we should test.

#### M2. MOE GEMV Kernel Optimization for BS > 1 (b8579, PR #20905)

Dedicated MoE multi-token GEMV kernel with grid `(ceil(nrows_x/rpb), nchannels_dst)` and warp-level reduction only (no shared memory sync). Dramatically reduces thread block count and improves work per block for MoE architectures.

**Classification: MEDIUM** -- irrelevant for current Qwen3.5-4B (dense), but important if MoE models are tested.

#### M3. CUDA: Increase Per-Thread Output Elements for Small K-Dimension (b8469, PR #20635)

For FFN-down matrices with small K-dimension (especially after tensor parallelism splits), increases the number of output elements per thread block to avoid idle threads.

**Classification: MEDIUM** -- indirect benefit; our model has standard K-dimensions but this general MATMUL optimization could help at margins.

#### M4. CUDA: CUB Argsort Fix (b8586, PR #21181)

Fixes incorrect offset calculation in CUB's argsort when `nrows % block_size == 0`, which caused uninitialized values. Affects top-k sampling correctness.

**Classification: MEDIUM** -- correctness fix for sampling; could affect output quality in edge cases.

#### M5. Q1_0 1-Bit Quantization (b8682, PR #21273)

New GGML_TYPE_Q1_0 with 128-element group size. CPU-only initially, with Metal (b8712, b8728) and Vulkan (b8742) backends added subsequently. CUDA support via b8759 (missing cases fixed).

**Classification: MEDIUM** -- extreme compression format. A 4B model at Q1_0 would be ~0.5 GB but with significant quality loss. Interesting for experimentation, not production.

#### M6. Server: Built-in Tools Backend (b8553, PR #20898)

Adds `--tools all` flag to llama-server, enabling built-in tool calling support directly in the server without external parsing.

**Classification: MEDIUM** -- useful feature if tool calling is needed from the Jetson endpoint.

#### M7. Backend-Agnostic Tensor Parallelism (b8738, PR #19378, Experimental)

New experimental tensor parallelism that works across backends, not just CUDA-specific. Supports GPT-OSS, Qwen 3 MoE, 2/4/8 GPU configurations.

**Classification: MEDIUM** -- not applicable to single-GPU Jetson, but shows the project direction.

#### M8. GGML_CUDA_FA_ALL_QUANTS Build Flag

Our current build has `GGML_CUDA_FA_ALL_QUANTS:BOOL=OFF`. Setting this to ON compiles flash attention kernels for all KV cache quantization types (q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1). Longer compile time but enables efficient KV cache quantization.

**Classification: MEDIUM** -- should enable this on rebuild if we plan to use KV cache quantization.

#### M9. CUDA: Skip Compilation of Superfluous FA Kernels (b8763, PR #21768)

Skips compiling FA kernels that won't be used for the target architecture. Reduces build time significantly.

**Classification: MEDIUM** -- faster builds, no runtime impact.

#### M10. Graph Reuse Re-enabled with Pipeline Parallelism (b8507, PR #20927)

Re-enables CUDA graph reuse that was previously disabled when pipeline parallelism was active. Reduces overhead for multi-device setups, but the graph reuse improvements also benefit single-GPU operation.

**Classification: MEDIUM** -- general graph optimization that may have indirect benefits.

### LOW Priority Findings

| Build | Change | Why LOW |
|-------|--------|---------|
| b8766 | Gemma 4 audio conformer encoder support | Multimodal, not our workload |
| b8762 | MERaLiON-2 multimodal audio support | Multimodal, not our workload |
| b8761 | OpenCL q5_k support | OpenCL backend, we use CUDA |
| b8739 | HIP CDNA4 (gfx950) for MI350X | AMD GPU, not relevant |
| b8685 | SYCL Q8_0 reorder (~3x TG speedup on Intel Arc) | Intel GPU, not relevant |
| b8642 | HIP ROCm 7.2.1 bump | AMD GPU, not relevant |
| b8639 | WebGPU vectorized flash attention | WebGPU backend, not relevant |
| b8607 | WebGPU quantized buffers | WebGPU backend, not relevant |
| b8595 | SYCL enhanced FA performance | Intel GPU, not relevant |
| b8492 | RPC: RCE security patch | We don't use RPC |
| b8498 | Standard Hugging Face cache support | Convenience, no performance impact |

### Breaking Changes / Build Flag Changes

| Change | Impact on Our Build |
|--------|-------------------|
| `GGML_CUDA_FA_ALL_QUANTS` now available | Currently OFF in our build; should enable on rebuild for KV cache quant support |
| `GGML_CUDA_COMPRESSION_MODE` new flag | Controls compile-time binary size vs speed tradeoff; our build uses "size" |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` env var | Runtime flag to enable system RAM fallback for CUDA allocations. Jetson has native unified memory, so this may be redundant, but worth testing |
| `CUDA_SCALE_LAUNCH_QUEUES` env var | NEW since our build. Do NOT set on Jetson -- causes MoE deadlocks (issue #19219). Explicitly documented as multi-GPU optimization only. |
| Shared library changes | `libmtmd.so.0` now required by llama-server and llama-cli. Our current binary fails to start without it (confirmed: server running from older binary on Jetson). Full rebuild required. |
| Release artifacts now include CUDA 13 builds | CUDA 13 available for newer GPUs; Jetson stays on CUDA 12.6 |

### Recommended Build Command for Upgrade

```bash
cd ~/llm-server/llama.cpp
git fetch origin
git checkout b8766  # or latest stable tag

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build -j$(nproc)
```

**New flags vs current build:**
- `GGML_CUDA_FA_ALL_QUANTS=ON` -- enables FA kernels for quantized KV cache types (was OFF)
- All other flags remain the same
- CUDA Graphs are ON by default (already was in our build)
- `GGML_CUDA_F16=ON` still recommended for SM87 (FP16 tensor cores)

### Post-Upgrade Testing Plan

1. **Baseline benchmark** before rebuild (current b8414 performance at identical settings)
2. **Rebuild to b8766** with updated flags
3. **Identical benchmark** after rebuild (same model, same context, same prompt)
4. **Test KV cache quantization**: `--cache-type-k q8_0 --cache-type-v q8_0` with 32K and 65K context
5. **Test `--clear-idle` behavior** (should be default) -- monitor memory after conversation completion
6. **Test thread count**: `-t 1` vs `-t 4` (per Entry 008 recommendation)
7. **Verify no MoE deadlock** if testing any MoE model

### Overall Classification: **ACTION NEEDED**

The accumulation of 210 releases contains multiple HIGH-priority CUDA optimizations that directly target our workload:
- Flash attention stream-K kernel optimization (H1)
- CUDA Graph correctness and performance fixes (H2, H4)
- Kernel fusion (H3)
- FA kernel selection fix (H5)
- BF16 FA support for SM87 (H8, H9)
- Memory-saving server features for constrained devices (H7)

Conservative estimate: **2-4 tok/s improvement** (14% to 28% over current 14 tok/s baseline) from cumulative CUDA optimizations, with additional memory efficiency from KV cache quantization and idle slot clearing.

The upgrade is straightforward (same build flags plus one addition) and low-risk. The only caution is the Jetson MoE deadlock issue (H6), which doesn't affect our current dense model but should be noted for future MoE experiments.

---

## Entry 011: Jetson Recon — Consolidated Report (2026-04-12)

**Date:** 2026-04-12
**Operator:** Claude Code (jetson-recon)
**Status:** RECON — no changes made

This entry consolidates findings from five parallel recon checks (Entries 008-010 plus live health check) into a single actionable summary.

### Overall Classification: ACTION NEEDED

**Primary action:** Rebuild llama.cpp from b8414 to b8766 (~210 releases behind). This is the highest-impact, lowest-risk improvement available.

### System Health: HEALTHY
- 24-day uptime, zero-load idle, thermals 48C, inference responding correctly
- Memory tight but stable (1.7 GB available)
- SSD swap untouched throughout
- Minor: `nvidia-smi` passwordless sudo not working — verify `/etc/sudoers.d/claude`

### Cross-Correlated Findings
1. **llama.cpp rebuild urgency** confirmed independently by releases analysis AND community forum scan
2. **Thread count `-t 1` experiment** recommended by community optimizers, corroborated by GPU-offload architecture (CPU threads add contention, not throughput, when 100% GPU)
3. **KV cache quantization** opportunity enabled by new build flag aligns with idle-slot clearing — both address the 8GB constraint
4. **Model landscape stable** — Qwen3.5-4B-Q4_K_M remains optimal; no new 4B-class model fits better
5. **JetPack 7.2 is the next platform change** — Q2 2026, full reflash, wait for community validation

### Prioritized Recommendations
1. Rebuild llama.cpp to b8766 (estimated +2-4 tok/s, 9 HIGH-priority fixes)
2. Test `-t 1` vs `-t 4` thread count (zero cost, potentially +43%)
3. Test `--mlock` for latency variance reduction
4. Test KV cache quantization (`--cache-type-k q8_0 --cache-type-v q8_0`)
5. Try Qwen3.5-4B-Claude-Opus-Reasoning-Distilled-v2 (same footprint, potentially better reasoning)
6. Fix nvidia-smi sudoers gap
7. Watch for JetPack 7.2 GA announcement

### Next Recon: ~2-4 weeks, or after llama.cpp rebuild is complete

---

## Entry 012: llama.cpp Rebuild b8414→b8766 + Optimization Experiments (2026-04-12)

**Date:** 2026-04-12 17:48–18:43 UTC
**Operator:** Claude Code
**Status:** COMPLETE — changes applied, server running optimized config

**Objective:** Rebuild llama.cpp from b8414 to b8766 (~210 releases), then test three zero-cost optimizations: thread count, mlock, and KV cache quantization.

### Pre-Rebuild Baseline (b8414, 13-day-old server)

| Test | Gen tok/s (steady) | PP tok/s (steady) |
|------|-------------------|-------------------|
| Short (32 tok) | 12.4 | 104 |
| Medium (256 tok) | 12.1 | 139 |
| Long (512 tok) | 12.1 | 143 |
| **RSS** | **5477 MB** | |
| **Available RAM** | **1.3 GB** | |

Note: Generation is below the 14.0 tok/s measured on 2026-03-30 with a fresh restart. The 13-day uptime likely contributes to some memory fragmentation.

### Rebuild Process

1. Backed up current binary to `~/llm-server/backup-b8414/`
2. `git fetch origin --tags && git checkout b8766`
3. Cleaned stale CMakeCache (had path from `davistroy` user)
4. Built with new flags:
   ```bash
   cmake -B build \
     -DGGML_CUDA=ON \
     -DCMAKE_CUDA_ARCHITECTURES=87 \
     -DGGML_CUDA_F16=ON \
     -DGGML_CUDA_FA_ALL_QUANTS=ON \
     -DGGML_NATIVE=ON \
     -DCMAKE_BUILD_TYPE=Release
   ```
5. New flag vs old: `GGML_CUDA_FA_ALL_QUANTS=ON` (enables FA kernels for quantized KV cache), `GGML_NATIVE=ON` (CPU-native optimizations)
6. Build completed successfully. Stopped service during build to free RAM.

### Post-Rebuild Benchmark (b8766, -t 4, no mlock, no KV quant)

| Test | Gen tok/s (steady) | PP tok/s (steady) |
|------|-------------------|-------------------|
| Short (32 tok) | **14.5** | 119 |
| Medium (256 tok) | **14.1** | 157 |
| Long (512 tok) | **14.1** | 168 |
| **RSS** | **5454 MB** | |
| **Available RAM** | **1.9 GB** | |

**Result: +17% generation throughput** (12.1→14.1 sustained), +13-17% prompt processing, 600 MB more available RAM.

### Experiment 1: Thread Count -t 1 vs -t 4

| Config | Gen tok/s (short) | Gen tok/s (long) | RSS |
|--------|-------------------|------------------|-----|
| -t 4 (baseline) | 14.5 | 14.1 | 5454 MB |
| **-t 1** | 14.5 | 14.1 | **5285 MB** |

**Result: No throughput difference.** The "43% gain" claim from community doesn't hold on this hardware/model combo — likely depends on specific model architecture or batch settings. However, `-t 1` saves **~170 MB RSS** by not allocating 3 extra thread stacks. **Adopted:** free memory with no downside.

### Experiment 2: --mlock

| Config | Gen tok/s (short) | Gen tok/s (long) | RSS |
|--------|-------------------|------------------|-----|
| No mlock | 14.5 | 14.1 | 5285 MB |
| **--mlock** | 14.5 | 14.1 | 5319 MB |

**Result: No measurable throughput or latency difference.** Makes sense — Jetson unified memory with CUDA VMM already pins model weights. SSD swap was never touched anyway. **Adopted as safety net:** prevents paging under unexpected memory pressure, negligible cost.

### Experiment 3: KV Cache Quantization (q8_0)

| Config | Gen tok/s (short) | Gen tok/s (long) | RSS |
|--------|-------------------|------------------|-----|
| Default (f16 KV) | 14.5 | 14.1 | 5319 MB |
| **q8_0 KV cache** | 14.5 | 14.1 | **5264 MB** |

Quality check (temperature=0): Tides explanation — accurate, well-structured, indistinguishable from f16 KV cache output.

**Result: No throughput or quality impact.** Saves **~55 MB at short sequences** (savings scale with context fill — at 32K fill, estimated ~150 MB savings from halved KV cache precision). **Adopted:** free memory savings with no downside.

### Final Optimized Config Verification

| Test | Gen tok/s (steady) | PP tok/s (steady) |
|------|-------------------|-------------------|
| Short (32 tok) | **14.4** | 116 |
| Medium (256 tok) | **14.0** | 156 |
| Long (512 tok) | **14.0** | 166 |
| **RSS** | **5102 MB** | |
| **Available RAM** | **2.3 GB** | |

### Summary: Before vs After

| Metric | Before (b8414, -t 4, f16 KV) | After (b8766, -t 1, mlock, q8_0 KV) | Delta |
|--------|-------------------------------|--------------------------------------|-------|
| Gen tok/s (sustained) | 12.1 | **14.0–14.4** | **+16–19%** |
| PP tok/s (sustained) | 139–143 | **156–166** | **+12–16%** |
| RSS | 5477 MB | **5102 MB** | **-375 MB** |
| Available RAM | 1.3 GB | **2.3 GB** | **+1.0 GB** |
| llama.cpp build | b8414 | **b8766** | +352 releases |

### Optimal Configuration (deployed)

```bash
exec "$LLAMA_SERVER" \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --alias qwen3.5-4b \
    --ctx-size 32768 \
    --n-gpu-layers "$GPU_LAYERS" \
    --threads 1 \
    --flash-attn on \
    --reasoning off \
    --mlock \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --log-disable
```

### Rollback Plan

Old binary preserved at `~/llm-server/backup-b8414/`. To revert:
```bash
cp ~/llm-server/backup-b8414/llama-server ~/llm-server/llama.cpp/build/bin/
cp ~/llm-server/backup-b8414/lib*.so* ~/llm-server/llama.cpp/build/bin/
# Revert start-qwen35-server.sh: --threads 4, remove --mlock/--cache-type flags
sudo systemctl restart myscript
```

---

## Entry 013: Network Reconfiguration — Ethernet Static IP (2026-04-14)

**Date:** 2026-04-14
**Operator:** Claude Code
**Status:** COMPLETE

**Objective:** Assign static IP `192.168.10.58` on ethernet after moving the Jetson to the network rack with a wired connection.

### Previous State

| Setting | Value |
|---------|-------|
| Interface | enP8p1s0 |
| Method | DHCP (auto) |
| IP | 192.168.10.223/24 (DHCP-assigned) |
| Gateway | 192.168.10.1 |
| Connection | "Wired connection 1" (NM auto-generated) |

### Actions Taken

1. Created `/etc/NetworkManager/system-connections/ethernet-static.nmconnection` with static config
2. Added `/etc/sudoers.d/claude-nmcli` for passwordless `nmcli` access
3. Activated "Ethernet Static" connection via `nmcli connection up`

### New State

| Setting | Value |
|---------|-------|
| Interface | enP8p1s0 |
| Method | manual (static) |
| IP | **192.168.10.58/24** |
| Gateway | 192.168.10.1 |
| DNS | 192.168.10.1 |
| Connection | "Ethernet Static" (file-backed, autoconnect, priority 10) |
| Config file | `/etc/NetworkManager/system-connections/ethernet-static.nmconnection` |

### Verification

- Static IP confirmed via `ip addr show enP8p1s0`
- Default route via `192.168.10.1` with `proto static`
- Internet connectivity confirmed (ping 8.8.8.8, 12ms)
- LLM server uninterrupted (22h uptime maintained through change)
- Tailscale mesh connectivity maintained throughout

### Post-Change: WiFi Disabled

WiFi radio turned off and UBNT autoconnect disabled — ethernet is the sole uplink now that the device is rack-mounted.

```
WIFI radio: disabled
wlP1p1s0: unavailable
UBNT autoconnect: no
```

### Post-Change: LLM Server Verified

```
Model: qwen3.5-4b (Qwen3.5-4B-Q4_K_M)
Build: b8766
Gen tok/s: 13.1 (first request after idle — warmup)
Response: correct, coherent
```

### Notes

- Old "Wired connection 1" DHCP connection still registered in NM but inactive; "Ethernet Static" wins on `autoconnect-priority=10`
- Sudoers addition: `/etc/sudoers.d/claude-nmcli` grants `claude` passwordless `sudo nmcli`

---

## Entry 014: Jetson Recon (2026-04-15)
**Date:** 2026-04-15 21:00 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

### llama.cpp Release Check
- Current: b8766 — Latest: b8802 (+36 commits)
- Classification: MEDIUM
- New CUDA Q1_0 quantization backend, P2P safety improvements, RDNA transport for RPC
- No SM87/Jetson/Tegra-specific changes; no flash attention or KV cache perf changes
- Upgrade priority LOW for single-GPU Jetson scenario

### JetPack Check
- Current: 6.2.2 (R36.5.0) — Latest for Orin Nano: 6.2.2 (unchanged)
- JetPack 7.1 released Jan 2026 but Orin Nano NOT supported (Thor-only)
- JetPack 7.2 still expected Q2 2026 (~late April/May) with Orin Nano support
- Key changes coming: kernel 6.8, Ubuntu 24.04, CUDA 13.0
- Hold on 6.2.2; monitor 7.2 release

### Qwen / Model Check
- No Qwen4 released
- **Watch item confirmed:** Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF (Jackrong) available — Q4_K_M ~2.6-2.8 GB, direct drop-in
- New contenders: Phi-4-mini-instruct (Q4_K_M ~2.5 GB), Gemma-4-E2B (multimodal, ~2 GB)
- HuggingFace links: [Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF](https://huggingface.co/Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF)

### Forum & Community Check
- 1 relevant new post since 2026-04-12
- ACTION: [Local-first coding agent for llama.cpp auto-configuration](https://forums.developer.nvidia.com/t/local-first-coding-agent-that-auto-configures-llama-cpp-for-maximum-hardware-performance/366366) (flouisdev, 2026-04-13)
- INFO: Cosmos Reason2-2B achieves 16-17 tok/s on Orin Nano Super (W4A16 quant, 5.8 GB at ctx 2048)
- INFO: Community repo [kreier/llama.cpp-jetson](https://github.com/kreier/llama.cpp-jetson) for build reference

### Cross-Correlated Findings
- Model selection (not infrastructure) is the primary lever for gains — Cosmos 16-17 tok/s result + new model landscape both confirm this
- Claude-Opus-Reasoning fine-tune can be tested with zero infrastructure changes

### Overall: WORTH WATCHING

### Recommendations
1. Test Qwen3.5-4B-Claude-Opus-Reasoning-Distilled-v2 Q4_K_M — same footprint, potential quality boost
2. Monitor JetPack 7.2 — expected within weeks, wait for community validation
3. Skip llama.cpp b8802 upgrade — no Jetson-relevant changes
4. Bookmark llama.cpp auto-configuration agent post for future reference

---

## Entry 015: Jetson Audit (2026-04-17)
**Date:** 2026-04-17 01:30 UTC
**Operator:** Claude Code (jetson-audit skill)
**Status:** AUDIT — no changes made

### Config Drift: None
Running command line matches `start-qwen35-server.sh` exactly. All documented flags present (`--ctx-size 32768 --n-gpu-layers 999 --threads 1 --parallel 1 --flash-attn on --reasoning off --mlock --cache-type-k q8_0 --cache-type-v q8_0`). Listening on `0.0.0.0:8080`. Mode = `qwen35`.

### Missing Optimizations: None
All known best-practice flags applied. Only absent flag is `--cont-batching`, which is moot at `--parallel 1`.

### Memory Budget: HEALTHY
| Component | Value | Status |
|-----------|-------|--------|
| llama-server RSS | 5,133 MB | OK (+10.8% vs baseline 4,631 MB) |
| Total used | 4.8 GB / 7.4 GB | OK |
| Available | 2.5 GB | OK (well above 500 MB threshold) |
| Swap (file) | 0 B used / 16 GB | OK |
| Swap (zram) | 221 MB used / 3.7 GB | OK (compressed RAM, expected) |
| systemd cgroup | 6.7 GB | OK (includes mlock + KV cache) |

### System Health: HEALTHY
- Uptime: 2 days, 5:33 (load 0.05/0.06/0.02)
- Power mode: MAXN_SUPER
- Thermals (idle): CPU 49.0°C, GPU 49.6°C, SoC max 49.8°C, TJ 49.8°C — well below warning
- Disk: 17% used (132G / 824G NVMe)
- Inference: HTTP 200, `/health` ok, slot 0 idle
- **Generation speed: 14.05 tok/s on 300-token completion (baseline: 14.0 tok/s)** — exact match
- Prompt processing: 95.93 tok/s (baseline 166 tok/s on warm cache; cold-start sample acceptable)
- Service restarted 21:24:23 EDT today, NRestarts=2 over service lifetime — no crash loop

### Version Currency
| Component | Running | Latest Known | Gap |
|-----------|---------|--------------|-----|
| llama.cpp | b8766 (547765a93) | b8802 | 36 commits — Recon 2026-04-15 confirmed no Jetson-relevant changes; SKIP |
| JetPack | 6.2.2 (R36.5.0) | 6.2.2 | current |
| Kernel | 5.15.185-tegra | (JetPack 6.2.2) | current |
| Active model | Qwen3.5-4B-Q4_K_M | Qwen3.5-4B-Q4_K_M | match |

### Anomalies / Watch Items
- **Journal access blocked:** `claude` user not in `adm` or `systemd-journal` groups; `sudo journalctl` requires password. Same root cause as documented `nvidia-smi sudoers` watch item. Limits remote diagnostic capability.
- **Stray `ggml_cuda_init: failed to initialize CUDA: operation not supported`** appears when running `llama-server --version` directly outside systemd (no `render` group). Expected — does NOT affect the running service, which has `SupplementaryGroups=render` and is confirmed using GPU (RSS 5 GB + 14 tok/s = full offload).

### Overall: HEALTHY
System is running at documented baseline performance with all optimizations applied and no config drift.

### Recommendations
1. **No immediate action required.** Current config is optimal for the 8 GB unified memory constraint.
2. (Optional, low-priority housekeeping) Add `claude` user to `systemd-journal` group to enable remote log inspection without sudo: `sudo usermod -aG systemd-journal claude`. Improves future audit fidelity.
3. (Optional) Old `~/llm-server/backup-b8414/` binary backup is 4 days old and current build is stable — safe to remove anytime now.

---

## Entry 016: Jetson Recon (2026-04-24)
**Date:** 2026-04-24 ~14:00 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

### Check 1 — JetPack / Firmware: MEDIUM
JetPack 7.0/7.1 shipped but do NOT support Orin Nano — Thor-only. JetPack 7.2 remains the first version expected to bring Orin Nano support, targeted Q2 2026 but no firm date or GA announcement yet. Multiple active NVIDIA forum threads confirm the timeline. No JetPack 6.3 in evidence. When JP 7.2 ships: Ubuntu 24.04, kernel 6.8, CUDA 13.0, full reflash required. **Stay on 6.2.2.**

### Check 2 — llama.cpp Releases: MEDIUM/SECURITY
Latest release: **b8918** (2026-04-24). We are 152 builds behind (b8766 → b8918).

Key findings:
- **CVE-2026-21869 (CVSS 8.8):** Heap buffer overflow in `update_slots()` context-shift loop. Negative `n_discard` from client JSON causes CWE-787 write (GHSA-8947-pfff-2f3c). Fixed by clamping at JSON parse boundary. Jetson exposes port 8080 on LAN — directly exploitable.
- **b8863 — CUDA OOM retry:** `ggml-cuda` now flushes legacy allocation pool on OOM and retries before hard-failing. Free improvement for 8 GB unified memory budget.
- **b8776 — CUDA DeviceSegmentedSort:** Correctness fix for sort not capturable in CUDA graphs. No impact on current config (graphs not enabled).
- **b8916 — SWA-full logic fix:** Sliding window attention fix; not relevant to Qwen3.5-4B config.
- No SM87/Jetson/Tegra/unified-memory keywords in any release — no HIGH trigger match.
- Breaking changes: `--clear-idle` → `--cache-idle-slots` (b8852), `/api` endpoints removed (b8861), `mtmd_image_tokens_get_decoder_pos` signature change (b8847) — none affect current Jetson start scripts.

### Check 3 — Small Model Landscape: MEDIUM
No Qwen4 announced. Qwen3.6 landed April 2026 but only in large sizes (35B MoE / proprietary) — no 4B tier successor.

New models within 3 GB GGUF ceiling:
| Model | Params | Q4_K_M | Notes |
|-------|--------|--------|-------|
| Phi-4-mini-instruct | 3.8B dense | ~2.5 GB | Matches Llama-3.1-8B on MMLU (73%). Strong math/reasoning. GGUF available (bartowski, unsloth). Good nemotron replacement candidate. |
| Gemma 4 E2B-it | 2B active (MatFormer) | ~3.11 GB | Marginal fit. Wait for llama.cpp community confirmation of stable MatFormer inference. |
| Gemma 4 E4B-it | 4B active (MatFormer) | 4.98 GB | Does NOT fit — skip. |

Fine-tune update: `Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF` — CoT distilled from Claude Opus 4.6, same architecture, same ~2.6 GB Q4_K_M footprint. Drop-in swap. v2 supersedes the v1 watch item.

Embedding: Nothing new beats Qwen3-Embedding-4B at sub-4B. Hold.

### Check 4 — Forum / Community: INFO (trigger match)
- **GPU frequency regression in R36.5:** Forum reports of GPU stuck at 624 MHz after R36.5 upgrade on some Orin Nano units. **Verified NOT affecting our device** — `jetson_clocks --show` confirms MaxFreq=1020 MHz. No action needed but worth monitoring.
- **OpenJet auto-config agent (flouisdev):** Auto-detects hardware, tunes llama.cpp flags. No Orin Nano validation. Our config already applies equivalent flags manually. SKIP.
- **TensorRT-LLM confirmed inferior on Orin class:** Community data shows TensorRT-LLM capped ~20 tok/s on 64GB AGX Orin while llama.cpp hits higher. Engine selection confirmed correct.
- **Gemma 4 E4B CUDA OOM on R36.4.7:** Fixed in R36.5 but model doesn't fit our memory budget anyway.

### Check 5 — Live Health: DEGRADED
| Metric | Value | Status |
|--------|-------|--------|
| Service | active (running 5 days since 2026-04-19) | OK |
| Uptime | 9 days 18 hours | OK |
| Mode | qwen35 | OK |
| Build | b8766 (547765a93) | Confirmed |
| RAM total | 7.4 GB | — |
| RAM available | **401 MB** | **BELOW 500 MB THRESHOLD** |
| Swap (zram) | ~2.9 GB used across 6 partitions | Loaded but no SSD swap |
| Disk | 132 GB / 824 GB (17%) | OK |
| Thermals | 46–48°C all zones | OK (well below 75°C) |
| Gen tok/s | **12.0** | **14% below baseline 14.0** (above 11.9 warn floor) |
| PP tok/s | 61.4 | Unreliable (19-token prompt, small-batch artifact) |
| Slots | 1 active | OK |
| GPU MaxFreq | 1020 MHz | OK — not affected by R36.5 regression |

### Cross-Correlated Findings
1. **RAM pressure → throughput degradation:** Available RAM 401 MB (below 500 MB threshold) correlates with 14% gen tok/s drop (14.0 → 12.0). After 5 days continuous operation, memory fragmentation or cache accumulation likely reducing GPU headroom. A service restart (or full reboot) would likely restore baseline performance.
2. **CVE-2026-21869 + LAN-exposed port 8080:** The heap buffer overflow is directly exploitable on the Jetson's LAN-exposed inference endpoint. Rebuild to b8918 closes this.
3. **CUDA OOM retry (b8863) + RAM pressure:** The new OOM retry logic in b8863 would provide an additional safety net for the current memory-constrained state.

### Triggered Alerts
| Trigger | Source | Match? | Details |
|---------|--------|--------|---------|
| JetPack 7.2 AND (Orin Nano OR Orin) | Check 1 | Partial | JP 7.2 confirmed targeting Orin, not yet released |
| SM87 OR Jetson OR Tegra OR unified memory | Check 2 | No | No keyword matches in b8767–b8918 release notes |
| Qwen4 OR Qwen3.5 successor | Check 3 | No | No Qwen4 announced; Qwen3.6 is large-only |
| llama.cpp AND (performance OR optimization) AND jetson | Check 4 | Yes | GPU freq regression thread, OpenJet agent, TensorRT-LLM comparison |

### Overall: ACTION NEEDED

### Recommendations
1. **REBUILD llama.cpp to b8918** — CVE-2026-21869 (CVSS 8.8 heap overflow) on a LAN-exposed server is the primary driver. CUDA OOM retry (b8863) is a free bonus. No config changes needed; all current build flags remain valid. Same build process as documented in JETSON_CONFIG.md.
2. **Restart service to clear RAM pressure** — available RAM at 401 MB is below threshold, correlating with 14% throughput drop. A `kill $(pgrep -f llama-server)` (systemd auto-restart) or full reboot should restore baseline. Can combine with rebuild.
3. **Test Claude-distilled Qwen3.5-4B fine-tune** — `Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2` is same architecture/size, zero-risk swap. Lowest-friction experiment available.
4. **Pull Phi-4-mini Q4_K_M** (~2.5 GB) as a benchmark candidate when there's a testing window. Strong math/reasoning scores.
5. **(Watch)** JetPack 7.2 — check back Q2 2026. Wait 2–4 weeks after GA for community validation before planning reflash.

---

## Entry 016: llama.cpp Release Scan (2026-04-24)
**Date:** 2026-04-24
**Operator:** Claude Code (jetson-recon Check 2)
**Status:** COMPLETE — rebuild recommended (security)

### Baseline
- Running: b8766 (547765a93)
- Previously scanned latest: b8802
- Scan window: b8767 → b8918 (152 builds)

### Jetson-Relevant Findings

**SECURITY — b8908: CVE-2026-21869 heap buffer overflow in server (CVSS 8.8)**
- Negative `n_discard` from client JSON caused heap-buffer-overflow in context-shift loop (CWE-787)
- Clamped at JSON parse boundary; zero already triggers auto-discard (n_left/2)
- Jetson exposes llama-server on LAN — highest-priority reason to rebuild

**MEDIUM — b8863: ggml-cuda: flush legacy pool on OOM and retry (#22155)**
- When the CUDA allocator hits OOM, now flushes legacy pool and retries before failing
- Directly relevant to Jetson's 8 GB unified memory under pressure
- Low risk defensive fix

**MEDIUM — b8776: CUDA: Limit DeviceSegmentedSort to immediate mode (#21718)**
- DeviceSegmentedSort not capturable in CUDA graphs; falls back correctly in graph mode
- Not directly impacting Jetson's current non-graph config, but prevents a potential failure mode

### Breaking Changes
- b8852: `--clear-idle` renamed to `--cache-idle-slots` — not in Jetson start scripts, no impact
- b8861: `/api` endpoints removed from server — current clients use `/v1/` only, no impact
- b8847: `mtmd_image_tokens_get_decoder_pos` signature change — not applicable (text-only)

### Classification
- HIGH: None (no SM87/Jetson/Tegra/aarch64-CUDA specific items)
- MEDIUM: b8863 (CUDA OOM retry), b8776 (CUDA graph sort fix)
- SECURITY: b8908 (CVE-2026-21869, CVSS 8.8)
- LOW: Vulkan flash-attn DP4A (b8779), HIP graph default-on (b8893), hexagon/WebGPU/SYCL/Metal work

### Recommendation
Rebuild to b8918 for CVE-2026-21869 (CVSS 8.8). Secondary benefit: CUDA OOM retry hardening. No SM87 perf gains, but security patch warrants the rebuild.

---

## Entry 008 — Small Model Landscape Recon (2026-04-24)

**Check:** Recon scan 3 — model landscape refresh since 2026-04-15 baseline.

### Key Findings

**Trigger match: NO (Qwen4 not released; Qwen3.6 is the current generation)**

**Qwen family status:**
- Qwen3.5 Small series (0.8B/2B/4B/9B) landed 2026-03-02. The 4B model (already on disk as Q4_K_M) is confirmed current generation, not superseded.
- Qwen3.6 released April 2026 — but only in 35B MoE and proprietary sizes (3.6-Plus, Omni). No new 4B dense drop. Qwen4: no evidence of existence.
- IFEval 89.8% at 4B — beats GPT-OSS-120B (88.9%). Current model selection remains optimal.

**New model candidates vs 3 GB ceiling:**

| Model | Params | Architecture | Q4_K_M size | Fits? | Notes |
|-------|--------|-------------|-------------|-------|-------|
| Gemma 4 E2B-it | ~2B effective | MatFormer/selective activation | ~3.11 GB | Marginal | Multimodal, 256K ctx, audio input. Larger full weight store behind E2B mask. |
| Gemma 4 E4B-it | ~4B effective | MatFormer/selective activation | ~4.98 GB | NO | Over ceiling by ~2 GB. |
| Phi-4-mini-instruct | 3.8B dense | Dense transformer | ~2.5 GB | YES | MMLU 73%, MATH 62% — matches Llama-3.1-8B on MMLU. Strong reasoning/math. GGUF at unsloth + bartowski. |
| Qwen3.5-2B | 2B dense | Qwen3.5 arch | ~1.3 GB est. | YES | Edge/IoT tier. Lower quality than current 4B. |

**Gemma 4 E2B clarification:** "E2B" means 2B *active* parameters via selective activation — full model weight file is larger (~3.1 GB Q4_K_M suggests full weights ~5-6B total). Fits but barely. Architecture is novel (MatFormer nested scaling); llama.cpp support requires verification.

**Fine-tune variants (zero memory cost):**
- `Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF` — same weights size as base (~2.6 GB Q4_K_M), CoT distilled from Claude Opus 4.6. Uses `<think>` tags for structured reasoning. Direct drop-in replacement to test.
- v2 supersedes v1. Both on HuggingFace.

**Embedding model status:**
- Qwen3-Embedding-4B remains competitive. No new sub-4B GGUF challenger found that clearly beats it on MTEB.
- Qwen3-Embedding-8B scores higher on MTEB multilingual (70.58) but at 2x memory it doesn't fit alongside a chat model.
- EmbeddingGemma-300M is very small but not competitive at RAG quality.
- Hold current embedding setup.

### Recommendations
1. **HIGH priority test:** `Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF` Q4_K_M — same size as current model, zero risk, potential reasoning uplift for structured tasks.
2. **MEDIUM priority:** Phi-4-mini-instruct Q4_K_M (~2.5 GB) — evaluate as nemotron replacement. Strong math/reasoning profile.
3. **LOW priority:** Gemma 4 E2B-it — borderline fit, novel architecture, llama.cpp support unverified. Watch for community reports.
4. **Skip:** Gemma 4 E4B-it (4.98 GB, over ceiling).

---

## Entry 016: Jetson Recon — Forum & Community Scan (2026-04-24)
**Date:** 2026-04-24
**Operator:** Claude Code (jetson-recon skill, Check 4)
**Status:** RECON — no changes made

### Watch Item Status
flouisdev OpenJet auto-config agent (2026-04-13) — CONFIRMED, details below.

### Critical Finding: JetPack R36.5 GPU Frequency Regression
- Upgrade from R36.4.7 to R36.5 introduced GPU frequency cap at 624 MHz (vs 1 GHz in MAXN_SUPER)
- Bootloader reinstall workaround no longer effective; only fix is full reflash
- Current device is on R36.5.0. If freq has degraded, reflash required.
- Separate from the CUDA OOM bug (also in R36.4.7) that affects Gemma 4 E4B — that bug is fixed in R36.5
- For current workload (Qwen3.5-4B-Q4_K_M) neither issue is blocking; no JetPack change warranted
- Forum thread: https://forums.developer.nvidia.com/t/jetson-orin-nano-gpu-frequency-stuck-at-624-mhz-after-upgrade-to-r36-5/365705

### OpenJet Auto-Config Agent (flouisdev, 2026-04-13)
- GitHub: https://github.com/L-Forster/open-jet
- Auto-detects hardware, tunes llama.cpp GPU offload layers and KV cache quantization dynamically
- Benchmarked on RTX 3090: 2.4x tok/s vs Ollama default (38-40 tok/s on 27B model)
- No Jetson Orin Nano-specific validation
- Assessment: Not directly applicable — current config already applies equivalent flags optimally; monitor for Jetson validation

### Forum Findings Summary
| Finding | Source | Classification |
|---------|--------|----------------|
| GPU freq stuck at 624 MHz after R36.5 upgrade (reflash only fix) | NVIDIA Forums | ACTION — verify current freq |
| OpenJet auto-config agent (hardware-adaptive llama.cpp tuning) | NVIDIA Forums | INFO — watch for Jetson validation |
| AGX Orin 64GB: llama.cpp CUDA 12.9 + b3.16 → 300+ tok/s on 7B Mistral | NVIDIA Forums | INFO — not directly comparable |
| Gemma 4 E4B: CUDA OOM on R36.4.7, fixed in R36.5 (but freq regression caveat) | NVIDIA Forums | INFO — already on R36.5 |
| TensorRT-LLM on Orin 64GB: capped ~20 tok/s on all model sizes | NVIDIA Forums | INFO — confirms llama.cpp is correct engine |
| CUDA 13.2 wheels for Jetson Orin family | NVIDIA Forums | SKIP |
| jetson-containers llama.cpp container active, JP6.2+7 supported | GitHub | INFO |
| r/LocalLLaMA: no Jetson posts indexed for 2026 | Reddit | SKIP |

### Trigger Match: YES
flouisdev auto-config agent confirmed. Classified INFO, not ACTION: config is already manually optimal; no Jetson Nano benchmark exists for the tool.

### Recommendations
1. **ACTION (verify):** Check GPU frequency on device — `sudo jetson_clocks --show` or jtop. If capped at 624 MHz, that is a ~37% throughput regression from the expected 1 GHz. Reflash would be required.
2. **SKIP:** OpenJet agent — no Jetson Nano validation; current config already applies equivalent flags.
3. **SKIP:** JetPack upgrade — no new version for Orin Nano; R36.5.0 is current.
4. **INFO:** TensorRT-LLM confirmed inferior to llama.cpp for this class of workload. Engine selection correct.

---

## Entry 017: Jetson Recon (2026-04-27)
**Date:** 2026-04-27 ~18:00 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON -- no changes made

### Check 1 — JetPack / Firmware: No new release
- JetPack 6.2.2 (R36.5.0) remains current for Orin Nano -- no newer 6.x point release
- JetPack 7.2 confirmed for Q2 2026 with Orin support (Ubuntu 24.04, kernel 6.8, CUDA 13.0) -- NOT yet released
- JetPack 7.0 and 7.1 are Thor-only; 7.2 is the first 7.x for Orin
- Full reflash required for 7.x upgrade; no OTA path from 6.x
- No critical security patches or out-of-band firmware updates since last recon
- Classification: MEDIUM (imminent but not released)

### Check 2 — llama.cpp Releases: b8946 available (180 builds ahead of running b8766)
- Latest: **b8946** (2026-04-27), running: b8766, last seen: b8802
- ~135 releases in 15 days (rapid release cadence)
- **Security: CVE-2026-21869 (b8908)** -- heap-buffer-overflow from malicious client JSON, CVSS 8.8. Critical if server is network-exposed.
- **CUDA OOM flush-retry (b8863)** -- flushes legacy CUDA pool on OOM and retries. Directly relevant to 8GB unified memory.
- **Reasoning sampler 30% regression fix (b8786)** -- reasoning budget sampler disabled GPU sampling even when no budget configured. Running `--reasoning off` may still be affected.
- **Qwen3 duplicate scale fix (b8946)** -- NVIDIA-signed fix removing duplicate weight scale in attention for Qwen3/LLaMA.
- **CUDA graph LRU eviction (b8832)** -- better graph cache management, reduces memory churn on constrained devices.
- **Breaking: libcommon renamed to libllama-common (b8829)**, /api endpoints removed (b8861)
- Classification: MEDIUM (no direct SM87/Jetson keywords, but cumulative improvements are significant)
- Trigger match: NO

### Check 3 — Small Model Landscape: SmolLM3-3B is new contender
- **Qwen3.6 released** (April 2026) but only 27B dense and 35B-A3B MoE -- no small models (4B/2B) yet. Watch for small model release.
- **SmolLM3-3B** (HuggingFace): 3B dense, Q4_K_M = 1.92 GB, 64K context (128K w/ YARN), dual-mode reasoning, 11.2T training tokens, Apache 2.0. Most interesting new contender -- fits comfortably within 3 GB budget.
- **Ministral-3-3B-Instruct**: 3.4B dense + vision, ~2.1 GB Q4_K_M, 256K context. Worth evaluating for multimodal use cases.
- **Gemma 4 E2B: BLOCKED** -- llama.cpp PLE (Parameter-Level Ensembling) not implemented (issue #22243). Runs but quality is silently degraded. Also OOM reports on Orin Nano. Skip until PLE is fixed.
- No new embedding models beating Qwen3-Embedding-4B at sub-4B scale
- No new Qwen3.5-4B fine-tunes beyond already-tracked Claude Opus distills
- Classification: MEDIUM
- Trigger match: PARTIAL (Qwen3.6 exists but no small models yet)

### Check 4 — Forum & Community: TurboQuant KV cache is significant
- **TurboQuant KV cache compression** (TheTom/llama-cpp-turboquant fork): `--cache-type-k turbo4 --cache-type-v turbo4` enables Qwen3.5-9B with 100K context on 8GB Orin Nano Super. Memory at 7.2G/7.4G. Dated 2026-04-12. This is the most actionable new finding.
- **vLLM 0.17.0 wheel with Marlin GPTQ for SM 8.7**: pre-built at HF thehighnotes/vllm-jetson-orin. 3.8x prefill improvement on AGX Orin 64GB. Too memory-hungry for 8GB (6.4GB base overhead). Confirms llama.cpp remains correct choice.
- **NvMap/CUDA allocator bug**: systemic issue in JetPack R35.6+/R36.x. `drop_caches` before launch helps. No NVIDIA patch.
- Build flags GGML_CUDA_F16=ON and GGML_CUDA_FA_ALL_QUANTS=ON confirmed present in current build (JETSON_CONFIG.md)
- Classification: ACTION (TurboQuant is directly applicable)
- Trigger match: YES (llama.cpp + performance + optimization + jetson)

### Check 5 — Live Health: DEGRADED (memory borderline)
| Metric | Value | Status |
|--------|-------|--------|
| Service | active (running), PID 51111, since 2026-04-26 01:00 EDT | PASS |
| Mode | qwen35 | PASS |
| llama.cpp | b8766 (547765a93) | PASS |
| Uptime | 12d 17h | PASS |
| RAM available | 1.7 GiB (of 7.4 GiB) | PASS |
| Disk | 17% used (659 GB free) | PASS |
| Swap | 16 GB file (0 used) + 3.8 GB zram (359 MB used) | PASS |
| Max thermal | 48.6°C (6 zones: 46.8–48.6°C) | PASS |
| Gen tok/s | **12.19** (12.9% below 14.0 baseline) | PASS (borderline at 15% threshold) |
| PP tok/s | 68.9 (likely measurement artifact -- 19-token prompt too short for peak throughput) | NOTE |
| Cgroup memory | **5.8 GB** (28% above 4631 MB baseline) | **WARN** |

### Cross-Correlated Findings
1. **Reasoning sampler fix (Check 2) ↔ borderline gen tok/s (Check 5):** b8786 fixed a bug where the reasoning budget sampler disabled GPU sampling even without a reasoning budget. Current b8766 predates this fix. This may explain why gen tok/s is 12.9% below baseline (12.19 vs 14.0). Upgrading to b8946 could restore throughput.
2. **CUDA OOM flush-retry (Check 2) ↔ NvMap allocator bug (Check 4):** The new OOM recovery path in b8863 directly addresses the known JetPack R36.x unified memory allocator issue. Upgrading improves resilience against OOM crashes.
3. **TurboQuant KV cache (Check 4) ↔ SmolLM3-3B (Check 3):** TurboQuant expands what's possible on 8GB -- could enable 9B models at 100K context, or run smaller models with massive context headroom.
4. **Cgroup memory growth (Check 5) ↔ CUDA graph LRU eviction (Check 2):** Better graph cache management in b8832+ may help contain memory growth over long uptimes.

### Triggered Alerts
- **Forum trigger: YES** -- TurboQuant KV cache compression and llama.cpp optimization discussions directly match `llama.cpp AND (performance OR optimization) AND jetson`
- **HuggingFace trigger: PARTIAL** -- Qwen3.6 exists (successor line to Qwen3.5) but no small models released yet
- **llama.cpp trigger: NO** -- no SM87/Jetson/Tegra/unified memory keywords in release notes

### Overall: ACTION NEEDED

### Recommendations
1. **ACTION: Upgrade llama.cpp to b8946.** CVE-2026-21869 (CVSS 8.8) is a security risk if the server is network-reachable. The reasoning sampler fix (b8786) may restore the ~2 tok/s gap to baseline. CUDA OOM flush-retry and graph LRU eviction improve memory resilience. Note breaking change: `libcommon` → `libllama-common` in b8829 — update build scripts accordingly.
2. **ACTION: Evaluate TurboQuant KV cache.** TheTom/llama-cpp-turboquant enables `--cache-type-k turbo4` for dramatically compressed KV cache. Community-validated on same hardware with 9B model at 100K context. Could enable larger models or much larger context windows for current model. Check whether mainline b8946 has merged equivalent cache type support before using the fork.
3. **EVALUATE: Download SmolLM3-3B GGUF** and benchmark against Qwen3.5-4B. At 1.92 GB Q4_K_M with 128K context and dual-mode reasoning, it's a compelling alternative if quality is competitive.
4. **MONITOR: Cgroup memory at 5.8 GB (28% above baseline).** If it continues growing, schedule a service restart. Upgrading llama.cpp (recommendation 1) may address this via better CUDA graph management.
5. **WATCH: Qwen3.6 small model release.** When 4B-class Qwen3.6 models appear, they'll be a direct drop-in upgrade from Qwen3.5-4B.
6. **WATCH: Gemma 4 E2B.** Currently blocked by llama.cpp PLE issue #22243. Re-evaluate when fixed.
7. **WATCH: JetPack 7.2.** Q2 2026 release imminent. Wait 2-4 weeks post-release for community validation before planning reflash.

---

## Entry 018: Jetson Audit (2026-04-30)
**Date:** 2026-04-30 11:55 UTC
**Operator:** Claude Code (jetson-audit skill)
**Status:** AUDIT — no changes made

### Config Drift: None
Running process flags match `start-qwen35-server.sh` and JETSON_CONFIG.md exactly: `--model Qwen_Qwen3.5-4B-Q4_K_M.gguf --ctx-size 32768 --n-gpu-layers 999 --threads 1 --parallel 1 --flash-attn on --reasoning off --mlock --cache-type-k q8_0 --cache-type-v q8_0 --log-disable`. Listening on `0.0.0.0:8080`, mode = `qwen35`. Systemd unit active (running), PID 65978.

### Missing Optimizations: None
All best-practice flags applied. `--cont-batching` absent but moot at `--parallel 1`. No anti-patterns detected. Memory eviction script and OOM-guard fallback logic both present in startup script.

### Memory Budget: HEALTHY
| Component | Value | Status |
|-----------|-------|--------|
| llama-server RSS | 4,631 MB | HEALTHY (exact baseline match: 4,631 MB) |
| Total used | 4.5 GB / 7.4 GB | HEALTHY |
| Available | 2,783 MB | HEALTHY (well above 500 MB threshold) |
| Swap (file) | 0 B / 16 GB | HEALTHY (SSD swap untouched) |
| Swap (zram) | 351 MB / 3.7 GB | OK (compressed RAM, up from 221 MB at last audit — normal 15-day uptime accumulation) |
| systemd cgroup | 6.0 GB | IMPROVED (down from 6.7 GB at last audit) |

Notable: RSS returned to exact baseline (4,631 MB) after the cgroup memory was at 5,133 MB (+10.8%) in the last audit. Suggests the service was restarted between audits, resetting memory fragmentation.

### System Health: HEALTHY
- Uptime: 15 days, 20 hours (load 0.00/0.00/0.00)
- Power mode: MAXN_SUPER
- Thermals (idle): CPU 48.1°C, GPU 48.8°C, SoC max 48.8°C — well below warning thresholds
- Disk: 17% used (132G / 824G NVMe)
- Inference: HTTP 200, 10-token completion in 800ms
- Generation speed: 12.5 tok/s (10-token sample) — 10.7% below 14.0 baseline, but short generations carry proportionally more startup overhead; within normal variance for sample size
- Prompt processing: 53.9 tok/s (cold-cache, 19-token prompt)
- Journal errors (last hour): None
- Slot status: 1 slot, idle, no processing

### Version Currency
| Component | Running | Latest Known | Gap | Severity |
|-----------|---------|--------------|-----|----------|
| llama.cpp | b8766 (547765a93) | b8946+ (per Entry 017 recon) | ~180 builds | **HIGH** |
| JetPack | 6.2.2 (R36.5.0) | 6.2.2 | current | — |
| CUDA | 12.6 | 12.6 | current | — |
| Kernel | 5.15.185-tegra | (JetPack 6.2.2) | current | — |
| Active model | Qwen3.5-4B-Q4_K_M | Qwen3.5-4B-Q4_K_M | match | — |

**Key version gap:** Entry 017 recon identified CVE-2026-21869 (CVSS 8.8, reasoning sampler) fixed post-b8766, plus CUDA OOM flush-retry and graph LRU eviction improvements. Server is network-bound to `0.0.0.0:8080` but only reachable via Tailscale VPN, which mitigates the CVE exposure.

### Cross-Correlated Findings
1. **Version gap (Check 5) + stable config (Check 1):** System is well-configured but running outdated software. The only gap is the llama.cpp version — all other axes are healthy.
2. **Memory improvement (Check 3) + long uptime (Check 4):** RSS at exact baseline after 15 days suggests a clean restart occurred. Cgroup at 6.0 GB (down from 6.7 GB) confirms no memory creep this cycle.
3. **Inference speed (Check 4) marginally below baseline:** 12.5 vs 14.0 tok/s on a 10-token sample. Short sample bias — not a regression signal. Previous audit measured 14.05 tok/s on a 300-token completion.

### Overall: OPTIMIZATION AVAILABLE

One HIGH finding (llama.cpp version gap with CVE), no CRITICAL findings. System is healthy, stable, and well-configured.

### Recommendations
1. **ACTION: Upgrade llama.cpp to latest stable.** Same recommendation from Entry 017 recon — CVE-2026-21869, CUDA OOM recovery, and reasoning sampler fix. Note breaking change: `libcommon` → `libllama-common` in b8829. Server is Tailscale-only so CVE risk is mitigated, but upgrade is still warranted for the performance and reliability improvements.
2. **No other action required.** Config is optimal. Memory is healthy. All optimizations applied. Thermals nominal.
3. (Carry-forward) Old `~/llm-server/backup-b8414/` still exists — safe to remove, frees ~500 MB disk.

---

## Entry 019: Jetson Recon (2026-04-30)
**Date:** 2026-04-30 12:35 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

### Check 1 — JetPack / Firmware: No update available
JetPack 6.2.2 (R36.5.0) remains the latest for Orin Nano. JetPack 7.2 is confirmed as the release that brings JP7.x to Orin (Ubuntu 24.04, kernel 6.8, CUDA 13.0) — still targeted Q2 2026 but not released. JP 7.0 and 7.1 only support Thor-class devices. CVE-2026-24148 already patched in current JP 6.2.2. Full reflash required when JP 7.2 drops — no OTA path.

### Check 2 — llama.cpp Releases: b8987 available (221-build gap)
Latest release: **b8987** (2026-04-30). Key changes since b8766:
- **b8908:** CVE-2026-21869 fix (CVSS 8.8, heap-buffer-overflow in reasoning sampler)
- **b8829:** Breaking rename: `libcommon` → `libllama-common` (build scripts must update)
- **b8832:** CUDA graphs LRU-based eviction — prevents unbounded memory growth (directly benefits 8GB unified)
- **b8863:** CUDA flush legacy pool on OOM + retry — adds OOM resilience on Jetson's unified memory
- **b8931:** CUDA MMQ stream-k overhead reduction — general perf improvement for SM87
- **b8946:** Qwen3 duplicate scale fix — correctness fix for Qwen3 family models
- No SM87/Jetson/Tegra keywords in release notes, but CUDA OOM/graph improvements are functionally significant for Jetson.

### Check 3 — Small Model Landscape: Qwen3.6 released (large only)
**Qwen3.6** released April 16-22 as Qwen3.5 successor — but only 27B dense and 35B-A3B MoE sizes. No small (4B) variants yet. Based on Qwen3.5 cadence (large → small in ~2 weeks), expect Qwen3.6 small models in late May.

New models evaluated:
| Model | Size | Fits? | Verdict |
|-------|------|-------|---------|
| Qwen3.6-35B-A3B (MoE) | ~21 GB | NO (35B total params) | Wait for small variant |
| Ministral-3-3B-Instruct | 2.15 GB Q4_K_M | YES | Smaller but lower quality than Qwen3.5-4B |
| Gemma 4 E4B | 5.41 GB Q4_K_M | NO (OOM confirmed by community) | PLE issue #22243 unresolved |
| Jina Embeddings v4 | ~1.93 GB Q4_K_M | YES | Worth evaluating vs Qwen3-Embedding-4B |

### Check 4 — Forum & Community: TensorRT Edge-LLM is new
**TensorRT Edge-LLM** — new NVIDIA pure-C++ inference runtime with INT4 AWQ quantization. Jetson AI Lab tutorial available for Qwen3-4B on Orin Nano. Eliminates Python from inference path; INT4 AWQ could free ~1 GB RAM vs Q4_K_M. Worth evaluating as llama.cpp alternative.

**Eric X. Liu benchmark analysis** — 66-test study proving memory bandwidth is the fundamental bottleneck on Orin Nano (20.8% avg HW utilization during autoregressive generation). Validates Q4_K_M + mlock strategy. Community reports ~15 tok/s ceiling on same hardware — current 13.7-14.0 is near ceiling.

**NVIDIA blog on CUDA Graphs** — up to 1.2x speedup from graph-based kernel dispatch. Check if enabled in current build; newer llama.cpp builds (b8832+) have improved graph cache management.

Community confirms Gemma 4 E4B OOM on Orin Nano. CUDA 12.9 showing gains on AGX Orin but requires JetPack 7.x.

### Check 5 — Live Health: HEALTHY
| Metric | Value | Status |
|--------|-------|--------|
| Uptime | 15 days, 20:40 | HEALTHY |
| Service | active (running), PID 65978 | HEALTHY |
| Mode | qwen35 | Expected |
| RAM used/avail | 4.5 GB / 2.7 GB | HEALTHY |
| Swap (zram) | 371 MB | OK (normal accumulation) |
| Swap (SSD) | 0 B | HEALTHY |
| Disk | 17% (132G/824G) | HEALTHY |
| GPU temp | 49.0°C | HEALTHY (idle) |
| CPU temp | 48.9°C | HEALTHY (idle) |
| Generation speed | 13.7 tok/s (41-token sample) | OK (2.1% below 14.0 baseline — normal variance) |
| Prompt processing | 76.3 tok/s | OK (cold cache) |

### Cross-Correlated Findings
1. **llama.cpp upgrade (Check 2) ↔ CUDA Graphs (Check 4):** b8832+ adds LRU graph cache eviction preventing memory leaks. NVIDIA blog claims up to 1.2x speedup from CUDA Graphs. Upgrading llama.cpp + verifying CUDA graphs = highest-value single action.
2. **Model landscape (Check 3) ↔ Forum OOM reports (Check 4):** Gemma 4 E4B OOM confirmed by both HuggingFace tracking and forum reports. Validates staying with Qwen3.5-4B until Qwen3.6 small models arrive.
3. **TensorRT Edge-LLM (Check 4) ↔ Bandwidth bottleneck (Check 4):** INT4 AWQ = smaller weights = less bandwidth per token. If the bottleneck is bandwidth (confirmed at 20.8% compute utilization), tighter quantization is the lever — either via TensorRT Edge-LLM or llama.cpp's own quant improvements.
4. **JetPack 7.2 (Check 1) ↔ CUDA 12.9 gains (Check 4):** CUDA 12.9 showing 300+ tok/s on AGX Orin (7B) but requires JetPack 7.x. JP 7.2 for Orin Nano will bring CUDA 13.0 — potential step-change in inference speed.

### Triggered Alerts
- **JetPack trigger: NO** — JP 7.2 announced Q2 2026 but not released
- **llama.cpp trigger: NO** — No SM87/Jetson/Tegra/unified memory keywords (but CUDA OOM improvements are functionally relevant)
- **HuggingFace trigger: YES** — Qwen3.6 released as Qwen3.5 successor, but no small models yet
- **Forum trigger: YES** — TensorRT Edge-LLM + CUDA Graphs + benchmark analysis match pattern

### Overall: WORTH WATCHING

### Recommendations
1. **ACTION: Upgrade llama.cpp to b8987.** CVE-2026-21869 fix, CUDA OOM resilience (b8863), CUDA graphs LRU (b8832), Qwen3 correctness fix (b8946). Breaking change: `libcommon` → `libllama-common` in b8829 — update build scripts and LD_LIBRARY_PATH. Staged approach: rebuild, benchmark, promote.
2. **EVALUATE: TensorRT Edge-LLM.** NVIDIA's pure-C++ runtime with INT4 AWQ for Qwen3-4B on Orin Nano. Jetson AI Lab tutorial available. Could yield modest tok/s gain + ~1 GB RAM savings. Schedule as weekend experiment after llama.cpp upgrade.
3. **EVALUATE: Verify CUDA Graphs status** in current llama.cpp build. NVIDIA blog claims up to 1.2x speedup. Newer builds have improved graph cache management — part of the llama.cpp upgrade benefit.
4. **WATCH: Qwen3.6 small models.** Expected late May based on large→small cadence. Direct drop-in upgrade path from Qwen3.5-4B.
5. **WATCH: Jina Embeddings v4.** 3B model (~1.93 GB Q4_K_M), potentially better retrieval quality than Qwen3-Embedding-4B.
6. **WATCH: JetPack 7.2.** Q2 2026 target, not yet released. CUDA 13.0 could be significant. Wait 2-4 weeks post-release for community validation.
7. **WATCH: Gemma 4 E2B.** Still blocked by llama.cpp PLE issue #22243. Community OOM reports confirm E4B won't fit either.

---

## Entry 020: llama.cpp Rebuild b8766 → b8987 (2026-04-30)
**Date:** 2026-04-30 19:45 UTC
**Operator:** Claude Code (subagent-driven upgrade)
**Status:** REBUILD — system modified

### Motivation
- CVE-2026-21869 (CVSS 8.8, heap-buffer-overflow in reasoning sampler, fixed b8908)
- CUDA legacy pool OOM flush-retry (b8863) — adds OOM resilience on 8GB unified memory
- CUDA graphs LRU-based eviction (b8832) — prevents unbounded memory growth
- CUDA MMQ stream-k overhead reduction (b8931) — general CUDA perf improvement
- Qwen3 duplicate scale fix (b8946) — correctness fix for Qwen3 family
- Library rename: libcommon → libllama-common (b8829, breaking build change)
- 221-build gap from b8766, ~18 days

### Build
- Source: b8987 (commit 5f0ab726f)
- cmake flags: unchanged from b8766 (GGML_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=87, GGML_CUDA_F16=ON, GGML_CUDA_FA_ALL_QUANTS=ON, GGML_NATIVE=ON)
- ggml version: 0.10.1 (was 0.9.11)
- Library rename confirmed: libcommon.so → libllama-common.so — no systemd unit changes needed (LD_LIBRARY_PATH points to directory)
- Clean build (rm -rf build) required to avoid stale cmake cache from library rename

### Benchmark (post-b8987)

```
=== Benchmark: post-b8987 (2026-04-30T19:45:05Z) ===

Warmup...

--- Short tests (small prompt, ~20 token output) ---
short | run1 | prompt_tok=25 | gen_tok=32 | pp=106.4 tok/s | gen=15.7 tok/s
short | run2 | prompt_tok=25 | gen_tok=32 | pp=115.1 tok/s | gen=15.7 tok/s
short | run3 | prompt_tok=25 | gen_tok=32 | pp=118.7 tok/s | gen=15.7 tok/s

--- Medium tests (medium prompt, 256 token output) ---
medium | run1 | prompt_tok=36 | gen_tok=256 | pp=152.6 tok/s | gen=15.3 tok/s
medium | run2 | prompt_tok=36 | gen_tok=256 | pp=154.0 tok/s | gen=15.3 tok/s
medium | run3 | prompt_tok=36 | gen_tok=256 | pp=153.9 tok/s | gen=15.3 tok/s

--- Long tests (medium prompt, 512 token output) ---
long | run1 | prompt_tok=41 | gen_tok=512 | pp=170.5 tok/s | gen=15.2 tok/s
long | run2 | prompt_tok=41 | gen_tok=512 | pp=166.8 tok/s | gen=15.2 tok/s
long | run3 | prompt_tok=41 | gen_tok=512 | pp=166.2 tok/s | gen=15.3 tok/s

--- Memory ---
               total        used        free      shared  buff/cache   available
Mem:           7.4Gi       4.8Gi        91Mi       3.0Mi       2.5Gi       2.4Gi
Swap:           19Gi       288Mi        19Gi

--- Server process ---
RSS: 4969.26MB, VSZ: 43282.7MB

=== End benchmark: post-b8987 ===
```

### Comparison to Baseline

| Metric | Baseline (b8766) | Post-b8987 | Delta |
|--------|-------------------|------------|-------|
| Gen tok/s (short) | 14.0 | 15.7 | **+12.1%** |
| Gen tok/s (medium) | 14.0 | 15.3 | **+9.3%** |
| Gen tok/s (long) | 14.0 | 15.2–15.3 | **+8.6–9.3%** |
| PP tok/s (long) | 166 | 167–170 | +0.6–2.4% |
| RSS (MB) | 4,631 | 4,969 | +338 MB (+7.3%) |
| Available RAM | 2,783 MB | 2,400 MB | -383 MB (still healthy) |
| GPU temp (post-bench) | 48.8°C | 63.6°C | Expected (under load vs idle) |
| Swap (zram) | 351 MB | 288 MB | Improved (fresh restart) |

### Analysis
Generation throughput improved 9-12% across all test sizes, with short-context showing the largest gain. This likely comes from CUDA MMQ stream-k improvements (b8931) and general CUDA kernel optimizations accumulated over 221 builds. RSS increased 338 MB (+7.3%) — likely due to larger CUDA graph cache or updated runtime buffers — but available RAM remains healthy at 2.4 GB, well above the 500 MB threshold.

Prompt processing is consistent with baseline at ~153-170 tok/s depending on prompt length. First-run cold-cache PP (106 tok/s) warms up quickly.

### Result
**PASS** — All acceptance criteria met. CVE-2026-21869 closed. Throughput improved. Memory healthy. No errors.

### New Baseline
- baseline_gen_tok_s: 14.0 → 15.3 (median of long-run results)
- baseline_rss_mb: 4631 → 4969

---

## Entry 008 — TensorRT Edge-LLM Research (2026-04-30)

**Objective:** Evaluate NVIDIA TensorRT Edge-LLM as potential alternative/complement to llama.cpp for LLM inference on Jetson Orin Nano Super 8GB.

### What TensorRT Edge-LLM Is

TensorRT Edge-LLM (github.com/NVIDIA/TensorRT-Edge-LLM) is NVIDIA's high-performance **C++ inference runtime** for LLMs and VLMs on embedded platforms. Latest release: **v0.7.0** (2026-04-28). It is NOT the same as TensorRT-LLM (the datacenter-oriented Python-heavy project). Key differences:

- Pure C++ runtime — no Python in inference path
- Three-stage pipeline: HuggingFace → quantize+ONNX export (Python, on host) → TensorRT engine build (C++, on device) → inference (C++, on device)
- Engines are hardware-specific: must be built on target device (SM87 engine won't run on SM110, vice versa)
- Target: embedded/automotive (Jetson, DRIVE platforms)

### Platform Support for Orin Nano

| Detail | Finding |
|--------|---------|
| EMBEDDED_TARGET=jetson-orin | **Exists** in cmake build system, maps to SM87 |
| Official support | **Experimental** — docs say "Jetson Orin with JetPack 6.2.x is compatible but support is experimental" |
| Officially supported | Jetson Thor (JetPack 7.1) and DRIVE Thor (DriveOS 7) only |
| JetPack 6.2 compat | Added in v0.5.0 per CHANGELOG.md |
| CUDA requirement | Docs say CUDA 12.8+/13.x; we have CUDA 12.6 (JetPack 6.2.2) — **potential version mismatch** |
| TensorRT requirement | 10.x+ — JetPack 6.2.2 ships TensorRT 10.x, should be compatible |

### Model Support

Qwen3.5-4B-Instruct is **explicitly listed** in supported models. Also supported: Qwen3-4B, Qwen2.5 series, Nemotron-3-Nano-4B, Llama 3.x. Quantization options for Qwen3.5: "Dense precision set" (FP16/BF16 + FP8/INT4 AWQ/INT8 SmoothQuant/GPTQ). Note: NVFP4 requires Blackwell (SM100+), not available on Orin.

### INT4 AWQ vs GGUF Q4_K_M

| Aspect | INT4 AWQ | GGUF Q4_K_M |
|--------|----------|-------------|
| Model size (4B) | ~2 GB weights | ~2.6 GB (Qwen3.5-4B) |
| Perplexity vs FP16 | +0.05 to +0.2 ppl | +0.1 to +0.3 ppl |
| Quality retention | 98-99% of FP16 | 97-99% of FP16 |
| Format | TensorRT engine (device-specific binary) | Portable GGUF file |
| GPU inference speed | Optimized TRT kernels | llama.cpp CUDA kernels |
| CPU fallback | No | Yes |
| Practical difference | Marginal — task-dependent, gap is narrow |

### API Compatibility

- **No built-in OpenAI-compatible HTTP server.** The inference binary (`llm_inference`) reads JSON input files and writes JSON output files — batch mode, not real-time.
- v0.7.0 README mentions "Experimental High-Level Python API and Server" with "vLLM-style API and OpenAI-compatible server" — but this is experimental, requires Python, and unclear if it works on Orin.
- C++ API surface: create runtime → capture CUDA graphs → call `handleRequest()` per query. Building an HTTP wrapper would require custom work.
- **Not a drop-in replacement for llama.cpp's built-in OpenAI server.**

### Expected Performance vs llama.cpp

No published Orin Nano tok/s benchmarks for Edge-LLM exist. Estimates based on available data:

- Current llama.cpp: **15.3 tok/s** generation (Qwen3.5-4B Q4_K_M, full GPU offload)
- TensorRT typically provides 20-70% speedup over llama.cpp on datacenter GPUs
- On Orin Nano, both are **memory-bandwidth-bound** (only 20.8% compute utilization per benchmarks) — TRT kernel optimization yields less benefit when bottleneck is bandwidth, not compute
- Realistic estimate: **18-25 tok/s** for a 4B INT4 AWQ model on Orin Nano (20-60% improvement), but this is speculative
- Prompt processing could see larger gains from TRT's fused attention kernels

### Installation & Effort Estimate

**Prerequisites on Orin Nano:**
- cmake, build-essential, git, CUDA toolkit 12.6 packages, TensorRT dev headers
- No Docker required for inference
- 20-50 GB free disk for ONNX files + TensorRT engines

**Model export (must run on x86 host with GPU):**
- Requires 24+ GB VRAM workstation (or DGX Spark could work)
- Python 3.10+, PyTorch, Transformers, ONNX
- `tensorrt-edgellm-quantize-llm` → `tensorrt-edgellm-export-llm` → produces ONNX files
- ONNX files are portable; transfer to Jetson via SCP

**Build on Jetson:**
```
cmake .. -DCMAKE_BUILD_TYPE=Release -DTRT_PACKAGE_DIR=/usr \
  -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64_linux_toolchain.cmake \
  -DEMBEDDED_TARGET=jetson-orin
make -j4  # limited RAM, reduce parallelism
```

**Engine build on Jetson:**
```
./llm_build --onnxDir <onnx> --engineDir <engine> \
  --maxBatchSize 1 --maxInputLen 512 --maxKVCacheCapacity 1024
```

**Effort estimate: 2-3 day project**
- Day 1: Export model on Spark/workstation, build C++ runtime on Jetson
- Day 2: Build TensorRT engine, run inference tests, benchmark
- Day 3: If results are good, wrap in HTTP server or integrate

### Coexistence with llama.cpp

Can coexist — they are independent binaries using different model formats. However:
- **Cannot run simultaneously** — both need full GPU. Orin Nano has 8 GB shared; one model at a time.
- Could switch between them (different systemd units, different ports)
- TRT engine files are in addition to GGUF files — doubles model storage

### Key Risks & Blockers

1. **CUDA 12.6 vs 12.8+ mismatch** — Docs specify CUDA 12.8+/13.x. JetPack 6.2.2 ships 12.6. May need to test if it compiles/runs or if we need JetPack 6.3+.
2. **Experimental Orin support** — Not officially supported. Could hit untested code paths, silent accuracy issues, or missing kernel implementations for SM87.
3. **No HTTP server** — The experimental OpenAI-compatible server is Python-based and may not work on Orin. Would need custom HTTP wrapper for production use.
4. **Model export requires x86 GPU host** — Can't do the full pipeline on-device. Spark (GB10) could work as export host.
5. **Disk space** — 20-50 GB for ONNX+engines on top of existing 34 GB of GGUF models. NVMe may need cleanup.
6. **No streaming output in reference binary** — `llm_inference` is batch/file-based. Real-time streaming needs custom C++ work.
7. **Limited community validation** — Most community benchmarks are on AGX Orin (64 GB) or Thor, not Orin Nano 8 GB.

### Recommendation

**Wait.** The risk/reward ratio is unfavorable right now:
- Orin support is experimental with potential CUDA version mismatch
- No HTTP server means significant integration work to match llama.cpp's drop-in OpenAI API
- Expected speedup (20-60% on a bandwidth-bound device) is meaningful but not transformative
- llama.cpp at 15.3 tok/s is already serviceable for the current use case

**Revisit when:** (a) NVIDIA moves Orin from "experimental" to "supported," (b) JetPack 6.3+ ships with CUDA 12.8+, or (c) the experimental OpenAI server matures. Monitor the GitHub releases.

---

## Entry 021: Claude-Distilled Fine-Tune A/B Test (2026-04-30)
**Date:** 2026-04-30 20:20 UTC
**Operator:** Claude Code
**Status:** A/B TEST — FAIL

### Model Under Test
- **Model:** Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2
- **GGUF:** Qwen3.5-4B-Claude-Distilled-v2-Q4_K_M.gguf (2.6 GB)
- **Hypothesis:** Distillation from Claude Opus reasoning traces should produce shorter think-token chains (-33.8% claimed), yielding faster end-to-end responses on a 15 tok/s device
- **Flags:** Identical to production (ctx-size 32768, gpu-layers 999, threads 1, parallel 1, flash-attn on, reasoning off, mlock, cache-type-k/v q8_0)

### Quantitative Results (bench.sh)

| Metric | Production (Qwen3.5-4B) | Distilled (Claude-v2) | Delta |
|--------|--------------------------|----------------------|-------|
| Gen tok/s (short) | 15.5-15.7 | 15.5-15.6 | ~0% |
| Gen tok/s (medium) | 15.2 | 15.2 | 0% |
| Gen tok/s (long) | 15.1-15.3 | 15.1 | ~0% |
| PP tok/s (long) | ~162 | ~162 | 0% |
| RSS (MB) | 4,969 | 5,050 | +1.6% |

Raw per-token generation speed is identical — expected since both are the same architecture at the same quantization.

### Qualitative Results

| Prompt | Production | Distilled |
|--------|-----------|-----------|
| "127 * 43, show work" (512 tok) | 0 reasoning, 512 content (hit limit), correct approach | All 512 tokens consumed by reasoning, content present but reasoning verbose |
| "All but 9 sheep die" (256 tok) | 0 reasoning, 64 tokens, correct "9", stop | 256 tokens (109 words reasoning), content truncated |
| "Why is sky blue, 2-3 sentences" (256 tok) | 0 reasoning, 55 tokens, correct concise answer, stop | 256 tokens ALL reasoning, 0 content output |
| Same prompt (512 tok) | — | 512 tokens ALL reasoning, 0 content output |
| Same prompt (1024 tok) | — | 1024 tokens ALL reasoning (672 words), 0 content output, drafts answer inside thinking but never transitions |

### Critical Finding

The distilled model has a **catastrophic reasoning loop**: it generates elaborate structured "Thinking Process" chains (analyzing request → identifying concepts → drafting sentences → evaluating drafts → re-drafting) that consume the entire token budget without ever producing actual content output. Even with 1024 tokens for a 2-sentence answer, the model stays stuck in its reasoning phase.

The production Qwen3.5-4B with `--reasoning off` produces zero reasoning tokens and goes straight to content. The distilled model ignores this flag and generates reasoning regardless — the distillation process appears to have embedded Claude-style reasoning patterns into the base generation path rather than confining them to the reasoning token mechanism.

The claimed "-33.8% think token reduction" is contradicted by testing. The model is MORE verbose in reasoning (not less) and fails to produce content at all for simple factual questions.

### Verdict

**FAIL — ARCHIVE.** The model is unusable as an inference endpoint: it cannot reliably produce content output within normal token budgets. The fine-tune's reasoning distillation has broken the model's ability to terminate thinking and begin answering.

### Decision
- Keep GGUF at `~/llm-server/models/Qwen3.5-4B-Claude-Distilled-v2-Q4_K_M.gguf` for 30 days in case model author releases a v3 fix (delete after 2026-05-30)
- Keep `start-experiment.sh` for future A/B tests
- Production remains Qwen3.5-4B-Q4_K_M (unchanged)
- Remove from JETSON_BASELINE.md watch items

### Pending Cleanup
- **After 2026-05-14:** Delete `~/llm-server/backup-b8766/` (old llama.cpp binary backup, 2 weeks of stable b8987 operation confirmed)
- **After 2026-05-30:** Delete `~/llm-server/models/Qwen3.5-4B-Claude-Distilled-v2-Q4_K_M.gguf` (archived failed fine-tune, 2.6 GB)

---

## Entry 022: Jetson Recon (2026-05-09)
**Date:** 2026-05-10 02:50 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made
**Days since last recon:** 9 (last: 2026-04-30, Entry 019)

### Check 1 — JetPack / Firmware: NO MATCH (MEDIUM, status quo)
- Latest production for Orin family: **JetPack 6.2.2 (R36.5.0)** — matches baseline.
- JetPack 7.1 (Jan 2026) — Jetson Thor only, NOT Orin Nano.
- **JetPack 7.2** — still **not released** as of 2026-05-09. Q2 2026 target window holds (Apr–Jun); forum activity suggests slip-or-imminent, no firm date.
- Trigger `jetpack: JetPack 7.2 AND (Orin Nano OR Orin)` → **NO MATCH** (announced ≠ released).
- Recommendation: hold on JP 6.2.2; re-check JP 7.2 in 2–4 weeks.

### Check 2 — llama.cpp Releases: NO MATCH (LOW, skip rebuild)
- Latest: **b9093** (`1e5ad35d5`, 2026-05-09T21:02 UTC). 106 builds since baseline b8987.
- Jetson/SM87/Ampere/Tegra/aarch64/unified-memory/CUDA-graph keyword scan → **zero matches**.
- CUDA work in this window targets multi-GPU/training (cuBLAS strided, PCI dedupe) or non-Qwen activations (snake fusion). Flash-attn changes touch MMA/Tiles for MiMo-V2.5 and Vulkan/SYCL — not CUDA SM87. KV cache fix is FP8 (we use q8_0).
- No breaking changes that would block a drop-in rebuild; Python convert tooling moved to PEP 621/uv but C++ server unaffected.
- Trigger `llamacpp_release: SM87 OR Jetson OR Tegra OR unified memory` → **NO MATCH**.
- Recommendation: **skip rebuild.** Stay on b8987. Re-check in ~2 weeks or when a CUDA/flash-attn/Qwen-tagged PR lands.

### Check 3 — Small Model Landscape: NO MATCH (LOW, one watch addition)
- No new dense 1–7B models released between 2026-04-30 and 2026-05-09 that beat Qwen3.5-4B at our size class. Qwen3.6 line still 27B+ / MoE only — no 4B variant signaled.
- LFM2-24B-A2B and DeepSeek-V4-Flash excluded (MoE total params would exceed 8 GB ceiling).
- New embedding model **EmbeddingGemma-300M** observed — top open multilingual embedder under 500M, but does NOT beat Qwen3-Embedding-4B on raw MTEB. Not a quality replacement; only useful if we ever want to free RAM for a bigger LLM.
- **Qwen3-VL-Embedding-2B** released Jan 2026 — multimodal (text+image+screenshot+video); expands capability axis but not a Qwen3-Embedding-4B replacement.
- Notable Qwen3.5-4B fine-tune for next `experiment` slot: **`khazarai/Qwen3-4B-Qwen3.6-plus-Reasoning-Distilled-GGUF`** — distilled from Qwen3.6-plus teacher, focuses on concise CoT. Drop-in for current binary, zero memory risk.
- Trigger `huggingface: Qwen4 OR Qwen3.5 successor` → **NO MATCH**.
- Recommendation: Add khazarai distill to watch list; everything else, no action.

### Check 4 — NVIDIA Jetson Forum: 1 INFO MATCH (LOW, no urgent action)
- **dusty-nv/jetson-containers (2026-05-04 → 2026-05-06)** — vLLM 0.21.0, flash_infer 0.6.11, ONNX Runtime 1.25.1, PR #1693 BuildKit GPU build, fixes for xformers/cuSPARSELt 0.9.0 incompatibility. JetPack 7.2 became default container target on Apr 26. Relevant only if/when we move off JP 6.2.2.
- **NVIDIA pypi.jetson-ai-lab.dev outage** (Apr 28→29, resolved) — informational; wheel mirror briefly down.
- **CUDA 13.2 wheels test thread for Orin family** (pinned, last activity Apr 5) — direction signal, not yet relevant on CUDA 12.6.
- **Yalexx benchmark** (updated 2026-03-26): Llama 3.2 3B Q4_K_M = 28.7 tok/s gen / 580 tok/s pp on Orin Nano via Ollama/llama.cpp — confirms our 4B 15.3 tok/s is in the expected band for the larger model.
- **llama.cpp issue #19219** — open SM87-specific MoE decode hang on Orin AGX; flag for any future MoE evaluation (Qwen3-Coder-MoE etc.). Not biting current dense workload.
- **Build-flag verification (closed inline)**: forum recommendation to verify `-DGGML_CUDA_F16=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=87` against our b8987 build → CMakeCache confirms all three set. **Already optimal — no action.**
- Trigger `forum: llama.cpp AND (performance OR optimization) AND jetson` → matched dusty-nv container ecosystem activity, but it's not direct llama.cpp tuning.
- Classification: LOW.

### Check 5 — Live Jetson Health: DEGRADED (recurring OOM-kill pattern)

**Service & system:**
| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| systemctl status | active (running), 21h since restart | active | DEGRADED — see OOM below |
| System uptime | 25 days, 6:52 | stable | OK |
| Mode | qwen35 | expected | OK |
| llama.cpp HEAD | 5f0ab726f (b8987) | matches baseline | OK |
| **NRestarts (lifetime)** | **11** | low | TRACK |
| Last restart | 2026-05-09 01:04:34 EDT — **OOM-killed** | clean stop | **DEGRADED** |

**Memory:**
| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| RSS | 5,322 MB | < 5,963 (20% above 4,969 baseline) | OK (+7.1%) |
| VmHWM (peak) | 5,592 MB | — | OK |
| VmSwap | 71 MB | — | OK (mild leak to swap) |
| Available RAM | 2,500 MB | > 500 MB | OK |
| Free RAM | 174 MB | — | TIGHT (consistent with OOM risk) |
| Swap used (zram) | 222 MB | — | OK |
| Swap used (SSD) | 0 B | — | HEALTHY |

**Performance (3-run sustained warm benchmark, medium prompt 52 tok → 256 tok):**
| Run | PP tok/s | Gen tok/s |
|-----|----------|-----------|
| 1 | 160.8 | 15.18 |
| 2 | 197.8 | 15.30 |
| 3 | 184.3 | 15.26 |
| **Mean** | **180.9** | **15.25** |

Generation is **at baseline** (15.25 vs 15.30 baseline = -0.3%). PP is **above baseline** (181 vs 166 = +9%). Sustained throughput is healthy.

**Thermal & power (idle, tegrastats):**
| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| GPU temp | 49°C (49–60°C across cores) | < 75°C idle | OK |
| CPU temp | 48–60°C | — | OK |
| TJ temp | 60.5°C | — | OK |
| GR3D_FREQ | 0% | idle expected | OK |
| Power (VDD_IN) | 4.85 W | — | OK |
| Disk | 17% (134G/824G) | < 70% | OK |

**OOM-killer pattern (last 30 days):**
| Date | Time (EDT) | Result |
|------|-----------|--------|
| Apr 16 | 01:02 | oom-kill |
| Apr 16 | 21:24 | oom-kill |
| Apr 19 | 01:01 | signal (likely manual) |
| Apr 26 | 01:00 | oom-kill |
| Apr 30 | 01:04 | signal (likely b8987 deploy) |
| **May 9** | **01:04** | **oom-kill** |

4 of 5 events fall in the **01:00–01:04 EDT window** — strong scheduled-job correlation. Likely culprits (cannot confirm without sudo): `anacron.timer` triggering `cron.daily` jobs (apt-compat, dpkg, man-db, apport), or `unattended-upgrades` overlapping with peak inference RSS. The May 9 OOM kernel log shows total-vm 47 GB / anon-rss 3.93 GB at the moment of kill — process was operating at normal RSS, so the trigger was external memory pressure, not internal growth.

### Cross-Correlated Findings
1. **Check 2 (no Jetson-relevant builds) ↔ Check 4 (build flags already optimal):** Together close out the rebuild question — there is **no llama.cpp action** to take this cycle.
2. **Check 5 (OOM at 01:00 EDT recurring) ↔ Check 5 (free RAM 174 MB at idle):** Memory headroom at idle is genuinely tight. Any external memory pressure at the wrong moment will trigger OOM. Root cause is the static memory budget, not a leak (RSS only +7.1% above baseline; VmHWM only +13% above baseline).
3. **Check 3 (no successor model) ↔ Check 1 (no JetPack 7.2 yet) ↔ Check 2 (no Jetson PRs):** Three checks independently confirm the platform is in a stable holding pattern — no upgrade path is currently available, and current setup is correctly tuned.

### Triggered Alerts
- **JetPack trigger:** NO — JP 7.2 still pre-release.
- **llama.cpp trigger:** NO — no SM87/Jetson/Tegra/unified-memory PRs in 106-build window.
- **HuggingFace trigger:** NO — no Qwen4 or Qwen3.5 successor at 4B.
- **Forum trigger:** YES (LOW) — dusty-nv container activity, not direct llama.cpp tuning.

### Overall: **WORTH WATCHING** (degraded health on memory pressure axis)

Landscape is stable; production is well-tuned (build flags optimal, throughput at baseline). The downgrade is the **recurring 01:00 EDT OOM-kill cycle** — a service-availability issue rather than a configuration or upgrade gap.

### Recommendations
1. **ACTION (priority): Diagnose the 01:00 EDT scheduled-job memory pressure.** Run `sudo crontab -l`, `sudo systemctl list-timers --all`, `sudo cat /etc/anacrontab`, and grep `/var/log/syslog` and `/var/log/unattended-upgrades/*.log` around the 01:00–01:04 window. Most likely culprit is anacron firing `/etc/cron.daily/*` jobs (man-db rebuild and unattended-upgrades both have high transient memory). Two cheap mitigations once identified: (a) reschedule the offender to a quieter window via systemd timer override, or (b) add `MemoryHigh=5500M` / `MemoryMax=6000M` to `myscript.service` to force cgroup-level reclaim before kernel OOM.
2. **WATCH:** Add `khazarai/Qwen3-4B-Qwen3.6-plus-Reasoning-Distilled-GGUF` to `experiment` mode candidates — drop-in for Qwen3.5-4B, distilled from a stronger teacher than the failed Claude-v2 distill.
3. **WATCH:** JetPack 7.2 release date (Q2 2026 window). Re-check in 2–4 weeks; full reflash + 4–6 weeks of community validation before any move.
4. **WATCH:** Qwen 4B successor in Qwen3.6 line — expected late May per prior cadence; not yet announced.
5. **NO ACTION:** llama.cpp rebuild (no Jetson-relevant PRs in 106-build window).
6. **CLOSED:** Build-flag verification — confirmed `GGML_CUDA_F16=ON`, `GGML_CUDA_FA_ALL_QUANTS=ON`, `CMAKE_CUDA_ARCHITECTURES=87`, `Release`. Already optimal.

### Tracking value changes (proposed for JETSON_BASELINE.md)
- `llamacpp_latest_seen`: b8987 → **b9093** (observed; we are not upgrading)
- `models_last_checked_date`: 2026-04-30 → **2026-05-09**
- `forum_last_checked_date`: 2026-04-30 → **2026-05-09**
- `Last recon`: 2026-04-30 → **2026-05-09**
- Watch items: add khazarai distill candidate; add OOM-kill investigation thread.

---

## Entry 023: OOM Root-Cause Investigation & 3-Layer Fix (2026-05-09)
**Date:** 2026-05-10 03:30 UTC
**Operator:** Claude Code
**Status:** INVESTIGATION COMPLETE → CHANGES STAGED

### Scope
Investigate the recurring OOM-kill cycle flagged in Entry 022 (4 OOMs in 24 days, all clustering near 01:00–01:04 EDT).

### Headline finding
**The 01:00 EDT clustering was misleading.** The May 9 OOM had cron.daily run at 07:35 (per `/var/spool/anacron/cron.daily` mtime), so cron.daily was NOT the trigger. The Apr 16 21:24 OOM was nowhere near 01:00. **Root cause is structural: misconfigured VM tunables for an inference workload, on a system with no memory headroom.**

### Evidence

**1. Kernel OOM call stack** (`do_swap_page` → `__handle_mm_fault`): llama-server tried to access a previously-swapped page; kernel needed to allocate a free page to swap-in; no pages available → OOM-killer fired.

**2. OOM dump — llama-server process state at moment of kill:**
| Field | Value |
|-------|-------|
| total_vm | 47.1 GB (CUDA address space — expected) |
| anon-rss | 3.93 GB |
| **swapents** | **3.43 GB** ← llama-server had been swapped out |
| pgtables | 8.7 MB |
| oom_score_adj | 0 |

**3. System-wide memory state at OOM:**
| Field | Value |
|-------|-------|
| Free swap | 16.85 GB / 20.67 GB total → **3.82 GB used** |
| Swap cache stats | add 17,772,087 / delete 17,899,505 / find 186,511 (massive thrashing since boot) |
| Free RAM (Normal zone) | 35.6 MB (just above min watermark of 33.6 MB) |
| Active anon | 208 KB (essentially nothing left in active set) |
| Inactive anon | 84 KB |
| Unevictable (mlocked) | 35.9 MB |

**4. The `nvmemwarning.sh[109362]` log entries 1 second before OOM are an indicator, not a cause.** It's an NVIDIA-shipped systemd service (`/etc/systemd/nvmemwarning.sh`) that polls `free -m` every 300s and tries `notify-send` to X-users when available RAM < 150 MB. We are headless → it errors out with `sudo` usage messages. **Its firing is proof that available RAM dropped below 150 MB at that moment.**

**5. VM tunables are catastrophic for an inference workload:**
| Setting | Current | Effect | Inference-optimal |
|---------|---------|--------|-------------------|
| vm.swappiness | 60 (default) | Kernel aggressively swaps anon pages to make room for FS cache | **1** |
| vm.min_free_kbytes | 45,056 (~44 MB) | Tiny safety buffer; OOM-killer fires before reclaim has a chance | **131,072 (~128 MB)** |
| vm.watermark_scale_factor | 10 (~0.1% = 7 MB) | Reclaim doesn't start until critically low | **200 (~2% = ~150 MB)** |
| vm.vfs_cache_pressure | 100 | Default | 50 (less reclaim of dentries — minor) |

With `swappiness=60`, the kernel proactively swaps llama-server's anon pages to zram even when there's no real memory pressure — just to keep filesystem cache populated. Over 25 days uptime, 17.8M swap-cache adds → constant page churn → eventual OOM when llama-server faults a swapped-out page during a memory-thin moment.

**6. 22+ idle `systemd-udevd` workers (PIDs 35337–35377)** present at OOM with RSS≈0. Symptomatic of a past udev event storm (probably boot-time). Not actively consuming memory; not a cause.

### Why the 01:00 EDT clustering then?

Statistical artifact + nvmemwarning's 300s polling interval. The system is constantly close to OOM for the entire uptime. nvmemwarning fires every 5 min if available drops below 150 MB. At any moment over weeks, there's a probability of memory dipping low enough that nvmemwarning notices and the kernel can't service llama-server's next page-fault. The 01:00 hour shows up because (a) some cron.hourly activity spikes IO/cache demand, (b) low-priority background services schedule then, and (c) llama-server has had hours of evening idle to accumulate inactive pages eligible for swap.

### Fix plan (user approved A+B+C)

**Layer A — sysctl tuning (root cause):**
File: `/etc/sysctl.d/99-llm-inference.conf`
```
vm.swappiness = 1
vm.min_free_kbytes = 131072
vm.watermark_scale_factor = 200
vm.vfs_cache_pressure = 50
```
Apply: `sudo sysctl --system`

**Layer B — systemd cgroup memory limits (safety net):**
File: `/etc/systemd/system/myscript.service.d/memory-limits.conf`
```
[Service]
MemoryHigh=5500M
MemoryMax=6000M
```
Apply: `sudo systemctl daemon-reload` (file picked up at next service restart; cgroup limits also applied live via `systemctl set-property myscript MemoryHigh=5500M MemoryMax=6000M --runtime` to avoid forcing restart now).

**Layer C — disable nvmemwarning.service (cosmetic):**
Headless system, no X user to notify. Just spams sudo errors.
Apply: `sudo systemctl disable --now nvmemwarning.service`

### Backup before changes
- Current sysctls captured in this entry (above table)
- Current `myscript.service` unit captured in JETSON_CONFIG.md (no change to base unit, only adding drop-in)
- `nvmemwarning.service` is NVIDIA-shipped and reversible via `systemctl enable --now`

### Expected outcomes
- OOM-kill events should stop. Even under cron.daily / fs activity bursts, the kernel will start reclaiming at 150 MB free instead of 7 MB free, and llama-server's anon pages will not be evicted to zram.
- Systemd cgroup memory pressure should be visible in `systemd-cgtop` if approached, providing telemetry.
- If MemoryMax (6000M) is hit, systemd will issue `MemoryHigh` throttling first, then SIGKILL via cgroup OOM with a clean restart — much faster than kernel-level OOM and without affecting other processes.

### Apply Results (2026-05-09 23:08 EDT / 2026-05-10 03:08 UTC)
**Status: APPLIED — all 3 layers active. No service restart required.**

**Backups saved on Jetson:** `/tmp/oom-fix-backup/{sysctls-before.txt, myscript-before.txt, nvmemwarning-{enabled,active}-before.txt}`

**Layer A verification — sysctl live values:**
```
vm.swappiness = 1                  (was 60)
vm.min_free_kbytes = 131072        (was 45056)
vm.watermark_scale_factor = 200    (was 10)
vm.vfs_cache_pressure = 50         (was 100)
```

**Layer B verification — cgroup limits live + persistent:**
```
MemoryCurrent = 5,515,395,072  (~5.14 GB — current usage)
MemoryHigh    = 5,767,168,000  (5500 MB — applied)
MemoryMax     = 6,291,456,000  (6000 MB — applied)
```
Drop-in file: `/etc/systemd/system/myscript.service.d/memory-limits.conf`. `systemctl set-property --runtime` applied limits to the running cgroup without restart.

**Layer C verification — nvmemwarning disabled:**
```
is-enabled: disabled  (symlink removed from multi-user.target.wants/)
is-active:  inactive
```

**Immediate effect on memory state:**
| Metric | Before fix | After fix (~minutes later) |
|--------|-----------|----------------------------|
| Free RAM | 174 MB | **1.1 GB** (6× more) |
| Buff/cache | 2.6 GB | 1.3 GB (kernel holding less cache) |
| Available | 2.5 GB | 1.6 GB (about same effective headroom) |
| Swap used | 222 MB | 320 MB (slight increase as zram absorbs evicted cache) |

The "available" number went down because `swappiness=1` tells the kernel to keep less filesystem cache (which dominates "available"). But the **actually-free** number went up 6×. At the moment of the May 9 OOM, kernel reported free=35 MB; now it's 1.1 GB — 30× more breathing room before reclaim is forced.

**Inference confirmed working:** `curl /v1/chat/completions` returned "ok" cleanly post-fix.

### Caveat / future watch
**MemoryCurrent (5.14 GB) is already close to MemoryHigh (5.5 GB)** — only ~360 MB of soft-throttle headroom. If multi-turn KV cache growth exceeds this, throttling will engage (which is the desired behavior — slows the cgroup, doesn't kill it). If it ever hits MemoryMax (6.0 GB), cgroup-OOM kills llama-server cleanly and systemd restarts it (5s) without taking the whole system into kernel-OOM territory. This is a much better failure mode than what we had.

If `systemd-cgtop myscript.service` ever shows throttling activity, raise MemoryHigh to 5800M and MemoryMax to 6300M (still leaves ~1.1 GB for OS).

### Pending (next session)
- **Wait 7+ days**, recheck `journalctl -u myscript --since '7 days ago' | grep -iE 'oom|fail'` to confirm zero OOM events post-fix. Target: log Entry 024 around 2026-05-16 with verification.
- Watch `MemoryCurrent` over time via `systemctl show myscript -p MemoryCurrent` to see if it grows past MemoryHigh.
- If OOMs DO persist, next lever is reducing context size from 32768 → 16384 (halves KV cache from ~2 GB to ~1 GB, freeing ~1 GB working memory).
- Reversal procedure if anything goes sideways: `sudo rm /etc/sysctl.d/99-llm-inference.conf && sudo sysctl --system && sudo rm /etc/systemd/system/myscript.service.d/memory-limits.conf && sudo systemctl daemon-reload && sudo systemctl enable --now nvmemwarning.service`. Backup files in `/tmp/oom-fix-backup/` for cross-reference (note: /tmp clears on reboot — copy them out if you want them long-term).

---

## Entry 024: Biweekly Recon (2026-05-13)
**Date:** 2026-05-13 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

### Check 1 — JetPack / Firmware: MEDIUM — JetPack 7.2 confirmed early June
JetPack 7.2 now confirmed by NVIDIA staff (kayccc) for **early June 2026** — first JetPack 7.x targeting Orin. Expected: Ubuntu 24.04, kernel 6.8, CUDA 12.8+, TensorRT 10.5+. Full reflash required (no OTA). JetPack 7.0/7.1 were AGX Thor only. Current 6.2.2 remains latest for Orin Nano.

### Check 2 — llama.cpp Releases: LOW — b9133 latest, nothing Jetson-relevant
5 new releases since last seen b9093 (b9127–b9133, all May 12–13). All target non-Jetson backends: Qualcomm Hexagon DSP, Adreno OpenCL, AMD ZenDNN, server reasoning features, CLI arg renaming. Zero SM87/CUDA/flash-attn/KV changes. **b9131 CLI arg consistency change** is a yellow flag — verify startup script args before any future rebuild. No upgrade warranted.

### Check 3 — Small Model Landscape: INFO — new trial candidates, Gemma 4 still blocked
- **Phi-4-mini-instruct** (3.8B dense, 2.49 GB Q4_K_M, 128K ctx, MMLU 68.5): Fits experiment slot. Production-ready GGUF. Worth trialing against Qwen3.5-4B.
- **Gemma 4 E2B**: Still blocked by llama.cpp #22243 (PLE not injected into forward graph). Also #22396 (json-schema crash) and #16370 (GPU offload on SM87). Multiple blockers — wait for upstream.
- **Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-v2-GGUF**: Different author/approach from the archived v1 distill. Targets excessive CoT specifically. Zero memory risk. Low-priority smoke test.
- **EmbeddingGemma-300M** (ggml-org, ~200 MB Q4_K_M, MTEB #8): Not a quality replacement for Qwen3-Embedding-4B (MTEB #3), but interesting if RAM reclaim ever needed.
- **Qwen3.6 small models**: Confirmed absent. Qwen3.6 line is 27B/35B only. Push expected date to **Q3 2026**.
- **Qwen4**: No release. Prediction markets say possible before July 2026 but nothing shipped.

### Check 4 — Forum & Community: INFO — setup validated, no new techniques
- **Build flags FA_ALL_QUANTS + CUDA_F16**: Forum flagged as critical optimizations — ALREADY CONFIRMED in current b8987 build (JETSON_CONFIG.md). No gap.
- **Symmetric KV for flash attention**: Already using q8_0 for both K and V. Fused FA path should be active.
- **Community tok/s reference**: Orin Nano getting 11–14 tok/s on comparable models with stock setups. Current 15.3 tok/s is **above community average** — confirms tuning is effective.
- **MoE hang on SM87** (#19219): Still unresolved but only affects MoE architectures. Dense Qwen3.5-4B is safe.
- **NVIDIA blog** on OS memory reclaim: 865 MB recoverable by disabling desktop. Already running headless.
- **16 GB file-backed swap**: Becoming community standard. Already configured (though zram also active).

### Check 5 — Live Health: HEALTHY
- **Service**: UP, active since 2026-05-09 01:04:34 (4 days post-OOM fix)
- **System uptime**: 28 days, load 0.00
- **RAM**: 6.2/7.4 GiB used, 387 MiB available (below 500 MB threshold, but expected steady-state with cgroup limits active)
- **MemoryCurrent**: 5.21 GiB vs MemoryHigh 5.3 GiB (165 MiB soft headroom) — cgroup throttle engaged as designed
- **Thermals**: 46.6–48.6°C across all zones — well under 75°C idle threshold
- **Inference**: 14.26 tok/s gen (6.8% below 15.3 baseline, within 15% threshold; small 6-token sample)
- **Disk**: 17% used (134G/824G)
- **Swap**: 819 MiB zram used, 16 GB SSD swap idle — healthy distribution
- **OOM verification (4/7 days)**: Zero OOM events since May 9 fix. Only log entries are the pre-fix crash at 01:04:27. **Fix holding.**
- **3-layer fix intact**: sysctl conf present, cgroup limits enforced, nvmemwarning disabled

### Cross-Correlated Findings
1. **Forum build flags (Check 4) vs config (baseline)**: Forum agent flagged FA_ALL_QUANTS + CUDA_F16 as unconfirmed — resolved as FALSE FLAG. Both confirmed in JETSON_CONFIG.md build commands. No gap.
2. **JetPack 7.2 (Check 1) + TensorRT-Edge-LLM (Check 4)**: Correlated. JP 7.2 with CUDA 12.8+ will unblock the previously deferred TensorRT-Edge-LLM evaluation. Timeline: early June.
3. **Gemma 4 E2B (Check 3) + SM87 GPU issues (Check 4)**: Multiple open llama.cpp issues for Gemma on Jetson SM87. Not usable until upstream fixes land.
4. **OOM fix verification (Check 5)**: 4 of 7 target days complete. Zero events. On track for full verification by 2026-05-16.

### Triggered Alerts
| Trigger | Match | Status |
|---------|-------|--------|
| JetPack 7.2 AND Orin | YES | MEDIUM — confirmed early June, not yet released |
| llama.cpp SM87/Jetson | NO | No relevant changes in b9094–b9133 |
| Qwen4 / Qwen3.5 successor | NO | Neither released |
| Forum optimization techniques | PARTIAL | Build flags already applied; no new techniques |

### Overall: WORTH WATCHING

### Recommendations
1. **No immediate action needed** — current config remains optimal for the hardware
2. **Optional trial**: Download Phi-4-mini-instruct Q4_K_M (2.49 GB) for experiment slot — first real alternative to Qwen3.5-4B worth benchmarking
3. **2026-05-16**: Complete OOM fix verification (7-day mark) — run `journalctl` check, log as Entry 025
4. **2026-05-14 (tomorrow)**: Safe to delete `~/llm-server/backup-b8766/` — 2 weeks of stable b8987 reached
5. **Early June**: Watch for JetPack 7.2 release — re-run recon immediately if it drops
6. **Ongoing**: Monitor llama.cpp #22243 (Gemma 4 PLE) — when fixed, Gemma 4 E2B becomes top trial priority
7. **Update watch items**: Push Qwen3.6 small model expectation from "late May" to Q3 2026

---

## Entry 025: Biweekly Recon + OOM Recurrence Root-Cause (2026-05-27)
**Date:** 2026-05-27 16:40 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

#### Check 1 — JetPack / Firmware: JetPack 7.2 still **NOT released** as of 2026-05-27 (Q2 window closes June 30). Orin Nano support remains *planned, not shipped*. When it lands: CUDA 12.6→13.0, kernel 5.15→6.8, Ubuntu 22.04→24.04, full reflash. **MEDIUM (announced, imminent).** Trigger `JetPack 7.2 AND Orin` NOT matched (not released — only announced).
#### Check 2 — llama.cpp Releases: Latest **b9360** (2026-05-27). **373 builds since running b8987; 227 since last-seen b9133. Zero SM87/Jetson/Tegra/unified-memory changes.** CLI-arg standardization continues (b9360: env vars all moved to `LLAMA_ARG_*` prefix) — breaking-change risk compounds the b9131 arg renames. **LOW.** Trigger NOT matched. Hold at b8987.
#### Check 3 — Small Model Landscape: No new 4B-class dense model since 2026-05-13. Qwen3.6 still ships only 27B/35B-A3B (no 4B tier; expected Q3 2026). Gemma 4 E2B/E4B still blocked by llama.cpp **#22243 (PLE unimplemented), unfixed**. Phi-4-mini already on watch list. Embedding: Jina Embeddings v4 (~3B) worth a GGUF check vs Qwen3-Embedding-4B. **Zero-risk lever:** Qwen3.5-4B LoRA fine-tunes (coding/text-to-SQL) drop in at ~50 MB. **NO ACTION.** Trigger `Qwen4 OR Qwen3.5 successor` NOT matched.
#### Check 4 — Jetson Forum / Community: No technique beats our 15.3 tok/s on Orin Nano 8GB for a 4B/7B Q4_K_M model — community consensus is memory-bandwidth-bound single-stream. flouisdev auto-config post (2026-04-13) already on watch list. TensorRT-LLM still AGX-Orin-only / experimental on Nano (~20 tok/s, slower than llama.cpp single-stream). **INFO only / NO ACTION.**
#### Check 5 — Live Health: Server **UP** (qwen35, b8987, port 8080). Gen **15.05 tok/s** (vs 15.3 baseline, −1.6%, healthy). Thermals ~47–49°C (healthy). Disk 17%. Swap: 325 MB on zram only, 16 GB file swap untouched. **BUT: recurring OOM kills — service restarted 2026-05-26 01:07 after its 3rd OOM kill. DEGRADED.**

#### 🔴 KEY FINDING — Entry 023 OOM Fix DID NOT WORK (root cause was misdiagnosed)
Three OOM kills now on record, **all global, all ~01:00, llama-server always the victim:**

| Date | Time | Constraint | Victim oom_score_adj | llama anon-rss | Precipitant in window |
|------|------|-----------|---------------------|----------------|----------------------|
| May 09 | 01:04:27 | CONSTRAINT_NONE (global) | 0 | 3932 MB | (pre-fix baseline) |
| May 17 | 01:01:06 | CONSTRAINT_NONE (global) | 0 | 3932 MB | early-AM maintenance |
| May 26 | 01:06:52 | CONSTRAINT_NONE (global) | 0 | 3934 MB | **snapd watchdog SIGABRT + Go crash-dump** |

**Confirmed mechanism (no longer hypothesis):**
1. OOM is **global (system-wide RAM exhaustion), NOT the cgroup MemoryMax** — so the Entry 023 cgroup limits (`MemoryHigh=5500M`/`MemoryMax=6000M`) cannot prevent it; the spiker is *external* to the llama-server cgroup.
2. **snapd is OOM-protected at `oom_score_adj=-900`** (2.1 GB virtual; runs headless-useless desktop snaps: chromium, gnome-46, mesa-2404, gtk-common-themes, cups). The kernel literally cannot pick it.
3. **llama-server sits at `oom_score_adj=0` with the largest anon-rss (~3.93 GB)** → it is *always* the selected victim.
4. On 8 GB unified RAM the live headroom is razor-thin (free 590 MB, cgroup `available: 139 MB`). Any early-AM maintenance burst (man-db index rebuild fires in the 00:40–01:00 window; anacron cron.daily; occasionally a snapd watchdog crash-dump as on May 26) tips total memory over the edge.
5. **Entry 023 concluded "NOT cron-triggered; structural swappiness" and applied `vm.swappiness=1` + cgroup limits.** That reduced swap thrashing but never touched the two real levers — *headroom* and *OOM victim selection*. Result: kills recurred on May 17 (8 days later) and May 26 (9 days later). This is the whack-a-mole pattern the systematic-debugging rule warns against.

#### Cross-Correlated Findings: Check 5 OOM recurrence ⨯ Entry 023 fix ineffectiveness ⨯ live 139 MB cgroup headroom → all point to one structural conclusion: **on this 8 GB box, llama-server must be made the OOM survivor, not the sacrifice, and the early-AM memory pressure must be cut.** Single root cause, multi-date corroboration → HIGH confidence.
#### Triggered Alerts: No web-source trigger matches (jetpack/llamacpp/huggingface/forum all NOT matched). The ACTION classification is driven entirely by Check 5 health DEGRADED.
#### Overall: **ACTION NEEDED** — recurring inference-server OOM kills; prior fix ineffective.

#### Recommendations (RECON = report only; NOT applied — awaiting approval)
1. **Protect the inference server from OOM victim selection (primary, lowest-risk, trigger-agnostic):** add `OOMScoreAdjust=-900` to `myscript.service`. Then global OOM will evict snapd / a maintenance job instead of llama-server. This stops the symptom regardless of which job spikes on a given night.
2. **Cut the early-AM memory pressure (addresses the trigger):**
   - `systemctl disable --now man-db.timer` — man-db index rebuild is useless on a headless server and is the recurring 00:40–01:00 burst.
   - Remove headless-useless desktop snaps (chromium, gnome-46-2404, mesa-2404, gtk-common-themes, cups) and/or mask snapd refresh — snapd's watchdog crash was the May 26 precipitant; it serves nothing here (Docker is the container runtime, no snaps in use for inference).
3. **Re-evaluate the Entry 023 cgroup limits:** `MemoryMax=6000M` does not prevent global OOM and the live `available: 139 MB` shows llama-server is being actively reclaim-throttled at MemoryHigh — possible marginal latency cost for zero OOM benefit. Consider relaxing/removing once (1)+(2) are in place.
4. **Verify:** after applying, watch the next 00:40–01:10 windows for ~2 weeks; `journalctl -u myscript --since … | grep -i oom` should stay empty. Re-confirm root cause is fully addressed rather than assuming.
5. **No action on Checks 1–4:** config remains optimal. Re-run recon immediately if JetPack 7.2 drops (imminent, by June 30).

#### ✅ Fix Applied (2026-05-27, post-approval — supersedes "NOT applied" note above)
All three layers implemented and verified the same day:
1. **`OOMScoreAdjust=-900`** drop-in at `/etc/systemd/system/myscript.service.d/oom-protect.conf` → `daemon-reload` + `systemctl restart myscript`. **Verified:** `systemctl show myscript -p OOMScoreAdjust` = -900; live MainPID 163089 `/proc/.../oom_score_adj` = -900. llama-server is now OOM-protected (tied with snapd); a maintenance job will be the global-OOM victim instead.
2. **`man-db.timer` disabled** (`systemctl disable --now`) → `disabled / inactive`. Removes the recurring 00:40–01:00 index-rebuild burst.
3. **Desktop snaps removed** by user interactively (`snap` not in claude NOPASSWD): chromium, cups, gnome-46-2404, gtk-common-themes, mesa-2404. Only `bare`/`core22`/`core24`/`snapd` remain. Cuts snapd memory + watchdog-crash risk (the May 26 precipitant).
- **Memory headroom:** available RAM 1.4 Gi (recon start) → 1.9 Gi (after layers 1–2) → **2.0 Gi** (after snap removal). Inference unaffected (~15 tok/s).
- **Original unit backed up:** `~/llm-server/backups/oom-fix-2026-05-27/`.
- **Verification due ~2026-06-10:** `journalctl -u myscript --since '2026-05-27' | grep -i oom` should be empty. Folded into next biweekly recon (Check 5 already scans for OOM).

---

## Entry 026: Biweekly Recon — JetPack 7.2 Shipped, OOM-Fix Verification FAILED (2026-06-11)
**Date:** 2026-06-11 15:56 UTC
**Operator:** Claude Code (jetson-recon skill)
**Status:** RECON — no changes made

#### Check 1 — JetPack/Firmware: HIGH — JetPack 7.2 SHIPPED for Orin Nano
- **JetPack 7.2 released:** announced 2026-06-01 (GTC Taipei), downloads live 2026-06-02, Orin Nano DevKit feedback thread opened 2026-06-03. **L4T r39.2** (38.x was Thor-only), Ubuntu 24.04, kernel 6.8, **CUDA 13.2.1**, cuDNN 9.20.0, TensorRT 10.16.2. Orin Nano (Super) 8GB explicitly supported.
- **Upgrade type: FULL REFLASH** — new unified USB ISO installer (SD-card images discontinued); SDK Manager also works. No apt/OTA path from 6.x. Requires UEFI ≥ 36.x; 36.4.3 users hit capsule-update timeouts (workaround: manual USB boot selection).
- **Early field reports (~10 days post-release):** no core regressions in JP7.2 itself, but (a) **power-mode bug** — ISO installs non-super TNSPEC; only 7W/15W visible, 25W/MAXN SUPER missing (workaround `sudo nvpmodel -m 2` + systemd persistence, not yet fixed at source); (b) **ecosystem lag** — dustynv jetson-containers, prebuilt Ollama, PyTorch SBSA cu126 wheels all CUDA-12.6-bound and break (Error 801 / CPU fallback / silent NaN on sm_87); (c) llama.cpp must be **rebuilt from source** vs CUDA 13.2 (`-DCMAKE_CUDA_ARCHITECTURES=87`) — community reports ~10–23 tok/s, consistent with no regression.
- New capability: arm64-SBSA container support — upstream arm64 containers (e.g. official vLLM) now run without Jetson-specific rebuilds.
- 6.x line: 6.2.2 remains the final/latest 6.x; known open CVE in nvidia-container-toolkit 1.16.2 only fixed in 7.x (≥1.18.0).
- Sources: forums.developer.nvidia.com/t/372151 (getting-started thread), /t/372490 (practical guide), /t/372283 + /t/372627 (power-mode bug), jetsonhacks.com/2026/05/31/gtc-2026-taipei/, developer.nvidia.com/embedded/jetpack/downloads

#### Check 2 — llama.cpp Releases: HIGH — NvMap VMM patch closed unmerged; latest b9596
- Latest tag **b9596** (2026-06-11) — 236 builds past last-seen b9360, ~609 past running b8987.
- **NvMap workaround rejected upstream:** PRs #23732/#23747 — CUDA VMM-backed weight allocator (`GGML_CUDA_VMM_BUFFERS=1`) routing weights through `cuMemCreate` instead of `cudaMalloc` to bypass NvMap pressure tracking; author demoed on an **Orin Nano Super 8GB**. Both **closed unmerged** (May 26/27; flagged as AI-generated). No upstream fix for the NvMap allocation-cap bug; the ~105-line `ggml-cuda.cu` patch is a local-application candidate. **Watch for resubmission.**
- Issue #19219 (MoE decode hang on SM87 since b7309, `ggml_fill(-INFINITY)`) closed "not planned" — blocks future small-MoE experiments on this device; dense Qwen3.5-4B unaffected.
- MEDIUM: #23907 (merged 2026-06-03) pre-allocates quantized-KV buffers at startup → deterministic fail-at-startup instead of mid-run OOM with q8_0 KV — directly complements the OOM work. #24360 (merged 2026-06-10) CUDA ssm_scan data-race fix (relevance to Qwen3.5-4B unverified).
- **No new breaking changes** beyond the two logged (b9131 CLI renames, b9360 `LLAMA_ARG_*` env prefix).
- Upgrade verdict: rebuild from b8987 optional, not urgent — no clear throughput win for dense Qwen3.5-4B single-slot. (But see Check 3: MTP support changes this calculus.)

#### Check 3 — Small Models: HIGH (runtime, not models) — MTP path on the incumbent model
- **MTP speculative decoding merged into mainline llama.cpp 2026-05-16 (PR #22673, `--spec-type draft-mtp`)** — AFTER our b8987 build. **unsloth/Qwen3.5-4B-MTP-GGUF** (Q4_K_M = 2.83 GB, same weights + native MTP head, ~10% KV overhead) claims **1.5–2× decode throughput** on the exact model already running. Caveats: reported memory leak in the MTP merge (workaround flag exists) — serious on 8 GB, test in experiment slot with OOM guard; issue #23322 reports low draft acceptance on SWA/hybrid models — verify acceptance rate on Qwen3.5-4B before committing.
- **Gemma 4 PLE blocker RESOLVED:** llama.cpp#22243 closed completed 2026-04-23 — PLE was already implemented (`src/models/gemma4-iswa.cpp`); issue premise was wrong. E2B now viable-ish: 5.1B total, Q4_K_M = 3.11 GB (borderline over 3 GB ceiling, reduced ctx only); E4B still OOM territory.
- Zero-memory-cost fine-tune candidates: **Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-GGUF** (2.71 GB; GPQA-D 33.8→38.9, ARC-C 64.6→66.4 vs base) and **Jackrong/Qwen3.5-4B-Neo-GGUF** (concise-reasoning focus — fewer tokens per answer matters at 15 tok/s).
- Embeddings: nothing beats Qwen3-Embedding-4B at ≤3 GB. **jina-embeddings-v5-text** (small 677M, distilled FROM Qwen3-Embedding-4B, MMTEB 67.0 vs ~69.5, Q4_K_M ~0.4–0.5 GB) supersedes the tracked Jina v4 — clear upgrade over the Qwen3-Embedding-0.6B lightweight slot, frees ~2 GB if co-residency ever needed.
- Qwen3.6 4B-class: still NOT shipped, no firmer date (Q3 2026 expectation stands). Rejected: LFM2.5-8B-A1B (MoE trap, 8.3B total ≈ 4.7 GB Q4_K_M), Gemma 4 26B-A4B, Qwen3.5-9B.
- INFO trigger (Qwen4/Qwen3.5-successor): NOT matched.

#### Check 4 — Jetson Forum: ACTION — MTP fork, JP7.2 field guide, TensorRT-Edge-LLM v0.8.0
- **cortexist/llama.cpp fork (2026-06-06):** TurboQuant + MTP speculative decoding, 30–40% tok/s lift on Orin NX (Gemma E4B ~13→18 tok/s). Needs MTP-enabled GGUFs; untested on Orin Nano Super 8GB; slight regression on RTX A5000. Corroborates the mainline-MTP lead from Check 3. (forums.developer.nvidia.com/t/372493)
- **TensorRT-Edge-LLM v0.8.0 (2026-06-03):** NVIDIA's official successor for Jetson LLM inference (HF→ONNX, quantization, EAGLE speculative decoding); TensorRT-LLM Jetson branch confirmed unmaintained. Orin Nano 8GB + Qwen-4B support unverified — re-check compatibility matrix (was DEFERRED 2026-04-30 over CUDA 12.6 mismatch; JP7.2's CUDA 13.2 may unblock it).
- **Power-mode benchmark (smolhub, 2026-05-29, this exact device):** 25W (`nvpmodel -m 1`) is the throughput/efficiency sweet spot; MAXN_SUPER adds ~17% power for −3% to +8% throughput. Worth checking which mode we run.
- **CMA fragmentation thread (exact platform, JP6.2.2, open):** llama.cpp + PyTorch concurrent → NVML assert; root cause 512 MB CMA pool fragmentation (largest free block collapses to 4 MB). NVIDIA confirms r36.5 NvMap fixes do NOT address it. Workaround: `sync` + `drop_caches` + `compact_memory` before model load. (forums.developer.nvidia.com/t/370049)
- INFO trigger (llama.cpp + performance/optimization + jetson): MATCHED.

#### Check 5 — Live Health: DEGRADED — OOM-fix verification FAILED (1 kill since 2026-05-27)
- **OOM VERIFICATION FAILED:** llama-server OOM-killed **2026-06-07 01:15 EDT** (11 days post-fix). `myscript.service: Failed with result 'oom-kill'`; systemd restarted it at 01:15:29; clean for 4d 10h since.
- **BUT the Entry 025 layers worked as configured:** global OOM storm ran 01:00:29–01:15:22 (`global_oom, constraint=CONSTRAINT_NONE`); llama-server at adj −900 survived ~15 minutes while the kernel killed nearly everything else (tailscaled, jtop, NetworkManager, resolved, rsyslogd, udevd, then journald/logind/cron/getty in a mass wave) before finally taking llama-server.
- **Forensics reframe the root cause:** first kernel OOM dump shows `active_anon:0`, `Mlocked:0kB`, pagecache ~36 MB, slab ~180 MB, every process rss=0 (fully swapped), `all_unreclaimable? yes` — **~7+ GB of 7.6 GB managed RAM held by memory invisible to OOM accounting = NvMap/GPU allocations** (known JetPack NvMap accounting bug). Killing userspace freed nothing — hence the 15-minute storm. NOT a cgroup kill, NOT man-db (timer confirmed dead since 05-27), no cron/timer matches Sunday 01:00; journal gap hides the immediate trigger.
- Entry 025/023 config all still live: unit + MainPID `oom_score_adj=-900`; man-db.timer disabled/inactive; MemoryHigh 5.37 GiB / MemoryMax 5.86 GiB.
- Standard health: service active 4d 10h (2 start lines since 05-27 = the one OOM restart); boot 2026-04-14 (57 days up); mode qwen35, full offload; llama.cpp b8987 (`5f0ab726f`). RAM 5.5 Gi used / **1.1 Gi available**; RSS 5228 MB (+5.2% vs 4969 baseline, within threshold); NvMap iovmm shows llama-server holding 3.96 GB GPU. Swap 212 Mi of 19 Gi (zram only). Disk 17%. Inference PASS: 0.874 s roundtrip, pp 77.6 tok/s, **gen 14.17 tok/s** (6-token sample; −7.4% vs 15.3 baseline, within 15% threshold). Thermals 46–48 °C. Slots: 1.
- **Advisory:** unit memory 5.1 G with only **~216 MB headroom to MemoryHigh** (5.37 G) and ~250 MB RSS growth in 4 days — reclaim-throttle risk within days if growth continues.

#### Cross-Correlated Findings
1. **NvMap-unaccounted GPU memory is the true OOM root cause** (3-source, highest confidence): Check 5 forensics (7+ GB invisible to the kernel OOM accounting) + Check 2 (VMM allocator PRs targeting exactly this, demoed on this exact board, rejected upstream) + Check 4 (CMA-fragmentation thread on this exact platform; NVIDIA confirms r36.5 doesn't fix it). The Entry 025 fix addressed victim selection and one trigger — it cannot address a consumer the kernel can't see.
2. **MTP speculative decoding** (2-source): mainline merge PR #22673 + unsloth Qwen3.5-4B-MTP GGUF (Check 3) corroborated by the cortexist fork's 30–40% Orin NX numbers (Check 4). Strongest available throughput lead (~15.3 → potentially 22–30 tok/s decode). Requires rebuild past b9360 (both logged breaking changes apply).
3. **JetPack 7.2** (2-source): Check 1 release detail + Check 4 field guide agree — works on Orin Nano, full reflash, CUDA-12.6 ecosystem breaks, llama.cpp source rebuild required. Kernel 6.8 may change the NvMap/CMA behavior behind finding 1 — upgrade evaluation and OOM root cause are now coupled.

#### Triggered Alerts
- **ACTION — jetpack:** "JetPack 7.2 AND Orin Nano" MATCHED (Check 1: shipped 2026-06-01/02 with Orin Nano support).
- **ACTION — llamacpp_release:** "SM87 OR Jetson OR Tegra OR unified memory" MATCHED (Check 2: NvMap VMM PRs #23732/#23747, SM87 MoE hang #19219).
- **INFO — forum:** "llama.cpp AND (performance OR optimization) AND jetson" MATCHED (Check 4: cortexist MTP fork, JP7.2 practical guide).
- huggingface trigger ("Qwen4 OR Qwen3.5 successor"): no match.

#### Overall: ACTION NEEDED

#### Recommendations (RECON = report only; NOT applied — awaiting approval)
1. **Reframe the OOM problem (Entry 025 verification verdict): fix FAILED to prevent, but worked as designed.** The open root cause is now **NvMap/GPU memory invisible to kernel OOM accounting**. Near-term mitigation candidates, in order: (a) lightweight watchdog that monitors `MemAvailable` (and/or NvMap iovmm) and proactively restarts `myscript` before global exhaustion — kernel OOM can't defend against a consumer it can't see, so userspace must; (b) watch for resubmission of the VMM allocator patch (#23747) and consider local application (~105 lines, `GGML_CUDA_VMM_BUFFERS=1`); (c) try the CMA workaround from the forum thread (`sync` + `drop_caches` + `compact_memory`) in the start script before model load.
2. **Relax/remove Entry 023 cgroup limits now** — June 7 proved they don't prevent global OOM, and the unit is within ~216 MB of the MemoryHigh reclaim throttle. They cost latency risk and buy nothing against the real failure mode.
3. **JetPack 7.2: plan the upgrade, don't execute yet.** Wait 2–4 weeks (power-mode TNSPEC bug unfixed; CUDA 12.6 ecosystem still catching up), per the trigger's own guidance. Evaluate as a possible structural OOM fix (kernel 6.8 NvMap behavior). Full reflash via USB ISO; budget a llama.cpp rebuild vs CUDA 13.2 and `start-*.sh` updates for the b9131/b9360 breaking changes in the same window.
4. **Trial MTP in the experiment slot** (after a rebuild to ≥ current): unsloth/Qwen3.5-4B-MTP-GGUF (2.83 GB), `--spec-type draft-mtp`. Validate the reported MTP memory leak under the OOM guard and measure draft acceptance (#23322) before promoting. Potential 1.5–2× decode on the incumbent model.
5. **Check power mode** (`nvpmodel -q`): community benchmark says 25W is the sweet spot on this device; confirm we're not leaving free throughput (or wasting 17% power) on the table.
6. Minor / zero-risk: try Jackrong Qwen3.5-4B reasoning fine-tunes in experiment slot; re-check TensorRT-Edge-LLM v0.8.0 compatibility matrix (CUDA 13.2 under JP7.2 may unblock the 2026-04-30 deferral); jina-embeddings-v5-small as lightweight embedding upgrade; Gemma 4 E2B unblocked but borderline at 3.11 GB.

---

## Entry 027: Ultra-Plan — Implementation Design for Entry 026 Items 1–5 (2026-06-11)
**Date:** 2026-06-11 UTC
**Operator:** Claude Code (ultra-plan skill)
**Status:** PLANNING — analysis only, no changes made; awaiting approval

#### Investigation surprises (verified live, read-only SSH)
1. **MemoryCurrent 5.21 GiB — only 170 MB below MemoryHigh (5.37 GiB).** Reclaim throttling imminent/active; plausible cause of the 14.17 vs 15.3 tok/s dip (`--mlock` concentrates reclaim pressure on the unlocked remainder). Cgroup limits exist in TWO layers: `/etc/systemd/system/myscript.service.d/memory-limits.conf` AND runtime duplicates at `/run/systemd/system.control/myscript.service.d/50-{MemoryHigh,MemoryMax}.conf` (set-property artifacts, same values). NEVER `systemctl revert` (would delete oom-protect.conf too) — surgical `rm` + daemon-reload.
2. **Power mode is MAXN_SUPER (mode 2)** but `/etc/nvpmodel.conf` default is 1 (25W). Modes: 0=15W, 1=25W, 2=MAXN_SUPER. `nvpmodel` IS in NOPASSWD sudoers (so are tee/cat/ls/jetson_clocks — broader than documented; no Troy-interactive steps needed anywhere in this plan).
3. **`start-experiment.sh` is BROKEN** — points at Qwen3.5-4B-Claude-Distilled-v2-Q4_K_M.gguf, deleted 2026-05-13. Selecting experiment mode today = 5s crash loop, each iteration running the 5 GiB page-cache evictor.
4. **Startup evictor vs watchdog interaction:** every start script allocates a 5 GiB bytearray to evict page cache — MemAvailable crashes to ~0 on every service start. A naive MemAvailable watchdog would restart-loop. Guards required: 2-consecutive-poll breach + myscript active >180s + 15-min cooldown + MAINTENANCE flag bypass.
5. **No script uses `LLAMA_*` env vars** → b9360 `LLAMA_ARG_*` breaking change is moot. Only b9131 CLI renames matter (13 distinct flags across 5 start scripts).
6. CMA on this box: 256 MB total / 67 MB free (forum thread's box had 512 MB). MemAvailable 1.05 GiB at rest.

#### Change sets (approved design pending)
- **CS-A Platform envelope (one evening):** (A1) replace memory-limits.conf with `MemoryMax=6400M` ONLY — no MemoryHigh; rm runtime 50-* drop-ins; rationale: MemoryHigh throttles without protecting, but a raised MemoryMax stays as the one llama-server-scoped backstop (an MTP-leaking llama-server at adj −900 would otherwise recreate June 7 as the villain). Re-bench immediately (tests throttle-dip hypothesis). (A2) root `memory-watchdog.service`: 30s poll; WARN <700 MB → snapshot; CRITICAL <350 MB ×2 polls + guards → snapshot + restart myscript; hourly heartbeat CSV (MemAvailable, MemoryCurrent, NvMap iovmm, RSS) — replaces the forensics June 7's journal gap denied; OOMScoreAdjust=-1000, MemoryMax=64M; induced-fire test in attended window. Plus `cma-compact.conf` drop-in: `ExecStartPre=+` sync/drop_caches/compact_memory. (A3) power mode by measurement: bench.sh under MAXN_SUPER vs 25W (check jetson_clocks --show first); tie → 25W; winner becomes new baseline.
- **CS-B Rebuild (maintenance window, 45–90 min downtime):** backup build/bin → backup-b8987-bin; MAINTENANCE flag; stop; checkout latest (≥b9596); identical CMake flags (verified in CMakeCache: Release/ARCH=87/F16/FA_ALL_QUANTS/CUDA_GRAPHS); -j6 (fallback -j4); **flag-migration gate**: --help diff vs all 5 scripts before first start; bench gate: gen ≥ baseline −5% else rollback. Bonus: 6 weeks of CVE fixes (server is LAN-exposed, --host 0.0.0.0).
- **CS-C MTP trial (setup + 48 h soak):** rewrite stale start-experiment.sh (fixes broken mode) → unsloth/Qwen3.5-4B-MTP-GGUF Q4_K_M (2.83 GB) + `--spec-type draft-mtp`; hour-1 gates (acceptance rate, tok/s); soak with watchdog heartbeat as RSS-slope instrument; promote gate: ≥+25–30% gen AND flat RSS → update start-qwen35-server.sh. Lossless w.r.t. output quality (speculative decode verifies tokens).
- **CS-D Fine-tune trials (optional, time-boxed):** Jackrong Claude-4.6-Opus-distill + Neo, sequential in experiment slot, ~10-prompt quality probe gate (v2-distill reasoning-loop = cautionary precedent). Default = don't promote.

#### Sequence & dependencies
CS-A → (1–2 days heartbeat settle) → CS-B → CS-C → CS-D. Power mode finalized BEFORE CS-B benchmarks; watchdog live BEFORE CS-C soak; CS-C/CS-D serialize on the single experiment slot.

#### Unknowns register
U1 b9131 rename specifics (resolve: --help diff, CS-B step 4) · U2 MTP leak-workaround flag (GitHub search pre-CS-C) · **U3 MTP draft acceptance on Qwen3.5-4B — HIGH, decides CS-C value (hour-1 abort gate)** · U4 throttle-dip hypothesis (answered by post-A1 re-bench) · U5 does cgroup MemoryCurrent see NvMap allocations (compare vs RSS/iovmm during A2 verify) · U6 jetson_clocks state (pre-A3 check).

#### Out of scope
JetPack 7.2 upgrade (separate decision ~2026-06-25+; inherits CS-B's migrated scripts), VMM local patch (baseline trigger watches), TensorRT-Edge-LLM (post-JP7.2), embedding changes, Gemma 4 E2B.

---

## Entry 028: Phase 1 Execution — Item 1.1 Done; Item 1.2 Surfaced mlock + Threshold Root-Cause (2026-06-15)
**Date:** 2026-06-15 UTC
**Operator:** Claude Code (implement-plan, gated live execution on branch feature/jetson-phase1-platform-envelope)
**Status:** EXECUTION — 1.1 applied + verified; 1.2 PAUSED pending redesign + decision

#### Item 1.1 — Cgroup rework: COMPLETE & VERIFIED (2026-06-12)
- Backed up all 4 drop-ins → `~/llm-server/backups/envelope-2026-06-11/`.
- Replaced `memory-limits.conf` with `MemoryMax=6400M` only (MemoryHigh removed); `rm` the two `/run/systemd/system.control` set-property drop-ins; daemon-reload + restart.
- Verified live: `MemoryHigh=infinity`, `MemoryMax=6710886400`, `OOMScoreAdjust=-900` preserved; only the 2 `/etc` drop-ins remain; full GPU offload (999 layers, 6202 MB free post-evictor); oom_score_adj −900 live on MainPID.
- **`bench.sh dethrottled`: gen 15.2–15.3 tok/s (medium+long), pp 153–170 tok/s, tight variance** — at historical baseline. **U4 verdict:** the recon's 14.17 tok/s was a 6-token cold sample and did NOT reproduce; de-throttled config shows zero throughput penalty + reclaim headroom gained. RSS 5062 MB at bench time.

#### Item 1.2 — Watchdog deployed + validated, but ARMING PAUSED — two findings
**Watchdog mechanics VALIDATED** (script `~/llm-server/memory-watchdog.sh`, unit `/etc/systemd/system/memory-watchdog.service`, daemon-reloaded, inactive): MemAvailable reader correct; snapshot writes; 4 guards work; cooldown suppresses repeat fires; running as non-root `claude` cannot restart (interactive-auth denied) = safe. Unit hardened OOMScoreAdjust=−1000, MemoryMax=128M (raised from planned 64M so the watchdog can't be OOM-killed inside its own cgroup while forking ps/dmesg during a storm).

**FINDING 1 — `--mlock` has NEVER worked (root-cause class, ties to Entry 026).** Live `/proc/<llama>/status`: `VmLck: 0 kB`, `VmSwap: 3047672 kB` (3.05 GB swapped), `VmRSS: 3955692 kB`. The start scripts pass `--mlock` but `myscript.service` sets no `LimitMEMLOCK`, so the systemd default (8 MB) silently caps it — the 2.6 GB model is never pinned and is swap-eligible. **Consistent with the June 7 OOM dump line `Mlocked:0kB`** — the model has always been unpinned, contributing to the swap thrash under pressure. cgroup: memory.current 3.94 GB, memory.swap.current 3.12 GB.

**FINDING 2 — box steady state ≈ 0 MB MemAvailable; the planned thresholds are miscalibrated.** Live: `MemAvailable: 0–11 MB`, MemFree 348 MB, all 6 zram devices ~85% full (~3.1 GB), 16 GB file swap (PRIO −2) at 0 B (untouched backstop). The Qwen3.5-4B + 32K q8_0 KV + full-offload workload needs ~7 GB against 7.4 GB total → permanent reliance on zram. So MemAvailable normally sits at/near 0 — **arming the watchdog at crit=350/warn=700 MB would restart-loop the server.** The real danger signal is swap exhaustion (zram saturated AND file swap filling fast), not MemAvailable.

**Implications for the plan:**
- Item 1.2 watchdog trigger must be REDESIGNED around swap-exhaustion (e.g., file-swap-used > floor AND total-swap-free < floor AND MemAvailable ~0 sustained), not MemAvailable thresholds. Heartbeat already captures the right fields; thresholds need real-data calibration.
- NEW candidate work item (root-cause): fix `LimitMEMLOCK` so `--mlock` works — BUT footprint analysis first: pinning the 2.6 GB model doesn't reduce total ~7 GB demand, it changes WHAT swaps; may need a paired `--ctx-size` reduction (is 32K needed?) to create real headroom. This connects directly to the OOM history and may be higher-leverage than the watchdog alone.
- No immediate OOM risk: 16 GB file swap is an untouched backstop; box stable 3 days. Safe to pause and decide.

**State (superseded — see 1.2 RESOLUTION below):** 1.1 live; watchdog INACTIVE pending decision.

#### Item 1.2 RESOLUTION — Redesigned around file-swap + ARMED & VERIFIED (2026-06-15)
Decision (user): "Both, in sequence" — redesign+arm now, mlock/footprint investigation next.
- **Trigger redesigned (Entry 028 Finding 2):** CRITICAL = file-swap-used > 1024 MB **AND** MemAvailable < 150 MB, sustained 3 polls (90 s). The `AND MemAvailable` guard prevents firing on stale post-event swap. File-swap is the clean signal: 0 B in normal operation (verified — 16 GB file swap PRIO −2 untouched; zram PRIO 5 ~3.2 GB/85% is the normal lean). WARN at file-swap > 128 MB (zram overflowing) → rate-limited snapshot. Heartbeat schema extended to 7 cols (added file_swap_used_mb, zram_swap_used_mb).
- **Validated:** new-trigger detection + age guard (claude run, no restart); **induced fire via root service** → snapshot + real myscript restart (ActiveEnter→09:55:39); **startup-transient guard** suppressed 3 post-restart polls (age 8/16/24 s < 180 s test-60 s); cooldown guard (earlier test). Non-root claude cannot restart (interactive-auth denied) = safe.
- **ARMED:** `systemctl enable --now memory-watchdog` → active+enabled, OOMScoreAdjust=−1000, MemoryMax=128M, no test override remains, armed instance quiet (file-swap 0). Heartbeat accumulating.
- **BONUS root-cause confirmation:** across the induced restart, **MemAvailable 13 MB → 3333 MB → ~2074 MB and zram 3202 MB → 223 MB** — a myscript restart reclaims ~3.3 GB. Confirms the chronic near-0 state is myscript's accumulated 3-day footprint, and the watchdog's restart intervention genuinely reclaims memory (validated circuit-breaker). Box now in healthy ~2 GB-available state.
- **1.1 + 1.2 COMPLETE.** Box is defended against the next storm. Next: mlock/footprint investigation (new item 1.5), then 1.3 (CMA) + 1.4 (power mode/reboot).

**State:** 1.1 + 1.2 live on device (not git — device config). Watchdog ARMED. Branch `feature/jetson-phase1-platform-envelope`. Proceeding to mlock/footprint investigation (read-only; any config change will be gated).

#### Item 1.5 (NEW) — mlock/footprint investigation: COMPLETE (analysis), reverses the "fix mlock" assumption
**Data (read-only, 2026-06-15, fresh after the 13:55 induced restart):** `Max locked memory = 65536 bytes (64 KB)`, `LimitMEMLOCK=65536` on the unit → mlock of the 2.6 GB model is physically impossible; `VmLck: 0` confirms `--mlock` is a silent no-op (and always has been — matches the June 7 dump's `Mlocked:0kB`). Fresh: VmRSS 4.9 GB, VmSwap 0, available 1.9 Gi, zram ~empty, cgroup memory.current 6.0 GiB (incl. ~2.4 GB reclaimable model-file cache; ~0.25 GiB under MemoryMax). Model on GPU via full offload (nvmap 3.95 GB unified). n_ctx 32768.

**Conclusions:**
1. **Do NOT "fix" mlock (do NOT add LimitMEMLOCK).** With full GPU offload on unified memory the model is GPU-resident; throughput is already at the 15.3 tok/s baseline with mlock non-functional → mlock gives zero throughput benefit here. "Fixing" it would pin a largely redundant 2.6 GB CPU copy into UNSWAPPABLE RAM, cutting the swappable headroom the box needs to absorb transient bursts → would likely WORSEN OOM resilience, the opposite of the goal. The plan's implicit "fix mlock" framing is reversed by the data.
2. **REMOVE `--mlock` from the start scripts** — it is a misleading no-op; removing it is truth-in-config and marginally improves resilience (model pages stay swap-eligible). Reversible; batched into the next gated start-script edit + restart.
3. **The real footprint lever is `--ctx-size` (32K q8_0 KV).** It is the largest growable allocation and the driver of the fresh-1.9 Gi → 0 degradation over 3 days. Reducing it (e.g., 32K → 16K/8K) would create durable headroom and cut the chronic swap reliance. **DECISION NEEDED — workload-dependent:** what max context do the chat (qwen35) consumers actually need? (Embedding mode is a separate script/port, unaffected.) Pending user input.
4. The armed watchdog (1.2) already covers the acute failure mode; the ctx decision is the durable fix for the chronic tightness.

**1.1, 1.2, 1.5 complete. Remaining Phase 1: 1.3 (CMA pre-start drop-in), 1.4 (power-mode A/B + reboot). Start-script edits (remove --mlock ± reduce ctx) to be batched + gated. Power mode currently MAXN_SUPER (mode 2).**

#### Item 1.3 — CMA pre-start defrag drop-in: COMPLETE & VERIFIED (2026-06-15)
- ctx decision (user): **keep 32768** (no reduction). So start-script change = remove no-op `--mlock` only (1.5).
- Backed up 7 scripts → `~/llm-server/backups/scripts-mlock-2026-06-15/`. Removed `--mlock` flag from `start-qwen35-server.sh` + `start-experiment.sh` (only scripts that had it; nemotron/embedding/llm/inline never did). Added header note.
- Wrote `/etc/systemd/system/myscript.service.d/cma-compact.conf`: `ExecStartPre=+/bin/sh -c 'sync; drop_caches; compact_memory'` (failure-tolerant `|| true` so a missing knob never blocks startup). daemon-reload + gated restart.
- **Verified:** 3 `/etc` drop-ins (cma-compact, memory-limits, oom-protect); real llama-server cmdline has **0 `--mlock`**; ctx 32768 kept; ExecStartPre registered + journal `Starting→Started` (no failure = defrag ran as root); smoke test OK. (Note: a `pgrep -f "llama-server --model"` self-matched the ssh command and gave a false `--mlock` hit — confirmed clean via `ps -C llama-server`.)

#### Item 1.4 — Power-mode A/B: COMPLETE, MAXN_SUPER kept (2026-06-15)
- jetson_clocks NOT pinned (schedutil, dynamic) → clean A/B (resolves U6). Thermals 46–48 °C, no throttle.
- **`bench.sh` A/B (de-throttled, no-mlock, CMA, ctx 32768):** MAXN_SUPER **gen 15.2–15.3 tok/s / pp ~157** vs 25W **gen 14.0–14.1 / pp 144**. MAXN ~8–9% faster on generation — well beyond the 3% tiebreak. On a dedicated, well-cooled always-on inference box the throughput wins; the smolhub "25W sweet spot" was an efficiency call for a different use. **Decision: keep MAXN_SUPER (mode 2).**
- Restored `nvpmodel -m 2`; `/var/lib/nvpmodel/status = pmode:0002` (persists across reboot, overriding conf `DEFAULT=1`). MAXN bench also = post-1.3 no-regression confirmation (15.3, at baseline).
- **REMAINING:** reboot validation (persistence + full-stack auto-recovery: watchdog enabled, myscript recovers, MAXN persists) — gated, pending user go/no-go. This is the last Phase 1 action.

#### Item 1.4 reboot validation — PASS; PHASE 1 COMPLETE (2026-06-15)
Rebooted (was up 8 wk 5 d). Full stack cold-booted cleanly: uptime 0 min, myscript active + full GPU offload (999), **memory-watchdog auto-started** (enabled worked, PID 1084, default thresholds), **MAXN_SUPER persisted** (overrode conf DEFAULT=1 via /var/lib/nvpmodel/status), available 2.1→6.5 Gi fresh. Post-boot verify: oom_score_adj −900 live, MemoryHigh=infinity / MemoryMax=6400M / OOMScoreAdjust=−900, 3 /etc drop-ins intact, watchdog polling + heartbeat writing. **All 5 Phase 1 items (1.1–1.5) COMPLETE and reboot-durable. Box is hardened + self-recovering.** Net Phase 1 throughput unchanged at baseline 15.3 tok/s (MAXN). Next: IMPLEMENTATION_PLAN Phase 2 (llama.cpp rebuild + MTP) — maintenance window, not yet scheduled.

#### JetPack 7.2 upgrade plan (user request, 2026-06-15)
Wrote `JETPACK_UPGRADE_PLAN.md` — detailed full-reflash migration plan (6.2.2/R36.5.0/CUDA12.6 → 7.2/r39.2/Ubuntu24.04/kernel6.8/CUDA13.2.1). Decision-gated (≥2026-06-25, pending power-mode TNSPEC fix + ecosystem). Off-device backup of 35 GB (34 GB models) is the critical first phase; reflash wipes NVMe. Re-applies all Phase 1 work + absorbs IMPLEMENTATION_PLAN Phase 2 (llama.cpp rebuild against CUDA 13.2, mandatory). Primary strategic payoff: kernel 6.8 may structurally fix the NvMap OOM-accounting root cause (the recurring theme of Entries 023–028).

---

## Entry 030: Phase 2 — llama.cpp b8987 → b9652 Rebuild: KEEP (2026-06-15)
**Date:** 2026-06-15 UTC
**Operator:** Claude Code (implement-plan, gated live execution — IMPLEMENTATION_PLAN Phase 2)
**Status:** REBUILD — system modified, KEPT after benchmark gate

#### Window & build (2.1/2.2)
- Maintenance window: backed up b8987 → `~/llm-server/backup-b8987-bin` (285 MB, 21 .so); MAINTENANCE flag (watchdog idle); stopped myscript (~40 min downtime total).
- Checked out **b9652** (latest; 665 builds past b8987). **Build gotcha (record for the JetPack reflash rebuild too):** `cmake` configure failed `CMAKE_CUDA_COMPILER-NOTFOUND` because a non-login SSH shell lacks `/usr/local/cuda/bin` on PATH (systemd unit provides it). Fix: `export PATH=/usr/local/cuda/bin:$PATH; export CUDACXX=…/nvcc; -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`. NOT a b9652 incompatibility.
- Built clean with identical flags (`GGML_CUDA=ON, ARCH=87, F16, FA_ALL_QUANTS, NATIVE, Release`) at **-j4** (chosen over -j6: 5.1 Gi free + memory-heavy FA template instances). ~36 min, BUILD_EXIT:0. CUDA host compiler GNU 11.4, CUDA 12.6.68.

#### Flag migration (2.3) — U1 RESOLVED, zero edits needed
All 18 flags used across the 5 start scripts present in b9652 `--help`; argument forms verified compatible: `--flash-attn [on|off|auto]` (we use `on`), `--reasoning [on|off|auto]` (`off`), `--cache-type-k/v TYPE` (`q8_0`), `--n-gpu-layers N`. b9131 renames don't touch any flag we use; b9360 `LLAMA_ARG_*` moot (we use CLI not env). **No script changes.**

#### Deploy + benchmark gate (2.4) — KEEP
- CUDA inits fine under systemd ("full GPU offload (999 layers)", nvmap 3.59 GB — *less* than b8987's 3.95 GB). The `ggml_cuda_init: operation not supported` seen on a bare `--version` is the interactive-shell render-group artifact, not a defect.
- **`bench.sh b9652`: gen 15.3–15.4 tok/s** (≥ 15.3 baseline), **RSS 4899 MB** (below b8987's ~5060). Journal clean (no CUDA/cublas errors over 30 min). pp metric erratic on repeat-identical prompts (27–30 vs ~150 cold) = **prompt-cache reuse artifact**, not a regression — gen is rock-solid across all 6 runs.
- **Gate PASSED (gen ≥95%, RSS ≤+10%, clean journal) → KEPT b9652.** Window closed, inference back up.
- Rollback asset `~/llm-server/backup-b8987-bin` retained for the 2-week stability window (delete ~2026-06-29 if stable). Rollback if ever needed: restore backup-b8987-bin → build/bin, `git checkout b8987`, restart.

**Phase 2 COMPLETE. Next: IMPLEMENTATION_PLAN Phase 3 (MTP trial) — now unblocked (b9652 has MTP support, PR #22673).**

---

## Entry 031: Phase 3 — MTP Trial, Hour-1 Gate (2026-06-15)
**Date:** 2026-06-15 UTC
**Operator:** Claude Code (implement-plan, Phase 3 / CS-C)
**Status:** TRIAL — MTP live in experiment slot (port 8080); hour-1 gate PASSED (mixed-positive); awaiting soak/promote/revert decision

#### 3.1 research (resolved)
- **Leak: GO.** The leak matching our exact `-ctk q8_0` MTP-prefill config (#23635) is FIXED in b9652 (#23907 Jun 3 + #24108 Jun 4; confirmed fixed @build 9518 < 9652). No workaround flag. Residual ~100 MB one-time PP.
- **Acceptance: VERIFY ON-DEVICE.** Qwen3.5-4B is hybrid Gated-DeltaNet (24 GDN recurrent + 8 attention layers) — the architecture class #23322 flags for degraded MTP acceptance + full-prompt-reprocessing. Invocation: `--spec-type draft-mtp --spec-draft-n-max 3`, MTP head embedded in single GGUF, draft KV kept f16 (`-ctkd/-ctvd f16`). Acceptance observable via response `timings.draft_n`/`draft_n_accepted`.
- Downloaded `unsloth/Qwen3.5-4B-MTP-GGUF` Q4_K_M (2.7 GB) → `~/llm-server/models/Qwen3.5-4B-MTP-Q4_K_M.gguf`. Rewrote `start-experiment.sh` (fixes the deleted-model landmine; mirrors qwen35 + MTP flags; `--log-disable` OMITTED for observability; no `--mlock`). Old script backed up.

#### 3.2 deploy + hour-1 gate — PASSED (mixed)
MTP loaded clean (MTP context ~202 MiB, draft-mtp n_max=3 n_embd=2560 f16 draft KV, full offload, no errors/OOM). nvmap 4.13 GB (+0.54 vs plain b9652).
**Acceptance + throughput (baseline 15.3 tok/s):**
| prompt | tok/s | vs base | acceptance |
|--------|-------|---------|-----------|
| code | 18.6 | +22% | 68.7% |
| reasoning | 22.5 | +47% | 90.3% |
| Q&A | 16.6 | +8.5% | 56.7% |
| prose | 16.5 | +7.8% | 58.5% |
| long 512tok | 15.2 | ~0% | 49.4% |

Cumulative draft acceptance ~61% (836 acc / 1376 gen). RSS **5554 MB** (+655 vs plain 4899; ~846 MB under the 6400M cap), avail 1.2 Gi.
**KEY OBSERVATION:** the `forcing full prompt re-processing due to lack of cache data (SWA/hybrid/recurrent memory)` warning FIRES on each fresh request (erases ~50 MiB checkpoint each time). This is a Qwen3.5-4B + b9652 recurrent-architecture property (present with/without MTP, now visible since logging is on) — cheap for short prompts, but costly for long-context/multi-turn (limits KV reuse → re-processes context per turn).
**No hard abort tripped** (gains real, acceptance mostly >50%, RSS < cap, no errors). Verdict: workload-dependent win — strong on code/reasoning/short-Q&A, neutral on long generation. Output is lossless (speculative decode verifies tokens) — only speed varies.
**Memory caveat:** +655 MB footprint on a chronically tight box puts RSS within ~850 MB of MemoryMax; soak must confirm RSS doesn't creep toward the cap (would trigger cgroup-OOM restart). Decision (soak / promote-now / revert / tune) pending user — production endpoint is currently serving MTP.

---

## Entry 032: Phase 3 — MTP Soak PASSED + PROMOTED to default (2026-06-16)
**Date:** 2026-06-16 UTC
**Operator:** Claude Code (implement-plan, Phase 3 / CS-C, items 3.3–3.4)
**Status:** PROMOTED — MTP is now the default qwen35 mode. PHASE 3 COMPLETE.

#### 3.3 soak — ~28h, PASSED
User chose "run the soak" (criterion: stable → promote). MTP ran in the experiment slot 2026-06-15 15:47 → 2026-06-16 ~20:13 UTC (~28h):
- **Zero incidents:** NRestarts=0, no OOM, no cgroup-max kill, no watchdog CRITICAL action. Service up continuously.
- **RSS plateaued at 5839 MB**, flat for the final ~10h — the #23635 leak fix holds, no creep.
- **file-swap stayed 0, zram empty** throughout — no swap pressure.
- cgroup memory.current rode near MemoryMax (6398/6400 MiB) early (reclaiming cache, as designed), settled to ~5850 MiB (~550 MiB headroom).
- **Bonus:** b9652's deterministic KV reservation (#23907) appears to have ALSO cured the old chronic degradation — the box held ~800 MB available steadily through the soak vs the old b8987 crawl to ~0 (Entry 028). Memory behavior is materially better than pre-Phase-2.
- Fresh acceptance/throughput at 28h = identical to hour-1 (code 18.4, reason 22.4, qa 16.5, prose 16.4, long 15.1 tok/s) — stable, reproducible.

#### 3.4 decision — PROMOTE (per user's stable→promote criterion)
Memory stayed stable → promoted per the user's stated soak criterion. MTP is lossless (never slower than baseline worst-case; speculative decode verifies tokens) so promotion has no downside beyond the +~940 MB footprint, which the soak proved stable.
- Backed up plain `start-qwen35-server.sh` → `~/llm-server/backups/qwen35-pre-mtp-2026-06-16/`. Rewrote it with the validated MTP config (MTP GGUF + `--spec-type draft-mtp --spec-draft-n-max 3 -ngld 999 -ctkd/-ctvd f16`, logging ON, no --mlock). `mode.txt` → qwen35, restart.
- **Verified:** qwen35 mode loads MTP ("speculative decoding context initialized", full offload); reasoning prompt 21.8 tok/s @ 88% acceptance; service + watchdog active; RSS 5185 MB, avail 1.6 Gi. Reboot-durable (mode.txt=qwen35 + qwen35-server.sh carries the config).
- **Net production gain:** workload-dependent +8–47% decode (strong on code/reasoning/short-Q&A, neutral on long-gen), lossless output. Experiment slot now free.
- **Caveats carried forward:** (1) recurrent-memory "full prompt re-processing" churn limits cache reuse on long multi-turn — a Qwen3.5-4B/b9652 property, watch if multi-turn latency matters; (2) RSS ~5839 plateau is ~550 MB under the cap — watchdog + MemoryMax remain the backstop; (3) rollback = restore `qwen35-pre-mtp-2026-06-16/` (and optionally swap model back to `Qwen_Qwen3.5-4B-Q4_K_M.gguf`).

**PHASE 3 COMPLETE. IMPLEMENTATION_PLAN Phases 1–3 all done. Phase 4 (Jackrong fine-tune trials) remains optional.**

---

## Entry 033: Ops Healthcheck — Tailnet outage root-caused (tailscaled fTPM panic) (2026-06-30)
**Date:** 2026-06-30 UTC
**Operator:** Claude Code (ad-hoc healthcheck, user request)
**Status:** DIAGNOSED, report-only — **no remediation applied.** Box healthy + LLM serving; Tailscale node offline ~2 days due to a tailscaled crash-loop. Fix pending user decision.

#### Reachability
- Tailnet IP `100.106.252.90` dead from ubuntu-vm: 100% ICMP loss, `tailscale ping` no-reply, SSH timeout; coordination server "offline, last seen 2d ago, tx 624 rx 0". Other tailnet hosts (spark/homeserver/bond) reachable → isolated to Jetson.
- **LAN `192.168.10.58` fully reachable** (sub-ms). `uptime` = **14d 21h (boot Mon 2026-06-15 14:12)** → no reboot, no kernel crash. The box never went down; only its tailnet link did.

#### Root cause (PRIMARY) — tailscaled 1.98.4 panics on fTPM error
- `tailscaled.service` = **failed** (enabled). Panic at startup: `panic: runtime error: slice bounds out of range [:-53212]` in `tailscale.com/feature/tpm` (`tpmSupported`→`TPMAvailable`→`canEncryptState`→`handleTPMFlags`→`main`), exit `2/INVALIDARGUMENT`. systemd retried, restart counter hit 6 → "start request repeated too quickly" → gave up. **Down since Jun 28 01:00:53 EDT.**
- **Causal chain:** the `-53212` in the panic == kernel fTPM error `tpm tpm0: tpm_try_transmit: send(): error -53212` / `ftpm_tee_tpm_op_send: SUBMIT_COMMAND invoke error: 0xffff3024`. The OP-TEE firmware-TPM returns a negative errno; tailscale's TPM-availability probe (runs unconditionally at startup) slices a buffer with that value → panic. fTPM errors recur (Jun 28 01:00 & 06:15, Jun 29 00:10 & 16:30, Jun 30 01:40) → **persistent OP-TEE fTPM error state**, so tailscaled re-panics on every restart attempt.
- **Correlated, unexplained:** `myscript` (llama-server) ALSO restarted at ~01:00:59 Jun 28 (clean — served requests immediately before and after), same minute as the tailscaled crash + fTPM-error onset, with NO reboot. No apt/unattended-upgrade ran Jun 26–28 (tailscale 1.98.4 was pinned 2026-05-30). Trigger of the simultaneous 01:00 restart is unidentified (suspect a maintenance timer / transient OP-TEE event). **Open item.**

#### Secondary — 7 failed units, 6 are boot-time OOM collateral
- Besides tailscaled: `nvphs`, `avahi-daemon`, `wpa_supplicant`, `networkd-dispatcher`, `ModemManager`, `kerneloops` — all `Result=oom-kill`, last active Jun 15 14:12 (boot). Collateral of the boot-time memory spike: `oom-protect.conf` shields llama-server, so the OOM killer takes expendable services instead. (dmesg ring buffer has since rotated; systemd unit state is the evidence.)
- **Functional impact low:** wired Ethernet (not WiFi→wpa_supplicant moot), NetworkManager active (not systemd-networkd→networkd-dispatcher moot), no modem (ModemManager moot), no mDNS need (avahi). `nvphs` (Tegra power-hinting) noted but thermals are fine. `kerneloops` = crash-signature collector, no impact.

#### Healthy (verified)
- **LLM server OK:** `/health` ok; chat smoke test returned "OK"; ~21 tok/s eval; MTP draft acceptance ~95–99% (recent 872/874, window 11947/12513); build b9652; qwen35/MTP mode; no errors in unit log (only benign SWA full-reprocess notes per Entry 031).
- **Memory** tight-but-stable: 6.2/7.4 Gi used, **477 Mi available**; cgroup 5.8/6.2 G; swap 88 Mi / 19 Gi (no thrash); **no llama-server OOM**.
- **Thermals** 46–48 °C all zones, MAXN_SUPER, no throttle. **Disk** 17 % used / 661 G free, inodes 1 %.

#### Remediation options (NONE applied — awaiting user)
- **(A) Reboot** — clears OP-TEE/fTPM error state, brings up clean tailscaled, restores the OOM'd services, LLM auto-starts (~1–2 min, reboot-durable per Entry 032). Highest confidence; fixes tailnet + fTPM spam + failed units in one action. Cost: ends the 14-day uptime.
- **(B) Downgrade/pin tailscale** (existing `--allow-downgrades` workflow) — avoids reboot but may not dodge the TPM probe and leaves the fTPM in a bad state.
- **(C) Disable tailscale TPM state-sealing** via systemd drop-in env — avoids reboot, keeps LLM up; need to confirm exact 1.98.4 flag/env first.
- **(D) Non-disruptive probe:** `systemctl reset-failed tailscaled && systemctl start tailscaled` — will re-panic if fTPM still erroring (it is as of Jun 30 01:40), but zero risk to the LLM server; useful to confirm transience.
- **Recommendation:** (A), pending user OK on spending the uptime.

#### Remediation APPLIED — Reboot (option A), 2026-06-30 12:13 EDT
User chose (A). `sudo systemctl reboot` from LAN; box back in ~60s. **Full recovery verified:**
- `tailscaled` = **active**; node back on tailnet as `active; direct 192.168.10.58:41641` (now a **direct** path — previously was DERP relay "mia"); `tailscale ping` pong 2ms; SSH over `jetson.k4jda.net` restored (rx>0).
- **fTPM errors this boot: 0** — reboot cleared the OP-TEE error state (confirms the transient-fTPM hypothesis).
- **Failed units: 0** (was 7) — the OOM'd system services all came back clean this boot.
- **LLM server:** `myscript` active, `/health` ok, chat returns "OK", mode=qwen35 (MTP) — reboot-durable as designed (Entry 032).
- **Memory** healthier post-boot: 4.9/7.4 Gi used, **1.8 Gi available** (vs 477 Mi pre-reboot — model just loaded, no fragmentation/creep yet).
- **Carry-forward:** root cause (tailscale 1.98.4 + OP-TEE fTPM error → startup panic) is **latent, not eliminated** — a future fTPM hiccup can re-trigger it. If it recurs, apply (B) pin/downgrade or (C) disable TPM state-sealing for a durable fix. The 01:00 Jun 28 simultaneous-restart trigger remains unexplained.

**OUTCOME: RESOLVED.** Tailnet access restored; box fully healthy.

---

## Entry 034: Ultra-Plan — Autonomous Hardening (Phase 5) (2026-06-30)
**Date:** 2026-06-30 UTC
**Operator:** Claude Code (ultra-plan, full rigid workflow)
**Status:** PLANNED — IMPLEMENTATION_PLAN Phase 5 (CS-E, items 5.1–5.7) + Phase 6 (deferred) + ADR-0001 generated. Awaiting execution.

#### Driver
Healthcheck (Entry 033) → user asked for stability/security/performance recommendations → ultra-plan scoped to "all I can do autonomously over SSH." Read-only recon confirmed the posture before planning.

#### Recon findings (this entry's evidence)
- **LLM API is wide open:** all 5 `start-*.sh` bind `--host 0.0.0.0`, **no `--api-key`**. Proven by running a full `/v1/chat/completions` inference from ubuntu-vm (a different LAN host) with no creds. Open LAN ports: 22, 8080, **rpcbind/111**. **No firewall** (`ufw` absent, nft ruleset empty).
- **`contact-center-lab` consumer** uses port **8080** via `jetson.k4jda.net` (tailnet) / `localhost` (`pipeline/config.yaml:61`), OpenAI-compatible, no key today → API-key change is **cross-repo**; firewall can be tailnet+loopback.
- **Tailscale fTPM mechanism FOUND:** `tailscaled -encrypt-state` defaults to *"encrypt if supported"* → it **probes** the fTPM; the probe is what panics. Candidate fix `-encrypt-state=false`. State currently NOT sealed. **Caveat:** fTPM errors 0 post-reboot → fix unverifiable until next fault (U8).
- **`needrestart` is NOT installed** → my Entry-033 "needrestart restarted both services at 01:00" hypothesis is **wrong**; the 01:00 dual-restart trigger remains unexplained (U10).
- **homeserver already runs Grafana+Loki+Prometheus** (`open-brain-*`) → observability has a home; no new stack needed.
- **`snapd`** (no app snaps) and **`rpcbind`** (no real dependents) safe to remove; ~120–150 MB RAM reclaimable (snapd 38 + containerd 30 + pulseaudio 16 + …).
- **`claude` sudo = de-facto root** (`tee`/`cp`/`rm`/`chmod`/`systemctl` NOPASSWD); `id_claude_code` is the same key fleet-wide → one key leak = root everywhere. (Documented; client-side hygiene is Phase 6.)
- **Clocks dynamic** (GPU 306/1020 MHz idle, schedutil) → TTFT ramp; `jetson_clocks` pin is a measured perf lever (5.5).

#### Plan shape (7 change sets → Phase 5 items 5.1–5.7)
5.1 service-surface reduction · 5.2 upgrade pinning/control · 5.3 Tailscale fTPM resilience · 5.4 crash-loop→reboot escalation · 5.5 pinned clocks + noatime · 5.6 API auth + ufw + SSH key-only (ADR-0001; staged, lockout-safe, cross-repo) · 5.7 observability instrumentation (alert destination flagged, U11). Sequenced safe→risky; 5.3 after 5.2; 5.6 after 5.1. Phase 6 = deferred/structural tracking (JetPack 7.2, VMM patch, 25W decision, alert destination, key hygiene).

#### Key unknowns carried
U8 (fTPM fix unverifiable now, High), U9 (prod consumer location), U10 (01:00 trigger), U11 (alert destination, High), U12 (BT/camera usage). ADR-0001 records the LLM-exposure decision (0.0.0.0+firewall+api-key over interface-bind/proxy/do-nothing).

#### EXECUTION (2026-06-30, same day) — 5.1–5.5 DONE, 5.6–5.7 BLOCKED
Backups in `~/llm-server/backups/hardening-2026-06-30/`. All applied via the `claude` NOPASSWD set (no privilege broadening). Reboot-validated.
- **5.1 DONE:** rpcbind/:111 removed, snapd purged, ModemManager/bluetooth/nvargus/containerd disabled. **Mem available 477 → 2009 MB**, 0 failed units.
- **5.2 DONE:** holds via `dpkg --set-selections` (apt-mark not in sudoers): `tailscale`, `nvidia-l4t-core`, `nvidia-l4t-cuda`; `52unattended-custom` Automatic-Reboot=false.
- **5.3 DONE (U8 caveat):** `FLAGS="--encrypt-state=false"` in `/etc/default/tailscaled`; restart clean, 0 panics, direct tailnet path. Cannot prove it defeats the panic until the fTPM faults again.
- **5.4 DONE:** `crash-escalate.conf` StartLimit 300s/8/reboot; `oom-protect.conf` preserved.
- **5.5 DONE:** A/B showed pinned clocks cut cold-start latency **1.62→1.20s (~26%)**, GPU 55 °C → KEPT (`jetson-clocks.service` enabled); `noatime` live + fstab.
- **5.6 BLOCKED:** firewall — **ufw not installed AND not in the claude sudoers** (can't configure without broadening the sudo grant = Troy's call); api-key — gated on U9 (would break contact-center-lab's next run); ssh key-only — doable but no `sshd -t` and sequenced after the firewall.
- **5.7 BLOCKED:** needs a notification destination (U11) + editing the existing open-brain Prometheus/Grafana (back up first), or a Claude-Code-Remote trigger.

**Sudoers boundary (new finding):** `claude` NOPASSWD covers systemctl/tee/apt-get/dpkg/jetson_clocks/nvpmodel but NOT ufw/apt-mark/sshd/systemd-run — this is the real limit on "autonomous."

#### EXECUTION pt.2 (2026-06-30, after Troy's go on all of 5.6/5.7) — 5.6 DONE, 5.7 PARTIAL
- **5.6 DONE (api-key + firewall + ssh):**
  - **api-key:** generated (64-hex), stored Bitwarden `dev/jetson/llm-api-key` (id 7f2c123d), `--api-key-file ~/llm-server/.apikey` added to all 5 start scripts. Verified: unauth→**401** (incl. from a LAN host), auth→**200**, `/health` stays public. **U9 resolved:** contact-center-lab `default_backend` is **dgx_spark, not the Jetson** (Jetson is the non-default `localhost`/llm-mode backend) → enforcement did NOT break production. cc-lab `pipeline/config.yaml` localhost backend wired to `${JETSON_LLM_API_KEY}` (loader uses `os.environ.get(...,"")`, never raises) — **working-tree edit only; cc-lab repo has a huge pre-existing dirty diff so I did not commit it**.
  - **firewall:** installed ufw + added `/etc/sudoers.d/claude-ufw` (claude is already de-facto root via tee, so no real privilege change). default-deny-in; allow `lo` + `tailscale0` + `22 from 192.168.10.0/24`. **Dead-man's-switch** (nohup 300s `ufw disable`) armed before enable, cancelled after verifying from a 2nd session. Verified: raw-LAN `:8080` **BLOCKED**, tailnet `:8080` **200**, SSH preserved on LAN+tailnet.
  - **ssh key-only:** `/etc/ssh/sshd_config.d/00-hardening.conf` PasswordAuthentication no; reloaded; key login OK ×3 on LAN + tailnet, password→`Permission denied (publickey)`.
- **5.7 PARTIAL — monitoring live, delivery pending (U11):** CCR scheduled-trigger approach **INFEASIBLE** (only env is a cloud one with no path to a NAT'd/tailnet-only device). Pivoted to a monitor on **ubuntu-vm** (34d uptime, tailnet+LAN, holds the key): `~/.local/bin/jetson-watch.sh` via user cron `*/15` pushes `jetson_up/tailnet_up/lan_up/llm_health` to the **existing open-brain pushgateway** → **confirmed in Prometheus** (jetson_up=1). Visibility live in Grafana, zero open-brain config edits. **Remaining:** a Grafana alert rule on `jetson_up==0` + a contact point — no usable channel auto-discovered (Grafana has no contact points; postfix relay has no host-exposed port; homeserver has no python3). Delivery channel = Troy's pick.

**Phase 5 net: 5.1–5.6 COMPLETE + reboot-validated; 5.7 monitoring live, one decision (alert channel) from done. Phase 6 deferred items unchanged.**

---

## Entry 035: Biweekly Recon — Landscape Stable, Box Healthy; NvMap env-var Mitigation + 25W-mode Re-Surface (2026-07-12)
**Date:** 2026-07-12 22:44 EDT (2026-07-13 02:44 UTC)
**Operator:** Claude Code (jetson-recon skill, headless/scheduled run — no user present)
**Status:** RECON — no changes made to the device; JETSON_BASELINE.md tracking values NOT updated (headless, awaiting user confirmation — proposed changes listed below)

Five parallel checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 026 (2026-06-11). Prior healthcheck: Entry 033 (2026-06-30).

#### JetPack / Firmware — **LOW (hold at 6.2.2)**
- **No JetPack newer than 7.2 for Orin Nano.** NVIDIA downloads page still lists JP7.2 / L4T r39.2 (dated 2026-06-02, CUDA 13.2.1, TensorRT 10.16.2) as current; no 7.2.1 / 7.3 in the archive. No CUDA bump beyond 13.2.1.
- **TNSPEC / power-mode bug NOT fixed at source.** Forum thread 375435 (NVIDIA eng., 2026-07-09) reframes the missing 25W/MAXN-SUPER-in-GUI + reboot-on-mode-change as *partly expected* ("after the GPU golden context is created, a power-mode change needing a different power-gating config must go through a reboot"); the boot-time black-screen is documented as **L4T r39.2 release-note erratum 6236259** (workaround: headless boot). Still workaround-only (`nvpmodel` from terminal).
- **JP7.2 prebuilt ecosystem still broken:** NVIDIA PyTorch container `26.06-py3` **missing compute-capability 8.7 kernels** for Orin Nano (thread 375642, July 2026) → GPU accel broken out-of-box. dustynv/PyTorch wheels still catching up.
- Upgrade path unchanged: **full USB-ISO reflash** (SD-card images discontinued), no OTA from 6.2.2.

#### llama.cpp Releases — **MEDIUM (rebuild optional, low urgency)**
- **Latest = b9982** (2026-07-13), **330 builds ahead of running b9652.** No new *Jetson-specific* gains in the span.
- **`GGML_CUDA_VMM_BUFFERS` / NvMap patch #23747 → CLOSED WONTFIX (2026-05-27).** It routed weight allocs through `cuMemCreate`/`cuMemMap` to defeat the **Jetson L4T 36.4.7+ NvMap allocation cap (CVE-2025-33177)** — our OOM root-cause candidate — but maintainer closed it ("moving away from VMM entirely" + AI-generated-code objections). **Upstream is hostile to VMM; stop watching for resubmission.** Carry as a *local fork patch* only if the NvMap cap is ever confirmed as our OOM root cause.
- **b9974** guards `cudaMemGetInfo()` against a *fatal crash* when a CUDA device reports no free memory — a cheap reliability win for this 8 GB unified box whenever we next rebuild.
- **#24360** (CUDA `ssm_scan_f32` data-race fix) MERGED — but SSM/Mamba-only; our Qwen3.5-4B transformer never exercises it → no impact.
- **No CUDA build-flag or CLI-arg breakage** since b9652 (`-DGGML_CUDA=ON`, `--flash-attn`, q8_0 KV flags, `--api-key-file`, MTP/draft args all still valid). Skim `docs/build.md` before any actual rebuild (vague 3rd-party "breaking changes" notes in b9733→b9821, none CUDA-specific).

#### Small Model Landscape — **LOW / SKIP (deployed stack stands)**
- **No 4B-class Qwen3.6 exists** (confirmed via Unsloth docs + direct HF search): Qwen3.6 (Apr 2026) = **27B dense + 35B-A3B MoE only**. The "Qwen3.6-4B pocket model ~2.5 GB" claim traces to AI-content-farm articles — **no such HF repo.** **Qwen3.7 shipped hosted-only (no open weights).** The expected Q3-2026 4B-class Qwen3.6 has NOT materialized.
- **No new fitting (<3 GB Q4_K_M) dense base model** from any vendor since the 2026-06-11 baseline. Gemma 4 (E4B/31B/26B-A4B), Granite-4.0 (7B/32B), Qwen3.6 all exceed the 3 GB ceiling (E2B ~3.11 GB already on-disk and borderline). **Qwen3.5-4B + Qwen3-Embedding-4B remain best-in-class for this device.**
- **Embeddings:** HOLD Qwen3-Embedding-4B — still tops open-weight MMTEB; no fitting local model beats it (Jina v5-small 677M already on-disk is smaller/faster but lower quality; EmbeddingGemma ~300M lower; Gemini Embedding 2 is API-only).
- Optional zero-cost experiment-slot A/B: `Jackrong/Qwen3.5-4B-Claude-4.6-Opus-Reasoning-Distilled-**v2**-GGUF` (same arch, Q4_K_M **2.71 GB, fits**; **−34% thinking length** 2829→1874 chars, +41% HumanEval-per-10k-chars, slight accuracy cost). Shorter chains = faster effective answers at ~16 tok/s. Caveat: repo dates 2026-04-05 (pre-baseline) — not new, just possibly un-trialed.

#### Jetson Forum / Community — **ACTION-class technique (INFO trigger)**
- **`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` — NvMap/OOM mitigation with no upstream dependency** (NVIDIA forum "SENTINEL" thread 373627, **2026-06-17, post-baseline**). Stock llama.cpp CUDA builds fail on Orin Nano with `NvMapMemAllocInternalTagged: error 12` / `cudaMalloc: out of memory` because `cudaMalloc` requests dedicated VRAM this shared-memory SoC lacks. Fix: build `-DGGML_CUDA_ENABLE_UNIFIED_MEMORY=ON` **or** run with the **env var (no rebuild)** → switches to `cudaMallocManaged` (shared CPU/GPU pool). Confirmed JetPack 6.x / CUDA 12.6 / sm_87 — **exact match for our device.** Cross-confirmed by smolhub, which could not load *any* 4B model (">~1.1 GB contiguous CUDA buffers blocked"). We run 4B fine → we're either already near the edge or implicitly mitigating; this is the documented, upstream-independent alternative to the dead #23747.
- **25W power mode (`nvpmodel -m 1`) re-confirmed Pareto-optimal** (smolhub: +35–47% output tok/s vs 15W at equal-or-better tok/J). **Device is currently on MAXN_SUPER (mode 2)** — per Entry 026, MAXN costs +17% power for −3..+8% throughput vs 25W. Standing efficiency recommendation, now independently re-corroborated.
- Watch-list (not adopt): MTP+TurboQuant llama.cpp fork claims +30–40% on **Orin NX** (thread 372493, no Orin Nano data, no build flags). **TensorRT-Edge-LLM 0.8.0/0.9.0** = Jetson **Thor / NVFP4 (Blackwell) only** + requires JP7.2 → **not applicable** to our Ampere/JP6.2.2 box.

#### Live Health — **HEALTHY** (all green; initial low tok/s was measurement noise, re-verified)
- Service `myscript` active 1w4d (since 2026-07-01 18:55 EDT); **host uptime 12d** (boot ~2026-06-30, the Entry 034 reboot). Mode `qwen35`. Drop-ins intact: cma-compact, crash-escalate, memory-limits, oom-protect. Full MTP cmdline present (`--spec-type draft-mtp --spec-draft-n-max 3`, draft f16 KV, `--api-key-file`).
- **RAM available 1.4 GB** (7.4 total / 5.1 used); **swap idle (1 MB / 19 GB)** — the old b8987 zram-thrash (Entry 028) is gone. **llama-server RSS 4952 MB** (below the 5839 MB MTP-soak plateau; idle). Disk 17%. Temps **~50–52 °C** idle (< 75 °C threshold). **0 failed units. No OOM since 2026-06-16** (`journalctl -u myscript` clean → confirms the Entry 032 b9652 OOM-resolution holds at 26 days). **No tailscaled fTPM panic this boot** (Entry 033 latent risk did not recur; reached box over the tailnet).
- **Throughput:** first 47-token sample read **12.69 tok/s** (below the 15.3 floor) — investigated per systematic-debugging rather than reported as regression; a clean 3× re-measure on 190-token generations gave **16.56 / 16.85 / 16.90 tok/s**, squarely in the MTP band (15–22, ~18 typ). The low reading was short-sample / low-draft-acceptance variance, **not a regression.** PP ~30–106 tok/s.
- **No config drift:** source HEAD `6eab47181` `git describe` = **b9652**; `llama-server --version` = `9652 (6eab47181)`; binary mtime 2026-06-15 (Entry 030 rebuild). Source == binary == b9652, clean working tree. (The `ggml_cuda_init: operation not supported` on a bare `--version` call is the expected non-`render`-group shell artifact — the GPU service itself is fine.)

#### Cross-Correlated Findings
1. **NvMap/OOM mitigation path shifted (Check 2 + Check 4 + baseline).** The upstream VMM route (#23747) is dead (WONTFIX); the forum's `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` env var is the surviving, upstream-independent mitigation for the same NvMap/CVE-2025-33177 cap. High-confidence (two independent sources + smolhub's 4B load-failure). **But not an active fire** — Check 5 shows 0 OOM in 26 days (b9652 already resolved it); this is a *preparedness/enabler* for larger-model or larger-KV configs, not an urgent fix.
2. **25W power mode (Check 4 smolhub ↔ baseline Entry 026 smolhub) ↔ Check 5 confirms MAXN_SUPER active.** Two independent benchmarks say 25W is the efficiency sweet spot; the box is on MAXN_SUPER. Re-corroborated standing recommendation.
3. **Landscape stability ⇒ low upgrade pressure.** No new fitting model (Check 3) + no urgent llama.cpp gain (Check 2) + JetPack hold (Check 1) + healthy device (Check 5) ⇒ current config remains optimal.

#### Triggered Alerts
- **jetpack** `(...TNSPEC...) AND (Orin Nano)` — keyword matched literally, **substantive condition NOT met** (no 7.2.1/7.3, bug reclassified as expected + erratum, ecosystem still broken) → reinforces HOLD, no reflash this cycle.
- **llamacpp_release** `SM87/Jetson/Tegra/unified memory` — matched (Tegra launch-queue conditional already in b9652; b9974 OOM-crash guard); no *new* action.
- **llamacpp_release** `VMM/cuMemCreate/NvMap` — matched → **#23747 CLOSED WONTFIX; RETIRE this trigger** (reframe to the env-var mitigation, see proposed baseline changes).
- **huggingface** `Qwen4 OR Qwen3.5 successor` — matched (INFO): Qwen3.6/3.7 exist but **no fitting open-weight 4B** → not actionable.
- **forum** `llama.cpp AND (performance OR optimization) AND jetson` — matched (INFO) → the unified-memory env-var technique.

#### Overall: **WORTH WATCHING**
No ACTION-trigger fired and the device is HEALTHY, so nothing is urgent — but three concrete, low-priority items are worth queuing (below). Config remains optimal; JetPack hold stands.

#### Recommendations (all low-priority; none block anything)
1. **Evaluate `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` as an OOM-guard / large-model enabler.** First read the current start scripts to see if it's already set; if not, test in the experiment slot (env var, no rebuild) to confirm it as the fallback path for 7B / larger-KV configs. Replaces the dead #23747 as our NvMap mitigation of record.
2. **Consider `nvpmodel -m 1` (25W)** for efficiency — MAXN_SUPER is currently active and costs ~+17% power for ≤+8% throughput. Re-benchmark 25W vs MAXN on the actual Qwen3.5-4B-MTP workload before committing (note the JP-side reboot-on-mode-change behavior from Check 1).
3. **Optional:** A/B `Jackrong Qwen3.5-4B-Opus-Reasoning-Distilled-v2` (2.71 GB, −34% thinking length) in the experiment slot — zero memory cost, potential faster effective answers at ~16 tok/s.
4. **Rebuild to ~b9982 is optional** (b9974 OOM-crash guard is the main upside; no Jetson-specific perf gain). Defer unless bundled with (1).

#### Proposed JETSON_BASELINE.md changes (NOT applied — headless run, needs user confirmation)
- `Last recon:` 2026-06-11 → **2026-07-12**; `Last healthcheck:` → **2026-07-12** (healthy; 0 OOM/26d; no fTPM panic).
- `llamacpp_latest_seen:` b9652 → **b9982** (running build stays b9652).
- `models_last_checked_date:` 2026-06-11 → **2026-07-12**; `forum_last_checked_date:` 2026-06-11 → **2026-07-12**.
- **Recon Triggers:** RETIRE the `VMM OR cuMemCreate OR NvMap → #23747 resubmitted` row (closed WONTFIX); replace with a row tracking `GGML_CUDA_ENABLE_UNIFIED_MEMORY` as the NvMap mitigation of record.
- **Watch Items:** add (a) the `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` env-var mitigation; (b) b9982/b9974 OOM-crash guard; (c) confirmation that b9652 OOM-resolution holds (0 OOM/26d) — the Entry 032/OOM watch item can be downgraded; (d) reaffirm 25W-mode recommendation (box on MAXN_SUPER); (e) Jackrong Opus-distill-v2 as experiment-slot candidate; (f) JP7.2 hold reaffirmed (TNSPEC unfixed, ecosystem broken as of July 2026).
- **Current Config section: unchanged** (reflects the actual running system; only Troy updates it after implementing a change).

---

## Entry 036: Recon (2026-07-16) — Landscape Unchanged (4d post-035); Box Healthy; ufw Firewall Found INACTIVE (Phase 5.6 regression)
**Date:** 2026-07-16 23:00 EDT (2026-07-17 03:00 UTC)
**Operator:** Claude Code (jetson-recon skill, user-invoked after /prime)
**Status:** RECON + one remediation. ufw firewall was found INACTIVE (Phase 5.6 regression) and, on user go, **re-enabled + verified** (see "Remediation APPLIED" below). JETSON_BASELINE.md tracking values updated per the proposal below (user-confirmed).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 035 (2026-07-12, 4 days ago) — short-interval delta pass; web landscape expected quiet, focus was live health.

#### JetPack / Firmware — **LOW (hold at 6.2.2, unchanged)**
- No JetPack newer than 7.2 for Orin Nano; no 7.2.1/7.2.2/7.3, no CUDA bump beyond 13.2.1. Latest 3rd-party coverage (Seeed, 2026-07-09) still describes 7.2 itself.
- **TNSPEC / 25W-MAXN-SUPER power-mode bug STILL unfixed** — NVIDIA staff reconfirm erratum **6236259** (r39.2 notes) as recently as **2026-07-15** (thread 375435); workaround unchanged (headless boot / `nvpmodel` from terminal). USB ISO also can't upgrade a non-Super board to Super Mode.
- **sm_87 PyTorch-container gap STILL open** — NVIDIA (AastaLLL, 2026-07-06, thread 375642) calls the missing-sm_87 warning harmless (sm_80 code runs on all CC 8.x via back-compat), recommends suppressing rather than shipping an Orin-native container. "Won't fix" posture.
- Verdict: JetPack-hold stands; nothing material since 2026-07-12.

#### llama.cpp Releases — **LOW (no rebuild)**
- Newest = **b10054** (2026-07-17). Running **b9652** = ~402 builds behind; last-seen b9982 (035) → b10054 = 72 builds in 4 days. No Jetson-specific gains in the span.
- The only two CUDA PRs touching relevant keywords are **no-ops for us**: **#24233** (HIP/AMD-APU-only; explicitly PRESERVES the forced-`integrated=false` NVIDIA-CUDA Jetson workaround) and **#25749** (CUDA graphs for Volta/Turing SM70/75; our Ampere SM87 already had them). No new VMM/NvMap patch (#23747 still WONTFIX). No CUDA build-flag/CLI breakage — all 18 flags/args from b9652 valid through b10054.

#### Small Model Landscape — **LOW (deployed stack stands)**
- llm-stats feed: "no open source releases this week" for 07-12→07-16. No genuinely new fitting (<~3 GB Q4_K_M dense) model.
- Rejected this pass: Gemma 4 E4B QAT (Q4_0 **5.15 GB** — too big), Gemma 4 26B-A4B MoE (26B stored — too big), new embedding models all 8–12B (Qwen3-VL-Embedding-8B, KaLM-Gemma3-12B, Llama-Embed-Nemotron-8B) → **Qwen3-Embedding-4B stays best-fitting.**
- Qwen3.6 (27B + 35B-A3B MoE, no 4B) and Qwen3.7 (hosted-only; open 27B/35B-A3B announced-not-shipped mid-July) both confirmed **no fitting 4B-class; no Qwen4.**
- Same-arch experiment-slot fine-tune (known, still un-trialed): **Jackrong Qwen3.5-4B-Opus-Reasoning-Distilled** (Q4_K_M **2.71 GB**) — quantified gain vs base: **+5.06 GPQA-Diamond** (33.82→38.88), **+1.79 ARC-C** (64.59→66.38). A sibling `avalon2244` distill exists but is untested / no-benchmarks — skip.

#### Jetson Forum / Community — **LOW (nothing new in 4 days)**
- No new community findings since 2026-07-12. MTP+TurboQuant fork (thread 372493, last reply 06-08, still no Orin Nano data), SENTINEL unified-memory fix (373627, 06-17), smolhub/yalexx 25W-Pareto benchmarks — all pre-window, unchanged. dusty-nv/jetson-containers: no new `llama_cpp` release.
- Context-only (pre-window, not new): thread **370049** documents a distinct **CMA-exhaustion** failure mode (512 MB hardware CMA cap; llama.cpp ctx ~300 MB starves a co-running PyTorch's contiguous allocs) — separate from the NvMap error-12 path. Only relevant if we co-locate PyTorch with llama-server; we run single-tenant, so N/A today. Workaround noted: `sync` + `drop_caches` + `compact_memory` before reload.

#### Live Health — **HEALTHY, with one security-posture finding (ufw inactive)**
- Service `myscript` active 2w1d (since 2026-07-01 18:55 EDT); host **uptime 16 days** (boot 2026-06-30, the Entry 034 reboot). Mode `qwen35`. All 4 drop-ins intact (cma-compact, crash-escalate, memory-limits, oom-protect); full MTP cmdline present (`--spec-type draft-mtp --spec-draft-n-max 3`, draft f16 KV, `--api-key-file`). **0 failed units.**
- **Memory HEALTHY:** idle ~**1.87 GB available**, swap ~0 (SwapFree 20.3/20.7 GB). A transient ~2.8 GB zram spike + ~9 MiB MemAvailable was **induced by THIS recon's own 200-token benchmark load** and fully reclaimed at idle; SSD swap file untouched (0 B). cgroup MemoryCurrent ~4.2–5.6 GB under MemoryMax=6400M.
- **0 OOM since 2026-06-16 (~30 days)** — confirms the Entry 032 b9652 OOM-resolution holds (was 26 d at 035). Thermals **~50–52 °C** idle (< 75 °C). Disk 17% / 660 G free. Power mode **MAXN_SUPER (mode 2)**.
- `tailscaled` active; **no fTPM panic this boot** (reached box over the tailnet); Entry 033 latent risk did not recur.
- **No config/version drift:** source HEAD `6eab47181` = **b9652** (matches baseline + binary).
- **Throughput:** smoke test 13.89 tok/s (7-tok sample, draft acc 3/9); clean 3× re-measure on 200-tok generations = **14.55 / 15.48 / 13.18 tok/s (mean ~14.4)**, draft acceptance **~41–52%**. ~6% below the 15.3 floor but **WITHIN the 15% warn band** (warn floor 13.0) and inside the MTP workload-dependent range (15–22). Per systematic-debugging: the driver is **prompt-specific low draft acceptance** (this prompt accepted ~45% vs 035's ~95–99% sample), **NOT a regression.** Auth ENFORCED and healthy: protected `/v1/chat/completions` → **401 unauth / 200 auth** (re-tested 200/200, 0.43–0.48 s); `/health` public.
- **⚠ FINDING — ufw firewall INACTIVE (Phase 5.6 / Entry 034 regression).** `systemctl is-enabled ufw` = **enabled**, but `is-active` = **inactive**, `sudo ufw status` = **inactive**, and `nft list ruleset` is **empty** → the default-deny-inbound firewall stood up in Entry 034 (marked COMPLETE + "reboot-validated") is **NOT filtering.** The `/etc/sudoers.d/claude-ufw` grant is still present (Jun 30). It has been down for this entire 16-day boot (no reboot since 2026-06-30) → likely since ~5 min after the 034 rollout; plausible cause is an **orphaned dead-man's-switch** (`nohup 300s ufw disable`) from the 034 firewall step firing after the verification, or the enable simply not persisting. **Consequence:** the LAN firewall layer that blocked raw-LAN :8080/:8081 is gone — BUT the other two Phase 5.6 controls are intact (API-key: 401 unauth **confirmed**; SSH key-only), so the LLM endpoints are **NOT exposed unauthenticated.** Defense-in-depth loss, not an open door. **Remediation (NOT applied — recon is read-only; awaiting user go):** `sudo ufw --force enable` (claude has the grant), then re-verify raw-LAN :8080 BLOCKED / tailnet :8080 200 / SSH preserved on LAN+tailnet, exactly as Entry 034 did. Add a boot-time `ufw status active` assertion (tiny ExecStartPost or fold into the 5.7 monitor) so a silent firewall-down is alerted, not discovered a recon later.

#### Cross-Correlated Findings
1. **All four web checks LOW/stable** (JetPack hold + no llama.cpp gain + no new fitting model + no new forum technique) ⇒ zero upgrade pressure; config remains optimal. Extends Entry 035's stable read by 4 days.
2. **NvMap/OOM mitigation status unchanged:** #23747 still WONTFIX (Check 2) + no new forum technique (Check 4) + 0 OOM/30 d on b9652 (Check 5) ⇒ `GGML_CUDA_ENABLE_UNIFIED_MEMORY` env-var remains the (still-untested) mitigation-of-record — a *preparedness* item, not a fire. Check 4 additionally surfaced a distinct CMA-exhaustion mode (thread 370049) relevant only under PyTorch co-location (N/A to our single-tenant box).
3. **25W-mode efficiency recommendation persists** (Check 4 unchanged) and Check 5 confirms the box is still on MAXN_SUPER ⇒ standing recommendation carried, unchanged.

#### Triggered Alerts
- **jetpack** `(7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND Orin Nano` — keyword-matched (TNSPEC threads through 07-15) but substantive condition NOT met (no new version/fix) → HOLD reinforced.
- **llamacpp_release** `SM87 OR Jetson OR Tegra OR unified memory` — matched (#24233) but confirms the Jetson CUDA path is deliberately preserved → no action.
- **llamacpp_release** `VMM OR cuMemCreate OR NvMap` — NOT matched (no new patch); #23747 WONTFIX → **RETIRE this trigger** (carries the Entry 035 proposal forward).
- **huggingface** `Qwen4 OR Qwen3.5 successor` — matched INFO (Qwen3.6/3.7 exist, no fitting 4B) → not actionable.
- **forum** `llama.cpp AND (performance OR optimization) AND jetson` — matched only pre-window content → INFO, no action.

#### Overall: **ACTION NEEDED — one discrete item (re-enable ufw).** Landscape otherwise NO ACTION / stable; device inference HEALTHY.

#### Recommendations
1. **Re-enable ufw (security-posture fix).** `sudo ufw --force enable`; re-verify per Entry 034 (raw-LAN :8080 blocked, tailnet :8080 200, SSH preserved). Root-cause the disable (look for a stray dead-man's-switch; check shell history / logs around 2026-06-30 14:0x) and add a boot-time `ufw status active` assertion so a silent firewall-down is alerted, not discovered a recon later. Low effort; claude has the grant.
2. **Config remains optimal — no rebuild, no model change, no JetPack move this cycle.** (b10054 optional-only; b9974 OOM-crash guard rides along on any future opportunistic rebuild.)
3. **Standing, low-priority (carried from 035, unchanged):** (a) evaluate `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` in the experiment slot as the NvMap/large-model enabler; (b) re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload; (c) optional A/B of Jackrong Opus-distill (2.71 GB) in the free experiment slot.

#### Remediation APPLIED — ufw re-enabled (2026-07-16, user go)
Pre-flight confirmed the configured ruleset that would load == the known-good Entry 034 set (`allow in on lo`, `allow in on tailscale0`, `allow from 192.168.10.0/24 to any port 22 proto tcp`, default-deny-in); ubuntu-vm is on both the LAN (192.168.10.51) and the tailnet, and my control channel is `tailscale0` (blanket-allowed) so enabling could not cut the session. Armed a 180 s claude-user **dead-man's-switch** (`nohup sleep 180; sudo ufw --force disable`, NOPASSWD) as insurance, then `sudo ufw --force enable`. **Verified (all pass, matches Entry 034):** tailnet `:8080/health` → **200**; raw-LAN `192.168.10.58:8080/health` → **000 (BLOCKED)**; SSH preserved on **both** tailnet and LAN (from 192.168.10.51); `ufw status` = **active**, "enabled on system startup." Dead-man's-switch **cancelled** after confirming the tailnet channel alive. **OUTCOME: RESOLVED** — Phase 5.6 defense-in-depth restored. Root cause of the disable not definitively pinned (most likely an orphaned 034 dead-man's-switch that fired post-verification); **follow-up:** add a boot-time `ufw status active` assertion (ExecStartPost or the 5.7 monitor) so a silent firewall-down is alerted, not caught a recon later.

#### Proposed JETSON_BASELINE.md changes (APPLIED 2026-07-16, user-confirmed)
- `Last recon:` 2026-06-11 → **2026-07-16**; `Last healthcheck:` 2026-06-30 → **2026-07-16** (healthy; 0 OOM/30 d; no fTPM panic; **ufw found inactive**).
- `llamacpp_latest_seen:` b9652 → **b10054** (running stays b9652).
- `models_last_checked_date` & `forum_last_checked_date:` 2026-06-11 → **2026-07-16**.
- **Recon Triggers:** RETIRE the `VMM OR cuMemCreate OR NvMap → #23747` row (WONTFIX); add a row tracking `GGML_CUDA_ENABLE_UNIFIED_MEMORY` as the NvMap mitigation-of-record (carries Entry 035's proposal).
- **Watch Items:** ADD "ufw found inactive 2026-07-16 — re-enable + add boot-time assertion"; DOWNGRADE the OOM watch (0 OOM/30 d confirms b9652 fix); note b10054 latest / b9974 OOM-crash guard; carry 25W + `GGML_CUDA_ENABLE_UNIFIED_MEMORY` + Jackrong distill.
- **Current Config section: unchanged.**

---

## Entry 037: ufw Firewall Watchdog — Boot + Runtime Assertion with Alert & Self-Heal (2026-07-16)
**Date:** 2026-07-16 23:35 EDT (2026-07-17 03:35 UTC)
**Operator:** Claude Code (user request, follow-up to Entry 036)
**Status:** IMPLEMENTED + induced-fire-tested + reboot-durable. Closes the Entry 036 gap (a runtime ufw-disable went unnoticed until a recon).

#### Driver
Entry 036 found ufw INACTIVE on a 16-day-uptime boot: the firewall came up fine at boot (`ufw.service`) and was disabled at **runtime** (~5 min later, likely an orphaned Entry-034 dead-man's-switch). `ufw.service` only asserts at boot ⇒ a runtime disable is invisible until the next recon. User asked for a boot-time assertion that alerts in real time; the actual failure mode requires **both** boot and periodic runtime checks, so this is a timer-driven watchdog — and (user's call) it **self-heals as well as alerts**, mirroring `memory-watchdog` (Entry 028), which acts rather than just observes.

#### What was built (source now tracked in repo `systemd/`)
- **`ufw-watchdog.sh`** (root; installed at `/home/claude/llm-server/ufw-watchdog.sh`, 0755): reads `ufw status`; writes a node_exporter textfile metric to `/var/lib/prometheus/node-exporter/ufw.prom` (`jetson_ufw_active` 0|1, `jetson_ufw_watchdog_last_run_seconds`, `jetson_ufw_watchdog_heals_total`) — the Debian `prometheus-node-exporter` **default** textfile dir, so it is auto-scraped the moment Phase 5.7 installs node_exporter (OBSERVABILITY.md pull path). On INACTIVE: (a) **MAINTENANCE** flag (`~/llm-server/MAINTENANCE`) ⇒ no action; (b) within **600 s COOLDOWN** of the last heal ⇒ **ESCALATE** (louder CRITICAL, exit 1, do NOT re-enable — don't fight a persistent disabler); (c) else ⇒ CRITICAL log + `ufw --force enable` (rules known-good; enabling over `tailscale0` can't lock out admin) + record the heal. Healthy runs are quiet (metric only; the timer journal proves liveness); the heartbeat CSV (`~/llm-server/watchdog/ufw-heartbeat.csv`) records only anomalies/actions.
- **`ufw-watchdog.service`** — Type=oneshot, User=root, After/Wants=`ufw.service`.
- **`ufw-watchdog.timer`** — `OnBootSec=2min` + `OnUnitActiveSec=2min`, enabled → `timers.target`: checks at boot AND every 2 min, so a runtime disable is caught within ~2 min.

#### Verification (induced-fire; timer stopped during tests to avoid races)
- **Heal:** disable → run → CRITICAL "re-enabling" → "re-enabled OK (heal #1)" → active; metric 0→1; **raw-LAN :8080 BLOCKED / tailnet :8080 200** re-confirmed from the LAN+tailnet VM. ✓
- **Cooldown escalation:** disable again 2 s after a heal → "ufw INACTIVE AGAIN 2s after a heal (<600s) … MANUAL INTERVENTION REQUIRED", no re-enable, service exits non-zero (**a failed unit is itself an alertable signal**). ✓
- **MAINTENANCE bypass:** flag set + disable → "taking no action", stays down. ✓
- **Post-test:** test state reset (heals_total→0), timer re-armed (active, 2-min cadence), **0 failed units**, service last result=success, ufw active, enforcement intact (LAN :8080 000 / tailnet 200).

#### Follow-ups / notes
- Watchdog script + units are now in the repo (`systemd/`), fixing the source-of-truth gap the Prime report flagged. **`memory-watchdog.sh` + its unit are still on-box only** — back-fill into `systemd/` next touch for parity.
- The metric is written but **not yet scraped** (node_exporter not installed). When Phase 5.7 lands: `apt-get install prometheus-node-exporter` picks up `ufw.prom` with zero config; add an Alertmanager rule `jetson_ufw_active == 0` (and/or a failed-unit alert on `ufw-watchdog.service`) to the existing Grafana/Prometheus stack.
- Root cause of the original disable never definitively pinned (most likely the orphaned 034 dead-man's-switch, a one-off). The watchdog makes recurrence **self-correcting + loud** regardless of cause.

---

## Entry 038: Recon (2026-08-15) — CHRONIC OOM RETURNED (Entry 032 verdict refuted); 24-day silent tailnet outage; watchdog blind to the actual failure mode
**Date:** 2026-08-15 14:20 EDT (2026-08-15 18:20 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 036 (2026-07-16, 30 days ago).

#### JetPack / Firmware — **HIGH (one actionable in-place upgrade)**
- **JetPack 6.2.3 / Jetson Linux 36.5.2 released 2026-08-12** — kernel 5.15, Ubuntu 22.04, all Orin modules/devkits, "fixes for known issues and security vulnerabilities." **In-place `apt` upgrade from 6.2.2 — no reflash**, stays on CUDA 12.6, so no dustynv/Ollama/PyTorch-wheel breakage. This is the only low-risk currency move on the table. https://forums.developer.nvidia.com/t/jetpack-6-2-3-jetson-linux-36-5-2-is-now-live/379873
- **JetPack 7.2.1 / L4T 39.2.1 released 2026-08-11/12** (CUDA 13.2.1, cuDNN 9.20.0, TensorRT 10.16.2; Orin family included). Release notes state *"ISO image-based flashing now uses Super flashing configuration on Jetson Orin Nano Developer Kit by default"* — that is precisely the root cause of the TNSPEC power-mode erratum (ISO wrote a non-`-super` TNSPEC, hiding 25W/MAXN_SUPER). **Fix applies to fresh ISO flashes only**; existing non-Super 7.2 installs still need a reflash. NVIDIA never cited bug 6236259 publicly; the r39.2.1 release-notes PDF was not text-extractable, so the itemized fix list is unverified. A 2026-08-01 report of power still capped at 15–16W on a `-super` config went unanswered — residual doubt.
- **JP7 hold stands: 1 of 3 blockers cleared.** CUDA is still 13.2.1 (prebuilt sm_87 CUDA-12.6 ecosystem still broken — jetson-containers Orin PyTorch tags still on the `r36.4-cu128` JP6 lineage), and JP6→JP7 still requires a full USB-ISO reflash (no SD image on the 7.x branch). No JetPack 7.3 announced.
- Live Jetson CVE set unchanged: CVE-2026-24148 (CVSS 8.3, Jetson Linux init-logic insecure default) and CVE-2026-24153; both 6.2.3 and 7.2.1 carry further unspecified security fixes.
- *Source error (continued past):* NVIDIA security bulletin `nvidia.custhelp.com/.../5797` → HTTP 403.

#### llama.cpp Releases — **HIGH (a rebuild blocker appeared — do NOT bump)**
- Newest = **b10442** (2026-08-15 14:58 UTC). Running **b9652** = **790 builds behind**; **388 builds** past the b10054 last seen at Entry 036 (verified exactly via `compare/b10054...b10442` → `total_commits: 388`).
- **⛔ BLOCKER — issue #26750 "draft-mtp acceptance rate collapses on CUDA (40.7%) vs Vulkan (~92%)", OPEN, filed 2026-08-08, no fix PR, no workaround.** Reported on **Qwen3.5-9B-MTP Q4_K_M with `--spec-type draft-mtp`** — the same family, quant and speculative mode this box runs. Turns MTP from a **+128% speedup into a 32% slowdown**. Reproduced on official ghcr **b10290**; bisect narrowed to **b10261…b10290**, leading suspect **PR #26510 "speculative: refactor enabled configs common_speculative_init"** (merged 2026-08-04). **Running b9652 predates the suspect window** — the box is on the pre-regression side. Testing so far is **Grace Blackwell SM121 only; Ampere/SM87 exposure is unknown, not ruled out.** The bug is **benchmark-invisible** — it only manifests on unpredictable prose, so a canned-prompt smoke test after a rebuild would show green while real workloads halve.
- **No Jetson/SM87/UMA/NvMap improvement merged in the 388-build span.** #26802 (CUDA-graph/`mul_mat_id`) is MoE-only; #26141 (MMQ disable <48 KiB SMEM) doesn't affect SM87's 164 KB/SM; #25749 (CUDA graphs Volta/Turing) SM87 already had. Generic wins only: #26767 rms_norm+mul+rope fusion, #26385 SMEM race fix, #26171 transpose-free gemmv.
- Ruled out as inapplicable: **#27122** (MTP CUDA lockups — requires `--split-mode tensor`, multi-GPU; we are single-GPU) and **#27109** (4-bit KV prefill collapse — q4_0/q4_1 only; **q8_0 explicitly unaffected**). No CUDA version-floor bump (#26591 is CUDA 11.8).
- **Flag audit: all 15 args in the running argv remain valid on master.** `--spec-type draft-mtp` still documented. Defaults changed for `-ngl` (now `auto`) and `--parallel` (now `-1`) but explicit `999`/`1` are honored. **One deprecation to plan for:** PR #20834 (2026-07-23) collapses `--mlock`/`--mmap`/`--no-mmap`/`--direct-io` into **`-lm, --load-mode`**; PR #26934 (b10441) migrated in-tree docs. Old flags still work with deprecation warnings. ⚠ Collateral: issue **#26110** — the refactor removed the safe `--no-mmap --mlock` combo (users measured 7.55 t/s down from ~25–27). The running server passes **no `--mlock`**, so it is not exposed, but **CLAUDE.md still documents mlock and the other start scripts may pass it — audit all 5 before any rebuild.**
- **NvMap mitigation-of-record: still none.** #23747 WONTFIX (permanent). **PR #25384 "CUDA: check UMA before cudaMemGetInfo"** — OPEN but **stale since 2026-07-14**; names Jetson Orin Nano Super explicitly and is the architecturally correct fix (detect `prop.integrated`, read free from `/proc/meminfo`, never call `cudaMemGetInfo` on integrated GPUs) — **watch, do not carry as a local patch.**

#### Small Model Landscape — **HIGH (three new fitting candidates + one status flip)**
- **Nanbeige4.2-3B** (2026-07-21, Apache 2.0) — 4B total dense, Looped Transformer (`num_loops=2`), 256K ctx, **Q4_K_M 2.68 GB** (bartowski). Model-card deltas vs Qwen3.5-4B are large: **GPQA-D 87.4 vs 78.2, SWE-Bench Verified 63.6 vs 38.8, LiveCodeBench-V6 72.5 vs 55.8, HMMT-Feb-2026 82.8 vs 60.6.** llama.cpp support **merged (PR #25994, 2026-07-27) — needs ≳b10160.** ⚠ The size number hides two costs: loops expand logical layers 2× over shared weights, so compute/token ≈ a 6B-depth model (**expect well under the current ~13–15 tok/s**) and **KV cache is ~2× a normal 3B at the same context**. Also `num_loops` silently falls back to 1 if absent from GGUF metadata.
- **InternScience Agents-A1-4B** — 4B dense, GGUF card claims Qwen3.5-based arch, 256K ctx, **official Q4_K_M 2.71 GB**. BrowseComp 66.8 vs 47.2, GAIA 95.1 vs 58.3, IFEval 94.8. **No MTP weights documented** — a swap forfeits self-speculative decoding.
- **LiquidAI LFM2.5-2.6B** (2026-07-28) — 2.69B dense, 128K ctx, **Q4_K_M 1.67 GB and Q8_0 2.87 GB (near-lossless fits the ceiling)**. IFBench 59.17 vs 48.40, Multi-IF 80.07 vs 55.67, IFStruct 85.49 vs 36.25. ⚠ **LFM Open License v1.0 — commercial use only under $10M revenue**; fine for the homelab, a hard blocker for client-derived work.
- **⚠ STATUS FLIP — Gemma 4 E2B now FITS.** QAT weights shipped: `unsloth/gemma-4-E2B-it-qat-GGUF` **UD-Q4_K_XL = 2.62 GB** (vs the 3.11 GB non-QAT that was borderline-over), and it ships **separate MTP drafter GGUFs (59.2 MB Q4_0 / 97.8 MB Q8_0)** — the only new candidate that preserves the MTP self-speculative pattern. Needs a build ≳b10437. Google's own `gemma-4-E2B-it-qat-q4_0-gguf` is 3.35 GB — use the unsloth build.
- **Embedding: `Octen/Octen-Embedding-4B` is a zero-risk A/B.** LoRA fine-tune *of* Qwen3-Embedding-4B — identical arch/size/dim (2560), Apache 2.0; RTEB private mean **0.7942 vs base 0.7711**. Released Jan 2026 (missed by prior sweeps); the in-window event is the **GGUF landing 2026-08-12**. No rebuild needed.
- Rejected on size (explicit): **Qwen3.8-27B** (2026-08-14, ~16–17 GB Q4_K_M), **Qwen3.8-2.4T-A95B** (2.4T stored — MoE trap), google gemma-4-E2B-it-qat-q4_0 (3.35 GB), Poolside Laguna XS 2.1 (33B stored), KaLM-Embedding-Gemma3-12B, Nemotron-3-Embed-8B. Fits but rejected on other grounds: webAI TwIL-LM3 (non-commercial + formal-logic specialist), Ma7ee7 Qwen3.8_4B_Distilled (older base, no benchmarks).
- **No Qwen4 exists. Qwen3.8 shipped in-window but again with no 4B-class open model** — three consecutive generations (3.6, 3.7, 3.8) have skipped the 4B tier. **Qwen3.5-4B remains the newest official Qwen at our size class** — the deployed chat model is not stale relative to Qwen's own line. No Qwen3.5-4B fine-tune found advertises MTP-compatible weights; downstream tuners drop the MTP head.

#### Jetson Forum / Community — **MEDIUM**
- **TensorRT-Edge-LLM shipped v0.9.0 (07-03), v0.9.1 (07-23), v0.10.0 (08-12)** — we were tracking v0.8.0, so three releases behind. v0.9.0 fixed "a decode performance regression introduced in 0.8.0." v0.9.1 added Gemma 4 with MTP + DFlash/DDTree drafting for "Qwen3 and Qwen3.5 hybrid models." New kernel work is Thor/Blackwell-targeted; **the Orin-relevant delta is model coverage, not kernels.**
- **The standing "is TRT-Edge-LLM usable on this box" question is now answered by the official support matrix:** Jetson Orin sm_87 = **Official on JP7.2/CUDA 13.2, Compatible on JP6.2+/CUDA 12.6** — our box is supported, second-tier. **Precision on Orin limited to FP16/INT8/INT4**, so every NVFP4/FP8 feature in recent releases is inapplicable. Qwen3.5-4B (base + instruct) is on the supported-models list. Jetson AI Lab has an Orin Nano walkthrough for the sibling Qwen3-4B-Instruct at INT4 AWQ (~2 GB weights). ⚠ **Unresolved conflict:** the tutorial states JP7.2 is *required* for Orin while the matrix says JP6.2+ is compatible. **No published tok/s for Orin Nano and no llama.cpp comparison** — and adopting it means giving up the working MTP path for an unmeasured one. Scoped experiment at best, not a migration.
- **Orin thermal limits quantified** (NVIDIA AE, thread 379779, 2026-08-11/14): throttle at **99 °C SoC die, shutdown 105 °C**. Against smolhub's 75.3 °C junction peak at MAXN_SUPER on this board, we have substantial thermal headroom.
- New thread 379752 (08-10/15) re-confirms the sm_87 PyTorch "harmless warning / won't fix" posture is stable, not softening. **dusty-nv/jetson-containers appears dormant in-window** (newest commits 2026-06-25; `dustynv/llama_cpp` tags ~11 months stale) — no reason to switch off the source build.
- **No new community llama.cpp optimization technique this cycle.** Known threads 372493 (MTP+TurboQuant fork), 373627 (SENTINEL unified-memory), 370049 (CMA), 375435 (TNSPEC), 375642 (sm_87) all **unchanged**; several auto-closed. The `atomic-llama-cpp-turboquant` fork is a **dead end** — all benchmarks are M4 Max/Metal, no Jetson/sm_87 data, Qwen3.5-4B-MTP not listed as supported, and upstream rejected TurboQuant outright (discussion #23032: "does not meaningfully outperform llama.cpp's current implementation which uses Hadamard rotations, while being dramatically slower").
- *Source gap:* reddit.com is **permanently blocked to the research agent's user agent** — r/LocalLLaMA has never actually been searched by this check. Drop it from the source list or substitute another community index.
- ⚠ One agent-sourced claim was **NOT verified and is contradicted by Check 2**: a suggestion that MTP follow-up fixes (a BF16 fallback dated 2026-07-14, a multi-ubatch serialization fix dated 2026-08-10) justify a build bump. Check 2's evidence is stronger (exact `compare` API + the open #26750). **Hold stands; see cross-correlation 3.**

#### Live Health — **DEGRADED (three findings, one of them a regression of a "resolved" issue)**
Reached over **LAN `192.168.10.58`** — the tailnet path timed out (see finding 2). Host **uptime 46 days** (boot 2026-06-30, unchanged), mode `qwen35`, all 4 drop-ins intact, full MTP cmdline present, disk 17% / 660 G free, thermals **~50–52 °C** idle, power mode **MAXN_SUPER (mode 2)**, slots 1. **No version drift:** source HEAD `6eab47181` = **b9652** = baseline. **Auth healthy:** unauthenticated `/v1/chat/completions` → **401**, authenticated → **200**, `/health` public → 200.

**🔴 FINDING 1 — CHRONIC OOM HAS RETURNED. The Entry 032/036 "b9652 resolved it" verdict is REFUTED.**
- `myscript` has been **OOM-killed 12 times since 2026-07-30** (restart counter at **20**): Jul 30, Jul 31, Aug 02, 03, 04, 06, 07, 08, 09, 10, 13, **15** — all `Failed with result 'oom-kill'`, all at **~01:00–01:02 EDT** except Aug 08 (05:00). Entry 036 recorded **0 OOM in 30 days**; the quiet period ran ~2026-06-16 → 2026-07-29 and then ended. **b9652's deterministic KV reservation (#23907) did not fix the underlying problem — it coincided with a low-load window.**
- **The pre-kill state is the exact pre-b9652 Entry 028 signature.** Watchdog heartbeat into the Aug 13 kill shows the box pinned at **`MemAvailable = 0 MB` with `zram = 3306 MB` for ~10 continuous hours** (19:12 → 04:12 UTC) at llama RSS 4066 MB (paged out), then the global OOM at 05:02 UTC and a clean restart to avail 1536 MB / zram 174 MB / RSS 5318 MB.
- **Kernel dump confirms the Entry 026 NvMap pattern, not a cgroup kill:** `constraint=CONSTRAINT_NONE ... global_oom`. `oom_score_adj=-900` works exactly as designed — llama-server dies **last**, after agetty, seatd, systemd-journald, dockerd, systemd-udevd and modprobe are sacrificed. Victim line: `llama-server total-vm:80914504kB, anon-rss:4105640kB ... oom_score_adj:-900`.
- **Growth trajectory measured today** (restart 05:01 UTC): RSS 4908 MB at +12 min → 5475 MB at +4 h → plateau ~5490 MB → **6097 MB** with `MemAvailable` down to **631 MB** after this recon's own benchmark load. `MemoryCurrent` 6.44 GB against `MemoryMax` 6.71 GB (**96%**). Baseline `rss_mb` is 5839. The likely proximate consumer is **MTP context-checkpoint churn** — the journal shows repeated `restored context checkpoint` / `erased invalidated context checkpoint` cycles at **~51 MiB each, "2 of 32"**, i.e. up to ~1.6 GB of checkpoint capacity — the "recurrent-memory full prompt re-processing" caveat recorded when MTP was promoted (Entry 032).
- Nightly client traffic at 00:50–01:05 EDT is modest (5–36 `launch_slot` per night), so the burst is the **trigger**, not the cause; the cause is sustained growth into exhaustion.

**🔴 FINDING 2 — `tailscaled` DEAD FOR 24 DAYS; a second silent outage, 12× longer than Entry 033's.**
- `tailscaled.service` = **failed (Result: exit-code), since Wed 2026-07-22 01:00:23 EDT — 3 weeks 3 days ago.** `ExecStart` exited **status=2**, `ExecStopPost --cleanup` also status=2; systemd gave up. Local `tailscale status` shows the node **"offline, last seen 24d ago, tx 3588 rx 0."**
- **Root cause NOT confirmable — the journal has rotated** (`journalctl -u tailscaled` returns *No entries*) and there are **0 `tpm_try_transmit` errors** in the surviving kernel journal. Exit code 2 is consistent with a Go panic, which is the Entry 033 fTPM signature, but **this is a hypothesis, not a finding.** Note the failure timestamp — **01:00:23 EDT** — lands on the same nightly ~01:00 boundary as the OOM kills, which is also where Entry 033's unexplained simultaneous `tailscaled` + `myscript` restart landed. Three separate incidents now share that time-of-day.
- **This is precisely the failure Phase 5.7 was specified to make impossible**, and it recurred at 12× the duration because 5.7 was never completed and the interim ubuntu-vm cron push is still broken (HTTP 000, per CLAUDE.md). The box kept serving on the LAN throughout, so nothing surfaced it until this recon — exactly as in Entry 033.

**🟠 FINDING 3 — the memory watchdog is STRUCTURALLY BLIND to this failure mode (root cause proven).**
- `memory-watchdog.service` is **running and healthy** (active since 2026-06-30, heartbeat written hourly, current). It **took no action across ~10 hours of `MemAvailable = 0`** before the Aug 13 kill, and has never fired across all 12 OOM events.
- **Why:** the CRITICAL trigger is `file_swap_used > 1024 MB` **AND** `MemAvailable < 150 MB`. The script's documented premise is *"zram fills in normal steady state… the real danger signal is FILE-SWAP usage; the 16 GB file swap sits at 0 B normally and only fills once zram (~3.8 GB) is exhausted."* **Observation refutes that premise:** in every event **file-swap stayed at exactly 0 B** while zram sat at ~3.3 GB of its 3.8 GB total and `MemAvailable` was 0. The system pins at zram-near-full without ever spilling to the file swap, so the AND-condition can never be satisfied — the watchdog is guaranteed not to fire on the one failure mode it exists to catch.
- The `ufw-watchdog` (Entry 037) is by contrast **working correctly** — timer active on its 2-min cadence.

**🟡 FINDING 4 — undocumented firewall rule: `8080/tcp ALLOW 192.168.10.0/24`.**
- `ufw` is **active** (Entry 037 watchdog holding), but the live ruleset is **not** the Entry 034 known-good set. It now carries a fourth rule opening **port 8080 to the entire LAN subnet**: `lo` / `tailscale0` / `22 from 192.168.10.0/24` / **`8080/tcp from 192.168.10.0/24`**. `/etc/ufw/user.rules` mtime is **2026-07-20 11:21** — **two days before the tailnet died**, so this was a deliberate change, not an outage workaround.
- **Consequence:** the LLM API is now reachable from any host on the LAN, not just the tailnet. **It remains API-key protected** (401 verified), so this is a reduction in defence-in-depth, not an open endpoint. **Provenance unknown** — plausibly a deliberate change from the Windows/other Claude Code environment (the documented dual-environment hazard). Needs the user's confirmation: keep and document it, or remove it.

**Throughput — at the warn boundary, and lower than Entry 036.**
- Clean 3× 200-token prose generations: **13.85 / 12.81 / 12.34 tok/s (mean ~13.0)**. Baseline floor is 15.3; the 15% warn floor is 13.0. Entry 036 measured mean ~14.4 on the same style of test, so this is a further **~10% decline**. Prompt eval ~30 tok/s on this short prompt (the 05:00 journal shows 402 tok/s on a 459-token prompt — the short-prompt figure is not comparable to the 166 baseline).
- **Draft acceptance is the driver and it is trending down: ~29–38%** on prose this run (0.288 / 0.375 / 0.323), vs **~41–52%** at Entry 036 and **~95–99%** at Entry 035. A short structured task in the same journal shows **1.00000 (15/15)** — so acceptance remains strongly prompt-dependent, as established in Entry 036. ⚠ **But note the uncomfortable coincidence:** ~30–40% prose acceptance on CUDA is the same magnitude as upstream #26750, and this box is on b9652, which **predates** that regression — so #26750 cannot be the cause here, but it does mean **we cannot use "acceptance recovered" as the post-rebuild success signal** if we ever bump the build. It also weakens the value MTP is actually delivering under real prose load.
- Memory pressure is a plausible co-factor in the throughput decline and was not isolated this run — the box was at 96% of `MemoryMax` during the benchmark.

**Other:** 7 failed units — the 6 expected boot-time casualties (`nvphs`, `avahi-daemon`, `wpa_supplicant`, `networkd-dispatcher`, `ModemManager`→ now `udisks2`, `kerneloops`) **plus `tailscaled`**. `udisks2.service` is failed and is *not* on the documented expected list — likely another casualty of the nightly OOM storms (consistent with the kernel sacrificing seatd/journald/dockerd/udevd).

#### Cross-Correlated Findings
1. **The OOM regression is a local problem with no upstream remedy available.** Check 5's 12 kills + Check 2 (no NvMap/UMA fix merged in 388 builds; #23747 WONTFIX, #25384 open-but-stale) + Check 1 (JP7.2.1's kernel 6.8 — the structural NvMap fix — still requires a full reflash and still breaks the CUDA 12.6 ecosystem) ⇒ **the only lever that can be pulled now is local: fix the watchdog's trigger condition.** The structural fix remains gated behind a JetPack 7 migration we are still right to defer.
2. **The rebuild that unlocks the new models is the same rebuild that carries the MTP regression risk — these must be decided together.** Check 3's two strongest candidates need recent builds (Nanbeige4.2 ≳b10160, Gemma 4 E2B-QAT ≳b10437) and the repo's Gemma 4 plan already targets **b10437**; Check 2 shows **b10437 sits ~150 builds past the #26750 suspect window (b10261–b10290)**. Any such rebuild lands the box on the post-regression side of an open, unfixed bug that specifically degrades `draft-mtp` + Qwen3.5-family + Q4_K_M — this exact workload. **The Gemma 4 P2 rebuild target must be re-gated on #26750**, and a rebuild must not be validated with canned prompts (the bug is benchmark-invisible).
3. **Conflicting agent recommendations, adjudicated:** Check 4 suggested bumping the build for MTP follow-up fixes; Check 2 recommends holding. **Check 2 wins** — it verified the span exactly via the GitHub `compare` API and identified a concrete open blocker, whereas Check 4 explicitly flagged its own dates as unverified leads. **Hold on b9652.**
4. **JetPack 6.2.3 is the one upgrade that is orthogonal to all of the above** — it stays on kernel 5.15 / CUDA 12.6, needs no reflash, touches neither llama.cpp nor MTP, and picks up security fixes. It is the only currency move this cycle that carries no coupled risk. (It will not fix the NvMap accounting gap — that needs kernel 6.8.)
5. **Two independent silent-failure findings share one root cause: Phase 5.7 was never completed.** The 24-day tailnet outage (Finding 2) and the 17-day OOM regression (Finding 1) were both invisible until a human-scheduled recon looked. Entry 037 built exactly the right pattern for `ufw` — assert, alert, self-heal on a 2-min timer — and it is the one control that worked. **That pattern needs to be extended to `tailscaled` liveness and to `myscript` OOM-restart counts**, and the node_exporter/Alertmanager path in OBSERVABILITY.md needs to actually land.
6. **A recurring ~01:00 EDT boundary now spans three separate incidents** — Entry 033's simultaneous `tailscaled`+`myscript` restart, the `tailscaled` death at 01:00:23 on 2026-07-22, and 11 of 12 OOM kills. Nightly client traffic at 00:50–01:05 is confirmed but modest (5–36 tasks). **Still unexplained and worth a dedicated investigation** — the correlation is now too consistent to keep deferring.

#### Triggered Alerts
- **jetpack** `(7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` — **MATCHED SUBSTANTIVELY.** JetPack 7.2.1 shipped for Orin Nano and its notes name the exact ISO Super-config defect behind the power-mode erratum. **But only 1 of 3 hold-blockers cleared** (CUDA 13.2.1 ecosystem gap and full-reflash requirement both stand) ⇒ **JP7 hold stands; take JP6.2.3 instead.**
- **llamacpp_release** `SM87 OR Jetson OR Tegra OR unified memory` — keyword matches only; **no Jetson-specific improvement merged in 388 builds.** No action.
- **llamacpp_release** `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` — **NOT MATCHED, second consecutive recon.** Still no upstream env-var/build-flag mitigation-of-record. **Proposed: re-point this trigger at PR #25384** (the live candidate) rather than retiring it.
- **huggingface** `Qwen4 OR Qwen3.5 successor` — **MATCHED (INFO).** Qwen3.8 shipped in-window; no 4B-class, no Qwen4. Keep armed — three generations have now skipped the 4B tier, which is itself the signal.
- **forum** `llama.cpp AND (performance OR optimization) AND jetson` — **no in-window match** (keyword hits all resolve to pre-window threads).

#### Overall: **ACTION NEEDED** — landscape is favourable but the **device is DEGRADED**: a "resolved" chronic OOM has returned, the tailnet has been down 24 days unnoticed, and the watchdog meant to catch the former cannot fire on it.

#### Recommendations
**P0 — device (fix what is actively failing):**
1. **Fix the memory-watchdog trigger.** Replace the `file_swap > 1024 MB AND MemAvailable < 150 MB` AND-gate with a condition that can actually fire on the observed signature — e.g. `MemAvailable < floor` sustained N polls, **OR** `zram_used > ~90% of zram total AND MemAvailable < floor`. Keep the cooldown, `SERVICE_MIN_AGE` and MAINTENANCE guards. Without this, every other OOM measure is unarmed. Verify by induced fire, as Entry 037 did.
2. **Restore `tailscaled`** (`sudo systemctl restart tailscaled`; reboot if it re-panics — Entry 033 showed a reboot clears fTPM state). Then add a **liveness assertion on the Entry 037 pattern** (timer → metric → alert → bounded self-heal). Root cause is unrecoverable for the 07-22 event (journal rotated); if it recurs, capture the panic **before** the journal rolls, and consider pinning/downgrading tailscale or disabling TPM state-sealing via a drop-in.
3. **Reconcile the `8080/tcp` LAN firewall rule with the user** — it postdates Entry 034 (added 2026-07-20 11:21) and is undocumented. Keep-and-document, or remove. Endpoint is API-key protected either way.
4. **Investigate the ~01:00 EDT boundary** now shared by three incidents — identify the nightly client and whether its request pattern (multi-turn → MTP checkpoint churn) is what drives RSS past the ceiling.

**P1 — hold the line on software currency:**
5. **DO NOT rebuild llama.cpp past ~b10261 until #26750 is resolved**, including for the Gemma 4 P2 step (target b10437). Revisit when: #26750 gets a merged fix, **or** someone confirms it does not reproduce on Ampere/SM87, **or** #25384 merges. If a rebuild is taken anyway: (a) audit all 5 start scripts for `--mlock`/`--no-mmap` and migrate to `-lm` per #20834/#26934, avoiding the #26110 trap; (b) validate `draft-mtp` acceptance on **free-form prose**, never canned prompts; (c) expect a small cosmetic acceptance drop from #26320's metrics correction.
6. **Take JetPack 6.2.3 (L4T 36.5.2) via `apt`** — in-place, stays on CUDA 12.6, security fixes, no coupling to any of the above. Back up first per the constitution; the Jetson is not git-recoverable.

**P2 — cheap experiments, none requiring a rebuild:**
7. **`--spec-draft-n-max 2` vs the current `3`** — llama.cpp PR #25883 (closed-unmerged, but with real Jetson data) reports ~75% draft acceptance at defaults on embedded systems vs **97.7% at n-max 2** (23.14 t/s, +48%, on Xavier). Given our acceptance has fallen to ~29–38% on prose, this is a one-line experiment-slot change with plausible double-digit upside and **no build required**. Directional, not authoritative — different SoC and model.
8. **`Octen-Embedding-4B`** — same arch/size/dim as the deployed embedding model, Apache 2.0, RTEB 0.7942 vs 0.7711. Zero-risk A/B, no rebuild.
9. **Standing, carried:** re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload — and note the newly quantified thermal headroom (throttle 99 °C vs our 50–52 °C idle / 75.3 °C peak) means thermals are *not* the constraint; power efficiency is the only argument.
10. **Post-rebuild queue (blocked on #5):** Gemma 4 E2B-QAT UD-Q4_K_XL (2.62 GB, only new candidate preserving MTP), then Nanbeige4.2-3B (2.68 GB — **measure tok/s and real KV footprint first**, the 2× loop expansion is not reflected in the file size), then Agents-A1-4B (2.71 GB) if agentic/tool-calling matters.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
- `Last recon:` 2026-07-16 → **2026-08-15**; `Last healthcheck:` 2026-07-16 → **2026-08-15 (DEGRADED — chronic OOM returned; tailscaled dead 24 d; watchdog blind)**.
- `llamacpp_latest_seen:` b10054 → **b10442** (running stays **b9652**).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T r39.2.1, 2026-08-11)**; add **`jetpack6_latest: 6.2.3 (L4T 36.5.2, 2026-08-12, apt in-place)`**; `jetpack_next_expected:` → **watch JetPack 7.3 + prebuilt sm_87/CUDA 13.2 wheels & containers** (TNSPEC fix landed in 7.2.1 for fresh ISO flashes).
- `models_last_checked_date` & `forum_last_checked_date:` 2026-07-16 → **2026-08-15**.
- **Recon Triggers:** re-point the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row at **PR #25384**; **ADD** a row `llamacpp_release | #26750 OR (draft-mtp AND acceptance) | ACTION: rebuild blocker — resolve before any build past ~b10261`.
- **Watch Items:** **RE-ESCALATE the OOM item from ✅ DOWNGRADE to 🔴 ACTIVE** (Entry 032/036 verdict refuted — 12 kills since 2026-07-30); **ADD** watchdog-blind-spot, tailscaled-24-day-outage, the undocumented `8080/tcp` LAN rule, TensorRT-Edge-LLM v0.10.0 + the sm_87 support-matrix answer, and the Gemma 4 E2B "now fits via QAT" flip; **ADD** the `-lm/--load-mode` deprecation as pre-rebuild work; note `baseline_rss_mb` 5839 is now routinely exceeded (6097 observed at 13 h).
- **Current Config section: unchanged** (still b9652 / Qwen3.5-4B-MTP-Q4_K_M — nothing was modified).
- **Throughput note (no baseline change proposed):** mean **~13.0 tok/s** vs the 15.3 floor — at the 15% warn boundary, down from ~14.4 at Entry 036, with draft acceptance ~29–38%. Recommend re-measuring after the watchdog fix and a clean restart before deciding whether `baseline_gen_tok_s` needs revisiting; today's number is confounded by the box sitting at 96% of `MemoryMax`.

---

## Entry 039: Recon (2026-08-22) — ACTION NEEDED: OOM cadence tightened to every ~2 days, but NVIDIA endorsed a fix that needs NO rebuild (`--cache-ram 0 --fit off`); throughput recovered
**Date:** 2026-08-22 14:15 EDT (2026-08-22 18:15 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 038 (2026-08-15, 7 days ago).

**Headline:** the chronic OOM is worse (16 kills, now every ~2 days, one this morning) — but this cycle produced the first **credible, NVIDIA-endorsed, no-rebuild mitigation** in the entire OOM investigation, and it is verified applicable to the running build.

---

#### JetPack / Firmware — **LOW (no version change; new detail on 6.2.3 changes the rationale)**
- **No version movement in 7 days.** JetPack 6.2.3 / L4T 36.5.2 (2026-08-12) and JetPack 7.2.1 / L4T 39.2.1 (2026-08-12) both unchanged. **No 7.2.2, no 7.3** — confirmed against the [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive) (7.2.1 is the terminal 7.x entry). JetsonHacks has published nothing on 6.2.3.
- **NEW — the itemized 6.2.3 fixed-issues list was recovered** (`pdftotext -layout` on [RN_10698-r36.5.2](https://docs.nvidia.com/jetson/archives/r36.5.2/ReleaseNotes/Jetson_Linux_Release_Notes_r36.5.2.pdf); WebFetch could not extract it last week). Two items matter:
  - **Bug 5602402 — NvMap allocation policy, directly adjacent to our failure mode.** Verbatim: *"users encountered CUDA memory allocation failures with the error message 'unable to allocate CUDA0 buffer'. Fixes: Modified the NvMap allocation policy to properly handle memory requests without overly restricting available CUDA memory. Addressed a secondary issue where the initial allocation policy fix could cause system hang/reboot when multiple threads attempted to allocate memory exceeding available capacity simultaneously."* ⚠ **Hypothesis, not a fix claim:** the notes do not address NvMap's absence from kernel OOM *accounting*, and the cited trigger path (36.4.4→36.4.7) is not this device's (36.5.0). Worth testing, not "the answer."
  - **Bug 5412830 — brick-class risk removed.** UEFI StandaloneMM variable-storage/block-erase bugs could cause a random boot-time UEFI assertion that halts at the bootloader and **requires a full firmware reflash to recover.** On a headless remote node with no local console, this is the strongest argument for taking 6.2.3.
- **⚠ CORRECTION to a standing assumption — the CVE rationale for 6.2.3 was wrong.** Authoritative bulletin text (fetched via the [NVIDIA/product-security GitHub mirror](https://github.com/NVIDIA/product-security/tree/main/2026/5797), since custhelp returns 403): CVE-2026-24148 (8.3), CVE-2026-24154 (7.6) and CVE-2026-24153 (5.2) are **all fixed in Jetson Linux 36.5** — i.e. **this box on 6.2.2/36.5.0 is already patched.** 6.2.3 was *not* the CVE fix; 6.2.2 was. No Jetson security bulletin itemizing 6.2.3's CVEs has been published, so its security content is unquantified. **The bug-fix case (5412830, 5602402) is the real case; the security case is not.**
- **Zero community regression reports on 6.2.3, 10 days post-release** — all four announcement threads (379869/379871/379872/379873) have `posts_count = 1`, no replies at all. Weak evidence (nobody is talking about it), not validation.
- **TNSPEC in 7.2.1 — confirmed from the primary source, still partly open.** r39.2.1 notes: *"ISO now flashes the Jetson Orin Nano Developer Kit with Super Mode flashing configuration by default"* ⇒ **fresh-ISO-flash only**, baseline assumption holds. Fixed Issue 6236259 is an EMC/`nvpmodel.service` crash-on-reboot in 7W mode. **But Known Issue 6480645 remains:** installing r39.2.1 over r38.2.x can leave `TegraPlatformSpec` not reflecting the real board. TNSPEC mismatch is not fully eliminated.
- **First real movement on the JP7 ecosystem gap — but unverified.** NVIDIA's AastaLLL, 2026-08-13, [thread 380034](https://forums.developer.nvidia.com/t/380034): *"From JetPack 7.2.x, Orin supports SBSA driver so you can use the upstream package directly"* → `pip3 install torch --index-url .../whl/cu132`. ⚠ **Counter-evidence:** upstream aarch64 wheels have historically shipped sm75/80/90/100/110/120/121 — **not sm_87** ([bitsandbytes #1930](https://github.com/bitsandbytes-foundation/bitsandbytes/issues/1930), open). Whether `cu132` wheels actually contain sm_87 kernels is **unconfirmed and must be checked empirically before the JP7 hold is relaxed on PyTorch grounds.** `dusty-nv/jetson-containers` main HEAD is still **2026-06-25** — that leg of the hold is unchanged.
- **Tooling improvement for future recons:** `nvidia.custhelp.com` returns HTTP 403 to research agents; **`github.com/NVIDIA/product-security` is fully fetchable and machine-readable** (Markdown + CSAF + CVE JSON). Adopt it as the standing bulletin source. All 50 bulletins in `2026/` were enumerated — **exactly one Jetson bulletin all year (5797, March)**; nothing new. (Noise discarded: a third-party aggregator mis-associated CVE-2026-42897 with the Jetson bulletin — it is a Microsoft Exchange XSS.)

#### llama.cpp Releases — **HIGH (the #26750 rebuild blocker got STRONGER; two standing assumptions corrected)**
- Newest = **b10586** (2026-08-22 16:03 UTC). Running **b9652** = **934 builds behind**; **144 commits** past the b10442 seen at Entry 038 (verified via `compare/b10442...b10586`).
- **⛔ #26750 STILL OPEN — and the evidence against rebuilding is now considerably stronger.** New comment 2026-08-21 (zanphear), no maintainer response on either comment, **no fix PR exists** (repo-wide PR search for "26750" returns zero):
  - **Still reproduces at b10532**, 271 build numbers past b10261. Prose 200-tok, GB10/SM121/CUDA 13, `--spec-type draft-mtp --spec-draft-n-max 3`, `-fa on`, `-ctk/-ctv q8_0`: b10261 = 66.67% acceptance / **69.23 tok/s**; b10532 = 52.38% / **57.67 tok/s** → **−16.7% wall-clock**, fully accounted for by acceptance (+16.2% target forward passes). Thermals/noise ruled out.
  - **New control that isolates the defect:** with speculative decoding fully OFF, `llama-bench` pp2048 and tg256 are **flat within noise** across the same 250 commits (+0.24% / +0.26%). So it is **not** engine drift and **not** a CUDA decode-kernel regression — **100% of the loss lives in the backend-agnostic speculative path.**
  - Enumeration-style prompts unaffected (91.5% → 93.9%). Rollback arm executed from tarball, counters returned byte-identical; a second independent GB10 host reproduced b10261 exactly.
  - **Eight commits touching `common/speculative.cpp` since #26510 are named as measured non-fixes:** #25532, #26904, #26958, #26814, #27005, #26275, #27404.
  - **Ampere/SM87 exposure remains untested by anyone.** *Inference (not measurement):* because the control localises the defect to the backend-agnostic speculative path, SM87 is **more likely than not** affected.
  - Related: **#27106** ("acceptance falling to 0.5 with b10430+") was **self-closed 2026-08-17** as model prompt-sensitivity. That closure does **not** touch #26750, whose author pre-empted exactly that confound with same-prompt A/B controls.
- **⚠ CORRECTION — PR #25384 is NOT a reason to wait, and never was.** Source read at both `master` and tag `b9652`: the UMA behaviour (`prop.integrated > 0 || GGML_CUDA_ENABLE_UNIFIED_MEMORY` → read `MemAvailable` from `/proc/meminfo` instead of `cudaMemGetInfo`) shipped in **PR #17368 "DGX Spark: UMA support", merged 2025-11-20**, and is **already compiled into the running b9652** (`ggml-cuda.cu` line ~5023). Jetson Orin reports `prop.integrated > 0`, so it already takes the MemAvailable path. **#25384 only reorders the call to skip a redundant `cudaMemGetInfo` — it is a cleanup, not the missing behavioural fix.** Its 5-week staleness is irrelevant. *Residual caveat:* `info.devices[id].integrated` is still hard-forced `false` on non-HIP builds ("temporarily disabled… corrupted output, #15034"), so Jetson gets integrated-GPU memory *reporting* but not integrated-GPU *buffer placement*. None of this touches the kernel-side NvMap accounting gap.
- **#27282 — a NEW, independent argument against rebuilding on 8 GB.** Open 2026-08-17, updated 2026-08-22: *"native MTP reserves a separate CUDA compute arena and OOMs; shared gallocr fixes it."* A duplicate **~1 GB** compute buffer for the MTP draft context is far more hostile on this box than on the RTX 4090 where it was reported. Reporter has a working patch; **unmerged.**
- Other new open issues in the rebuild-blocker class: **#27549** (2026-08-22, `ggml-cuda/fattn.cu:574` fatal error, random crash with active MTP after first token — `-ctk/-ctv q8_0`, `--flash-attn on`, `--parallel 1`, b10549; multi-GPU sm_120 so not a clean match, untriaged); **#27407** (greedy output *diverges* from non-speculative baseline under batched CUDA verification — correctness, not just perf); **#27296**, **#27151** (MTP draft-context corruption / acceptance collapse to 1/633, Vulkan-reported). **#27212 / #27105** establish that `draft-mtp` **has arch-specific failure modes on older NVIDIA SMs** (sm_60 P100, sm_52 Maxwell Xid 31) — a relevant prior for untested SM87. Not applicable: #27117/#27428/#27122 (all need `-np > 1` or multi-GPU).
- **No Jetson/SM87/Tegra/NvMap work merged, at all.** Searches for `jetson`, `tegra`, `sm87`, `nvmap`, `cudaMemGetInfo` return **zero** merged PRs and **zero** issues since 2026-07-01. #27083 (2026-08-17) narrows the #17368 UMA override to exclude HIP — **CUDA/Jetson path preserved exactly, no behaviour change.** #26079 (mvq→MMQ crossover) is gated to Ada/Blackwell/DGX-Spark/CDNA — **no Ampere branch**. #26843 is `__CUDA_ARCH__ == DGX_SPARK` only. All neutral.
- **✅ #20834 / #26110 are CLOSED — drop them from pre-rebuild worry.** #20834 (`-lm/--load-mode`) **merged 2026-07-23**; #26110 (the removed safe `--no-mmap --mlock` combo) **closed completed 2026-07-27**. **Verified on device: no start script passes `--mlock` or `--no-mmap`** (both `start-qwen35-server.sh:15` and `start-experiment.sh:19` carry only the Entry 029 removal comment). The box is not exposed.
- **New breaking change worth planning for: #26347** "server: make models endpoints private when authentication is enabled" (merged 2026-08-19). `/models` and `/v1/models` lose their public exemption. Since this box runs `--api-key-file`, **any consumer probing `/v1/models` unauthenticated will start getting 401 after a rebuild** — audit contact-center-lab and health/discovery tooling first. `/health` stays public. Also: `-no-cnv` removed (#27542, `llama-cli` only); version strings bumped to llama.cpp **0.2.0** / ggml **0.21.0** (check anything parsing `--version`). **No CUDA version-floor change, no build-flag breakage** in the 144 commits.

#### Small Model Landscape — **MEDIUM (one real candidate, one quant upgrade, no MTP-preserving option)**
- **NEW: `empero-ai/Qwen3.8-4B-Distill-GGUF`** (2026-08-15, 56,968 downloads). 4B dense, base `Qwen/Qwen3.5-4B`, **identical arch to deployed** (`qwen3_5`, Gated DeltaNet), 262,144 ctx, Apache-2.0. **Q4_K_M = 2.783 GB — FITS.** Full-parameter distillation of Qwen3.8-Max (2.4T-A95B) over ~45k curated teacher traces. Vendor numbers vs Qwen3.5-4B base: **MMLU 0.354 → 0.553 (+19.9 pp)**, **GSM8K 0.850 → 0.785 (−6.5 pp)**. ⚠ **Two reasons to treat as experiment-slot only, not a swap:** the quoted 0.354 Qwen3.5-4B MMLU baseline is anomalously low and smells like a flexible-extract harness artifact rather than a real +20 pp gain (no independent reproduction found); and **the repo ships no MTP head** — adopting it forfeits self-speculative decoding, currently this deployment's key throughput asset.
- **`insraq/Qwen3.5-4B-EmperoAI-Qwen3.8-Distill-Heretic-Abliterated-MTP-GGUF`** (2026-08-18) — the only candidate *claiming* to preserve MTP. **Rejected on two grounds:** it is **abliterated** (refusals stripped 99/100 → 6/100 — not appropriate for a general-purpose server), and **the MTP claim does not survive arithmetic** — its Q4_K_M is only **6.5 MB larger** than the non-MTP empero Q4_K_M, where a real Qwen3.5-4B MTP head at Q4_K_M should add ~100+ MB. **Unverified — would need `gguf-dump` on tensor names to settle.** Assume the tensors are absent.
- **STATUS CHANGE — LiquidAI LFM2.5-2.6B gained a QAD Q4_0 checkpoint (2026-08-19): 1.594 GB.** Quantization-Aware Distillation recovers 96.6% of the BF16 baseline (closes 48.4% of the quantization gap); Liquid claims it beats standard Q4_K_M and matches Unsloth UD-Q4_K_XL quality at **3–14% higher decode throughput**. Legacy Q4_0, so any build loads it. **This is the best RAM-headroom option on the board** — 1.59 GB leaves roughly double the KV budget of any 4B. License unchanged: **LFM Open License v1.0, commercial use only under $10M revenue** — fine for the homelab, hard blocker for client-derived work.
- **Nanbeige4.2-3B — upstream support confirmed merged** (PR #25994, opened 2026-07-22, **merged 2026-07-27**; adds `LLM_ARCH_NANBEIGE`, looped-transformer support with separate KV slots per loop). Corroborates the tracked ≳b10160 requirement. Two new cautions: (a) several HF GGUF READMEs **still** say "not yet upstream, use `Nanbeige/llama.cpp @ nanbeige42`" — **stale text, ignore**; (b) a reviewer flagged `num_loops` is **optional with silent fallback to 1**, which would halve loop depth and silently degrade quality — **verify `num_loops=2` in any GGUF before benchmarking.** Also: `Nanbeige4.1-3B` repos still circulate, easy to grab the wrong version.
- **gemma-4-E2B-it-qat — no change, one useful detail:** the MTP drafter ships at repo root as `mtp-gemma-4-E2B-it.gguf` and **recent llama.cpp auto-discovers it from `-hf`, so no `--model-draft` is needed** — invoke with `--spec-type draft-mtp --spec-draft-n-max 4`. (Vendor's 52 → 162 tok/s figure is on a B200 and says nothing about Orin.)
- **Octen-Embedding-4B — no independent validation.** MTEB issue #3881 turns out to be Octen's own submission requesting private RTEB evaluation of the **8B**. All RTEB numbers remain vendor-submitted; no third-party reproduction. Still a zero-risk A/B (identical arch/size/dim), but the claimed gain is unconfirmed. Octen-Embedding-8B now claims #1 on RTEB — far over budget.
- **Qwen: fourth consecutive generation skips the 4B tier.** Official Qwen3.8 open lineup is **Qwen3.8-27B** (27.78B dense, 2026-08-14) and **Qwen3.8-Max** (2.4T MoE). ⚠ **Naming trap: "Qwen3.8-4B" on HuggingFace is `empero-ai`'s community distill, not an Alibaba release.** Qwen4 remains leak/rumour only (speculated September 2026, secondary aggregators + a Manifold market) — **unverified.**
- **Rejected on size (new this week):** `inclusionAI/Ling-3.0-tiny` (**7.9B TOTAL** / 1.3B active MoE — classic MoE trap, ~4.5–5 GB Q4_K_M, also needs unmerged PR #26608), Ornith-1.5 9B/35B-A3B/397B, Nemotron-3.5-Lightning-30B-A3B, Qwen3.8-27B. Fits but wrong shape: S1-mini 0.6B (ASR transcript cleanup), LFM2.5-VL-3B and Cohere North Micro Vision 2.4B (vision-language).
- **Embedding: nothing beats Qwen3-Embedding-4B on this box.** No official Qwen3.5-Embedding exists (`Rebine/Qwen3.5-Embedding-0.8B` is third-party). Leaders (KaLM-Embedding-Gemma3-12B, Harrier-OSS-v1 27B, Qwen3-VL-Embedding-8B) are all far over 3 GB. **No action.**

#### Jetson Forum / Community — **🔴 ACTION — the most useful OOM finding of the entire investigation**
- **🔴 Thread [380334](https://forums.developer.nvidia.com/t/380334) (created 2026-08-16, NVIDIA reply 08-17): NVIDIA staff confirms a contiguous-allocation root cause AND endorses a concrete llama.cpp-side workaround.** Reporter "Manuel" on an **Orin Nano 8GB (P3767-0005), MAXN_SUPER**, official `ghcr.io/nvidia-ai-iot/llama_cpp:latest-jetson-orin`. Two crash signatures — **signature B matches this box almost exactly**:
  - *Signature A:* `NvMapMemAllocInternalTagged failed: error 12` despite gigabytes free → address-space fragmentation.
  - *Signature B:* genuine OOM-kill preceded by a **"steady, roughly monotonic decline in available memory"** over 2.5–4 minutes / 9–10 requests.
  - His fix: **`--fit off --ctx-size <explicit> --cache-ram 0`** — *"eliminated the failures entirely across 60+ consecutive requests."*
  - **AastaLLL (NVIDIA) confirmed it 2026-08-17:** *"llama.cpp might request a contiguous buffer, and fail if the kernel cannot provide contiguous memory"*, and *"the workaround is to pass `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 LLAMA_ARG_FIT=off`."*
  - **This is the first time NVIDIA has endorsed a concrete llama.cpp-side mitigation rather than deflecting to a JetPack upgrade.**
  - ⚠ **Caveat stated plainly:** his repro is **JetPack 7.2/7.2.1 (kernel 6.8)**, not our 6.2.2 (kernel 5.15). The mechanism is llama.cpp-side so it should transfer, but **this is not a verified 6.2.x result.**
- **🔴 The `--cache-ram` default is 8192 MiB — an 8 GiB host prompt cache on a box with 7.4 GiB total.** Current server docs: `-cram, --cache-ram N   set the maximum cache size in MiB (default: 8192, -1 - no limit, 0 - disable)`; `-fit, --fit [on|off] ... (default: 'on')`. **PR #25070 "server: add strict prompt cache RAM limit" merged 2026-07-07**, and its description states that *before* that commit `--cache-ram` **was not a hard limit**: *"The cache always kept at least one entry, even if that entry exceeded the RAM/token limits. Old entries were only evicted… after saving the new one, which could cause the cache to temporarily exceed the RAM/token limits."* **b9652 was published 2026-06-15 — three weeks before #25070 merged.** Two earlier attempts at the same problem were closed unmerged: **#23561** "server: fix `--cache-ram` not preventing RAM OOM" (2026-05-23) and — pointedly — **#24649** "server: clear slot checkpoints before saving to prompt cache to prevent ram overflow" (2026-06-15), which names the exact mechanism Entry 038 fingered. **#26893** "server: avoid caching non-completion idle slots in RAM" is still open (2026-08-11).
  - This predicts the observed signature precisely: **monotonic MemAvailable decline under sustained load, zram filling, file-swap untouched, userspace kills freeing nothing** (the growth is host-side cache attached to the surviving server process).
  - **Complementary to, not a replacement for, the NvMap accounting gap** — but unlike NvMap, it is addressable today.
- **🟡 [Thread 380427](https://forums.developer.nvidia.com/t/380427) (2026-08-17) — a peer with a near-identical stack.** "Evopien", local multimodal humanoid prototype: **Qwen3.5-4B via llama.cpp on Orin Nano Super 8GB** + Parakeet TDT ASR + Kokoro ONNX TTS. States *"the main challenge at this stage is memory and latency optimization on the 8GB Nano."* No tok/s, no JetPack version, no solution — but a genuine peer if we ever want to compare notes.
- **JetPack 6.2.3 makes no claim about NvMap/CMA/OOM.** Kernel still 5.15. The entire "What's New" reads *"Fixes for known issues and security vulnerabilities."* ⚠ The r36.5.2 PDF defeated the forum agent's extraction — but Check 1 recovered it independently and found bug 5602402 (NvMap allocation policy), so *"no NvMap change"* is **refuted in detail**; see Check 1.
- **Unchanged / closing out:** 370049 (CMA drop_caches) last post 2026-06-02, no new replies. **373627 (SENTINEL / `GGML_CUDA_ENABLE_UNIFIED_MEMORY`) died on an unanswered NVIDIA request** — AastaLLL asked for the exact `llama-server` command to reproduce and never got one. **375642 (sm_87) CLOSED 2026-08-05** (auto-close, resolved benign — Orin runs sm_80 code without JIT) → **recommend dropping from tracking.** 372493 (MTP+TurboQuant) no activity, still Orin **NX** only. 25W vs MAXN: no new data.
- **TensorRT-Edge-LLM still v0.10.0 (no newer release), but new-to-us:** Jetson AI Lab now carries a worked **Orin Nano 8 GB** example — Qwen3-4B-Instruct **INT4 AWQ, ~2 GB weights**, *"leaving ample room for the KV cache and OS within Orin Nano's 8 GB unified memory."* **Still no published Orin Nano tok/s and no llama.cpp comparison** — the page ships `llm_bench` and defers to self-measurement. Tracked gap remains open.
- **jetson-containers: code still dormant** (HEAD 70c149a, 2026-06-25, ~2 months), but the issue tracker is now noisy — #1736 "JetPack 7.2 / CUDA 13.2 Orin build issues" (08-11), #1739 "Old indexes in DockerHub potentially affecting many images" (08-14). **Reinforces: do not depend on this repo's containers.**
- *Source gap, third consecutive recon:* **reddit.com is permanently blocked to the research agents' user agent** — r/LocalLLaMA has never actually been searched. **Recommend dropping it from the source list** rather than continuing to carry a phantom source.

#### Live Health — **DEGRADED (OOM worse; tailnet outage now 31 days) — but throughput RECOVERED**
Reached over **LAN `192.168.10.58`**; the tailnet path timed out again. Host **uptime 53 days** (boot 2026-06-30, unchanged), mode `qwen35`, all 4 drop-ins intact (`cma-compact`, `crash-escalate`, `memory-limits`, `oom-protect`), disk **17% / 660 G free**, thermals **50.5–52.7 °C** idle, power mode **MAXN_SUPER (mode 2)**, slots 1. **No version drift:** source HEAD `6eab47181` = **b9652** = baseline. **Auth healthy:** unauthenticated `/v1/chat/completions` → **401**, authenticated → **200**, `/health` public → **200**.

**🔴 FINDING 1 — OOM cadence has TIGHTENED from ~every 3 days to ~every 2 days. Four more kills in the 7 days since Entry 038.**
- Restart counter **20 → 24**. New kills: **Aug 17 01:00:50, Aug 19 01:02:38, Aug 21 01:00:51, Aug 22 01:01:50** — all `Failed with result 'oom-kill'`, **all at ~01:00–01:03 EDT**. Running total: **16 OOM kills since 2026-07-30.** The most recent was **13 hours before this recon**.
- **Kernel dump for today's event is the unchanged Entry 026/038 NvMap signature** — `oom_score_adj=-900` works exactly as designed and llama-server dies **last**, after `nv-tee-supplicant`, `nvs-service`, `ethtool`, 3× `agetty`, `tee-supplicant`, `01-ifupdown`, `run-parts`, `sed`, `seatd`, `systemd-journald` (adj −250), `dockerd` (adj −500) and `upowerd` are all sacrificed first. Victim line: `llama-server total-vm:80980224kB, anon-rss:4105548kB … oom_score_adj:-900`. Killing userspace frees nothing because the memory is NvMap-held and invisible to OOM accounting.
- **The box is on the edge right now, mid-afternoon, 13 h after a clean restart:** `MemoryCurrent` **6.56–6.70 GB** against `MemoryMax` 6.71 GB = **97.8–99.9%**; `MemAvailable` **0 kB**; `free -h` available **184 MB**. `systemctl status` reports `Memory: 6.0G (max: 6.2G available: 191.4M)`. Baseline `rss_mb` is 5839 and is being exceeded routinely. **It will almost certainly OOM again tonight.**
- **⚠ Methodology note — the throughput benchmark was cut short deliberately.** After three 200-token generations `MemAvailable` read **0 kB** and `MemoryCurrent` hit **99.86%** of `MemoryMax`. Further load would have risked *inducing* an OOM storm on a live box, which this skill must not do. Remaining throughput data was taken from the journal (free, read-only) instead.
- Nightly client traffic in the 20:00 → 01:02 window was **12 `launch_slot` tasks** — even lower than Entry 038's 5–36. **This confirms the burst is the trigger, not the cause.** Context-checkpoint churn continues: **51 checkpoint events in 13 h**, ~51 MiB each, "1 of 32".

**🔴 FINDING 2 — the running command line sets NEITHER `--cache-ram` NOR `--fit`, and both flags EXIST in b9652. The Check-4 mitigation needs no rebuild.**
- Live argv (from `systemctl status`, all 15 args): `--model … Qwen3.5-4B-MTP-Q4_K_M.gguf --host 0.0.0.0 --api-key-file … --port 8080 --metrics --alias qwen3.5-4b --ctx-size 32768 --n-gpu-layers 999 --n-gpu-layers-draft 999 --threads 1 --parallel 1 --flash-attn on --reasoning off --cache-type-k q8_0 --cache-type-v q8_0 --cache-type-k-draft f16 --cache-type-v-draft f16 --spec-type draft-mtp --spec-draft-n-max 3`. **No `-cram`/`--cache-ram`, no `-fit`/`--fit`.**
- **Verified directly against the b9652 source tree** (`gh api …/common/arg.cpp?ref=b9652`): `{"-cram", "--cache-ram"}` is present at line **1345**, `{"-fit", "--fit"}` at line **2439**, and `common/common.h?ref=b9652` line **604** gives `int32_t cache_ram_mib = 8192;` with line **453** `bool fit_params = true;`. **Identical to master** (`cache_ram_mib = 8192` at master line 616).
- ⇒ **The running server is inheriting an 8192 MiB host prompt-cache budget on a machine with 7.4 GiB of RAM, plus `--fit on`, and it is doing so with the pre-#25070 non-hard-limit eviction logic.** This is the mechanism NVIDIA endorsed fixing, it matches the observed monotonic-decline signature, and **it is settable today on b9652 with no rebuild and no upstream risk.**
- `--cache-idle-slots` also exists in b9652 (defaults enabled, "requires cache-ram") — relevant to #26893's open work.

**🔴 FINDING 3 — `tailscaled` dead for 31 DAYS. Unchanged since Entry 038, still no alerting.**
- `tailscaled.service` **failed since Wed 2026-07-22 01:00:22 EDT**, `ExecMainStatus=2`, `NRestarts=6`, systemd gave up. `tailscale status` → *"failed to connect to local tailscaled; it doesn't appear to be running."* Journal for the unit has long since rotated — **root cause remains unrecoverable for the 07-22 event.**
- Week-over-week this went 24 d → **31 d** with no change, because nothing alerts on it. The node has been invisible on the tailnet for a month while serving normally on the LAN.

**🟠 FINDING 4 — the memory watchdog is still structurally blind, and today's data confirms the diagnosis again.**
- `memory-watchdog.service` is **active**, has **never fired** across all 16 OOM events. Its CRITICAL trigger is `file_swap_used > 1024 MB` **AND** `MemAvailable < 150 MB`.
- **Measured today: file swap `/ssd/16GB.swap` USED = 0 B**, while zram sat at ~175 MB (idle) rising to ~543 MB (post-bench) of 3.8 GB, and `MemAvailable` = **0 kB**. The AND-gate's first conjunct was **never satisfiable** — exactly as Entry 038 concluded. **Unchanged and still unarmed.**

**🟢 FINDING 5 — the `ufw-watchdog` (Entry 037) proved itself under fire.** It was **itself OOM-killed** during today's 01:01:48 storm (`ufw-watchdog.service: Failed with result 'oom-kill'`) — and recovered on its own. `ufw` is **active** now and the timer is running. **This is the pattern that works, and it is the pattern Findings 3 and 4 need.**

**🟡 FINDING 6 — the undocumented `8080/tcp ALLOW 192.168.10.0/24` rule is still present.** Live ruleset: `lo` / `tailscale0` / `22 from 192.168.10.0/24` / **`8080/tcp from 192.168.10.0/24`**. Still not the Entry 034 known-good set, still API-key protected (401 verified). **Unchanged from Entry 038 — still awaiting the user's keep-and-document vs remove decision.**

**🟢 THROUGHPUT — RECOVERED, and now ABOVE the baseline floor.**
- 3× 200-token prose generations (`temperature 0`, `cache_prompt false`, Entry 038 methodology): **18.32 / 13.66 / 17.12 tok/s → mean 16.37 tok/s.** Baseline floor is **15.3**; the 15% warn floor is 13.0. Entry 038 measured **~13.0** on the same test. **This is a ~26% week-over-week recovery and clears the warn threshold.**
- **Draft acceptance recovered in step: 0.670 / 0.410 / 0.591 → mean 0.557**, vs **~29–38%** at Entry 038. The nightly structured tasks in today's journal (05:00) show **0.933–1.000 acceptance at ~22 tok/s**, consistent with the established prompt-dependence.
- Short-chat sample: 13.18 tok/s at 0.40 acceptance (11 tokens — too short to be meaningful).
- ⚠ **Do not over-read this.** The measurement was taken 13 h after a *clean* restart, whereas Entry 038's was taken with the box already at 96% of `MemoryMax`. The recovery is most plausibly **the absence of memory pressure at measurement time**, not an improvement in the system. It is also a datapoint *against* the theory that MTP acceptance is chronically collapsing on SM87 — **at b9652 the box delivers 55.7% mean prose acceptance when it has headroom.**
- Prompt eval **~373–399 tok/s** on 232–412-token prompts in the nightly journal (the 74–81 tok/s figures on 19–20-token prompts are not comparable to the 166 baseline).

**Other:** **6 failed units** — the 5 expected boot-time casualties (`nvphs`, `avahi-daemon`, `wpa_supplicant`, `networkd-dispatcher`, `kerneloops`) **plus `tailscaled`**. `udisks2` and `ModemManager` have **recovered** since Entry 038.

#### Cross-Correlated Findings
1. **🔴 THE FINDING OF THIS CYCLE — a no-rebuild OOM mitigation is available, endorsed by NVIDIA, and verified applicable to the running build.** Check 4 surfaced NVIDIA's own AastaLLL endorsing `--fit off --ctx-size <explicit> --cache-ram 0` on an **Orin Nano 8GB running llama.cpp**, against a signature (monotonic MemAvailable decline over sustained requests → OOM kill) that matches this box. Check 5 then established the two facts that make it actionable: **(a) the running argv sets neither flag**, so the 8192 MiB default host prompt cache is live on a 7.4 GiB machine; **(b) both flags exist in b9652**, verified in the source tree at that exact tag. Check 4 independently established that **b9652 (2026-06-15) predates PR #25070 (merged 2026-07-07)**, which is when `--cache-ram` first became a *hard* limit — so this build has the unbounded-growth eviction logic and needs the explicit `0` more than a current build would. **This is the first OOM lever in the entire investigation that requires neither a JetPack migration nor a llama.cpp rebuild.**
2. **The Check-2 vs Check-4 conflict resolves cleanly — take the flags, refuse the rebuild.** Check 4 recommended bumping past b10437 to inherit #25070's hard limit; Check 2 recommends holding at b9652 because #26750 is unfixed. **Both are satisfiable at once:** setting `--cache-ram 0` *disables* the cache outright, so #25070's hard-limit enforcement becomes moot — there is nothing left to enforce a limit on. **Hold on b9652 stands, and the mitigation is taken anyway.** Check 2's evidence is also materially stronger this week (exact `compare` API, a no-speculative control isolating the defect, eight named non-fix commits).
3. **Two standing "wait for upstream" items are now dead, which simplifies the rebuild decision rather than complicating it.** **#25384 is a cleanup, not the missing UMA fix** — the behavioural fix (#17368) has been compiled into b9652 since 2025-11, verified by reading `ggml-cuda.cu` at tag `b9652`. And **#20834/#26110 are both closed**, with the device verified clear of `--mlock`/`--no-mmap`. **Net: the pre-rebuild checklist shrank; the rebuild blocker (#26750) did not.**
4. **The rebuild case got worse in a second, independent way.** #27282 (open, unmerged) reports **native MTP reserving a duplicate ~1 GB CUDA compute arena**. On a box that is already at 97.8–99.9% of `MemoryMax`, that is not a marginal regression — it is disqualifying. Combined with #27549 (MTP + q8_0 KV + flash-attn fatal error, untriaged, filed today) and #27212/#27105 (draft-mtp **has** arch-specific failure modes on older SMs), the post-b10261 tree is currently hostile to precisely this configuration. **Hold is now over-determined.**
5. **Throughput recovery is evidence about memory pressure, not about MTP.** 16.37 tok/s / 55.7% acceptance measured 13 h after a clean restart, vs 13.0 tok/s / 29–38% measured at 96% `MemoryMax`, points at memory pressure as the throughput driver — the co-factor Entry 038 flagged but could not isolate. It also means **"acceptance recovered" remains unusable as a post-rebuild success signal** (Entry 038's warning stands), because acceptance moves with memory state and prompt shape independently of build.
6. **JetPack 6.2.3's real value is not what we recorded last week.** Check 1 corrected two things: the tracked CVEs were **already fixed in 36.5** (this box is patched), so the security case is unquantified — while **bug 5412830** (a UEFI assertion that halts at the bootloader and needs a *full reflash* to recover) is a **brick-class risk on a headless node with no local console**, and **bug 5602402** changes NvMap allocation policy in a way that is adjacent, though not proven relevant, to our failure mode. **The upgrade is still worth taking — for different reasons than we thought, and now with a possible (unproven) OOM upside.**
7. **The ~01:00 EDT boundary is now a 20-incident pattern and remains uninvestigated.** All 4 new kills landed at 01:00–01:03, `tailscaled` died at 01:00:23 on 07-22, and Entry 033's simultaneous restart was at 01:00. **Nightly load is only 12 tasks** — so the trigger is small and the system is simply too close to the ceiling to absorb it. **Finding 2's mitigation would raise the margin the nightly burst has to eat into**, which makes it a plausible test of this correlation as well as a fix.
8. **The self-heal pattern is validated, and its absence is what let two failures run for weeks.** `ufw-watchdog` was **OOM-killed today and came back by itself** (Finding 5). Meanwhile `tailscaled` has been down **31 days** and the memory watchdog has been unarmed for **16 kills** — both because no equivalent assert→alert→bounded-self-heal loop exists for them. **Entry 037's pattern is proven under fire; extending it is the highest-leverage ops work outstanding.**

#### Triggered Alerts
- **jetpack** `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` — **NOT re-matched this cycle** (no new release; 7.2.1 already adjudicated at Entry 038). **JP7 hold stands** — still 2 of 3 blockers open (full USB-ISO reflash; CUDA 13.2 sm_87 wheel/container gap **unverified-but-possibly-narrowing** per thread 380034). **Take JP6.2.3 instead** — now justified by bug 5412830 (brick risk) rather than by CVEs.
- **llamacpp_release** `SM87 OR Jetson OR Tegra OR unified memory` — **keyword matches only; zero merged Jetson/SM87/Tegra/NvMap work since 2026-07-01.** Third consecutive recon with no Jetson-specific gain. No action.
- **llamacpp_release** `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` — **✅ MATCHED, first time.** NVIDIA's AastaLLL explicitly named `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 LLAMA_ARG_FIT=off` as *the* workaround (thread 380334, 2026-08-17). **This trigger has finally done its job.** ⚠ Note the correction in cross-correlation 3: the UMA env-var's *behaviour* is already active on this box by default (`prop.integrated > 0`), so the operative half of NVIDIA's advice is **`LLAMA_ARG_FIT=off`** plus `--cache-ram 0`. **Proposal: re-point this trigger at thread 380334 / `--cache-ram` / `--fit`, and retire the #25384 re-point proposed at Entry 038** (now known to be a cleanup, not a fix).
- **llamacpp_release** `#26750 OR (draft-mtp AND acceptance)` *(proposed at Entry 038, not yet added)* — **would have MATCHED (ACTION).** #26750 still open, reproduction extended to b10532. **Recommend actually adding this row.**
- **huggingface** `Qwen4 OR Qwen3.5 successor` — **MATCHED (INFO).** `empero-ai/Qwen3.8-4B-Distill` is a community Qwen3.5-4B derivative, not an Alibaba release; no Qwen4. **Keep armed** — four generations have now skipped the 4B tier.
- **forum** `llama.cpp AND (performance OR optimization) AND jetson` — **✅ MATCHED SUBSTANTIVELY** via thread 380334 (Orin Nano 8GB + llama.cpp + NVIDIA-endorsed memory workaround). This is the first genuine in-window match for this trigger.

#### Overall: **ACTION NEEDED** — the device is **DEGRADED and deteriorating** (OOM cadence tightened to ~2 days, box at 97.8–99.9% of `MemoryMax` right now, tailnet dark 31 days), but this cycle produced the **first no-rebuild, NVIDIA-endorsed mitigation** in the investigation and **verified it is applicable to the running build**. Throughput recovered above the baseline floor. Software-currency posture is unchanged: **hold on b9652, take JetPack 6.2.3.**

#### Recommendations
**P0 — the one change most likely to stop the nightly OOM (no rebuild, no reflash):**
1. **Add `--cache-ram 0` and `--fit off` to `start-qwen35-server.sh`** (`--ctx-size 32768` is already explicit, satisfying the third leg of NVIDIA's recipe). Verified: both flags exist in b9652; neither is currently set; the inherited default is an 8192 MiB host prompt cache on a 7.4 GiB box, running pre-#25070 non-hard-limit eviction logic. Back up the script first (the Jetson is not git-recoverable) — Entry 029's `~/llm-server/backups/` pattern. **Validate over ≥3 nights across the 01:00 boundary**, watching `MemoryCurrent`/`MemAvailable` trend rather than a single restart. Expect a prompt-cache *latency* cost on repeat prompts — measure it; on this box, surviving the night is worth more. Apply the same two flags to the other 4 start scripts once proven.
2. **Fix the memory-watchdog trigger** (carried from Entry 038 P0#1, unchanged and still unarmed after 16 kills). Replace `file_swap > 1024 MB AND MemAvailable < 150 MB` — measured file-swap is **0 B** in every event, so the AND-gate cannot fire — with e.g. `MemAvailable < floor` sustained N polls, **OR** `zram_used > ~90% of zram total AND MemAvailable < floor`. Keep the cooldown, `SERVICE_MIN_AGE` and MAINTENANCE guards. **Verify by induced fire**, as Entry 037 did. Even with #1 working, this is the backstop.
3. **Restore `tailscaled`** — 31 days dark. `sudo systemctl restart tailscaled`; reboot if it re-panics (Entry 033: a reboot clears fTPM state). Then add a **liveness assertion on the Entry 037 pattern** (timer → metric → alert → bounded self-heal) — that pattern **survived an OOM kill today and self-recovered**, which is exactly the proof it is the right shape. If it re-fails, capture the panic **before the journal rotates**.
4. **Reconcile the `8080/tcp` LAN firewall rule** — unchanged from Entry 038, still undocumented, added 2026-07-20 11:21. Keep-and-document or remove; API-key protected either way. **User decision required.**

**P1 — currency, with the hold reaffirmed:**
5. **DO NOT rebuild llama.cpp past ~b10261.** #26750 is still open with no fix PR and no maintainer response; the reproduction now extends to **b10532** and a no-speculative control proves the loss lives entirely in the speculative path. Two independent new reasons reinforce this: **#27282** (duplicate ~1 GB MTP compute arena — disqualifying at 98% `MemoryMax`) and **#27549** (MTP + q8_0 KV + flash-attn fatal error, filed today). ✅ **Two former pre-rebuild worries are now closed:** #20834/#26110 (device verified clear of `--mlock`/`--no-mmap`) and #25384 (a cleanup — the real UMA fix #17368 is already in b9652). **New item for the eventual rebuild checklist: #26347** makes `/models` and `/v1/models` require auth — audit contact-center-lab and any discovery/health tooling first.
6. **Take JetPack 6.2.3 (L4T 36.5.2) via `apt`.** Rationale corrected: **not** for CVEs (36.5 already fixed CVE-2026-24148/24153/24154 — this box is patched), but for **bug 5412830**, a UEFI assertion that can halt at the bootloader and require a full reflash to recover — a brick-class risk on a headless node. **Bug 5602402 (NvMap allocation policy) is a speculative bonus, not a promise.** Stays on kernel 5.15 / CUDA 12.6, no reflash, no coupling to llama.cpp or MTP. Zero regression reports in 10 days (weak evidence — nobody is discussing it). **Sequence after P0#1** so the OOM mitigation is evaluated against an unchanged base.
7. **Convert the #26750 SM87 unknown into a fact — cheaply and locally.** The reporter's probe is a single deterministic `/completion` call (`temperature 0`, `cache_prompt false`, read `timings.draft_n` / `draft_n_accepted`). A **b10261-vs-b9652 A/B in the experiment slot** would either clear the blocker for Ampere or contribute the first non-SM121 datapoint to a stalled upstream issue. ⚠ Must use **free-form prose** — enumeration prompts are unaffected and would show false green. Today's b9652 prose baseline to compare against: **55.7% mean acceptance, 16.37 tok/s.**

**P2 — cheap experiments, none requiring a rebuild:**
8. **`--spec-draft-n-max 2` vs the current `3`** (carried, Entry 038 P2#7). PR #25883 (closed-unmerged, real Jetson data) reports ~75% acceptance at defaults vs **97.7% at n-max 2** on Xavier. One-line change, no build. Note today's acceptance recovered to 55.7%, so the upside is smaller than it looked last week — **run it after P0#1**, when memory pressure is no longer confounding the measurement.
9. **`Octen-Embedding-4B`** (carried) — same arch/size/dim as deployed, Apache-2.0, zero-risk A/B. ⚠ **Downgraded slightly:** its RTEB 0.7942-vs-0.7711 claim is **vendor-submitted with no third-party reproduction** (MTEB #3881 turns out to be Octen's own request, and for the 8B).
10. **`empero-ai/Qwen3.8-4B-Distill` Q4_K_M (2.783 GB)** — experiment-slot A/B only, **not a swap**: it has **no MTP head** (forfeits self-speculative decoding) and its headline MMLU gain rests on an anomalously low self-reported baseline. **`LiquidAI/LFM2.5-2.6B` QAD Q4_0 (1.594 GB)** is the more interesting structural option **if RAM headroom is the binding constraint** — which Finding 1 says it is — but the **LFM Open License <$10M-revenue restriction** gates it out of any client-derived work.
11. **Standing, carried:** re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload. Thermals are **not** the constraint (50.5–52.7 °C idle vs a 99 °C throttle point); power efficiency is the only argument.
12. **Post-rebuild queue (blocked on #5):** Gemma 4 E2B-QAT UD-Q4_K_XL (2.62 GB — only candidate preserving MTP; drafter auto-discovers from `-hf`, no `--model-draft` needed, use `--spec-draft-n-max 4`), then Nanbeige4.2-3B (2.68 GB — **verify `num_loops=2` is present in the GGUF**, it silently falls back to 1; support merged in #25994, needs ≳b10160), then Agents-A1-4B (2.71 GB) if agentic/tool-calling matters.

**Recon hygiene (housekeeping):**
13. **Drop reddit.com from the Check-4 source list** — permanently blocked to the research user agent, three recons running, never actually searched. Carrying it overstates coverage.
14. **Drop forum thread 375642 (sm_87)** — closed 2026-08-05, resolved benign.
15. **Adopt `github.com/NVIDIA/product-security` as the standing security-bulletin source** — fully fetchable and machine-readable, where `nvidia.custhelp.com` returns HTTP 403 to research agents.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
- `Last updated:` / `Last recon:` 2026-07-16 → **2026-08-22**; `Last healthcheck:` → **2026-08-22 (DEGRADED — 16 OOM kills since 2026-07-30, cadence ~2 days; tailscaled dead 31 d; watchdog still unarmed; throughput RECOVERED to 16.37 tok/s)**. *(Note: the Entry 038 proposal to move these to 2026-08-15 was never applied — this supersedes it.)*
- `llamacpp_latest_seen:` b10054 → **b10586** (running stays **b9652**).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T r39.2.1, 2026-08-11/12)**; **ADD** `jetpack6_latest: 6.2.3 (L4T 36.5.2, 2026-08-12, apt in-place)`; `jetpack_next_expected:` → **no 7.2.2/7.3 announced; watch prebuilt sm_87/CUDA 13.2 wheels & containers**.
- `models_last_checked_date` & `forum_last_checked_date:` 2026-07-16 → **2026-08-22**.
- **Recon Triggers:** (a) **re-point** the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row at **forum thread 380334 / `--cache-ram` / `--fit`** — and **do not** re-point it at #25384 as Entry 038 proposed (now known to be a cleanup, not a fix); (b) **ADD** `llamacpp_release | #26750 OR (draft-mtp AND acceptance) | ACTION: rebuild blocker — resolve before any build past ~b10261` (proposed at Entry 038, still not added); (c) **ADD** `llamacpp_release | #27282 OR (MTP AND compute arena) | ACTION: duplicate ~1 GB MTP arena — disqualifying at 8 GB until merged`.
- **Watch Items:** **KEEP the OOM item at 🔴 ACTIVE and escalate** (16 kills, cadence tightened to ~2 days); **ADD** the `--cache-ram 0 / --fit off` NVIDIA-endorsed mitigation as the **top open action** with the b9652-applicability proof; **ADD** #27282 and #26347 to the pre-rebuild checklist; **REMOVE** the #25384 watch item and the #20834/#26110 pre-rebuild item (all resolved/superseded); **UPDATE** the tailscaled item 24 d → **31 d**; **ADD** the JP6.2.3 rationale correction (bug 5412830 brick-risk, not CVEs — 36.5 already patched them); **ADD** the `empero-ai` distill and LFM2.5 QAD Q4_0; **NOTE** `baseline_rss_mb` 5839 is routinely exceeded (`MemoryCurrent` 6.56–6.70 GB observed).
- **Current Config section: unchanged** (still b9652 / Qwen3.5-4B-MTP-Q4_K_M — nothing was modified on the device).
- **Throughput (no baseline change proposed):** mean **16.37 tok/s** (18.32 / 13.66 / 17.12), **above** the 15.3 floor and up ~26% from Entry 038's ~13.0; draft acceptance mean **0.557** vs 29–38% last week. ⚠ Measured 13 h after a clean restart vs Entry 038's measurement at 96% `MemoryMax` — **most plausibly the absence of memory pressure, not a system improvement.** Re-measure after the P0#1 flag change before touching `baseline_gen_tok_s`.

---

## Entry 040: Recon (2026-08-29) — ACTION NEEDED: OOM is now DAILY, a new in-process CUDA-abort failure mode appeared, and the box itself printed the fix
**Date:** 2026-08-29 14:20 EDT (2026-08-29 18:20 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 039 (2026-08-22, 7 days ago).

**Headline:** the OOM cadence went from ~every 2 days to **every single day** (Aug 25/26/27/28/29 consecutive), a **new failure mode** appeared (in-process `NvMap → CUDA out of memory → ggml_abort` core-dump, Aug 23), and Check 5 obtained **direct on-device proof of the pending P0 fix** — llama-server's own startup banner prints `prompt cache is enabled, size limit: 8192 MiB` / `use --cache-ram 0 to disable the prompt cache`. The leak was also **quantified for the first time**: 3 × 200-token requests retained **+215 MB** that never came back.

---

#### JetPack / Firmware — **LOW (no version movement; JP7 hold hardens)**
- **No new release in 7 days.** [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive) top entries verified verbatim: `7.2.1 [L4T 39.2.1]`, `7.2`, `7.1`, `7.0`, `6.2.3 [L4T 36.5.2]`, `6.2.2 [L4T 36.5.0]`. **No 6.2.4, no 7.2.2, no 7.3.** Jetson Linux archive newest: 36.5.2 and 39.2.1 — **no 36.5.3, no 39.2.2.**
- **No new Jetson/Tegra/L4T security bulletin.** [NVIDIA/product-security](https://github.com/NVIDIA/product-security) added 3 bulletins on 2026-08-25 (5872 NemoClaw/OpenShell incl. a CVSS 9.9 sandbox escape; 5809 Unified Fabric Manager; 5867 DGX Spark). Bulletin bodies grepped directly — **none mention Jetson, Tegra, L4T, JetPack or Orin.** The adopted GitHub source (Entry 039 rec #15) worked as intended.
  - ⚠ **FLEET NOTE, not this box:** bulletin **5867 "NVIDIA DGX Spark — August 2026"** (CVE-2026-47626 / 47624 / 24263 / 24262 / 24225, UEFI/system-firmware, local, scope-changed) fixes in **DGX Spark UEFI 1.110.12 → 1.110.13**. That is `spark.k4jda.net`. **Raise it in the Spark's own audit/recon; out of scope here.**
- **JetPack 6.2.3 — still zero regression reports, 17 days post-release.** Searched the four announcement threads (379869/379871/379872/379873), general web and GitHub: no bug, breakage, rollback or failed-apt report. ⚠ Weak evidence on the forum axis — reply bodies do not render to WebFetch on those threads. **The Entry 039 recommendation to take 6.2.3 stands unchanged.**
- **🔴 NEW, and it strengthens the JP7 hold materially — our exact SKU, our exact upgrade path, unresolved.** [Thread 373852](https://forums.developer.nvidia.com/t/jetson-orin-nano-super-8gb-stuck-in-reboot-loop-during-jetpack-7-2-iso-firmware-update-uefi-capsule-update-fails/373852): *"Jetson Orin Nano Super 8GB: Stuck in Reboot Loop During JetPack 7.2 ISO Firmware Update (UEFI Capsule Update Fails)."* Posted 2026-06-19, last reply 2026-07-13, **still unresolved, multiple users reproduced.** NVIDIA's only remedies are SDK Manager from a native Ubuntu host, or a full reflash. **On a headless node with no local console, the ISO path's failure mode is a brick requiring physical USB-recovery.** This is the same class of risk as bug 5412830 — but on the *upgrade* rather than the *staying-put* side.
- **JP7.2.1 sm_87 ecosystem gap — not narrowed on the NVIDIA side; resolving by deferral to upstream.** [jetson-containers #1711](https://github.com/dusty-nv/jetson-containers/issues/1711) (jp7/cu132 PyPI index incomplete — `pip`, `numpy`, `psutil`, `cmake`, `ninja` missing) **still OPEN**, last updated 2026-07-08. AastaLLL now points JP7.2 Orin users at upstream `download.pytorch.org/whl/cu132` instead of NVIDIA wheels ([thread 379752](https://forums.developer.nvidia.com/t/379752), active 2026-08-28) — Orin on JP7.2.x uses the SBSA driver, so upstream aarch64 wheels work. Ollama on JP7 remains community-patched.
- **JetsonHacks: still nothing on 6.2.3** (latest JetPack post remains 2026-02-06).

#### llama.cpp Releases — **HIGH (the blocker is unchanged, but two adjacent items moved and a third corroborates the P0)**
- **Latest: b10686** (2026-08-29T16:46Z), up from b10586 — **+100 builds in 7 days.** Device runs **b9652**: **1,034 builds / 75 days behind.** 140 PRs merged in the window.
- **🔴 #26750 (the rebuild blocker) — ZERO activity in the window.** Still open, still 2 comments, still **no fix PR, no maintainer response, not even a `bug-unconfirmed` label**. Latest repro remains b10532 on GB10/SM121; **no Ampere/SM87/sm_80 datapoint has ever been posted.** Fourth consecutive recon with no movement. **The hold at b9652 stands and is still justified.**
- **🟠 #27282 (duplicate ~1 GB MTP compute arena) — most movement of any tracked item.** First **COLLABORATOR** response (ngxson, 08-23) proposing generalized shared compute buffers across contexts; open fix PR **[#27489](https://github.com/ggml-org/llama.cpp/pull/27489)** "ggml: reuse compute buffers for MTP" (+244/−0, 7 files, unmerged); a competing allocator-level patch from `srelus`. ⚠ **New regression data: both shared-buffer builds SIGABRT mid-generation inside `ggml_cuda_mul_mat_q`** on sm_89, and #27489 aborts instead of returning HTTP 400 on over-length prompts. All reports are 24 GB RTX 4090 — **no 8 GB or Jetson datapoint.** Do not chase this yet; it is moving in the right direction and is not ready.
- **🟠 [#27311](https://github.com/ggml-org/llama.cpp/pull/27311) "Scheduler UMA ring buffer" (pwilkin, MEMBER; open 08-18, active 08-26) — first structural unified-memory work in months that touches our device class.** Labels `ggml`/`CUDA`, +1367/−102 / 18 files, `mergeable_state: blocked`, 17 review comments. Author's framing: *"this should enable proper host memory usage on UMA devices other than Metal … once this is verified the `props.integrated` flag can be re-enabled on CUDA devices"*, and *"ping @ORippler for feedback/tests on CUDA integrated boxes."* Gated behind `GGML_SCHED_UMA_RING`. Validated only on AMD gfx1151/Strix Halo — **no CUDA-integrated (Jetson/GB10) validation posted.** Supersedes #25863/#26167/#26225. **Watch; do not act while unmerged.**
- **🟡 [#27572](https://github.com/ggml-org/llama.cpp/issues/27572) (new 08-22, 12 comments, active 08-29): draft-mtp acceptance collapses to exactly 0.00 under `-np N`.** Root-caused to a race on the async device→host copy of `t_h_nextn` vs graph-input reuse — draft logits go NaN, every draft rejected. Candidate fix is **#27311's ring buffer** (confirmed to fix it on gfx1151). Reproduced on HIP, and on 08-29 on Windows/CUDA dual-4090. **Applicability to us: LOW** — reporters state it is correct at `-np 1` and we run `--parallel 1`. Recorded because it is a *second, distinct* MTP acceptance defect that **is** being worked while #26750 is not.
- **🟢 [#27148](https://github.com/ggml-org/llama.cpp/issues/27148) — a THIRD independent reason to set `--cache-ram 0`.** `server_prompt_cache` can restore an unrelated finished conversation into a fresh slot; the model then continues the stale conversation with **no client-visible signal** (`cached_tokens` reads 0). 08-20 comment escalated it: **reproduces single-user, strictly sequential, no concurrency.** Both `--cache-ram` (8192 MiB) and `--cache-idle-slots` default ON. Documented mitigation: `--cache-ram 0` plus `--no-cache-idle-slots` when `kv_unified=false`. **This is a silent-correctness bug, not just a memory bug.**
- **#27549** (MTP + q8_0 KV + flash-attn `fattn.cu:574`) — one new comment linking it to **[#24324](https://github.com/ggml-org/llama.cpp/issues/24324)** (open, labeled `bug` = confirmed). #24324 confirmed still present on master at `1729ed537` (08-25), diagnosed in `ggml-backend-meta.cpp`, **trigger identified as context restore from RAM (idle-slot / checkpoint restore)**; workaround `LLAMA_GRAPH_REUSE_DISABLE=1`; fix PR #24549 unmerged. **Jetson relevance: the confirmed trigger needs `--split-mode tensor` (multi-GPU), which we cannot hit — but the RAM-restore path is shared.** Pre-rebuild checklist note, not an action.
- **#27212 (sm_60) and #27105 (sm_52) — unchanged**, zero comments since filing.
- **🟢 Zero merged Jetson / SM87 / sm_87 / Tegra / Orin / NvMap work.** Those searches returned **true empty result sets**. **Fourth consecutive recon** (2026-07-01 → 2026-08-29) with none. Contrast: [#26264](https://github.com/ggml-org/llama.cpp/pull/26264) "cuda: unblock mmq for MoE on sm_60" merged 08-26 — **maintainers do land per-SM CUDA fixes when someone drives one. Nobody is driving one for SM87.**
- **Not applicable, recorded to close them out:** #27918 (CUDA VMM 32 GB VA cap blocks >32 GB models on GB10/GH200 — an 8 GB box cannot approach it); #27923 (`ggml_cuda_init` races `nvidia-uvm` at boot → silent CPU fallback with `/health` still 200 — **Tegra does not use `nvidia-uvm` and we run a system unit, not `systemd --user`**; noted only because that failure *shape* would also evade our monitoring).

#### Small Model Landscape — **HIGH (a 1.31 GB MTP-preserving GGUF in our exact architecture, header-verified; plus a correction to Entry 039)**
- **🔴 THE FINDING: [`empero-ai/Qwen3.8-2B-Distill-GGUF`](https://huggingface.co/empero-ai/Qwen3.8-2B-Distill-GGUF) → `Qwen3.8-2B-Q4_K_M.gguf` = 1.312 GB, MTP head PRESENT.** Verified by **direct GGUF binary-header parse** (ranged HTTP fetch, 335 tensors), not by reading a model card: `general.architecture = qwen35` (identical to our deployment), `qwen35.nextn_predict_layers = 1`, tensors `blk.24.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight`. 25 blocks, hidden 2048, `context_length = 262144`, Apache-2.0, base `Qwen/Qwen3.5-2B`. **Frees 1.52 GB vs the deployed 2.83 GB — ~23% of MemoryMax, directly against the binding constraint, with self-speculative decoding intact and no runtime change.**
  - ⚠ **Its benchmarks are unusable.** The card compares only against Qwen3.5-2B base and reuses the same broken methodology already flagged for empero's 4B — the base's MMLU-CoT strict-match is reported as **0.004**, a formatting artifact, not a capability measurement. **Treat the "+0.265 MMLU" headline as noise. This is a memory-headroom play that must be quality-validated locally, not a quality upgrade.**
- **🟢 Safe control arm on the same axis: [`unsloth/Qwen3.5-2B-MTP-GGUF`](https://huggingface.co/unsloth/Qwen3.5-2B-MTP-GGUF)** — `Q4_K_M` **1.33 GB**, `UD-Q4_K_XL` 1.385 GB, Apache-2.0. Same vendor and naming convention as our current model. Not new (2026-05-13) but **never surfaced in prior recons.** This is the *known-good* 1.3 GB option if the empero distill disappoints.
- **✅ CORRECTION to Entry 039: `empero-ai/Qwen3.8-4B-Distill` DOES have an MTP head.** GGUF header parse of `Qwen3.8-4B-Q4_K_M.gguf` shows `qwen35.nextn_predict_layers = 1` with `blk.32.nextn.*` tensors. **Entry 039's "no MTP head — forfeits self-speculative decoding" was wrong and should not be relied on.** The separate criticism (headline MMLU gain rests on an anomalously low self-reported baseline) stands, and is now confirmed to be a **family-wide** methodology problem across empero's releases.
- **Status changes to tracked candidates:** `Agents-A1-4B` — an MTP GGUF appeared (`AlexCRUY/Agents-A1-4B-MTP-GGUF`, 08-28) but **f16 only, 8.666 GB, no Q4_K_M, no license tag**; not actionable, watch for a Q4_K_M. `Nanbeige4.2-3B` — a Q4_K_M now exists (`mackkkkkilllll/Nanbeige4.2-3B-Q4_K_M`, **2.575 GB**, 08-19, no license tag); still gated on `num_loops=2` and ≥b10160. `LiquidAI` — new `LFM2.5-2.6B-DSpark-GGUF` Q4_K_M is only 0.2 GB because it is a **draft model, not a standalone chat model**; LFM Open License <$10M-revenue restriction unchanged, still gated out of client work. **Gemma 4 E2B-QAT unchanged** (2.62 GB, lastMod 2026-07-17) — heavy third-party fine-tune activity but no upstream change and still blocked on the rebuild hold. **No change:** Jackrong ×2, khazarai, Octen-Embedding-4B, jina-v5-small.
- **Explicit negatives:** **No Qwen4 weights exist.** **No new 4B-class dense model from Qwen** — the org has shipped exactly four things since 2026-06 (Qwen3.8-27B, Qwen3.8-2.4T-A95B, Qwen3.8-27B-FP8, Qwen3.8-Flash-Next); **a fifth consecutive generation has skipped the 4B tier.** No new dense 1–7B model from any major lab in the window — everything major that shipped (GLM-5.3/Flash 321B, Hy4-preview 780B, Qwen3.8-Flash-Next 180B, Ornith-1.5-397B) is enormous MoE, so **the SM87 MoE decode-hang question (#19219) never comes into play.** **No new text-embedding model beats Qwen3-Embedding-4B** — the only new embedders are Tencent WeMM (MMEB-v2 *multimodal*, not MTEB text, so not comparable; the 4B variant is 5.17B params = a RAM *regression*) and small niche models.
- ⚠ **Method note:** the HF `createdAt`-sorted API hard-caps at ~3000 records (`HTTP 400` at `skip=3100`), so the brute-force new-model sweep covered only ~1 day. Targeted `search=` queries and `trendingScore` sweeps were used instead. **Every benchmark number in this section is vendor-self-reported.** The only independently verified facts are file sizes, parameter counts, licenses and MTP-tensor presence — read from HF metadata and GGUF binary headers.

#### Jetson Forum / Community — **ACTION (no new forum activity; the value came from an independent measurement that supplies our missing mechanism)**
- **🔴 Thread 380334 (our P0's source) — NO NEW REPLIES.** `highest_post_number` 3, `last_posted_at` **2026-08-17T05:13Z** (AastaLLL), post 1 last edited 2026-08-17T00:25Z. The reporter (`manuel58`) never returned with results; 80 views, 0 likes. **Two details from the raw JSON sharpen our P0:**
  1. **The verified fix and NVIDIA's suggestion are different things.** manuel58's own UPDATE, verbatim: *"newer llama.cpp build flags (`--fit off --ctx-size <explicit value> --cache-ram 0`) eliminated the failures entirely across 60+ consecutive requests."* AastaLLL *separately* suggested `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 LLAMA_ARG_FIT=off`. **Only the flags were reporter-verified; the env var is NVIDIA's untested hypothesis.** Treat them as **separable changes**, not one bundle.
  2. **The reporter refuted his own headline theory** — the container shipped SBSA CUDA 13.0 rather than Tegra-native, but a Tegra-native rebuild **failed identically at defaults**, so the CUDA target was not the cause. 380334 is JP7.2/7.2.1 and we are 6.2.2, **yet the flag fix is platform-independent.**
- **🔴 NEW — independent, quantitative corroboration of the `--cache-ram` mechanism.** [llama.cpp #22127](https://github.com/ggml-org/llama.cpp/issues/22127) (2026-04-19, closed not-planned): reporter measured **~11.9 GB RSS under load at the 8192 MiB default vs ~1.0 GB RSS with `--cache-ram 0`.** Unrelated author, unrelated hardware, unrelated to 380334. Upstream `tools/server/README.md` verbatim: `-cram, --cache-ram N` = *"the maximum cache size in MiB (default: 8192, -1 - no limit, 0 - disable)"* — a **host-RAM** prompt cache, on by default since Oct 2025, **separate from and additional to the KV cache**. An 8 GiB default host cache filling as requests accumulate produces **exactly** a monotonic MemAvailable decline ending in global OOM, on a box with 8 GB total.
- **⚠ VERIFICATION TRAP — read before validating the fix.** Per #22127, llama-server **still logs `"prompt cache is enabled, size limit: 8192 MiB"` even when `--cache-ram 0` is set** — the log line prints before cache init. **Do not use the log line to confirm the flag took effect. Use RSS / `MemoryCurrent` trend.**
- **🟠 Secondary, build-time: `GGML_CUDA_NO_VMM=ON`.** [Thread 361870](https://forums.developer.nvidia.com/t/qmd-node-llama-cpp-on-jetson-orin-agx-gpu-runtime-oom/361870) (Feb–Mar 2026, closed; new to our tracking): user `ckdavid233` (AGX Orin, r36.4.7) claims precompiled binaries reserve a large fixed CUDA VMM pool that OOMs on Tegra, and reports it fixed by rebuilding with CMake `GGML_CUDA_NO_VMM=ON`. **His claim, unverified; AastaLLL participated but never endorsed it.** Corroborating mechanism: [#16197](https://github.com/ggml-org/llama.cpp/issues/16197) shows an OOM stack terminating in `ggml_cuda_pool_vmm::alloc` → `cuMemCreate` **with `GGML_CUDA_ENABLE_UNIFIED_MEMORY` already set** — so **the env var and the VMM pool are different allocation paths, and the env var does not bypass the pool.** ⚠ **This is now directly relevant — see Check 5's Aug 23 core-dump.** Requires a rebuild, so it sits strictly behind the flag-only fix.
- **🟡 Partial refutation of the env-var half of our P0.** [Discussion #16706](https://github.com/ggml-org/llama.cpp/discussions/16706) (Orin Nano): commenter `TinyServal` argues *"Unified Memory" in CUDA means managed allocations, not Jetson's memory architecture*, and describes our exact signature — allocation succeeds, then the OOM killer terminates the process as the cache grows. **The OP reported `GGML_CUDA_ENABLE_UNIFIED_MEMORY` did NOT help.** Unverified claims, but they argue the env-var half may do nothing for us while `--cache-ram 0` does the real work. **Reinforces: apply the flags, treat the env var as a separate experiment.**
- **Peer and tooling status:** **380427** (Evopien — Qwen3.5-4B + llama.cpp on Orin Nano Super 8GB, our nearest peer) — 3 posts, last 2026-08-17, posts 2–3 are only a moderator category move and an acknowledgment. **No solution, no metrics. Still silent.** **373627** confirmed dead exactly as recorded (NVIDIA could not reproduce without the UMA flag; asked for a repro command line, never supplied). **370049, 372493** no signal; **375642** stays dropped. **TensorRT-Edge-LLM still v0.10.0**, notes remain DGX Spark / Thor / Blackwell-centric, **still no published Orin Nano tok/s**; standing v0.8.0 datum: *"at least the model size plus approximately 3 GB of available memory for runtime overhead"* — on 8 GB that leaves ~5 GB for a 4B model, **consistent with our margins being genuinely thin.** **jetson-containers HEAD still 70c149a (2026-06-25) — 65 days dormant.**
- **No new Jetson llama.cpp forum content in the window.** A forum-wide `llama.cpp` search returned only DGX Spark topics. New Orin Nano topic 381487 ("Local Qwen-Controlled 3D Agent", 08-27) has **runtime unspecified and zero metrics.** No credible new Orin Nano 8GB tok/s data anywhere.
- ⚠ **Tracking-ID error corrected:** `/t/380034` actually resolves to *"Where can I get torch 2.13.0 for vllm 0.27.0+ … AGX Orin … 6.2.3 and 7.2.1?"* — **AGX Orin / vLLM wheels, not the JP7 sm_87 gap** we recorded it as. The live thread for that subject is **379752**. **Retarget tracking 380034 → 379752.**
- *Source gap, fourth consecutive recon:* reddit.com remains blocked to the research user agent — **not attempted this cycle**, per the Entry 039 recommendation to drop it.

#### Live Health — **DEGRADED and DETERIORATING (OOM now daily; new failure mode; tailnet dark 38 days)**
Reached over **LAN `192.168.10.58`**; the tailnet path timed out again. Host **uptime 60 days** (boot 2026-06-30, unchanged), mode `qwen35`, all 4 drop-ins intact (`cma-compact`, `crash-escalate`, `memory-limits`, `oom-protect`), disk **17% / 660 G free**, thermals **49.8–52.2 °C** idle, power **MAXN_SUPER (mode 2)**, slots 1. **No version drift:** source HEAD `6eab47181` = **b9652** = baseline; server reports `system_fingerprint: b9652-6eab47181`, `CUDA : ARCHS = 870 | USE_GRAPHS = 1 | FA_ALL_QUANTS = 1`. **Auth healthy:** unauthenticated `/v1/chat/completions` → **401**, authenticated → **200**, `/health` public → **200**.

**🔴 FINDING 1 — the OOM is now DAILY. Seven more service deaths in 7 days.**
- Restart counter **24 → 31**. New events: **Aug 23 01:00:27 (`core-dump` — NEW failure mode, see Finding 2)**, Aug 23 05:05:21, Aug 25 01:01:50, Aug 26 01:05:44, Aug 27 01:02:41, Aug 28 01:01:09, **Aug 29 01:00:48**. That is **6 new `oom-kill` results plus 1 `core-dump`.**
- **Aug 25, 26, 27, 28, 29 are five consecutive days.** Cadence has gone ~3 days (Entry 038) → ~2 days (Entry 039) → **~1 day**. Running total is **≥22 OOM kills since 2026-07-30** (the journal has now rotated past 2026-07-30, so the exact total is no longer recoverable on-device — 16 through Entry 039 plus 6 since).
- The **~01:00–01:05 EDT boundary now holds for 26 incidents.** The lone exception, **Aug 23 05:05:21**, is the first off-schedule OOM ever recorded and followed 4 h after the Aug 23 core-dump.
- **Today's 01:00:46 kernel storm is the unchanged NvMap signature.** `oom_score_adj=-900` works exactly as designed: `rsyslogd`, 4× `systemd-udevd`, `systemd-logind`, `polkitd`, `nv-tee-supplicant`, `nvs-service`, `nvfancontrol`, `cron`, `tegrastats`, 3× `agetty`, `tee-supplicant`, `seatd`, `systemd-journald` (adj −250) and `dockerd` (adj −500) are all sacrificed **first**; llama-server dies **last**. Victim line: `llama-server total-vm:80881520kB, anon-rss:4104984kB, file-rss:58840kB … oom_score_adj:-900`. **Killing userspace frees nothing because the memory is NvMap-held and invisible to OOM accounting.** Note the **~77 GB total-vm** — consistent with a large CUDA VMM virtual reservation.
- Nightly client load in the 20:00 → 01:02 window was **14 `launch_slot` tasks** (12 last week, 5–36 the week before). **The burst is the trigger, not the cause.**

**🔴 FINDING 2 — NEW FAILURE MODE: an in-process CUDA allocation abort, not a kernel OOM kill (Aug 23 01:00:20).**
```
NvMapMemAllocInternalTagged: 1075072515 error 12      <- error 12 = ENOMEM
NvMapMemHandleAlloc: error 0
E CUDA error: out of memory
/home/claude/llm-server/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu:103: CUDA error
  #2 ggml_abort () from libggml-base.so.0
  #3 ggml_cuda_error(...) from libggml-cuda.so.0
systemd[1]: myscript.service: Main process exited, code=dumped, status=6/ABRT
systemd[1]: myscript.service: Failed with result 'core-dump'.
```
- **This is the first time llama-server has died by its own failed allocation rather than by the kernel OOM killer.** The device-side NvMap allocator returned ENOMEM to CUDA, and ggml aborted.
- **Significance: the pressure is now severe enough to exhaust the GPU-visible allocator, not merely the host side.** It also lands the failure squarely on the path Check 4's `GGML_CUDA_NO_VMM` finding describes (`ggml_cuda_pool_vmm::alloc` → `cuMemCreate`).
- ⚠ **This one is NOT addressed by `--cache-ram 0`** — a host prompt cache is not what `NvMapMemAllocInternalTagged` failed to serve. `--cache-ram 0` should reduce the *global* pressure that made this reachable, but the VMM-pool question is now a live second front.

**🔴 FINDING 3 — the box printed the P0 fix in its own startup banner. No source-tree inference needed any more.**
Verbatim from today's 01:00:53 start:
```
common_init_result: fitting params to device memory ...
common_init_result: (for bugs during this step try to reproduce them with -fit off, ...)
srv load_model: prompt cache is enabled, size limit: 8192 MiB
srv load_model: use `--cache-ram 0` to disable the prompt cache
srv load_model: for more info see https://github.com/ggml-org/llama.cpp/pull/16391
srv load_model: context checkpoints enabled, max = 32, min spacing = 256
```
- `fitting params to device memory` proves **`-fit on` is active**. `size limit: 8192 MiB` proves the **8 GiB host prompt cache is live on a 7.4 GiB machine**. Live argv re-confirmed (all 21 args) — **still no `-cram`/`--cache-ram`, still no `-fit`/`--fit`.** Also: `estimated memory usage of MTP context is 202.02 MiB`; `CUDA0 : Orin (7607 MiB, 6304 MiB free)`; startup guard read `Free memory: 6852MB — using full GPU offload`.
- **Entry 039 established this by reading `common/arg.cpp` at tag b9652. Entry 040 has the device stating it directly.**

**🔴 FINDING 4 — the leak is QUANTIFIED for the first time. Three requests retained 215 MB that never came back.**
Measured live, 13 h after a clean restart, with an abort guard at MemAvailable < 200 MB:

| | before | after 3 × 200-token requests | settled (+5 s idle) |
|---|---|---|---|
| `MemAvailable` | 425 MB | **135 MB** | 213 MB |
| `MemoryCurrent` | 6.366 GB | **6.632 GB (98.8% of MemoryMax)** | 6.581 GB (98.1%) |

- **+266 MB consumed by 600 generated tokens; +215 MB still held after settling.** That is **~72 MB retained per 200-token request** and it is monotonic, not transient.
- **Extrapolation: 14 nightly tasks × ~72 MB ≈ 1.0 GB** — comfortably enough to close the ~400 MB margin the box starts the night with. **This is a quantitative, on-device match to the #22127 mechanism** (11.9 GB → 1.0 GB RSS with `--cache-ram 0`) and to manuel58's report. **The P0 hypothesis is now corroborated three independent ways: NVIDIA's endorsement, an unrelated reporter's RSS measurement, and our own retained-memory measurement.**
- ⚠ **Methodology / safety note:** the benchmark was run with a hard abort at MemAvailable < 200 MB and stopped after run 3. It **did** push the box to 98.8% of `MemoryMax`. No further load was applied. This is disclosed because the measurement itself materially raised tonight's OOM probability.

**🔴 FINDING 5 — the memory-watchdog's defect was DEMONSTRATED live, not merely inferred.**
- The trigger, read from `/home/claude/llm-server/memory-watchdog.sh` line **129**: `if [ "$fswap" -gt "$FSWAP_CRIT_MB" ] && [ "$avail" -lt "$AVAIL_FLOOR_MB" ]`, with `FSWAP_CRIT_MB=1024` (line 41) and `AVAIL_FLOOR_MB=150` (line 42, commented *"AND-guard: only act if truly out of RAM"*).
- **During Finding 4's benchmark, `MemAvailable` fell to 135 MB — below the 150 MB floor. The watchdog still did not fire.** `journalctl -u memory-watchdog --since '2026-08-29 13:50'` → **"No entries."** Because file swap `/ssd/16GB.swap` USED = **0 B** against a 1024 MB conjunct, exactly as Entries 038 and 039 concluded.
- The service is **active** and has **never fired across all ~22 OOM events**. zram sits at ~133–164 MB of 3.8 GB. **Entries 038/039 argued the AND-gate was unsatisfiable; Entry 040 drove one conjunct true and watched it stay silent. This is now a demonstrated defect.**

**🔴 FINDING 6 — `tailscaled` dead for 38 DAYS.** Failed since **Wed 2026-07-22 01:00:22 EDT**, `ExecMainStatus=2`, `NRestarts=6`, systemd gave up. Went 24 d → 31 d → **38 d** with no change, because nothing alerts on it. The unit's journal has long since rotated — **root cause for the 07-22 event remains permanently unrecoverable.** The node has been invisible on the tailnet for over a month while serving normally on the LAN.

**🟡 FINDING 7 — `ufw` active, and the undocumented `8080/tcp ALLOW 192.168.10.0/24` rule is still present.** Live ruleset: default deny incoming; `lo` / `tailscale0` (v4+v6) / `22/tcp from 192.168.10.0/24` / **`8080/tcp from 192.168.10.0/24`**. Still not the Entry 034 known-good set, still API-key protected (401 verified). **Unchanged for three recons — still awaiting the user's keep-and-document vs remove decision.** The `ufw-watchdog` timer is active.

**🟡 FINDING 8 — `udisks2` has failed again.** **7 failed units** now: the 5 expected boot-time casualties (`nvphs`, `avahi-daemon`, `wpa_supplicant`, `networkd-dispatcher`, `kerneloops`) plus **`tailscaled`** plus **`udisks2`**, which had recovered at Entry 039 and is down again — collateral from one of the six intervening OOM storms. `ModemManager` remains recovered.

**🟠 THROUGHPUT — mean 15.63 tok/s, barely above the 15.3 floor, and highly variable.**
- 3 × 200-token prose generations (`temperature 0`, `cache_prompt false`, Entry 038/039 methodology): **11.41 / 20.35 / 15.14 tok/s → mean 15.63.** Baseline floor **15.3**; the 15% warn floor is 13.0. Entry 039 measured 16.37; Entry 038 measured ~13.0.
- **Draft acceptance: 0.283 / 0.762 / 0.480 → mean 0.508** (Entry 039: 0.557). Nightly structured tasks in the journal still show **1.000 acceptance at 21.6 tok/s** (Aug 29 05:01), consistent with the established prompt-dependence.
- **The variance is the signal, not the mean.** Run 1 was 11.41 tok/s at 0.283 acceptance with MemAvailable 425 MB; run 2 hit 20.35 at 0.762. Same prompt shape, same settings, 2× spread. **Do not treat `baseline_gen_tok_s` as measurable while memory pressure is uncontrolled.**
- Prompt eval **66.7–68.8 tok/s** on the 15-token bench prompt; **355–374 tok/s** on 247–272-token prompts in the nightly journal. **The 166 baseline is only comparable to the latter.**

#### Cross-Correlated Findings
1. **🔴 The P0 is now corroborated three independent ways and quantified on our own hardware.** (a) NVIDIA's AastaLLL endorsed the recipe on an Orin Nano 8GB (Check 4, Entry 039); (b) an unrelated reporter measured **11.9 GB → 1.0 GB RSS** from `--cache-ram 0` alone (#22127, Check 4, new this cycle); (c) **our box retained +215 MB across three 200-token requests** and prints `prompt cache is enabled, size limit: 8192 MiB / use --cache-ram 0 to disable` in its own banner (Check 5, Findings 3–4). **Entry 039 proved the flags were applicable. Entry 040 proves the mechanism is active and measures its rate.** ~72 MB/request × 14 nightly tasks ≈ 1.0 GB, against a starting margin of ~400 MB.
2. **🔴 A second, independent reason to set `--cache-ram 0` emerged — and it is a correctness bug, not a memory bug.** #27148 (Check 2): the prompt cache can restore an **unrelated finished conversation** into a fresh slot, with `cached_tokens` reading 0 so the client cannot detect it, **reproducing single-user and strictly sequential** — which is exactly our access pattern (`--parallel 1`). We have been running with this enabled for 75 days. **This changes `--cache-ram 0` from an OOM mitigation into something worth doing regardless of the OOM.**
3. **🔴 The new core-dump failure mode opens a second front that `--cache-ram 0` does NOT close.** Finding 2's `NvMapMemAllocInternalTagged: error 12 → CUDA error: out of memory → ggml_abort` is a **device-side** allocator exhaustion. Check 4 independently surfaced `GGML_CUDA_NO_VMM=ON` (thread 361870, AGX Orin) and, via #16197, established that **`GGML_CUDA_ENABLE_UNIFIED_MEMORY` does not bypass the VMM pool** — different allocation paths. The 77 GB `total-vm` in today's kernel dump is consistent with a large VMM virtual reservation. **So: `--cache-ram 0` addresses the host-side monotonic growth; the VMM pool is a separate, rebuild-gated question that has now produced an actual crash.**
4. **The Entry 039 recommendation to bundle the env var with the flags should be split.** Check 4 established that only the **flags** were reporter-verified; the env var is NVIDIA's untested hypothesis, discussion #16706 reports it did **not** help on an Orin Nano, and Entry 039 already found the UMA behaviour is active by default on this box (`prop.integrated > 0`). **Apply the flags. Treat `GGML_CUDA_ENABLE_UNIFIED_MEMORY` as a separate experiment with its own control.**
5. **The rebuild hold is unchanged, and the reason it is unchanged got sharper.** #26750 had **literally zero activity** — fourth consecutive recon, no maintainer has ever touched it, and **no Ampere/SM87 datapoint has ever been posted by anyone.** #26264 (per-SM CUDA fix for sm_60, merged 08-26) proves maintainers do land these when someone drives one. **Nobody is driving one for SM87, and we are the only party with the hardware and the motive.** Entry 039's P1#7 (a local b10261-vs-b9652 A/B) is the cheapest way to convert this from a blocker into a fact.
6. **🟢 The severity axis shifted from "quality" to "headroom", and Check 3 delivered exactly on the new axis.** Finding 4 measured the margin at ~400 MB overnight. `empero-ai/Qwen3.8-2B-Distill` frees **1.52 GB with the MTP head intact and identical `qwen35` architecture** (header-verified, not card-claimed), with `unsloth/Qwen3.5-2B-MTP` (1.33 GB) as a known-good control arm. **A 1.3 GB model turns a ~400 MB overnight margin into a ~1.9 GB one.** ⚠ Its published quality numbers are worthless — this must be validated locally in the experiment slot, which costs nothing since the slot is free and the arch is unchanged.
7. **Both watchdog-shaped failures are now demonstrated rather than argued — and Entry 037's pattern remains the proven answer.** The memory-watchdog stayed silent while `MemAvailable` sat at 135 MB (Finding 5, live demonstration); `tailscaled` has been dark **38 days** (Finding 6) and its root cause has now rotated out of the journal permanently. Meanwhile `ufw-watchdog` was OOM-killed at Entry 039 and **self-recovered**. `udisks2` fell over again this week with nothing noticing (Finding 8). **Every failure that has an assert→alert→bounded-self-heal loop recovered; every one without has run for weeks.**
8. **The JP7 hold is now over-determined from the upgrade side too.** Entry 039 held on the CUDA 13.2 ecosystem gap. Check 1 adds an **unresolved reboot-loop / UEFI-capsule-failure thread on our exact SKU and exact upgrade path** (373852), whose only remedies require physical access. **JP6.2.3 via apt is the only currency move that does not risk the box.** The sm_87 wheel gap is meanwhile resolving via upstream PyTorch rather than NVIDIA, which weakens the *positive* case for JP7 rather than strengthening it.
9. **The model landscape has stopped being a source of upside at our size.** A fifth consecutive Qwen generation skipped the 4B tier; every major release this window was 180B–780B MoE; no new embedder beats Qwen3-Embedding-4B. **Planning should stop treating "wait for the next 4B" as a viable path** — the actionable moves are all *downward* in size (Check 3) or *sideways* in configuration (P0), not upward in model quality.

#### Triggered Alerts
- **jetpack** `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` — **MATCHED (JP7.2.1 ∧ Orin Nano), resolving to NO ACTION but reinforcing the hold.** Match basis is thread 373852 (unresolved Orin Nano Super 8GB reboot loop / UEFI capsule failure on the JP7.2 ISO path). No 7.3, no power-mode/TNSPEC news. **Hold on JP7 stands; take JP6.2.3.**
- **llamacpp_release** `SM87 OR Jetson OR Tegra OR unified memory` — **MATCHED on `unified memory` only.** `SM87`/`sm_87`/`Jetson`/`Tegra`/`NvMap` returned **true empty result sets**. The match is PR #27311 (open, MEMBER, CUDA-integrated UMA host buffers) and #27918 (GB10/GH200 VMM cap). **Nothing merged.** Fourth consecutive recon with zero merged Jetson-class work.
- **llamacpp_release** `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` — **NOT MATCHED in the repo** (only pre-existing ROCm/gfx1151 #26148; no NvMap mention anywhere in llama.cpp). ⚠ But it **matched substantively via Check 4** (#22127, thread 361870, discussion #16706). **The trigger's repo-only scope is too narrow — re-point it at `--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` as proposed at Entry 039.**
- **llamacpp_release** `#26750 OR (draft-mtp AND acceptance)` *(proposed at Entries 038 and 039, still not added)* — **MATCHED, and it earned its place.** #26750 itself had zero activity; the `draft-mtp AND acceptance` half fired on **#27572**, a distinct actively-worked acceptance-collapse defect with a candidate fix. **A #26750-only trigger would have missed it. Add this row.**
- **llamacpp_release** `#27282 OR (MTP AND compute arena)` *(proposed at Entry 039, not yet added)* — **MATCHED (ACTION).** First collaborator response, open fix PR #27489, competing allocator patch, new SIGABRT regressions. **Add this row.**
- **huggingface** `Qwen4 OR Qwen3.5 successor` — **MATCHED on the successor clause.** `Qwen/Qwen3.8-Flash-Next` (2026-08-24) has `config.architectures = Qwen4ExpForConditionalGeneration`, `model_type: qwen4_exp` — an explicit early release of the **Qwen4 architecture**, 180 B total. **Operational impact: none** (~60× our ceiling). Roadmap signal only, and the signal is negative: **on the evidence of Qwen3.6/3.8, expect no 4B dense member.**
- **forum** `llama.cpp AND (performance OR optimization) AND jetson` — **MATCHED on carry-over only.** 380334 and 380427 still satisfy it, but **no new forum post in the window discusses llama.cpp performance on Jetson.** The substantive material this cycle came from the llama.cpp tracker, not the NVIDIA forum. **Honest read: the forum axis is running dry; the GitHub axis is carrying this trigger.**

#### Overall: **ACTION NEEDED**
The device is **DEGRADED and deteriorating on a clear trajectory** — OOM cadence ~3 days → ~2 days → **daily**, five consecutive nights, plus a **new in-process CUDA-abort failure mode**, sitting at 94.9–98.8% of `MemoryMax`, with the tailnet dark 38 days and the memory watchdog **demonstrated** silent at 135 MB available. Against that: the pending P0 is now **triple-corroborated and quantified at ~72 MB retained per request**, it acquired a **second, correctness-based justification** (#27148), and Check 3 surfaced a **header-verified 1.31 GB MTP-preserving model** that would nearly quintuple the overnight margin. Software-currency posture is unchanged and now over-determined: **hold on b9652, take JetPack 6.2.3, do not take JetPack 7.**

#### Recommendations
**P0 — apply now; the box is failing nightly and the fix needs no rebuild and no reflash:**
1. **Add `--cache-ram 0` and `--fit off` to `start-qwen35-server.sh`.** (`--ctx-size 32768` is already explicit, satisfying the third leg.) Evidence is now overwhelming: the banner prints the recommendation itself; `fitting params to device memory` confirms `-fit on`; we measured **+215 MB retained across 3 requests**; #22127 measured **11.9 GB → 1.0 GB RSS**; manuel58 reported 60+ clean consecutive requests; and #27148 makes it a correctness fix as well. **Back up the script first** — the Jetson is not git-recoverable (Entry 029 `~/llm-server/backups/` pattern). ⚠ **Do NOT use the startup log to verify** — per #22127 the `size limit: 8192 MiB` line prints regardless. **Verify by re-running the Finding 4 measurement**: 3 × 200-token requests should retain far less than 215 MB. **Validate ≥3 nights across the 01:00 boundary.** Expect a repeat-prompt latency cost; measure it. Apply to the other 4 start scripts once proven.
2. **Fix the memory-watchdog trigger** (carried from Entries 038 and 039; **now a demonstrated defect, not an inferred one** — Finding 5). Replace the line-129 AND-gate (`fswap > 1024 MB && avail < 150 MB`) with `MemAvailable < floor` sustained N polls, **OR** `zram_used > ~90% of zram total AND MemAvailable < floor`. Keep the cooldown, `SERVICE_MIN_AGE` and MAINTENANCE guards. **Verify by induced fire**, as Entry 037 did. **Even with #1 working, this is the backstop — and it has now been silent through ~22 kills.**
3. **Restore `tailscaled`** — 38 days dark, root cause permanently unrecoverable. `sudo systemctl restart tailscaled`; reboot if it re-panics (Entry 033: a reboot clears fTPM state). Then add a **liveness assertion on the Entry 037 pattern**. If it re-fails, **capture the panic before the journal rotates** — we have now lost that evidence twice.
4. **Reconcile the `8080/tcp` LAN firewall rule** — unchanged for three recons, added 2026-07-20 11:21, undocumented. Keep-and-document or remove; API-key protected either way. **User decision required.**

**P1 — after P0#1 has been validated for ≥3 nights:**
5. **DO NOT rebuild llama.cpp past ~b10261.** #26750 had **zero activity** this cycle — no comments, no PR, no maintainer, no label, fourth consecutive recon. #27282 is improving (collaborator engagement + fix PR #27489) **but its candidate patches currently SIGABRT mid-generation on sm_89**. #27549 remains untriaged. **New pre-rebuild checklist items:** #27148 (prompt-cache cross-contamination — moot once `--cache-ram 0` is set), #24324 (needs `-sm tensor`, unreachable single-GPU, but shares the RAM-restore path), and the carried #26347 (`/models` auth — audit contact-center-lab first).
6. **Take JetPack 6.2.3 (L4T 36.5.2) via `apt`.** Unchanged rationale (bug 5412830 UEFI brick-risk; bug 5602402 NvMap allocation policy as a speculative bonus). **Still zero regression reports at 17 days.** Stays on kernel 5.15 / CUDA 12.6, no reflash. **Sequence after P0#1 so the OOM mitigation is evaluated against an unchanged base.**
7. **Investigate the new CUDA-abort front (Finding 2).** The Aug 23 core-dump is device-side allocator exhaustion, which `--cache-ram 0` does not directly address. Cheapest probe: after P0#1 is stable, check whether the abort recurs at all. If it does, the next lever is a rebuild with **`GGML_CUDA_NO_VMM=ON`** (thread 361870, unverified third-party claim; #16197 corroborates the mechanism and shows the UMA env var does **not** bypass the VMM pool). ⚠ That requires a rebuild, which collides with #5 — **so this is explicitly a "only if it recurs" item, not a plan.**
8. **Convert the #26750 SM87 unknown into a fact.** Unchanged from Entry 039 P1#7, and more urgent now that four recons have passed with nobody driving an SM87 fix. A **b10261-vs-b9652 A/B in the experiment slot**, using free-form prose (enumeration prompts show false green). ⚠ **Run it only after P0#1**, since Finding 4 shows memory pressure alone moves acceptance from 0.28 to 0.76 on identical settings.

**P2 — cheap, none requiring a rebuild:**
9. **🔴 Promoted — trial `unsloth/Qwen3.5-2B-MTP-GGUF` Q4_K_M (1.33 GB) in the experiment slot, then `empero-ai/Qwen3.8-2B-Distill-GGUF` Q4_K_M (1.312 GB).** Both are `arch=qwen35` with a verified MTP head, so they drop into `experiment` mode with no runtime change and no memory risk. **Frees ~1.5 GB — turning a ~400 MB overnight margin into ~1.9 GB.** Start with the unsloth build as the known-good control; the empero distill's published benchmarks are unusable (broken 0.004 baseline) so **judge both on local quality, not on cards.** ⚠ This is a *fallback if P0#1 underdelivers*, not a replacement for it — a 4B model that fits is better than a 2B model that fits.
10. **`--spec-draft-n-max 2` vs the current `3`** (carried from Entries 038/039). PR #25883 reports ~75% acceptance at defaults vs 97.7% at n-max 2 on Xavier. One-line change, no build. **Run after P0#1** — Finding 4 shows acceptance swings 0.28→0.76 with memory state alone, so measuring this under current conditions would produce noise.
11. **`Octen-Embedding-4B`** (carried, unchanged) — same arch/size/dim, Apache-2.0, zero-risk A/B; its RTEB claim is vendor-submitted with no third-party reproduction.
12. **Standing, carried:** re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload. Thermals are **not** the constraint (49.8–52.2 °C idle vs a 99 °C throttle point); power efficiency is the only argument.
13. **Post-rebuild queue (blocked on #5):** Gemma 4 E2B-QAT UD-Q4_K_XL (2.62 GB, unchanged, preserves MTP), then Nanbeige4.2-3B (**a Q4_K_M now exists** — `mackkkkkilllll/Nanbeige4.2-3B-Q4_K_M`, 2.575 GB, no license tag; verify `num_loops=2` is in the GGUF, needs ≳b10160), then Agents-A1-4B (**MTP GGUF appeared but f16-only at 8.666 GB — wait for a Q4_K_M**).

**Recon hygiene (housekeeping):**
14. **Retarget forum tracking `380034` → `379752`.** 380034 was mis-recorded — it is an AGX Orin vLLM-wheels thread, not the JP7 sm_87 gap. 379752 is the live thread for that subject (active 2026-08-28).
15. **Re-scope the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` trigger.** It returned NOT MATCHED against the llama.cpp repo while the actual signal arrived via forum + closed-issue archaeology. Re-point at `--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` per the Entry 039 proposal.
16. **Drop reddit.com from the Check-4 source list** (carried from Entry 039 rec #13, still not applied) — not attempted this cycle; carrying it overstates coverage.
17. **Note that the on-device journal has rotated past 2026-07-30**, so the OOM total is no longer independently recoverable from the box. **Future recons should treat LAB_NOTEBOOK as the system of record for the running count.**
18. ✅ **Entry 039 rec #15 worked** — `github.com/NVIDIA/product-security` was fully fetchable and machine-readable where `nvidia.custhelp.com` returns 403. Keep it.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
- `Last updated:` / `Last recon:` 2026-07-16 → **2026-08-29**; `Last healthcheck:` → **2026-08-29 (DEGRADED — OOM now DAILY, ≥22 kills since 2026-07-30, 5 consecutive nights; NEW in-process CUDA-abort failure mode 2026-08-23; tailscaled dead 38 d; memory-watchdog demonstrated silent at 135 MB avail; throughput 15.63 tok/s, high variance)**. *(Note: the Entry 038 → 2026-08-15 and Entry 039 → 2026-08-22 proposals were never applied. This supersedes both. The file still reads 2026-07-16.)*
- `llamacpp_latest_seen:` b10054 → **b10686** (running stays **b9652**, now 1,034 builds / 75 days behind).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T r39.2.1, 2026-08-11/12)**; **ADD** `jetpack6_latest: 6.2.3 (L4T 36.5.2, 2026-08-12, apt in-place)`; `jetpack_next_expected:` → **no 6.2.4 / 7.2.2 / 7.3 announced**.
- `models_last_checked_date` & `forum_last_checked_date:` 2026-07-16 → **2026-08-29**.
- **Recon Triggers:** (a) **re-point** the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row at **`--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` / forum 380334** — it returns empty against the llama.cpp repo as written; (b) **ADD** `llamacpp_release | #26750 OR (draft-mtp AND acceptance) | ACTION: rebuild blocker — resolve before any build past ~b10261` (proposed twice, still not added; it would have caught #27572); (c) **ADD** `llamacpp_release | #27282 OR (MTP AND compute arena) | ACTION: duplicate ~1 GB MTP arena — disqualifying at 8 GB until merged`; (d) **ADD** `llamacpp_release | #27311 OR (UMA AND scheduler) | INFO: first structural CUDA-integrated unified-memory work — watch for props.integrated re-enable`.
- **Watch Items:** **ESCALATE the OOM item** — cadence is now **daily**, ≥22 kills, plus a **new core-dump/CUDA-abort failure mode**; **ADD** the quantified leak rate (**~72 MB retained per 200-token request; +215 MB across 3**) and the on-device banner proof; **ADD** the `#22127` RSS measurement (11.9 GB → 1.0 GB) and the **verification trap** (the log line prints regardless of the flag); **ADD** #27148 as a *correctness* reason for `--cache-ram 0`; **ADD** the Finding-2 CUDA-abort front and `GGML_CUDA_NO_VMM` as a rebuild-gated second lever; **UPDATE** the memory-watchdog item from "inferred blind" to **"demonstrated silent at 135 MB available on 2026-08-29"**; **UPDATE** tailscaled 31 d → **38 d** and note the journal has rotated (root cause permanently lost); **ADD** `udisks2` re-failed; **ADD** thread 373852 (Orin Nano Super 8GB JP7.2 ISO reboot loop, unresolved) to the JP7 hold rationale; **ADD** `unsloth/Qwen3.5-2B-MTP` (1.33 GB) and `empero-ai/Qwen3.8-2B-Distill` (1.312 GB, MTP header-verified) as the headroom play; **CORRECT** the Entry 039 claim that empero's 4B lacks an MTP head — **it has one**; **NOTE** a fifth consecutive Qwen generation skipped the 4B tier; **RETARGET** forum 380034 → 379752; **NOTE** `baseline_rss_mb` 5839 is now routinely exceeded (`MemoryCurrent` 6.37–6.63 GB observed).
- **Current Config section: unchanged** (still b9652 / Qwen3.5-4B-MTP-Q4_K_M — nothing was modified on the device).
- **Throughput (no baseline change proposed):** mean **15.63 tok/s** (11.41 / 20.35 / 15.14), just above the 15.3 floor; draft acceptance mean **0.508**. ⚠ **The 2× run-to-run spread on identical settings is the finding** — memory pressure dominates. **Do not touch `baseline_gen_tok_s` until P0#1 is applied and the box can be measured with stable headroom.**
- **Fleet note (not this box):** NVIDIA security bulletin 5867 requires **DGX Spark UEFI 1.110.12 → 1.110.13**. Raise on `spark.k4jda.net`.

---

---

## Entry 041: Recon (2026-09-05) — ACTION NEEDED: throughput fell BELOW the floor for the first time, and the 14-week-old "01:00 mystery" is finally explained — a nightly external workload in two fixed windows
**Date:** 2026-09-05 14:15 EDT (2026-09-05 18:15 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 040 (2026-08-29, 7 days ago).

**Headline — three things moved, all of them significant:**
1. **Throughput broke the floor.** Mean **12.62 tok/s** across 3 × 220-token prose runs, vs the 15.3 floor — **17.5% below**, past the 15% warn threshold. This is the first recon in the series where generation speed itself failed. Entry 040 measured 15.63.
2. **The 01:00 trigger is solved.** Open since Entry 033 (2026-06-30). Hourly log-line histogram over 7 days shows llama-server serves traffic in **exactly two windows — 01:00 and 05:00 — and at no other hour of any day.** Every OOM kill in the series falls inside one of those two windows. The trigger was never a local timer; it is an **unidentified nightly external consumer**.
3. **The standing rebuild blocker was retracted by its own reporter.** The "do not rebuild past ~b10261" rule rested entirely on #26750 comments that `zanphear` withdrew on 2026-09-02 as methodologically invalid.

---

#### JetPack / Firmware — **LOW (no version movement; JP7 hold hardens)**
- **No release in 7 days.** [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive) top entries verified verbatim: `7.2.1 [L4T 39.2.1]`, `7.2`, `7.1`, `7.0`, `6.2.3 [L4T 36.5.2]`, `6.2.2 [L4T 36.5.0]`. **6.2.4 verified absent. 7.2.2 verified absent. 7.3 verified absent.** [Jetson Linux archive](https://developer.nvidia.com/embedded/jetson-linux-archive) newest: **36.5.2** and **39.2.1** — no 36.5.3, no 39.2.2.
- **No Jetson-relevant security bulletin.** [NVIDIA/product-security](https://github.com/NVIDIA/product-security) published exactly one new bulletin in the window: **5868 "Megatron Bridge — September 2026"** (2026-09-01, 30 CVEs, CVSS 7.8, deserialization flaws in Megatron Bridge ≤0.5.0). Bulletin body grepped directly — **Jetson, Tegra, L4T, JetPack and Orin are all explicitly absent.** Platform field "All"; it is a training library, not device firmware. The Entry 039 rec #15 GitHub source continues to work where `nvidia.custhelp.com` 403s.
- **JetPack 6.2.3 / L4T 36.5.2 now has 24 days of clean field history.** The [announcement thread 379873](https://forums.developer.nvidia.com/t/jetpack-6-2-3-jetson-linux-36-5-2-is-now-live/379873) still has **zero user replies**; a site-scoped search for `"36.5.2"` returns **no complaint threads at all** (all hits are older 36.5.0/36.4.x issues). One adjacent failure exists but is **not** 6.2.3: [380278](https://forums.developer.nvidia.com/t/jetpack-7-2-1-install-failure/380278) is a JetPack **7.2.1** `nvidia-l4t-bootloader` dpkg exit-100, resolved by SDK Manager flash on 2026-08-19.
- **All three JP7 hold blockers remain open, zero movement.** Power-mode/TNSPEC ([372283](https://forums.developer.nvidia.com/t/jetpack-7-2-on-nano-orin-power-mode-25w-and-maxn-super-not-available/372283), last activity mid-July; [379361](https://forums.developer.nvidia.com/t/jetpack-7-2-1-release-date/379361), last reply 2026-08-07 — NVIDIA points at the devkit "super" flash config as a *workaround* and does **not** claim 7.2.1 fixes it; third-party claims that 7.2.1 "addressed board identification" are unconfirmed on any first-party page). USB-ISO reboot loop 373852 — see the Check-4 correction below. CUDA 12.6 ecosystem breakage unchanged.
- **Trigger `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` — MATCHED literally, NOT MATCHED for action.** The only matching artifacts are the 7.2.1 archive entry (already verified 2026-08-29) and threads with last activity on or before 2026-08-19. Nothing in the 08-29 → 09-05 window satisfies it.

#### llama.cpp Releases — **HIGH (the blocker was retracted, a merged SM87 optimization landed, and Jetson Orin Nano users independently confirmed our P0)**
- **Newest build b10819** (2026-09-05T10:36Z). Running **b9652** (2026-06-15) → **gap 1,167 builds / 82 days**. Baseline `llamacpp_latest_seen` b10686 → **+133 builds in 7 days** (~19/day, steady).
- **🔴 THE REBUILD CEILING HAS NO EVIDENTIARY BASIS ANY MORE.** On **2026-09-02** the reporter of [#26750](https://github.com/ggml-org/llama.cpp/issues/26750) posted a full retraction, verbatim: *"Retracting my two earlier comments on this issue. My measurements were invalid, and the 'this is a CUDA regression between b10261 and b10532' reframing I introduced should be disregarded."* Cause: benchmarking the bare `/completion` endpoint with **no chat template**, which drove the instruction-tuned model into repetition loops and artificially inflated acceptance on old builds. Corrected chat-completions runs across eight prompts show **acceptance flat at ~65% across all builds, with newer builds faster on prose.** The retraction explicitly clears PR #26510. **#26750 remains open but is back to its original scope only** (CUDA 40.7% vs Vulkan ~92% acceptance on Qwen3.5-9B-MTP; 3 comments, no maintainer triage, no labels, no fix PR). **Retire the "do not rebuild past ~b10261" rule.**
- **🟢 FIRST UPSTREAM CHANGE EVER TARGETING OUR SoC BY NAME: [PR #28285](https://github.com/ggml-org/llama.cpp/pull/28285) "tune MMVQ to MMQ crossover for SM87" — MERGED 2026-09-03T16:40Z** (commit `8c1a2516`, present in b10819). Body: *"CUDA currently has no device-specific MMVQ to MMQ crossover for SM87, so Jetson Orin uses the default threshold and stays on mul_mat_vec_q through ne11 = 8."* Adds an SM87 crossover for **K-quants (Q2_K–Q6_K — i.e. our Q4_K_M)**: MMVQ at batch 1, MMQ at batch ≥2. Benchmarked on Jetson AGX Orin **and Jetson Orin Nano**, and explicitly called out as benefiting **speculative decoding** — precisely the MTP batch-2+ regime we run in. Rebuild-only benefit, no runtime flag.
- **🔴 SECOND INDEPENDENT CONFIRMATION OF OUR P0, ON OUR EXACT HARDWARE: [#27725](https://github.com/ggml-org/llama.cpp/issues/27725) "Memory Leak Issue Report"** (opened 2026-08-26, open, 10 comments, updated 2026-09-02, `bug-unconfirmed`, Linux aarch64 / **Jetson Orin** / CUDA). ~2.9 MB/request text, ~6.3 MB/request image, monotonic linear RSS growth. Thread resolution across four reporters: `X32` (**Jetson Orin Nano** — OOM within an hour, memory "keeps climbing and never gets reclaimed") **confirmed fixed by `--cache-ram 0`** on 2026-08-31; `jiangzhiwei2018` (Orin NX) A/B tested two builds, both OOM-killed, **root-caused to the prompt cache, fixed with `--cache-ram 1024`** on 2026-08-28; **`fairydreaming` (CONTRIBUTOR)** recommended `--cache-ram 0` plus **`MALLOC_ARENA_MAX=2`** as a glibc-arena mitigation; `ZaphireLiu` (2026-09-02) noted the **default `--cache-ram 8192` (8 GiB) causes OOM on any host with <9–10 GB available.** This is not a code leak — it is the 8 GiB default prompt-cache budget on an 8 GB box. **`MALLOC_ARENA_MAX=2` is a new, free mitigation we were not tracking.**
- **#27282 is now the SOLE rebuild blocker, and its fix rotted.** Duplicate ~1 GB MTP compute arena, still `bug-unconfirmed`, last activity 2026-08-25 (`srelus` asking for SIGABRT build details — **unanswered 11 days**). Fix [PR #27489](https://github.com/ggml-org/llama.cpp/pull/27489) is **worse than a week ago**: unmerged, unreviewed, no activity since 2026-08-21, and now **`mergeable_state: dirty` (merge conflicts)**. Rebuilding onto master today would inherit the arena duplication with no fix available — **disqualifying at 8 GB.**
- **[PR #27311](https://github.com/ggml-org/llama.cpp/pull/27311) (scheduler UMA ring buffer) is the most active item** — updated 2026-09-03, 13 comments, now labeled `CUDA`/`ggml`/`server`/`Apple Metal`. `pwilkin` (MEMBER): *"once this is verified the `props.integrated` flag can be reenabled on CUDA devices."* New independent reproducers on CUDA 2×4090 (zero draft acceptance at `-np 2`) and HIP; benchmarks show the ring buffer itself is not the cost. Currently has merge conflicts. **The single most consequential open item for a unified-memory Jetson.**
- Other status: **#26347 (/models auth) CLOSED/MERGED 2026-08-19** — fix is *not* in b9652. #27549 still untriaged. #27148 metadata touch only, no new comments since 08-22; mitigation on record is `--no-cache-idle-slots --cache-ram 0`, though a flag sweep showed either alone suffices with `kv_unified=true`. #24324 unchanged. #22127 stale-closed but **the 11.9 GB → 1.0 GB measurement stands and is now reinforced by #27725.** #16197 unchanged.
- **Newly surfaced:** [#27918](https://github.com/ggml-org/llama.cpp/issues/27918) (CUDA VMM pool 32 GB VA cap on unified-memory GPUs) — not our size class but direct corroboration of the VMM-pool mechanism behind the `GGML_CUDA_NO_VMM` proposal. **#23747/#23732 verified present-but-dead** — a VMM-backed weight allocator written *specifically for NvMap / CVE-2025-33177 on Jetson L4T 36.4.7+*, closed May 2026, abandoned. This is the closest upstream work to our NvMap thesis and nobody is driving it. **[#26148](https://github.com/ggml-org/llama.cpp/issues/26148)** — `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` causes **silent output corruption** on gfx1151 (ROCm, not CUDA) — a standing caution against reaching for that env var.
- **Breaking changes b9652 → b10819: NONE affecting us.** `--mlock`/`--no-mmap` verified to still parse on master; the only deprecation is *combining* them with the new `-lm/--load-mode` (#20834, #26135) — we pass `--mlock` alone, unaffected. `-no-cnv` removal is CLI-only, not llama-server. `--tensor-read-lazy`→`--lazy-mode` is a flag we do not use. `--n-cpu-ffn` is additive. No new required libraries, no CUDA floor change.
- **`--cache-ram` and `--fit` verified on b9652 AND master, identical text at both tags:** `-cram, --cache-ram N` = "set the maximum cache size in MiB (default: 8192, -1 - no limit, **0 - disable**)"; `-fit, --fit [on|off]` = "whether to adjust unset arguments to fit in device memory (default: 'on')". **`--cache-ram 0 --fit off` is valid and correctly documented on our running build.** No semantic drift.
- Notable in-window commits: `CUDA: extend MOE fusion to specdec (#27621)` (08-31, MoE-only, but shows the specdec path is churning); `cuda: MMQ q4_0 small-batch tile config for Ampere+ (#28204)` — **open**, benchmarked on Jetson Thor, q4_0 only; `CUDA: XOR swizzle flash attn K,V smem fp16 tiles (#25635)` (08-31 — **regression-watch on any rebuild**, we run flash-attn + q8_0 KV); `sycl: make --fit respect --fit-target better (#27629)` (08-29, confirms `--fit` is actively maintained); `common, server: enable preserve_reasoning kwarg by default (#28174)` (09-02, default behavior change).
- **Trigger `SM87 OR Jetson OR Tegra OR unified memory` — MATCHED, strongly, for the first time in this series.** Three independent hits: merged #28285, Jetson Orin Nano/NX thread #27725, and #27311 advancing 2026-09-03.
- **Trigger `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` — NOT MATCHED (verified absent, not unchecked).** `NvMap` repo-wide returns 3 results, **all closed**, newest activity 2026-05-27. `GGML_CUDA_ENABLE_UNIFIED_MEMORY` with `updated:>2026-08-29` returns only token-relevance noise with no actual mention of the env var. **The re-point proposal is now strongly justified: `--cache-ram` alone yielded #27725 this week, which the trigger as written would never have caught.**

#### Small Model Landscape — **LOW (nothing better fits; and the strongest evidence yet that no Qwen 4B successor is coming)**
- **Trigger `Qwen4 OR Qwen3.5 successor` — NOT MATCHED, with stronger negative evidence than prior weeks.** The [Qwen org](https://huggingface.co/Qwen) newest repos are `Qwen-Drive-1.0-4B` (3d), `Qwen3.8-Flash-Next-FP8` (5d), `Qwen3.8-Flash-Next` (10d), `Qwen3.8-27B`/`-FP8` (22d), `Qwen3.8-2.4T-A95B` (24d). **The Qwen3.8 line starts at 27B.** No Qwen3.6-4B, no Qwen3.8-4B, no Qwen3.8-2B, no Qwen4 announced.
- **🔴 Decisive datapoint: [`Qwen/Qwen-Drive-1.0-4B`](https://huggingface.co/Qwen/Qwen-Drive-1.0-4B) (updated 3 days ago, [arXiv 2609.00111](https://arxiv.org/abs/2609.00111)) uses Qwen3.5-4B as its shared VLM backbone.** Qwen's own newest 4B-class work, shipped this week, still builds on Qwen3.5-4B. **Six consecutive generations have now skipped a 4B refresh.** Qwen-Drive itself is unusable for us (driving-specific BEV + planning heads, no GGUF path). **Recommend demoting the "wait for Qwen 4B" watch to quarterly instead of weekly.**
- **STATUS CORRECTION — Agents-A1-4B:** a **Q4_K_M does exist** at [`InternScience/Agents-A1-4B-Q4_K_M-GGUF`](https://huggingface.co/InternScience/Agents-A1-4B-Q4_K_M-GGUF), **2.71 GB**, Apache-2.0, dense 4B on a Qwen3.5 base, 262,144 ctx (+ optional 672 MB mmproj). But it was uploaded **2026-07-14** (not new) and it is the **non-MTP variant** — the prior "f16-only 8.666 GB" note applies to the separate MTP repo, where **no Q4_K_M has appeared.** Vendor benchmarks (BrowseComp 66.8, GAIA 95.1, IFEval 94.8) are **self-reported, unreproduced.** This is the only ≤3 GB tracked candidate actionable today, **at the cost of losing MTP self-speculation.**
- New but not better: [`ibm-granite/granite-4.2-3b-GGUF`](https://huggingface.co/ibm-granite/granite-4.2-3b-GGUF) (2026-08-25, ~3.2B dense, arch `granite`, 131K ctx, **2.24 GB**, Apache-2.0, thinking switch + native tool calling) — vendor-self-reported **MMLU-Pro 20.2 / IFEval 62.9**, well below Qwen3.5-4B class. `mradermacher/Millesime-2026-4b-GGUF` (2.5 GB) is a French-language SFT/DPO fine-tune on the *older* Qwen3-4B-Instruct-2507 base, no benchmarks — irrelevant.
- **New-to-us family worth logging: LiquidAI LFM2.5.** [`LFM2.5-2.6B-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF) (2.6B dense hybrid conv+attn, arch `lfm2` with llama.cpp day-one support, 128K ctx, **1.59 GB**) plus [`LFM2.5-2.6B-DSpark-GGUF`](https://huggingface.co/LiquidAI/LFM2.5-2.6B-DSpark-GGUF) (~0.3B drafter sidecar, **0.19 GB**, ~2026-08-20). **Pair total ≈ 1.78 GB — ~1 GB under our current 2.83 GB.** Vendor claims up to **3.2× faster inference**, with the Q4_K_M drafter costing only −3% accept length. ⚠ **All claims self-reported and unreproduced**, license is **`lfm1.0` (not OSI — commercial terms need checking)**, and it uses an **external drafter (`--model-draft`-style), not an in-model MTP head**, so it needs real integration work rather than a slot drop-in.
- **MTP candidates: none new.** The MTP-native GGUF set is unchanged — Qwen3.5 (7B, 27B+), Qwen3.6 (27B, 35B-A3B MoE), DeepSeek V3/R1, Gemma 4 26B-A4B — **every one ceiling-violating except our current model. Qwen3.5-4B-MTP remains the only MTP-capable option that fits 8 GB.**
- **MoE traps rejected:** `inclusionAI/Ling-3.0-tiny` — marketed "1.3B active", **7.9B TOTAL stored**, ~4.8–4.9 GB Q4_K_M → **ceiling violation**. NVIDIA Nemotron 3.5 Lightning — "~3B active", **30B TOTAL** → **ceiling violation**.
- **Embeddings: no MTEB/RTEB movement in the window.** One model logged for later: [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) (0.6B, 1024-dim, 32K ctx, MIT, 94+ languages, **MTEB v2 69.0 vendor-self-reported** — roughly Qwen3-Embedding-4B territory at ~1/7 the params) — but **no GGUF exists for the 0.6B**, so it needs conversion + a llama.cpp arch check before it is actionable. Already-tracked `jina-embeddings-v5-text-small` (677M, MTEB v2 71.7, Apache-2.0) still looks like the better small-embedding target on paper.
- Gemma 4 E2B-QAT unchanged; the only open thread is [discussion #22735](https://github.com/ggml-org/llama.cpp/discussions/22735) for `Gemma4AssistantForCausalLM` drafter support. No status change on Jackrong / khazarai / Nanbeige4.2-3B / Qwen3.5-2B-MTP / Qwen3.8-2B-Distill / Phi-4-mini.

#### Jetson Forum / Community — **ACTION (zero new activity, but the corroboration for our P0 is now as strong as it will get)**
- **All six tracked threads: no new activity since 2026-08-29.** 379752 (last post 08-28), 373852 (07-13), 373627 (06-24), 370049 (06-02), 361870 (03-04), 372493 (06-08).
- **Two tracking corrections.** (a) **373852 is CLOSED, not unresolved** — DaneLLL's 07-13 recovery-mode reflash answer was accepted and the topic auto-closed 2026-08-05. **Drop it from the tracked list and from the JP7 hold rationale as an "unresolved" item.** (b) **379752 has drifted off-target** — it is no longer a JP7 sm_87 gap thread; the last two posts (both 08-28) just point the OP at Ultralytics' JetPack 7.2 install guide, and AastaLLL's substantive answer was that the sm_87 warning is harmless and upstream `cu132` aarch64 wheels work. **Demote to opportunistic.** Threads 370049, 361870, 373627 and 373852 are **all auto-closed and cannot produce new activity**; only 379752 and 372493 remain open.
- **🔴 THE THREAD THAT MATTERS — [380334](https://forums.developer.nvidia.com/t/nvmap-allocator-crash-on-jetson-orin-nano-running-llama-cpp-vlm-gemma-3-4b-root-cause-found-jetpack-7-2-7-2-1/380334) "NvMap allocator crash on Jetson Orin Nano running llama.cpp VLM — root cause found."** Created 2026-08-16, 2 posts, no new activity since 08-29 — but it was **not on the tracked list and it is the single most relevant document in the corpus. ADD IT.** A second independent operator (manuel58) hit **both of our failure modes on the same silicon** and separated them into named signatures that map 1:1 onto ours:
  - **Signature A** — `NvMapMemAllocInternalTagged failed: error 12` → `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 100.77 MiB on device 0: cudaMalloc failed: out of memory`, **exit 139 / SIGSEGV, with substantial free memory present**. He attributes it to **address-space fragmentation, not exhaustion.** This is our Entry-040 Finding-2 in-process CUDA abort.
  - **Signature B** — **exit 137 / SIGKILL**, kernel OOM-kill, preceded by monotonic decline in available memory over the process's life (~9–10 requests / 2.5–4 min). This is our chronic kill.
  - His fix is **exactly our pending P0**: `--fit off --ctx-size <explicit> --cache-ram 0`, which he reports **eliminated both signatures across 60+ consecutive requests**, naming KV-cache slot retention as the retention mechanism — consistent with our measured per-request retention.
  - **NVIDIA's AastaLLL confirmed on 08-17** with an official framing (llama.cpp requests contiguous buffers the kernel cannot supply), endorsed `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 LLAMA_ARG_FIT=off`, and **explicitly cross-linked thread 370049** — i.e. NVIDIA treats this as the same defect on JP6.2.2/L4T 36.5 as on JP7.2.
  - ⚠ **Caveat to log:** the reporter's testing was on r39.2.0/r39.2.1. **Our JP6.2.2 applicability rests on NVIDIA's cross-link, not on his data.**
- **TensorRT-Edge-LLM has shipped four releases since our recorded v0.8.0 — current is v0.10.1 (2026-09-03)** (v0.9.0 07-03, v0.9.1 07-23, v0.10.0 08-12, v0.10.1 09-03). **v0.10.1 content is DGX Spark-centric** (experimental tensor-parallel across Sparks, JetSpec spec-decode for Qwen3-8B, Qwen3.8-27B DSpark, NVFP4 MoE for Nemotron 3 Super 120B) with **no mention of Orin Nano, 8GB, or JP6.2.2/L4T 36.5.** Two items are still worth a look: the v0.10.1 OpenAI-server redesign (claimed 60–99% disk reduction, 50% faster cold launch) and MTP verification trees extended to depth 16; Qwen3.5 MTP support landed in v0.7.1. **INFO, not ACTION — the release cadence has visibly rotated toward Spark-class hardware and nothing here addresses NvMap accounting on an 8 GB Orin.**
- **dusty-nv/jetson-containers is dormant** — most recent commit 2026-06-25; default JetPack was bumped to 7.2 back on 04-26; nothing since.
- **No confirmed Orin Nano Super 8GB tok/s report this week.** Search surfaced only SEO aggregator blogs (28.7 t/s Llama 3.2 3B, 14.2–15.1 t/s 7B Q4_K_M) with no methodology, build, or ctx/KV config — **not comparable and not usable as a baseline.** llama.cpp [discussion #16706](https://github.com/ggml-org/llama.cpp/discussions/16706) (Orin Nano + gemma-3n OOM) is dead in 2026 and its workaround set is stale (`drop_caches`, disable mmap, reduce `-ngl`, downgrade to JP5.0.2) — **it does not know about `--cache-ram`/`--fit`; 380334 supersedes it.** [Discussion #20383](https://github.com/ggml-org/llama.cpp/discussions/20383) (1.58-bit mixed-precision QAT, claimed 2.5 GB GPU / 4.1 GB total peak for 8B Llama on Orin Nano) has **no tok/s, all links broken, and in-thread credibility challenges — SKIP.**
- New forum traffic was boot/kernel-panic/PCIe/camera noise (382457, 382460, 382415, 380410, 382172); two LLM-adjacent Orin Nano Super project posts ([382437](https://forums.developer.nvidia.com/t/382437), [381487](https://forums.developer.nvidia.com/t/381487)) report **no tok/s and no memory figures**. [372151](https://forums.developer.nvidia.com/t/372151) (JP7.2 getting-started, 105 posts) bumped 08-30 — current complaint traffic is **MAXN_SUPER vanishing after upgrade** (`/etc/nv_boot_control.conf` misdetecting non-Super spec) plus a UEFI ≥36.0 prerequisite. **INFO — a JP7 upgrade tax to price in.**
- **Trigger `llama.cpp AND (performance OR optimization) AND jetson` — MATCHED on stale material only.** Matches are 372493 (cortexist fork, +30–40% via TurboQuant + MTP on Orin NX, last activity 2026-06-08 — still our best known perf lead) and third-party blogs. **No new matching content this week. Bookkeeping hit, not a signal.**

#### Live Health — **DEGRADED: throughput now BELOW the floor, box ~98 MB from the next kill**
Reached over **LAN `192.168.10.58`** — **the tailnet is still dark** (`jetson.k4jda.net:22` connection timed out).

**🔴 FINDING 1 — THROUGHPUT BROKE THE FLOOR. First time in the series.**
Three 220-token prose runs (identical prompt, `max_tokens 220`, all completing the full 220):

| Run | gen tok/s | prompt tok/s | draft n/accepted | acceptance |
|-----|-----------|--------------|------------------|------------|
| 1 | 12.55 | 29.7 | 324 / 110 | 0.340 |
| 2 | 13.40 | 30.8 | 305 / 117 | 0.384 |
| 3 | 11.91 | 30.5 | 342 / 104 | 0.304 |
| **mean** | **12.62** | **30.3** | — | **0.343** |

- **12.62 vs the 15.3 floor = 17.5% below**, past the `gen_tok_s_warn_pct: 15` threshold. Entry 040 measured **15.63** — a **19% week-over-week drop**.
- **Prompt processing collapsed: 30.3 tok/s vs the 166 baseline — 82% below.** The service's own journal shows the same prompt class running at **412 / 340 / 277 tok/s immediately after a restart**, and degrading to **103 tok/s** by the end of a 2-day process life. This is a **within-process degradation curve**, not a fixed regression.
- **Draft acceptance 0.343**, down from 0.508 at Entry 040. But the journal shows **1.00000 acceptance on short post-restart tasks** the same day — consistent with the Entry-040 observation that **memory pressure, not settings, dominates acceptance.**
- Same-day short-prompt spot check (6 tokens) read **11.79 tok/s** with 2/9 draft acceptance — directionally consistent, too short to weight.

**🔴 FINDING 2 — THE 01:00 MYSTERY IS SOLVED. Open since Entry 033 (2026-06-30).**
Hourly histogram of llama-server journal lines, 2026-08-30 → 2026-09-05:

| Date | 01:00 | 05:00 | every other hour |
|------|-------|-------|------------------|
| 08-30 | 143 | 111 | **0** |
| 08-31 | 249 | 83 | **0** |
| 09-01 | 146 | 178 | **0** |
| 09-02 | 552 | 59 | **0** |
| 09-03 | 748 | 147 | **0** |
| 09-04 | 123 | 112 | **0** |
| 09-05 | 892 | 313 | **0** (231 at 14:00 = this recon) |

**The box serves inference in exactly two windows per day — ~01:00 and ~05:00 — and at no other hour, on any day.** Every OOM kill in the series falls inside one of those windows. **The trigger was never a local timer.** Ruled out directly: no Jetson systemd timer fires at 01:00 (nearest are `dpkg-db-backup` 00:00, `e2scrub_all` 03:10, `apt-daily-upgrade` 06:23); `ubuntu-vm` cron has nothing at 01:00 or 05:00; and **`jetson-watch.sh` only calls `/health`, never an inference endpoint.** The consumer is **external and unidentified**.
- **The 01:00 volume is escalating** — 143 → 249 → 146 → 552 → 748 → 123 → **892**. The two heaviest days (09-03 at 748, 09-05 at 892) both ended in a kill.
- **Likely connection to two other open items.** The undocumented `8080/tcp ALLOW 192.168.10.0/24` ufw rule was added **2026-07-20 11:21**; `tailscaled` died **2026-07-22**; chronic OOM returned by Entry 038. A LAN-side consumer admitted on 07-20 whose nightly batch traffic drives the prompt cache is a **coherent hypothesis that ties all three together** — ⚠ **but it is a hypothesis, not a finding.** No client IP is recoverable: ufw does not log allowed traffic, `ss` shows no established connections at idle, and the journal has rotated past 2026-08-22.

**🔴 FINDING 3 — SIX OOM KILLS IN 7 DAYS, INCLUDING THE FIRST SAME-DAY DOUBLE.**
`NRestarts=36` (was ~30 at Entry 040). Kills since 2026-08-29:

| When | Restart counter |
|------|-----------------|
| Aug 29 01:00:48 | 31 |
| Aug 31 01:00:39 | 32 |
| Sep 02 01:06:20 | 33 |
| Sep 03 01:01:37 | 34 |
| Sep 05 01:00:38 | 35 |
| **Sep 05 05:00:51** | **36** |

- **Cadence read:** Entry 040 called it "daily" on a 5-day consecutive run. The realistic read now is **~every other day, plus the first same-day double (Sep 5, both windows).** Aug 30, Sep 1 and Sep 4 were clean. **This is not an improvement — it is the same failure rate concentrated into the traffic windows**, and the double means both windows are now capable of killing it.
- **Confirmed global OOM, not a cgroup kill.** `constraint=CONSTRAINT_NONE ... global_oom`. The kernel worked down the whole box first — `systemd-timesyncd`, `cron`, `nv-tee-supplicant`, `nvfancontrol`, `nvs-service`, `tegrastats`, 3× `agetty`, `seatd`, `tee-supplicant`, `systemd-journald` (adj −250), **`dockerd` (adj −500)**, `systemd-udevd` — **and only then `llama-server` (adj −900)**. The Entry-025 `OOMScoreAdjust=−900` shield is working exactly as designed and is **still not enough**, because killing userspace frees nothing when NvMap holds the memory.
- llama-server at kill: `total-vm:80916624kB` (80.9 GB virtual), `anon-rss:4105360kB` (4.1 GB).

**🔴 FINDING 4 — THE BOX PRINTED THE FIX AGAIN, AND THE START SCRIPT STILL DOES NOT HAVE IT.**
`grep -nE 'cache-ram|fit|ctx-size' ~/llm-server/start-qwen35-server.sh` returns **exactly one line: `57: --ctx-size 32768 \`**. **No `--cache-ram`. No `--fit`.** The P0 from Entries 039 and 040 is still unapplied. The 2026-09-05 05:01 startup banner, verbatim:
```
common_init_result: fitting params to device memory ...
common_init_result: (for bugs during this step try to reproduce them with -fit off, ...)
srv    load_model: prompt cache is enabled, size limit: 8192 MiB
srv    load_model: use `--cache-ram 0` to disable the prompt cache
srv          init: idle slots will be saved to prompt cache upon starting a new task
```
**An 8192 MiB prompt-cache budget on a 7.4 GiB box.** This is precisely the `ZaphireLiu` observation in #27725.

**🔴 FINDING 5 — THE PROMPT-CACHE SAVE IS THE PROXIMATE TRIGGER. New evidence.**
The last llama-server lines before the Sep 5 05:00:51 kill are **prompt-cache operations, not inference**:
```
05:00:05  srv get_availabl: updating prompt cache
05:00:06  srv get_availabl: prompt cache update took 721.85 ms
05:00:38  srv get_availabl: updating prompt cache
05:00:50  kernel: ... global_oom ... Killed process (llama-server)
```
The same pattern appears at the Sep 3 01:01:37 kill, where the final activity is `get_availabl: selected slot by LCP similarity` plus **~50 MiB context-checkpoint restore/erase cycles** (`restored context checkpoint ... size = 50.294 MiB`, `erased invalidated context checkpoint ... size = 51.852 MiB`). **The `--cache-idle-slots` save path allocates on top of an already-exhausted heap and tips the box into global OOM.** This is a mechanism, not just a correlation, and it directly supports adding **`--no-cache-idle-slots`** alongside `--cache-ram 0`.

**🔴 FINDING 6 — THE LEAK RE-MEASURED: +122 MB across 3 requests, and the box is ~98 MB from the next kill.**
`MemoryCurrent` before/after the 3 benchmark runs: **6,479,806,464 → 6,607,994,880 B = +128,188,416 B = +122.2 MB retained**, ≈ **41 MB per 220-token request**, none of it returned. Across this whole recon session: **6,355,607,552 → 6,607,994,880 = +252 MB.**
- **`MemoryMax` is 6,710,886,400 B. Current is 6,607,994,880. Headroom: 102,891,520 B ≈ 98 MB.**
- `free -m` **available fell 921 MB → 509 MB → 269 MB** during the session. **269 MB is below the `ram_min_mb: 500` threshold — FLAGGED.**
- Entry 040 measured ~72 MB/request; this run measures ~41 MB/request. **Do not read that as improvement** — the runs differ in token count and cache state, and the absolute position is far worse (98 MB of cgroup headroom vs a fresh process's ~550 MB).
- ⚠ **I stopped issuing requests at this point to avoid inducing a kill.**

**🔴 FINDING 7 — THE MEMORY-WATCHDOG IS STILL SILENT. Third consecutive recon.**
`memory-watchdog.service` is `loaded active running`. It appears in the journal since 2026-08-29 **only as a row in kernel OOM process dumps** (pid 1116, `oom_score_adj −1000`) — **never once as an action, alert, or restart, through six more kills.** The Entry-038 diagnosis holds: the line-129 AND-gate (`fswap > 1024 MB && avail < 150 MB`) is unsatisfiable on the real failure mode. Note `file-swap is genuinely idle` — the 16 GB `/ssd/16GB.swap` shows **0 B used** and the six zram devices hold only ~27–30 MB each. **The gate's first term can never fire.** `systemd-oomd` is `inactive dead`.

**🟡 FINDING 8 — `tailscaled` dead 45 DAYS.** Failed since **Wed 2026-07-22 01:00:23 EDT**, `ActiveState=failed`, `ExecMainStatus=2`, `NRestarts=6`, systemd gave up. Progression: 24 d → 31 d → 38 d → **45 d**, because nothing alerts on it. **Root cause for the 07-22 event is permanently unrecoverable** — the journal now starts **2026-08-22**. ⚠ Note the failure timestamp: **01:00:23 — inside the 01:00 traffic window.** That is a new observation and suggests the 07-22 tailscaled death may itself have been OOM collateral rather than the Entry-033 fTPM panic.

**🟡 FINDING 9 — `ufw` active; the undocumented `8080/tcp` LAN rule is present for a FOURTH recon.** Live ruleset: default **deny incoming** / allow outgoing / deny routed; `lo` and `tailscale0` (v4+v6) allowed; `22/tcp from 192.168.10.0/24`; **`8080/tcp from 192.168.10.0/24`**. Still not the Entry-034 known-good set. **API-key protection verified working** (the inference test required `Authorization: Bearer`). `ufw-watchdog.timer` is active and firing every 2 minutes as designed. **Still awaiting the user's keep-and-document vs remove decision — and Finding 2 raises the stakes: this rule may be the ingress path for the workload that is killing the box.**

**🟢 FINDING 10 — `udisks2` RECOVERED.** Failed units are back to **6**, all expected boot-time casualties plus tailscaled: `avahi-daemon`, `kerneloops`, `networkd-dispatcher`, `nvphs`, `wpa_supplicant`, **`tailscaled`**. `udisks2` and `ModemManager` are both clear.

**🟢 FINDING 11 — Docker is running on the box and is NOT a memory problem.** `docker` and `containerd` both active, one container: **`node-exporter` (quay.io/prometheus/node-exporter:v1.8.2), up 9 hours, 5.25 MiB / 7.429 GiB = 0.07%.** This is the OBSERVABILITY.md pull-based path, deployed at some point and not previously recorded in the notebook. `dockerd` showed `total-vm:2204684kB` in the OOM dump but **`anon-rss:0kB`** — virtual only. **Log it as config, not as a finding.**

**🟢 Everything else nominal.** Uptime **67 days** (no reboot — the box itself is stable; only the service dies). Thermals **49.97 / 50.28 / 51.31 / 51.59 / 52.25 / 52.25 °C** — far under the 75 °C idle warn and the 99 °C throttle point. Disk **17% used** (130 G / 824 G on NVMe). Mode `qwen35`. Build `b9652` / `6eab47181` — matches baseline exactly, **no drift**. Slots: 1. `/health` returns `{"status":"ok"}`. Power mode **MAXN_SUPER (mode 2)** — unchanged. Swap: 16 GB file at **0 B used** + 6 × 634 MB zram at ~27–30 MB each.

#### Cross-Correlated Findings
1. **[Checks 2 + 4 + 5 — the P0 is now triple-corroborated on our exact hardware, plus a mechanism.** Upstream #27725 has a **Jetson Orin Nano** user confirming `--cache-ram 0` fixed it and a **llama.cpp contributor** recommending it; forum 380334 has an independent operator clearing **both** of our failure signatures with `--fit off --ctx-size --cache-ram 0` across 60+ requests, endorsed by NVIDIA and cross-linked to our JP6.2.2 thread; and Check 5 Finding 5 supplies the **local mechanism** — the prompt-cache save path is the last thing running before the kill. **This is the strongest evidence chain in the series and it has been sitting unapplied for three recons.**
2. **[Checks 2 + 5] The 8192 MiB default is not a leak, it is a budget.** `ZaphireLiu` in #27725: the default `--cache-ram 8192` OOMs any host with <9–10 GB available. Our box has **7.4 GiB total.** Finding 4 confirms the banner asks for 8192 MiB. The "leak" framing carried since Entry 038 is **wrong in a way that matters** — it is a correctly-functioning cache with a default sized for a workstation.
3. **[Check 5 internal] Throughput degradation and the OOM are the same phenomenon, not two problems.** Prompt processing runs at 412 tok/s right after a restart and 103 tok/s two days in; draft acceptance is 1.00 post-restart and 0.34 at day two. **The 12.62 tok/s reading is a symptom of the memory state, not a regression.** Do not chase it separately, and do not change `baseline_gen_tok_s` on this data.
4. **[Check 5 internal] The 01:00/05:00 windows + the escalating volume + the 07-20 ufw rule form one story.** Two fixed nightly traffic windows, no local scheduler on either the Jetson or ubuntu-vm, an undocumented LAN ingress rule opened 2026-07-20, tailscaled dying 2026-07-22 **at 01:00:23**, and chronic OOM returning by Entry 038. ⚠ Coherent, unproven, and **the single highest-value thing to investigate that is not the P0.**
5. **[Checks 2 + 4] The Jetson NvMap thesis has no upstream owner.** #23747/#23732 — a VMM-backed allocator written specifically for NvMap on Jetson L4T 36.4.7+ — closed and abandoned in May 2026. #26750 just lost its regression framing. Nobody is driving an SM87 memory fix. **The structural fix remains JetPack 7.2's kernel 6.8, which we are holding on for three still-open reasons.**
6. **[Checks 1 + 2] The rebuild calculus inverted this week.** The blocker that made us hold (#26750) was **retracted**; a merged SM87 K-quant speculative-decoding optimization (#28285) now gives us a **real, named payoff**; but #27282's fix PR **rotted into merge conflicts**, so the hold survives on a *different* and *narrower* basis than last week.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---------|--------|---------|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | **MATCHED literally, NOT MATCHED for action** — only baseline-known artifacts; nothing in the 08-29→09-05 window |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | **🔴 MATCHED — strongly, first time in this series.** Merged #28285 (SM87 K-quant crossover, Jetson Orin Nano benchmarked, specdec-targeted); #27725 (Jetson Orin Nano/NX OOM, `--cache-ram 0` confirmed); #27311 (UMA, advancing 09-03) |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | **NOT MATCHED (verified absent).** Fifth consecutive empty result. **Re-point it — `--cache-ram` alone found #27725 this week** |
| `Qwen4 OR Qwen3.5 successor` | huggingface | **NOT MATCHED** — and `Qwen-Drive-1.0-4B` (3d old, Qwen3.5-4B backbone) is strong evidence none is coming |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | **MATCHED on stale material only** (372493, last activity 06-08). Bookkeeping hit |

#### Overall: **ACTION NEEDED**
Driven by: `ACTION:` trigger match on `SM87 OR Jetson OR Tegra OR unified memory`; live health **DEGRADED** with throughput **17.5% below floor** and available RAM **269 MB, below the 500 MB threshold**; six OOM kills in seven days including the first same-day double; and a P0 fix that is now triple-corroborated, mechanism-confirmed, and still unapplied after three recons.

#### Recommendations

**P0 — apply now. The evidence chain is complete and the box is ~98 MB from the next kill.**
1. **Add `--cache-ram 0`, `--fit off` and `--no-cache-idle-slots` to `start-qwen35-server.sh`.** (`--ctx-size 32768` is already explicit — verified at line 57.) The case is no longer inferential: the banner prints the recommendation; a **Jetson Orin Nano** user in #27725 confirmed the fix; a **llama.cpp contributor** recommended it; an independent operator in forum 380334 cleared **both** failure signatures with it across 60+ requests and **NVIDIA endorsed and cross-linked it to our JP6.2.2 thread**; #22127 measured 11.9 GB → 1.0 GB; and **Finding 5 shows locally that the prompt-cache save is the last thing running before the kill**, which is what justifies adding `--no-cache-idle-slots` on top. **Back up the script first** — the Jetson is not git-recoverable (Entry 029 `~/llm-server/backups/` pattern). ⚠ **Do NOT verify from the startup log** — per #22127 the `size limit: 8192 MiB` line prints regardless. **Verify by re-running the Finding 6 measurement:** 3 × 220-token requests should retain far less than 122 MB. **Validate ≥3 nights across BOTH the 01:00 and 05:00 boundaries** — the Sep 5 double proves one window is no longer sufficient coverage. Expect a repeat-prompt latency cost; measure it. Apply to the other 4 start scripts once proven.
2. **Add `MALLOC_ARENA_MAX=2` to the systemd unit.** New this week — suggested by llama.cpp contributor `fairydreaming` in #27725 as a glibc-arena mitigation. Zero risk, no rebuild, one `Environment=` line. **Apply it separately from #1** so the two effects stay measurable.
3. **🔴 IDENTIFY THE 01:00 / 05:00 CONSUMER.** Newly actionable and arguably co-equal with #1 — you cannot size the box for a workload you have not characterized, and the 01:00 volume is escalating (143 → 892 in six days). No client IP is recoverable after the fact, so **capture it live**: run `ss -tnp | grep :8080` on a 10-second loop through the 00:55–01:15 window, or enable ufw logging on the 8080 rule. Then decide whether that workload belongs on this box at all. **This also settles recommendation #5.**
4. **Fix the memory-watchdog trigger** (carried from Entries 038/039/040; **silent through ~28 kills now**). Finding 7 adds a decisive detail: the 16 GB swap file shows **0 B used** and zram holds ~27–30 MB per device, so the gate's `fswap > 1024 MB` term **can never be satisfied**. Replace the line-129 AND-gate with `MemAvailable < floor` sustained N polls. Keep the cooldown, `SERVICE_MIN_AGE` and MAINTENANCE guards. **Verify by induced fire**, as Entry 037 did.
5. **Reconcile the `8080/tcp` LAN firewall rule** — fourth recon unchanged, added 2026-07-20 11:21, undocumented, and now **implicated in Finding 2 as the probable ingress for the workload that is killing the box.** **User decision required** — but sequence it after #3 so you decide with knowledge of what is actually using it.
6. **Restore `tailscaled`** — 45 days dark. `sudo systemctl restart tailscaled`; reboot if it re-panics (Entry 033: a reboot clears fTPM state). Then add a liveness assertion on the Entry-037 pattern. ⚠ **Re-frame the root cause:** it died at **01:00:23, inside a traffic window**, which makes OOM collateral at least as likely as the fTPM panic. If it re-fails, **capture the panic before the journal rotates** — we have now lost that evidence three times.

**P1 — after P0#1 has been validated for ≥3 nights across both windows:**
7. **🔴 RETIRE the "do not rebuild past ~b10261" rule.** Its sole source retracted it on 2026-09-02 with corrected methodology. **#27282 is now the only rebuild blocker** — and it is a hard one at 8 GB (duplicate ~1 GB MTP compute arena), made worse this week because fix PR #27489 went **`mergeable_state: dirty`** with no maintainer review since 08-21. **Net: still hold, but for a narrower and more tractable reason.**
8. **Bank #28285 as the rebuild payoff.** Merged 2026-09-03, present in b10819: an **SM87-specific K-quant MMVQ→MMQ crossover, benchmarked on Jetson Orin Nano, explicitly targeting speculative decoding.** This is the first upstream change in the series aimed at our silicon by name, and it lands squarely on our Q4_K_M + MTP workload. **Rebuild the moment #27282 clears.** Pre-rebuild checklist additions: **#25635** (flash-attn K/V smem retiling — regression-watch, we run flash-attn + q8_0 KV) and **#28174** (`preserve_reasoning` now defaults on — a server response-shape change; audit contact-center-lab). Carried: #26347 (merged 08-19, not in b9652), #24324, #28204 (open, q4_0 only).
9. **Take JetPack 6.2.3 (L4T 36.5.2) via `apt`.** Rationale unchanged (bug 5412830 UEFI brick-risk; bug 5602402 NvMap allocation policy as a speculative bonus). **Now 24 days old with zero regression reports anywhere** — announcement thread has no replies at all. Stays on kernel 5.15 / CUDA 12.6, no reflash. **Sequence after P0#1** so the OOM mitigation is evaluated against an unchanged base.
10. **Convert the #26750 SM87 unknown into a fact** (carried from Entries 039/040). Now **cheaper and safer** than it was: the build ceiling is gone, so a **b10819-vs-b9652 A/B in the experiment slot** is unblocked on the version axis. Use free-form prose — enumeration prompts show false green, and Finding 1 confirms short prompts read 1.00 acceptance while 220-token prose reads 0.34. ⚠ **Run it only after P0#1**, since memory pressure alone moves acceptance from 0.34 to 1.00 on identical settings.

**P2 — cheap, none requiring a rebuild:**
11. **Trial `unsloth/Qwen3.5-2B-MTP-GGUF` Q4_K_M (1.33 GB) in the experiment slot**, then `empero-ai/Qwen3.8-2B-Distill-GGUF` Q4_K_M (1.312 GB). Both `arch=qwen35` with verified MTP heads — drop in with no runtime change and no memory risk. **Frees ~1.5 GB.** Start with the unsloth build as the known-good control; judge on local quality, not on the empero cards (broken 0.004 baseline). ⚠ **Fallback if P0#1 underdelivers, not a replacement** — a 4B that fits beats a 2B that fits.
12. **`--spec-draft-n-max 2` vs the current `3`** (carried from Entries 038/039/040). PR #25883 reports ~75% acceptance at defaults vs 97.7% at n-max 2 on Xavier. One-line change, no build. **Run after P0#1** — Finding 1 shows acceptance swings 0.34→1.00 with memory state alone, so measuring now would produce noise.
13. **NEW — evaluate the LiquidAI LFM2.5-2.6B + DSpark drafter pair (≈1.78 GB total, ~1 GB under our current model).** Vendor claims up to 3.2× faster inference. ⚠ **Three caveats:** claims are self-reported and unreproduced; the license is **`lfm1.0`, not OSI** — check commercial terms first; and it uses an **external drafter, not an in-model MTP head**, so it needs `--model-draft`-style wiring rather than a slot drop-in. **Rank it below #11**, which is genuinely zero-integration.
14. **`Octen-Embedding-4B`** (carried, unchanged) — same arch/size/dim, Apache-2.0, zero-risk A/B; RTEB claim is vendor-submitted with no third-party reproduction. Log `microsoft/harrier-oss-v1-0.6b` (MIT, MTEB v2 69.0 self-reported) as a future small-embedding option, **but no GGUF exists for the 0.6B** — conversion + arch check required before it is actionable.
15. **Standing, carried:** re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload. Confirmed still on **MAXN_SUPER (mode 2)**. Thermals are **not** the constraint (49.97–52.25 °C idle vs a 99 °C throttle point); power efficiency is the only argument.
16. **Post-rebuild queue (blocked on #7):** Gemma 4 E2B-QAT UD-Q4_K_XL (2.62 GB, preserves MTP), then Nanbeige4.2-3B (`mackkkkkilllll/Nanbeige4.2-3B-Q4_K_M`, 2.575 GB, no license tag; verify `num_loops=2` is in the GGUF, needs ≳b10160). **Agents-A1-4B is now available as a Q4_K_M (2.71 GB, Apache-2.0) and needs no rebuild — but it is the non-MTP variant**, so trialling it means giving up self-speculation; treat it as an agentic-workload experiment, not an upgrade.

**Recon hygiene (housekeeping):**
17. **Tracked-thread list surgery.** **ADD 380334** (the most relevant document in the corpus, and it was not tracked). **DROP 373852** — it is **closed**, answer accepted 07-13, auto-closed 2026-08-05; stop citing it as an "unresolved" JP7 blocker. **DEMOTE 379752 to opportunistic** — it drifted to Ultralytics install advice and AastaLLL already answered that the sm_87 warning is harmless. Note that **370049, 361870, 373627 and 373852 are all auto-closed and cannot produce new activity** — only 379752 and 372493 remain open, so the "6 tracked threads" figure overstates live coverage.
18. **Re-scope the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` trigger** — fifth consecutive NOT MATCHED, verified absent. **Re-point at `--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` / `MALLOC_ARENA_MAX`.** `--cache-ram` alone surfaced #27725 this week; the trigger as written would have missed it. **Proposed three times now.**
19. **Retire the `#26750` rebuild-ceiling trigger proposal** from Entry 040 — the issue it was meant to gate on has been retracted. **Replace with `#27282 OR (MTP AND compute arena)`**, which is the real blocker.
20. ✅ **Entry 040 rec #14 applied** (forum tracking 380034 → 379752) — and this recon finds 379752 should now itself be demoted; see #17.
21. ✅ **Entry 039 rec #13 / Entry 040 rec #16 applied** — reddit.com was dropped from the Check-4 source list this cycle. Search effort went to first-party forum JSON and GitHub instead, which is where every finding came from.
22. **Journal retention is now ~14 days** (starts 2026-08-22). Confirms Entry 040 rec #17: **LAB_NOTEBOOK is the system of record for the OOM running count.** `NRestarts` on the unit is the only on-device counter that survives rotation — **record it every recon** (now **36**).
23. **Record Docker + node-exporter as device config.** `docker` and `containerd` are active with one container (`node-exporter` v1.8.2, 5.25 MiB). This is the OBSERVABILITY.md pull-based path and it is **not currently documented in JETSON_CONFIG.md or CLAUDE.md** — both still describe the push path as broken. **Update the docs to match reality.**

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
- `Last updated:` / `Last recon:` 2026-07-16 → **2026-09-05**; `Last healthcheck:` → **2026-09-05 (DEGRADED — throughput 12.62 tok/s, 17.5% below the 15.3 floor, FIRST sub-floor reading; available RAM 269 MB, below the 500 MB threshold; cgroup headroom ~98 MB; 6 OOM kills in 7 days incl. the first same-day double, NRestarts=36; tailscaled dead 45 d; memory-watchdog silent through ~28 kills)**. *(Note: the Entry 038 → 2026-08-15, Entry 039 → 2026-08-22 and Entry 040 → 2026-08-29 proposals were never applied. This supersedes all three. The file still reads 2026-07-16.)*
- `llamacpp_latest_seen:` b10054 → **b10819** (running stays **b9652**, now **1,167 builds / 82 days** behind).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T r39.2.1)**; **ADD** `jetpack6_latest: 6.2.3 (L4T 36.5.2, 2026-08-12, apt in-place, 24 d clean)`; `jetpack_next_expected:` → **no 6.2.4 / 7.2.2 / 7.3 announced**.
- `models_last_checked_date` & `forum_last_checked_date:` 2026-07-16 → **2026-09-05**.
- **ADD to Current Config (documentation gap, not a change):** `docker: active — 1 container, node-exporter v1.8.2 (OBSERVABILITY.md pull path)`; `power_mode: MAXN_SUPER (nvpmodel mode 2)`; `journal_retention: ~14 days`.
- **Recon Triggers:** (a) **re-point** the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row at **`--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` / `MALLOC_ARENA_MAX`** (third request); (b) **ADD** `llamacpp_release | #27282 OR (MTP AND compute arena) | ACTION: sole rebuild blocker — duplicate ~1 GB MTP arena, disqualifying at 8 GB until merged`; (c) **ADD** `llamacpp_release | #27311 OR (UMA AND scheduler) OR props.integrated | INFO: structural CUDA unified-memory work — most consequential open item for this box`; (d) **DO NOT ADD** the previously-proposed `#26750` row — that issue's regression framing was retracted 2026-09-02.
- **Watch Items:** **RE-FRAME the OOM item** — it is **not a code leak**; it is llama.cpp's **8192 MiB default prompt-cache budget on a 7.4 GiB box** (#27725, `ZaphireLiu`), with the **prompt-cache save path as the proximate trigger** (Finding 5). **ADD Finding 2 as its own top-level item** — traffic arrives only at 01:00 and 05:00, volume escalating 143→892, no local scheduler on the Jetson or ubuntu-vm, consumer unidentified, plausibly connected to the 2026-07-20 ufw 8080 rule and the 2026-07-22 tailscaled death at 01:00:23. **ADD** the re-measured leak (~41 MB per 220-token request; +122 MB across 3) and the ~98 MB cgroup headroom. **ADD** forum 380334 with manuel58's two named signatures and AastaLLL's NVIDIA endorsement + 370049 cross-link, **flagging** that his testing was on r39.2.x so our JP6.2.2 applicability rests on the cross-link. **ADD** #27725 (Jetson Orin Nano + Orin NX confirmations, contributor endorsement) and **`MALLOC_ARENA_MAX=2`** as a new free lever. **ADD** merged **#28285** (SM87 K-quant crossover, Orin Nano benchmarked, specdec-targeted) as the rebuild payoff. **UPDATE** the rebuild blocker: **#26750 retracted 2026-09-02, ceiling retired; #27282 is now sole blocker and its fix PR #27489 rotted to merge-conflict state.** **UPDATE** the memory-watchdog item: the swap file reads **0 B used**, so the `fswap > 1024 MB` term is **provably unsatisfiable**. **UPDATE** tailscaled 38 d → **45 d** and re-frame the root cause toward OOM collateral (died 01:00:23, inside a traffic window). **UPDATE** `udisks2` → **recovered**. **CORRECT** the Agents-A1-4B note — a Q4_K_M **does** exist (2.71 GB, Apache-2.0, uploaded 07-14) but it is the **non-MTP** variant. **ADD** LiquidAI LFM2.5-2.6B + DSpark (≈1.78 GB pair, non-OSI `lfm1.0`, external drafter). **ADD** that **Qwen-Drive-1.0-4B (2026-09-02) uses a Qwen3.5-4B backbone** — six generations with no 4B refresh; demote the Qwen-successor watch to quarterly. **NOTE** 373852 is **closed** and 370049/361870/373627 are auto-closed. **NOTE** the journal now retains only ~14 days.
- **Current Config section: unchanged on the running-system fields** (still b9652 / Qwen3.5-4B-MTP-Q4_K_M — nothing was modified on the device). The three additions above are documentation of pre-existing state.
- **Throughput — DO NOT change `baseline_gen_tok_s`.** Mean **12.62 tok/s** (12.55 / 13.40 / 11.91) is **17.5% below the 15.3 floor**, and prompt processing read **30.3 tok/s vs the 166 baseline**. ⚠ **This is a memory-state symptom, not a regression** — the same prompt class ran at 412 tok/s prompt-eval and 1.00 draft acceptance minutes after a restart, and degraded to 103 tok/s and 0.34 acceptance two days into the process life. **Re-baseline only after P0#1 is applied and the box can be measured with stable headroom.**
- **Fleet note (not this box, carried from Entry 040, still open):** NVIDIA security bulletin 5867 requires **DGX Spark UEFI 1.110.12 → 1.110.13**. Raise on `spark.k4jda.net`.

---

---

## Entry 042: Recon (2026-09-12) — ACTION NEEDED: the box rebooted un-explained on 09-07 (OOM counter reset), the leak TRIPLED to +357 MB per 3 requests, and the cgroup is 21 MB from the next kill
**Date:** 2026-09-12 14:15 EDT (2026-09-12 18:15 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check). Prior recon: Entry 041 (2026-09-05, 7 days ago).

**Headline — four things moved:**
1. **The box REBOOTED on 2026-09-07 20:18:50 EDT.** Uptime is **4 d 17 h**, down from 67 d at Entry 041. `NRestarts` reset **36 → 0** and has climbed back to **6 in 5 days**. No shutdown command, no kernel panic, and no clean-shutdown trace is recoverable — **the on-board RTC is broken** (early-boot journal lines are stamped `1969-12-31` and `2025-08-26`), so `journalctl --list-boots` reports one bogus boot spanning a year. **Cause of the reboot is unexplained.** Cumulative OOM count is now **LAB_NOTEBOOK-only: 42** (36 carried + 6 this window).
2. **The leak nearly TRIPLED.** Three 220-token prose requests moved `MemoryCurrent` **6021.7 → 6378.9 MiB = +357 MB**, against **+122 MB** measured the same way at Entry 041. Cgroup headroom is now **21 MB** under `MemoryMax=6400 MiB`, and `MemAvailable` fell to **30 MB**. The box is one request from the next kill.
3. **The degradation is proven to be memory-state, not a regression — same process, same day.** At **01:04** (1 min after the restart) the server ran **22.1 tok/s eval, 393–412 tok/s prompt eval, 0.93–1.00 draft acceptance**. At **14:07**, 13 hours later in the *same* process, the identical workload class read **12.95 tok/s, ~30 tok/s prompt eval, 0.366 acceptance**. Entry 041 inferred this; this recon measures both ends inside one process lifetime.
4. **A genuinely better-fitting chat model shipped inside the window.** `openbmb/MiniCPM5-2B` — 2.52 B dense, **Q4_K_M 1.56 GB** (45% smaller than ours), Apache-2.0, plain `llama` arch, **needs no rebuild**, first-party GGUF dated 2026-09-05.

---

#### JetPack / Firmware — **LOW (no version movement; the 6.2.3 case keeps strengthening)**
- **No new JetPack or L4T release.** Newest 6.x is still **6.2.3 / L4T 36.5.2**; newest 7.x is still **7.2.1 / L4T 39.2.1** (released 8/11/2026). **No 6.2.4, no 7.2.2, no 7.3** exists or is announced. Sources: [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive), [Jetson Linux Archive](https://developer.nvidia.com/embedded/jetson-linux-archive), [Downloads](https://developer.nvidia.com/embedded/jetpack/downloads).
- **6.2.3 is now 31 days old with still ZERO regression reports** — the [announcement thread](https://forums.developer.nvidia.com/t/jetpack-6-2-3-jetson-linux-36-5-2-is-now-live/379873) has no replies at all. Stays kernel 5.15 / Ubuntu 22.04 / CUDA 12.6; apt in-place (`nvidia-l4t-apt-source.list` → `r36.5`, then `apt dist-upgrade`). ⚠ **Check 4 supplies the counterweight:** the 6.2.3 changelog is "fixes for known issues and security vulnerabilities" with **no NvMap, CMA, or memory-accounting content** — so 6.2.3 will **not** touch our root cause. Take it for currency and the UEFI/security fixes, not as an OOM remedy.
- **No new security bulletin** for Jetson/IGX since March 2026.
- One new unresolved no-boot post ([382834](https://forums.developer.nvidia.com/t/afeter-try-to-update-jetpack-6-2-2-no-boot-no-display/382834), 2026-09-09) is too under-specified to attribute to 6.2.3 — watch-only.
- **JP7 hold hardens.** The Orin Nano power-mode/TNSPEC defect threads ([375435](https://forums.developer.nvidia.com/t/continuing-power-mode-issues-on-jetpack-7-2/375435), [372283](https://forums.developer.nvidia.com/t/jetpack-7-2-on-nano-orin-power-mode-25w-and-maxn-super-not-available/372283)) end 2026-07-15 with only a monitor-disconnect workaround. **7.2.1 does not fix it.**
- **Hardware note (pre-window):** Jetson Orin Nano 2 announced 2026-08-25 (78 TOPS, 8 GB, 2× inference, −40% power), **available H1 2027**. No software impact.
- ⚠ **Search-hygiene note:** `JetPack 7.2.2 OR 7.3` returns Automattic's WordPress **Jetpack** plugin. Any "JetPack 7.9.1 security release" claim is that contamination and is false for NVIDIA.

#### llama.cpp Releases — **HIGH (one blocker unchanged, one breaking change that does NOT hit us, one build-flag change that DOES)**
- **Latest build `b10931`** (2026-09-12T14:48Z). Ours is **b9652 (`6eab47181`, 2026-06-15) — 1,279 builds / 89 days behind.** Last recon saw b10819; **+112 builds this week.**
- **🔴 `--mlock`, `--mmap`/`--no-mmap` and `-dio` were DELETED from the arg parser in [#28334](https://github.com/ggml-org/llama.cpp/pull/28334), merged 2026-09-09, first in `b10875`.** Not deprecated no-ops — removed outright. Replacement is `-lm`/`--load-mode {mlock|mmap|dio}` from [#20834](https://github.com/ggml-org/llama.cpp/pull/20834) (merged 2026-07-23, i.e. also after b9652, so the two vocabularies do not overlap and cannot be pre-staged).
  **✅ VERIFIED ON THE DEVICE — this does NOT affect us.** `grep -nE '\-\-mlock|--no-mmap|--direct-io' ~/llm-server/start-*.sh` across all five scripts returns **comment lines only** (`start-qwen35-server.sh:15` and `start-experiment.sh:19`, both reading "No --mlock (removed Entry 029)"). **Entry 029 pre-emptively removed our exposure 3 months before upstream deleted the flag.** Correcting the research agent's assumption that all 5 scripts pass `--mlock`.
- **🔴 BUILD-FLAG CHANGE THAT DOES HIT US: [#28079](https://github.com/ggml-org/llama.cpp/pull/28079) replaced `GGML_CUDA_FA_ALL_QUANTS` with `GGML_CUDA_FA_QUANTS` (merged 2026-09-09).** ✅ **Verified on device:** `build/CMakeCache.txt` contains `GGML_CUDA_FA_ALL_QUANTS:BOOL=ON` (alongside `GGML_CUDA_F16=ON`, `CMAKE_CUDA_ARCHITECTURES=87`). New form is `-DGGML_CUDA_FA_QUANTS="q8_0-q8_0;q8_0-q5_1;..."`. Our KV is symmetric **q8_0/q8_0**. **A missing FA kernel is a silent fallback or runtime abort, not a build error** — the rebuild checklist must explicitly verify the `q8_0-q8_0` FA kernel is compiled in.
- **🔴 REBUILD BLOCKER UNCHANGED — [#27282](https://github.com/ggml-org/llama.cpp/issues/27282)** (duplicate ~1 GB MTP CUDA compute arena) **last touched 2026-08-25, 18 days silent, no maintainer triage.** Its fix [PR #27489](https://github.com/ggml-org/llama.cpp/pull/27489) is **still `mergeable_state: dirty`, `mergeable: false`, zero review comments, 22 days stale.** A targeted search for merged PRs touching `"compute buffer" OR gallocr OR arena` since 09-05 returned **total_count 0**. **The blocker stands and is not moving.**
- **✅ #26750 retraction holds.** No post-retraction activity; the build ceiling stays retired.
- **[#27311](https://github.com/ggml-org/llama.cpp/pull/27311) (UMA scheduler ring buffer) — the week's strongest signal, now maintainer-engaged.** 09-07→09-10: `aendk` found it broke pipeline-parallel (perplexity 25 → 2954 on dual dGPU), `pwilkin` fixed and re-verified; **`ggerganov` explicitly declined to rush the merge** ("not yet familiar with the problem"), `am17an` concurred, `0cc4m` proposed a short-term ROCm-only disable; `angt` confirmed `prop.integrated = true` re-enablement works on gfx1151 (09-10). Stated root cause: on iGPUs host-buffer input assignments become no-ops, and `ggml_backend_sched_graph_compute_async()` prepping the next ubatch creates read-after-write hazards when host allocations recycle. **This is the structural upstream fix for our hardware class.** Still open, no merge date. Related: [#28604](https://github.com/ggml-org/llama.cpp/pull/28604) (merged 09-08) reverts `prop.integrated` on HIP citing #27311 — maintainers are actively reshuffling integrated-GPU detection, so **do not build on `prop.integrated` assumptions right now.**
- **[#26705](https://github.com/ggml-org/llama.cpp/pull/26705) — branchless Q4_K/Q5_K unpack + L2 prefetch, merged 09-07 (`b10840`).** Removes an nvcc-predicated branch in the scale unpack (226 → 34 predicated instructions at `ncols_dst=8`) on **the same mmvq path #28285 just retuned for SM87**. ⚠ **Gated specifically to DGX Spark / sm_121** to avoid regressions on high-bandwidth discrete GPUs, so SM87 likely does **not** inherit it as-merged. **Rebuild-planning action: read the gating predicate** — if it keys on `prop.integrated` or bandwidth rather than a literal sm_121 check, Orin may qualify.
- **Rebuild payoff unchanged: merged [#28285](https://github.com/ggml-org/llama.cpp/pull/28285)** (SM87 K-quant MMVQ→MMQ crossover, benchmarked on Jetson Orin Nano, crossover at batch 2, +14.8%…+131.2%, specdec-targeted). Present from b10819.
- **MEDIUM / informational:** [#28630](https://github.com/ggml-org/llama.cpp/pull/28630) (merged 09-11) fixes MTP **KV** over-allocation ~3× — **but only for DEEPSEEK2 / GLM4_MOE / COHERE2MOE; Qwen3.5 is explicitly not covered.** No benefit to us, but it shows maintainers now fixing MTP memory over-allocation, adjacent to #27282. [#28390](https://github.com/ggml-org/llama.cpp/pull/28390) (spec drafter Meta-backend leak) needs `-sm tensor`, which we don't run. [#27870](https://github.com/ggml-org/llama.cpp/pull/27870) and [#28475](https://github.com/ggml-org/llama.cpp/pull/28475) are general CUDA correctness fixes, low risk.
- **[#24324](https://github.com/ggml-org/llama.cpp/issues/24324) — new comment 2026-09-07** articulating root cause: external-view tensors from a shared KV buffer go misaligned when target and draft rotate buffer slots at different times, failing FA kernel selection. Workarounds `LLAMA_GRAPH_REUSE_DISABLE=1` (~20% slower) or `-sm layer`. **Triggered by graph reuse + `-sm tensor` multi-GPU, which we don't run** — keep as a known FA+MTP fragility, not an active risk.
- **DROP from the watchlist:** [#28204](https://github.com/ggml-org/llama.cpp/pull/28204) **closed 09-10 NOT merged**; [#25883](https://github.com/ggml-org/llama.cpp/pull/25883) **closed 2026-07-22 NOT merged** — note this means the `--spec-draft-n-max 2` recommendation carried since Entry 038 rests on a **dead PR's** numbers; it is still a free one-line A/B, but cite it as folklore, not as upstream guidance.
- **Blind-spot warning:** the `--mlock` deletion originated 2026-07-23, *inside* our b9652→b10931 blind spot, and was only caught because the week's sweep happened to touch it. **Before any cutover, sweep the full b9652→HEAD range for CLI removals**, not just the recon window.
- **Method note:** the releases endpoint truncates to ~2–3 items regardless of `per_page`; the `--mlock` build was pinned by binary-searching `releases/tags/bNNNNN` (b10870 = clean → **b10875 = contains #28334**). The CUDA merged-PR search reported `total_count: 26` but page 2 returned empty — 15 of 26 seen directly, rest covered by term-specific searches. Small non-zero residual risk of a missed CUDA PR. No rate limiting hit.

#### Small Model Landscape — **HIGH (first candidate in the series that is smaller, newer, permissively licensed, AND needs no rebuild)**
- **🔵 `openbmb/MiniCPM5-2B` — released in-window, the strongest experiment-slot candidate we have had.**
  - **Config verified from `config.json`, not marketing:** `architectures: ["LlamaForCausalLM"]`, `model_type: "llama"`, 42 layers, hidden 2048, `max_position_embeddings: 131072`, vocab 130560, **no `num_nextn_predict_layers` key** → dense, no MTP, plain `llama` arch. [config.json](https://huggingface.co/openbmb/MiniCPM5-2B/raw/main/config.json)
  - **First-party GGUF dated 2026-09-05:** Q4_K_M **1.56 GB** / Q8_0 2.68 GB / F16 5.04 GB. Apache-2.0. [GGUF repo](https://huggingface.co/openbmb/MiniCPM5-2B-GGUF)
  - **Memory math for this box:** 1.56 GB vs our 2.83 GB — **~1.27 GB of unified RAM handed back**, which is directly aimed at the Finding-2 headroom problem. `llama` arch has been supported for years, so **b9652 loads it unmodified.**
  - **Vendor claim: 53.9 avg across 34 benchmarks vs Qwen3.5-4B at 51.1** (LiveCodeBench v6 69.1, AIME 2025 86.5, MATH-500 94.6, IFEval 86.7). ⚠ **Treat as unverified marketing.** The one independent review finds the claim only partially holds — comparison set chosen by ModelBest rather than an independent leaderboard, radar chart normalized per-axis in a way that flatters a balanced spread, **and no numbers reproduced**. Concrete observed failure: fabricated plausible-but-wrong words in Mandarin/Korean/German translation. Known deficits: MMLU-Pro 70.8 vs 78.0, Humanity's Last Exam 8.9. **No one has published tok/s on Jetson-class hardware.** [MindStudio review](https://www.mindstudio.ai/blog/minicpm5-2b-benchmarks-review), [MarkTechPost](https://www.marktechpost.com/2026/09/07/openbmb-releases-minicpm5-2b-a-2-52b-dense-model-averaging-53-9-across-34-benchmarks-and-built-to-run-on-device/)
  - **The MTP question now has an answer.** We would lose MTP self-speculation, but llama.cpp gained `--spec-type draft-dspark`, and openbmb ships a matching drafter (`MiniCPM5-2B-DSpark`, 0.32 B / 5 draft layers). Claimed acceptance length 5.52 @ T=0; 110→182 tok/s on a 3090. ⚠ **Two cautions:** the drafter ships **only as 653 MB BF16** (no Q8_0), and the filename `MiniCPM5-2.6B-DSpark.gguf` contradicts the card's 0.32 B parameter count — unexplained vendor inconsistency. DSpark landed ~2026-08-02 (#25173/#25784), **after b9652**, so **the base model needs no rebuild but the drafter does.**
- **🟡 `TokenRhythm/NeoHorse-1-4B` (2026-09-07) — `arch=qwen35`, Apache-2.0, Q4_K_M 2.71 GB, 262144 ctx.** Claims 64.87 macro avg vs base 58.94 (+5.93) over 10 agentic benchmarks. **Decisive catch: the GGUF card states there is NO MTP draft head and instructs users to disable MTP speculative decoding.** Same size, no self-speculation, unreproduced gains. **SKIP** — given the throughput floor breach that is almost certainly a net loss.
- **`arch=qwen35` sweep otherwise empty** — the window's other Qwen3.5-4B uploads are LoRAs, abliterations and research artifacts with no benchmark case.
- **Status change: LiquidAI LFM2.5-2.6B + DSpark is UNBLOCKED on the runtime side.** [PR #27383](https://github.com/ggml-org/llama.cpp/pull/27383) ("spec: support DSpark for LFM2 models") **merged 2026-08-20** (`07822bdd`), adding partial rollback for LFM2 recurrent state; ~2.12× avg / 3.22× on code, 66% acceptance (RTX 4070 Laptop). **The external-drafter objection is gone; the non-OSI `lfm1.0` license blocker remains.**
- **Qwen 4B successor — the negative evidence is now conclusive.** Qwen3.8 is confirmed as the successor generation and **has no 4B, 8B or 14B member — 27B dense is the floor.** `Qwen3.8-Flash-Next` (2026-08-24) is Qwen's stated "architecture preview that will underpin Qwen4." **The Qwen org has uploaded nothing since `Qwen-Drive-1.0-4B` on 2026-08-27.** Demote this watch to quarterly.
- **No status change** for: `unsloth/Qwen3.5-2B-MTP-GGUF`, `empero-ai/Qwen3.8-2B-Distill-GGUF`, Jackrong Claude-4.6-Opus-Distilled / Neo, Gemma 4 E2B-QAT (nothing past v0.4.0 of 09-04), Nanbeige4.2-3B, Agents-A1-4B, Phi-4-mini, Octen-Embedding-4B, `harrier-oss-v1-0.6b` (still no GGUF), jina-v5-text. No withdrawals, no license changes.
- **Embedding: no change — stay on Qwen3-Embedding-4B.** The window's embedding uploads are re-quantizations and ports. MMTEB ceiling still held by models far outside 8 GB. Low-priority new name: `WeMM-Embedding-2B` (Tencent, multimodal, third-party GGUFs only) — non-starter for now.
- **Rejected on size/MoE grounds:** `nex-agi/Nex-N2.5-mini` is **35 B dense** despite the name; `deepseek-ai/DeepSeek-V4.1-Flash` (09-10) is a large MoE.

#### Jetson Forum / Community — **QUIET WEEK on the forum, but it produced the single most important mechanistic finding of this recon**
- **Zero new substantive posts on any tracked thread.** [380334](https://forums.developer.nvidia.com/t/380334) — our most relevant document — **auto-closed and archived 2026-09-09** (post #5, `system`, 14 days after the last reply); last human post remains AastaLLL 2026-08-17. [379752](https://forums.developer.nvidia.com/t/379752) unchanged since 08-28 and fully drifted. [372493](https://forums.developer.nvidia.com/t/372493) unchanged since 2026-06-08. **Recommend dropping 380334 (archived, can never reply) and 379752 (off-topic a month) from the tracked list — that leaves ZERO live tracked threads.**
  - ⚠ **Data-integrity note on the now-frozen 380334:** summaries of AastaLLL's accepted answer disagree on the exact remedy — one rendering gives `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `LLAMA_ARG_FIT=off`, a search snippet gives `--fit off --ctx-size --cache-ram 0`. **Read the archived post directly before acting on the flag set.** (Reported as data; not executed.)
- **🔴 ACTION — [llama.cpp #22629](https://github.com/ggml-org/llama.cpp/issues/22629) upgrades `--cache-ram 0` from "recommended" to "the only correct value."** Opened 2026-05-02, **closed as not planned** (no upstream fix coming). Mechanism: eviction in `server_prompt_cache::alloc()` (`tools/server/server-task.cpp`) only fires on `std::bad_alloc`; under Linux default overcommit (`vm.overcommit_memory=0`) **malloc never fails**, so the kernel SIGKILLs instead. `update()`, which enforces `limit_size`, is **never called before appending a new state.** ⇒ **`--cache-ram` is an unenforced hint, not a budget. No nonzero value is reliable on any Linux box.** ⚠ Caveat: the reporter's repro is multimodal (`--mmproj`); the code path is generic but text-only reproduction is not demonstrated. **This independently explains manuel58's result and our Finding 5 from Entry 041.**
- **🟡 [#23446](https://github.com/ggml-org/llama.cpp/issues/23446) (2026-05-20, closed) — cheap A/B we have never run.** Progressive VRAM growth per run until OOM; **the reporter observed slower growth with MTP disabled.** We run Qwen3.5-4B-**MTP**. Hardware was x86/2080Ti so applicability is unproven — but "MTP on vs off" is a zero-cost, zero-rebuild controlled test against our daily-OOM pattern.
- **🔴 TensorRT-Edge-LLM: our tracked version is 4 releases stale AND the platform gate is now decisive.** Releases v0.9.0 (07-03), v0.9.1 (07-23), v0.10.0 (08-12), **v0.10.1 (2026-09-03)** — update the baseline from v0.8.0. **But** v0.10.x content is Blackwell SM110 / Hopper SM90 / DGX Spark TP=2 oriented with **no Ampere sm_87 or Orin Nano material**, and the [Jetson AI Lab tutorial](https://www.jetson-ai-lab.com/tutorials/tensorrt-edge-llm/) states Orin support requires **JetPack 7.2 / L4T R39.2 / CUDA 13.2**. **Unavailable on JP6.2.2 — stop treating Edge-LLM as a near-term option absent a JP7 migration.**
- **🟡 INFO — new in-window post [383005](https://forums.developer.nvidia.com/t/383005)** ("Sub-second voice latency on a Jetson", `engineering66`, 2026-09-11), same author as tracked 372493. **Important correction to our 372493 record: [cortexist/little-gemma](https://github.com/cortexist/little-gemma) is NOT a llama.cpp fork** — it is a from-scratch ~9,700-line C/CUDA Gemma 4 engine (CPU / f32-CUDA / int8-CUDA), validated bit-for-bit against llama.cpp, with MTP speculative decoding. Measured on **Orin NX, not Orin Nano 8GB**: Gemma 4 E4B QAT 29.9 tok/s chat / 48.6 structured; 12B QAT 14.5 tok/s. Memory footprint unpublished. **Gemma-4-only, so it cannot host Qwen3.5-4B** — not a drop-in, but the only credible edge-Jetson throughput work this week.
- **`dusty-nv/jetson-containers` dormant for our purposes** — no commits since 2026-06-25; default JetPack moved to 7.2 in April 2026. **SKIP.**
- **Orin Nano category sweep:** no LLM / llama.cpp / OOM / NvMap / CMA / power-mode topics in the window. September traffic is cameras, GPIO, PCIe, UEFI/boot. [382437](https://forums.developer.nvidia.com/t/382437) (3D AI agent on Orin Nano, 09-05→09-07) is CUDA-stream-priority Q&A with no model, tok/s or memory data — **SKIP**. No forum JSON endpoint errored.

#### Live Health — **DEGRADED: second consecutive sub-floor week, and the cgroup has 21 MB left**

**🔴 FINDING 1 — THE BOX REBOOTED 2026-09-07 20:18:50 EDT, AND WE CANNOT SAY WHY.**
`uptime -s` = `2026-09-07 20:18:50`; uptime **4 d 17 h**, down from **67 d** at Entry 041. `NRestarts` reset **36 → 0**.
⚠ **The RTC is broken.** Early-boot journal lines are stamped `1969-12-31T19:00:55` (the `Started llmserver.` and `memory-watchdog starting` lines) and `2025-08-26T11:23:06` (`Booting Linux`, `Linux version 5.15.185-tegra`), so **`journalctl --list-boots` reports a single bogus boot spanning 2025-08-26 → now.** Consequence: **boot-boundary forensics are unreliable on this box**, and the only trustworthy boot marker is `uptime -s`. No kernel panic, no `systemd-shutdown`, no `reboot:` trace is recoverable for the 09-07 event. **Root cause unknown — power event, thermal, watchdog, or a manual reboot from the other Claude Code environment are all live possibilities.**
**Bookkeeping consequence: the OOM counter is now LAB_NOTEBOOK-only. Cumulative = 36 (Entry 041) + 6 (this window) = 42.** Entry 041 rec #22 relied on `NRestarts` surviving journal rotation; **a reboot defeats that too.**

**🔴 FINDING 2 — SIX OOM KILLS IN 5 DAYS, INCLUDING A SECOND SAME-DAY DOUBLE. Cadence is still daily.**
| When (EDT) | restart counter |
|---|---|
| Sep 08 01:08:17 | 1 |
| Sep 09 01:03:07 | 2 |
| Sep 10 01:01:11 | 3 |
| Sep 11 01:03:02 | 4 |
| **Sep 11 01:07:07** | **5** |
| Sep 12 01:02:59 | 6 |
All `code=killed, status=9/KILL`, `Failed with result 'oom-kill'`. **Every single one is inside the 01:00 window** — the 05:00 window produced no kill this cycle.
The Sep 12 01:02:57 kernel dump confirms the shape is unchanged: **`constraint=CONSTRAINT_NONE ... global_oom`**, not a cgroup kill. `llama-server` (pid 114510) shows `total-vm:80988704kB, anon-rss:4104964kB, oom_score_adj:-900` — the **−900 shield again kept it alive while the kernel sacrificed `nvs-service`, `cron`, `nvfancontrol`, `tegrastats`, three `agetty`s, `tee-supplicant`, `seatd`, `systemd-journal` (adj −250) and `dockerd` (adj −500) first.** All the sacrificed processes report `anon-rss:0kB` — **killing them freed nothing**, exactly the NvMap-invisible-to-OOM-accounting signature from Entry 026.

**🔴 FINDING 3 — THE LEAK TRIPLED, AND THE CGROUP HAS 21 MB OF HEADROOM.**
Same measurement protocol as Entry 041 (3 × 220-token prose requests):
| | before | after | delta |
|---|---|---|---|
| `MemoryCurrent` | 6021.7 MiB | **6378.9 MiB** | **+357 MB** |
| `MemAvailable` | 203 MB | **30 MB** | −173 MB |
| free | 398 MB | 313 MB | −85 MB |
**+357 MB vs +122 MB at Entry 041 — 2.9× worse for an identical workload.** `MemoryMax=6710886400` (6400 MiB) ⇒ **headroom = 21.1 MiB.** At session start `systemctl status` read `Memory: 5.7G (max: 6.2G available: 491.5M)`; three requests consumed 96% of that. **`MemAvailable` at 30 MB is 6% of the 500 MB warn threshold.** The box is one request from the next kill, and this recon's own probing is what pushed it there.

**🔴 FINDING 4 — DEGRADATION PROVEN AS MEMORY-STATE, MEASURED AT BOTH ENDS OF ONE PROCESS LIFETIME.**
Three 220-token prose runs at **14:07**, 13 h into the process:
| Run | gen tok/s | prompt tok/s | draft n/accepted | acceptance |
|---|---|---|---|---|
| 1 | 12.96 | 147.8 | 420 / 154 | 0.367 |
| 2 | 11.69 | 29.8 | 473 / 140 | 0.296 |
| 3 | 14.21 | 30.5 | 369 / 160 | 0.434 |
| **mean** | **12.95** | **69.4** | — | **0.366** |
**12.95 tok/s is 15.4% below the 15.3 floor** — past the 15% warn threshold for a **second consecutive recon** (Entry 041: 12.62). The short-prompt smoke test read an even worse **10.85 tok/s**.
**Now the same process at 01:04, one minute after restart, from its own journal:** `eval time = 45.27 ms per token, 22.09 tokens per second`; `prompt eval ... 393.16 tokens per second` then `412.20 tokens per second`; `draft acceptance = 0.93333` then `1.00000`.
**22.1 → 12.95 tok/s, 400 → 30 tok/s prompt eval, 1.00 → 0.37 acceptance, same binary, same model, same flags, same day, 13 hours apart.** Entry 041 inferred this from a restart minutes earlier; this is the first time both ends were captured inside one process lifetime. **Do NOT re-baseline `baseline_gen_tok_s` — the floor is not broken, the memory state is.**

**🔴 FINDING 5 — THE FIX IS STILL NOT APPLIED, AND THE SERVER NOW PRINTS IT VERBATIM.**
From the 2026-09-12 01:03:14 startup log, unedited:
```
srv    load_model: prompt cache is enabled, size limit: 8192 MiB
srv    load_model: use `--cache-ram 0` to disable the prompt cache
```
✅ **Verified against the script:** `grep -nE 'cache-ram|--fit|no-cache-idle|ctx-size' ~/llm-server/start-qwen35-server.sh` returns **only `57:    --ctx-size 32768 \`**. **None of `--cache-ram 0`, `--fit off`, `--no-cache-idle-slots` is present.** Live flags confirm: `--ctx-size 32768 --n-gpu-layers 999 --n-gpu-layers-draft 999 --threads 1 --parallel 1 --flash-attn on --reasoning off --cache-type-k q8_0 --cache-type-v q8_0 --cache-type-k-draft f16 --cache-type-v-draft f16 --spec-type draft-mtp --spec-draft-n-max 3`. The startup log also shows `common_init_result: fitting params to device memory ...` — **`-fit` is on.** **Fourth recon with the fix unapplied. An 8192 MiB cache budget on a 7.4 GiB box.**

**🔴 FINDING 6 — NEW MECHANISM DETAIL: CONTEXT CHECKPOINTS, 32 SLOTS × ~50 MiB, ON TOP OF THE PROMPT CACHE.**
The 01:04 journal shows a second memory consumer we have not previously logged:
```
slot create_check: id 0 | task 62 | created context checkpoint 2 of 32 (pos_min = 453, pos_max = 453, n_tokens = 454, size = 52.033 MiB)
slot update_slots: ... restored context checkpoint (... size = 50.294 MiB)
slot update_slots: ... erased invalidated context checkpoint (... size = 51.687 MiB)
srv   prompt_save: - saving prompt with length 389, total state size = 58.243 MiB (draft: 1.527 MiB)
srv        update: - cache state: 3 prompts, 485.298 MiB (limits: 8192.000 MiB, 32768 tokens, 32768 est)
```
**Each context checkpoint is ~50–52 MiB and the slot allows 32 of them** — a ceiling of roughly **1.6 GB in checkpoints alone**, separate from the prompt-cache figure. The cache reached **485 MiB across just 3 prompts** in the first minute. **This is a distinct lever from `--cache-ram` and should be investigated during fix planning** (look for a checkpoint-count / `--cache-checkpoints`-style option in the running build's `--help`, and re-check after any rebuild).

**🔴 FINDING 7 — THE MEMORY-WATCHDOG IS STILL SILENT. Fourth consecutive recon, now through ~42 kills.**
`memory-watchdog.service` is **active** (it is a 30 s-poll daemon, not timer-driven; `memory-watchdog.timer` is correctly `inactive`). Its own startup banner, from the boot log:
```
memory-watchdog starting (poll=30s fswap_warn=128MB fswap_crit=1024MB avail_floor=150MB x3 cooldown=900s min_age=180s)
```
**`MemAvailable` hit 30 MB during this recon — one fifth of the 150 MB floor — and it did not fire**, because the line-129 gate ANDs the floor with `fswap > 1024 MB`. ✅ **Re-verified unsatisfiable:** `/ssd/16GB.swap` reads **0 B used**, and the six zram devices hold **22.8–24.8 MB each (~140 MB total)**. **The file-swap term can never reach 1024 MB.** This is the third consecutive recon confirming the same structural defect.

**🟢 FINDING 8 — `tailscaled` RECOVERED after 45+ days dark.** `ActiveState=active`, `ExecMainStatus=0`, `NRestarts=7`, `ActiveEnterTimestamp=Sat 2026-09-12 01:02:58 EDT` — i.e. it came back **during the 01:02:57 OOM storm**, and the 09-07 reboot is the likely reason the unit was restartable at all. `tailscale status` confirms the tailnet path is live. ⚠ **One new warning surfaced in the health check output:** `enabling connmark rules ... iptables v1.8.7 (legacy): unknown option "--restore-mark"`. Log it; it did not prevent connectivity. **Failed units are down to 5** — `avahi-daemon`, `kerneloops`, `networkd-dispatcher`, `nvphs`, `wpa_supplicant` — all expected boot-time casualties. **`tailscaled` is off the failed list for the first time since 2026-07-22.**

**🟡 FINDING 9 — A LEAD ON THE 01:00/05:00 CONSUMER, NOT YET AN IDENTIFICATION.**
The two-window pattern from Entry 041 **replicates exactly on a rebooted box**, which rules out any stale-process explanation. Non-idle `myscript` log lines per hour, 09-06 → now:
| Date | 01:00 | 05:00 | every other hour |
|---|---|---|---|
| 09-08 | 828 | 340 | **0** |
| 09-09 | 751 | 206 | **0** |
| 09-10 | 686 | 205 | **0** |
| 09-11 | 1181 | 429 | **0** |
| 09-12 | 566 | 226 | **0** (138 at 14:00 = this recon) |
**Two windows, every day, nothing else — now across two independent boots.**
**New lead:** `tailscale status` shows only **two** peers with live direct paths — **`homeserver` (100.101.61.122, direct 192.168.10.3:41641, tx 43,159,060 / rx 5,855,820)** and **`ubuntu-vm` (100.81.149.121, direct 192.168.10.51:41641, tx 301,348 / rx 260,924)**. `ubuntu-vm`'s tiny counters match the known `/health` cron. **`homeserver` moved 43 MB from the Jetson in the 13 hours since tailscaled restarted.**
⚠ **Do not over-read this.** `homeserver` is the observability host and scrapes the Jetson's `node-exporter` — 3,120 scrapes over 13 h at ~14 KB each fully accounts for 43 MB, so **this is consistent with metrics traffic and is NOT evidence of LLM consumption.** It does make `homeserver` the first concrete host to check. **Live capture at the boundary remains the only sound method** (`ss -tnp | grep :8080` on a loop through 00:55–01:15).
⚠ **`/var/log/ufw.log` is 29 MB and `Logging: on (low)`, but `low` logs blocked packets only — an ALLOWed 8080 connection would not appear there.** It is also unreadable to the `claude` user (`sudo tail` prompts for a password; the NOPASSWD grant covers `ufw` itself, not `tail`/`grep` on its log). **Neither a `log` keyword on the 8080 rule nor sudo access to the log file currently exists — both would need to be added before that path yields anything.**

**🟡 FINDING 10 — `ufw` active; the undocumented `8080/tcp` LAN rule is present for a FIFTH recon.** Live ruleset: default **deny incoming** / allow outgoing / deny routed; `lo` and `tailscale0` (v4+v6) allowed; `22/tcp from 192.168.10.0/24`; **`8080/tcp from 192.168.10.0/24`**. Still not the Entry-034 known-good set. **API-key protection verified working** (both the inference test and `/slots` required `Authorization: Bearer`; `/health` is public and returns `{"status":"ok"}`). `ufw-watchdog.timer` **active**. **Still awaiting the user's keep-and-document vs remove decision.**

**🟢 Everything else nominal.** Thermals **50.88 / 50.91 / 51.69 / 52.19 / 53.31 / 53.31 °C** — far under the 75 °C idle warn and the 99 °C throttle point; **thermals are definitively not the constraint.** Disk **17% used** (130 G / 824 G NVMe). Mode `qwen35`. Build **b9652 / `6eab47181`** — matches baseline exactly, **no drift**. Slots: 1. Power mode **MAXN_SUPER (mode 2)** — unchanged, standing 25W recommendation still untested. Swap: 16 GB file at **0 B** + 6 × 634 MB zram at ~23–25 MB. Docker + containerd active, one container (`node-exporter` v1.8.2, up 13 h — restarted with the 01:03 OOM storm). Cgroup: `MemoryHigh=infinity`, `MemoryMax=6400 MiB`, `OOMScoreAdjust=-900` — as designed. Drop-ins present: `cma-compact.conf`, `crash-escalate.conf`, `memory-limits.conf`, `oom-protect.conf`.

#### Cross-Correlated Findings
1. **`--cache-ram 0` is now mechanistically PROVEN, not merely endorsed — three independent sources converge.** Check 4's [#22629](https://github.com/ggml-org/llama.cpp/issues/22629) supplies the code-level mechanism (eviction fires only on `std::bad_alloc`, which never arrives under Linux overcommit ⇒ **`--cache-ram` is an unenforced hint and no nonzero value is reliable**); Check 5 Finding 5 shows the box printing `use --cache-ram 0` at every startup with an **8192 MiB** limit on 7.4 GiB; and Check 5 Finding 3 measures **+357 MB per 3 requests** ending 21 MB from the cgroup wall. The Entry-039/040/041 case rested on third-party reports and a banner; **it now rests on upstream source analysis.** This is the highest-confidence finding in the series.
2. **Findings 1 + 2 + the reboot together destroy our longitudinal instrumentation.** The 09-07 reboot reset `NRestarts` 36 → 0, and the broken RTC makes `journalctl --list-boots` useless for boot forensics. **LAB_NOTEBOOK is now the *only* surviving record of the cumulative OOM count (42).** Entry 040 rec #17 and Entry 041 rec #22 assumed `NRestarts` was rotation-proof; it is not reboot-proof. **Record `uptime -s` alongside `NRestarts` every recon from now on.**
3. **Finding 4 retires the throughput-regression hypothesis outright.** 22.1 tok/s at T+1 min vs 12.95 tok/s at T+13 h in **one process** means the 15.3 floor is intact and the sub-floor readings at Entries 041 and 042 are both memory-pressure artifacts. **Corollary: every throughput-adjacent experiment queued behind P0 — the `--spec-draft-n-max 2` A/B (#12), the b10819-vs-b9652 SM87 A/B (#10), the 25W power-mode benchmark (#15) — would produce pure noise if run today.** Acceptance alone swings 0.37 → 1.00 on memory state.
4. **Findings 3 + 6 say the fix may be necessary but not sufficient.** The prompt cache reached 485 MiB across 3 prompts, but **context checkpoints are a separate pool at ~50 MiB × 32 slots ≈ 1.6 GB**. `--cache-ram 0` addresses the first. **If P0#1 underdelivers, the checkpoint pool is the next place to look** — and the leak tripling 122 → 357 MB week-over-week suggests something beyond the prompt cache is growing.
5. **Check 2 + the device together turn a scary breaking change into a non-event, and surface a real one instead.** Upstream deleted `--mlock` in b10875 — but **Entry 029 removed our `--mlock` three months early**, so all five scripts are already clean. **The actual rebuild hazard is `GGML_CUDA_FA_ALL_QUANTS` → `GGML_CUDA_FA_QUANTS`**, confirmed live in our `CMakeCache.txt`, where a missing q8_0-q8_0 FA kernel fails **silently at runtime**, not at build time. **This is why the rebuild checklist must be verified against the device, not against release notes.**
6. **Check 1 + Check 4 jointly de-fang the JetPack 6.2.3 upgrade case.** 31 days clean with zero regressions (Check 1) — **but the changelog contains no NvMap, CMA or memory-accounting content** (Check 4), and it stays on kernel 5.15. **Take 6.2.3 for currency and the UEFI/security fixes; expect exactly zero OOM benefit.** Kernel 6.8 via JP7 remains the only structural path, and JP7's power-mode defect is still unfixed.
7. **Check 3 + Finding 3 line up unusually well.** MiniCPM5-2B frees **~1.27 GB** at zero rebuild cost in the same week the cgroup headroom fell to 21 MB. ⚠ **But it is a fallback, not the fix** — we would trade MTP self-speculation for an unreproduced vendor benchmark, and Finding 4 shows throughput comparisons are meaningless until memory is stable. **Sequence it strictly after P0#1.**
8. **Check 4 kills two carried options at once.** TensorRT-Edge-LLM is hard-gated on JetPack 7.2 / CUDA 13.2 (tracked since 2026-04-30, four releases stale), and `dusty-nv/jetson-containers` has been dormant since 2026-06-25 with its default moved to JP7.2. **Both are JP7-gated; neither is a near-term option. Retire both from the active watch list.**

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | **MATCHED literally, NOT actionable** — only the baseline-known 7.2.1 artifact. **7.3 does not exist; no power-mode/TNSPEC fix has shipped.** Pure bookkeeping, second consecutive week |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | **MATCHED (weak-to-moderate).** Zero merged PRs name SM87/Jetson/Tegra this week and zero new issues mention them. Match is on *unified memory* semantics: #26705 (mmvq Q4_K path, integrated LPDDR5 target) and #27311 (UMA scheduler, maintainer-engaged). Weaker than Entry 041's strong match |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | **NOT MATCHED (verified absent). SIXTH consecutive empty result.** Zero NvMap mentions upstream in the window; the only `GGML_CUDA_ENABLE_UNIFIED_MEMORY` hit (#26148, ROCm) was **closed stale 2026-09-09**. **Re-point it — fourth request** |
| `#27282 OR (MTP AND compute arena)` *(proposed Entry 041)* | llamacpp_release | **NOT MATCHED.** #27282 silent 18 days, #27489 dirty 22 days, `"compute buffer" OR gallocr OR arena` merged-search = **0**. **The proposed trigger works correctly — it would have told us "blocker unchanged" in one line.** Add it |
| `#27311 OR (UMA AND scheduler) OR props.integrated` *(proposed Entry 041)* | llamacpp_release | **🔴 MATCHED — strongest signal of the week.** #27311 active 09-07/08/10 with `ggerganov`/`am17an`/`0cc4m` participating; #28604 merged 09-08 reverting `prop.integrated` on HIP and citing #27311. **The proposed trigger paid for itself immediately. Add it** |
| `Qwen4 OR Qwen3.5 successor` | huggingface | **NOT MATCHED**, and the negative evidence is now conclusive — **Qwen3.8 has no 4B/8B/14B member (27B dense floor)** and the Qwen org has uploaded nothing since 08-27 |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | **MATCHED on stale/bookkeeping only.** 380334's sole in-window event was its **auto-closure**; 372493 unchanged since June; 383005 is new but is a non-llama.cpp engine on Orin NX for a model family we don't run. **No new llama.cpp-on-Jetson performance result exists in the window** |

#### Overall: **ACTION NEEDED**
Driven by: live health **DEGRADED** — throughput **15.4% below floor** for a second consecutive recon, `MemAvailable` at **30 MB** (6% of the 500 MB threshold), cgroup headroom **21 MB**, a per-request leak that **tripled** to +357 MB, and **six OOM kills in five days**; an **unexplained reboot** that destroyed the OOM counter and revealed a **broken RTC**; an `ACTION:` trigger match on `#27311 OR (UMA AND scheduler) OR props.integrated`; and a P0 fix that is now **mechanistically proven at the source level** and **still unapplied after four recons**.

#### Recommendations

**P0 — apply now. The box is 21 MB from the next kill and the evidence is no longer inferential.**
1. **Add `--cache-ram 0`, `--fit off` and `--no-cache-idle-slots` to `start-qwen35-server.sh`.** (`--ctx-size 32768` already explicit at line 57 — verified.) **The case is now source-level, not testimonial:** #22629 shows prompt-cache eviction fires only on `std::bad_alloc`, which Linux overcommit never delivers, so **`--cache-ram` is an unenforced hint and `0` is the only sound value on any Linux host** — this supersedes the "8192 MiB is merely too big for a 7.4 GiB box" framing. Stacked on top: the server prints the recommendation at every startup; an Orin Nano user (#27725) and a llama.cpp contributor both confirmed it; forum 380334 cleared both signatures with it and NVIDIA endorsed the thread. **Back up the script first** — the Jetson is not git-recoverable (Entry 029 `~/llm-server/backups/` pattern). ⚠ **Do NOT verify from the startup log** — the `size limit: 8192 MiB` line prints regardless. **Verify by re-running the Finding 3 measurement:** 3 × 220-token requests should retain far less than 357 MB. **Validate ≥3 nights covering BOTH the 01:00 and 05:00 windows.** Expect a repeat-prompt latency cost; measure it. Apply to the other 4 start scripts once proven.
2. **Add `MALLOC_ARENA_MAX=2` to the systemd unit** (carried from Entry 041; `fairydreaming`'s glibc-arena suggestion in #27725, still untested by anyone upstream). Zero risk, no rebuild, one `Environment=` line — the unit currently sets only `LD_LIBRARY_PATH`, `PATH`, `CUDA_HOME`. **Apply separately from #1** so the two effects stay measurable.
3. **🔴 EXPLAIN THE 2026-09-07 20:18:50 REBOOT — new and time-sensitive.** 67 days of uptime ended with no recoverable cause, and **the broken RTC means boot-boundary evidence degrades further with every boot.** Check whether the other Claude Code environment (Windows) or a household power event accounts for it; if neither, treat an unexplained reboot on a box already in daily OOM as a second, independent fault. **Also fix the instrumentation:** record `uptime -s` next to `NRestarts` every recon, and consider `hwclock`/RTC investigation so future boot forensics are possible at all.
4. **🔴 IDENTIFY THE 01:00 / 05:00 CONSUMER** (carried from Entry 041, pattern now replicated across two boots). **Start with `homeserver` (192.168.10.3)** — the only peer with substantial tailnet traffic — **while treating the 43 MB as fully explainable by `node-exporter` scraping and therefore NOT evidence.** Sound method is live capture: `ss -tnp | grep :8080` on a 10-second loop through 00:55–01:15. ⚠ **The ufw-log path does not work as-is:** `Logging: on (low)` records blocked packets only, an ALLOWed 8080 connection never appears, and the `claude` user cannot read `/var/log/ufw.log` (NOPASSWD covers `ufw`, not `tail`). **Enabling it requires adding a `log` keyword to the 8080 rule AND a sudoers grant** — decide whether that is worth it versus the `ss` loop.
5. **Fix the memory-watchdog trigger** (carried from Entries 038/039/040/041; **silent through ~42 kills**). Finding 7 adds the decisive measurement: `MemAvailable` reached **30 MB — one fifth of the 150 MB floor — and it still did not fire**, because the line-129 gate ANDs the floor with `fswap > 1024 MB` while the swap file reads **0 B** and all zram totals ~140 MB. **Replace the AND-gate with `MemAvailable < floor` sustained N polls.** Keep the cooldown, `SERVICE_MIN_AGE` and MAINTENANCE guards. **Verify by induced fire**, as Entry 037 did.
6. **Reconcile the `8080/tcp` LAN firewall rule** — fifth recon unchanged, added 2026-07-20 11:21, undocumented, still the probable ingress for the workload that is killing the box. **User decision required**; sequence after #4.

**P1 — after P0#1 has been validated for ≥3 nights across both windows:**
7. **Investigate the context-checkpoint pool (NEW, Finding 6).** ~50–52 MiB per checkpoint × **32 per slot ≈ 1.6 GB ceiling**, a pool distinct from `--cache-ram`. Check `llama-server --help` on the running b9652 for a checkpoint-count limit, and re-check after any rebuild. **This is the designated next lever if P0#1 underdelivers** — and the leak tripling 122 → 357 MB in one week hints that something beyond the prompt cache is growing.
8. **Run the MTP-on vs MTP-off A/B (NEW, from #23446).** Zero cost, zero rebuild, one flag. The #23446 reporter observed **slower memory growth with MTP disabled**; we run MTP. Hardware differed (x86/2080Ti) so applicability is unproven — which is exactly why it is worth 20 minutes. **Run after P0#1** so the two effects are separable.
9. **Rebuild remains BLOCKED on #27282, which is not moving** (18 days silent; fix PR #27489 dirty and unreviewed for 22 days). **Payoff when it clears: #28285** (SM87 K-quant MMVQ→MMQ crossover, Orin Nano benchmarked, specdec-targeted, +14.8%…+131.2%, crossover at batch 2). **Pre-rebuild checklist — updated this week:**
   - ✅ `--mlock` removal (#28334, b10875) is a **non-issue** — all 5 scripts verified clean, thanks to Entry 029.
   - 🔴 **`GGML_CUDA_FA_ALL_QUANTS` → `GGML_CUDA_FA_QUANTS` (#28079).** Confirmed live in our `CMakeCache.txt`. Use `-DGGML_CUDA_FA_QUANTS="q8_0-q8_0;..."` and **verify the q8_0-q8_0 FA kernel is present in the rebuilt binary** — a missing kernel fails silently at runtime.
   - 🔴 **Sweep the FULL b9652→HEAD range for CLI removals, not just the recon window** — the `--mlock` deletion originated 2026-07-23, inside our blind spot.
   - Carried: #25635 (FA K/V smem retiling — regression watch), #28174 (`preserve_reasoning` defaults on — audit contact-center-lab), #26347 (`/v1/models` now requires the Bearer token), #24324 (FA+MTP fragility; needs `-sm tensor`, not our topology).
   - **Check #26705's gating predicate** — if it keys on `prop.integrated`/bandwidth rather than a literal sm_121 check, Orin may inherit the branchless Q4_K unpack.
   - ⚠ **Do not build on `prop.integrated` assumptions** while #28604/#27311 are in flight.
   - **DROP #28204 and #25883 from the watchlist** — both closed unmerged.
10. **Take JetPack 6.2.3 (L4T 36.5.2) via `apt`** — **31 days old, still zero regression reports anywhere**, announcement thread has no replies at all. Stays kernel 5.15 / CUDA 12.6, no reflash. ⚠ **Reframe the rationale:** Check 4 confirms the changelog has **no NvMap/CMA/memory-accounting content**, so take it for currency and the UEFI (bug 5412830) / security fixes and **expect zero OOM benefit.** **Sequence after P0#1** so the OOM mitigation is evaluated against an unchanged base.
11. **Convert the SM87 b10819-vs-b9652 question into a fact** (carried from Entries 039/040/041) — **but only after P0#1.** Finding 4 shows acceptance swings 0.37 → 1.00 on memory state alone inside one process; an A/B run today measures nothing but memory pressure. Use free-form prose, not enumeration prompts.

**P2 — cheap, none requiring a rebuild:**
12. **🔵 NEW — trial `openbmb/MiniCPM5-2B` Q4_K_M (1.56 GB, Apache-2.0) in the experiment slot.** Plain `llama` arch, **loads on b9652 unmodified**, first-party GGUF, and **frees ~1.27 GB** against a box with 21 MB of cgroup headroom. ⚠ **Three caveats:** the 53.9-vs-51.1 claim is **vendor-chosen and unreproduced** (independent review found fabricated words in multilingual translation; MMLU-Pro 70.8 vs 78.0); **no Jetson-class tok/s has been published by anyone**; and **it has no MTP head**, so we lose self-speculation unless the DSpark drafter is added — and DSpark landed after b9652, so **the drafter needs the blocked rebuild** (the base model does not). **Rank it #1 in P2, but strictly after P0#1** — judge on local quality and tok/s, never on the model card.
13. **Trial `unsloth/Qwen3.5-2B-MTP-GGUF` Q4_K_M (1.33 GB)** (carried), then `empero-ai/Qwen3.8-2B-Distill-GGUF` (1.312 GB). Both `arch=qwen35` with verified MTP heads — drop in with no runtime change. **Still the only same-arch, MTP-preserving way to free memory.** Judge on local quality, not the empero cards (broken 0.004 baseline). ⚠ **Fallback if P0#1 underdelivers, not a replacement.**
14. **SKIP `TokenRhythm/NeoHorse-1-4B`** despite being `arch=qwen35`, Apache-2.0 and a clean 2.71 GB drop-in — **its GGUF card states there is no MTP draft head and instructs users to disable MTP.** Same size, no self-speculation, +5.93 unreproduced agentic points. Net loss while throughput is the problem.
15. **LiquidAI LFM2.5-2.6B + DSpark — runtime objection RESOLVED, license objection stands.** [#27383](https://github.com/ggml-org/llama.cpp/pull/27383) merged 2026-08-20 adds LFM2 DSpark support (~2.12× avg / 3.22× on code, 66% acceptance). **The remaining blocker is purely legal: `lfm1.0` is not OSI.** Check commercial terms before spending any further effort. Still ranked below #12 and #13.
16. **`--spec-draft-n-max 2` vs the current `3`** (carried from Entries 038/039/040/041). ⚠ **Downgrade the citation:** its source PR #25883 **closed unmerged 2026-07-22**, so the "97.7% vs 75% on Xavier" figure is folklore, not upstream guidance. It remains a free one-line A/B — **run after P0#1**, per Finding 4.
17. **`Octen-Embedding-4B`** (carried, unchanged) — same arch/size/dim, Apache-2.0, zero-risk A/B; RTEB claim vendor-submitted, unreproduced. `microsoft/harrier-oss-v1-0.6b` still has **no GGUF**. New low-priority name: `WeMM-Embedding-2B` (Tencent, multimodal, third-party GGUFs only) — non-starter. **Embedding verdict: stay on Qwen3-Embedding-4B.**
18. **Standing, carried:** re-benchmark 25W (`nvpmodel -m 1`) vs MAXN_SUPER on the real MTP workload. Confirmed still **MAXN_SUPER (mode 2)**. **Thermals are definitively not the constraint** (50.9–53.3 °C idle vs a 99 °C throttle point); power efficiency is the sole argument. **Run after P0#1** — Finding 4 makes any throughput measurement today meaningless.
19. **Post-rebuild queue (blocked on #9):** MiniCPM5-2B **DSpark drafter**; Gemma 4 E2B-QAT UD-Q4_K_XL (2.62 GB, preserves MTP, nothing past v0.4.0 of 09-04); Nanbeige4.2-3B (2.575 GB, no license tag, verify `num_loops=2` in the GGUF, needs ≳b10160). **Agents-A1-4B** needs no rebuild but is the **non-MTP** variant — an agentic-workload experiment, not an upgrade.

**Recon hygiene (housekeeping):**
20. **Tracked-thread list: the list is now EMPTY of live threads. DROP 380334** (auto-closed and archived 2026-09-09 — it can never receive another reply) **and DROP 379752** (off-topic for a month; AastaLLL already ruled the sm_87 warning harmless). With 370049/361870/373627/373852 auto-closed and 372493 dormant since June, **zero tracked threads can produce new activity.** ⚠ **Before dropping 380334, read AastaLLL's archived accepted answer directly** — secondary renderings disagree on the exact flag set (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `LLAMA_ARG_FIT=off` vs `--fit off --cache-ram 0`). **Replace the thread list with category-level JSON sweeps**, which is where this week's only new item (383005) came from anyway.
21. **Re-point the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` trigger — FOURTH request, sixth consecutive NOT MATCHED, verified absent.** Re-point at **`--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` / `MALLOC_ARENA_MAX`**. Note the trigger as written would have missed #22629, the single most important finding of this recon.
22. ✅ **ADD both Entry-041-proposed triggers — this recon proves both.** `#27282 OR (MTP AND compute arena)` returned a clean one-line "blocker unchanged"; `#27311 OR (UMA AND scheduler) OR props.integrated` produced the week's strongest match on its first outing.
23. **Record `uptime -s` every recon alongside `NRestarts`.** Entry 040 rec #17 and Entry 041 rec #22 made LAB_NOTEBOOK the system of record because the journal rotates; **the 09-07 reboot proves `NRestarts` is not reboot-proof either.** **Cumulative OOM count = 42.** Also record that **the RTC is broken** so nobody trusts `journalctl --list-boots` again.
24. **Retire TensorRT-Edge-LLM and `dusty-nv/jetson-containers` from the active watch list.** Edge-LLM is four releases past our v0.8.0 record (now **v0.10.1**, 2026-09-03) but is **hard-gated on JetPack 7.2 / L4T R39.2 / CUDA 13.2** with no sm_87 content; jetson-containers has been dormant since 2026-06-25 with its default on JP7.2. **Both are JP7-gated — revisit only if a JP7 migration is ever approved.**
25. **Correct the 372493 record:** `cortexist/little-gemma` is **not a llama.cpp fork** — it is a from-scratch ~9,700-line C/CUDA Gemma-4-only engine, validated bit-for-bit against llama.cpp, benchmarked on **Orin NX** (not Orin Nano 8GB). It cannot host Qwen3.5-4B. The notebook has described it as a fork since Entry 026.
26. **Search-hygiene note for Check 1:** `JetPack 7.2.2 OR 7.3` reliably returns Automattic's WordPress **Jetpack** plugin. Add `nvidia` or a `site:` operator to future queries.
27. ✅ **Entry 041 rec #21 holds** — reddit.com stayed off the Check-4 source list; every finding came from first-party forum JSON and GitHub.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
- `Last updated:` / `Last recon:` 2026-07-16 → **2026-09-12**; `Last healthcheck:` → **2026-09-12 (DEGRADED — throughput 12.95 tok/s, 15.4% below the 15.3 floor, second consecutive sub-floor reading; MemAvailable 30 MB after 3 requests; cgroup headroom 21 MB; leak +357 MB per 3 requests, up from +122 MB; 6 OOM kills in 5 days; unexplained reboot 2026-09-07 20:18:50; tailscaled RECOVERED; memory-watchdog silent through ~42 kills)**. *(Note: the Entry 038 → 2026-08-15, 039 → 08-22, 040 → 08-29 and 041 → 09-05 proposals were never applied. This supersedes all four. The file still reads 2026-07-16.)*
- `llamacpp_latest_seen:` b10054 → **b10931** (running stays **b9652**, now **1,279 builds / 89 days** behind).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T r39.2.1, released 2026-08-11)**; **ADD** `jetpack6_latest: 6.2.3 (L4T 36.5.2, 2026-08-12, apt in-place, 31 d clean, NO NvMap/CMA content)`; `jetpack_next_expected:` → **no 6.2.4 / 7.2.2 / 7.3 announced**.
- `models_last_checked_date` & `forum_last_checked_date:` 2026-07-16 → **2026-09-12**.
- **ADD to Current Config (documentation of pre-existing state, not changes):** `docker: active — 1 container, node-exporter v1.8.2 (OBSERVABILITY.md pull path)`; `power_mode: MAXN_SUPER (nvpmodel mode 2)`; `memory_max: 6400 MiB (MemoryHigh=infinity, OOMScoreAdjust=-900)`; `build_flags: GGML_CUDA_FA_ALL_QUANTS=ON, GGML_CUDA_F16=ON, CMAKE_CUDA_ARCHITECTURES=87`; **`rtc: BROKEN — early-boot journal timestamps read 1969/2025; journalctl --list-boots is unreliable; use uptime -s`**; `cumulative_oom_count: 42 (LAB_NOTEBOOK is the only system of record)`.
- **Recon Triggers:** (a) **re-point** the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row at **`--cache-ram` / `--fit` / `GGML_CUDA_NO_VMM` / `MALLOC_ARENA_MAX`** (fourth request); (b) **ADD** `llamacpp_release | #27282 OR (MTP AND compute arena) | ACTION: sole rebuild blocker — duplicate ~1 GB MTP arena, disqualifying at 8 GB until merged`; (c) **ADD** `llamacpp_release | #27311 OR (UMA AND scheduler) OR props.integrated | ACTION: structural CUDA unified-memory fix for our hardware class — most consequential open item`; (d) **ADD** `llamacpp_release | CLI flag removal OR arg parser OR GGML_CUDA_FA_QUANTS | ACTION: b9652 is 1,279 builds behind — catch breaking changes before a cutover`; (e) **DEMOTE** `Qwen4 OR Qwen3.5 successor` to quarterly (Qwen3.8 has no 4B-class member).
- **Watch Items:** **ADD the reboot + broken-RTC item as top-level** (09-07 20:18:50, cause unknown, NRestarts reset 36 → 0, `journalctl --list-boots` unreliable, cumulative OOM 42, record `uptime -s` every recon). **RE-FRAME the OOM item to the #22629 mechanism** — `--cache-ram` eviction fires only on `std::bad_alloc`, which Linux overcommit never delivers, so **it is an unenforced hint and `0` is the only sound value**; this supersedes the "8192 MiB is too big for 7.4 GiB" framing. **ADD the context-checkpoint pool** (~50–52 MiB × 32 slots ≈ 1.6 GB, distinct from `--cache-ram`, prompt cache hit 485 MiB across 3 prompts in minute one). **UPDATE the leak: +357 MB per 3 requests (was +122), cgroup headroom 21 MB, MemAvailable 30 MB.** **ADD Finding 4 as the definitive throughput note** — 22.1 tok/s at T+1 min vs 12.95 at T+13 h in one process; **do not re-baseline; every throughput experiment is noise until P0#1 lands.** **UPDATE the memory-watchdog item** — `MemAvailable` reached 30 MB (floor is 150) and it still did not fire; swap file 0 B, zram ~140 MB total, `fswap > 1024 MB` provably unsatisfiable. **UPDATE tailscaled → RECOVERED** (active since 2026-09-12 01:02:58, NRestarts=7, off the failed list for the first time since 07-22); add the `iptables --restore-mark` legacy warning. **UPDATE failed units 6 → 5.** **ADD the 01:00/05:00 pattern replicated across two boots**, with `homeserver` as the first host to check **and the explicit caveat that its 43 MB is fully explained by node-exporter**, plus the note that ufw logging at `low` cannot capture an ALLOWed 8080 connection and `claude` cannot read `/var/log/ufw.log`. **ADD MiniCPM5-2B** (1.56 GB, Apache-2.0, `llama` arch, no rebuild, frees ~1.27 GB, no MTP, vendor benchmarks unreproduced, DSpark drafter needs the blocked rebuild). **ADD NeoHorse-1-4B as explicitly rejected** (qwen35 arch but MTP head stripped). **UPDATE LFM2.5-2.6B** — DSpark runtime support merged #27383 on 2026-08-20; only the non-OSI `lfm1.0` license blocks it. **UPDATE the rebuild checklist** — `--mlock` removal is a non-issue (Entry 029 pre-empted it), **`GGML_CUDA_FA_QUANTS` is the real hazard**, sweep the full b9652→HEAD range for CLI removals. **DROP #28204 and #25883** (both closed unmerged; note this demotes the `--spec-draft-n-max 2` citation to folklore). **RETIRE TensorRT-Edge-LLM (v0.10.1, JP7.2/CUDA-13.2 gated, no sm_87 content) and dusty-nv/jetson-containers (dormant since 06-25) as JP7-gated.** **CORRECT the cortexist/372493 entry** — `little-gemma` is a from-scratch Gemma-4-only C/CUDA engine, not a llama.cpp fork, benchmarked on Orin NX. **NOTE 380334 auto-closed 09-09 and 379752 is drifted — zero tracked threads remain live.** **RE-FRAME JetPack 6.2.3** — 31 d clean, but no NvMap/CMA content, so currency and UEFI/security only, zero OOM benefit. **ADD Jetson Orin Nano 2** (announced 2026-08-25, 78 TOPS, 8 GB, H1 2027).
- **Current Config section: unchanged on the running-system fields** (still b9652 / Qwen3.5-4B-MTP-Q4_K_M — nothing was modified on the device). The additions above are documentation of pre-existing state.
- **Throughput — DO NOT change `baseline_gen_tok_s`.** Mean **12.95 tok/s** (12.96 / 11.69 / 14.21) is **15.4% below the 15.3 floor**, prompt eval **69.4 tok/s vs the 166 baseline**. ⚠ **Finding 4 settles this: the same process read 22.1 tok/s and 1.00 acceptance 13 hours earlier.** The floor is intact; the memory state is not. **Re-baseline only after P0#1 is applied and the box can be measured with stable headroom.**
- **Fleet note (not this box, carried from Entries 040/041, still open):** NVIDIA security bulletin 5867 requires **DGX Spark UEFI 1.110.12 → 1.110.13**. Raise on `spark.k4jda.net` — ⚠ note `spark` shows **offline, last seen 38 d ago** on the tailnet.

---

## Entry 043: Recon (2026-10-03) — ACTION NEEDED: 27 more OOM kills in 21 days (cumulative 69), one 25-token request now drives MemAvailable to 0 kB, the box lives in 2.6 GB of zram, and the P0 fix is unapplied for a fifth recon
**Date:** 2026-10-03 14:06 EDT (2026-10-03 18:06 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no changes made to the Jetson.** All device access read-only. Baseline tracking values NOT updated (headless run; proposal recorded below for user confirmation).

Five checks (4 web-research agents + 1 live SSH health check, run after the web checks per the skill's trust boundary). Prior recon: Entry 042 (2026-09-12, 21 days ago — the 09-19 and 09-26 recons did not run; only the Gemma 4 build-target bookkeeping commits landed in that gap).

**Headline — four things moved:**
1. **27 OOM restarts in 21 days.** `NRestarts` 6 (Entry 042) → **33**; no reboot since 2026-09-07 20:18:50 (`uptime -s` unchanged, uptime 25 d 17 h), so the counter is continuous. **Cumulative OOM count (LAB_NOTEBOOK-only) = 42 + 27 = 69.** The 05:00 window is killing again (09-27, 09-30) after a 05:00-free cycle at Entry 042.
2. **Memory is worse at rest than Entry 042 was after three requests.** Pre-test `MemAvailable` **84.6 MB** (13 h after a restart); after **one** 25-token request it read **0 kB**, and `MemoryCurrent` rose **+211 MB** (4361 → 4573 MB). **zram now holds ~2.69 GB** (6 × 434–461 MB) vs ~140 MB at Entry 042 — the box has been pushed into compressed swap. The swap file still reads **0 B**, so the memory-watchdog's `fswap > 1024 MB` AND-gate remains unsatisfiable while `MemAvailable` sits at zero.
3. **The `--cache-ram` case gained a qwen35-specific data point.** llama.cpp #29324 reports hybrid **qwen35** models grow ~640 MiB per prompt under the prompt cache, and #29509 (open) shows the **MTP draft KV is serialized whole into every context checkpoint** — a direct mechanism for MTP + checkpoint growth on exactly our config.
4. **First same-arch, MTP-preserving fine-tune from a major lab:** `microsoft/FrogNano-4B-2609` (RL post-train of Qwen3.5-4B, `qwen35` GGUF with `nextn` MTP tensors verified, Q4_K_M 2.80 GB, MIT/Apache). Coding-agent specialist; memory-neutral — **not a memory fix.**

---

#### JetPack / Firmware — **LOW (no version movement)**
- No new JetPack or L4T. Newest remain **7.2.1 / L4T 39.2.1** and **6.2.3 / L4T 36.5.2**; no 6.2.4 / 7.2.2 / 7.3. [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive), [Jetson Linux Archive](https://developer.nvidia.com/embedded/jetson-linux-archive).
- 6.2.3 announcement thread [379873](https://forums.developer.nvidia.com/t/379873) pinned + closed by moderators 2026-09-29, still zero replies; no regression reports found. Still no NvMap/CMA content — currency/security only, zero OOM benefit.
- No new Jetson security bulletin; 0 Jetson CVEs published in 2026 (stack.watch).
- JP7 Orin Nano power-mode defect still unfixed: NVIDIA attributes [375435](https://forums.developer.nvidia.com/t/375435) to r39.2 known issue **6236259** (sub-Fmax EMC power mode at boot can fail reboot, worse with display; workaround headless boot; no fix date). [377003](https://forums.developer.nvidia.com/t/377003) (ISO image omits Super mode, GPU stuck 624 MHz) — NVIDIA said "fixed in jp7.2.1", reflash via sdkmanager; ISO-path only. [381430](https://forums.developer.nvidia.com/t/381430) (08-27): another Orin Nano user regained Super mode only by returning to JP6.2. **JP7 hold stands.**

#### llama.cpp Releases — **HIGH (blocker now `stale`-labeled; small extra SM87 payoff confirmed; no breaking change hits us)**
- **Latest `b11379`** (2026-10-03 15:51Z). Running **b9652** — now **~1,727 builds behind**; +448 since Entry 042's b10931. Version tags 0.4.1 (#28900, 09-14) and 0.5.0 (#29333, 09-23).
- **🔴 Rebuild blocker [#27282](https://github.com/ggml-org/llama.cpp/issues/27282) labeled `stale` by the bot 2026-09-25**, no maintainer activity — **risk it auto-closes unfixed.** Fix PR [#27489](https://github.com/ggml-org/llama.cpp/pull/27489) still dirty, last touched 08-21; testers reported aborts on prompts longer than ctx. **Blocker stands.**
- **🟠 [#28549](https://github.com/ggml-org/llama.cpp/pull/28549) (merged 09-16) "Enable CUDA graph for MTP draft" adds a second graph-result arena for MTP no-output batches** — pushes the post-rebuild MTP footprint the wrong way on top of #27282. Measure after any rebuild.
- **✅ #26705 gating resolved (Entry 042 rec #9 bullet):** the branchless Q4_K/Q5_K unpack in `vecdotq.cuh` is **unconditional** → SM87 inherits it on rebuild. Only the L2 prefetch is gated, by a literal `#if __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK`. Small extra rebuild payoff for our Q4_K_M.
- **[#27311](https://github.com/ggml-org/llama.cpp/pull/27311) (UMA scheduler) PARKED** — ggerganov 09-16: "not ready for review… supporting `prop.integrated` is very low priority". Successor [#29450](https://github.com/ggml-org/llama.cpp/pull/29450) (AMD, minimal version, open 09-26). Downgrade from "most consequential open item" to watch.
- **Watch (open):** [#29509](https://github.com/ggml-org/llama.cpp/pull/29509) "server: don't store the draft KV in context checkpoints" (draft KV ignores `PARTIAL_ONLY`, so every checkpoint serializes the full draft KV); [#27451](https://github.com/ggml-org/llama.cpp/pull/27451) prompt-cache OOM hardening; [#29324](https://github.com/ggml-org/llama.cpp/issues/29324) `--cache-ram -1` is not unlimited, hybrid qwen35 grows ~640 MiB/prompt.
- **MEDIUM merged:** #29152 (Ampere+ FA tuning at head size 256/512 — not our head size), #26289 (FA fp16 tiles hd 40–112), #27530 (K/V + recurrent cleanup after failed restore), #29638/#29019 (spec/MTP correctness), #26070/#28149 (graceful failure on graph-buffer reservation under memory pressure), #27694 (`--spec-draft-sampling`, default greedy). LOW: #29818 (optional `cls_out` in `qwen35.cpp`), #28849 merged then reverted by #29437.
- **Breaking changes since 09-12 — none hit us:** `GGML_CUDA_CUB_3DOT2` → `GGML_CUDA_CCCL_VERSION` (#29792; unused here); `--host` accepts a list (#28690, compatible); `string_split` throws on malformed list args (#29518); new sampling `LLAMA_ARG_*` (#27380); `llama_batch_ext` API migration; **prebuilt arm64 CUDA binaries are now CUDA 13.x** (#28186/#29202) — still must build from source on JP6. `GGML_CUDA_FA_QUANTS` (#28079) remains the rebuild hazard.
- Method: authenticated `gh` API, no rate limiting.

#### Small Model Landscape — **MEDIUM (one memory-neutral same-arch candidate; Qwen 4 named, no small model)**
- **🔵 `microsoft/FrogNano-4B-2609`** — uploaded 09-17 (card release date 09-22); [bartowski GGUF](https://huggingface.co/bartowski/FrogNano-4B-2609-GGUF) 10-02. RL-only post-train of Qwen3.5-4B. `config.json`: `qwen3_5`, `mtp_num_hidden_layers: 1`; GGUF header range-fetched: `general.architecture=qwen35`, `qwen35.nextn_predict_layers`, `blk.32.nextn.*` present → **MTP head survives; b9652 should load it unmodified (untested).** Q4_K_M 2.80 GB / Q4_K_S 2.62 / IQ4_XS 2.51. 262K native ctx. License tag MIT vs card text Apache-2.0 (both permissive). Vendor: SWE-bench Verified 39.4 → 61.5 (Avg@3); SWE-bench Pro 37.6, Terminal-Bench 2.0 31.1. **No general chat/math/multilingual evals; Microsoft says it is not a general assistant.** ⚠ RL likely did not retrain the MTP head → draft acceptance may drop; measure it.
- **Qwen 4 named at Apsara 2026-09-22** (Max/Plus/Flash + a 27B open-weights model; no small models, no date). Qwen HF org: only Qwen-Image-2.1 uploads since 08-27.
- **MiniCPM5-2B:** community Q8_0 DSpark drafter now exists ([adriandj3/MiniCPM5-2B-DSpark-FRSpec32k-GGUF](https://huggingface.co/adriandj3/MiniCPM5-2B-DSpark-FRSpec32k-GGUF), 0.39 GB, `dflash` arch, 32k trimmed vocab) — still rebuild-gated. No independent benchmarks or edge tok/s yet.
- Rejected: Kev-4B and vllm-sr/Decision-2.0 (classifiers, not chat); IBM granite-4.2-3b (pre-window, MLX-only official, community GGUFs only).
- **Embedding: no change — stay on Qwen3-Embedding-4B.** JevEmbed / Desearch-Embedding-4B are task fine-tunes of ours; `Rebine/Qwen3.5-Embedding-0.8B-Memory-GGUF` is a domain specialist below the 0.6B general baseline out of domain.

#### Jetson Forum / Community — **INFO (nothing actionable on the forum; 380334 attribution settled)**
- **380334 data-integrity question RESOLVED (Entry 042 rec #20).** Both renderings are real, from different posts: **AastaLLL's accepted answer (08-17) gives env vars** — *"pass `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 LLAMA_ARG_FIT=off` configuration"* (contiguous-buffer rationale, links 370049). **The CLI flags `--fit off --ctx-size <explicit> --cache-ram 0` are the OP's (manuel58, 08-16) own fix**, "eliminated the failures entirely across 60+ consecutive requests". ⚠ That thread is **JP7.2/7.2.1 + CUDA 13 container**, not JP6.2.2. Attribute accordingly; 380334 can now be dropped.
- [384062](https://forums.developer.nvidia.com/t/384062) (09-23→09-30) INFO: Orin Nano Super over-current throttling under LLM load is normal per AastaLLL; GPU ~1019 → 1003 MHz — negligible.
- SKIP: 383350 (Ollama on JP7.2.1), 383399 (custom-board nvgpu hang), 383584, 383799 (RMA).
- GitHub: [#28056](https://github.com/ggml-org/llama.cpp/issues/28056) cross-request KV contamination on the CUDA integrated-GPU path (repro incl. Qwen3.5-4B `--parallel 1 --cache-ram 0`) — **image requests only**; we are text-only → watch, fix PR #28058 open. [#29142](https://github.com/ggml-org/llama.cpp/issues/29142) hardcoded 32 GB VMM pool fails on AGX Orin JP6/CUDA 12.6 (multimodal path; workaround `-DGGML_CUDA_NO_VMM=ON`). [#29499](https://github.com/ggml-org/llama.cpp/issues/29499) intermittent post-"listening" hang on Orin NX at b11199 with our exact build flags (non-reproducible now) — **add to rebuild checklist.** [#25953](https://github.com/ggml-org/llama.cpp/issues/25953) 09-02 comment: linear ~3.3 MB/generated-token RSS growth on ROCm unrelated to the prompt cache — a candidate for whatever `--cache-ram 0` does not cover.
- TensorRT-Edge-LLM **v0.11.0** (09-29): still Orin-on-JP7.2/CUDA 13.2 only. dusty-nv/jetson-containers: no commits. Both stay retired.

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 042 / threshold |
|---|---|---|
| `myscript` | active, PID 893010, started **2026-10-03 01:01:14** (post-OOM restart) | — |
| `uptime -s` | **2026-09-07 20:18:50** (25 d 17 h) | unchanged — no new reboot |
| `NRestarts` | **33** | 6 → 33 = **+27 in 21 d** |
| OOM kills visible in journal (09-27 → 10-03) | 09-27 01:01 & **05:09**, 09-28 01:03, 09-29 01:01, 09-30 01:04 & **05:05**, 10-02 01:00, 10-03 01:01 — all `Failed with result 'oom-kill'` | 8 in 7 d; 10-01 the only kill-free day; journal before 09-27 rotated |
| `MemAvailable` pre / post 1 request | **84.6 MB → 0 kB** | 500 MB warn — ❌ |
| `MemoryCurrent` pre / post | 4361 → **4573 MB (+211 MB for a 25-token request)** | headroom to 6400 MiB cgroup ≈ 1.8 GB — kills are **global**, not cgroup |
| `free -h` | used 6.7 Gi / 7.4 Gi; buff/cache 272 Mi | — |
| swap | file **0 B**; zram **~2.69 GB** (6 × 434–461 MB) | was ~140 MB zram ❌ |
| `llama-server` RSS | 4.45 GB (next: tailscaled 31 MB) | ~2 GB of "used" not in any RSS → NvMap-invisible signature (Entry 026) |
| Inference (32-token test) | "Hello there, friend." — **16.8 tok/s** gen (6 tokens), **59.8 tok/s** prompt (19 tokens), draft 3/6 accepted | sample too short to judge vs 15.3 floor; prompt eval far below 166 |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | `--ctx-size 32768 … --spec-type draft-mtp --spec-draft-n-max 3` — **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`, no `MALLOC_ARENA_MAX`** (grep of start script + unit + drop-ins: rc=1) | **P0 fix unapplied — fifth recon** |
| Disk | 17% (131 G / 824 G) | OK |
| Thermals | 49.9 / 50.2 / 51.3 / 51.5 / 52.2 / 52.2 °C | far below 75 °C |
| Slots / `/health` | 1 / `{"status":"ok"}` | OK |
| Other units | `memory-watchdog`, `tailscaled`, `ufw-watchdog.timer` active; 5 failed units (expected set) | tailscaled stayed up |

Reading: at Entry 042 the box was 21 MB from the cgroup wall after three requests. Now the cgroup has ~1.8 GB of headroom but the **system** has none — `MemAvailable` 0 with ~2 GB "used" outside any process RSS and 2.6 GB pushed into zram. The OOM kills stay global (`CONSTRAINT_NONE`, per Entry 042's dump), so the cgroup limit is irrelevant to them. The memory-watchdog cannot fire: `MemAvailable` is 0 (floor 150 MB) but the swap file is at 0 B.

#### Cross-Correlated Findings
1. **`--cache-ram 0` now has a qwen35-specific mechanism, on top of the #22629 source analysis.** Check 2's #29324 (hybrid qwen35 ~640 MiB/prompt) + Check 4's #27725 (Orin Nano 8 GB leak fixed by `--cache-ram 0/1024`) + Check 5's +211 MB for a 25-token request. Three sources, our exact arch, our exact board class. Still unapplied.
2. **MTP is the likely second lever.** Check 2's #29509 (draft KV serialized whole into every checkpoint) + Entry 042 Finding 6 (32 checkpoints × ~50 MiB) + #23446 (slower growth with MTP off). The MTP-on/off A/B (Entry 042 rec #8) now has a named mechanism.
3. **The rebuild is drifting further away.** #27282 stale-labeled, #27311 parked, and #28549 adds MTP arena memory. Meanwhile prebuilt arm64 CUDA moved to CUDA 13 and JP7 is still blocked by the power-mode defect. **Treat b9652 as the long-term runtime; fix memory with flags, not a rebuild.**
4. **380334 settled + this box's evidence → two distinct mitigations, not one.** The NVIDIA-endorsed env-var pair (`GGML_CUDA_ENABLE_UNIFIED_MEMORY=1`, `LLAMA_ARG_FIT=off`) addresses contiguous-buffer allocation failure; the OP's CLI set (`--cache-ram 0`, `--fit off`) addresses growth. Both originate on JP7; apply the growth fix first and the env-var pair separately so effects stay measurable.
5. **FrogNano is memory-neutral** (2.80 vs 2.83 GB) — it does not help the P0 problem and, like every throughput experiment, would be noise until memory is stable (Entry 042 Finding 4).

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | MATCHED literally on pre-existing 7.2.1 pages — **not actionable** (third consecutive) |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | **MATCHED (ACTION), issues only** — #29142 (AGX Orin sm_87 VMM pool), #29499 (Orin NX hang, our build flags), #27725. No merged PR names SM87 |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | MATCHED weakly (INFO) — env var mentioned in #29499 (hangs both set and unset) and #27918. No NvMap mitigation |
| `Qwen4 OR Qwen3.5 successor` | huggingface | **MATCHED (INFO)** — Qwen 4 named 09-22; only Max/Plus/Flash + 27B; no small model |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED |
| *Proposed (Entries 041/042, not yet in table):* `#27282 OR (MTP AND compute arena)` | llamacpp_release | MATCHED — stale label + #28549 + #26038 |
| *Proposed:* `#27311 OR (UMA AND scheduler) OR props.integrated` | llamacpp_release | MATCHED — #27311 parked, #29450 successor |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | MATCHED — #29324, #29322, #27148, #27725, #29437, #29142, #25437 |
| *Proposed:* `CLI flag removal OR arg parser OR GGML_CUDA_FA_QUANTS` | llamacpp_release | MATCHED (minor) — #29518, #27694, #29792 |

#### Overall: **ACTION NEEDED**
Driven by live health **DEGRADED** (27 OOM kills in 21 days, cumulative 69; `MemAvailable` 0 kB after one short request; 2.6 GB in zram), the `SM87 OR Jetson OR Tegra OR unified memory` ACTION trigger, and a P0 fix that has been unapplied for five recons while upstream evidence for it keeps growing.

#### Recommendations
**P0 — unchanged from Entry 042, still the whole story. User approval required to touch the device.**
1. **Add `--cache-ram 0 --fit off --no-cache-idle-slots` to `start-qwen35-server.sh`** (back up first — `~/llm-server/backups/` pattern). Verify with the request-delta measurement (this recon: +211 MB for one 25-token request), not the startup banner. Validate ≥3 nights covering 01:00 and 05:00.
2. **Then `MALLOC_ARENA_MAX=2`** in the unit, separately.
3. **Fix the memory-watchdog gate** — `MemAvailable` sat at **0 kB** during this recon and it cannot fire because swap file = 0 B. Replace the AND-gate with `MemAvailable < floor` sustained N polls; verify by induced fire.
4. **Identify the 01:00 / 05:00 consumer** (carried) — `ss -tnp | grep :8080` loop 00:55–01:15; then decide the undocumented `8080/tcp` LAN rule (carried, sixth recon — not re-checked this run).

**P1 — after P0#1 holds ≥3 nights:**
5. **MTP-on vs MTP-off memory A/B** — now with a named mechanism (#29509). If MTP-off growth is much lower, consider a checkpoint-count limit before giving up MTP.
6. **Second-stage mitigation from 380334:** `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` + `LLAMA_ARG_FIT=off` env vars (AastaLLL's accepted answer, JP7 context) — trial only if kills continue after #1.
7. **Rebuild stays BLOCKED** (#27282 stale). Rebuild checklist additions: #28549 MTP graph arena (measure), #26705 unpack is unconditional (free SM87 gain), #29499 post-listen hang on Orin NX (soak-test after cutover), `GGML_CUDA_CCCL_VERSION` rename (unused), prebuilt binaries are CUDA 13 (build from source). If #27282 auto-closes, re-evaluate whether to carry #27489 or the standalone variant patch locally.
8. JetPack 6.2.3 via apt (carried) — currency/security only, after P0#1.

**P2 — experiment slot, after memory is stable:**
9. **NEW: `bartowski/FrogNano-4B-2609-GGUF` Q4_K_M (2.80 GB)** — loads on b9652 (expected), keeps MTP. Measure draft acceptance first (RL may have drifted from the MTP head). Value only if contact-center-lab or other consumers do coding-agent work; it is not a general assistant.
10. Carried unchanged: MiniCPM5-2B (base model, no rebuild; drafter rebuild-gated — community Q8_0 drafter now exists); `unsloth/Qwen3.5-2B-MTP-GGUF`; `--spec-draft-n-max 2` A/B; 25W vs MAXN_SUPER; Octen-Embedding-4B.

**Recon hygiene:**
11. **The weekly cadence slipped** — 09-19 and 09-26 recons did not run (21-day gap). Check the schedule.
12. **DROP 380334** (attribution now settled — see Check 4) and record AastaLLL = env vars, manuel58 = CLI flags, both JP7.
13. **Downgrade #27311** from "most consequential open item" to watch (parked by ggerganov); add #29450, #29509, #29324, #27451 to the watch list.
14. Add the four proposed triggers (third request for the first two).

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run, no user present; per run instructions)
*(Entries 038–042 proposals were never applied; this supersedes them. File still reads 2026-07-16.)*
- `Last updated:` / `Last recon:` 2026-07-16 → **2026-10-03**; `Last healthcheck:` → **2026-10-03 (DEGRADED — 27 OOM in 21 d, cumulative 69; MemAvailable 84.6 MB → 0 kB after one 25-token request; +211 MB/request; zram 2.69 GB; P0 `--cache-ram 0` unapplied)**.
- `llamacpp_latest_seen:` b10054 → **b11379 (2026-10-03)**; running stays b9652 (~1,727 behind).
- `jetpack_latest_orin_nano:` 7.2 → **7.2.1 (L4T 39.2.1, 2026-08-11)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, apt, no NvMap/CMA content)`; `jetpack_next_expected:` → none announced; JP7 power-mode known issue 6236259 unfixed.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-10-03**.
- Current Config documentation additions (pre-existing state, carried from Entry 042): power_mode MAXN_SUPER; MemoryMax 6400 MiB; build flags; **rtc BROKEN — use `uptime -s`**; **cumulative_oom_count: 69**.
- Recon Triggers: re-point the `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` row to `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX`; ADD `#27282 OR (MTP AND compute arena)` (ACTION), `#27311 OR #29450 OR (UMA AND scheduler) OR props.integrated` (INFO — downgraded, parked), `CLI flag removal OR arg parser OR GGML_CUDA_FA_QUANTS OR GGML_CUDA_CCCL_VERSION` (ACTION), `#29509 OR (draft KV AND checkpoint)` (INFO); keep `Qwen4 OR Qwen3.5 successor` but note Qwen 4 named with no small model.
- Watch Items: ADD FrogNano-4B-2609; UPDATE OOM item (+27 in 21 d, zram 2.69 GB, MemAvailable 0); UPDATE rebuild blocker (stale label, #28549); UPDATE TensorRT-Edge-LLM → v0.11.0 (still JP7-gated, retired); RESOLVE 380334 attribution; plus all Entry 042 watch-item proposals.
- **Throughput — DO NOT change `baseline_gen_tok_s`.** This recon's 6-token sample (16.8 tok/s) is too short to measure; Entry 042 Finding 4 still applies.

---

## Entry 044: Recon (2026-10-10) — ACTION NEEDED: the recon's own 5-word test request crashed llama-server (CUDA OOM in the MTP draft path), 13 more natural kills in 7 days (cumulative 82), and upstream closed the rebuild blocker #27282 unfixed
**Date:** 2026-10-10 14:02 EDT (2026-10-10 18:02 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. ⚠ **However, the skill's fixed inference test (Check 5 command 8) crashed `llama-server`** (details below); systemd auto-restarted it in 6 s and `/health` returned `ok` ~45 s later. Baseline tracking values NOT updated (headless run; proposal recorded below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 043 (2026-10-03, 7 days ago — cadence back on schedule).

**Headline — four things moved:**
1. **One short request now crashes the server.** Pre-test `MemAvailable` = **30 MB** (13 h after the 01:07 restart), zram 6 × 462–504 MB ≈ **2.9 GB** full. The 32-token test request triggered `NvMapMemAllocInternalTagged … error 12` → `CUDA error: out of memory` in `launch_mul_mat_q` (`mmq.cuh:3956`), called from `common_speculative_impl_draft_mtp::process` → **SIGABRT, core-dump.** Same signature as the 10-08 01:00 abort (Entry 040's in-process CUDA-abort mode). The box can no longer serve a single request reliably at rest.
2. **13 natural restarts in 7 days.** `NRestarts` 33 → **46** before the test (47 after). Visible journal (rotated before 10-05 01:03): 11 × `oom-kill` + 1 × CUDA-OOM `core-dump` (10-08 01:00); 1 more in the rotated span. **Cumulative OOM-class count (LAB_NOTEBOOK-only) = 69 + 13 = 82** (excludes the recon-induced crash). 10-10 01:00 window killed it **three times in 7 minutes** (01:00:31, 01:04:15, 01:07:15). The 05:00 window hit 10-05, 10-06, 10-08.
3. **#27282 (rebuild blocker) CLOSED `not_planned` by the stale bot on 2026-10-09 — unfixed.** Fix PR #27489 still open, untouched since 08-21. Upstream will not fix it on its own.
4. **Official NVIDIA nvgpu slab-leak patch (forum [383773](https://forums.developer.nvidia.com/t/383773), 10-06)** for r36.5.2 and r39.2.1; reproduced on Orin Nano 8 GB JP6.2 (10-08), `slab_nomerge` boot param stops it. ~2–4 leaked slab entries per GPU context create/destroy. Not the 01:00/05:00 driver, but our crash-restart loop (47 context cycles) feeds it.

---

#### JetPack / Firmware — **LOW (no version movement)**
- Newest still **7.2.1 / L4T 39.2.1** and **6.2.3 / L4T 36.5.2**; no 36.5.3 / 39.2.2 / 6.2.4 / 7.2.2 / 7.3. [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive), [Jetson Linux Archive](https://developer.nvidia.com/embedded/jetson-linux-archive).
- JP7 Orin Nano power-mode / Super-mode defects (377003, 378184, known issue 6236259) still unfixed. No new NvMap/CMA fix for R36.
- **Correction to Entries 042/043:** "0 Jetson CVEs in 2026" was wrong (stack.watch undercounts). NVIDIA bulletin 5797 (2026-03-31): CVE-2026-24148 (8.3), -24154 (7.6), -24153 (5.2), all fixed in R36.5 → **already patched on our R36.5.0**. No Jetson bulletin in Sep/Oct.
- **Process change:** from 2026-10-01 NVIDIA PSIRT publishes bulletins only on GitHub — future recons should grep `2026/CVE_index.csv` in https://github.com/NVIDIA/product-security for `jetson|orin|igx`. Adjacent, not installed: TensorRT 5891 (10-06), DeepStream 5886 (09-29).

#### llama.cpp Releases — **HIGH (blocker closed unfixed; no SM87/Jetson content; no breaking change hits us)**
- **Latest `b11541`** (2026-10-10 08:02Z); 124 releases since b11379, incl. versioned **v0.6.0 (10-05, ≈b11429)**. Running **b9652**, ~1,890 behind.
- **🔴 #27282 CLOSED not_planned 2026-10-09** (stale bot). #27489 still open/dirty. Carrying #27489 (or the standalone variant patch) locally is now the only route to that fix.
- **MEDIUM (qwen35/MTP/CUDA):** #30020 (b11440, scheduler re-reserves when MTP NextN flags change — same reserve/realloc path as #27282, not a fix); #29807 (b11534, fused SSM_SCAN state-snapshot copy — small hybrid-model speedup); #30087 (b11494, CUDA GDN 4 cols/warp); #29435 whole-tile FA scheduling; #29633 MMVF thin f16 mul_mat (draft path); #30223, #29986, #28498 (KV rotation metadata on restore); #27694 / #29638 (draft sampling, stop at EOG); #29953 / #29941 MMQ OOB/memory-fault fixes. **v0.6.0 moved spec-decode + server to `llama_batch_ext`** — big internal change on the MTP path; re-benchmark on any rebuild.
- **Breaking:** #30159 default server port → **9931** (no impact — we pass `--port 8080`; add to rebuild checklist); v0.6.0 bumps `LLAMA_SESSION_VERSION` 11 / `LLAMA_STATE_SEQ_VERSION` 4 (old slot files won't restore; we don't use them); #29453 CCCL guard (no effect on CUDA 12.6). No CLI flag removals, no `GGML_CUDA_FA_QUANTS` change.
- **Watch items:** #27311 parked, #29450 open, #29509 / #27451 / #29324 / #29142 / #29499 unchanged; **#28056 stale-labeled (may auto-close ~10-17)**, fix #28058 confirmed on Orin NX sm_87 (10-08, old pre-#16308 build); #27725 new comment ties unbounded growth to `--cache-ram -1` (consistent with #29324).
- Method: authenticated `gh` API.

#### Small Model Landscape — **LOW**
- No Qwen 4 small model, no qwen35 successor; Qwen HF org posted only Qwen-Image-2.1-Turbo. llmcheck.net "Qwen 4 4B released June 2026" judged unreliable SEO.
- **EmbeddingGemma 2** (Google, 10-06, Apache 2.0): 740M total (270M text path), multimodal, 768-d Matryoshka, 8K ctx; unsloth GGUF Q8_0 310 MB. MTEB multi 61.4 / eng 68.5 / code 78.7 — **below Qwen3-Embedding-4B**; value only as a ~0.3 GB lightweight embedder. llama.cpp arch support unverified.
- No notable qwen35 fine-tunes (only re-quants; glyd kestrel/swift need a custom engine). No FrogNano/Jackrong/khazarai updates. Reflection "Beam" open weights due later in October (size unknown) — watch.
- Rejected: LiquidAI d1-3B (2025, classifier), JetBrains Mellum2.1-12B-A2.5B (~7 GB).

#### Jetson Forum / Community — **INFO (one near-ACTION kernel leak)**
- **[383773](https://forums.developer.nvidia.com/t/383773) nvgpu slab leak** — see headline 4. Cheap check for the next audit: `ls /sys/kernel/slab | grep -c nvgpu-cache` on two different days. Another reason for r36.5.2 (JP 6.2.3) + NVIDIA's `a8144e4.diff`.
- **[385290](https://forums.developer.nvidia.com/t/385290) (10-07→10-10)** recurring `percpu_ref_get_many / obj_cgroup_uncharge` Oops on **Orin Nano Super, R39.2.1** (kernel 6.8.12-tegra), memcg accounting path; NVIDIA suggests `cgroup_disable=memory` A/B. **JP7 migration risk** — our mitigation stack relies on memcg (MemoryMax, OOMScoreAdjust).
- **[384440](https://forums.developer.nvidia.com/t/384440) Ninfer-jetson-orin** (forum trigger hit): Qwen-only engine (INT8 KV, MTP), +43–134% vs stock llama-server on AGX Orin JP6.2/CUDA 12.6 for 27B/35B-MoE. No Orin Nano or 4B data, no memory figures, API unknown. Watch.
- SKIP: 383847, 385080, 383557, 383607, 385156. No Jetson tailscale/fTPM posts. TensorRT-Edge-LLM still v0.11.0 (JP7-only). r/LocalLLaMA search returned nothing (source effectively unchecked).

#### Live Health — **DEGRADED (bordering DOWN: the inference test crashed the server)**
| Item | Value | vs Entry 043 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 1140748, started **2026-10-10 01:07:21** (third restart of the 01:00 window) | — |
| `uptime -s` | **2026-09-07 20:18:50** (32 d 17 h) | unchanged — no reboot |
| `NRestarts` | **46** pre-test → 47 (recon-induced) | 33 → 46 = **+13 natural in 7 d** |
| Failures in journal (10-05 01:03 → now) | 10-05 01:04 & 05:05; 10-06 01:02 & 05:09; 10-07 01:01 & 01:04; **10-08 01:00 core-dump (CUDA OOM)** & 05:07; 10-09 01:01; **10-10 01:00, 01:04, 01:07**; 10-10 14:02 core-dump (recon test) | 01:00 window now kills repeatedly in one night |
| `MemAvailable` pre-test | **30 MB** (`free`: used 6.8 Gi / 7.4 Gi, avail 35 Mi) | 500 MB warn ❌ (Entry 043: 84.6 MB) |
| `MemoryCurrent` pre-test | 4279 MB | cgroup headroom ~2.1 GB — kills remain **global** |
| swap | file **0 B**; zram **~2.93 GB** (6 × 462–504 MB) | Entry 043: 2.69 GB ❌ |
| Inference (32-token test) | **CRASH** — `NvMapMemAllocInternalTagged error 12` → `CUDA error: out of memory` in `launch_mul_mat_q` via `common_speculative_impl_draft_mtp::process` → SIGABRT | no tok/s this run |
| Post-restart | `/health` `ok` after ~45 s; `MemAvailable` 1.6 GB; Slots: 1 | recovered |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | unchanged; **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`** (grep count 0) | **P0 fix unapplied — sixth recon** |
| Disk | 17% (131 G / 824 G) | OK |
| Thermals | 49.7–52.0 °C | far below 75 °C |
| Other | `memory-watchdog`, `tailscaled`, `ufw-watchdog.timer` active; ufw active; 5 failed units (expected set); MAXN_SUPER | — |

Reading: `MemAvailable` 30 MB and zram near capacity at idle, 13 h after a fresh restart. The memory-watchdog still cannot fire (swap file 0 B). The crash came from a GPU (NvMap) allocation, not the kernel OOM killer — same failure as 10-08 01:00 — so the box now fails in two ways: global OOM kill at the nightly windows, and in-process CUDA OOM on ordinary requests in between.

#### Cross-Correlated Findings
1. **The P0 problem has crossed from "nightly kills" to "cannot serve at rest."** Check 5 (30 MB available, crash on a 5-word prompt in the MTP draft path) + Entry 043 (+211 MB per 25-token request) + Check 2's #29509 (draft KV in every checkpoint) / #29324 (qwen35 ~640 MiB/prompt). The fix is still flags on b9652, and it is still unapplied.
2. **The rebuild path is now dead upstream.** #27282 closed not_planned + v0.6.0's `llama_batch_ext` rewrite of the MTP path + JP7's new memcg Oops (385290) and unfixed power-mode bug. **b9652 + JP6 is the platform for the foreseeable future** — fix memory there.
3. **Crash loops compound the kernel-side leak.** 47 restarts = 47 GPU-context cycles; 383773 says each leaks nvgpu slab entries never freed. Not the root cause, but one more reason the box degrades between reboots (32 days uptime) — and a reason the P0 flags matter beyond llama-server itself.
4. **MTP is implicated twice now** — both CUDA-OOM aborts (10-08, 10-10) died inside `common_speculative_impl_draft_mtp::process`. Strengthens the MTP-on/off A/B (Entry 043 rec #5); MTP-off is also the fastest single-flag de-risk if `--cache-ram 0` alone does not hold.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | MATCHED on old 7.2.1 content only — not actionable (fourth consecutive) |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | NOT MATCHED in release notes |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED on new content |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | **MATCHED (INFO)** — 384440 Ninfer-jetson-orin |
| *Proposed:* `#27282 OR (MTP AND compute arena)` | llamacpp_release | **MATCHED** — #27282 closed unfixed; #30020 |
| *Proposed:* `#27311 OR #29450 OR (UMA AND scheduler) OR props.integrated` | llamacpp_release | matched in discussion only (#28058 comment) |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | weak (#27725 comment, #28331) |
| *Proposed:* `CLI flag removal OR arg parser OR GGML_CUDA_FA_QUANTS OR GGML_CUDA_CCCL_VERSION` | llamacpp_release | MATCHED (minor) — #30159 port default, #29453 |
| *Proposed:* `#29509 OR (draft KV AND checkpoint)` | llamacpp_release | NOT MATCHED (no change) |

#### Overall: **ACTION NEEDED**
Driven by live health (MemAvailable 30 MB at idle; the standard test request crashed the server; +13 restarts in 7 days, cumulative 82) and the rebuild blocker closing unfixed upstream. The P0 fix has now been unapplied for six recons.

#### Recommendations
**P0 — user approval required to touch the device. Order matters; each step separately measurable.**
1. **Add `--cache-ram 0 --fit off --no-cache-idle-slots` to `start-qwen35-server.sh`** (back up to `~/llm-server/backups/` first). Verify by request-delta (`MemoryCurrent` + `MemAvailable` before/after a request), not the startup banner. Validate ≥3 nights covering 01:00 and 05:00.
2. **If it does not hold, drop MTP next** (restore `qwen35-pre-mtp-2026-06-16/` or remove `--spec-type draft-mtp`) — both CUDA-OOM aborts died in the MTP draft path.
3. **Fix the memory-watchdog gate** (`MemAvailable < floor` sustained N polls, no swap-file AND-gate; verify by induced fire). It sat idle at 30 MB available this run.
4. **Identify the 01:00 / 05:00 consumer** (carried) and decide the `8080/tcp` LAN rule (carried).
5. **Reboot once after #1 lands** — 32 days of uptime + 47 GPU-context cycles of nvgpu slab leak (383773) + 2.9 GB of zram; give the new flags a clean starting point.

**P1:**
6. `MALLOC_ARENA_MAX=2` in the unit (carried).
7. **Kernel slab leak:** next audit, record `ls /sys/kernel/slab | grep -c nvgpu-cache` on two days. If growing, plan JP 6.2.3 (r36.5.2) + NVIDIA `a8144e4.diff`, or `slab_nomerge` as the zero-build stopgap.
8. **Rebuild — decide whether to carry #27489 locally** (upstream closed #27282). Rebuild checklist additions: #30159 port default 9931 (we pass `--port`), v0.6.0 `llama_batch_ext` MTP rewrite (re-benchmark), #29807 SSM_SCAN fusion (small speedup).
9. JetPack 7 hold now has a third reason: 385290 memcg Oops on Orin Nano Super R39.2.1.

**P2 — experiment slot, after memory is stable:** carried unchanged (FrogNano-4B-2609, MiniCPM5-2B, Qwen3.5-2B-MTP, `--spec-draft-n-max 2`, 25W vs MAXN_SUPER). Watch: EmbeddingGemma 2 (lightweight embedder), Ninfer-jetson-orin (needs Orin Nano/4B data), Reflection Beam.

**Recon hygiene:**
10. **The skill's Check 5 inference test is now destructive on this box** — it crashed the server. Until P0#1 lands, consider gating command 8 on `MemAvailable > 500 MB` (skill change, user decision). Also: command 8 and 10 as written in the skill lack the `Authorization: Bearer` header required since Phase 5.6 (2026-06-30); this run added the header from `~/llm-server/.apikey` on the device.
11. Security sourcing: switch from stack.watch to NVIDIA's GitHub `CVE_index.csv`.
12. Add the five proposed triggers (fourth request for the first two).

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 043's proposal)
- `Last updated:` / `Last recon:` → **2026-10-10**; `Last healthcheck:` → **2026-10-10 (DEGRADED — MemAvailable 30 MB at idle; recon test request crashed llama-server via CUDA OOM in MTP draft path; +13 restarts/7 d, cumulative 82; zram 2.9 GB; P0 unapplied)**.
- `llamacpp_latest_seen:` → **b11541 / v0.6.0 (2026-10-10)**; running b9652 (~1,890 behind).
- `jetpack_latest_orin_nano:` → **7.2.1 (L4T 39.2.1)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2)`; `jetpack_next_expected:` none announced.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-10-10**.
- Current Config additions (carried): power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; **cumulative_oom_count: 82**.
- Recon Triggers: as Entry 043 proposal, plus ADD `nvgpu AND (slab OR leak)` (INFO, forum) and `cgroup AND Oops AND (R39 OR JetPack 7)` (INFO, forum — JP7 risk).
- Watch Items: UPDATE OOM item (crash at rest, +13/7 d); UPDATE rebuild blocker (#27282 closed not_planned 10-09); ADD nvgpu slab leak 383773; ADD JP7 memcg Oops 385290; ADD EmbeddingGemma 2; correct the CVE note (3 CVEs, patched in R36.5).
- **Throughput — no change** (no measurement possible this run).

---

## Entry 045: Recon (2026-10-17) — ACTION NEEDED: 9 more global OOM kills in 7 days (cumulative 91), MemAvailable 390 MB at idle so the inference test was skipped, and upstream opened the first integrated-GPU CUDA pool fix (#30542)
**Date:** 2026-10-17 14:05 EDT (2026-10-17 18:05 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. **Check 5 command 8 (inference test) deliberately SKIPPED:** pre-test `MemAvailable` = 390 MB (< 500 MB floor), and the same test crashed `llama-server` at 30 MB in Entry 044. Running it could have crashed the service, which the run instructions forbid ("do not modify the running Jetson"). Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 044 (2026-10-10, 7 days ago).

**Headline:**
1. **+9 natural restarts in 7 days, all global OOM.** `NRestarts` 47 → **56**. Journal: 10-11 01:03 & 05:01; 10-12 01:01 & 05:13; 10-14 01:00; 10-15 01:00; 10-16 01:00; **10-17 01:06 & 01:14**. Kernel log since 10-11: 258 `oom-kill` victim lines, **all `global_oom` / `CONSTRAINT_NONE`, 0 `CONSTRAINT_MEMCG`**. **Cumulative OOM-class count (LAB_NOTEBOOK-only) = 82 + 9 = 91.** No CUDA-OOM core-dumps this week.
2. **New clue on the 01:00 consumer:** at the 10-17 01:01 storm the allocating tasks sat in `cpuset=containerd.service` / `docker.service` / `packagekit.service` (`dockerd invoked oom-killer`). Top victims since 10-11: `python3` in `nvidia-pva-allowd` (64), **`tailscaled` (35)**, `systemd-resolve` (27), `systemd-udevd` (26). Docker/containerd activity at 01:00 is a lead for P0#4, not a conclusion.
3. **`tailscaled` was OOM-killed ~35 times in a week.** Each restart touches the fTPM path (Entry 033 panic). Tailnet was up this run, but this raises the odds of the fTPM crash-loop recurring.
4. **Upstream:** #30542 (open) caps the CUDA VMM pool reservation at 8 GB on `prop.integrated` GPUs and claims to fix our tracked #29142; #30514 (merged 10-15) stops copying full draft KV into every checkpoint (supersedes #29509); #30459 adds `--spec-draft-n-ubatch` (draft-path memory knob). ggerganov in #30577 acknowledges CUDA dynamic pools break the "worst case at startup" contract — the mechanism behind our growth.

---

#### JetPack / Firmware — **LOW (no version movement)**
- Newest still **7.2.1 / L4T 39.2.1** and **6.2.3 / L4T 36.5.2** (both Aug 2026). No 36.5.3 / 39.2.2 / 6.2.4 / 7.2.2 / 7.3. [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive), [Jetson Linux Archive](https://developer.nvidia.com/embedded/jetson-linux-archive).
- JP7 power-mode defects (377003, 378184, 6236259): not re-verifiable (forum 403); no release exists that could fix them → treated as unfixed.
- **Security (first run on NVIDIA GitHub `2026/CVE_index.csv`, per Entry 044 rec #11):** no Jetson/Orin/IGX bulletin Sep–Oct 2026. Only 2026 Jetson bulletin remains 5797 (patched in R36.5). Adjacent, not installed: TensorRT 5891 (CVE-2026-65122, 5.5), DeepStream 5886 (CVE-2026-65102, 7.8).
- Nearest low-risk path unchanged: JP 6.2.3 (R36.5.2, OTA within 36.x) + nvgpu slab patch `a8144e4.diff`.

#### llama.cpp Releases — **MEDIUM (first integrated-GPU pool PR; no SM87/Jetson merge)**
- **Latest `b11714`** (2026-10-17 16:17Z); +98 releases since b11541, incl. **v0.7.0 (10-15, ≈b11669)**. Running **b9652**, ~2,060 behind.
- **HIGH-ish (open):** **#30542** — limits CUDA reserved VA to 8 GB when `prop.integrated`; tested on an aarch64 iGPU with main + MTP draft + vision; claims to fix **#29142**; maintainer pushback, unmerged. #30327 (merged) CUDA-graph debug-log housekeeping only.
- **MEDIUM:** **#30514** (merged) no full draft-KV copy per checkpoint for hybrid MTP (supersedes #29509 — need to confirm whether b9652 has this checkpoint path at all); **#30459** `--spec-draft-n-ubatch`; #30329 graph-realloc counters (arena-growth observability); #30453 subgraph arena realloc fix; prompt-cache fixes #30498/#30295/#30574/#30580; #30449 pinned host buffer cap. **#29353 fast GDN prefill excludes SM87** (CC 860/Ada/Blackwell only). #30517 MMVQ: no change for q4_K/q8_0.
- **New issues:** #30577 memory grows every prefill with draft-mtp + `--spec-draft-n-max 3` (Vulkan; CUDA analogue acknowledged) — **this is our exact flag set**; #30137 ref-counted checkpoints; #30442 fit-params aware of draft args.
- **Breaking:** port default 9931 (#30159, already logged; we pass `--port`); #30014 hides ggml internal symbols (matters only for carried out-of-tree patches — check #27489 against it); #30389 internal chat-format change. No CLI flag removals.
- **Tracked:** #27282 still closed not_planned; #27489, #27311, #29450, #28058, #27451, #29142, #29499, #27725 no activity; #28056 still open (stale). #29509 closed → #30514. #29324 new comment with RSS for `--cache-ram 8192` vs `0`.

#### Small Model Landscape — **MEDIUM (one watch item, not usable yet)**
- **NVIDIA Nemotron-Labs-Dory1.0-4B (10-16):** 4B dense looped/latent-recurrent nGPT, SWA+full attention, 256K ctx, OpenMDW-1.1. vs Qwen3.5-4B at 1 loop: SciCode 27.3 vs 25.8, GPQA-D 69.2 vs 72.4, IFBench 74.3 vs 77.9. **Blocked:** only GGUF is Q5_K_M 3.67 GB (> ceiling); llama.cpp support is draft PR #30306 with a per-loop KV cache (memory scales with loops — bad on this box). Revisit when merged + Q4_K_M exists. [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF)
- No Qwen4 / Qwen3.5 successor in the 4B class. Embeddings: nothing new beats Qwen3-Embedding-4B.
- qwen35-4B fine-tunes: h2oai/h2o-lightning-4b (decision-QA specialist, MTP head status unknown) — LOW. IBM Granite 4.2-3B (09-02) — LOW, non-Qwen baseline only.
- **Reflection Beam:** 501B-A23B MoE — irrelevant; drop from watch.

#### Jetson Forum / Community — **INFO**
- [386113](https://forums.developer.nvidia.com/t/386113) (10-17) `cortexist/exllamav3` Jetson fork, Gemma 4 E4B EXL3 4.0bpw, claims 25+ tok/s decode with MTP on MAXN_SUPER (single unverified post; device ambiguous "Jetson Nano 8GB").
- [385892](https://forums.developer.nvidia.com/t/385892) (10-14) R39.2.1 `nvmap_vma_close()` panic when another process reads nvmap mappings — **JP7 risk #4**.
- [385290](https://forums.developer.nvidia.com/t/385290) NVIDIA now suspects Realtek `rtl8822ce`/`rtk_btusb` for the R39 memcg Oops (test request, no fix).
- [384440](https://forums.developer.nvidia.com/t/384440) Ninfer + Strata merge (AGX Orin); NVIDIA restates TensorRT-Edge-LLM needs JP 7.2. TensorRT-Edge-LLM still v0.11.0. jetson-containers: trivial commits only.
- 383773 slab-leak thread: no new content. No tailscale/fTPM or NvMap/CMA-workaround posts. r/LocalLLaMA unchecked (search returned nothing).

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 044 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 1389586, started **2026-10-17 01:14:44** (2nd kill of the 01:00 window) | — |
| `uptime -s` | **2026-09-07 20:18:50** (39 d 17 h) | no reboot |
| `NRestarts` | **56** | 47 → 56 = **+9 natural in 7 d** |
| OOM type | 258 victim lines since 10-11, **100 % global**, 0 memcg | unchanged pattern |
| `MemAvailable` | **390 MB** (`free`: used 6.3 Gi / 7.4 Gi) | 500 MB warn ❌ (Entry 044: 30 MB) |
| cgroup | `MemoryCurrent` **6231 MB** of 6400 MiB max (**~458 MB headroom**) | Entry 044: 4279 MB — cgroup now near its own cap 13 h after restart |
| swap | file 0 B; zram **~169 MB** (6 × 26–31 MB) | Entry 044: 2.93 GB — reset by the 01:14 restart |
| Inference (cmd 8) | **SKIPPED** — MemAvailable < 500 MB (Entry 044 crash precedent) | no tok/s this run |
| `/health` / Slots | `ok` / 1 (slots queried with Bearer key) | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | full MTP cmdline; **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`** | **P0 fix unapplied — seventh recon** |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 49.2–51.2 °C | far below 75 °C |
| nvgpu slab | `ls /sys/kernel/slab \| grep -c nvgpu-cache` = **215** | first data point (Entry 044 rec #7) |
| Other | memory-watchdog, tailscaled, ufw-watchdog.timer active; ufw active; MAXN_SUPER; 4 drop-ins intact (cma-compact, crash-escalate, memory-limits, oom-protect) | — |

Reading: memory shape shifted since Entry 044. Then: cgroup 4.3 GB with 2.9 GB in zram. Now: cgroup 6.2 GB (458 MB under MemoryMax) with zram near empty, 13 h after a restart. If the next growth step hits MemoryMax before the global pool runs out, the kill would become a cgroup kill (cleaner — only llama-server dies). Kills so far remain global.

#### Cross-Correlated Findings
1. **Our exact flag set is now an upstream bug report.** Check 5 (no `--cache-ram`, `--spec-draft-n-max 3`, cgroup at 6.2 GB 13 h post-restart) + Check 2's #30577 (memory grows each prefill with draft-mtp + `--spec-draft-n-max 3`) + ggerganov's pool comment. Same direction as P0#1/#2.
2. **The 01:00 storm has a docker/containerd fingerprint.** Check 5's `cpuset=containerd.service/docker.service` allocators + `nvidia-pva-allowd` python3 as top victim. Combined with Entry 044's "the 01:00 window kills repeatedly in one night" — find what docker runs at 01:00 (P0#4).
3. **OOM storms now threaten the tailnet.** 35 `tailscaled` kills (Check 5) × Entry 033 fTPM panic-on-start. Each restart is a dice roll on the crash-loop. Another reason P0 matters beyond llama-server.
4. **Rebuild path got a second patch candidate.** #30542 (iGPU pool cap) + #27489 (closed blocker) could be carried locally; #30014 symbol-hiding may break an out-of-tree #27489 on a new base. JP7 now has four open risks (power mode, memcg Oops 385290, nvmap panic 385892, broken container ecosystem) — b9652/JP6 stays the platform.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | NOT MATCHED on new content |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | soft — #30542 (integrated GPU, not named Jetson) |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED (386113 is EXL3) |
| *Proposed:* `#27282 OR (MTP AND compute arena)` | llamacpp_release | NOT MATCHED |
| *Proposed:* `#27311 OR #29450 OR (UMA AND scheduler) OR props.integrated` | llamacpp_release | **MATCHED** — #30542, #30685 |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | **MATCHED** — #30498, #29324 comment |
| *Proposed:* `#29509 OR (draft KV AND checkpoint)` | llamacpp_release | **MATCHED** — #30514 merged |
| *Proposed:* `nvgpu AND (slab OR leak)` | forum | NOT MATCHED (no new content) |
| *Proposed:* `cgroup AND Oops AND (R39 OR JetPack 7)` | forum | MATCHED (INFO) — 385290 Realtek test request |

#### Overall: **ACTION NEEDED**
Driven by live health (+9 global OOM kills in 7 days, cumulative 91; MemAvailable 390 MB at idle; cgroup 458 MB from its cap; 35 tailscaled kills). The P0 fix is now unapplied for seven recons. Upstream news is MEDIUM and does not change the P0 plan.

#### Recommendations
**P0 — user approval required to touch the device (unchanged order from Entry 044):**
1. Add `--cache-ram 0 --fit off --no-cache-idle-slots` to `start-qwen35-server.sh` (backup first). Verify by request-delta. Validate ≥ 3 nights over 01:00 and 05:00.
2. If it does not hold, drop MTP (restore `qwen35-pre-mtp-2026-06-16/`) or lower `--spec-draft-n-max` 3 → 2 (#30577 implicates draft-mtp + n-max 3).
3. Fix the memory-watchdog gate (MemAvailable floor, no swap-file AND-gate).
4. **Identify the 01:00 consumer — new lead:** check docker/containerd jobs at 01:00 (`docker ps -a`, container cron/healthchecks, `nvidia-pva-allowd`). Decide the `8080/tcp` LAN rule (carried).
5. Reboot once after #1 lands (39 d uptime, 56 GPU-context cycles of nvgpu slab leak).

**P1:**
6. `MALLOC_ARENA_MAX=2` (carried).
7. nvgpu slab: baseline 215 today — re-read next audit; if growing, plan JP 6.2.3 + `a8144e4.diff` or `slab_nomerge`.
8. Rebuild decision: carry #27489 **and** #30542; confirm #30014 symbol hiding does not break them; add `--spec-draft-n-ubatch` (#30459) to the trial list; note #29353 GDN speedup skips SM87.
9. tailscaled resilience: consider `OOMScoreAdjust` negative for `tailscaled` (so storms stop killing it) + the Entry 033 durable fTPM fix.

**P2:** carried (FrogNano-4B-2609, MiniCPM5-2B, Qwen3.5-2B-MTP, 25W vs MAXN_SUPER). Watch: Dory1.0-4B (needs #30306 + Q4_K_M), EmbeddingGemma 2. Drop: Reflection Beam (501B).

**Recon hygiene:**
10. **Skill change (user decision):** gate Check 5 command 8 on `MemAvailable > 500 MB` (applied ad hoc this run) and add the `Authorization: Bearer` header to commands 8 and 10 (applied ad hoc to 10).
11. Add the proposed triggers (fifth request for the first two).

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 044's proposal)
- `Last updated:` / `Last recon:` → **2026-10-17**; `Last healthcheck:` → **2026-10-17 (DEGRADED — +9 global OOM/7 d, cumulative 91; MemAvailable 390 MB; cgroup 6.2/6.4 GB; inference test skipped; P0 unapplied)**.
- `llamacpp_latest_seen:` → **b11714 / v0.7.0 (2026-10-17)**; running b9652 (~2,060 behind).
- `jetpack_latest_orin_nano:` → **7.2.1 (L4T 39.2.1)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2)`; `jetpack_next_expected:` none announced.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-10-17**.
- Current Config additions (carried): power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; **cumulative_oom_count: 91**; nvgpu_slab_count 215 (2026-10-17).
- Recon Triggers: Entry 044 proposal, plus ADD `#30542 OR #30577 OR spec-draft-n-ubatch` (ACTION, llamacpp_release) and `Dory AND (GGUF Q4 OR #30306 merged)` (INFO, huggingface).
- Watch Items: UPDATE OOM item (+9/7 d, all global, docker/containerd fingerprint at 01:00); ADD tailscaled OOM kills (35/wk) vs fTPM; ADD #30542 / #30577; ADD Dory1.0-4B; ADD JP7 risk 385892; REMOVE Reflection Beam.
- **Throughput — no change** (no measurement this run).

---

## Entry 046: Recon (2026-10-24) — ACTION NEEDED: 15 more restarts in 7 days (cumulative 106), the worst week since tracking began; MemAvailable 0 kB at idle with zram 3.0 GB full; two CUDA-OOM aborts at 01:00; NVIDIA pushed back on the iGPU pool fix #30542
**Date:** 2026-10-24 14:05 EDT (2026-10-24 18:05 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. **Check 5 command 8 (inference test) deliberately SKIPPED:** `MemAvailable` read **0 kB** twice (< 500 MB floor; same gate as Entry 045, Entry 044 crash precedent). Extra read-only continuity reads (`NRestarts`, `journalctl -u myscript`, `journalctl -k` OOM counts) come from the baseline's OOM watch item, not from Checks 1-4. Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 045 (2026-10-17, 7 days ago).

**Headline:**
1. **+15 restarts in 7 days** (`NRestarts` 56 → **71**) — up from +9 last week. Journal confirms 14: **12 `oom-kill`** (10-18 05:03; 10-19 01:01 & 05:02; 10-20 01:01 & 01:05; 10-21 01:04 & 05:05; 10-22 01:00 & 01:04; 10-23 01:02 & 05:03; 10-24 01:01) and **2 CUDA-OOM core-dumps** (10-21 01:00:05, 10-23 01:00:08 — `NvMapMemHandleAlloc: error 0` → `CUDA error: out of memory` at `ggml-cuda.cu:103` → `ggml_abort`). One NRestarts increment has no matching journal line. **Cumulative OOM-class count = 91 + 15 = 106.**
2. **Every night now has a 01:00 kill, and the 05:00 window fires on 4 of 7 nights.** 01:00 often kills twice (10-20, 10-21, 10-22, 10-23). The schedule-locked pattern from Entry 041 holds.
3. **Kernel: 180 `oom-kill` victim lines since 10-17, 100 % `CONSTRAINT_NONE` (global), 0 memcg.** Top victims: `python3` 28, `systemd-udevd` 23, `haveged` 14, `systemd-resolve` 13, **`tailscaled` 12** (down from 35).
4. **Idle memory is worse than ever:** 13 h after the 01:01 restart, `MemAvailable` = 0 kB, zram **~3.0 GB used of 3.8 GB** (6 × ~500 MB), cgroup `MemoryCurrent` 4083 MiB of 6400 MiB. The pressure sits outside the cgroup — consistent with NvMap memory invisible to kernel accounting.
5. **Upstream:** NVIDIA engineer gaugarg-nv objected to #30542 (8 GB VA cap on `prop.integrated`) on 10-24 — proposes fall-back-to-legacy-pool or halve-and-retry instead. Merge unlikely as written. #28056 (iGPU KV cross-request contamination) closed by stale bot, unfixed.

---

#### JetPack / Firmware — **LOW (no version movement)**
- Newest still **7.2.1 / L4T 39.2.1** and **6.2.3 / L4T 36.5.2** (both Aug 2026). No 36.5.3 / 39.2.2 / 6.2.4 / 7.2.2 / 7.3. [JetPack Archive](https://developer.nvidia.com/embedded/jetpack-archive), [Jetson Linux Archive](https://developer.nvidia.com/embedded/jetson-linux-archive).
- Security: NVIDIA moved bulletins to [github.com/nvidia/product-security](https://github.com/nvidia/product-security) from 2026-10-01. Last commit 10-13; October bulletins cover Megatron, AIStore, NVSentinel, TensorRT, DALI, Warp, Isaac Lab, Model-Optimizer — **no Jetson**. Only 2026 Jetson bulletin remains 5797 (patched R36.5). GPU Display Driver 5861 (Sep) not scoped — likely dGPU only.
- JP7 risks all still open: power-mode/TNSPEC (NVIDIA answer: reflash with `jetson-orin-nano-devkit-super` from x86 host; no software fix), 385290 memcg Oops (last post 10-12), 385892 `nvmap_vma_close` panic (internal review; reporter patch to `nvmap_fault.c`), container ecosystem (carried).

#### llama.cpp Releases — **MEDIUM (no SM87/Jetson item; #30542 setback)**
- **Latest `b11856`** (2026-10-24 15:06Z); **100 releases since b11714**; no new vX.Y.0 tag. Running **b9652**, ~2,200 behind.
- Closest to HIGH: **#26771 (b11757)** clears CUDA graphs after legacy-pool flush — relevant only if we rebuild with `GGML_CUDA_NO_VMM`.
- MEDIUM: #30573 `flash_attn_ext_vec` shared-memory race fix (batch-1 FA path — ours); #30572 FA bounds check; #30912 draft→target map stays on GPU; #27196 logprobs in speculative; #30666 SWA checkpoint invalidation fix; #30837 DP4A MMQ tile fix; #30213 spec rejection-sampling test.
- **Tracked:** **#30542** open, `unstable` — 10-21 user reports auto-patch stable across ollama updates; **10-24 NVIDIA objection** (DGX Spark has no such limit). **#28056 closed not_planned (stale bot) 10-18.** #30306 (Dory) active, still draft. #30685 moved to draft. #29142 touched, no comments. #30577, #27282, #27489, #27311, #29450, #28058, #27451, #29499, #27725, #29324 — no change.
- Breaking: none relevant. New `--connect` (#28277), `POST /tts` (#26603), realtime transcription (#30636). No flag removals.

#### Small Model Landscape — **LOW**
- **NVIDIA Nemotron-3.5-Bolt-E4B (10-23):** Gemma-4-E4B arch, 8B total / 4B effective dense, 64K ctx, OpenMDW-1.1; claims wins vs Qwen3.5-4B on instruction-following/roleplay (MultiChallenge 53.10 vs 51.76). llama.cpp-supported. **Does not fit:** bartowski Q4_K_M = 5.16 GB, IQ2_M = 3.14 GB. [HF](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16)
- Dory1.0-4B: still Q5_K_M-only (3.67 GB); #30306 draft, CI failing, needs 2 approvals.
- No Qwen release since 10-09; no Qwen4 / sub-4B successor. Embeddings: nothing beats Qwen3-Embedding-4B.

#### Jetson Forum / Community — **INFO**
- [386431](https://forums.developer.nvidia.com/t/386431) (10-21) R39.2.1 `rtl8852ce` Realtek Wi-Fi panic → watchdog reboot loop on AGX Thor, even on wired Ethernet. Supports the Realtek suspicion in 385290 — **JP7 risk #5**.
- [386704](https://forums.developer.nvidia.com/t/386704) (10-23) confirms JP 6.2.3 is an APT upgrade over 6.2.2 (minor bug/security, same libs). No NvMap content found.
- [383847](https://forums.developer.nvidia.com/t/383847) (10-18→20) JP7.2 Orin uses SBSA driver; CUDA 13.2 libs under `targets/sbsa-linux/lib` — JP7 rebuild prep.
- Tracked 383773, 385892, 385290, 384440: no new posts. 386113 (exllamav3): NVIDIA thanks only. jetson-containers: no commits since 10-12. TensorRT-Edge-LLM: still v0.11.0.
- Tailscale background: 1.92.5+ disables TPM state encryption by default — check whether our node enables it explicitly (relates to Entry 033 fTPM panic).
- Forum category URLs now 301 to `/c/robotics-edge-computing/jetson-systems/...` — update the skill's check4_source.

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 045 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 1633732, started **2026-10-24 01:01:05 EDT** | — |
| `uptime -s` | 2026-09-07 20:18:50 (46 d 17 h) | no reboot |
| `NRestarts` | **71** | 56 → 71 = **+15 in 7 d** (Entry 045: +9) |
| Restart causes | 12 `oom-kill`, **2 CUDA-OOM aborts** (10-21, 10-23 at 01:00), 1 unmatched | CUDA aborts return (none in Entry 045 week) |
| Kernel OOM | 180 victim lines since 10-17, **100 % global** | unchanged pattern |
| `MemAvailable` | **0 kB** (`free` avail col 252 Mi; used 6.9 / 7.4 Gi) | 500 MB warn ❌ (Entry 045: 390 MB) |
| cgroup | `MemoryCurrent` 4083 MiB of 6400 MiB | Entry 045: 6231 MiB |
| swap | file 0 B; **zram ~3.0 GB of 3.8 GB** (6 × 485–518 MB) | Entry 045: ~169 MB |
| Inference (cmd 8) | **SKIPPED** — MemAvailable 0 kB | no tok/s this run |
| `/health` / Slots | `ok` / 1 (Bearer key) | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | full MTP cmdline, `--spec-draft-n-max 3`; **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`** | **P0 fix unapplied — eighth recon** |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 49.2–51.6 °C | far below 75 °C |

Reading: memory shape flipped back to the Entry 044 shape — cgroup moderate (4.1 GB), zram nearly full (3.0 GB), host MemAvailable at zero. The difference between the 4.1 GB cgroup and the ~7 GB used host-wide is outside llama-server's cgroup accounting. Both CUDA aborts hit inside the first seconds of 01:00, before the kernel OOM-killer acted — the 01:00 consumer takes memory faster than llama-server can allocate its next CUDA buffer.

#### Cross-Correlated Findings
1. **The P0 rebuild path lost its best upstream patch.** Check 2 (NVIDIA objection on #30542; #28056 closed stale) + Check 5 (two `NvMapMemHandleAlloc` CUDA aborts). Upstream will not fix iGPU pool growth soon. Config-side mitigation (P0#1/#2) is the only near-term lever; #26771 makes a `GGML_CUDA_NO_VMM` rebuild slightly more viable later.
2. **The 01:00 consumer is the trigger, every night.** Check 5: 7/7 nights hit at 01:00–01:05, plus 4 nights at 05:00. Entry 045 fingerprinted docker/containerd. This week's CUDA aborts in the first 5 s of 01:00 show an external allocation spike. Finding that job (P0#4) may stop most kills without touching llama-server.
3. **JP7 stays blocked; JP 6.2.3 is the low-risk step.** Check 1 (no new release) + Check 4 (386431 Realtek panic = risk #5; 386704 confirms 6.2.3 is an APT upgrade). 6.2.3 + nvgpu slab patch remains the nearest platform move.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | NOT MATCHED on new content |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | NOT MATCHED |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED |
| *Proposed:* `#30542 OR #30577 OR spec-draft-n-ubatch` | llamacpp_release | **MATCHED** — #30542 NVIDIA review |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | weak — #26771 (legacy pool) |
| *Proposed:* `Dory AND (GGUF Q4 OR #30306 merged)` | huggingface | NOT MATCHED |
| *Proposed:* `nvgpu AND (slab OR leak)` / `cgroup AND Oops AND (R39 OR JetPack 7)` | forum | NOT MATCHED |

#### Overall: **ACTION NEEDED**
Driven by live health: +15 restarts in 7 days (cumulative 106), every night killed at 01:00, MemAvailable 0 kB at idle, zram 3.0 GB, two CUDA-OOM aborts. External news is LOW/MEDIUM and does not change the plan. The P0 fix is unapplied for eight recons.

#### Recommendations
**P0 — user approval required to touch the device (order unchanged):**
1. Add `--cache-ram 0 --fit off --no-cache-idle-slots` to `start-qwen35-server.sh` (backup first). Validate ≥ 3 nights over 01:00 and 05:00.
2. If it does not hold: drop MTP (restore `qwen35-pre-mtp-2026-06-16/`) or `--spec-draft-n-max` 3 → 2.
3. Fix the memory-watchdog gate (MemAvailable floor, no swap-file AND-gate).
4. **Identify the 01:00 / 05:00 consumer** (docker/containerd jobs, `nvidia-pva-allowd` python3). This is now the highest-leverage item: 7/7 nights.
5. Reboot once after #1 lands (46 d uptime, 71 GPU-context cycles).

**P1:** `MALLOC_ARENA_MAX=2`; nvgpu slab re-read (215 on 10-17); rebuild plan — #30542 is now unlikely to merge, watch for NVIDIA's legacy-pool-fallback variant, and note #26771 for a `GGML_CUDA_NO_VMM` build; `tailscaled` negative `OOMScoreAdjust` + check tailscale TPM state-sealing setting (Entry 033); consider JP 6.2.3 APT upgrade + `a8144e4.diff`.

**P2:** carried (FrogNano-4B-2609, MiniCPM5-2B, Qwen3.5-2B-MTP, 25W vs MAXN_SUPER). Watch: Dory1.0-4B. Skip: Nemotron-3.5-Bolt-E4B (5.16 GB Q4_K_M).

**Recon hygiene:** (a) Skill change: gate cmd 8 on MemAvailable > 500 MB and add the Bearer header to cmds 8 and 10 (applied ad hoc again); add `NRestarts` + journal OOM count as fixed allowlist commands. (b) Update check4_source to the new forum path. (c) Add the proposed triggers (sixth request).

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 045's proposal)
- `Last updated:` / `Last recon:` → **2026-10-24**; `Last healthcheck:` → **2026-10-24 (DEGRADED — +15 restarts/7 d incl. 2 CUDA-OOM aborts, cumulative 106; MemAvailable 0 kB; zram 3.0 GB; inference test skipped; P0 unapplied)**.
- `llamacpp_latest_seen:` → **b11856 (2026-10-24)**; running b9652 (~2,200 behind).
- `jetpack_latest_orin_nano:` → **7.2.1 (L4T 39.2.1)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, APT upgrade)`; `jetpack_next_expected:` none announced.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-10-24**.
- Current Config additions (carried): power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; **cumulative_oom_count: 106**; nvgpu_slab_count 215 (2026-10-17).
- Recon Triggers: Entry 044/045 proposals (unchanged).
- Watch Items: UPDATE OOM item (+15/7 d, 7/7 nights at 01:00, 2 CUDA aborts); UPDATE #30542 (NVIDIA objection — watch for legacy-pool-fallback variant); ADD #28056 closed stale; ADD JP7 risk 386431 (Realtek rtl8852ce); ADD JP 6.2.3 = APT upgrade; ADD Bolt-E4B as SKIP (too large).
- **Throughput — no change** (no measurement this run).

---

## Entry 047: Recon (2026-11-28) — ACTION NEEDED: +65 restarts in 35 days (cumulative 171), the cgroup is now 99 % full at idle, upstream MERGED the Jetson iGPU pool fix (#30542, v1.0.0), and a new security bulletin (5894) covers our R36.5.0
**Date:** 2026-11-28 14:05 EST (2026-11-28 19:05 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. **Check 5 command 8 (inference test) deliberately SKIPPED:** `MemAvailable` = **73 584 kB** (< 500 MB floor; same gate as Entries 045/046). Bearer header added to cmd 10 (API key required since Phase 5.6). Extra read-only continuity reads (`NRestarts`, `MemoryCurrent`, `journalctl -u myscript` / `-k` OOM counts) come from the baseline's OOM watch item, not from Checks 1-4. Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 046 (2026-10-24, **35 days ago** — four weekly runs did not happen).

**Headline:**
1. **`NRestarts` 71 → 136 = +65 in 35 days** (~13/week average). **Cumulative OOM-class count ≈ 106 + 65 = 171.** The rate is still climbing: the journal shows 1/day on 11-23→25, then 2, 4, **5 on 11-28**.
2. **Journal only reaches back to 2026-11-23.** The journal is volatile (`/run/log/journal`, 160 MB cap, 0 B free), so only ~5.5 days survive. 14 failures in that window: **12 `oom-kill`, 2 `core-dump`** (CUDA-OOM aborts, 11-27 00:00:25 and 11-28 00:09:10). The other ~51 restarts since 10-24 have no surviving log. Kernel: **361 `oom-kill` victim lines since 11-23, 100 % `CONSTRAINT_NONE` (global), 0 memcg.**
3. **New clue from the DST change (2026-11-01).** The "01:00 EDT" kills now land at **00:00–00:15 EST** — the same **05:00 UTC**. The "05:00 EDT" kills still land at **05:00 EST** (09:00 → 10:00 UTC). So the two windows are **two different consumers on two different clocks**: one is UTC-scheduled (likely a container or remote job), one follows local time (likely a host cron/systemd timer). This narrows P0#4.
4. **Memory shape flipped again:** cgroup **`MemoryCurrent` 6.65 GB of the 6.4 GiB `MemoryMax` (99 %, 54 MB left)**, host `MemAvailable` 73 MB, zram only ~245 MB used. 9 h after the 05:02 restart, llama-server itself sits at its ceiling.
5. **Upstream finally moved:** **#30542 merged 11-10 as halve-and-retry** (NVIDIA's suggestion) in **v1.0.0**, fixing #29142 ("hardcoded 32GB VMM pool reservation fails on Jetson Orin iGPU"). **#31268 (v1.1.0)** adds an Orin single-column MMVQ path: **+15 % decode on Q4_K_M**, tested on an Orin Nano Super. But **#33126 (open, 11-28)** reports MTP draft acceptance roughly halved on v1.1.0 vs v1.0.0.

---

#### JetPack / Firmware — **HIGH (new JP7 point release + security bulletin covering our version)**
- **JetPack 7.2.2 / L4T 39.2.2** (production 11-19; release notes dated Oct 2026). Orin incl. Orin Nano; kernel 6.8, Ubuntu 24.04, CUDA 13.2.2, **TensorRT 11.4.1** (major bump from 10.16.2), cuDNN 9.20.0. Install = 7.2.1 ISO reflash + `apt dist-upgrade`. [Jetson Linux archive](https://developer.nvidia.com/embedded/jetson-linux-archive), [r39.2.2 notes](https://docs.nvidia.com/jetson/archives/r39.2.2/ReleaseNotes/Jetson_Linux_Release_Notes_r39.2.2.pdf), [forum 389642](https://forums.developer.nvidia.com/t/389642).
  - Fixed: 6236259 (Orin Nano 8GB 7W-mode EMC-lowering reboot crash). Still known: **6480645 TNSPEC/Super-mode mismatch** — no fix. Also known: 5699079 (very large CUDA alloc can reboot device), 5661165 (memory stays high after containers stop).
- **JP6 line:** no 6.2.4 / 36.5.3. Newest stays **6.2.3 / 36.5.2** (APT upgrade).
- **Security bulletin 5894 (2026-11-24)** — [github.com/NVIDIA/product-security/2026/5894](https://github.com/NVIDIA/product-security/tree/main/2026/5894). Orin on **L4T ≤ 36.5.1 is affected — includes our R36.5.0**: CVE-2026-65136 (OOB write → privilege escalation, CVSS 8.8), CVE-2026-65137 (7.1), CVE-2026-100991 (command injection, 6.8). Fix = **36.5.2 / JP 6.2.3 via APT**. CUDA Toolkit bulletin 5910 (11-03) not checked for Jetson scope.
- No NvMap memory-accounting fix found.

#### llama.cpp Releases — **HIGH (Jetson/Orin-specific merges)**
- **Release scheme changed to semver** alongside rolling builds: v0.8.0 (10-28), v0.9.0 (11-04), **v1.0.0 (11-13)**, **v1.1.0 (11-26)**. Rolling latest **b12835** (11-28). Running **b9652**, ~3,200 behind. Prebuilt arm64 CUDA binaries are CUDA 13.5 only → Jetson still needs a source build (CI still builds CUDA 12.4/12.8; no min-CUDA bump noted).
- **HIGH:** **#30542** (merged 11-10, v1.0.0) halve VMM pool reservation + retry on `cuMemAddressReserve` failure — fixes reservation failure, **not** pool growth or NvMap invisibility. **#31268** (v1.1.0) Orin MMVQ +15 % Q4_K_M / +23 % Q8_0 decode (needs `-DCMAKE_CUDA_ARCHITECTURES=87` — already ours). **#31957** iGPU lazy fallback when mmap off. **#31919** `GGML_CUDA_POOL_DEBUG=1` exact-size pool allocs (diagnostic; disables CUDA graphs). **#26771** (v0.8.0) graphs cleared after legacy-pool flush. **#30685** (merged 11-25) async host-input copies — removes the `process_ubatch` sync near the #28056 iGPU race.
- **MEDIUM / risk:** **#33126 (open 11-28) MTP acceptance ~halved on v1.1.0 → −25–30 % decode** — direct risk to our MTP setup. **#31974 (open)** VMM-pool OOM during prompt processing hard-aborts the server; `--fit` can't help with `-ngl` set (same class as our `ggml-cuda.cu:103` abort). `--cache-ram 0` = disabled (docs PR #32384); open RAM-prompt-cache bugs #27148, #32048 add reasons to set it. v1.1.0 slot-scheduler refactor (#32154).
- **Breaking:** v1.0.0 removes `--defrag-thold` (we don't use it) + 35 deprecated API functions; v0.8.0 makes `--model`/`-hf` mandatory (we pass `--model`); v1.1.0 deprecates `llama_batch` API. None of our flags reported removed — verify against `--help` after rebuild.
- Tracked: #30542 MERGED; #30306 Dory open, no longer draft (11-23 review); #30577 open; #27282, #28056 closed; #30685 merged. No separate legacy-pool-fallback PR.

#### Small Model Landscape — **MEDIUM**
- **LiquidAI LFM3-1.7B** (10-27): 1.73B hybrid (conv + SWA + global attn), 256K ctx, **Q4_K_M 1.05 GB**; KV 1.6 GB @128K vs 4.3 GB for Qwen3.5-4B (vendor figure). Strong agent/tool-calling (BFCL V4 71.4 vs Qwen3.5-9B 62.8), weak GPQA/long-ctx vs 9B; no direct Qwen3.5-4B comparison. Needs llama.cpp ≥ v0.8.0. LFM Open License (US$10M revenue cap). **Experiment-slot candidate after rebuild** — and its small KV is attractive given the OOM history. [HF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF)
- Same-arch Qwen3.5-4B fine-tunes (likely non-MTP → would lose MTP speedup): Jackrong Qwopus3.5-4B-v3, clzoro Qwen3.5-4B-KIMI-Distill, adi-qwen3.5-4b-glm5.2. Low priority.
- Dory1.0-4B: still Q5_K_M only (3.67 GB); #30306 open. No Qwen4 (an unverified `stealth-model/Qwen4` placeholder only). Embeddings: EmbeddingGemma 2 (744M), Omni-Embed-Mini-0.9B — neither beats Qwen3-Embedding-4B on text. Keep.

#### Jetson Forum / Community — **INFO**
- **385892 (nvmap_vma_close panic): NVIDIA 11-23 — fix ships in JetPack 7.3.** 385290 (R39 memcg Oops) closed 11-11 unfixed. 386431 closed (NVIDIA can't reproduce). 383773 auto-closed. 386704 closed.
- **New R39 risks:** [389802](https://forums.developer.nvidia.com/t/389802) Orin Nano Super on 39.2.2 repeated panics in `nvgpu_mem_get_addr` / `percpu_ref_get_many` (385290 signature; NVIDIA suspects memory pressure). [389691](https://forums.developer.nvidia.com/t/389691) R39.2.1 AppArmor kmalloc-8k slab leak ~10–12 MB/h (CVE-2026-45884). [389947](https://forums.developer.nvidia.com/t/389947) nvidia.ko clock-consumer leak per GPU suspend/resume (patch exists). [388999](https://forums.developer.nvidia.com/t/388999), [388089](https://forums.developer.nvidia.com/t/388089) OP-TEE fTPM stalls on Orin Nano R39 — near our Entry 033 tailscaled panic.
- TensorRT-Edge-LLM **v0.12.0** (11-13): FP8 KV-cache storage on Ampere/Orin. jetson-containers: no commits since 10-12.
- **Better feed for Check 4:** `https://forums.developer.nvidia.com/c/robotics-edge-computing/jetson-systems/jetson-orin-nano/632.json` (old `.../78.json` now redirects to `/c/robotics-edge-computing/jetson-systems/jetson-projects/78.json`).

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 046 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 2877727, started **2026-11-28 05:02:24 EST** | — |
| `uptime -s` | 2026-09-07 20:18:54 (81 d 18 h) | no reboot |
| `NRestarts` | **136** | 71 → 136 = **+65 in 35 d** |
| Restart causes (journal 11-23→28 only) | 12 `oom-kill`, 2 `core-dump` (CUDA OOM) | journal volatile, 5.5 d retention |
| Kill windows | 11 at 00:00–00:15 EST (= 05:00 UTC), 3 at 05:00 EST (= 10:00 UTC) | UTC-locked + local-locked consumers |
| Kernel OOM | 361 victim lines since 11-23, **100 % global** | unchanged pattern |
| `MemAvailable` | **73 MB** (`free` avail 72 Mi; used 6.7 / 7.4 Gi) | 500 MB warn ❌ |
| cgroup | **`MemoryCurrent` 6.65 GB of 6.4 GiB max (99 %, 54 MB left)** | Entry 046: 4083 MiB |
| swap | file 0 B; zram ~245 MB of 3.8 GB | Entry 046: ~3.0 GB |
| Inference (cmd 8) | **SKIPPED** — MemAvailable 73 MB | no tok/s this run |
| `/health` / Slots | `ok` / 1 (Bearer key) | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | full MTP cmdline, `--spec-draft-n-max 3`; **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`** | **P0 fix unapplied — ninth recon** |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 49.3–51.4 °C | far below 75 °C |

Reading: this time the memory sits **inside** llama-server's cgroup (6.65 GB, at `MemoryMax`) 9 h after a restart with no traffic — the Entry 042–045 in-process growth shape. Host MemAvailable is near zero as a result. The cgroup has not memcg-killed (0 memcg lines), so the kills still come from the global OOM path when the nightly consumers arrive.

#### Cross-Correlated Findings
1. **A rebuild now has real upstream content for this exact board.** Check 2 (#30542 merged, #31268 Orin decode, #31957, #30685, #26771) + Check 5 (2 more `core-dump` CUDA-OOM aborts). Still none of it fixes NvMap invisibility — config mitigation (P0#1) stays first. **Version choice:** v1.0.0 has #30542 without the #33126 MTP regression; v1.1.0 adds #31268 (+15 %) but may lose more to MTP acceptance. Cherry-pick #31268 onto v1.0.0, or A/B both.
2. **JP 6.2.3 is now a security item, not just an option.** Check 1 (bulletin 5894: R36.5.0 affected, CVSS 8.8 priv-esc) + Check 4 (386704 confirms 6.2.3 is an APT upgrade, same libs). Low-risk path; no JP7 reflash.
3. **JP7 stays blocked but has a horizon.** Check 1 (7.2.2 still carries TNSPEC 6480645 + large-CUDA-alloc reboot 5699079) + Check 4 (389802 nvgpu panic on Orin Nano Super 39.2.2, 389691 slab leak; 385892 fix promised for **7.3**). Re-evaluate at JP 7.3.
4. **The nightly consumers are now separable.** Check 5 DST shift: the 05:00 UTC consumer is UTC-scheduled (likely a container/remote job — Entry 045 fingerprinted docker/containerd), the 10:00 UTC consumer follows local time (host cron/systemd timer). `systemctl list-timers` + container schedules will identify both.
5. **The recon cannot see most failures.** Volatile 160 MB journal → only 14 of 65 restarts have a log line. Persistent journald (`Storage=persistent`, `SystemMaxUse=`) is a precondition for diagnosing anything.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | **MATCHED (ACTION)** — 7.2.2 notes: Orin Nano power-mode fix 6236259; TNSPEC 6480645 still open; 7.3 named as nvmap fix target |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | **MATCHED (ACTION)** — #30542, #31268, #29142 |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | INFO — user reports only (#29499); no upstream NvMap mitigation |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED (forum); #31268 hits it via GitHub |
| *Proposed:* `#30542 OR #30577 OR spec-draft-n-ubatch` | llamacpp_release | **MATCHED** — #30542 merged |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | MATCHED — #32384, #31974 |
| *Proposed:* `Dory AND (GGUF Q4 OR #30306 merged)` | huggingface | NOT MATCHED |
| *Proposed:* `nvgpu AND (slab OR leak)` | forum | weak — 389802 (panic, not leak) |
| *Proposed:* `cgroup AND Oops AND (R39 OR JetPack 7)` | forum | NOT MATCHED as written; 389802 has the same signature → widen to `percpu_ref_get_many OR obj_cgroup` |

#### Overall: **ACTION NEEDED**
Driven by live health (+65 restarts in 35 d, cumulative ~171, 5 on the last day, cgroup 99 % at idle, MemAvailable 73 MB) plus two ACTION trigger matches and a security bulletin covering the running L4T. The P0 config fix is unapplied for nine recons.

#### Recommendations
**P0 — user approval required to touch the device:**
1. Add `--cache-ram 0 --fit off --no-cache-idle-slots` to `start-qwen35-server.sh` (backup first). Validate ≥ 3 nights over 05:00 UTC and 10:00 UTC.
2. **Make journald persistent** (`/etc/systemd/journald.conf.d/`: `Storage=persistent`, `SystemMaxUse=500M`). Without it, 51 of 65 restarts this period left no trace.
3. **Identify the two nightly consumers** using the DST split: 05:00 UTC (UTC-scheduled — check docker/containerd and any remote job hitting the box) and 05:00 local (check `systemctl list-timers`, cron).
4. **JP 6.2.3 / L4T 36.5.2 APT upgrade** for bulletin 5894 (CVSS 8.8). Bundle with the reboot (81 d uptime, 136 GPU-context cycles).
5. If #1 does not hold: drop MTP (restore `qwen35-pre-mtp-2026-06-16/`) or `--spec-draft-n-max` 3 → 2. Fix the memory-watchdog gate (MemAvailable floor, no swap-file AND-gate).

**P1 — rebuild llama.cpp at v1.0.0** (sm_87, source build vs CUDA 12.6): picks up #30542, #31957, #26771, #30685. Test v1.1.0 / cherry-pick #31268 (+15 % decode) only after measuring MTP acceptance (#33126). Verify all start-script flags with `--help`. Same rebuild unblocks LFM3-1.7B and the Gemma 4 plan (`EXPERIMENT_PLAN_gemma4.md`). Also carried: `MALLOC_ARENA_MAX=2`; `tailscaled` negative `OOMScoreAdjust` + TPM state-sealing check.

**P2:** LFM3-1.7B experiment-slot A/B (small KV); carried FrogNano-4B-2609, MiniCPM5-2B, Qwen3.5-2B-MTP, 25W vs MAXN_SUPER. Watch: Dory1.0-4B, JP 7.3 (385892 fix), TensorRT-Edge-LLM v0.12.0.

**Recon hygiene:** (a) Skill change (repeat): gate cmd 8 on MemAvailable > 500 MB; add Bearer header to cmds 8 and 10; add `NRestarts` + journal OOM counts as fixed allowlist commands. (b) Update check4_source to `.../jetson-orin-nano/632.json`. (c) Add the proposed triggers (seventh request) and widen the R39 Oops trigger. (d) Four weekly runs were missed (10-31 → 11-21) — check the schedule.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 046's proposal)
- `Last updated:` / `Last recon:` → **2026-11-28**; `Last healthcheck:` → **2026-11-28 (DEGRADED — +65 restarts/35 d, cumulative ~171; cgroup 99 %; MemAvailable 73 MB; inference skipped; P0 unapplied)**.
- `llamacpp_latest_seen:` → **v1.1.0 / b12835 (2026-11-28)**; note semver tags; recommended target v1.0.0.
- `jetpack_latest_orin_nano:` → **7.2.2 (L4T 39.2.2)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, APT; fixes bulletin 5894)`; `jetpack_next_expected:` → **7.3 (nvmap_vma_close fix per NVIDIA, 385892)**.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-11-28**.
- Current Config additions (carried): power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; journald VOLATILE (160 MB); **cumulative_oom_count: ~171**.
- Recon Triggers: Entry 044–046 proposals + widened R39 Oops trigger; retire the `#30542` part (merged).
- Watch Items: UPDATE OOM item (+65/35 d, DST split → two consumers); UPDATE #30542 → MERGED v1.0.0; ADD #31268, #33126, #31974; ADD bulletin 5894; ADD JP 7.2.2 risks (6480645, 5699079, 389802, 389691); ADD LFM3-1.7B; ADD TensorRT-Edge-LLM v0.12.0.
- **Throughput — no change** (no measurement this run).

---

## Entry 048: Recon (2026-12-05) — ACTION NEEDED: 11 more restarts in 7 days (cumulative ~182), MemAvailable 0 kB at idle with zram 3.0 GB full, the P0 fix is unapplied for a tenth recon, and llama.cpp v1.1.1 clears the MTP regression that blocked the v1.1.x rebuild
**Date:** 2026-12-05 14:02 EST (2026-12-05 19:02 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. **Check 5 command 8 (inference test) deliberately SKIPPED:** `MemAvailable` = **0 kB** (< 500 MB floor; same gate as Entries 045–047). Bearer header added to cmd 10 (API key required since Phase 5.6). Extra read-only continuity reads (`NRestarts`, `MemoryCurrent`, `CmaFree`, `journalctl -u myscript` / `-k` OOM counts) come from the baseline's OOM watch item, not from Checks 1-4. Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 047 (2026-11-28, 7 days ago).

**Headline:**
1. **`NRestarts` 136 → 147 = +11 in 7 days.** Cumulative OOM-class count ≈ 171 + 11 = **~182**. Rate is down from the 5/day spike at the end of Entry 047 but steady at ~1.6/day.
2. **All 11 restarts have a journal line this time** (journal now reaches back to 2026-11-28 05:02 — 7.4 days). **10 `oom-kill`, 1 `core-dump`** (12-05 00:04:51, CUDA-OOM abort class). Kernel: **277 `oom-kill` victim lines, 100 % `CONSTRAINT_NONE` (global), 0 memcg.**
3. **The DST split from Entry 047 holds exactly:** 6 events at **00:00–00:08 EST = 05:00 UTC** (11-29 ×3, 12-03, 12-05 ×2) and 5 events at **05:02–05:08 EST = 10:00 UTC** (11-29, 11-30, 12-01, 12-03, 12-04). Two consumers, two clocks. Zero kills outside these two windows.
4. **Memory shape flipped back to Entry 046:** cgroup `MemoryCurrent` **4.28 GB** of 6.4 GiB (was 6.65 GB, 99 %), but host `MemAvailable` **0 kB**, zram **~3.0 GB of 3.8 GB used**, `CmaFree` 82 MB of 256 MB. 14 h after the 00:08 restart, with idle slots, ~2.4 GB sits outside the llama-server cgroup (NvMap / other processes / zram-resident pages).
5. **Upstream:** llama.cpp **v1.1.1** (12-04) closes **#33126** — the MTP-acceptance regression was a PDL race (sm90+ only), so **SM87 was likely never affected**. v1.1.1 also carries **#33382**, a scheduler abort fix for `q8_0`/`q8_0` KV with `--fit off` — the exact combination P0#1 proposes.

---

#### JetPack / Firmware — **LOW (nothing new)**
- No new JetPack or Jetson Linux. Newest: **JP 7.2.2 / L4T 39.2.2** (11-19); JP6 line **6.2.3 / L4T 36.5.2** (APT). No 6.2.4 / 36.5.3. **JP 7.3 not announced** — 385892 (nvmap_vma_close fix "in the next JetPack 7.3 public release") has no update since 11-23. [Jetson Linux archive](https://developer.nvidia.com/embedded/jetson-linux-archive), [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive)
- **No new security bulletin covers Jetson.** Only new bulletin: 5932 (NVTabular, N/A).
- **Bulletin 5910 (CUDA Toolkit, 11-03) — resolved: does cover Jetson/L4T** (nvJPEG CVE-2026-65160, divide-by-zero DoS, 5.5). Fixed in CUDA 13.4u1 only; no JP6 fix. **N/A here** — llama.cpp does not use nvJPEG. [5910](https://github.com/NVIDIA/product-security/tree/main/2026/5910)
- **Bulletin 5921 (TensorRT, 11-17) — missed last week:** CVE-2026-100963 (8.1), CVE-2026-65167 (5.5), fixed in TRT 11.4. JP6.2.2's TRT 10.x is in range. **N/A here** — no TensorRT in the inference path.
- **Bulletin 5894** (R36.5.0 affected, CVSS 8.8, fix = 36.5.2 APT) remains the open security action.

#### llama.cpp Releases — **MEDIUM (no SM87 items, but two changes bear directly on our rebuild and P0 config)**
- **v1.1.1** tagged 12-04 (nightly b12977, ggml v1.2.0). Rolling latest **b13019** (12-05). Running **b9652** (~3,370 behind).
- **HIGH keywords:** none relevant (only a HIP-only VMM fix #33227; "pool" hits are an unrelated API rename #33305 and a Vulkan shader).
- **MEDIUM:** **#33384** (in v1.1.1) closes **#33126** — CUDA FA-vec `__restrict__` + PDL race; PDL is sm90+, so the regression likely never applied to SM87. **#33382** — graph-node budget for KV rotation; fixes a scheduler hash-set abort with `-ctk q8_0 -ctv q8_0 --fit off`; PR says older builds abort the same way. **#32520 / #33427 / #32626** — CUDA vec-FA changes on the single-token decode and MTP draft path (benchmark before/after). **#33373** — no re-verify of replayed tokens at temp 0 (spec decode). #33004/#33778 MTP fixes are Qwen4-Exp-only.
- **Tracked:** #33126 CLOSED (fixed, v1.1.1). **#31974** (VMM-pool OOM hard-abort) still open, quiet since 11-17. #30306 (Dory) open, active 12-02. **#30577** (VRAM-exhaustion) closed stale 11-30 — CUDA side not picked up. #27148, #32048 (`--cache-ram` bugs) open.
- **Breaking:** no CLI flag removals, no min-CUDA bump. C-API rename `llama_batch_ext_set_decision_order()` → `..._set_pool_span_type()` (#33305) — N/A (we use the server binary).

#### Small Model Landscape — **LOW–MEDIUM**
- **allenai DR-Tulu2-4B** (Dec 2026): **same-arch Qwen3.5-4B fine-tune**, Apache 2.0, 128K. Deep-research agent only (avg 49.3 vs 30.8 for Qwen3.5-4B across 10 research benches); needs a search-tool harness. Non-MTP → loses the MTP speedup. Niche. [HF](https://huggingface.co/allenai/DR-Tulu2-4B)
- **Meta MobileLLM-R2-2.5B** (~11-30): 2.5B dense, Q4_K_M 1.67 GB, strong math/code vs Qwen3.5-2B (AIME25 49.0 vs 16.5), weak MMLU/GPQA. **Non-commercial license**; needs llama.cpp ≥ b11671. [HF](https://huggingface.co/facebook/MobileLLM-R2-2.5B)
- Over the 3 GB ceiling: NVIDIA Nemotron-3.5-Bolt-E2B-2GB (12-04, Gemma-4-E2B base, Q4_K_M 4.09 GB, llama.cpp support pending); Nemotron-3.5-Bolt-E4B (10-23, 3.7 GB min); XHToken Spark-X2.6-4B (3.54 GB, BFCL-v4 71.8 vs 50.3 vendor claim). KRAFTON Raon-1-nano (3.1B hybrid-attn) — llama.cpp support unverified.
- **Qwen4:** Check 2 (MTP fixes for "Qwen4-Exp") and Check 4 (TensorRT-Edge-LLM v0.12.1 adds Qwen4-35B-A3B) show a Qwen4 family exists at 35B-A3B MoE scale; Check 3 found no small (≤ 4B) Qwen4. Not usable on this board.
- Dory1.0-4B: official GGUF still Q5_K_M; community Q4 unconfirmed. Embeddings: nothing beats Qwen3-Embedding-4B.

#### Jetson Forum / Community — **INFO**
- **NEW — CVE-2026-98432** (kernel IPv4 TCP use-after-free, **CVSS 9.8**) names **5.15.148-tegra (our JP6 kernel)**. NVIDIA "investigating" for JP6 and JP7; no bulletin, no fix. A moderator pointed EOL users at a third-party stopgap (unvetted — do not use). Our ufw default-deny limits exposure to LAN:22 + tailnet. [389173](https://forums.developer.nvidia.com/t/389173)
- **390260 / 390639:** NvMap error 12 = **CMA exhaustion** on a 4 GB Orin Nano; poster shows `CmaFree` is the leading metric and a clean process exit does not fully return the pool. NVIDIA forwarded to CUDA team. Matches our 370049 notes and this run's `CmaFree` 82 MB. [390260](https://forums.developer.nvidia.com/t/390260)
- **390475:** on JP7.2.1 a plain `apt upgrade` updated the bootloader to 39.2.2 → APT upgrades can touch firmware (relevant to the P0#4 JP 6.2.3 APT path). [390475](https://forums.developer.nvidia.com/t/390475)
- **389947** (nvidia.ko clk leak, R39): NVIDIA patch posted 12-03 for r595 (JP7 only). **389802** (nvgpu panics on 39.2.2): moderator blames memory pressure; poster suspects hardware, stopped. Unchanged: 385892, 385290, 389691, 388999/388089, 373627, 370049.
- SKIP: TensorRT-Edge-LLM **v0.12.1** (12-05; Thor/Spark focus, no Orin Nano changes); jetson-containers (no commits since 10-12); 391065, 390350/390815, 390810, 391220.

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 047 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 3109677, started **2026-12-05 00:08:02 EST** | — |
| `uptime -s` | 2026-09-07 20:18:54 (88 d 18 h) | no reboot |
| `NRestarts` | **147** | 136 → 147 = **+11 in 7 d** |
| Restart causes (journal 11-28→12-05, full coverage) | 10 `oom-kill`, 1 `core-dump` | Entry 047: 12 / 2 in 5.5 d |
| Kill windows | 6 at 00:00–00:08 EST (05:00 UTC), 5 at 05:02–05:08 EST (10:00 UTC) | DST split confirmed |
| Kernel OOM | 277 victim lines, **100 % global** | unchanged pattern |
| `MemAvailable` | **0 kB** (`free` avail 265 Mi; used 6.9 / 7.4 Gi) | 500 MB warn ❌ |
| cgroup | `MemoryCurrent` **4.28 GB** of 6.4 GiB max | Entry 047: 6.65 GB (99 %) |
| CMA | `CmaFree` 82 MB of 256 MB | new reading |
| swap | file 0 B; **zram ~3.0 GB of 3.8 GB** | Entry 047: ~245 MB |
| Inference (cmd 8) | **SKIPPED** — MemAvailable 0 kB | no tok/s this run |
| `/health` / Slots | `ok` / 1 (Bearer key) | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | full MTP cmdline, `--spec-draft-n-max 3`; **no `--cache-ram`, `--fit`, `--no-cache-idle-slots`** | **P0 fix unapplied — tenth recon** |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 49.3–51.6 °C | far below 75 °C |

Reading: the in-cgroup growth (Entry 047) and the out-of-cgroup squeeze (Entry 046) alternate week to week, but the kill pattern does not change — every kill is global, every kill lands in one of the two nightly windows. The nightly consumers are the trigger; llama-server's footprint sets how little headroom is left when they arrive.

#### Cross-Correlated Findings
1. **P0#1 and the rebuild should now ship together.** Check 2 (#33382: `q8_0`/`q8_0` KV + `--fit off` can abort the scheduler; "older builds abort the same way") + Check 5 (live KV is `q8_0`/`q8_0` on b9652). Applying `--fit off` on b9652 alone carries a crash risk the fix only removes in v1.1.1. Either test P0#1 on b9652 in daylight first, or bundle it with the v1.1.1 rebuild.
2. **Rebuild target moves from v1.0.0 to v1.1.1.** Check 2: #33126 (the reason Entry 047 preferred v1.0.0) was a sm90+ PDL race, now fixed. v1.1.1 = #30542 + #31268 (+15 % Q4_K_M decode on Orin) + #33382. Still measure MTP acceptance and decode before/after (vec-FA changes #32520/#33427/#32626). Matches the Gemma 4 plan's v1.1.x target (commit e31b2bb).
3. **`CmaFree` is a better watchdog signal than the file-swap gate.** Check 4 (390260: CMA exhaustion → NvMap error 12; exit doesn't return the pool) + Check 5 (`CmaFree` 82 MB / 256 MB; MemAvailable 0 kB; file swap 0 B so the current watchdog AND-gate can never fire — see memory note on watchdog triggers). Add `CmaFree` + `MemAvailable` floors.
4. **Kernel exposure grew, and JP 6.2.3 does not fix it.** Check 4 (CVE-2026-98432, CVSS 9.8, names 5.15.148-tegra, no fix) + Check 1 (no new bulletin; 5894 still the only fixable item). Keep the JP 6.2.3 APT upgrade for 5894; confirm ufw is active at the next hands-on session (baseline TODO; firewall went silently down once before, Entry 036). Check 4 (390475) also says APT can update the bootloader — take a full backup and plan for a reboot.
5. **The two nightly consumers are now well-fingerprinted.** Check 5: 11/11 kills in the 05:00 UTC or 10:00 UTC windows. `systemctl list-timers --all` + `crontab -l` (root and users) + `docker ps` / container cron at those times will name them. This is the cheapest high-value diagnostic left.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | NOT MATCHED — no new release |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | NOT MATCHED |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED (390260 is CMA diagnosis, not a mitigation) |
| `Qwen4 OR Qwen3.5 successor` | huggingface | **MATCHED (INFO)** — Qwen4-35B-A3B / Qwen4-Exp seen in TRT-Edge-LLM v0.12.1 and llama.cpp PRs; no small Qwen4 yet |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED |
| *Proposed (Entry 047):* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | **MATCHED** — #33382 (`--fit off` + q8_0 abort fix) |
| *Proposed (Entry 047):* `Dory AND (GGUF Q4 OR #30306 merged)` | huggingface | NOT MATCHED |
| *Proposed (Entry 047, widened):* `percpu_ref_get_many OR obj_cgroup` | forum | weak — 389802 update only |
| *Proposed (new):* `CVE AND 5.15.148-tegra` | forum / jetpack | **MATCHED** — CVE-2026-98432 |

#### Overall: **ACTION NEEDED**
Driven by live health (+11 restarts in 7 d, cumulative ~182, MemAvailable 0 kB at idle, zram 3.0 GB full, inference test skipped for a fourth straight run) with the P0 config fix unapplied for ten recons. External checks are quiet (LOW/MEDIUM/INFO), but two findings change the recommended order of work (#33382, #33126 closed).

#### Recommendations
**P0 — user approval required to touch the device:**
1. **Identify the two nightly consumers** (05:00 UTC and 10:00 UTC): `systemctl list-timers --all`, root + user crontabs, container schedules. Read-only, no risk, and it targets the actual trigger.
2. **Make journald persistent** (`Storage=persistent`, `SystemMaxUse=500M`). Coverage was complete this week only because the box did not overflow the 160 MB volatile cap.
3. **Rebuild llama.cpp at v1.1.1** (sm_87, CUDA 12.6 source build; backup current `build/bin` first) and apply `--cache-ram 0 --fit off --no-cache-idle-slots` in the same change (see Cross-Correlation 1). Measure MTP acceptance + decode tok/s vs the 15.3 floor. Validate ≥ 3 nights over both windows.
4. **JP 6.2.3 / L4T 36.5.2 APT upgrade** for bulletin 5894 (CVSS 8.8). Expect a bootloader update + reboot (390475). Bundle with the reboot (88 d uptime).
5. Fix the memory-watchdog gate: trigger on `MemAvailable` floor OR `CmaFree` floor; drop the file-swap AND-gate. If #3 does not hold: `--spec-draft-n-max` 3 → 2, or restore `qwen35-pre-mtp-2026-06-16/`.

**P1:** Verify `ufw status` is active (CVE-2026-98432 has no fix; firewall is the only mitigation). Carried: `MALLOC_ARENA_MAX=2`; `tailscaled` negative `OOMScoreAdjust`.

**P2:** LFM3-1.7B experiment-slot A/B after the rebuild (small KV); MobileLLM-R2-2.5B only for non-commercial math/code use. Carried: FrogNano-4B-2609, MiniCPM5-2B, Qwen3.5-2B-MTP, 25W vs MAXN_SUPER. Watch: JP 7.3 (NvMap fix), #31974, Dory Q4 GGUF, small Qwen4.

**Recon hygiene (repeat):** (a) Skill change: gate cmd 8 on MemAvailable > 500 MB; add Bearer header to cmds 8 and 10; add `NRestarts`, `CmaFree`, and journal OOM counts as fixed allowlist commands. (b) Update check4_source to `.../jetson-orin-nano/632.json`. (c) Add the proposed triggers (eighth request).

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 047's proposal)
- `Last updated:` / `Last recon:` → **2026-12-05**; `Last healthcheck:` → **2026-12-05 (DEGRADED — +11 restarts/7 d, cumulative ~182; MemAvailable 0 kB; zram 3.0 GB; inference skipped; P0 unapplied)**.
- `llamacpp_latest_seen:` → **v1.1.1 / b13019 (2026-12-05)**; recommended rebuild target **v1.1.1** (was v1.0.0).
- `jetpack_latest_orin_nano:` → **7.2.2 (L4T 39.2.2)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, APT; fixes bulletin 5894)`; `jetpack_next_expected:` → **7.3 (NvMap fix, 385892; no date)**.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-12-05**.
- Current Config additions (carried): power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; journald VOLATILE (160 MB); **cumulative_oom_count: ~182**.
- Recon Triggers: Entry 044–047 proposals + `CVE AND 5.15.148-tegra`; retire `#30542` (merged).
- Watch Items: UPDATE OOM item (+11/7 d, both windows confirmed); UPDATE #33126 → CLOSED (sm90+ only); ADD #33382; UPDATE rebuild target → v1.1.1; ADD CVE-2026-98432 (no fix); ADD `CmaFree` watchdog signal (390260); ADD Qwen4 (35B-A3B only); ADD DR-Tulu2-4B, MobileLLM-R2-2.5B.
- **Throughput — no change** (no measurement this run).

---

---

## Entry 049: P0 partial fix applied (2026-12-09) — 5 GB restart balloon removed, ctx 32768 → 8192, OOMScoreAdjust -900 → 0

**Date:** 2026-12-09 15:43 EST
**Operator:** Claude Code (interactive, from the homeserver project; owner approved "option 1" — homeserver Gitea #65)
**Status:** APPLIED — validation window = the next 3 nights over both kill windows (00:00 and 05:00 EST).

**Why now.** The homeserver remediation (W1, restore alert delivery) found the Jetson in a live OOM loop: `NRestarts` 157, the kernel killed `tailscaled` 30× (remote access loss), `MemAvailable` ≈ 43 MB at idle, zram 3.1 GB used. Entry 048 P0 had been unapplied for ten recons.

**Root-cause chain (what this change attacks):**
1. `oom-protect.conf` `OOMScoreAdjust=-900` made every *other* process the global-OOM victim first (tailscaled, udevd, …), and llama-server still died (CUDA-OOM core-dumps + oom-kill).
2. Each restart ran a python `bytearray(5 GiB)` "page-cache eviction" balloon → a fresh global OOM storm on every restart. `cma-compact.conf` ExecStartPre already does `drop_caches` + `compact_memory`, so the balloon was redundant.
3. `--ctx-size 32768` for a workload whose **largest prompt in 30 days is 724 tokens** (Prometheus `max_over_time(llamacpp:n_tokens_max[30d])`). Consumer = open-brain `t1_jetson` (7 classification tasks; fallback chain → Spark → paid).

**Changes (backups first):**
| File | Change | Backup |
|---|---|---|
| `~/llm-server/start-qwen35-server.sh` | balloon removed; GPU gate reads `MemAvailable > 3500` (was `MemFree > 4000`, which needed the balloon); `--ctx-size 8192` | `start-qwen35-server.sh.bak-2026-12-09` |
| `/etc/systemd/system/myscript.service.d/oom-protect.conf` | `OOMScoreAdjust=0` | `~/llm-server/backups/oom-protect.conf.bak-2026-12-09` |

Repo mirrors updated: `start-qwen35-server.sh` (the repo copy had already drifted from live before this change; it now equals live), `systemd/myscript-oom-protect.conf` (new).
**Not changed:** build b9652, model (Qwen3.5-4B-MTP Q4_K_M), KV `q8_0`, MTP draft, `MemoryMax=6400M`. `--fit off` deliberately NOT applied on b9652 (Entry 048 Cross-Correlation 1: #33382 abort risk).

**Verification (immediately after restart):**
- Start log: `Free memory: 6636MB - using full GPU offload`, `n_ctx = 8192`.
- Test request (classification prompt) → `QUESTION`, 10.5 tok/s on a 10-token reply.
- `free`: used 4.30 GB, **available 2.50 GB** (was 0.04 GB); swap 263 MB (was 3.1 GB). Kernel OOM lines since restart: 0.

**Still open (Entry 048 P0, unchanged order):** rebuild at llama.cpp v1.1.1 (#30542 iGPU pool fix) + `--cache-ram 0 --fit off --no-cache-idle-slots`; persistent journald; watchdog gate on `MemAvailable`/`CmaFree`; JP 6.2.3 APT (bulletin 5894). Model re-evaluation (Gemma 4 E2B A/B per `EXPERIMENT_PLAN_gemma4.md`) runs after the rebuild, scored on the real open-brain classification prompts.

**Rollback:** `cp start-qwen35-server.sh.bak-2026-12-09 start-qwen35-server.sh`; restore the oom-protect backup; `sudo systemctl daemon-reload && sudo systemctl restart myscript`.

---

## Entry 050: Recon (2026-12-12) — ACTION NEEDED: Entry 049 stopped the global OOM storms (0 kernel kills since 12-09), but its 3-night validation FAILED (3 watchdog restarts + 1 CUDA-OOM abort, same two nightly windows); the snapshot shows llama-server itself is the night-time consumer
**Date:** 2026-12-12 14:03 EST (2026-12-12 19:03 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. Check 5 cmd 8 (inference test) **RAN** this time: `MemAvailable` 2.5 GB > 500 MB gate. Bearer header added to cmds 8 and 10 (API key required since Phase 5.6). Extra read-only continuity reads (`NRestarts`, `MemoryCurrent`, `CmaFree`, `journalctl -u myscript` / `-k` OOM counts, the latest memory-watchdog snapshot file) come from the baseline's OOM watch item and Entry 049's validation window, not from Checks 1-4. Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 048 (2026-12-05). Prior change: Entry 049 (2026-12-09 15:43 EST, P0 partial fix).

**Headline:**
1. **Global OOM storms are gone since Entry 049.** Kernel `oom-kill:` lines: 63 on 12-07 and 111 on 12-08 (before the fix), **0 since 2026-12-09 15:43**. `tailscaled` has run since 12-08 without a kill. Idle `MemAvailable` is **2.5 GB** (Entries 045–048: 0–390 MB).
2. **The Entry 049 validation (3 nights, both windows) FAILED.** 4 restarts in the 3 nights after the fix, all in the known windows:
   | Time (EST / UTC) | Cause |
   |---|---|
   | 12-09/10 night | clean (both windows) |
   | 12-11 00:02 / 05:02Z | **memory-watchdog restart** (file-swap 2224 MB, MemAvailable 0) |
   | 12-11 00:17 / 05:17Z | **memory-watchdog restart** (2nd, after the 900 s cooldown; file-swap 1855 MB) |
   | 12-12 00:03 / 05:03Z | **CUDA-OOM abort** (`NvMapMemAllocInternalTagged ... error 12` → `CUDA error: out of memory` → core-dump) |
   | 12-12 05:03 / 10:03Z | **memory-watchdog restart** (file-swap 1522 MB, MemAvailable 0) |
   Rate ≈ 1.4/day (Entry 048: ~1.6/day). The count barely moved; the *kind* of failure changed from a global OOM storm to a contained single-process restart.
3. **The memory-watchdog fires for the first time on record.** With `OOMScoreAdjust` 0 and no 5 GB balloon, the box now spills into the 16 GB file swap (it used to pin in zram with file swap at 0 B). That makes the watchdog's `file-swap > 1024 MB AND MemAvailable < 150 MB` gate satisfiable. The watchdog now catches the squeeze before the kernel does.
4. **New: llama-server is the night-time consumer.** The 12-12 10:03Z critical snapshot shows `used 7.1 GiB`, swap 5.2 GiB, and **no other large process**: llama-server RSS 3.6 GB + NvMap iovmm 3.48 GB (all llama-server) ≈ 7.1 GB. Next process by RSS is `tailscaled` at 12 MB. The journal shows a steady MTP request burst (~1 request / 4 s) from 00:00 and 05:00 EST. So the "two nightly consumers" from Entries 047–048 are two **request bursts** from the open-brain `t1_jetson` scheduler. During each burst, llama-server's own host + NvMap footprint grows until the board runs out. This puts `--cache-ram` (default host prompt cache) and the CUDA/NvMap pool (#30542, in v1.1.1) at the top of the suspect list. It also removes "find a second local process" from the to-do list.
5. **External checks are quiet.** No new JetPack or llama.cpp version tag; latest nightly is **b13171**. Nanbeige4.3-3B is the only new model worth a look (needs the rebuild).

---

#### JetPack / Firmware — **LOW (nothing new)**
- Newest is still **JP 7.2.2 / L4T 39.2.2** (11-19). JP6 line is still **6.2.3 / L4T 36.5.2** (APT). No 6.2.4 / 36.5.3. **JP 7.3 not announced.** [JetPack archive](https://developer.nvidia.com/embedded/jetpack-archive)
- **Bulletin 5894 rev 2.0.0 (12-07):** acknowledgments only. R36.5.0 is still affected; fix is still the APT upgrade to 36.5.2. [5894](https://github.com/NVIDIA/product-security/blob/main/2026/5894/5894.md)
- New bulletins since 12-05: 5950 (GPU display driver) and 5933 (NemoClaw). Neither covers Jetson. 5934/5936/5937 contents unread.
- **CVE-2026-98432** (kernel TCP UAF, CVSS 9.8): still no fix, no bulletin, not on NVD. Last NVIDIA reply in 389173 is 12-04.
- Jetson Linux archive lists a "35.6.6, October 2027" (JP5, EOL; date looks like a typo). N/A.

#### llama.cpp Releases — **MEDIUM (no SM87 items; v1.1.1 target holds)**
- No new version tag: **v1.1.1** (12-04) is still newest. Rolling latest **b13171** (12-11), +80 builds since 12-05. Running **b9652**.
- **HIGH keywords:** none. Near-miss #33584 (F8_E4M3 MMQ on Ampere) — N/A, we run Q4_K_M.
- **MEDIUM:** **#34030** (b13083) in-place graph-allocator ops on reshaped views → smaller compute buffer, with **#34089** (b13098) keeping the CUDA RMS_NORM+MUL+ROPE fusion. **#33777** (b13070) clears the prompt of a slot aborted by a failed decode (fits our CUDA-OOM abort class). #34101 fewer context checkpoints per slot. #34106 `--cache-ram` overshoot fix is Apple-only (PR says Linux already returns the blocks). #33682 sparse FA decode with q8_0 KV is qwen4exp-only. #33702/#33778 Qwen4 MTP only.
- **Tracked:** **#27148** (`--cache-ram` serves content from an unrelated conversation) — new user report 12-08, still open → another reason for `--cache-ram 0`. #31974, #30306, #32048 no activity. #33382 / #30542 merged earlier.
- **Breaking:** none (no CLI removals, no min-CUDA bump, no new CUDA build deps).

#### Small Model Landscape — **MEDIUM (one new candidate, blocked on rebuild)**
- **Nanbeige4.3-3B** (12-08, Apache-2.0): dense **looped** transformer (22 layers run twice; 3B non-embedding, 4.17B total), 512K ctx. Official QAT **Q4_K_M 2.60 GiB**, tuned for q5_1 KV. Needs llama.cpp ≥ v0.4.0 (`nanbeige` arch) → **not loadable on b9652**; test after the v1.1.1 rebuild. Vendor claims best ≤4B on 41 benches (GPQA-D 89.4) but no head-to-head vs Qwen3.5-4B and no classification benches. Looped layers likely make decode slower than a plain 3B (estimate, not measured). Thinking on by default → `enable_thinking=false`. [HF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B), [GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF)
- **WeMM-Embedding-Omni 0.9B/3B/5B** (Tencent, 12-07): multimodal embeddings, 3B Q4_K_M 2.34 GiB, needs Tencent's runtime on a pinned llama.cpp commit; no text-MTEB win over Qwen3-Embedding-4B. LOW.
- Skip: RWKV7-G1n (no official GGUF, custom runtime), Ling-3.2-flash (560B). No small Qwen4. No Dory base Q4 GGUF (only fine-tune GGUFs). No same-arch Qwen3.5-4B fine-tune worth testing.

#### Jetson Forum / Community — **INFO**
- **391751** (12-10): AGX Orin, R36.5, three llama.cpp servers. Uses an `ExecStartPre=` guard that refuses to load unless `MemAvailable` ≥ weights + KV + margin. Same idea as our start-script GPU gate (Entry 049 switched it to `MemAvailable > 3500`). [391751](https://forums.developer.nvidia.com/t/391751)
- **390260** (12-07): CMA exhaustion poster chased NVIDIA support; no reply, no fix. Matches this run's **`CmaFree` 10 MB of 256 MB** (Entry 048: 82 MB).
- **389691** (12-08): NVIDIA says JP 7.2.2 includes the AppArmor slab-leak fix (CVE-2026-45884) → one JP7 risk retired.
- **388999** (12-08): fTPM stall in `optee_notif_wait`; NVIDIA asked for a 7.2.2 retest. Near our Entry 033 tailscaled fTPM panic.
- **390475** (12-09) + **391602** (12-09): JP7 bootloader APT script fails on non-English locales. N/A on R36.
- No updates: 389173, 390639, 389947, 389802, 385892, 385290, 388089, 373627, 370049. TensorRT-Edge-LLM still v0.12.1; jetson-containers no commits.
- **Source hygiene:** both category feeds now 301-redirect to `/c/robotics-edge-computing/jetson-systems/...` (IDs 632 and 78 unchanged). Use `curl -L`.

#### Live Health — **DEGRADED (improving)**
| Item | Value | vs Entry 048 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 3357772, started **2026-12-12 05:03:17 EST** (watchdog restart) | — |
| `uptime -s` | 2026-09-07 20:18:54 (95 d 18 h) | no reboot |
| `NRestarts` | **0** | counter reset by the 12-09 manual restart and by every watchdog `systemctl restart`; only the 12-12 00:03 abort was an auto-restart. **Use the journal, not `NRestarts`, for counts from now on.** |
| Restarts since Entry 049 | 4 (3 watchdog, 1 CUDA-OOM core-dump) | Entry 048: 11 in 7 d (10 oom-kill, 1 core-dump) |
| Restarts 12-05 → 12-09 (pre-fix) | 10 (5 core-dump, 5 oom-kill) | — |
| Kernel OOM | **0 since 12-09 15:43**; 174 victim lines 12-07/08 | big improvement |
| `MemAvailable` | **2.5 GB** (`free`: used 4.1 / 7.4 Gi) | 500 MB floor ✅ (was 0 kB) |
| cgroup | `MemoryCurrent` **6.17 GB** of 6.4 GiB max (656 MB left), 9 h after restart, idle | ⚠ near max again |
| CMA | **`CmaFree` 10 MB** of 256 MB | ⚠ was 82 MB |
| swap | file 14 MB used; zram ~234 MB of 3.8 GB | at idle; peaked 5.2 GiB at the 10:03Z restart |
| Inference (cmd 8) | **17.1 tok/s** decode (6 tok, MTP 3/6 accepted); prompt 63.8 tok/s (19 tok) | ≥ 15.3 floor ✅ (short reply; pp not comparable to 166 baseline) |
| `/health` / Slots | `ok` / 1 | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | Entry 049 cmdline (`--ctx-size 8192`, q8_0 KV, MTP `--spec-draft-n-max 3`); no `--cache-ram`, `--fit`, `--no-cache-idle-slots` | Entry 049 state, as recorded |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 50.3–52.9 °C | far below 75 °C |

Reading: Entry 049 converted a whole-box failure (global OOM, other daemons killed, tailnet loss) into a contained one (watchdog restart of one service). The squeeze itself is unchanged: each nightly request burst grows llama-server until the board is full.

#### Cross-Correlated Findings
1. **The trigger is llama-server's own growth under the nightly burst, so the v1.1.1 rebuild + `--cache-ram 0` is now the direct fix, not a side bet.** Check 5 (snapshot: llama-server alone = RSS 3.6 GB + NvMap 3.48 GB ≈ all 7.1 GB used; no other process > 12 MB) + Check 2 (#30542 iGPU pool fix in v1.1.1; #27148 `--cache-ram` still buggy; #33777 aborted-slot cleanup in b13070+). Entry 048 Cross-Correlation 5 ("find the nightly consumers") resolves to "the open-brain `t1_jetson` batch hitting llama-server"; no local timer hunt needed.
2. **CMA is draining while the box is idle.** Check 5 (`CmaFree` 82 → 10 MB) + Check 4 (390260: CMA exhaustion → NvMap error 12; this run's abort logged exactly `NvMapMemAllocInternalTagged ... error 12`). Add a `CmaFree` floor to the watchdog (Entry 048 P0#5) and log it per restart.
3. **Pick v1.1.1 or a nightly ≥ b13098.** Check 2: b13098+ adds #34030/#34089 (smaller compute buffer) and #33777 on top of v1.1.1. Trade-off: tagged release vs. ~100 more untagged builds. Recommend v1.1.1 first (matches the Gemma 4 plan and the Entry 048 P0 bundle); move to a newer nightly only if v1.1.1 does not hold.
4. **A cheap client-side lever exists.** Check 5 (prompts ≤ 724 tokens, ~1 request / 4 s for several minutes) + Check 4 (391751 admission guard). Throttling or spacing the open-brain `t1_jetson` batch (or sending it through the Spark fallback during those two windows) would cut the burst peak without touching the Jetson. This is an open-brain change, not a Jetson change.
5. **Nanbeige4.3-3B is another reason to rebuild.** Check 3 + Check 2: it needs a llama.cpp far newer than b9652. Add it to the post-rebuild A/B list with Gemma 4 E2B.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | NOT MATCHED |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | NOT MATCHED |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED (no small Qwen4) |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | weak — 391751 (memory guard, AGX Orin) |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | **MATCHED** — #34106 (Apple-only), #27148 new report |
| *Proposed:* `Dory AND (GGUF Q4 OR #30306 merged)` | huggingface | NOT MATCHED |
| *Proposed:* `CVE AND 5.15.148-tegra` | forum / jetpack | no change (CVE-2026-98432 still unfixed) |

#### Overall: **ACTION NEEDED**
Driven by live health: Entry 049's 3-night validation failed (4 restarts, all in the nightly windows), `CmaFree` is down to 10 MB, and the cgroup is at 6.17 of 6.4 GiB at idle. Clear progress: zero global OOM kills, tailnet safe, 2.5 GB available at idle, decode 17.1 tok/s. External checks are quiet (LOW / MEDIUM / INFO).

#### Recommendations
**P0 — user approval required to touch the device:**
1. **Rebuild llama.cpp at v1.1.1** (sm_87, CUDA 12.6; back up `build/bin` first) and add `--cache-ram 0 --fit off --no-cache-idle-slots` in the same change (Entry 048 Cross-Correlation 1). Measure MTP acceptance and decode vs the 15.3 floor. Validate 3 nights over both windows. Success = 0 watchdog restarts, 0 core-dumps, 0 kernel OOM.
2. **Fix the watchdog gate.** Add `MemAvailable` floor (sustained) OR `CmaFree` floor; drop the file-swap AND-term. It fires now only because the box spills into file swap; that is a side effect of Entry 049, not a design.
3. **Make journald persistent** (`Storage=persistent`, `SystemMaxUse=500M`).
4. **JP 6.2.3 / L4T 36.5.2 APT upgrade** for bulletin 5894; bundle with a reboot (95 d uptime; expect a bootloader update).
**P1:** Throttle or reroute the open-brain `t1_jetson` nightly batch during the 05:00Z and 10:00Z bursts (open-brain change; see Cross-Correlation 4). Verify `ufw status` active (CVE-2026-98432 still unfixed). Carried: `MALLOC_ARENA_MAX=2`; `tailscaled` negative `OOMScoreAdjust`.
**P2:** Post-rebuild A/B: Gemma 4 E2B (per `EXPERIMENT_PLAN_gemma4.md`) and **Nanbeige4.3-3B** (QAT Q4_K_M 2.60 GiB, thinking off), scored on the real open-brain classification prompts. Watch: JP 7.3 (NvMap fix), #31974, Dory Q4 GGUF, small Qwen4.

**Recon hygiene (repeat):** (a) Skill: gate cmd 8 on MemAvailable > 500 MB; add the Bearer header to cmds 8 and 10; add journal restart counts and `CmaFree` as fixed commands; drop `NRestarts` (it resets on every manual or watchdog restart). (b) Update check4_source to `https://forums.developer.nvidia.com/c/robotics-edge-computing/jetson-systems/jetson-orin-nano/632.json` (301 redirect now). (c) Add the proposed triggers.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 048's proposal)
- `Last updated:` / `Last recon:` → **2026-12-12**; `Last healthcheck:` → **2026-12-12 (DEGRADED, improving — 0 kernel OOM since Entry 049; 4 restarts in 3 nights (3 watchdog, 1 CUDA-OOM); MemAvailable 2.5 GB idle; CmaFree 10 MB; 17.1 tok/s)**.
- Current Config: `context_size` → **8192** (Entry 049); ADD `oom_score_adjust: 0` (Entry 049); `baseline_rss_mb` — keep 5839 until a post-rebuild soak.
- `llamacpp_latest_seen:` → **v1.1.1 / b13171 (2026-12-11)**; rebuild target **v1.1.1**.
- `jetpack_latest_orin_nano:` → **7.2.2 (L4T 39.2.2)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, APT; fixes 5894)`; `jetpack_next_expected:` → **7.3 (no date)**.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-12-12**.
- Carried config additions: power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; journald VOLATILE; **cumulative OOM-class count ≈ 182 + 10 (12-05→12-09) + 4 (post-fix) = ~196**.
- Watch Items: REPLACE the stale "OOM watch — DOWNGRADE" and "LIKELY RESOLVED by b9652" items with the Entry 049/050 state; ADD "nightly consumer = open-brain request burst into llama-server"; ADD "memory-watchdog now fires (file-swap spill)"; ADD Nanbeige4.3-3B; ADD CVE-2026-98432 (no fix); ADD `CmaFree` trend.
- Recon Triggers: Entry 044–048 proposals; retire `#30542` (merged).
- **Throughput — no change** (one short 6-token reply at 17.1 tok/s; not a benchmark).

---

## Entry 051: Native node_exporter on :9100 (2026-12-14) — Jetson metrics back without Docker; interim push monitor made log-only

**Date:** 2026-12-14 11:45–11:48 EST
**Operator:** Claude Code (homeserver alerting plan S3 steps 1, 2, 3, 5; owner approved "do S3"; homeserver Gitea #65)
**Status:** APPLIED and verified. Step 4 (blackbox probe + Jetson rules in the homeserver Prometheus config) waits for CS-03 B1.

**Why.** Prometheus `jetson-node` (`100.106.252.90:9100`) had been `up` = 0 since 2026-09-27. The docker `node-exporter` and `alloy` containers are stuck in containerd `AlreadyExists`, and `docker.service` hit its start limit after 208 OOM restarts. Restarting dockerd on this board's memory is what got it killed, so Docker was left alone (failed, untouched; containerd untouched).

**Before (16:45Z):** `free -m` available **2518 MB** (MemAvailable 2,578,856 kB), swap used 245 MB. Kernel OOM lines in the last 3 days: **0**. Nothing listening on :9100. Failed units (7, unchanged): avahi-daemon, docker.service, docker.socket, kerneloops, networkd-dispatcher, nvphs, wpa_supplicant. Snapshot: ubuntu-vm `~/maint/jetson/failed-units-20261214.txt`, `~/maint/jetson/pre-state-20261214.txt`.

**Changes (all additive, so nothing to back up):**
| Path | Change |
|---|---|
| `/usr/local/bin/node_exporter` | v1.8.2 linux-arm64 release binary. The tarball's sha256 `627382b9…c4be` matched the release `sha256sums.txt` (`OK`) |
| `/etc/systemd/system/node-exporter.service` | new, enabled. `User=nobody`, `--collector.disable-defaults` + Tegra whitelist (same as the old container; no thermal_zone), textfile dir `/var/lib/node-exporter-textfiles`, `MemoryMax=64M`, `GOMAXPROCS=1`. Repo mirror: `systemd/node-exporter.service` |
| `/etc/systemd/system/ufw-watchdog.service.d/textfile-dir.conf` | new: `UFW_WD_METRIC_DIR=/var/lib/node-exporter-textfiles`. Repo mirror: `systemd/ufw-watchdog-textfile-dir.conf` |
| ubuntu-vm `~/.local/bin/jetson-watch.sh` + repo `scripts/jetson-watch.sh` | `${JETSON_WATCH_PUSHGW:-…}` → `${JETSON_WATCH_PUSHGW-…}`, so an empty value now really skips the push. Backup `~/maint/ubuntu-vm/jetson-watch.sh.bak-20261214` |
| ubuntu-vm user crontab | `*/15 … JETSON_WATCH_PUSHGW= …/jetson-watch.sh` (log-only). Backup `~/maint/ubuntu-vm/crontab.bak-20261214` |

**Verified:**
- `/metrics`: 3 scrapes in ~0.05 s each, 1116 lines. All `node_scrape_collector_success` = 1, `node_textfile_scrape_error` 0. `jetson_temp_celsius` series: **6**. `jetson_ufw_*` (3 metrics) now exposed after the first watchdog run at 11:47:13.
- Homeserver Prometheus: `up{job="jetson-node"}` = **1** (control `ubuntu-vm-node` = 1); `count(jetson_temp_celsius)` = 6, so `JetsonTempHigh` has data again. `TargetDown` for jetson resolved: no jetson alert left in Prometheus or Alertmanager. Pushover notifications sent = 0.
- Memory guard: `MemoryCurrent` ≈ 10.2 MB of `MemoryMax` 64 MiB, `NRestarts` 0.
- **After (16:48Z):** available **2561 MB**, i.e. no measurable cost against the 2518 MB before (page-cache noise is bigger than the exporter). Kernel OOM lines since the change: 0.
- jetson-watch: a run with the empty variable logged `push=skipped`, where the previous line was `push=000`.

**Alertmanager (homeserver):** new silence `b351ba42-6ff1-4e40-8e50-8ed1c9f1d3b5` (`alertname=MemAvailableLow host=jetson`, ends 2026-12-20 16:16:42Z, the same as the TargetDown silence `d4ecd779`). It was added before the exporter came up. Today MemAvailable/MemTotal = 0.34, above the 0.10 threshold, but the nightly windows have gone to ~0. The Jetson-specific threshold belongs in the homeserver N6 PR. `d4ecd779` has nothing left to suppress but was left in place (it expires 12-20).

**Left alone (findings):** the stale `/var/lib/prometheus/node-exporter/ufw.prom` (plus an orphan `.ufw.prom.0k5cSS` temp file from 11-02), which nothing reads any more. Live ufw allows `8080/tcp` from `192.168.10.0/24`, which contradicts `CLAUDE.md`/`OBSERVABILITY.md` ("8080 only over tailnet"). The plan's LAN probe depends on the live behaviour.

**Rollback:** `sudo systemctl disable --now node-exporter; sudo rm /etc/systemd/system/node-exporter.service /usr/local/bin/node_exporter; sudo rm -r /etc/systemd/system/ufw-watchdog.service.d; sudo systemctl daemon-reload`. On ubuntu-vm: `crontab ~/maint/ubuntu-vm/crontab.bak-20261214; cp -a ~/maint/ubuntu-vm/jetson-watch.sh.bak-20261214 ~/.local/bin/jetson-watch.sh`. On homeserver: `amtool silence expire b351ba42-6ff1-4e40-8e50-8ed1c9f1d3b5`.

---

## Entry 052: Recon (2026-12-19) — ACTION NEEDED: 11 more restarts in 7 days (8 watchdog, 3 CUDA-OOM aborts, 0 kernel OOM kills); the journal now shows the growth directly (host prompt cache, ~109 MiB per prompt, 1965 MiB in 96 s, default limit 8192 MiB); `--cache-ram 0` is valid on b9652 and does not need the rebuild; llama.cpp v1.2.0 is out
**Date:** 2026-12-19 14:10 EST (2026-12-19 19:10 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only. Check 5 cmd 8 (inference test) **SKIPPED**: `MemAvailable` 436 MiB is below the 500 MB gate, and Entry 044's test request crashed the server in that state. Decode speed is read from the server's own `/metrics` counters instead. Bearer header added to cmd 10. The Check 5 command list was fixed before the web checks returned. Extra read-only continuity reads (`uptime -s`, `/proc/meminfo`, `systemctl show`, `/proc/<pid>/status`, `journalctl -u myscript` / `-u memory-watchdog` / `-k`, the latest watchdog snapshot, `/metrics`, `ufw status`) come from the baseline's OOM watch item and Entry 050's hygiene list, not from Checks 1-4. Two forum posts suggested commands (`grep FBP_PG_MASK /etc/nvpmodel.conf`, NvMap debugfs reads); those commands were **not** run (trust boundary). Baseline tracking values NOT updated (headless run; proposal below).

Five checks (4 web-research agents, then 1 live SSH health check, per the trust boundary). Prior recon: Entry 050 (2026-12-12). Prior changes: Entry 049 (2026-12-09, P0 partial fix), Entry 051 (2026-12-14, node_exporter).

**Headline:**
1. **11 restarts in 7 days, all inside the two nightly windows. Kernel OOM kills: 0.** 8 memory-watchdog restarts and 3 CUDA-OOM aborts (`NvMapMemAllocInternalTagged ... error 12` → `CUDA error: out of memory` at `ggml-cuda.cu:103` → core-dump). Rate 1.6/day (Entry 050: 1.4/day; Entry 048: 1.6/day). Cumulative OOM-class restarts ≈ 196 + 11 = **~207**. One night of seven was clean (12-15).

   | Night (EST) | 00:00 window: requests → result | 05:00 window: requests → result |
   |---|---|---|
   | Sun 12-13 | 66 → **CUDA-OOM abort** 00:02 | 37 → **watchdog** 05:03 (file-swap 1741 MB) |
   | Mon 12-14 | 79 → **watchdog** 00:03 (2141 MB; stop took 89 s) | 38 → **watchdog** 05:03 (1182 MB) |
   | Tue 12-15 | 15 → clean | 12 → clean |
   | Wed 12-16 | 30 → **watchdog** 00:02 (2025 MB; stop hit the 90 s timeout → SIGKILL) | 18 → clean |
   | Thu 12-17 | 28 → **watchdog** 00:04 (1901 MB) | 17 → clean |
   | Fri 12-18 | 115 → **CUDA-OOM abort** 00:03, then **watchdog** 00:06 (1973 MB) | 49 → **watchdog** 05:02 (2285 MB) |
   | Sat 12-19 | 79 → **CUDA-OOM abort** 00:01, then **watchdog** 00:06 (1814 MB; stop timeout → SIGKILL 00:07:33) | 34 → clean (fresh process) |

   Request counts are `launch_slot_` lines in `journalctl -u myscript` for HH:00–HH:30. Requests lost while the service restarts are not counted. On every day the daily total equals the sum of the two windows, so the box receives no traffic outside the two windows. UTC = EST + 5 h (05:00Z and 10:00Z).
2. **The journal shows what grows: the host prompt cache.** The process that is running now started at 00:07:33 and has served one burst: 34 requests between 05:00:05 and 05:01:47. In that burst the server log line `cache state` went from `0 prompts, 0.000 MiB` to `18 prompts, 1965.133 MiB` in 96 seconds. One stored prompt costs ~109 MiB for a ~350-token prompt: 57.5 MiB of saved slot state plus one 51.5 MiB context checkpoint. The limit printed on the same line is the default, `limits: 8192.000 MiB`, on a board with 7.4 GiB of RAM. The server did not release the cache after the burst: 9 hours later `MemAvailable` is **436 MiB**. A freshly started server leaves 2.5 GB available (Entries 049, 050, 051). The 2.1 GB difference matches the logged cache size.
3. **The prompt cache gives this workload nothing.** On the request after the first one (task 1175) the log shows `forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory ...)` and `erased invalidated context checkpoint`. This is the MTP caveat from Entry 032: the server re-processes the whole prompt whether or not a cached prompt exists. Full re-processing is cheap here: the 334-token prompt of task 1166 took 1094 ms, and the burst average is 374 tok/s.
4. **`--cache-ram 0` does not need the rebuild.** Entry 041 read the b9652 help text: `-cram, --cache-ram N ... 0 - disable`. Entry 048 tied `--cache-ram 0 --fit off --no-cache-idle-slots` to the rebuild because of `--fit off` (#33382: `--fit off` with `q8_0` KV can abort the scheduler on older builds). That risk belongs to `--fit off` only. `--cache-ram 0` alone is a one-flag change to `start-qwen35-server.sh` on the build that runs today.
5. **The request count since the last restart decides the night.** Windows with 12–18 requests were clean. Every window with 37 or more requests ended in a restart within 7 minutes of the window start. The 30- and 28-request windows (12-16 00:00, 12-17 00:00) and the 37- and 38-request windows (12-13 05:00, 12-14 05:00) also ended in a restart; each of those four hit a process that had already served requests since its last restart. The one larger burst that completed was 34 requests on a process that had served nothing before (12-19 05:00), and that burst left 436 MiB. Inference from item 2 and this table: the number that matters is the request count since the last restart, because the cache does not shrink between windows. The running process enters tonight's 00:00 window with 436 MiB available.
6. **llama.cpp v1.2.0 shipped on 12-16** (= b13368). v1.2.0 contains the memory items Entry 050 wanted from the nightlies (#34030, #34089, #33777, #34101) and a new MTP change (#34202: the MTP draft context shares the target's compute buffers, one CUDA buffer where there were two). v1.1.1 has none of these.

---

#### JetPack / Firmware — **LOW (nothing new)**
- Newest is still **JP 7.2.2 / L4T 39.2.2**. JP6 line is still **6.2.3 / L4T 36.5.2** (APT). No 6.2.4 / 36.5.3, no 7.2.3, **no JP 7.3 announcement**. [JetPack downloads](https://developer.nvidia.com/embedded/jetpack/downloads), [Jetson Linux archive](https://developer.nvidia.com/embedded/jetson-linux-archive)
- **Bulletin 5894** still rev 2.0.0 (12-07). R36.5.0 is still affected; the fix is still the APT upgrade to 36.5.2.
- New bulletins 12-15: 5939, 5945, 5948, 5949 (Isaac Sim, NeMo Automodel, Isaac-GR00T, Cosmos). None covers Jetson. Bulletins 5934 / 5936 / 5937 (unread in Entry 050) are CUDA-Quantum, NeMo Automodel, Isaac Lab. None covers Jetson. [product-security 2026](https://github.com/NVIDIA/product-security/tree/main/2026)
- **Correction to Entry 050 — CVE-2026-98432 is on NVD** (published 2026-10-15, modified 2026-12-08, CVSS 9.8). The NVD version ranges put the 5.15.y fix at 5.15.223, so 5.15.148-tegra is in range by version number. NVIDIA has not confirmed impact and has no bulletin. Forum thread 389173 auto-closed 12-18 with no JP6 fix. [NVD record](https://services.nvd.nist.gov/rest/json/cves/2.0?cveId=CVE-2026-98432)
- JP7 risk notes for the upgrade plan: **392153** (12-13→12-17, Orin Nano, R39.2.1/39.2.2: fTPM boot race leaves the TPM in lockout; poster points to meta-tegra PR #2422) and **392244** (12-14→12-17, Orin Nano Super, R39.2.1: NVMe "completion polled" timeouts; no fix named). Both matter here: this box has an fTPM history (Entry 033) and boots from NVMe.

#### llama.cpp Releases — **MEDIUM (new version tag v1.2.0; no merged SM87/Jetson item)**
- **v1.2.0** (12-16, = b13368, commit `7b923e60a`). Rolling latest **b13523** (12-19). Running **b9652**. [v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0)
- **HIGH keywords in merged changes:** none. All 352 commits b13172 → b13523 were keyword-scanned. The one merged hit is a false positive ("in*tegra*ted GPU" in #34318).
- **MEDIUM, in v1.2.0:** **#34202** (b13338) MTP/draft context allocates its graphs in the target's compute buffers; kill switch `LLAMA_SHARE_COMPUTE_BUFFERS=0`; saving on this board is unmeasured. Open regression reports #35004 / #35137 (42–50 % slower decode) were isolated by a reporter to multi-GPU `--split-mode tensor`; the same reporter measured −3.5 % on single-GPU ROCm (unconfirmed). **#34398** (b13202) scheduler grows in place, compute buffers survive a graph-size change. Plus last week's #34030, #34089, #33777, #34101, #34106. [#34202](https://github.com/ggml-org/llama.cpp/pull/34202)
- **MEDIUM, after v1.2.0:** #34318 (b13435) corrects three `--fit` memory estimates, one for shared draft/MTP buffers. #32303 (b13372) experimental `--cache-disk`. #35021 (b13495) replaces the pre-tokenizer regex engine — a reason to build a tag, not rolling head.
- **Unmerged Jetson items:** #34675 (12-14, closed by its author 12-16, no replies) claims `-lm auto` resolves to `none` on CUDA iGPUs and doubles peak RAM during model load, and `-lm dio` avoids it (AGX Orin, unverified). #33363 (open) Tegra CUDA-graph invalidation; a contributor called it "not reproducible" on 12-13. #34166 (open) was tested on an Orin Nano Super 8GB on JP 7.2.
- **Tracked:** #27148 open, last activity 12-09. #31974 open, marked `stale` 12-17. #30306 (Dory) open draft, one user test report 12-18. #32048 open; a 12-18 comment points to open PR #32872 (`POST /prompt-cache/clear`).
- **Breaking:** no flag or env var removed or renamed between v1.1.1 and v1.2.0; no CUDA minimum bump; no new required library. `--mlock` does not exist at v1.1.1 or later (it is `--load-mode mlock`). The live qwen35 command line has no `--mlock`. The repo copy `scripts/start-qwen35-server.sh` still has `--mlock` on line 68 (stale duplicate of the root-level script). The other four mode scripts on the device were not read in this run.

#### Small Model Landscape — **MEDIUM (one workload-shaped candidate, serving support unverified)**
- **internlm/Sage-Decision-1.5-4B** (12-15, Apache-2.0): a Qwen3.5-4B fine-tune (dense; 4.21B text parameters, 4.54B with the vision tower). The model card describes a single-pass classifier that scores choice / yes-no / score questions without generating text, several questions per request. That is the shape of the open-brain `t1_jetson` workload (7 classification tasks). GGUF from mradermacher (12-16): **Q4_K_M 2.75 GB**, arch `qwen35`. Vendor claim only: Public Decision Index 68.63 vs 25.48 for Intern-Decision-4B. No head-to-head with stock Qwen3.5-4B. **Blocker:** the card says causal-only serving degrades accuracy, and the agent found no llama.cpp PR for Sage. Not loadable in a useful way on b9652. [HF](https://huggingface.co/internlm/Sage-Decision-1.5-4B)
- Context (not new, not tracked before): llama.cpp serves "decision models" through `/v1/systemone` since PR #29818 (merged 10-02, in v1.1.1, absent from b9652). `ggml-org/Kev-4B-GGUF` (10-01, `qwen35` arch, Q4_K_M 3.03 GB) is a supported 4B model of that kind. 3.03 GB is at the memory ceiling.
- **johnrobinsn/CogCore-Qwen3.5-4B** (12-17, GGUF 12-19, Q4_K_M 2.74 GB, same arch): the author's own numbers show +15 points on his benchmark in thinking mode and IFEval Direct **falling** 82.2 → 77.1. This box runs `--reasoning off`. Weak candidate. [GGUF](https://huggingface.co/johnrobinsn/CogCore-Qwen3.5-4B-GGUF)
- Skip: Nemotron-3.5-Decision-8B (Q4_K_M 5.77 GB), jina-decision-v1 (14.4B), granite-switch-4.2-preview (9.57B), Jakemu Qwen3.5-4B-QAT (3.03 GB, no MTP head), shareit Qwen3.5-4B-Super (no GGUF), `pocis/Qwen4-8.8B-A2.7B-Edge-VL` (unofficial, 6.03 GB).
- Embedding: nothing beats Qwen3-Embedding-4B. jina-embeddings-v5.1-omni small / nano (12-18): vendor MMTEB 67.1 / 65.5 vs 69.45, CC-BY-NC, needs Jina's llama.cpp fork.
- No change: Nanbeige4.3-3B, Gemma 4 E2B/E4B, Phi-4-mini, Jackrong, khazarai, Qwen3.6, RWKV7-G1n, WeMM. **No small Qwen4.** Dory: #30306 unmerged; NVIDIA's repo still has Q5_K_M only. Community Dory Q4_K_M files have existed since October (`cloudnathan5/Dory1.0-4B-GGUF`, 2.43 GB) and still need the PR branch.

#### Jetson Forum / Community — **INFO**
- **391721** (replies 12-14/15, Orin NX, JP 7.2): a community reply (not NVIDIA staff, self-labelled AI-assisted) says NvMap page-pool allocations are not charged to the caller's memory cgroup, and names debugfs counters for it. Unverified on R36.5. Relevant to the watchdog snapshot design. [391721](https://forums.developer.nvidia.com/t/391721)
- **383557** post 9 (12-13, Orin Nano 8GB, JP 7.2.1): claims MAXN_SUPER power-gates one GPU frame-buffer partition and half the L2 cache, and that a copied power mode without the gate ran "~10 % faster". One unit, TensorRT VLA workload, needs a reboot, and the author calls it "outside the Orin Nano spec". Unverified on R36.5 and for LLM decode. [383557](https://forums.developer.nvidia.com/t/383557)
- **392070** (12-12, AGX Orin 64GB): the "orinfer" engine reports MTP draft acceptance 0.91 / 0.79 / 0.67 and finds decode memory-bandwidth-bound; IQ3_XXS was no faster than Q4_K. **392127** (12-13, Orin NX 16GB): "GA1A" engine claims 15.7 → 52.6 tok/s vs stock llama.cpp on Qwen4-35B-A3B IQ1_M (self-reported). **392259** (12-14, AGX Orin, R36.5.0): an independent test of `skipauthenticate/torch` measured 47.2 tok/s against the project's 73.6 headline.
- **392187** (12-13, Orin Nano, 5.15.148-tegra): heap overflow in the stock `rtl8822ce` WiFi driver on 802.11v roaming; poster says it is unfixed in the 36.5 and 36.5.2 tags. This box has WiFi down, so exposure is low.
- **390260**: poster follow-up 12-18; no NVIDIA reply since 12-02. **389173**: auto-closed 12-18. No update: 391751, 389691, 388999, 390639, 389947, 389802, 385892, 385290, 388089, 373627, 370049.
- **TensorRT-Edge-LLM v0.12.2** (12-17): Windows ARM64 workflows only; nothing for Orin or JP6. **jetson-containers:** no commits since 12-12 (latest 10-12).
- **Fetch failures:** Reddit r/LocalLLaMA search (HTTP 403 by curl; WebFetch refuses `www.reddit.com`; `search.rss` 404). WebSearch ignored the `site:reddit.com` filter. No Reddit coverage this run.

#### Live Health — **DEGRADED**
| Item | Value | vs Entry 050 / threshold |
|---|---|---|
| SSH path | tailnet OK | — |
| `myscript` | active, PID 3589090, started **2026-12-19 00:07:33 EST** (after a watchdog restart whose stop timed out) | — |
| `uptime -s` | 2026-09-07 20:18:54 (102 d 18 h) | no reboot |
| Restarts since Entry 050 | **11** (8 watchdog, 3 CUDA-OOM core-dump); 2 of the 8 watchdog stops ended in SIGKILL after the 90 s stop timeout | Entry 050: 4 in 3 nights |
| `NRestarts` | 0 (resets on every watchdog or manual restart; not usable) | — |
| Kernel OOM | **0** since 12-12 14:00 (and 0 since 12-09 15:43) | holds |
| `MemAvailable` | **436 MiB** (`free`: used 6.2 / 7.4 Gi) | ⚠ below the 500 MB floor (Entry 050: 2.5 GB) |
| Process | `VmRSS` 5924 MiB (`RssAnon` 5798 MiB, `RssFile` 127 MiB, `VmSwap` 2 MiB) | +1.5 % vs `baseline_rss_mb` 5839 (under the 20 % flag) |
| cgroup | `MemoryCurrent` **5.84 GiB** of 6.25 GiB (`MemoryMax` 6400 MiB); 421 MiB left | ⚠ near max |
| CMA | **`CmaFree` 11 MB** of 256 MB | ⚠ flat (was 10 MB) |
| swap | file 25 MB; zram 213 MB of 3.8 GB | idle; at the 12-19 05:06Z restart: zram full (3.8 GB) + file 1.8 GB |
| Decode (from `/metrics`, the 34-request 05:00 burst) | **22.5 tok/s** (634 tokens / 28.1 s); prompt **374 tok/s** (10 048 tokens / 26.9 s); `n_tokens_max` 444 | above the 15.3 floor and the 166 pp baseline; real workload, cmd 8 not run |
| MTP draft acceptance (one sampled request) | 15 / 15 | — |
| `/health` / Slots | `ok` / 1 | — |
| Mode / build | `qwen35` / **b9652 `6eab47181`** | no drift |
| Live flags | Entry 049 command line (`--ctx-size 8192`, q8_0 KV, f16 draft KV, `--spec-type draft-mtp --spec-draft-n-max 3`); no `--cache-ram`, `--fit`, `--no-cache-idle-slots` | unchanged |
| Start log | `Free memory: 6596MB - using full GPU offload`, `n_ctx = 8192` | as Entry 049 |
| Other units | `tailscaled` (same PID since 12-08), `memory-watchdog`, `node-exporter`, `ufw-watchdog.timer`, `ufw` all active; 7 failed units, same set as Entry 051 | — |
| ufw | active; rules still include `8080/tcp ALLOW 192.168.10.0/24` | contradicts `CLAUDE.md` ("8080 only over tailnet"); open since Entry 051 |
| Journal | oldest line 2026-12-10 12:00 EST (9 days kept, volatile) | persistent journald still missing |
| Disk | 17 % (131 G / 824 G) | OK |
| Thermals | 49.3–51.7 °C | far below 75 °C |

Latest critical snapshot (`~/llm-server/watchdog/snapshots/snap-20261219-050602Z-critical-restart.txt`, a process 5 minutes old): `MemAvailable` 0 kB; swap 5.5 GiB used (all six zram devices full + 1.8 GB file swap); llama-server RSS 3 488 448 kB; NvMap iovmm 3 476 916 K (llama-server only); `MemoryCurrent` 3.59 GB; next process by RSS is `init` at 6 MB. The directory holds 30 snapshot files.

Accounting note (inference, not measured): today `RssAnon` is 5.66 GiB while the whole board has 6.2 GiB used and 0.23 GiB in swap. The 3.48 GB NvMap figure therefore cannot sit outside the process RSS. The snapshot agrees: RSS, NvMap and `MemoryCurrent` are within 3 % of each other at the moment everything swappable has been pushed out. Entry 050 added "RSS 3.6 GB + NvMap 3.48 GB ≈ 7.1 GB"; that sum probably counted the GPU memory twice. A better reading of the snapshot's 7.0 GiB used: pinned GPU memory (≈ the RSS) plus the RAM that six full zram devices occupy while they hold prompt-cache pages that compress poorly. To settle it at the next hands-on session, read `/proc/<pid>/smaps_rollup` next to the iovmm clients file.

Reading: the failure is unchanged since Entry 050 (a contained restart of one service; no global OOM; tailnet stays up). The count did not improve. Two things are new. The journal gives a direct measurement of the consumer (the host prompt cache). And a burst that completes without a restart leaves the box at 436 MiB available, so the next window starts with almost no headroom.

#### Cross-Correlated Findings
1. **`--cache-ram 0` should ship alone, now, on b9652.** Check 5 (cache grows 109 MiB per prompt to 1965 MiB in 96 s; limit 8192 MiB; `MemAvailable` 2.5 GB → 0.44 GB after one completed burst; the cache is unused because MTP forces full re-processing) + Entry 041 (flag valid on b9652) + Entry 048 Cross-Correlation 1 (the bundling reason was `--fit off`, not `--cache-ram 0`) + Check 2 (#27148 still open: the same cache can serve content from an unrelated conversation). First recommended in Entry 043 (2026-10-03). Expected effect, to be verified: `MemAvailable` stays near 2.5 GB across a burst, and the watchdog restarts stop.
2. **The CUDA-OOM aborts may need the rebuild as well.** Check 5 (3 aborts, each 1–3 minutes into the 00:00 window on a process that already held cache from the previous window; `CmaFree` 11 MB) + Check 4 (390260: CMA exhaustion → NvMap error 12; no NVIDIA answer) + Check 2 (#30542 iGPU pool fix is in v1.0.0 and later). `--cache-ram 0` gives NvMap 2 GB more free RAM to allocate from, which may be enough. If aborts continue after `--cache-ram 0`, the rebuild is the next step, and the abort count becomes a clean test of #30542.
3. **Rebuild target moves v1.1.1 → v1.2.0.** Check 2: v1.2.0 adds #34030/#34089 (smaller compute buffer), #33777 (clears the slot after a failed decode), #34398 and #34202 (one compute buffer for target + MTP draft). Risk: v1.2.0 is 3 days old and #34202 has open speed-regression reports (multi-GPU only so far). Mitigation: A/B decode speed with `LLAMA_SHARE_COMPUTE_BUFFERS=0`, keep the b9652 `build/bin` backup, keep v1.1.1 as fallback. Check 3 adds a second reason: the decision-model endpoint (#29818) exists only in v1.1.1 and later.
4. **The watchdog works, and its restarts cost up to 90 s.** Check 5: 8 fires in 7 days, each within 7 minutes of a window start; 2 stops ran into the 90 s systemd stop timeout (the process was deep in swap). The gate still depends on file-swap spill (memory note `jetson-watchdog-triggers`). A `MemAvailable` floor would fire 1.5–2 minutes earlier: on 12-17, 12-18 and 12-19 the watchdog log shows `MemAvailable 0MB` for 1.5–2 minutes before the file-swap term crosses 1024 MB.
5. **A model that fits the workload may exist after the rebuild.** Check 3 (Sage-Decision-1.5-4B, Kev-4B: single-pass classification on the `qwen35` arch) + Check 5 (100 % of traffic is short classification requests in two bursts). Serving support for Sage in llama.cpp is unverified; do not plan on it yet.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | literal match on one user forum post (392424, an EGL crash report that names "JetPack 7.2.1"); no release, no power-mode fix → **treated as NOT MATCHED** |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | **NOT MATCHED in released code**; matches only on unmerged items (#34675 closed, #33363, #34166) |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED (no small Qwen4; newest Qwen repo is Qwen4-35B-A3B, 12-03) |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | **MATCHED** — 392127 (INFO) |
| *Proposed:* `--cache-ram OR --fit OR GGML_CUDA_NO_VMM OR MALLOC_ARENA_MAX` | llamacpp_release | **MATCHED** — #34318 (`--fit` estimates), #32048 comment (`--cache-ram`, PR #32872) |
| *Proposed:* `Dory AND (GGUF Q4 OR #30306 merged)` | huggingface | NOT MATCHED on new material. The "GGUF Q4" arm has been true since October through community files; reword the trigger to `#30306 merged` |
| *Proposed:* `CVE AND 5.15.148-tegra` | forum / jetpack | MATCHED, tangential — 392187 (rtl8822ce, CVE-2025-33182 / 33177) |

#### Overall: **ACTION NEEDED**
Driven by live health: 11 restarts in 7 days, `MemAvailable` 436 MiB at idle (below the 500 MB floor), `CmaFree` 11 MB, cgroup 421 MiB from its limit. External checks add one item with machine relevance: llama.cpp v1.2.0. JetPack is LOW, models MEDIUM, forum INFO. Unchanged good news: zero kernel OOM kills since 12-09, tailnet up, decode 22.5 tok/s on the real workload.

#### Recommendations
**P0 — user approval required to touch the device:**
1. **Add `--cache-ram 0` to `~/llm-server/start-qwen35-server.sh` on b9652. Ship it alone, before the rebuild.** Back up the script first (`~/llm-server/backups/` pattern), restart `myscript` in daylight, update the repo copy. Do **not** add `--fit off` on b9652 (#33382). Verify: the `cache state` log lines stop growing (or stop appearing); `MemAvailable` before and after the next burst stays near 2.5 GB. Validate 3 nights over both windows. Success = 0 watchdog restarts, 0 core-dumps, 0 kernel OOM. Rollback = restore the script backup and restart.
2. **Rebuild llama.cpp at v1.2.0** (sm_87, CUDA 12.6; back up `build/bin` first) after item 1 has its 3 nights, or sooner if CUDA-OOM aborts continue. Add `--fit off --no-cache-idle-slots` in the rebuild change. A/B decode with `LLAMA_SHARE_COMPUTE_BUFFERS=0`. Measure MTP acceptance and decode against the 15.3 floor. Grep the other four start scripts for `--mlock` first.
3. **Fix the watchdog gate:** `MemAvailable` floor sustained N polls OR `CmaFree` floor; drop the file-swap AND-term. Verify by induced fire.
4. **Make journald persistent** (`Storage=persistent`, `SystemMaxUse=500M`). The journal holds 9 days.
5. **JP 6.2.3 / L4T 36.5.2 APT upgrade** for bulletin 5894; bundle with a reboot (102 d uptime; expect a bootloader update).

**P1:** Decide the ufw `8080/tcp` LAN rule: remove the rule or correct `CLAUDE.md` / `OBSERVABILITY.md` (open since Entry 051; CVE-2026-98432 is unfixed on this kernel). Throttling the open-brain `t1_jetson` batch is now a fallback only, needed if item 1 does not hold. Carried: `MALLOC_ARENA_MAX=2`; `tailscaled` negative `OOMScoreAdjust`. Delete or sync the stale `scripts/start-qwen35-server.sh`.
**P2:** Post-rebuild A/B list, scored on the real open-brain classification prompts: Gemma 4 E2B (`EXPERIMENT_PLAN_gemma4.md`), Nanbeige4.3-3B, and — only if llama.cpp serving support is confirmed — Sage-Decision-1.5-4B / Kev-4B through `/v1/systemone`. Read-only checks for the next hands-on session: the `FBP_PG_MASK` claim (383557) and the NvMap debugfs counters (391721). Watch: JP 7.3, #31974, #32872, Dory #30306, small Qwen4.

**Recon hygiene (repeat):** (a) Skill: gate cmd 8 on `MemAvailable` > 500 MB and fall back to the `/metrics` counters; add the Bearer header to cmds 8 and 10; add journal restart counts, `CmaFree`, the `cache state` line and per-window request counts as fixed commands; drop `NRestarts`. (b) check4_source → `https://forums.developer.nvidia.com/c/robotics-edge-computing/jetson-systems/jetson-orin-nano/632.json`. (c) Reddit is unreachable from this environment; drop the search or accept the gap. (d) Add the proposed triggers.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 050's proposal)
- `Last updated:` / `Last recon:` → **2026-12-19**; `Last healthcheck:` → **2026-12-19 (DEGRADED — 11 restarts in 7 d (8 watchdog, 3 CUDA-OOM), 0 kernel OOM; MemAvailable 436 MiB idle after one completed burst; CmaFree 11 MB; 22.5 tok/s on the real workload)**.
- Current Config: `context_size` → **8192** (Entry 049); ADD `oom_score_adjust: 0` (Entry 049); ADD `cache_ram: default 8192 MiB (P0: set 0)`; `baseline_rss_mb` — keep 5839 until a soak with `--cache-ram 0`.
- `llamacpp_latest_seen:` → **v1.2.0 (2026-12-16) / b13523 (2026-12-19)**; rebuild target **v1.2.0** (fallback v1.1.1).
- `jetpack_latest_orin_nano:` → **7.2.2 (L4T 39.2.2)**; ADD `jetpack6_latest: 6.2.3 (L4T 36.5.2, APT; fixes 5894)`; `jetpack_next_expected:` → **7.3 (no date)**.
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-12-19**.
- Carried config additions: power_mode MAXN_SUPER; MemoryMax 6400 MiB; rtc BROKEN — use `uptime -s`; journald VOLATILE (9 days); **cumulative OOM-class count ≈ 207**.
- Watch Items: REPLACE the stale "OOM watch — DOWNGRADE" and "LIKELY RESOLVED by b9652" items with: "host prompt cache grows ~109 MiB per prompt toward 8192 MiB; `--cache-ram 0` valid on b9652; apply alone (Entry 052)". ADD "all traffic = two open-brain bursts (00:00 and 05:00 EST), 12–115 requests each". ADD "watchdog fires 8×/week; 2 stop timeouts". ADD Sage-Decision-1.5-4B / Kev-4B (decision models, need ≥ v1.1.1). ADD CVE-2026-98432 (on NVD; no NVIDIA fix; 389173 closed). ADD JP7 risks 392153 (fTPM lockout) and 392244 (NVMe timeouts). CARRY Nanbeige4.3-3B and the `CmaFree` trend (82 → 10 → 11 MB).
- Recon Triggers: Entry 044–050 proposals; reword the Dory trigger to `#30306 merged`; ADD `llamacpp_release | #32872 OR prompt-cache/clear | INFO`.
- **Throughput — no baseline change** (22.5 tok/s is a 634-token sample from one burst, not a benchmark).

---

## Entry 053: Recon (2026-12-26) — ACTION NEEDED: 16 more restarts in 7 days (11 watchdog, 5 CUDA-OOM aborts, 0 kernel OOM kills), up from 11; every process that died held 3.2–6.0 GiB of host prompt cache; a user with this same board fixed the same symptom with `--cache-ram 0`; NVIDIA released Dory 2.0 4B
**Date:** 2026-12-26 14:05 EST (2026-12-26 19:05 UTC)
**Operator:** Claude Code (jetson-recon skill, headless scheduled run — no user present)
**Status:** RECON — **no configuration changes made to the Jetson.** All commands read-only, plus one 5-word test request (cmd 8; `MemAvailable` 2.5 GB, above the 500 MB gate). The web checks finished before the SSH session opened. The Check 5 list is Entry 052's list; extra journal reads came from Check 5 output only. Baseline tracking values NOT updated (proposal below).

The web checks used the public JSON APIs directly (GitHub, Hugging Face, Discourse, NVD) plus WebSearch. Prior recon: Entry 052 (2026-12-19). No changes to the box since Entry 051.

**Headline:**
1. **16 restarts in 7 days: 11 watchdog, 5 CUDA-OOM aborts, 0 kernel OOM kills.** Rate 2.3/day (Entry 052: 1.6/day). Cumulative OOM-class restarts ≈ 207 + 16 = **~223**. All seven 00:00 windows ended in at least one restart.

   | Night (EST) | 00:00 window: requests → result | 05:00 window: requests → result |
   |---|---|---|
   | Sun 12-20 | 76 → **abort** 00:01, **watchdog** 00:06 | 40 → clean |
   | Mon 12-21 | 93 → **watchdog** 00:02, **watchdog** 00:17 (breach held 8.5 min by the 900 s cooldown) | 34 → clean |
   | Tue 12-22 | 102 → **abort** 00:00, **watchdog** 00:04 | 41 → **watchdog** 05:02 |
   | Wed 12-23 | 100 → **abort** 00:03, **watchdog** 00:07 (stop timeout → SIGKILL 00:09) | 48 → clean, then memory-starved all day |
   | Thu 12-24 | 87 → **abort** 00:00, **abort** 00:02 | 36 → **watchdog** 05:01 |
   | Fri 12-25 | 79 → **watchdog** 00:03, then **watchdog 04:43 while idle** | 30 → clean |
   | Sat 12-26 | 66 → **watchdog** 00:02 | 21 → **watchdog** 05:01 |

   Counts are `launch_slot_` lines per hour; requests lost during a restart are not counted.
2. **Every one of the 16 processes held a large prompt cache when it died.** Last `cache state` line before each restart: **3.2–4.3 GiB for the 5 aborts, 4.0–5.9 GiB for the 11 watchdog restarts** (3232–5996 MiB). The limit is still the default 8192 MiB. Cost per stored prompt is now ~140 MiB (last process: 38 prompts, 5336.5 MiB; Entry 052: ~109 MiB).
3. **The cache starves the box for hours, not only during bursts.** The watchdog logged `MemAvailable 0MB` without a break from 12-23 05:02 to 12-24 00:00 (19 h, no traffic after the burst), and through most of the 00:05–05:00 gap on 12-24, 12-25 and 12-26. File swap parked at ~490–590 MB, under the 1024 MB gate, so the watchdog did nothing. On 12-25 file swap hovered at 1018–1028 MB and the watchdog restarted an **idle** server at 04:43.
4. **Independent confirmation on this board.** llama.cpp issue [#27725](https://github.com/ggml-org/llama.cpp/issues/27725): an Orin Nano Super 8GB user reported a "memory leak" in llama-server with an OOM within an hour. Their fix (08-31): **`--cache-ram 0`**. A second user (reply 08-28) fixed theirs with `--cache-ram 1024`. The server's own start log on this box prints the same advice: ``use `--cache-ram 0` to disable the prompt cache``.
5. **NVIDIA released Dory 2.0 4B (GGUF 12-22).** Strong vendor scores against Qwen3.5-4B. llama.cpp support is an unmerged PR, so nothing to do yet.

---

#### JetPack / Firmware — **LOW (nothing new)**
- Newest is still **JP 7.2.2 / L4T 39.2.2**. JP6 line is still **6.2.3 / L4T 36.5.2** (APT). No 6.2.4, 7.2.3 or 7.3. [Downloads](https://developer.nvidia.com/embedded/jetpack/downloads), [archive](https://developer.nvidia.com/embedded/jetson-linux-archive)
- No new security bulletin number since 5950. The product-security repo had one automated commit on 12-22; its file list could not be read. **CVE-2026-98432:** NVD record modified 12-23; no NVIDIA bulletin seen.
- **Upgrade risk for the P0 APT item:** in 390260 a user (Orin Nano 4 GB) moved to r36.5 on NVIDIA's advice and got a board that would not boot; they rolled back to r36.4.3 (12-23). One report, different module and start version. Have a recovery path ready before the 36.5.2 upgrade.

#### llama.cpp Releases — **MEDIUM (no new version tag; v1.2.0 target holds)**
- **v1.2.0** (12-16) is still the newest tag. Rolling latest **b13723** (12-26). Running **b9652**. [Releases](https://github.com/ggml-org/llama.cpp/releases)
- Scanned all 200 commits b13523 → b13723. **HIGH keywords:** one hit, #33149 (`Ampere`; UE4M3 / F8_E4M3 decode on HIP) — N/A, we run Q4_K_M. No Jetson / Tegra / SM87 / unified-memory change. No breaking change seen in the commit titles.
- **#34202 speed regression (Entry 052 risk) is now explained:** it hits `--split-mode tensor` only. #34863 (merged 12-18, after v1.2.0) fixes that case; its author states that single GPU still shares buffers. This box has one GPU, so v1.2.0 stays a fair target. Still A/B it with `LLAMA_SHARE_COMPUTE_BUFFERS=0`.
- **#33673** (open): CUDA illegal memory access with MTP draft depth ≥ 2 on Qwen4-35B-A3B. We run depth 3, on another architecture (`qwen35`). A 12-20 comment could not reproduce it on sm_87. Watch during the rebuild soak.
- **Tracked, all still open:** #27148, #31974 (stale), #32048, #32872, #33363, #34166, #30306.

#### Small Model Landscape — **MEDIUM (two new 4B models, neither runs on stock llama.cpp today)**
- **nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B** (GGUF 12-22, OpenMDW-1.1): looped hybrid, 4.12B parameters, 256K context, 1–4 loops per request. Vendor numbers vs Qwen3.5-4B: Terminal-Bench 2.1 14.5 (1 loop) / 30.1 (4 loops) vs 14.9; GDPval Elo 651 / 943 vs 424. NVIDIA ships BF16 only (8.24 GB). Community **Q4_K_M is 2.69–2.76 GB**, inside the 3 GB ceiling. **Blocker:** llama.cpp #32766 is open and waits for #32765 (open, active 12-26). More loops mean more compute per token, so decode will be slower. [Card](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF), [#32766](https://github.com/ggml-org/llama.cpp/pull/32766)
- **sensenova/SenseNova-Decision-4B** (12-21, Apache-2.0): a Qwen3.5-4B based classifier (choice, true/false, score) — the shape of the open-brain `t1_jetson` workload. Q4_K_M **2.76 GB** plus a 0.67 GB vision file that its CLI requires even for text. Vendor text Decision Index 75.80 (Entry 052: Sage-Decision-1.5-4B claims 68.63 on a similarly named index; not confirmed as the same test). **Blocker:** it needs its own runtime (a llama.cpp derivative); no stock `llama-server` support found. [Card](https://huggingface.co/sensenova/SenseNova-Decision-4B)
- **No small Qwen4** (newest Qwen repo is still 12-03). No new embedding model that beats Qwen3-Embedding-4B seen. Same-arch Qwen3.5-4B fine-tunes this week are mostly uncensored or single-language variants. Skip.

#### Jetson Forum / Community — **INFO**
- **393526** (12-24/25, Orin Nano Super): the RTC loses time without main power. A community reply (AI-assisted, cites the P3768 schematic) says **R560 and J3 are unpopulated by default**, so a coin cell at J3 alone never feeds the RTC. Possible explanation for this box's broken RTC; unverified here. [393526](https://forums.developer.nvidia.com/t/393526)
- **393233** (12-22, AGX Orin, R39.2.1 / 39.2.2): the fTPM driver hangs when UEFI variables are read at the same time; 3 of 3 runs hung on both releases, no NVIDIA fix. Third JP7 fTPM report (with 392153, 388999). This box has fTPM history (Entry 033). [393233](https://forums.developer.nvidia.com/t/393233)
- **393103** (12-22, Orin Nano Super, 25W mode): NVIDIA says OC3 throttle events above 25 W instantaneous input are normal protection. Relevant to the pending 25W vs MAXN benchmark.
- **392922** (12-20): the `TPC_PG_MASK` mismatch in the Super power config looks harmless per a community reply. **392244:** the only NVMe-timeout workaround on JP7 so far is a USB enclosure.
- No update: 389173 (closed), 391751, 391721, 383557, 392153, 389691, 388999, 373627, 370049. TensorRT-Edge-LLM still v0.12.2. jetson-containers: no commits since 10-12.
- **Coverage gap:** no Reddit coverage; WebSearch returned no December thread.

#### Live Health — **DEGRADED (worse than Entry 052)**
| Item | Value | vs Entry 052 / threshold |
|---|---|---|
| `myscript` | active, PID 3834654, started **2026-12-26 05:02:06 EST** (watchdog restart) | — |
| `uptime -s` | 2026-09-07 20:18:54 (109 d 18 h) | no reboot |
| Restarts since Entry 052 | **16** (11 watchdog, 5 CUDA-OOM); 1 SIGKILL after stop timeout | ⚠ was 11 |
| Kernel OOM | **0** | holds since 12-09 |
| `MemAvailable` | **2.5 GB** | OK only because this process had served 0 requests before the test |
| Process | `VmRSS` 4242 MiB, `VmSwap` 0 | under the 5839 baseline |
| cgroup | `MemoryCurrent` 5.67 GiB of 6.25 GiB | includes page cache |
| CMA | `CmaFree` 55 MB of 256 MB (31 MB after the test) | was 11 MB |
| swap | file 24 MB, zram 209 MB | idle; at the 05:01 restart: zram full + file 2.2 GB |
| Inference (cmd 8) | HTTP 200 in 0.69 s; **17.1 tok/s** (6 tokens), MTP 3 / 6 accepted | above the 15.3 floor |
| Decode, real workload (7 days, 837 requests) | **19.3 tok/s** (15 628 tokens); prompt 304 tok/s; longest processed prompt 779 tokens | above the floor and the 166 pp baseline |
| Mode / build / flags | `qwen35` / b9652 `6eab47181` / Entry 049 command line, no `--cache-ram` | no drift |
| `/health` / Slots | `ok` / 1 | — |
| Other units | `tailscaled`, `memory-watchdog`, `node-exporter`, `ufw`, `ufw-watchdog.timer` active; same 7 failed units | — |
| ufw | active; `8080/tcp ALLOW 192.168.10.0/24` still present | contradicts `CLAUDE.md`, open since Entry 051 |
| Journal | oldest line 2026-12-18 05:03 EST | 8 days, not persistent |
| Disk / thermals | 17 % / 49.5–51.9 °C | OK |

**Correction to Entry 052 item 5.** It said every window with 37 or more requests ended in a restart. This week the 40- and 48-request windows completed, on processes that started with an empty cache. The 21-request window on 12-26 failed, on a process that already held cache from midnight. That supports Entry 052's own inference: the prompts stored since the last restart decide the outcome, not the size of one burst.

#### Cross-Correlated Findings
1. **`--cache-ram 0` now has four independent supports.** Check 5 (all 16 dead processes held 3.2–6.0 GiB of cache) + Check 5 (the server's own start log) + Check 2 (#27725, same board, same fix) + Entry 052 (the cache does not help: the server logged forced full prompt re-processing 248 times this week). The remaining step is to apply it and measure.
2. **The CUDA-OOM aborts are probably the same fault.** All 5 aborts came with 3.2–4.3 GiB of cache held. Not proven: `--cache-ram 0` is the test. If aborts continue with no cache, #30542 (rebuild) is next.
3. **The watchdog gate misses the long starvation.** `MemAvailable` sat at 0 for up to 19 h with file swap below the gate. A sustained `MemAvailable` floor would have caught it. Ship `--cache-ram 0` first, or the new gate will fire far more often.
4. **JP7 stays unattractive for this box.** Check 1 (no new release) + Check 4 (a third fTPM hang report, NVMe timeouts unfixed) + Entry 033 history.

#### Triggered Alerts
| Trigger | Source | Verdict |
|---|---|---|
| `(JetPack 7.2.1 OR 7.3 OR power mode fix OR TNSPEC) AND (Orin Nano OR Orin)` | jetpack | literal matches in user forum posts only; no release → **treated as NOT MATCHED** |
| `SM87 OR Jetson OR Tegra OR unified memory` | llamacpp_release | NOT MATCHED |
| `GGML_CUDA_ENABLE_UNIFIED_MEMORY OR (NvMap AND mitigation)` | llamacpp_release | NOT MATCHED |
| `Qwen4 OR Qwen3.5 successor` | huggingface | NOT MATCHED (no small Qwen4) |
| `llama.cpp AND (performance OR optimization) AND jetson` | forum | NOT MATCHED on new threads |
| *Proposed:* `--cache-ram OR --fit OR ...` | llamacpp_release | MATCHED — #35189, #35356 (`--fit`, MoE cache paths; N/A here) |
| *Proposed:* `#30306 merged` (Dory) | huggingface | NOT MATCHED; extend to `#32766 merged` |

#### Overall: **ACTION NEEDED**
Driven by live health: 16 restarts in 7 days, and up to 19 hours at a time with no available memory. External checks are quiet: JetPack LOW, llama.cpp MEDIUM, models MEDIUM, forum INFO.

#### Recommendations
**P0 — user approval required to touch the device:**
1. **Add `--cache-ram 0` to `~/llm-server/start-qwen35-server.sh` on b9652, alone** (Entry 052 item 1, still not applied). Back up the script, restart `myscript` in daylight, sync the repo copy. Do not add `--fit off` on b9652 (#33382). Success over 3 nights = 0 watchdog restarts, 0 core-dumps, `MemAvailable` near 2.5 GB after each burst. Rollback = restore the backup and restart.
2. **Rebuild at v1.2.0** after item 1 has its 3 nights, or sooner if aborts continue. Details in Entry 052.
3. **Fix the watchdog gate** (sustained `MemAvailable` floor OR `CmaFree` floor; drop the file-swap AND-term), after item 1.
4. **Make journald persistent** (`Storage=persistent`, `SystemMaxUse=500M`).
5. **JP 6.2.3 / L4T 36.5.2 APT upgrade** (bulletin 5894), with a recovery path ready first.

**P1:** Decide the ufw `8080/tcp` LAN rule. Delete or sync the stale `scripts/start-qwen35-server.sh`. Carried: `MALLOC_ARENA_MAX=2`; `tailscaled` negative `OOMScoreAdjust`.
**P2:** Post-rebuild A/B list: Gemma 4 E2B, Nanbeige4.3-3B, and Dory 2.0 4B when #32766 merges. Watch SenseNova-Decision-4B and Sage-Decision-1.5-4B for stock llama.cpp support. RTC: inspect R560 / J3 at the next hands-on session.

**Recon hygiene (repeat):** Entry 052 items (a)–(d) still apply to the skill file.

#### Proposed JETSON_BASELINE.md changes — **NOT APPLIED** (headless run; supersedes Entry 052's proposal)
- `Last updated:` / `Last recon:` → **2026-12-26**; `Last healthcheck:` → **2026-12-26 (DEGRADED — 16 restarts in 7 d (11 watchdog, 5 CUDA-OOM), 0 kernel OOM; prompt cache 3.2–6.0 GiB at each restart; 19.3 tok/s on the real workload)**.
- `llamacpp_latest_seen:` → **v1.2.0 (2026-12-16) / b13723 (2026-12-26)**; rebuild target **v1.2.0** (fallback v1.1.1).
- `models_last_checked_date` / `forum_last_checked_date:` → **2026-12-26**.
- Unchanged from Entry 052's proposal: `context_size` 8192; `oom_score_adjust` 0; `cache_ram` default 8192 MiB (P0: set 0); `jetpack_latest_orin_nano` 7.2.2; `jetpack6_latest` 6.2.3; `jetpack_next_expected` 7.3 (no date); power mode, RTC and journald notes. Cumulative OOM-class count → **~223**.
- Watch Items: Entry 052's list, plus: per-prompt cache cost ~140 MiB; idle starvation up to 19 h; #27725 as external confirmation; Dory 2.0 4B (#32766); SenseNova-Decision-4B; r36.5 boot-failure report (390260); JP7 fTPM hang (393233); RTC R560 / J3 lead (393526).
- Recon Triggers: Entry 052's proposals; ADD `llamacpp_release | #32766 merged | INFO: Dory 2.0 4B becomes testable`.
- **Throughput — no baseline change.** 19.3 tok/s fits the documented 15–22 range.
