#!/bin/bash
# Qwen3.5-4B + MTP self-speculative decoding — DEFAULT qwen35 mode on port 8080
# PROMOTED 2026-06-16 from the Phase 3 experiment slot (LAB_NOTEBOOK Entry 027 CS-C, Entry 031/032).
#
# Base Qwen3.5-4B-Q4_K_M weights with the MTP (multi-token prediction) draft head
# embedded in the GGUF, enabling self-speculative decoding. llama.cpp b9652.
# Output is LOSSLESS vs plain Qwen3.5-4B (speculative decode verifies every token);
# only decode speed changes. Validated by a ~28h soak: stable, no leak, no OOM,
# RSS plateaued ~5839MB. Throughput vs plain 15.3 tok/s: +47% reasoning, +22% code,
# +8% prose/Q&A, ~0% long-gen (acceptance 49-90%, ~61% cumulative).
#
# MTP leaks (#23635 prefill+quantized-KV, #23461 sleep) are fixed in b9652 (#23907/#24108).
# Draft KV kept f16 (-ctkd/-ctvd): MTP is a single draft layer; quantizing it saves nothing
#   but doubles dequant cost. Main KV stays q8_0 for the 32K context budget.
# No --mlock (removed Entry 029: no-op on this box + hurts OOM resilience).
# Logging left ON (no --log-disable) to keep draft-acceptance + reprocessing visibility in
#   production; safe to re-add --log-disable later once trusted.
# To roll back to plain Qwen3.5-4B: restore from ~/llm-server/backups/qwen35-pre-mtp-2026-06-16/.

MODEL="$HOME/llm-server/models/Qwen3.5-4B-MTP-Q4_K_M.gguf"
LLAMA_SERVER="$HOME/llm-server/llama.cpp/build/bin/llama-server"
PORT=8080

# 2026-12-09 (homeserver #65): the 5 GB python "page-cache eviction" balloon was REMOVED.
# On every restart it forced a fresh global OOM storm (it killed tailscaled, udevd, ...).
# The unit's ExecStartPre (cma-compact.conf) already drops caches + compacts memory.
FREE_MB=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
if [ "$FREE_MB" -gt 3500 ]; then
    GPU_LAYERS=999
    echo "Free memory: ${FREE_MB}MB - using full GPU offload (999 layers)"
else
    GPU_LAYERS=0
    echo "Free memory: ${FREE_MB}MB - insufficient for GPU offload, using CPU-only"
fi

exec "$LLAMA_SERVER" \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --api-key-file /home/claude/llm-server/.apikey \
    --port "$PORT" \
    --metrics \
    --alias qwen3.5-4b \
    --ctx-size 8192 \
    --n-gpu-layers "$GPU_LAYERS" \
    --n-gpu-layers-draft "$GPU_LAYERS" \
    --threads 1 \
    --parallel 1 \
    --flash-attn on \
    --reasoning off \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --cache-type-k-draft f16 \
    --cache-type-v-draft f16 \
    --spec-type draft-mtp \
    --spec-draft-n-max 3
