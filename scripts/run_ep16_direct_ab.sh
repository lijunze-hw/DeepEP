#!/usr/bin/env bash
# 在已装好本提交 wheel、16 卡均已空闲的单台 UBX 上运行。
set -euo pipefail
: "${MASTER_ADDR:?set MASTER_ADDR}" "${MASTER_PORT:?set MASTER_PORT}" "${DEEPEP_SHMEM_ENDPOINT:?set DEEPEP_SHMEM_ENDPOINT}"
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: bash scripts/run_ep16_direct_ab.sh NEW_OUTPUT_DIR}
mkdir "${out}"
DEEPEP_LL_RUN_REVISION=$(git -C "$root" rev-parse HEAD)
export DEEPEP_LL_RUN_REVISION
for shape in 32:32 32:64 64:64; do
    b=${shape%:*}; m=${shape#*:}
    for route in bench-random hotspot; do
        for mode in ll group4 clos mesh-clos; do
            backend=mte; direct=off
            case "$mode" in group4) backend=rdma;; clos|mesh-clos) direct=$mode;; esac
            name="b${b}-m${m}-${route}-${mode}"
            opts=(--ep16-ubx --backend "$backend" --num-processes 16 --num-tokens "$b"
                  --num-max-tokens-per-rank "$m" --hidden 3584 --num-experts 384 --num-topk 8
                  --dtype fp8 --fp8-scale-dtype float32 --route "$route" --seed 0 --do-cpu-sync 0
                  --use-1g-huge-pages 0 --correctness-repeats 4 --output-dir "$out")
            DEEPEP_EP16_DIRECT=$direct python "$root/tests/elastic/test_ep_low_latency.py" "${opts[@]}" \
                --run-name "$name-check" --skip-perf-test
            DEEPEP_EP16_DIRECT=$direct python "$root/tests/elastic/test_ep_low_latency.py" "${opts[@]}" \
                --run-name "$name" --dispatch-only --warmup 20 --num-iters 50 --perf-tail 50
        done
    done
done
python "$root/scripts/summarize_ep16_direct_ab.py" "$out" | tee "$out/summary.tsv"
