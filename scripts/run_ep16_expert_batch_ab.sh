#!/usr/bin/env bash
# Requires this wheel installed, physical NPU 0..15 all idle, and isolated ports.
set -euo pipefail
: "${MASTER_ADDR:?set MASTER_ADDR}" "${MASTER_PORT:?set MASTER_PORT}" "${DEEPEP_SHMEM_ENDPOINT:?set DEEPEP_SHMEM_ENDPOINT}"
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: bash scripts/run_ep16_expert_batch_ab.sh NEW_OUTPUT_DIR}
mkdir "$out"
export DEEPEP_LL_RUN_REVISION=$(git -C "$root" rev-parse HEAD)
for shape in 32:32 32:64 64:64; do
    b=${shape%:*}; m=${shape#*:}
    for route in bench-random hotspot normal; do
        # Reverse order on the second pass to expose warmup/order effects.
        for pass in ab ba; do
            modes="0 1 8 group4"; [ "$pass" = ab ] || modes="group4 8 1 0"
            for batch in $modes; do
                name="b${b}-m${m}-${route}-${pass}-batch${batch}"
                backend=mte; direct=clos; width=$batch
                if [ "$batch" = group4 ]; then backend=rdma; direct=off; width=0; fi
                opts=(--ep16-ubx --backend "$backend" --num-processes 16 --num-tokens "$b"
                      --num-max-tokens-per-rank "$m" --hidden 3584 --num-experts 384 --num-topk 8
                      --dtype fp8 --fp8-scale-dtype float32 --route "$route" --seed 0 --do-cpu-sync 0
                      --use-1g-huge-pages 0 --correctness-repeats 4 --output-dir "$out")
                export DEEPEP_EP16_DIRECT=$direct DEEPEP_EP16_EXPERT_BATCH=$width
                python "$root/tests/elastic/test_ep_low_latency.py" "${opts[@]}" --run-name "$name-check" --skip-perf-test
                python "$root/tests/elastic/test_ep_low_latency.py" "${opts[@]}" --run-name "$name" \
                    --dispatch-only --warmup 20 --num-iters 50 --perf-tail 50
            done
        done
    done
done
python "$root/scripts/summarize_ep16_expert_batch_ab.py" "$out" | tee "$out/summary.tsv"
