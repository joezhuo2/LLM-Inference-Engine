#!/usr/bin/env bash
# Throughput at max batch 16 after each optimization step, every step on the same
# workload in one session: builds `engine` at each commit in its own detached worktree,
# then runs reproduce.sh's batch-16 bench (32 requests, 64 prompt + 64 output tokens,
# greedy, all at once, CUDA Graphs where the commit has them) three times round-robin.
# Also measures, on the first commit, TTFT one request at a time against continuous
# batching and the KV blocks 16 requests use. Results land in $OUT (default build/steps).
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
model=${MODEL:-$repo/models/tinyllama}
out=${OUT:-$repo/build/steps}
mkdir -p "$out"
steps=${STEPS:-d5debf7 7ce15d4 7fd2390 908e0eb cded25e b4fcb71 5aa09a4 25b3511 1feaba9 eaddcb7}

for c in $steps; do
    wt=$out/wt-$c
    [ -d "$wt" ] || git -C "$repo" worktree add --detach "$wt" "$c" > /dev/null
    if [ ! -x "$wt/build/release/bin/engine" ]; then
        echo "== build $c"
        (cd "$wt" && cmake --preset release > /dev/null && cmake --build --preset release --target engine > /dev/null)
    fi
done

bench() {  # bench <commit> <log> <args...>
    local bin=$out/wt-$1/build/release/bin/engine log=$2
    shift 2
    "$bin" bench --model "$model" --prompt-len 64 --output-len 64 "$@" > "$log" 2>&1
}

echo "== max batch 16 at each step"
for r in 1 2 3; do
    for c in $steps; do
        g=
        "$out/wt-$c/build/release/bin/engine" bench --help 2>&1 | grep -q -- --graphs && g=--graphs
        bench "$c" "$out/b16_${c}_r$r.log" --num-requests 32 --max-batch 16 $g --out "$out/b16_${c}_r$r.csv"
        echo "$c run $r: $(grep -h 'tokens/s' "$out/b16_${c}_r$r.log" | head -1)"
    done
done

echo "== 16 requests at once on $(set -- $steps; echo "$1"): one at a time, then continuous batching"
for b in 0 16; do
    for r in 1 2 3; do
        bench d5debf7 "$out/ttft_b${b}_r$r.log" --num-requests 16 --max-batch "$b" --out "$out/ttft_b${b}_r$r.csv"
        echo "max batch $b run $r: $(grep -hE 'TTFT|peak KV' "$out/ttft_b${b}_r$r.log" | tr '\n' ' ')"
    done
done
