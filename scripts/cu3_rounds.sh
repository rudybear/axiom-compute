#!/bin/bash
# CU3 measurement rounds (design .pipeline/milestones/CU-cuda-backend.md, section 11). Run on gx10
# from ~/axiom-compute:
#
#   scripts/cu3_rounds.sh FIRST LAST PASS...      PASS = A | B | C | TYPE:M:K (an ungated class)
#
# For every PASS, rounds FIRST..LAST alternate the .axc harness and the hand-written `mv`
# (A1 M1 A2 M2 A3 M3). The first session is rounds 1..3; the one permitted rerun is rounds 4..6.
# Both sides run behind the same nvidia-smi idle gate (no compute app, utilisation 0), with the
# idleness log of the reference's run.sh; the .axc harness additionally uses IdlePolicy::Require.
# Results land in .pipeline/benchmarks/cuda/. Nothing is overwritten: an existing result stops the run.
set -u
cd "$(dirname "$0")/.."
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
E0=${E0:-$HOME/axiom-llm-engine/experiments/e0_cuda}
MODEL=${MODEL:-$HOME/models/axiom-engine/Qwen3-8B-Q4_K_M.gguf}
OUT=.pipeline/benchmarks/cuda
mkdir -p "$OUT" "$OUT/kernels"
first=$1; last=$2; shift 2

snap() {
  echo "## $1 $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
  echo "gpu compute apps: $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ';')"
  free -g | sed -n 2p
  uptime
  echo "top cpu: $(ps -eo pcpu,comm --sort=-pcpu | sed -n 2,5p | tr '\n' ';')"
}
gate() {  # the gate of run.sh
  for try in $(seq 1 60); do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr -dc 0-9)
    # Added after the first session: also wait while any process uses more than 20 % of a CPU core
    # (a root journalctl job ran through pass C of session 1). Stricter than the design's GPU gate.
    cpu=$(ps -eo pcpu --sort=-pcpu | sed -n 2p | cut -d. -f1 | tr -dc 0-9)
    [ "$apps" = 0 ] && [ "$util" = 0 ] && [ "${cpu:-0}" -lt 20 ] && return 0
    echo "busy (apps=$apps util=$util top-cpu=$cpu%), waiting" >&2; sleep 20
  done
  echo "machine never idle, giving up" >&2; exit 2
}

run_axc() {  # NAME harness-args...
  local name=$1; shift
  local idle=$OUT/$name.idle.txt
  [ -e "$OUT/$name.json" ] && { echo "$OUT/$name.json exists" >&2; exit 3; }
  gate
  snap before > "$idle"
  AXC_ENABLE_CUDA_TESTS=1 cargo run --release -q -p axc-runtime-cuda --example matvec_pass -- \
      --model "$MODEL" --tensors "$E0/tensors.txt" "$@" --reps 21 --warmup 3 --idle require \
      --dump-dir "$OUT/kernels" --out "$OUT/$name.json" > /dev/null 2> "$OUT/$name.err" &
  local pid=$!
  echo "## harness pid $pid (cargo run; the harness is its child); compute apps every 2 s" >> "$idle"
  while kill -0 $pid 2>/dev/null; do
    echo "$(date +%T) $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ';')" >> "$idle"
    sleep 2
  done
  wait $pid; local rc=$?
  snap after >> "$idle"
  # Foreign = any compute app that is not the harness binary.
  local foreign
  foreign=$(grep -E '^[0-9:]{8} ' "$idle" | tr ';' '\n' | sed 's/^[0-9:]* //' | grep -E '^ *[0-9]+,' | grep -vc 'matvec_pass')
  echo "## foreign compute-app sightings during the run: $foreign" >> "$idle"
  echo "axc $name rc=$rc foreign=$foreign"; cat "$OUT/$name.err"
  [ $rc = 0 ] || exit 4
}

run_mv() {  # NAME mv-args...
  local name=$1; shift
  [ -e "$E0/results/$name.jsonl" ] && { echo "$E0/results/$name.jsonl exists" >&2; exit 3; }
  gate  # the CPU part; run.sh applies its own GPU gate again
  "$E0/run.sh" "$name" "$@" --reps 21 | sed "s/^/mv $name /"
  for ext in jsonl idle.txt err; do cp "$E0/results/$name.$ext" "$OUT/${name/_r/_mv_r}.$ext"; done
}

for pass in "$@"; do
  for r in $(seq "$first" "$last"); do
    case $pass in
      A) run_axc cu3_A_axc_r$r --pass A
         run_mv  cu3_A_r$r --variants q4_v32_lr160_r1_x32_bd160 --classes Q4_K:12288:4096 ;;
      B) run_axc cu3_B_axc_r$r --pass B
         run_mv  cu3_B_r$r --variants q6_v14_lr384_r1_x32_bd384 --classes Q6_K:4096:12288 ;;
      C) run_axc cu3_C_axc_r$r --pass C
         run_mv  cu3_C_r$r --token results/picks_x32.txt ;;
      *) tag=$(echo "$pass" | tr ':' '_')
         variant=$(awk -v c="$pass" '$1 == c { print $2 }' "$E0/results/picks_x32.txt")
         [ -n "$variant" ] || { echo "no pick for $pass" >&2; exit 5; }
         run_axc cu3_${tag}_axc_r$r --class "$pass"
         run_mv  cu3_${tag}_r$r --variants "$variant" --classes "$pass" ;;
    esac
  done
done
