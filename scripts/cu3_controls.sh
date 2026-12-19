#!/bin/bash
# CU3 post-hoc controls (code review W1, W2, W9). NOT the pre-registered measurement: the verdict
# stays the one of scripts/cu3_rounds.sh. Run on gx10 from ~/axiom-compute:
#
#   scripts/cu3_controls.sh FIRST LAST PASS...      PASS = A | B | C | TYPE:M:K
#
# Each round of a pass runs four invocations under the same gate and protocol (3 warm-up + 21 timed
# passes, upper median):
#   axc_once   the harness as pre-registered (one wait after all passes)
#   axc_each   the harness with --sync each-pass (a wait after every pass, as mv does)      [W1]
#   mv         the reference binary that was used for the verdict (sm_75 PTX, driver JIT)
#   mv_sm121   the same source rebuilt with -arch=sm_121 ($E0/mv_sm121)                      [W9]
# Odd rounds run the two .axc invocations first, even rounds the two mv invocations first    [W2].
# Results: .pipeline/benchmarks/cuda/controls/ctl_<pass>_<side>_r<round>.*
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-.pipeline/benchmarks/cuda/controls}
source scripts/cu3_lib.sh
first=$1; last=$2; shift 2
[ -x "$E0/mv_sm121" ] || { echo "$E0/mv_sm121 is missing (build it with -arch=sm_121 first)" >&2; exit 7; }

axc_pair() {
  run_axc "ctl_${TAG}_axc_once_r$1" "${AXC_ARGS[@]}" --sync once
  run_axc "ctl_${TAG}_axc_each_r$1" "${AXC_ARGS[@]}" --sync each-pass
}
mv_pair() {
  MV=./mv       run_mv "cu3ctl_${TAG}_mv_r$1"    "ctl_${TAG}_mv_r$1"       "${MV_ARGS[@]}"
  MV=./mv_sm121 run_mv "cu3ctl_${TAG}_mv121_r$1" "ctl_${TAG}_mv_sm121_r$1" "${MV_ARGS[@]}"
}

for pass in "$@"; do
  pass_args "$pass"
  for r in $(seq "$first" "$last"); do
    round_begin "ctl_${TAG}_*_r$r"
    if [ $((r % 2)) = 1 ]; then axc_pair "$r"; mv_pair "$r"; else mv_pair "$r"; axc_pair "$r"; fi
    round_end
  done
done
