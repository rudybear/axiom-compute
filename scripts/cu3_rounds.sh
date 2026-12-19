#!/bin/bash
# CU3 measurement rounds (design .pipeline/milestones/CU-cuda-backend.md, section 11). Run on gx10
# from ~/axiom-compute:
#
#   scripts/cu3_rounds.sh FIRST LAST PASS...      PASS = A | B | C | TYPE:M:K (an ungated class)
#
# For every PASS, rounds FIRST..LAST alternate the .axc harness and the hand-written `mv`
# (A1 M1 A2 M2 A3 M3). The first session is rounds 1..3; the one permitted rerun (only after an
# INCONCLUSIVE verdict on 1..3) is rounds 4..6. Results land in .pipeline/benchmarks/cuda/.
# The gate, the no-overwrite rule, the handling of failures and the manifest are in cu3_lib.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-.pipeline/benchmarks/cuda}
source scripts/cu3_lib.sh
first=$1; last=$2; shift 2

for pass in "$@"; do
  pass_args "$pass"
  for r in $(seq "$first" "$last"); do
    round_begin "cu3_${TAG}_*_r$r"
    run_axc "cu3_${TAG}_axc_r$r" "${AXC_ARGS[@]}"
    run_mv  "cu3_${TAG}_r$r" "cu3_${TAG}_mv_r$r" "${MV_ARGS[@]}"
    round_end
  done
done
