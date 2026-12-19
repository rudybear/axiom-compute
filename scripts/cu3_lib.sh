# Shared by scripts/cu3_rounds.sh and scripts/cu3_controls.sh (sourced; the caller sets OUT first and
# runs under `set -euo pipefail`). Design .pipeline/milestones/CU-cuda-backend.md, section 11.
#
# Rules these functions enforce:
# - both sides run behind one gate: no GPU compute app, GPU utilisation 0, no process above 20 % of
#   a CPU core (the CPU part was added after session 1); the .axc harness also uses IdlePolicy::Require;
# - nothing is overwritten and nothing stale can be paired with a fresh result: an invocation is
#   refused if any file of its name already exists in $OUT (or, for mv, in the reference's results/);
# - a failed or refused invocation stops the session, and its files are kept under $OUT/failed/ with a
#   time stamp, so a discarded attempt stays visible;
# - while an invocation runs, a watcher lists the GPU compute apps every 0.5 s into NAME.watch.txt (the
#   idle log's own poll is every 2 s); any app other than the invocation's own binary fails it. Added
#   for the post-hoc controls, after another user's short GPU jobs appeared on the machine;
# - every successful invocation appends a line to $OUT/manifest.tsv: session id, name, start, end and
#   the sha256 of its result file. scripts/cu3_verdict.py requires the two sides of a round to carry
#   the same session id when a manifest is present.
export PATH=$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH
E0=${E0:-$HOME/axiom-llm-engine/experiments/e0_cuda}
MODEL=${MODEL:-$HOME/models/axiom-engine/Qwen3-8B-Q4_K_M.gguf}
SESSION=${SESSION:-$(date -u +%Y%m%dT%H%M%SZ)-$$}
mkdir -p "$OUT/kernels" "$OUT/failed"

snap() {
  echo "## $1 $(date -Is)"
  nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,power.draw --format=csv,noheader
  echo "gpu compute apps: $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ';')"
  free -g | sed -n 2p
  uptime
  echo "top cpu: $(ps -eo pcpu,comm --sort=-pcpu | sed -n 2,5p | tr '\n' ';')"
}

gate() {
  local try apps util cpu
  for try in $(seq 1 90); do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | tr -dc 0-9)
    cpu=$(ps -eo pcpu --sort=-pcpu | sed -n 2p | cut -d. -f1 | tr -dc 0-9)
    if [ "$apps" = 0 ] && [ "$util" = 0 ] && [ "${cpu:-0}" -lt 20 ]; then return 0; fi
    echo "$(date +%T) busy (apps=$apps util=$util top-cpu=${cpu:-0}%), waiting" >&2; sleep 20
  done
  echo "machine never idle, giving up" >&2; return 2
}

refuse_existing() {  # glob-prefix...
  local p
  for p in "$@"; do
    if compgen -G "$p.*" > /dev/null; then echo "refusing: $p.* already exists" >&2; return 3; fi
  done
}

keep_failed() {  # NAME: move every file of the invocation under failed/, stamped
  local name=$1 stamp f
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  for f in "$OUT/$name".*; do
    [ -e "$f" ] && mv "$f" "$OUT/failed/$(basename "$f").$stamp"
  done
  return 0
}

# watch_start NAME: sample the compute apps every 0.5 s until watch_stop. watch_stop NAME PID prints
# the number of sampled apps whose pid is not PID (by pid, not by name: a process that is exiting is
# listed as `[No data]`).
watch_start() {
  ( while :; do echo "$(date +%T.%N | cut -c1-12) $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ';')"; sleep 0.5; done ) > "$OUT/$1.watch.txt" 2>/dev/null &
  WATCH_PID=$!
}
watch_stop() {
  kill "$WATCH_PID" 2>/dev/null || true; wait "$WATCH_PID" 2>/dev/null || true
  local n
  n=$(cut -d' ' -f2- "$OUT/$1.watch.txt" | tr ';' '\n' | grep -E '^ *[0-9]+,' | grep -vc "^ *$2," || true)
  echo "## watcher (0.5 s): $(wc -l < "$OUT/$1.watch.txt") samples, foreign compute-app sightings: $n" >> "$OUT/$1.watch.txt"
  echo "$n"
}

manifest() {  # NAME START RESULT-FILE
  printf '%s\t%s\t%s\t%s\t%s\n' "$SESSION" "$1" "$2" "$(date -Is)" "$(sha256sum "$3" | cut -d' ' -f1)" >> "$OUT/manifest.tsv"
}

run_axc() {  # NAME harness-args...
  local name=$1; shift
  local idle=$OUT/$name.idle.txt start pid rc foreign watched
  refuse_existing "$OUT/$name"
  gate
  start=$(date -Is)
  snap before > "$idle"
  watch_start "$name"
  AXC_ENABLE_CUDA_TESTS=1 cargo run --release -q -p axc-runtime-cuda --example matvec_pass -- \
      --model "$MODEL" --tensors "$E0/tensors.txt" "$@" --reps 21 --warmup 3 --idle require \
      --dump-dir "$OUT/kernels" --out "$OUT/$name.json" > /dev/null 2> "$OUT/$name.err" &
  pid=$!
  echo "## harness pid $pid (cargo run execs the harness); compute apps every 2 s" >> "$idle"
  while kill -0 $pid 2>/dev/null; do
    echo "$(date +%T) $(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | tr '\n' ';')" >> "$idle"
    sleep 2
  done
  rc=0; wait $pid || rc=$?
  watched=$(watch_stop "$name" "$pid")
  snap after >> "$idle"
  # Foreign = any compute app that is not the harness binary.
  foreign=$(grep -E '^[0-9:]{8} ' "$idle" | tr ';' '\n' | sed 's/^[0-9:]* //' | grep -E '^ *[0-9]+,' | grep -vc 'matvec_pass' || true)
  echo "## foreign compute-app sightings during the run: $foreign" >> "$idle"
  echo "axc $name rc=$rc foreign=$foreign watcher-foreign=$watched"; cat "$OUT/$name.err"
  if [ "$rc" != 0 ] || [ "$foreign" != 0 ] || [ "$watched" != 0 ] || [ ! -s "$OUT/$name.json" ]; then
    echo "axc $name failed (rc=$rc foreign=$foreign watcher-foreign=$watched); files kept under $OUT/failed/" >&2
    keep_failed "$name"; return 4
  fi
  manifest "$name" "$start" "$OUT/$name.json"
}

run_mv() {  # E0NAME OUTNAME mv-args...   ($MV selects the reference binary, default ./mv)
  local e0name=$1 name=$2; shift 2
  local start ext out rc line watched
  refuse_existing "$E0/results/$e0name" "$OUT/$name"
  gate  # the CPU part; run.sh applies its own GPU gate again
  start=$(date -Is)
  watch_start "$name"
  rc=0; out=$("$E0/run.sh" "$e0name" "$@" --reps 21 2>&1) || rc=$?
  # run.sh records the pid of the reference binary in its idle log.
  watched=$(watch_stop "$name" "$(sed -n 's/^## mv pid \([0-9]*\);.*/\1/p' "$E0/results/$e0name.idle.txt" 2>/dev/null | head -1)")
  echo "$out" | sed "s/^/mv $name /"
  for ext in jsonl idle.txt err; do
    [ -e "$E0/results/$e0name.$ext" ] && cp "$E0/results/$e0name.$ext" "$OUT/$name.$ext"
  done
  # run.sh always exits 0 after a run; mv's own status and the foreign count are on its `rc=` line.
  line=$(echo "$out" | grep -E '^rc=[0-9]+ foreign=[0-9]+' | tail -1 || true)
  echo "mv $name watcher-foreign=$watched"
  if [ "$rc" != 0 ] || [ "$line" != "rc=0 foreign=0" ] || [ "$watched" != 0 ] || ! grep -qE '"exp":"(matvec|token_pass)"' "$OUT/$name.jsonl" 2>/dev/null; then
    echo "mv $name failed (run.sh rc=$rc, line \`$line\`); files kept under $OUT/failed/" >&2
    keep_failed "$name"
    for ext in jsonl idle.txt err; do  # free the name in the reference's results/ without deleting anything
      [ -e "$E0/results/$e0name.$ext" ] && mv "$E0/results/$e0name.$ext" "$E0/results/failed-$(date -u +%Y%m%dT%H%M%SZ)-$e0name.$ext"
    done
    return 5
  fi
  manifest "$name" "$start" "$OUT/$name.jsonl"
}

# Arguments of one pass. PASS = A | B | C | TYPE:M:K. Sets TAG, AXC_ARGS and MV_ARGS.
pass_args() {
  local pass=$1 variant
  case $pass in
    A) TAG=A; AXC_ARGS=(--pass A); MV_ARGS=(--variants q4_v32_lr160_r1_x32_bd160 --classes Q4_K:12288:4096) ;;
    B) TAG=B; AXC_ARGS=(--pass B); MV_ARGS=(--variants q6_v14_lr384_r1_x32_bd384 --classes Q6_K:4096:12288) ;;
    C) TAG=C; AXC_ARGS=(--pass C); MV_ARGS=(--token results/picks_x32.txt) ;;
    *) TAG=$(echo "$pass" | tr ':' '_')
       variant=$(awk -v c="$pass" '$1 == c { print $2 }' "$E0/results/picks_x32.txt")
       [ -n "$variant" ] || { echo "no pick for $pass" >&2; return 6; }
       AXC_ARGS=(--class "$pass"); MV_ARGS=(--variants "$variant" --classes "$pass") ;;
  esac
}
