#!/usr/bin/env python3
"""CU3 verdict (design .pipeline/milestones/CU-cuda-backend.md, section 11), from the raw results.

    scripts/cu3_verdict.py [DIR]          # default .pipeline/benchmarks/cuda
    scripts/cu3_verdict.py --controls [DIR]   # default .pipeline/benchmarks/cuda/controls (post hoc, no verdict)
    scripts/cu3_verdict.py --self-test

The rule, fixed before measuring:
  ratio_r = mv_time_r / axc_time_r per round (both times are upper medians of 21 timed passes);
  spread  = max((max ratio - min ratio) / 2, 0.01);
  R       = median of the ratios (3 rounds: the middle one; 6 rounds: the mean of the middle two);
  3 rounds: PASS if R >= 0.95; INCONCLUSIVE if 0.95 - spread <= R < 0.95 (one rerun of 3 rounds,
            verdict on all 6); MISS if R < 0.95 - spread.
  6 rounds: PASS if R >= 0.95, otherwise MISS. Final.
A round is refused (the script exits non-zero) when a side has no result, a sample count other than
21, an inaccurate output, a missing oracle-reference check, a busy idle report, a foreign compute
process in its idle log, an mv variant or .axc geometry other than the pre-registered one, or (when
DIR/manifest.tsv exists) two sides that do not come from the same session or a result file whose hash
is not the recorded one. Rounds 4-6 are accepted only if rounds 1-3 are INCONCLUSIVE. If pass A, B or
C is absent, nothing is written and the script exits non-zero: there is no partial overall verdict.
Prints Markdown; writes DIR/cu3_summary.json.
"""
import glob, json, os, re, sys

GATE = 0.95
FLOOR = 0.01
REPS = 21
# REPORT.md of experiments/e0_cuda: 327 small launches at the 580-chain host-clock median.
NON_WEIGHT_MS = 327 * 2.048e-3
LLAMA_TPS = 44.68  # llama.cpp CUDA, re-measured in the E0-CUDA session (44.82 in the E0 session)


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def judge(ratios):
    """(R, spread, verdict) for 3 or 6 per-round ratios."""
    if len(ratios) not in (3, 6):
        raise ValueError(f"the rule is defined for 3 or 6 rounds, not {len(ratios)}")
    spread = max((max(ratios) - min(ratios)) / 2, FLOOR)
    r = median(ratios)
    if r >= GATE:
        v = "PASS"
    elif len(ratios) == 6:
        v = "MISS"
    elif r >= GATE - spread:
        v = "INCONCLUSIVE"
    else:
        v = "MISS"
    return r, spread, v


# The pre-registered kernels: `results/picks_x32.txt` of experiments/e0_cuda at d68695e, as (variant, LR, TPB).
PICKS = {
    "Q4_K:1024:4096": ("q4_v32_lr256_r1_x32_bd256", 256, 1),
    "Q4_K:4096:4096": ("q4_v32_lr160_r1_x32_bd160", 160, 1),
    "Q4_K:12288:4096": ("q4_v32_lr160_r1_x32_bd160", 160, 1),
    "Q4_K:4096:12288": ("q4_v32_lr256_r1_x32_bd256", 256, 1),
    "Q6_K:151936:4096": ("q6_v14_lr256_r1_x32_bd512", 256, 2),
    "Q6_K:1024:4096": ("q6_v14_lr256_r1_x32_bd256", 256, 1),
    "Q6_K:4096:12288": ("q6_v14_lr384_r1_x32_bd384", 384, 1),
}
PASS_CLASS = {"A": "Q4_K:12288:4096", "B": "Q6_K:4096:12288"}


def tag_classes(tag):
    """The classes a pass must cover: one for A, B and a class tag, all seven for C."""
    if tag == "C":
        return sorted(PICKS)
    if tag in PASS_CLASS:
        return [PASS_CLASS[tag]]
    t, m, k = tag.rsplit("_", 2)  # Q4_K_4096_4096
    return [f"{t}:{m}:{k}"]


def identity_problems(tag, a, m):
    """What was run against what was pre-registered: the .axc geometry and the mv variant."""
    problems = []
    want = tag_classes(tag)
    if any(c not in PICKS for c in want):
        return [f"{tag} is not a pre-registered pass or class"]
    got = {k["class"]: (k["mv_variant"], k["lr"], k["tpb"]) for k in a["kernels"]}
    if sorted(got) != want:
        problems.append(f".axc kernels cover {sorted(got)}, expected {want}")
    for c in want:
        if c in got and got[c] != PICKS[c]:
            problems.append(f".axc geometry for {c} is {got[c]}, pre-registered {PICKS[c]}")
    if a.get("pass") != (tag if tag in ("A", "B", "C") else f"class {want[0]}"):
        problems.append(f".axc result is for pass `{a.get('pass')}`")
    if tag == "C":
        if m.get("exp") != "token_pass" or os.path.basename(m.get("picks", "")) != "picks_x32.txt":
            problems.append("mv row is not a token pass over picks_x32.txt")
    else:
        t, mm, k = want[0].split(":")
        if m.get("exp") != "matvec" or m.get("variant") != PICKS[want[0]][0]:
            problems.append(f"mv variant is `{m.get('variant')}`, pre-registered `{PICKS[want[0]][0]}`")
        if (m.get("type"), str(m.get("M")), str(m.get("K"))) != (t, mm, k):
            problems.append(f"mv row is for {m.get('type')}:{m.get('M')}:{m.get('K')}")
    n_ref = len([c for c in a["oracle_checks"] if "rel_diff_vs_gguf_py" in c])
    if n_ref != len(want) or any(not c.get("rel_diff_vs_gguf_py", 1) <= 1e-12 for c in a["oracle_checks"]):
        problems.append(f"oracle-vs-gguf-py checks: {n_ref} within 1e-12, expected {len(want)}")
    return problems


def judge_rounds(ratios):
    """`judge`, plus the rule that rounds 4-6 exist only as the one rerun after an INCONCLUSIVE."""
    if len(ratios) == 6:
        first = judge(ratios[:3])[2]
        if first != "INCONCLUSIVE":
            raise ValueError(f"rounds 4-6 are present but rounds 1-3 gave {first}: a rerun is permitted only after INCONCLUSIVE")
    return judge(ratios)


def overall(verdicts):
    """The milestone's speed gate from the three gated verdicts; a missing pass is an error."""
    missing = [t for t in ("A", "B", "C") if t not in verdicts]
    if missing:
        raise ValueError(f"no overall verdict: pass {', '.join(missing)} is missing")
    v = [verdicts[t] for t in ("A", "B", "C")]
    return "PASS" if all(x == "PASS" for x in v) else ("INCONCLUSIVE" if "INCONCLUSIVE" in v and "MISS" not in v else "MISS")


def manifest_problems(d, names_files):
    """With a manifest: every (name, file) is listed, the file is the latest recorded one, and all share one session."""
    path = f"{d}/manifest.tsv"
    if not os.path.exists(path):
        return []
    import hashlib
    rows = {}
    for line in open(path):
        f = line.rstrip("\n").split("\t")
        if len(f) == 5:
            rows.setdefault(f[1], []).append(f)
    problems, sessions = [], set()
    for name, file in names_files:
        got = rows.get(name, [])[-1:]  # the latest invocation of the name (earlier ones were set aside as failed)
        if not got:
            problems.append(f"{name}: no manifest line")
            continue
        sessions.add(got[0][0])
        if hashlib.sha256(open(file, "rb").read()).hexdigest() != got[0][4]:
            problems.append(f"{name}: the result file is not the one the manifest recorded")
    if len(sessions) > 1:
        problems.append(f"the sides come from different sessions: {sorted(sessions)}")
    return problems


def _expect_error(f, *args):
    try:
        f(*args)
    except (ValueError, SystemExit):
        return
    raise AssertionError(f"{f.__name__}{args} must fail")


def self_test_checks():
    # W5a: the mv variant and the .axc geometry must be the pre-registered ones.
    def axc(cls, variant, lr, tpb, name="A"):
        return {"pass": name, "kernels": [{"class": cls, "mv_variant": variant, "lr": lr, "tpb": tpb}],
                "oracle_checks": [{"rel_diff_vs_gguf_py": 2e-16}]}
    def mv(variant, t="Q4_K", m=12288, k=4096):
        return {"exp": "matvec", "variant": variant, "type": t, "M": m, "K": k}
    good = "q4_v32_lr160_r1_x32_bd160"
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 160, 1), mv(good)) == []
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 256, 1), mv(good))          # wrong LR
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 160, 2), mv(good))          # wrong TPB
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 160, 1), mv("q4_v32_lr256_r1_x32_bd256"))
    assert identity_problems("A", axc("Q4_K:4096:4096", good, 160, 1), mv(good))           # wrong class
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 160, 1), mv(good, m=4096))  # mv on another class
    assert identity_problems("A", axc("Q4_K:12288:4096", good, 160, 1, name="B"), mv(good))
    assert identity_problems("Q4_K_4096_4096", axc("Q4_K:4096:4096", good, 160, 1, name="class Q4_K:4096:4096"), mv(good, m=4096)) == []
    assert identity_problems("Q4_K_8_8", axc("Q4_K:8:8", good, 160, 1), mv(good))          # not pre-registered
    # W4: the oracle-reference check must be present for every class and within 1e-12.
    a = axc("Q4_K:12288:4096", good, 160, 1); a["oracle_checks"] = []
    assert identity_problems("A", a, mv(good))
    a["oracle_checks"] = [{"status": "no gguf-py reference file"}]
    assert identity_problems("A", a, mv(good))
    a["oracle_checks"] = [{"rel_diff_vs_gguf_py": 1e-9}]
    assert identity_problems("A", a, mv(good))
    # Pass C: all seven classes with their picks, against a token pass over picks_x32.txt.
    c = {"pass": "C", "kernels": [{"class": k, "mv_variant": v[0], "lr": v[1], "tpb": v[2]} for k, v in PICKS.items()],
         "oracle_checks": [{"rel_diff_vs_gguf_py": 3e-16}] * 7}
    tok = {"exp": "token_pass", "picks": "results/picks_x32.txt"}
    assert identity_problems("C", c, tok) == []
    assert identity_problems("C", c, {"exp": "token_pass", "picks": "results/picks_x16.txt"})
    assert identity_problems("C", {**c, "kernels": c["kernels"][:6]}, tok)
    assert identity_problems("C", {**c, "oracle_checks": c["oracle_checks"][:6]}, tok)
    # W5b: rounds 4-6 only after an INCONCLUSIVE on rounds 1-3.
    assert judge_rounds([0.945, 0.945, 0.945, 0.96, 0.96, 0.96])[2] == "PASS"
    assert judge_rounds([0.945, 0.945, 0.945, 0.94, 0.94, 0.94])[2] == "MISS"
    _expect_error(judge_rounds, [0.97, 0.97, 0.97, 0.99, 0.99, 0.99])   # PASS on 1-3: no rerun
    _expect_error(judge_rounds, [0.90, 0.90, 0.90, 0.99, 0.99, 0.99])   # MISS on 1-3: no rerun
    assert judge_rounds([0.97, 0.98, 0.99])[2] == "PASS"
    # W5c: no overall verdict from a partial dataset.
    assert overall({"A": "PASS", "B": "PASS", "C": "PASS"}) == "PASS"
    assert overall({"A": "PASS", "B": "INCONCLUSIVE", "C": "PASS"}) == "INCONCLUSIVE"
    assert overall({"A": "PASS", "B": "INCONCLUSIVE", "C": "MISS"}) == "MISS"
    for partial in ({}, {"A": "PASS", "B": "PASS"}, {"A": "PASS", "C": "PASS"}, {"B": "PASS", "C": "PASS"}):
        _expect_error(overall, partial)
    # W6: a manifest pairs the two sides of a round by session and pins the files by hash.
    import hashlib, tempfile
    with tempfile.TemporaryDirectory() as d:
        fa, fm = f"{d}/a.json", f"{d}/m.jsonl"
        open(fa, "w").write("axc"); open(fm, "w").write("mv")
        ha, hm = (hashlib.sha256(x).hexdigest() for x in (b"axc", b"mv"))
        pairs = [("a", fa), ("m", fm)]
        assert manifest_problems(d, pairs) == []  # no manifest: nothing to check (the first sessions have none)
        def write(lines):
            open(f"{d}/manifest.tsv", "w").write("".join("\t".join(l) + "\n" for l in lines))
        write([("s1", "a", "t0", "t1", ha), ("s1", "m", "t0", "t1", hm)])
        assert manifest_problems(d, pairs) == []
        write([("s1", "a", "t0", "t1", ha), ("s2", "m", "t0", "t1", hm)])
        assert manifest_problems(d, pairs)  # a fresh side paired with one of another session
        write([("s1", "a", "t0", "t1", ha), ("s1", "m", "t0", "t1", ha)])
        assert manifest_problems(d, pairs)  # a file that is not the recorded one
        write([("s1", "a", "t0", "t1", ha)])
        assert manifest_problems(d, pairs)  # a side with no manifest line
        write([("s0", "a", "t0", "t1", hm), ("s1", "a", "t0", "t1", ha), ("s1", "m", "t0", "t1", hm)])
        assert manifest_problems(d, pairs) == []  # an earlier, set-aside invocation of a name: the latest line counts
        write([("s1", "a", "t0", "t1", ha), ("s1", "a", "t0", "t1", hm), ("s1", "m", "t0", "t1", hm)])
        assert manifest_problems(d, pairs)  # ... and the file must be the latest one


def self_test():
    self_test_checks()
    assert median([3, 1, 2]) == 2 and median([1, 2, 3, 4, 5, 6]) == 3.5
    assert judge([0.96, 0.95, 0.97])[2] == "PASS"
    assert judge([0.95, 0.95, 0.95]) == (0.95, 0.01, "PASS")
    # Tight rounds below the gate: the 1 % floor keeps [0.94, 0.95) INCONCLUSIVE.
    assert judge([0.945, 0.945, 0.945])[2] == "INCONCLUSIVE"
    assert judge([0.94, 0.94, 0.94])[2] == "INCONCLUSIVE"
    assert judge([0.9399, 0.9399, 0.9399])[2] == "MISS"
    # A wide measured spread widens the band: spread = (0.97 - 0.89) / 2 = 0.04.
    r, s, v = judge([0.89, 0.92, 0.97])
    assert abs(s - 0.04) < 1e-12 and r == 0.92 and v == "INCONCLUSIVE"
    assert judge([0.80, 0.90, 0.97])[2] == "INCONCLUSIVE"  # R = 0.90 >= 0.95 - 0.085
    assert judge([0.80, 0.85, 0.97])[2] == "MISS"  # R = 0.85 < 0.865
    # Six rounds are final: no INCONCLUSIVE.
    assert judge([0.945] * 6)[2] == "MISS"
    assert judge([0.94, 0.94, 0.949, 0.951, 0.96, 0.96])[2] == "PASS"  # mean of middle two = 0.95
    assert judge([0.94, 0.94, 0.948, 0.951, 0.96, 0.96])[2] == "MISS"
    for bad in ([], [1.0], [1.0] * 4):
        try:
            judge(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    print("self-test ok")


def idle_log_foreign(path):
    if not os.path.exists(path):
        return None
    m = re.search(r"foreign compute-app sightings during the run: (\d+)", open(path).read())
    return int(m.group(1)) if m else None


def load_pair(d, tag, r, axc_name, mv_name):
    """One .axc result against one mv result of pass `tag`, with every check. Raises on a refused pair."""
    ap, mp = f"{d}/{axc_name}.json", f"{d}/{mv_name}.jsonl"
    a = json.load(open(ap))
    rows = [json.loads(l) for l in open(mp) if l.strip()]
    m = [x for x in rows if x.get("exp") in ("matvec", "token_pass")]
    if len(m) != 1:
        raise SystemExit(f"{mp}: expected one timed row, found {len(m)}")
    m = m[0]
    mv_ms = m["ms_median"] if m["exp"] == "matvec" else m["event_ms_median"]
    problems = identity_problems(tag, a, m)
    if a["samples"] != REPS or m["samples"] != REPS:
        problems.append("sample count is not 21")
    if not a["err_max"] <= 1e-5 or not m["err_max"] <= 1e-5:
        problems.append("an output is outside 1e-5")
    if a["bytes"] != m["bytes"] or a["tensors"] != m["tensors"]:
        problems.append("the two sides did not read the same tensors")
    for when in ("idle_before", "idle_after"):
        if not (a[when] and a[when]["nvml_available"]) or a[when]["other_compute_pids"]:
            problems.append(f"axc {when}: NVML missing or a foreign compute process")
    if not (a["idle_before"] and a["idle_before"]["idle"]):
        problems.append("axc idle_before is not idle")
    fa = idle_log_foreign(f"{d}/{axc_name}.idle.txt")
    fm = idle_log_foreign(f"{d}/{mv_name}.idle.txt")
    if fa != 0 or fm != 0:
        problems.append(f"idle logs: foreign sightings axc={fa} mv={fm}")
    problems += manifest_problems(d, [(axc_name, ap), (mv_name, mp)])
    if problems:
        raise SystemExit(f"round {r} of {tag} refused ({axc_name} against {mv_name}): " + "; ".join(problems))
    return {
        "round": r, "axc_ms": a["event_ms_median"], "mv_ms": mv_ms, "ratio": mv_ms / a["event_ms_median"],
        "axc_gbps": a["bytes"] / 1e6 / a["event_ms_median"], "mv_gbps": m["bytes"] / 1e6 / mv_ms,
        "axc_ms_best": a["event_ms_best"], "axc_ms_worst": a["event_ms_worst"],
        "mv_ms_best": m.get("ms_best", m.get("event_ms_best")), "mv_ms_worst": m.get("ms_worst", m.get("event_ms_worst")),
        "axc_err_max": a["err_max"], "mv_err_max": m["err_max"], "bytes": a["bytes"], "tensors": a["tensors"],
        "oracle_vs_gguf_py_max": max(c["rel_diff_vs_gguf_py"] for c in a["oracle_checks"]),
        "oracle_checks": len(a["oracle_checks"]), "axc_sync": a.get("sync", "once"),
    }


def load_round(d, tag, r):
    return load_pair(d, tag, r, f"cu3_{tag}_axc_r{r}", f"cu3_{tag}_mv_r{r}")


SESSION1_C = "session1_cpu_job"  # pass C of the first session (a CPU job ran next to it; GPU gate satisfied)


def main(d):
    tags = sorted({re.match(r"cu3_(.+)_axc_r\d+\.json$", os.path.basename(p)).group(1) for p in glob.glob(f"{d}/cu3_*_axc_r*.json")},
                  key=lambda t: (len(t) > 1, t))
    # Pass C: the pre-registered result is the FIRST session (valid by the design's GPU-only idle gate).
    # If its files are kept in SESSION1_C, the pass-C files at the top level are a post-hoc repeat.
    entries = []
    for tag in tags:
        if tag == "C" and glob.glob(f"{d}/{SESSION1_C}/cu3_C_axc_r*.json"):
            entries.append(("C", f"{d}/{SESSION1_C}", "C", "Pass C (first session: the pre-registered result)"))
            entries.append(("C_posthoc_repeat", d, "C", "Pass C, post-hoc repeat (made after the first result was known; not the verdict)"))
        elif tag in ("A", "B", "C"):
            entries.append((tag, d, tag, f"Pass {tag}"))
        else:
            entries.append((tag, d, tag, f"Class {tag} (not gated)"))
    summary = {}
    for key, src, tag, title in entries:
        n = len(glob.glob(f"{src}/cu3_{tag}_axc_r*.json"))
        rounds = [load_round(src, tag, r) for r in range(1, n + 1)]
        gated = key in ("A", "B", "C")
        ratios = [x["ratio"] for x in rounds]
        r, spread, verdict = judge_rounds(ratios)
        shown = verdict if gated else f"not gated ({verdict} by the same rule)"
        summary[key] = {"gated": gated, "source_dir": src, "rounds": rounds, "R": r, "spread": spread, "verdict": shown}
        print(f"### {title}")
        print()
        print(f"{rounds[0]['tensors']} tensors, {rounds[0]['bytes']:,} bytes.")
        print()
        print("| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |")
        print("|---|---|---|---|---|---|---|---|")
        for x in rounds:
            print(f"| {x['round']} | {x['axc_ms']:.4f} | {x['axc_gbps']:.2f} | {x['mv_ms']:.4f} | {x['mv_gbps']:.2f} | {x['ratio']:.4f} | {x['axc_err_max']:.2e} | {x['mv_err_max']:.2e} |")
        print()
        print(f"R = median ratio = {r:.4f}; spread = max((max - min) / 2, 0.01) = {spread:.4f}; "
              f"INCONCLUSIVE band [{GATE - spread:.4f}, 0.95). **{shown}** on {len(rounds)} rounds.")
        print()
    if "C" in summary and "C_posthoc_repeat" in summary:
        allr = [x["ratio"] for k in ("C", "C_posthoc_repeat") for x in summary[k]["rounds"]]
        between = abs(summary["C"]["R"] - summary["C_posthoc_repeat"]["R"])
        within = max((max(x["ratio"] for x in summary[k]["rounds"]) - min(x["ratio"] for x in summary[k]["rounds"])) / 2
                     for k in ("C", "C_posthoc_repeat"))
        summary["C_per_round_ratio_range_both_sessions"] = [min(allr), max(allr)]
        summary["C_between_session_difference_of_R"] = between
        summary["C_largest_within_session_spread"] = within
        print(f"Pass C per-round ratios over both sessions: {min(allr):.4f} to {max(allr):.4f}. R moved by {between:.4f} between the")
        print(f"two sessions; the largest within-session spread, (max - min) / 2, is {within:.4f}. The INCONCLUSIVE band is built")
        print("from the within-session spread (floor 0.01) and so understates the session-to-session uncertainty of R.")
        print()
    if "C" in summary:
        print("### Projection (not a measurement)")
        print()
        print("tokens/s = 1000 / (whole-token pass ms + 0.670 ms), the formula and the non-weight assumption of")
        print("`experiments/e0_cuda/REPORT.md` (327 small launches at 2.048 us). Pass time: median over the rounds of")
        print("the per-round event medians (REPORT.md used mv's host-clock median, 0.005 ms above its event median).")
        print()
        print("| Weights from | Pass ms | Total ms | Tokens/s | Against llama.cpp CUDA 44.68 |")
        print("|---|---|---|---|---|")
        proj = {}
        for key, label in (("C", "first session (pre-registered)"), ("C_posthoc_repeat", "post-hoc repeat")):
            if key not in summary:
                continue
            for side in ("axc", "mv"):
                ms = median([x[f"{side}_ms"] for x in summary[key]["rounds"]])
                tps = 1000 / (ms + NON_WEIGHT_MS)
                proj[f"{key}_{side}"] = {"pass_ms": ms, "tokens_per_s": tps}
                print(f"| {'.axc-generated kernels' if side == 'axc' else 'mv.cu'}, {label} | {ms:.3f} | {ms + NON_WEIGHT_MS:.3f} | {tps:.2f} | {tps - LLAMA_TPS:+.2f} |")
        summary["projection"] = {"non_weight_ms": NON_WEIGHT_MS, "llama_cpp_cuda_tokens_per_s": LLAMA_TPS, **proj}
        print()
    try:
        speed = overall({t: summary[t]["verdict"] for t in ("A", "B", "C") if t in summary})
    except ValueError as e:
        raise SystemExit(f"{e}; {d}/cu3_summary.json was not written")
    summary["speed_gate"] = speed
    print(f"Speed gate of the milestone (all three must pass): **{speed}** "
          f"(A {summary['A']['verdict']}, B {summary['B']['verdict']}, C {summary['C']['verdict']}).")
    json.dump(summary, open(f"{d}/cu3_summary.json", "w"), indent=1)


CONTROL_SIDES = ("axc_once", "axc_each", "mv", "mv_sm121")
CONTROL_RATIOS = (
    ("mv / axc_once", "mv", "axc_once", "the pre-registered structure, repeated in this session"),
    ("mv / axc_each", "mv", "axc_each", "matched timing structure (W1)"),
    ("mv_sm121 / axc_once", "mv_sm121", "axc_once", "matched build target (W9)"),
    ("mv_sm121 / axc_each", "mv_sm121", "axc_each", "both controls"),
    ("axc_once / axc_each", "axc_once", "axc_each", "the harness against itself: below 1 by the bias of waiting once"),
    ("mv_sm121 / mv", "mv_sm121", "mv", "the reference against itself: sm_121 build over driver-JIT of sm_75 PTX"),
)


def controls(d):
    """Post-hoc controls: per-round times of the four sides and the ratios between them. No verdict."""
    tags = sorted({re.match(r"ctl_(.+)_axc_once_r\d+\.json$", os.path.basename(p)).group(1) for p in glob.glob(f"{d}/ctl_*_axc_once_r*.json")},
                  key=lambda t: (len(t) > 1, t))
    if not tags:
        raise SystemExit(f"no control results in {d}")
    out = {}
    print("Post-hoc controls. These are not the pre-registered measurement and carry no verdict.")
    print("Odd rounds ran the two .axc invocations first, even rounds the two mv invocations first.")
    print()
    for tag in tags:
        n = len(glob.glob(f"{d}/ctl_{tag}_axc_once_r*.json"))
        rounds = []
        for r in range(1, n + 1):
            ms = {}
            for ax in ("axc_once", "axc_each"):
                for mv in ("mv", "mv_sm121"):
                    x = load_pair(d, tag, r, f"ctl_{tag}_{ax}_r{r}", f"ctl_{tag}_{mv}_r{r}")
                    want = "once" if ax == "axc_once" else "each-pass"
                    if x["axc_sync"] != want:
                        raise SystemExit(f"ctl_{tag}_{ax}_r{r}: sync mode is {x['axc_sync']}, expected {want}")
                    ms[ax], ms[mv] = x["axc_ms"], x["mv_ms"]
            rounds.append({"round": r, "order": "axc first" if r % 2 else "mv first", **ms})
        gated = tag in ("A", "B", "C")
        print(f"### {'Pass' if gated else 'Class'} {tag}{'' if gated else ' (not gated)'}")
        print()
        print("| Round | Order | axc_once ms | axc_each ms | mv ms | mv_sm121 ms | " + " | ".join(c[0] for c in CONTROL_RATIOS) + " |")
        print("|---|---|---|---|---|---|" + "---|" * len(CONTROL_RATIOS))
        for x in rounds:
            print(f"| {x['round']} | {x['order']} | " + " | ".join(f"{x[k]:.4f}" for k in CONTROL_SIDES) + " | "
                  + " | ".join(f"{x[a] / x[b]:.4f}" for _, a, b, _ in CONTROL_RATIOS) + " |")
        res = {"gated": gated, "rounds": rounds, "ratios": {}}
        for label, sel in (("median, all rounds", lambda x: True), ("median, axc-first rounds", lambda x: x["round"] % 2 == 1),
                           ("median, mv-first rounds", lambda x: x["round"] % 2 == 0)):
            sub = [x for x in rounds if sel(x)]
            if not sub:
                continue
            med = {name: median([x[a] / x[b] for x in sub]) for name, a, b, _ in CONTROL_RATIOS}
            res["ratios"][label] = med
            print(f"| {label} | | " + " | ".join(f"{median([x[k] for x in sub]):.4f}" for k in CONTROL_SIDES) + " | "
                  + " | ".join(f"{med[name]:.4f}" for name, _, _, _ in CONTROL_RATIOS) + " |")
        print()
        below = [name for name, _, _, _ in CONTROL_RATIOS[:4] if res["ratios"]["median, all rounds"][name] < GATE]
        res["mv_over_axc_medians_below_0.95"] = below
        if below:
            print(f"**Below 0.95 (median over all rounds): {', '.join(below)}.**" + ("" if gated else " This class carries no gate."))
            print()
        out[tag] = res
    print("Ratio columns: " + "; ".join(f"`{name}` = {why}" for name, _, _, why in CONTROL_RATIOS) + ".")
    json.dump(out, open(f"{d}/cu3_controls_summary.json", "w"), indent=1)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    elif "--controls" in sys.argv:
        rest = [x for x in sys.argv[1:] if x != "--controls"]
        controls(rest[0] if rest else ".pipeline/benchmarks/cuda/controls")
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else ".pipeline/benchmarks/cuda")
