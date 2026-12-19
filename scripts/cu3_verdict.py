#!/usr/bin/env python3
"""CU3 verdict (design .pipeline/milestones/CU-cuda-backend.md, section 11), from the raw results.

    scripts/cu3_verdict.py [DIR]          # default .pipeline/benchmarks/cuda
    scripts/cu3_verdict.py --self-test

The rule, fixed before measuring:
  ratio_r = mv_time_r / axc_time_r per round (both times are upper medians of 21 timed passes);
  spread  = max((max ratio - min ratio) / 2, 0.01);
  R       = median of the ratios (3 rounds: the middle one; 6 rounds: the mean of the middle two);
  3 rounds: PASS if R >= 0.95; INCONCLUSIVE if 0.95 - spread <= R < 0.95 (one rerun of 3 rounds,
            verdict on all 6); MISS if R < 0.95 - spread.
  6 rounds: PASS if R >= 0.95, otherwise MISS. Final.
A round is refused (the script exits non-zero) when a side has no result, a sample count other than
21, an inaccurate output, a busy idle report, or a foreign compute process in its idle log.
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


def self_test():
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


def load_round(d, tag, r):
    """One round of pass `tag`: both sides' medians and the checks. Raises on a refused round."""
    ap, mp = f"{d}/cu3_{tag}_axc_r{r}.json", f"{d}/cu3_{tag}_mv_r{r}.jsonl"
    a = json.load(open(ap))
    rows = [json.loads(l) for l in open(mp) if l.strip()]
    m = [x for x in rows if x.get("exp") in ("matvec", "token_pass")]
    if len(m) != 1:
        raise SystemExit(f"{mp}: expected one timed row, found {len(m)}")
    m = m[0]
    mv_ms = m["ms_median"] if m["exp"] == "matvec" else m["event_ms_median"]
    problems = []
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
    fa = idle_log_foreign(f"{d}/cu3_{tag}_axc_r{r}.idle.txt")
    fm = idle_log_foreign(f"{d}/cu3_{tag}_mv_r{r}.idle.txt")
    if fa != 0 or fm != 0:
        problems.append(f"idle logs: foreign sightings axc={fa} mv={fm}")
    if problems:
        raise SystemExit(f"round {r} of {tag} refused: " + "; ".join(problems))
    return {
        "round": r, "axc_ms": a["event_ms_median"], "mv_ms": mv_ms, "ratio": mv_ms / a["event_ms_median"],
        "axc_gbps": a["bytes"] / 1e6 / a["event_ms_median"], "mv_gbps": m["bytes"] / 1e6 / mv_ms,
        "axc_ms_best": a["event_ms_best"], "axc_ms_worst": a["event_ms_worst"],
        "mv_ms_best": m.get("ms_best", m.get("event_ms_best")), "mv_ms_worst": m.get("ms_worst", m.get("event_ms_worst")),
        "axc_err_max": a["err_max"], "mv_err_max": m["err_max"], "bytes": a["bytes"], "tensors": a["tensors"],
        "oracle_vs_gguf_py_max": max([c["rel_diff_vs_gguf_py"] for c in a["oracle_checks"] if "rel_diff_vs_gguf_py" in c], default=None),
        "oracle_checks": len([c for c in a["oracle_checks"] if "rel_diff_vs_gguf_py" in c]),
    }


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
        r, spread, verdict = judge(ratios)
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
        summary["C_per_round_ratio_range_both_sessions"] = [min(allr), max(allr)]
        print(f"Pass C per-round ratios over both sessions: {min(allr):.4f} to {max(allr):.4f}.")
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
    gate = [summary[t]["verdict"] for t in ("A", "B", "C") if t in summary]
    if len(gate) == 3:
        overall = "PASS" if all(v == "PASS" for v in gate) else ("INCONCLUSIVE" if "INCONCLUSIVE" in gate and "MISS" not in gate else "MISS")
        summary["speed_gate"] = overall
        print(f"Speed gate of the milestone (all three must pass): **{overall}** (A {gate[0]}, B {gate[1]}, C {gate[2]}).")
    json.dump(summary, open(f"{d}/cu3_summary.json", "w"), indent=1)


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else ".pipeline/benchmarks/cuda")
