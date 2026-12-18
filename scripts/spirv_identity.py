#!/usr/bin/env python3
"""SPIR-V byte-identity check between two `axc` binaries (CU1a, design section 0.1).

For every `.axc` in --examples (and the same-named file in --new-examples), take the FIRST
value of every `name: ?[v, ...]` hole on each non-comment `@strategy {` line (de-duplicated
by name) and run both binaries as

    axc compile <file> --all -o <out>/<stem>.spv --strategy-value name=v ...

Compared byte for byte: exit code, stderr (with the input and output paths replaced by fixed
placeholders) and every file produced (`.spv` and sidecars). Prints `N/N identical` or each
difference and exits non-zero on any difference. An example that fails on both sides with the
same stderr counts as identical but is listed as `both-fail`.

With `--expect-changed FILE` the check passes only if the set of changed examples equals the set
listed in FILE (one `<example>.axc <reason>` per line; `#` starts a comment): an unexpected change
and an expected-but-unchanged example both fail. Used for enumerated byte-identity exceptions.

Not run in CI. Usage:

    python3 scripts/spirv_identity.py --base-axc BASE/axc --new-axc NEW/axc \
        --examples BASE/examples --new-examples examples --out OUTDIR
"""
import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

STRATEGY_LINE = re.compile(r"^\s*@strategy\s*\{")
HOLE = re.compile(r"(\w+)\s*:\s*\?\[\s*(-?\d+)")


def first_values(src: str) -> list[tuple[str, str]]:
    """(name, first value) per hole, in order of first appearance."""
    seen: dict[str, str] = {}
    for line in src.splitlines():
        if line.lstrip().startswith("//") or not STRATEGY_LINE.match(line):
            continue
        for name, val in HOLE.findall(line):
            seen.setdefault(name, val)
    return list(seen.items())


def run(axc: Path, src: Path, outdir: Path, holes: list[tuple[str, str]]):
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)
    out = outdir / (src.stem + ".spv")
    cmd = [str(axc), "compile", str(src), "--all", "-o", str(out)]
    for n, v in holes:
        cmd += ["--strategy-value", f"{n}={v}"]
    p = subprocess.run(cmd, capture_output=True)
    err = p.stderr.decode("utf-8", "replace")
    err = err.replace(str(src), "<INPUT>").replace(str(outdir), "<OUT>")
    files = {f.name: f.read_bytes() for f in sorted(outdir.iterdir()) if f.is_file()}
    return p.returncode, err, files


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-axc", required=True, type=Path)
    ap.add_argument("--new-axc", required=True, type=Path)
    ap.add_argument("--examples", required=True, type=Path, help="examples directory for the base binary")
    ap.add_argument("--new-examples", required=True, type=Path, help="examples directory for the new binary")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expect-changed", type=Path, default=None,
                    help="file listing the examples that are expected to differ (see the module docstring)")
    a = ap.parse_args()

    examples = sorted(a.examples.glob("*.axc"))
    if not examples:
        print(f"no .axc files in {a.examples}", file=sys.stderr)
        return 2
    expected: dict[str, str] | None = None
    if a.expect_changed is not None:
        expected = {}
        for raw in a.expect_changed.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if line:
                name, _, reason = line.partition(" ")
                expected[name] = reason.strip()
    changed: list[str] = []
    bad = 0
    both_fail: list[str] = []
    checked = 0
    for base_src in examples:
        new_src = a.new_examples / base_src.name
        if not new_src.exists():
            print(f"MISSING in new examples: {base_src.name}")
            bad += 1
            continue
        checked += 1
        holes = first_values(base_src.read_text(encoding="utf-8", errors="replace"))
        rc_a, err_a, fa = run(a.base_axc, base_src, a.out / "base" / base_src.stem, holes)
        rc_b, err_b, fb = run(a.new_axc, new_src, a.out / "new" / base_src.stem, holes)
        diffs = []
        if rc_a != rc_b:
            diffs.append(f"exit {rc_a} vs {rc_b}")
        if err_a != err_b:
            diffs.append("stderr differs")
        if fa.keys() != fb.keys():
            diffs.append(f"files differ: {sorted(fa)} vs {sorted(fb)}")
        else:
            for name in fa:
                if fa[name] != fb[name]:
                    diffs.append(f"bytes differ: {name}")
        if diffs:
            changed.append(base_src.name)
            print(f"DIFF {base_src.name}: " + "; ".join(diffs)
                  + (f" [expected: {expected[base_src.name]}]" if expected and base_src.name in expected else ""))
            if expected is None or base_src.name not in expected:
                bad += 1
        elif rc_a != 0:
            both_fail.append(base_src.name)
    for n in both_fail:
        print(f"both-fail {n}")
    if expected is not None:
        for n in sorted(set(expected) - set(changed)):
            print(f"EXPECTED-BUT-UNCHANGED {n} ({expected[n]})")
            bad += 1
        print(f"changed {len(changed)} of {checked}; expected {len(expected)}")
    n_ident = checked - len(changed)
    print(f"{n_ident}/{checked} identical" + (f" ({len(both_fail)} both-fail)" if both_fail else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
