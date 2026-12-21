#!/usr/bin/env python3
"""CUDA byte-identity check between two `axc` binaries (E1, design section 7.1).

The CUDA sibling of `spirv_identity.py`. For every top-level `*.axc` in --examples (and the same-named
file in --new-examples, non-recursive) it takes the FIRST value of every hole on each non-comment
`@strategy {` line (the rule of `spirv_identity.first_values`, imported) and runs both binaries as

    axc compile <file> --target cuda --all -o <out>/<side>/<stem>.cu --strategy-value name=v ...

Each side has its own output directory. "Identical" means, per example, all of:

  * equal exit codes;
  * equal stderr, with the input and output paths replaced by fixed placeholders;
  * the same set of produced file names;
  * every produced file equal byte for byte: the `.cu` and the `.cu.axc.meta.json` of every kernel.

An example that fails on both sides with the same exit code and stderr counts as identical and is
listed `both-fail` (the coopmat examples that the CUDA target rejects).

`--expect-changed FILE` takes one `<example>.axc <reason...>` per line (`#` starts a comment). The check
passes only if the set of changed examples equals the listed set. `--report FILE` writes the report:
the base and new commit hashes, the SHA-256 of both `axc` binaries, one line per example (`identical`,
`both-fail` or `expected-change`), and the final `N/N identical (K expected change)`.

It needs no GPU and no NVRTC. Not run in CI. Usage:

    python3 scripts/cuda_identity.py --base-axc BASE/target/release/axc --new-axc target/release/axc \\
        --examples BASE/examples --new-examples examples --out OUTDIR \\
        --expect-changed scripts/e1_expected.txt --report .pipeline/benchmarks/cuda/E1-IDENTITY.txt
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from spirv_identity import first_values  # noqa: E402  (the same hole rule as the SPIR-V check)


def run(axc: Path, src: Path, outdir: Path, holes: list[tuple[str, str]]):
    if outdir.exists():
        shutil.rmtree(outdir)
    outdir.mkdir(parents=True)
    out = outdir / (src.stem + ".cu")
    cmd = [str(axc), "compile", str(src), "--target", "cuda", "--all", "-o", str(out)]
    for n, v in holes:
        cmd += ["--strategy-value", f"{n}={v}"]
    p = subprocess.run(cmd, capture_output=True)
    err = p.stderr.decode("utf-8", "replace")
    err = err.replace(str(src), "<INPUT>").replace(str(outdir), "<OUT>")
    files = {f.name: f.read_bytes() for f in sorted(outdir.iterdir()) if f.is_file()}
    return p.returncode, err, files


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def head_of(examples_dir: Path) -> str:
    """The commit of the checkout that holds `examples_dir`, with a marker for uncommitted source changes."""
    root = examples_dir.resolve().parent
    try:
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, check=True).stdout.decode().strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "crates", "examples", "scripts"],
                               capture_output=True, check=True).stdout.decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return h + (" (uncommitted changes in crates/, examples/ or scripts/)" if dirty else "")


def read_expected(path: Path) -> dict[str, str] | None:
    expected: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name, _, reason = line.partition(" ")
        if name in expected:
            print(f"{path} lists {name} twice", file=sys.stderr)
            return None
        expected[name] = reason.strip()
    return expected


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-axc", required=True, type=Path)
    ap.add_argument("--new-axc", required=True, type=Path)
    ap.add_argument("--examples", required=True, type=Path, help="examples directory for the base binary")
    ap.add_argument("--new-examples", required=True, type=Path, help="examples directory for the new binary")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--expect-changed", type=Path, default=None, help="file listing the examples expected to differ")
    ap.add_argument("--report", type=Path, default=None, help="write the report text here")
    a = ap.parse_args()

    examples = sorted(a.examples.glob("*.axc"))
    if not examples:
        print(f"no .axc files in {a.examples}", file=sys.stderr)
        return 2
    expected: dict[str, str] | None = None
    if a.expect_changed is not None:
        expected = read_expected(a.expect_changed)
        if expected is None:
            return 2

    lines: list[str] = []
    changed: list[str] = []
    both_fail: list[str] = []
    bad = 0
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
            if expected is not None and base_src.name in expected:
                lines.append(f"{base_src.name}: expected-change ({expected[base_src.name]}): " + "; ".join(diffs))
            else:
                lines.append(f"{base_src.name}: UNEXPECTED-CHANGE: " + "; ".join(diffs))
                bad += 1
        elif rc_a != 0:
            both_fail.append(base_src.name)
            lines.append(f"{base_src.name}: both-fail")
        else:
            lines.append(f"{base_src.name}: identical")
    n_expected = 0
    if expected is not None:
        for n in sorted(set(expected) - set(changed)):
            lines.append(f"{n}: EXPECTED-BUT-UNCHANGED ({expected[n]})")
            bad += 1
        n_expected = len(set(expected) & set(changed))
    n_ident = checked - len(changed)
    summary = f"{n_ident}/{n_ident} identical" + (f" ({n_expected} expected change)" if expected is not None else "")
    if both_fail:
        summary += f" ({len(both_fail)} both-fail)"
    report = [
        "E1 CUDA identity report (scripts/cuda_identity.py)",
        f"base commit: {head_of(a.examples)}",
        f"new commit: {head_of(a.new_examples)}",
        f"base axc sha256: {sha256(a.base_axc)}",
        f"new axc sha256: {sha256(a.new_axc)}",
        "",
        *lines,
        "",
        summary,
    ]
    text = "\n".join(report) + "\n"
    print(text, end="")
    if a.report is not None:
        a.report.write_text(text, encoding="utf-8")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
