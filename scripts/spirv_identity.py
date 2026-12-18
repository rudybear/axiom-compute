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
listed in FILE (one `<example>.axc <class> <reason>` per line; `#` starts a comment): an unexpected
change and an expected-but-unchanged example both fail. An example belongs to exactly one class;
a file that lists an example twice is rejected. Classes (CU2 fix round, design section 0.5):

  subgroup-ext   (B2) the only allowed change is that the new module lacks the four OpExtension
                 instructions "SPV_KHR_shader_subgroup_{basic,vote,arithmetic,ballot}". Checked
                 structurally: every `.spv` of the base, with each opcode-10 instruction whose
                 decoded NUL-terminated literal EQUALS (exact comparison, not prefix) one of the
                 four names removed, must equal the new module word for word (header and id bound
                 included). Exit code, stderr and every non-`.spv` file must be identical.
  port-rewrite   (W3/W4) the two ports, whose hole names and bodies differ between base and new, so
                 their bytes are not compared; they are listed as `port-rewrite: not byte-compared`
                 and verified by AT-3089, AT-3090, AT-3090b and AT-3091.
  cu1b-fix       the CU1b fix-round examples (signed remainder B1, shared_reduce W2): a change is
                 expected and nothing further is checked here.

Not run in CI. Usage:

    python3 scripts/spirv_identity.py --base-axc BASE/axc --new-axc NEW/axc \
        --examples BASE/examples --new-examples examples --out OUTDIR
"""
import argparse
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

STRATEGY_LINE = re.compile(r"^\s*@strategy\s*\{")
HOLE = re.compile(r"(\w+)\s*:\s*\?\[\s*(-?\d+)")

CLASSES = ("subgroup-ext", "port-rewrite", "cu1b-fix")
B2_EXTENSIONS = frozenset({
    "SPV_KHR_shader_subgroup_basic",
    "SPV_KHR_shader_subgroup_vote",
    "SPV_KHR_shader_subgroup_arithmetic",
    "SPV_KHR_shader_subgroup_ballot",
})
OP_EXTENSION = 10


def spirv_words(data: bytes) -> list[int] | None:
    if len(data) % 4 != 0 or len(data) < 20:
        return None
    n = len(data) // 4
    return list(struct.unpack(f"<{n}I", data))


def strip_b2_extensions(words: list[int]) -> list[int] | None:
    """`words` with every OpExtension naming one of the four B2 strings removed; None if malformed.

    The literal is decoded (UTF-8 bytes up to the first NUL) and compared for equality with each
    name, so `SPV_KHR_shader_subgroup_basic_x` is not removed. OpExtension has no result id, so the
    id bound in the header stays exact.
    """
    out = words[:5]
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        if wc == 0 or i + wc > len(words):
            return None
        if op == OP_EXTENSION:
            raw = b"".join(struct.pack("<I", w) for w in words[i + 1:i + wc])
            lit = raw.split(b"\x00", 1)[0].decode("utf-8", "replace")
            if lit in B2_EXTENSIONS:
                i += wc
                continue
        out.extend(words[i:i + wc])
        i += wc
    return out


def subgroup_ext_structural(rc_a, err_a, fa, rc_b, err_b, fb) -> list[str]:
    """Problems with the claim that new == base minus the four B2 OpExtension instructions."""
    problems: list[str] = []
    if rc_a != rc_b:
        problems.append(f"exit {rc_a} vs {rc_b}")
    if err_a != err_b:
        problems.append("stderr differs")
    if fa.keys() != fb.keys():
        problems.append(f"files differ: {sorted(fa)} vs {sorted(fb)}")
        return problems
    removed_any = False
    for name in fa:
        if not name.endswith(".spv"):
            if fa[name] != fb[name]:
                problems.append(f"non-spv file differs: {name}")
            continue
        wa, wb = spirv_words(fa[name]), spirv_words(fb[name])
        if wa is None or wb is None:
            problems.append(f"{name}: not a SPIR-V word stream")
            continue
        stripped = strip_b2_extensions(wa)
        if stripped is None:
            problems.append(f"{name}: malformed base instruction stream")
            continue
        if len(stripped) != len(wa):
            removed_any = True
        if stripped != wb:
            problems.append(f"{name}: new module != base minus the B2 OpExtension instructions")
    if not removed_any and not problems:
        problems.append("no B2 OpExtension was removed (example does not belong to this class)")
    return problems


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
    ap.add_argument("--classes", default=None,
                    help="comma-separated classes to expect (default: all). For a comparison against a base that already "
                         "contains the other classes' changes, e.g. the parent of the B2 commit; examples of the "
                         "other classes must then be byte-identical")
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
                if name in expected:
                    print(f"exceptions file lists {name} twice; an example belongs to exactly one class",
                          file=sys.stderr)
                    return 2
                reason = reason.strip()
                cls = reason.split(" ", 1)[0]
                if cls not in CLASSES:
                    print(f"{name}: unknown class {cls!r} (known: {', '.join(CLASSES)})", file=sys.stderr)
                    return 2
                expected[name] = reason
    if expected is not None and a.classes is not None:
        keep = set(a.classes.split(","))
        expected = {n: r for n, r in expected.items() if r.split(" ", 1)[0] in keep}
    changed: list[str] = []
    bad = 0
    both_fail: list[str] = []
    new_only: list[str] = []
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
        cls = expected[base_src.name].split(" ", 1)[0] if expected and base_src.name in expected else None
        if cls == "port-rewrite":
            changed.append(base_src.name)
            print(f"port-rewrite: not byte-compared {base_src.name}")
            continue
        if cls == "subgroup-ext":
            problems = subgroup_ext_structural(rc_a, err_a, fa, rc_b, err_b, fb)
            if problems:
                print(f"SUBGROUP-EXT-FAIL {base_src.name}: " + "; ".join(problems))
                bad += 1
            else:
                print(f"subgroup-ext ok {base_src.name}: new == base minus the B2 OpExtension instructions")
            changed.append(base_src.name)
            continue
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
        # An example that does not exist in the BASE tree is new on this branch: there is nothing to
        # compare it with. It satisfies its expectation if it exists in the new tree.
        base_names = {p.name for p in examples}
        for n in sorted(set(expected) - set(changed)):
            if n not in base_names:
                if (a.new_examples / n).exists():
                    print(f"new-example {n}: not in the base tree, not compared ({expected[n]})")
                    new_only.append(n)
                else:
                    print(f"EXPECTED-BUT-MISSING {n}: in neither tree ({expected[n]})")
                    bad += 1
                continue
            print(f"EXPECTED-BUT-UNCHANGED {n} ({expected[n]})")
            bad += 1
        print(f"changed {len(changed)} of {checked}; expected {len(expected)} ({len(new_only)} of them new in this branch)")
    n_ident = checked - len(changed)
    print(f"{n_ident}/{checked} identical" + (f" ({len(both_fail)} both-fail)" if both_fail else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
