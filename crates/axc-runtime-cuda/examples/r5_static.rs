//! R5.2: the static investigation tool (design `.pipeline/milestones/R5-small-matvec.md`, section 5).
//!
//! Nothing here times anything. The tool builds CUDA C text into cubins with NVRTC, disassembles them
//! with `cuobjdump`, and computes static facts of the listings: counts, the load-width histogram,
//! registers, a normalised opcode sequence. Static facts are never evidence of speed (design section 6).
//!
//! ```text
//! r5_static build  --nvrtc LIB (--cu FILE | --mv-slice MV.cu) [--wide] --out-dir DIR --name NAME
//! r5_static facts  LISTING.sass [--function NAME] [--res FILE.res]
//! r5_static report --nvrtc LIB            # S0.2 - S3: rebuilds everything, writes R5-STATIC.{json,md}
//! ```
//!
//! The host-only unit tests (`cargo test --workspace`) never open NVRTC and never create a CUDA
//! context. The `#[ignore]` tests are gated as the design's section 8 says: `AXC_ENABLE_R5_STATIC_TESTS`
//! (unset skips, `1` runs, anything else fails) and, when it is `1`, `AXC_R5_NVRTC_LIB` naming NVRTC 13.0;
//! the two GPU-correctness tests are gated by `AXC_ENABLE_CUDA_TESTS` as every CUDA test is.

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

// ── Paths ────────────────────────────────────────────────────────────────────────────────────────

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// `.pipeline/benchmarks/cuda`.
fn bench_dir() -> PathBuf {
    repo_root().join(".pipeline/benchmarks/cuda")
}

/// `.pipeline/benchmarks/cuda/r5`.
fn r5_dir() -> PathBuf {
    bench_dir().join("r5")
}

fn variants_dir() -> PathBuf {
    r5_dir().join("variants")
}

// ── Subprocess helpers: sha256sum and cuobjdump ──────────────────────────────────────────────────────

fn run_with_stdin(cmd: &str, args: &[&str], stdin: &[u8]) -> Result<String, String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run `{cmd}`: {e}"))?;
    // Write on another thread: a child that fills its stdout pipe before reading all of stdin must not deadlock.
    let mut pipe = child.stdin.take().ok_or_else(|| format!("`{cmd}` has no stdin"))?;
    let data: Vec<u8> = stdin.to_vec();
    let writer = std::thread::spawn(move || {
        let _ = pipe.write_all(&data);
    });
    let out = child.wait_with_output().map_err(|e| format!("`{cmd}` failed: {e}"))?;
    let _ = writer.join();
    if !out.status.success() {
        return Err(format!("`{cmd} {}` exited with {}: {}", args.join(" "), out.status, String::from_utf8_lossy(&out.stderr)));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// SHA-256 of `data` as 64 hex digits, from `sha256sum` (the design names that tool).
fn sha256_hex(data: &[u8]) -> Result<String, String> {
    let out = run_with_stdin("sha256sum", &[], data)?;
    let hex: &str = out.split_whitespace().next().unwrap_or("");
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("unexpected `sha256sum` output: {out:?}"));
    }
    Ok(hex.to_owned())
}

fn sha256_file(path: &Path) -> Result<String, String> {
    sha256_hex(&std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?)
}

fn first_line_of(cmd: &str, args: &[&str]) -> String {
    run_with_stdin(cmd, args, &[]).map(|s| s.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_owned()).unwrap_or_else(|e| format!("unavailable: {e}"))
}

fn cuobjdump_version() -> String {
    // The release line, for example "Cuda compilation tools, release 12.9, V12.9.82".
    run_with_stdin("cuobjdump", &["--version"], &[])
        .map(|s| s.lines().find(|l| l.contains("release")).unwrap_or("").trim().to_owned())
        .unwrap_or_else(|e| format!("unavailable: {e}"))
}

fn cuobjdump(args: &[&str], file: &Path) -> Result<String, String> {
    let f: String = file.to_string_lossy().into_owned();
    let mut a: Vec<&str> = args.to_vec();
    a.push(&f);
    run_with_stdin("cuobjdump", &a, &[])
}

// ── The Wide text transform (design section 5.3) ─────────────────────────────────────────────────────

/// The three prelude helpers exactly as `axc-codegen-cuda`'s prelude emits them at `85f58ed`.
/// AT-3127 checks them against the emitter's own output.
const SHL_OLD: &str = "template <typename T> __device__ __forceinline__ T axc_shl(T x, T n) {
  typedef typename axc_wide<T>::type U;
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x << (unsigned)n) : (T)0;
}
";
const SHR_OLD: &str = "template <typename T> __device__ __forceinline__ T axc_shr(T x, T n) {
  return ((typename axc_wide<T>::type)n < (typename axc_wide<T>::type)(sizeof(T) * 8))
             ? (T)(x >> (unsigned)n) : (T)(x < (T)0 ? (T)-1 : (T)0);
}
";
const LSHR_OLD: &str = "template <typename T> __device__ __forceinline__ T axc_lshr(T x, T n) {
  typedef typename axc_wide<T>::type U;
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x >> (unsigned)n) : (T)0;
}
";

/// The replacements: the same template with a first branch for 32-bit operands, a 64-bit shift by
/// `min(n, 32)` truncated to 32 bits. `axc_shr`'s branch needs a signed T: HIR admits no unsigned `shr`.
const SHL_NEW: &str = "// R5 Wide (text transform, not an emitter option): for a 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1).
template <typename T> __device__ __forceinline__ T axc_shl(T x, T n) {
  typedef typename axc_wide<T>::type U;
  if (sizeof(T) == 4) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(unsigned)((unsigned long long)(unsigned)x << s); }
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x << (unsigned)n) : (T)0;
}
";
const SHR_NEW: &str = "// R5 Wide (text transform, not an emitter option): for a signed 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1). It assumes `>>` on a negative signed
// operand is arithmetic: implementation-defined in C++17, arithmetic under NVVM, the same assumption axc_shr already
// makes (CU design section 5.1). An unsigned 32-bit instantiation (unreachable: HIR rejects shr on unsigned) keeps the guarded body.
template <typename T> __device__ __forceinline__ T axc_shr(T x, T n) {
  if (sizeof(T) == 4 && axc_is_signed<T>::value) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(int)((long long)(int)x >> s); }
  return ((typename axc_wide<T>::type)n < (typename axc_wide<T>::type)(sizeof(T) * 8))
             ? (T)(x >> (unsigned)n) : (T)(x < (T)0 ? (T)-1 : (T)0);
}
";
const LSHR_NEW: &str = "// R5 Wide (text transform, not an emitter option): for a 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1).
template <typename T> __device__ __forceinline__ T axc_lshr(T x, T n) {
  typedef typename axc_wide<T>::type U;
  if (sizeof(T) == 4) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(unsigned)((unsigned long long)(unsigned)x >> s); }
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x >> (unsigned)n) : (T)0;
}
";

/// The helper table: name, the text the emitter writes, the text the transform writes.
const WIDE_HELPERS: [(&str, &str, &str); 3] =
    [("axc_shl", SHL_OLD, SHL_NEW), ("axc_shr", SHR_OLD, SHR_NEW), ("axc_lshr", LSHR_OLD, LSHR_NEW)];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
enum WideError {
    /// A helper definition must occur exactly once.
    #[error("the transform needs exactly one definition of `{name}`, found {found}")]
    Helper { name: &'static str, found: usize },
}

/// Replace the three helper definitions of an emitted `.cu` by their Wide forms. Every byte outside the
/// three definitions is kept. Each definition must occur exactly once, so applying the transform to its own
/// output fails (the helpers are no longer found).
fn wide_transform(cu: &str) -> Result<String, WideError> {
    for (name, old, _) in WIDE_HELPERS {
        let found: usize = cu.matches(old).count();
        if found != 1 {
            return Err(WideError::Helper { name, found });
        }
    }
    let mut out: String = cu.to_owned();
    for (_, old, new) in WIDE_HELPERS {
        out = out.replacen(old, new, 1);
    }
    Ok(out)
}

// ── SASS listings (design section 5.2) ───────────────────────────────────────────────────────────────

/// One instruction of a `cuobjdump -sass` listing.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Inst {
    /// Byte offset, from the `/*0030*/` prefix.
    off: u32,
    /// The guard predicate with its polarity, for example `P0` or `!UP1`; `None` when unguarded.
    guard: Option<String>,
    /// The full mnemonic, for example `LDG.E.128.CONSTANT`.
    op: String,
    /// Everything after the mnemonic, trimmed, without the trailing `;`.
    operands: String,
}

impl Inst {
    /// The opcode root: the mnemonic up to the first `.`.
    fn root(&self) -> &str {
        self.op.split('.').next().unwrap_or("")
    }
    fn is_nop(&self) -> bool {
        self.root() == "NOP"
    }
    fn operand_list(&self) -> Vec<&str> {
        if self.operands.is_empty() {
            Vec::new()
        } else {
            self.operands.split(',').map(str::trim).collect()
        }
    }
    /// The target of a `BRA`: its last operand, when that is a hexadecimal address.
    fn branch_target(&self) -> Option<u32> {
        if self.root() != "BRA" {
            return None;
        }
        let last: &str = self.operand_list().last()?;
        u32::from_str_radix(last.strip_prefix("0x")?, 16).ok()
    }
    /// A branch is predicated when it has a guard or a predicate as its first operand (`BRA.U !UP0, 0x1a0`).
    fn is_predicated_branch(&self) -> bool {
        if self.guard.is_some() {
            return true;
        }
        match self.operand_list().first() {
            Some(first) => is_predicate_token(first.trim_start_matches('!')),
            None => false,
        }
    }
}

/// `P0`..`P6`, `PT`, `UP0`.., `UPT`.
fn is_predicate_token(t: &str) -> bool {
    let body: &str = t.strip_prefix("UP").or_else(|| t.strip_prefix('P')).unwrap_or("");
    !body.is_empty() && (body == "T" || body.bytes().all(|b| b.is_ascii_digit()))
}

/// What can be wrong with a listing or a facts request.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
enum FactsError {
    #[error("line {line} looks like an instruction but does not parse ({why}): `{text}`")]
    BadInstruction { line: usize, why: &'static str, text: String },
    #[error("no function named `{0}` in the listing")]
    NoFunction(String),
    #[error("the listing has {0} functions; name one with --function")]
    AmbiguousFunction(usize),
    #[error("no predicated back edge: the loop rule does not apply to this listing")]
    NoPredicatedBackEdge,
    #[error("the function `{0}` has no instructions")]
    Empty(String),
    #[error("resource usage: {0}")]
    ResUsage(String),
}

/// A function of a listing.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Function {
    name: String,
    /// Every instruction, `NOP` included (offsets stay meaningful); `facts` skips the `NOP`s.
    insts: Vec<Inst>,
}

/// Parse an instruction line, or `Ok(None)` when the line is not one.
fn parse_inst_line(line: &str, line_no: usize) -> Result<Option<Inst>, FactsError> {
    let t: &str = line.trim();
    let Some(rest) = t.strip_prefix("/*") else { return Ok(None) };
    let Some((hex, rest)) = rest.split_once("*/") else { return Ok(None) };
    let bad = |why: &'static str| FactsError::BadInstruction { line: line_no, why, text: t.to_owned() };
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        // `/* 0x... */` continuation lines (the encoding words) start with a space.
        return Ok(None);
    }
    if hex.len() < 4 {
        // cuobjdump prints at least four digits: a shorter offset is another format, not a continuation line.
        return Err(bad("offset has fewer than 4 hex digits"));
    }
    let off: u32 = u32::from_str_radix(hex, 16).map_err(|_| bad("offset"))?;
    // The instruction text ends at the `;` before the trailing `/* 0x... */` encoding comment.
    let body: &str = rest.trim();
    let Some(enc_at) = body.rfind("/*") else { return Err(bad("no encoding comment")) };
    let (text, enc) = body.split_at(enc_at);
    let enc: &str = enc.trim();
    if !(enc.starts_with("/* 0x") && enc.ends_with("*/")) {
        return Err(bad("malformed encoding comment"));
    }
    let text: &str = text.trim();
    let Some(text) = text.strip_suffix(';') else { return Err(bad("no `;`")) };
    let mut text: &str = text.trim();
    let mut guard: Option<String> = None;
    if let Some(g) = text.strip_prefix('@') {
        let (tok, tail) = g.split_once(char::is_whitespace).ok_or_else(|| bad("guard without an instruction"))?;
        if !is_predicate_token(tok.trim_start_matches('!')) {
            return Err(bad("guard is not a predicate"));
        }
        guard = Some(tok.to_owned());
        text = tail.trim();
    }
    let (op, operands) = match text.split_once(char::is_whitespace) {
        Some((op, rest)) => (op, rest.trim()),
        None => (text, ""),
    };
    let first = op.chars().next().ok_or_else(|| bad("empty mnemonic"))?;
    if !first.is_ascii_uppercase() || !op.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_' || b == b'.') {
        return Err(bad("mnemonic"));
    }
    let inst = Inst { off, guard, op: op.to_owned(), operands: operands.to_owned() };
    // The loop rule needs absolute branch targets. A label form (`(.L_x_3)`, nvdisasm style) would otherwise end in the
    // misleading "no predicated back edge" error.
    if inst.root() == "BRA" && inst.branch_target().is_none() {
        return Err(bad("BRA target is not an absolute hex address"));
    }
    Ok(Some(inst))
}

/// Parse every function of a `cuobjdump -sass` listing. An instruction line that does not parse is an error
/// naming the line; unknown opcodes are kept (no check depends on a list of known opcodes).
fn parse_listing(text: &str) -> Result<Vec<Function>, FactsError> {
    let mut out: Vec<Function> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if let Some(name) = line.trim().strip_prefix("Function :") {
            out.push(Function { name: name.trim().to_owned(), insts: Vec::new() });
            continue;
        }
        if let Some(inst) = parse_inst_line(line, i + 1)? {
            match out.last_mut() {
                Some(f) => f.insts.push(inst),
                None => {
                    return Err(FactsError::BadInstruction { line: i + 1, why: "instruction before any `Function :` line", text: line.trim().to_owned() })
                }
            }
        }
    }
    Ok(out)
}

/// Select one function by name, or the only one when `name` is `None`.
fn select_function<'a>(fs: &'a [Function], name: Option<&str>) -> Result<&'a Function, FactsError> {
    match name {
        Some(n) => fs.iter().find(|f| f.name == n).ok_or_else(|| FactsError::NoFunction(n.to_owned())),
        None if fs.len() == 1 => Ok(&fs[0]),
        None => Err(FactsError::AmbiguousFunction(fs.len())),
    }
}

/// The numbers of `cuobjdump -res-usage` for one function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ResUsage {
    reg: u32,
    stack: u32,
    shared: u32,
    local: u32,
}

/// Parse `cuobjdump -res-usage` output: `Function NAME:` then a `REG:40 STACK:0 SHARED:1152 LOCAL:0 ...` line.
fn parse_res_usage(text: &str) -> Result<BTreeMap<String, ResUsage>, FactsError> {
    let mut out: BTreeMap<String, ResUsage> = BTreeMap::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        let t: &str = line.trim();
        if let Some(rest) = t.strip_prefix("Function ") {
            current = Some(rest.trim_end_matches(':').trim().to_owned());
        } else if t.starts_with("REG:") {
            let name: String = current.clone().ok_or_else(|| FactsError::ResUsage(format!("`{t}` before any `Function` line")))?;
            let field = |key: &str| -> Result<u32, FactsError> {
                t.split_whitespace()
                    .find_map(|w| w.strip_prefix(key))
                    .ok_or_else(|| FactsError::ResUsage(format!("no `{key}` in `{t}`")))?
                    .parse()
                    .map_err(|_| FactsError::ResUsage(format!("`{key}` is not a number in `{t}`")))
            };
            out.insert(name, ResUsage { reg: field("REG:")?, stack: field("STACK:")?, shared: field("SHARED:")?, local: field("LOCAL:")? });
        }
    }
    Ok(out)
}

/// Counts of one region.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
struct RegionFacts {
    n: usize,
    /// By opcode root.
    by_root: BTreeMap<String, usize>,
    /// By full mnemonic, for every memory operation (roots starting with LDG, LDS, LDL, STL, LDC, STG, STS).
    mem: BTreeMap<String, usize>,
}

/// The load-width histogram of the `LDG`s.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
struct LdgHist {
    w128: usize,
    w64: usize,
    /// Every other width (32-bit and narrower).
    w32: usize,
}

/// The facts of one function (design section 5.2).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct Facts {
    /// Non-`NOP` instructions.
    total: usize,
    /// The loop: byte offsets of the target and of the predicated back edge.
    loop_target: u32,
    loop_branch: u32,
    prologue: RegionFacts,
    loop_: RegionFacts,
    rest: RegionFacts,
    ldg: LdgHist,
    ldg_loop: LdgHist,
    /// `LDL` + `STL` over the whole function.
    ldl_stl: usize,
    regs: Option<u32>,
    s2r_before_first_exit: bool,
    /// Loop-relative indices (non-`NOP` instructions) of the first and the last `LDG`.
    first_ldg_in_loop: Option<usize>,
    last_ldg_in_loop: Option<usize>,
    /// Loop-relative indices of the `LDC`s in the loop.
    ldc_in_loop: Vec<usize>,
    /// An `S2R ... SR_CgaCtaId` after the first barrier (H3, report only).
    s2r_cga_after_bar: bool,
    /// The innermost `BSSY.RECONVERGENT`..`BSYNC.RECONVERGENT` pair in the loop that contains an `SHF` with a
    /// register shift amount: its instruction count (report only).
    decode_region: Option<usize>,
}

fn is_mem_root(root: &str) -> bool {
    ["LDG", "LDS", "LDL", "STL", "LDC", "STG", "STS"].iter().any(|p| root.starts_with(p))
}

fn region_facts(insts: &[&Inst]) -> RegionFacts {
    let mut r = RegionFacts { n: insts.len(), ..RegionFacts::default() };
    for i in insts {
        *r.by_root.entry(i.root().to_owned()).or_insert(0) += 1;
        if is_mem_root(i.root()) {
            *r.mem.entry(i.op.clone()).or_insert(0) += 1;
        }
    }
    r
}

fn ldg_hist(insts: &[&Inst]) -> LdgHist {
    let mut h = LdgHist::default();
    for i in insts.iter().filter(|i| i.root() == "LDG") {
        let widths: Vec<&str> = i.op.split('.').collect();
        if widths.contains(&"128") {
            h.w128 += 1;
        } else if widths.contains(&"64") {
            h.w64 += 1;
        } else {
            h.w32 += 1;
        }
    }
    h
}

/// The loop of a function: the predicated backward branch with the largest span. Returns `(target, branch)` offsets.
fn find_loop(insts: &[&Inst]) -> Result<(u32, u32), FactsError> {
    let mut best: Option<(u32, u32)> = None;
    for i in insts {
        if !i.is_predicated_branch() {
            continue;
        }
        let Some(t) = i.branch_target() else { continue };
        if t >= i.off {
            continue;
        }
        let span: u32 = i.off - t;
        if best.is_none_or(|(bt, bb)| span > bb - bt) {
            best = Some((t, i.off));
        }
    }
    best.ok_or(FactsError::NoPredicatedBackEdge)
}

/// Whether the shift amount (third operand) of an `SHF` is a register.
fn shf_has_register_amount(i: &Inst) -> bool {
    if i.root() != "SHF" {
        return false;
    }
    match i.operand_list().get(2) {
        Some(a) => {
            let a: &str = a.trim_start_matches(['-', '~']);
            let digits = |p: &str| a.strip_prefix(p).is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
            a == "RZ" || digits("R") || digits("UR") || a == "URZ"
        }
        None => false,
    }
}

/// `B2` of `BSSY.RECONVERGENT B2, 0x8f0` / `BSYNC.RECONVERGENT B2`.
fn barrier_register(i: &Inst) -> Option<&str> {
    i.operand_list().first().copied().filter(|b| b.starts_with('B'))
}

/// The instruction count of the innermost reconvergence pair in `lp` that contains an `SHF` with a register amount.
fn decode_region(lp: &[&Inst]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (a, i) in lp.iter().enumerate() {
        if i.op != "BSSY.RECONVERGENT" {
            continue;
        }
        let Some(reg) = barrier_register(i) else { continue };
        let Some(b) = lp[a + 1..].iter().position(|j| j.op == "BSYNC.RECONVERGENT" && barrier_register(j) == Some(reg)).map(|p| a + 1 + p) else {
            continue;
        };
        if lp[a..=b].iter().any(|j| shf_has_register_amount(j)) {
            let n: usize = b - a + 1;
            best = Some(best.map_or(n, |m| m.min(n)));
        }
    }
    best
}

/// Compute the facts of one function.
fn facts(f: &Function, res: Option<&ResUsage>) -> Result<Facts, FactsError> {
    let all: Vec<&Inst> = f.insts.iter().filter(|i| !i.is_nop()).collect();
    if all.is_empty() {
        return Err(FactsError::Empty(f.name.clone()));
    }
    let (lt, lb) = find_loop(&all)?;
    let pro: Vec<&Inst> = all.iter().copied().filter(|i| i.off < lt).collect();
    let lp: Vec<&Inst> = all.iter().copied().filter(|i| i.off >= lt && i.off <= lb).collect();
    let rest: Vec<&Inst> = all.iter().copied().filter(|i| i.off > lb).collect();
    let first_s2r = all.iter().position(|i| i.root() == "S2R");
    let first_exit = all.iter().position(|i| i.root() == "EXIT");
    let s2r_before_first_exit = match (first_s2r, first_exit) {
        (Some(s), Some(e)) => s < e,
        (Some(_), None) => true,
        (None, _) => false,
    };
    let ldg_idx: Vec<usize> = lp.iter().enumerate().filter(|(_, i)| i.root() == "LDG").map(|(k, _)| k).collect();
    let first_bar = all.iter().position(|i| i.root() == "BAR");
    let s2r_cga_after_bar = first_bar.is_some_and(|b| all[b..].iter().any(|i| i.root() == "S2R" && i.operands.contains("SR_CgaCtaId")));
    Ok(Facts {
        total: all.len(),
        loop_target: lt,
        loop_branch: lb,
        prologue: region_facts(&pro),
        loop_: region_facts(&lp),
        rest: region_facts(&rest),
        ldg: ldg_hist(&all),
        ldg_loop: ldg_hist(&lp),
        ldl_stl: all.iter().filter(|i| matches!(i.root(), "LDL" | "STL")).count(),
        regs: res.map(|r| r.reg),
        s2r_before_first_exit,
        first_ldg_in_loop: ldg_idx.first().copied(),
        last_ldg_in_loop: ldg_idx.last().copied(),
        ldc_in_loop: lp.iter().enumerate().filter(|(_, i)| i.root() == "LDC").map(|(k, _)| k).collect(),
        s2r_cga_after_bar,
        decode_region: decode_region(&lp),
    })
}

/// The three regions' instructions, for sequence comparisons.
fn regions_of<'a>(f: &'a Function, facts: &Facts) -> [Vec<&'a Inst>; 3] {
    let all: Vec<&Inst> = f.insts.iter().filter(|i| !i.is_nop()).collect();
    [
        all.iter().copied().filter(|i| i.off < facts.loop_target).collect(),
        all.iter().copied().filter(|i| i.off >= facts.loop_target && i.off <= facts.loop_branch).collect(),
        all.iter().copied().filter(|i| i.off > facts.loop_branch).collect(),
    ]
}

/// Normalise operand text: registers become `R`, uniform registers `UR`, predicates `P` (uniform ones `UP`),
/// barrier registers `B`, immediates and addresses `#`. `.reuse` flags are dropped: they follow the register
/// allocation, not the opcode sequence.
fn normalise_operands(ops: &str) -> String {
    let ops: String = ops.replace(".reuse", "");
    let b: &[u8] = ops.as_bytes();
    let mut out = String::with_capacity(ops.len());
    let mut i = 0;
    while i < b.len() {
        let c: u8 = b[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let w: &str = &ops[s..i];
            let digits = |p: &str| w.strip_prefix(p).is_some_and(|d| !d.is_empty() && d.bytes().all(|x| x.is_ascii_digit()));
            if w == "RZ" || digits("R") {
                out.push('R');
            } else if w == "URZ" || digits("UR") {
                out.push_str("UR");
            } else if w == "PT" || digits("P") {
                out.push('P');
            } else if w == "UPT" || digits("UP") {
                out.push_str("UP");
            } else if digits("B") {
                out.push('B');
            } else {
                out.push_str(w);
            }
        } else if c.is_ascii_digit() {
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || b[i] == b'_') {
                i += 1;
            }
            out.push('#');
        } else {
            out.push(c as char);
            i += 1;
        }
    }
    out
}

/// One instruction as its normalised form: guard polarity kept, mnemonic kept, operands normalised.
fn normalise(i: &Inst) -> String {
    let g: String = match &i.guard {
        Some(g) if g.starts_with('!') => "@!P ".to_owned(),
        Some(g) if g.trim_start_matches('!').starts_with("UP") => "@UP ".to_owned(),
        Some(_) => "@P ".to_owned(),
        None => String::new(),
    };
    format!("{g}{} {}", i.op, normalise_operands(&i.operands)).trim_end().to_owned()
}

fn normalised_sequence(insts: &[&Inst]) -> Vec<String> {
    insts.iter().map(|i| normalise(i)).collect()
}

/// One changed span of an LCS diff: `a[a0..a1]` was replaced by `b[b0..b1]` (either side may be empty).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DiffSpan {
    a: (usize, usize),
    b: (usize, usize),
}

/// The changed spans between two sequences, from a longest-common-subsequence table.
fn lcs_diff<T: PartialEq>(a: &[T], b: &[T]) -> Vec<DiffSpan> {
    let (n, m) = (a.len(), b.len());
    // lcs[i][j]: length of the LCS of a[i..] and b[j..].
    let mut lcs: Vec<Vec<u32>> = vec![vec![0; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i][j] = if a[i] == b[j] { lcs[i + 1][j + 1] + 1 } else { lcs[i + 1][j].max(lcs[i][j + 1]) };
        }
    }
    let mut spans: Vec<DiffSpan> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    let mut open: Option<(usize, usize)> = None;
    while i < n || j < m {
        if i < n && j < m && a[i] == b[j] {
            if let Some((sa, sb)) = open.take() {
                spans.push(DiffSpan { a: (sa, i), b: (sb, j) });
            }
            i += 1;
            j += 1;
        } else {
            open.get_or_insert((i, j));
            if j < m && (i == n || lcs[i][j + 1] >= lcs[i + 1][j]) {
                j += 1;
            } else {
                i += 1;
            }
        }
    }
    if let Some((sa, sb)) = open {
        spans.push(DiffSpan { a: (sa, n), b: (sb, m) });
    }
    spans
}

// ── The mv slice (design section 5.1) ────────────────────────────────────────────────────────────────

/// SHA-256 of the engine's `experiments/e0_cuda/mv.cu` that the repository copy must have.
const MV_SHA256: &str = "16427d779e2b43b59f7da85a67d0ab9052512585ab079deceac431c999e82d47";

/// The instantiations of the mv slice and the symbols they produce.
const MV_INSTANTIATIONS: [(&str, &str, &str); 4] = [
    ("q4_v32<256,1,XF>", "_Z6q4_v32ILi256ELi1E2XFEvPKjPKvPfii", "mv_q4_v32_lr256"),
    ("q4_v32<160,1,XF>", "_Z6q4_v32ILi160ELi1E2XFEvPKjPKvPfii", "mv_q4_v32_lr160"),
    ("q6_v14<256,1,XF>", "_Z6q6_v14ILi256ELi1E2XFEvPKjPKvPfii", "mv_q6_v14_lr256"),
    ("q6_v14<384,1,XF>", "_Z6q6_v14ILi384ELi1E2XFEvPKjPKvPfii", "mv_q6_v14_lr384"),
];

/// Names a slice must define, with the text that defines each.
const MV_DEFINITIONS: [(&str, &str); 11] = [
    ("u32", "typedef unsigned int u32;"),
    ("u64", "typedef unsigned long long u64;"),
    ("FI", "#define FI "),
    ("ABL", "#ifndef ABL"),
    ("h2f", "FI float h2f("),
    ("XF", "struct XF"),
    ("reduce_write", "void reduce_write("),
    ("q4_lane", "FI float q4_lane("),
    ("q4_v32", "__global__ void q4_v32("),
    ("shr128", "FI void shr128("),
    ("q6_v14", "__global__ void q6_v14("),
];

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
enum MvSliceError {
    #[error("mv.cu has SHA-256 {got}, expected {want}")]
    Sha { got: String, want: &'static str },
    #[error("anchor `{0}` is missing from mv.cu")]
    Anchor(&'static str),
    #[error("the slice does not define `{0}`")]
    Definition(&'static str),
}

/// The text of the slice, from `typedef unsigned int u32;` through the closing brace of `q6_v14`, behind an
/// `#include <cuda_fp16.h>` and followed by the four explicit instantiations. `sha` is the SHA-256 of `mv`.
fn mv_slice(mv: &str, sha: &str) -> Result<String, MvSliceError> {
    if sha != MV_SHA256 {
        return Err(MvSliceError::Sha { got: sha.to_owned(), want: MV_SHA256 });
    }
    let start: usize = mv.find("typedef unsigned int u32;").ok_or(MvSliceError::Anchor("typedef unsigned int u32;"))?;
    let kernel: usize = mv[start..].find("__global__ void q6_v14(").map(|p| start + p).ok_or(MvSliceError::Anchor("__global__ void q6_v14("))?;
    let open: usize = mv[kernel..].find('{').map(|p| kernel + p).ok_or(MvSliceError::Anchor("the body of q6_v14"))?;
    let mut depth = 0usize;
    let mut end: Option<usize> = None;
    for (k, c) in mv[open..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = Some(open + k + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    let end: usize = end.ok_or(MvSliceError::Anchor("the closing brace of q6_v14"))?;
    let span: &str = &mv[start..end];
    for (name, text) in MV_DEFINITIONS {
        if !span.contains(text) {
            return Err(MvSliceError::Definition(name));
        }
    }
    let mut out = String::from("#include <cuda_fp16.h>\n");
    out.push_str(span);
    out.push('\n');
    for (inst, _, _) in MV_INSTANTIATIONS {
        let (name, args) = inst.split_once('<').unwrap_or((inst, ""));
        out.push_str(&format!(
            "template __global__ void {name}<{args}(const u32* __restrict__, const void* __restrict__, float* __restrict__, int, int);\n"
        ));
    }
    Ok(out)
}

/// The engine's `tools/sass_hash.py` normalisation (offsets and encodings dropped, whitespace collapsed,
/// addresses of control-flow instructions replaced), one line per instruction, `NOP`s included.
fn sass_hash_lines(f: &Function) -> Vec<String> {
    const CF: [&str; 11] = ["BRA", "BSSY", "BSYNC", "BREAK", "CALL", "JMP", "JMX", "BRX", "RET", "SYNC", "NANOSLEEP"];
    f.insts
        .iter()
        .map(|i| {
            let guard: String = i.guard.as_ref().map(|g| format!("@{g} ")).unwrap_or_default();
            let text: String = format!("{guard}{} {}", i.op, i.operands).split_whitespace().collect::<Vec<_>>().join(" ");
            let is_cf = text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).any(|w| CF.contains(&w));
            if !is_cf {
                return text;
            }
            // Replace every hexadecimal address by `<T>`.
            let mut out = String::with_capacity(text.len());
            let b = text.as_bytes();
            let mut k = 0;
            while k < b.len() {
                if b[k] == b'0' && k + 2 < b.len() && (b[k + 1] == b'x' || b[k + 1] == b'X') && b[k + 2].is_ascii_hexdigit() {
                    k += 2;
                    while k < b.len() && b[k].is_ascii_hexdigit() {
                        k += 1;
                    }
                    out.push_str("<T>");
                } else {
                    out.push(b[k] as char);
                    k += 1;
                }
            }
            out
        })
        .collect()
}

// ── The five committed picks and the emitter ─────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug)]
struct PortPick {
    /// The id used in variant names.
    id: &'static str,
    /// The file stem of the committed `.cu` / `.cubin` / `.sass` under `.pipeline/benchmarks/cuda/kernels`.
    stem: &'static str,
    example: &'static str,
    kernel: &'static str,
    lr: i64,
    tpb: i64,
}

const PICKS: [PortPick; 5] = [
    PortPick { id: "q4_lr160", stem: "q4k_matvec_v32_lr160_bd160", example: "q4k_matvec_v32.axc", kernel: "q4k_matvec_v32", lr: 160, tpb: 1 },
    PortPick { id: "q4_lr256", stem: "q4k_matvec_v32_lr256_bd256", example: "q4k_matvec_v32.axc", kernel: "q4k_matvec_v32", lr: 256, tpb: 1 },
    PortPick { id: "q6_lr256_bd256", stem: "q6k_matvec_v14_lr256_bd256", example: "q6k_matvec_v14.axc", kernel: "q6k_matvec_v14", lr: 256, tpb: 1 },
    PortPick { id: "q6_lr256_bd512", stem: "q6k_matvec_v14_lr256_bd512", example: "q6k_matvec_v14.axc", kernel: "q6k_matvec_v14", lr: 256, tpb: 2 },
    PortPick { id: "q6_lr384", stem: "q6k_matvec_v14_lr384_bd384", example: "q6k_matvec_v14.axc", kernel: "q6k_matvec_v14", lr: 384, tpb: 1 },
];

/// The three Q6 picks (the ones H5 is built at).
fn q6_picks() -> impl Iterator<Item = &'static PortPick> {
    PICKS.iter().filter(|p| p.id.starts_with("q6"))
}

impl PortPick {
    fn entry(&self) -> String {
        format!("axk_{}", self.kernel)
    }
    fn committed(&self, ext: &str) -> PathBuf {
        bench_dir().join("kernels").join(format!("{}.{ext}", self.stem))
    }
}

/// Emit `.cu` text from `.axc` source text at a pick, through the textual path of `axc compile --target cuda`.
fn emit_cu(axc_text: &str, p: &PortPick) -> Result<String, String> {
    let holes: BTreeMap<String, i64> = BTreeMap::from([("lr".to_owned(), p.lr), ("tpb".to_owned(), p.tpb)]);
    let src: String = axc_driver::substitute_strategy_holes(axc_text, &holes);
    axc_driver::compile_source_cuda(&src, Some(p.kernel), &axc_codegen_cuda::CudaCodegenOptions::default())
        .map(|a| a.source)
        .map_err(|e| format!("{}: {e}", p.stem))
}

/// The current port, regenerated from `examples/`.
fn regenerate_port(p: &PortPick) -> Result<String, String> {
    let path: PathBuf = repo_root().join("examples").join(p.example);
    emit_cu(&std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?, p)
}

fn h5_candidate_path() -> PathBuf {
    repo_root().join("examples/r5/q6k_matvec_v14_fs.axc")
}

// ── NVRTC and cuobjdump ──────────────────────────────────────────────────────────────────────────────

/// Open NVRTC and insist on version 13.0: the facts are pinned to it (design section 13, risk 2).
fn open_nvrtc(path: &str) -> Result<axc_runtime_cuda::Nvrtc, String> {
    let nv = axc_runtime_cuda::Nvrtc::open(path).map_err(|e| format!("cannot open NVRTC `{path}`: {e}"))?;
    if nv.version() != (13, 0) {
        return Err(format!("`{path}` is NVRTC {}.{}, the static facts are pinned to 13.0", nv.version().0, nv.version().1));
    }
    Ok(nv)
}

/// The runtime's NVRTC options for sm_121: what every cubin of this milestone is built with.
fn build_options() -> Vec<String> {
    axc_runtime_cuda::nvrtc::nvrtc_options(axc_runtime_cuda::CompiledImage::Cubin { arch: (12, 1) }, &axc_runtime_cuda::CudaCompileOptions::default())
}

/// Only the mv slice includes a header. NVRTC has no default include path, so it gets the `include/` directory
/// next to the NVRTC library (the CUDA 13.0 runtime headers that ship with it); a missing header is an error.
fn compile_cubin(nv: &axc_runtime_cuda::Nvrtc, cu: &str) -> Result<Vec<u8>, String> {
    let mut extra: Vec<String> = Vec::new();
    if cu.contains("#include <cuda_fp16.h>") {
        let dir: PathBuf = nv.path().parent().map(|p| p.join("include")).unwrap_or_default();
        if !dir.join("cuda_fp16.h").is_file() {
            return Err(format!("the source includes <cuda_fp16.h> but `{}` does not contain it", dir.display()));
        }
        extra.push(format!("--include-path={}", dir.display()));
    }
    nv.compile_with_extra(cu, axc_runtime_cuda::CompiledImage::Cubin { arch: (12, 1) }, &axc_runtime_cuda::CudaCompileOptions::default(), &extra)
        .map(|(image, _log)| image)
        .map_err(|e| e.to_string())
}

/// The files a build writes.
struct Built {
    cubin: Vec<u8>,
    sass: String,
    res: String,
}

/// Compile `cu`, write `DIR/NAME.{cu,cubin,sass,res}` and return what was produced.
fn build_to(nv: &axc_runtime_cuda::Nvrtc, cu: &str, dir: &Path, name: &str) -> Result<Built, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let cubin: Vec<u8> = compile_cubin(nv, cu).map_err(|e| format!("{name}: {e}"))?;
    let write = |ext: &str, data: &[u8]| std::fs::write(dir.join(format!("{name}.{ext}")), data).map_err(|e| format!("{name}.{ext}: {e}"));
    write("cu", cu.as_bytes())?;
    write("cubin", &cubin)?;
    let cubin_path: PathBuf = dir.join(format!("{name}.cubin"));
    let sass: String = cuobjdump(&["-sass"], &cubin_path)?;
    let res: String = cuobjdump(&["-res-usage"], &cubin_path)?;
    write("sass", sass.as_bytes())?;
    write("res", res.as_bytes())?;
    Ok(Built { cubin, sass, res })
}

/// How two builds of the same source compare.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
enum Identity {
    /// The cubins are byte for byte equal.
    ByteIdentical,
    /// The cubins differ but the normalised SASS (the engine's `sass_hash.py` rule) of every function is equal.
    NormalisedSassIdentical,
    Differs,
}

fn compare_builds(a_cubin: &[u8], a_sass: &str, b_cubin: &[u8], b_sass: &str) -> Result<Identity, FactsError> {
    if a_cubin == b_cubin {
        return Ok(Identity::ByteIdentical);
    }
    let norm = |s: &str| -> Result<Vec<(String, Vec<String>)>, FactsError> {
        Ok(parse_listing(s)?.iter().map(|f| (f.name.clone(), sass_hash_lines(f))).collect())
    };
    Ok(if norm(a_sass)? == norm(b_sass)? { Identity::NormalisedSassIdentical } else { Identity::Differs })
}

/// A listing's functions with their `-res-usage` numbers: `(name, facts)` for every function that has a loop.
fn function_facts(sass: &str, res: &str, name: &str) -> Result<Facts, String> {
    let fs: Vec<Function> = parse_listing(sass).map_err(|e| e.to_string())?;
    let usage: BTreeMap<String, ResUsage> = parse_res_usage(res).map_err(|e| e.to_string())?;
    let f: &Function = select_function(&fs, Some(name)).map_err(|e| e.to_string())?;
    facts(f, usage.get(name)).map_err(|e| format!("{name}: {e}"))
}

// ── The variants (design section 5.4) ────────────────────────────────────────────────────────────────

/// Where a variant's `.cu` text comes from.
#[derive(Clone, Debug)]
enum Source {
    /// A copied spike file (a reference, not a variant of this milestone).
    Spike(&'static str),
    /// The Wide transform of another variant's `.cu` (a port's committed `.cu` for `port_wide_*`).
    Wide(String),
    /// A hand edit: the committed `r5/variants/NAME.cu`, with its `NAME.diff` against `diff_base`.
    Hand { diff_base: &'static str },
    /// Emitted from the H5 candidate at a pick.
    H5,
}

#[derive(Clone, Debug)]
struct Variant {
    name: String,
    /// What it is compared with.
    base: String,
    /// The single construct it changes.
    change: &'static str,
    /// The port pick whose meta (entry, workgroup size) it runs under.
    pick: &'static PortPick,
    /// The function in the cubin.
    entry: String,
    source: Source,
}

const SPIKE_Q4VAR: &str = ".pipeline/benchmarks/cuda/r5/spike/experiments_r5/q4var";

fn pick(id: &str) -> &'static PortPick {
    PICKS.iter().find(|p| p.id == id).unwrap_or(&PICKS[1])
}

/// Every variant and reference of the milestone. The h5 entries exist only when the candidate file does.
fn variants() -> Vec<Variant> {
    let q4_256: &'static PortPick = pick("q4_lr256");
    let mut v: Vec<Variant> = Vec::new();
    let mut add = |name: String, base: String, change: &'static str, pick: &'static PortPick, entry: String, source: Source| {
        v.push(Variant { name, base, change, pick, entry, source })
    };
    // References, copied from the spike (S0.1): the committed port and the two a4/mvt endpoints of the bisection.
    add("a0".into(), "port_q4_lr256".into(), "reference: the spike's hand-edited copy of the committed lr256 port", q4_256, q4_256.entry(), Source::Spike("a0.cu"));
    add("a4".into(), "a0".into(), "reference: a0 without launch bounds, guards and with `y` restrict (the spike's a4_all)", q4_256, q4_256.entry(), Source::Spike("a4_all.cu"));
    add("mvt".into(), "mv_q4_v32_lr256".into(), "reference: mv.cu's q4_v32<256,1,XF> body behind the axc kernel ABI (the spike's mvt)", q4_256, "mvt_q4_v32_256".into(), Source::Spike("mvt_q4_256.cu"));
    for p in &PICKS {
        add(format!("port_wide_{}", p.id), format!("port_{}", p.id), "the Wide shift lowering (text transform)", p, p.entry(), Source::Wide(format!("port:{}", p.id)));
    }
    add("a4_wide".into(), "a4".into(), "the Wide shift lowering (text transform)", q4_256, q4_256.entry(), Source::Wide("variant:a4".into()));
    add(
        "mvt_guarded".into(),
        "mvt".into(),
        "every non-constant shift amount in q4_lane's scale decode is guarded (x >> e becomes (e) < W ? x >> e : 0)",
        q4_256,
        "mvt_q4_v32_256".into(),
        Source::Hand { diff_base: "mvt" },
    );
    add(
        "a4_rowptr".into(),
        "a4".into(),
        "the weight-row base is computed once into a 64-bit const unsigned* __restrict__ local before the block loop",
        q4_256,
        q4_256.entry(),
        Source::Hand { diff_base: "a4" },
    );
    for id in ["q4_lr160", "q4_lr256"] {
        let p: &'static PortPick = pick(id);
        add(
            format!("h2_{id}"),
            format!("port_{id}"),
            "guard 1 (m == 0) moved below the tid, wl, team and wi reads (report only)",
            p,
            p.entry(),
            Source::Hand { diff_base: "port" },
        );
    }
    if h5_candidate_path().is_file() {
        for p in q6_picks() {
            add(format!("h5_{}", p.id), format!("port_{}", p.id), "H5: the Q6 realignment select ladder and shift sign extension", p, p.entry(), Source::H5);
            add(format!("h5_wide_{}", p.id), format!("h5_{}", p.id), "the Wide shift lowering (text transform)", p, p.entry(), Source::Wide(format!("variant:h5_{}", p.id)));
        }
    }
    v
}

/// The text of a variant's `.cu`.
fn variant_cu(v: &Variant) -> Result<String, String> {
    let read = |p: PathBuf| std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()));
    match &v.source {
        Source::Spike(file) => read(repo_root().join(SPIKE_Q4VAR).join(file)),
        Source::Hand { .. } => read(variants_dir().join(format!("{}.cu", v.name))),
        Source::H5 => emit_cu(&read(h5_candidate_path())?, v.pick),
        Source::Wide(base) => {
            let text: String = match base.split_once(':') {
                Some(("port", id)) => read(pick(id).committed("cu"))?,
                Some(("variant", name)) => {
                    let b: Variant = variants().into_iter().find(|b| b.name == name).ok_or_else(|| format!("no variant `{name}`"))?;
                    variant_cu(&b)?
                }
                _ => return Err(format!("bad Wide base `{base}`")),
            };
            wide_transform(&text).map_err(|e| format!("{}: {e}", v.name))
        }
    }
}

/// The committed cubin a variant is compared with (AT-3130's non-vacuity check), where it has one.
#[cfg(test)]
fn base_cubin_path(v: &Variant) -> Option<PathBuf> {
    match &v.source {
        Source::Wide(base) => match base.split_once(':') {
            Some(("port", id)) => Some(pick(id).committed("cubin")),
            Some(("variant", name)) => Some(variants_dir().join(format!("{name}.cubin"))),
            _ => None,
        },
        _ => None,
    }
}

/// Changed lines (additions plus deletions) of a unified diff.
fn diff_changed_lines(diff: &str) -> usize {
    diff.lines().filter(|l| (l.starts_with('+') && !l.starts_with("+++")) || (l.starts_with('-') && !l.starts_with("---"))).count()
}

// ── The report (stages S0 to S3) ─────────────────────────────────────────────────────────────────────

fn facts_json(f: &Facts) -> Value {
    serde_json::to_value(f).unwrap_or(Value::Null)
}

/// Names of the report's reference listings that are not built here.
const E5_FILES: [(&str, &str); 4] = [
    ("e5_q4_v32_lr256", "_Z6q4_v32ILi256ELi1E2XFEvPKjPKvPfii"),
    ("e5_q4_v32_lr160", "_Z6q4_v32ILi160ELi1E2XFEvPKjPKvPfii"),
    ("e5_q6_v14_lr256", "_Z6q6_v14ILi256ELi1E2XFEvPKjPKvPfii"),
    ("e5_q6_v14_lr384", "_Z6q6_v14ILi384ELi1E2XFEvPKjPKvPfii"),
];

fn git_head() -> String {
    run_with_stdin("git", &["-C", &repo_root().to_string_lossy(), "rev-parse", "HEAD"], &[]).map(|s| s.trim().to_owned()).unwrap_or_else(|e| format!("unavailable: {e}"))
}

/// The one-line summary of a function's facts for the table.
fn table_row(name: &str, f: &Facts) -> String {
    let c = |r: &RegionFacts, k: &str| r.by_root.get(k).copied().unwrap_or(0);
    format!(
        "| {name} | {} | {} | {} | {}/{}/{} | {} | {} | {} | {} | {}/{} | {} |",
        f.total,
        f.loop_.n,
        f.regs.map_or("-".to_owned(), |r| r.to_string()),
        f.ldg.w128,
        f.ldg.w64,
        f.ldg.w32,
        f.ldl_stl,
        c(&f.loop_, "SEL"),
        c(&f.loop_, "ISETP"),
        c(&f.loop_, "LDC"),
        f.first_ldg_in_loop.map_or("-".to_owned(), |i| i.to_string()),
        f.last_ldg_in_loop.map_or("-".to_owned(), |i| i.to_string()),
        if f.s2r_before_first_exit { "yes" } else { "no" },
    )
}

const TABLE_HEADER: &str = "| name | total | loop | regs | LDG 128/64/32 | LDL+STL | loop SEL | loop ISETP | loop LDC | loop LDG first/last | S2R before EXIT |\n|---|---|---|---|---|---|---|---|---|---|---|";

/// Write the partial report of a failed reproduction stage next to (not over) `R5-STATIC.json`.
fn write_s0_failure(dir: &Path, doc: &serde_json::Map<String, Value>) -> Result<PathBuf, String> {
    let path: PathBuf = dir.join("R5-STATIC-S0-FAILED.json");
    let text: String = serde_json::to_string_pretty(&Value::Object(doc.clone())).map_err(|e| e.to_string())?;
    std::fs::write(&path, format!("{text}\n")).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// S0.2 to S3: rebuild everything, write the variants, `R5-STATIC.json` and `R5-STATIC.md`.
fn cmd_report(nvrtc_path: &str) -> Result<(), String> {
    let nv = open_nvrtc(nvrtc_path)?;
    let vdir: PathBuf = variants_dir();
    std::fs::create_dir_all(&vdir).map_err(|e| e.to_string())?;
    let mut rows: Vec<(String, Facts)> = Vec::new();
    let mut doc: serde_json::Map<String, Value> = serde_json::Map::new();

    // S0.2 / S0.3 / S0.4: the five committed kernels.
    let mut s0: Vec<Value> = Vec::new();
    for p in &PICKS {
        let committed_cu: String = std::fs::read_to_string(p.committed("cu")).map_err(|e| format!("{}: {e}", p.stem))?;
        let regenerated: bool = regenerate_port(p)? == committed_cu;
        let scratch: PathBuf = std::env::temp_dir().join(format!("r5_static_{}_{}", std::process::id(), p.stem));
        let built: Built = build_to(&nv, &committed_cu, &scratch, p.stem)?;
        let committed_cubin: Vec<u8> = std::fs::read(p.committed("cubin")).map_err(|e| e.to_string())?;
        let committed_sass: String = std::fs::read_to_string(p.committed("sass")).map_err(|e| e.to_string())?;
        let identity: Identity = compare_builds(&built.cubin, &built.sass, &committed_cubin, &committed_sass).map_err(|e| e.to_string())?;
        let disasm: String = cuobjdump(&["-sass"], &p.committed("cubin"))?;
        let disasm_equal: bool = parse_listing(&disasm).map_err(|e| e.to_string())? == parse_listing(&committed_sass).map_err(|e| e.to_string())?;
        let _ = std::fs::remove_dir_all(&scratch);
        s0.push(json!({"pick": p.id, "stem": p.stem, "regenerated_cu_identical": regenerated, "rebuilt_cubin": identity, "local_disassembly_equals_committed_sass": disasm_equal}));
        if !regenerated || identity == Identity::Differs {
            // Exit B of the design: the static basis differs from what was timed.
            // The failing evidence is kept: R5-STATIC.json (the committed good report) is not overwritten.
            doc.insert("s0".into(), Value::Array(s0));
            let partial: PathBuf = write_s0_failure(&bench_dir(), &doc)?;
            return Err(format!("S0 failed at {} (partial results in {}): regenerated .cu identical = {regenerated}, rebuilt cubin = {identity:?}; stop (design section 9, exit B)", p.stem, partial.display()));
        }
        let f: Facts = function_facts(&committed_sass, &cuobjdump(&["-res-usage"], &p.committed("cubin"))?, &p.entry())?;
        rows.push((format!("port_{}", p.id), f));
    }
    doc.insert("s0".into(), Value::Array(s0));

    // S0.5: the copied spike sources.
    let spike: PathBuf = repo_root().join(".pipeline/benchmarks/cuda/r5/spike/experiments_r5");
    let mut s05: Vec<Value> = Vec::new();
    for sub in ["q4var", "gen"] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(spike.join(sub)).map_err(|e| e.to_string())?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "cu")).collect();
        files.sort();
        for cu_path in files {
            let stem: String = cu_path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            let cubin_path: PathBuf = cu_path.with_extension("cubin");
            if !cubin_path.is_file() {
                s05.push(json!({"file": format!("{sub}/{stem}.cu"), "result": "no copied cubin"}));
                continue;
            }
            let cu: String = std::fs::read_to_string(&cu_path).map_err(|e| e.to_string())?;
            let scratch: PathBuf = std::env::temp_dir().join(format!("r5_static_{}_s05_{stem}", std::process::id()));
            let result: Value = match build_to(&nv, &cu, &scratch, &stem) {
                Ok(b) => {
                    let old_sass: String = cuobjdump(&["-sass"], &cubin_path)?;
                    json!(compare_builds(&b.cubin, &b.sass, &std::fs::read(&cubin_path).map_err(|e| e.to_string())?, &old_sass).map_err(|e| e.to_string())?)
                }
                Err(e) => json!(format!("does not build: {e}")),
            };
            let _ = std::fs::remove_dir_all(&scratch);
            s05.push(json!({"file": format!("{sub}/{stem}.cu"), "result": result}));
        }
    }
    s05.push(json!({"file": "xb.cu", "result": "skipped: a host program, not a kernel source"}));
    doc.insert("s0_5".into(), Value::Array(s05));

    // The variants.
    let mut vjson: Vec<Value> = Vec::new();
    let all: Vec<Variant> = variants();
    for v in &all {
        let cu: String = variant_cu(v)?;
        let built: Built = build_to(&nv, &cu, &vdir, &v.name)?;
        let f: Facts = function_facts(&built.sass, &built.res, &v.entry)?;
        let (kind, diff_lines): (&str, Value) = match &v.source {
            Source::Spike(_) => ("reference", Value::Null),
            Source::Wide(_) => ("mechanical", Value::Null),
            Source::H5 => ("emitted", Value::Null),
            Source::Hand { diff_base } => {
                let diff: String = std::fs::read_to_string(vdir.join(format!("{}.diff", v.name))).map_err(|e| format!("{}.diff: {e}", v.name))?;
                let _ = diff_base;
                ("hand", json!(diff_changed_lines(&diff)))
            }
        };
        vjson.push(json!({
            "name": v.name, "kind": kind, "base": v.base, "change": v.change, "pick": v.pick.id, "entry": v.entry,
            "built": true, "diff_changed_lines": diff_lines, "facts": facts_json(&f),
        }));
        rows.push((v.name.clone(), f));
    }
    if !h5_candidate_path().is_file() {
        vjson.push(json!({"name": "h5", "built": false, "reason": "examples/r5/q6k_matvec_v14_fs.axc does not exist (R5.4 not delivered)"}));
    }

    // The mv slice (S1).
    let mv_text: String = std::fs::read_to_string(r5_dir().join("mv.cu")).map_err(|e| format!("mv.cu: {e}"))?;
    let mv_sha: String = sha256_hex(mv_text.as_bytes())?;
    let slice: String = mv_slice(&mv_text, &mv_sha).map_err(|e| e.to_string())?;
    let mv_built: Built = build_to(&nv, &slice, &vdir, "mv_slice")?;
    let mv_functions: Vec<String> = parse_listing(&mv_built.sass).map_err(|e| e.to_string())?.into_iter().map(|f| f.name).collect();
    for (inst, sym, label) in MV_INSTANTIATIONS {
        if !mv_functions.iter().any(|n| n == sym) {
            return Err(format!("the mv slice has no symbol `{sym}` for {inst}"));
        }
        rows.push((label.to_owned(), function_facts(&mv_built.sass, &mv_built.res, sym)?));
    }

    // The E5 disassembly of the timed nvcc build (unverified provenance).
    let e5: PathBuf = repo_root().join(".pipeline/benchmarks/cuda/r5/spike/e5");
    for (label, sym) in E5_FILES {
        let raw: String = std::fs::read_to_string(e5.join(format!("{sym}.raw"))).map_err(|e| format!("{label}: {e}"))?;
        let fs: Vec<Function> = parse_listing(&raw).map_err(|e| e.to_string())?;
        let f: &Function = select_function(&fs, Some(sym)).map_err(|e| e.to_string())?;
        rows.push((format!("{label} (unverified)"), facts(f, None).map_err(|e| format!("{label}: {e}"))?));
    }

    // H2 (report only): against the port at the same pick.
    let mut h2: Vec<Value> = Vec::new();
    for id in ["q4_lr160", "q4_lr256"] {
        let p: &PortPick = pick(id);
        let port_sass: String = std::fs::read_to_string(p.committed("sass")).map_err(|e| e.to_string())?;
        let port_fs = parse_listing(&port_sass).map_err(|e| e.to_string())?;
        let port_f = select_function(&port_fs, Some(&p.entry())).map_err(|e| e.to_string())?;
        let port_facts = facts(port_f, None).map_err(|e| e.to_string())?;
        let h2_sass: String = std::fs::read_to_string(vdir.join(format!("h2_{id}.sass"))).map_err(|e| e.to_string())?;
        let h2_fs = parse_listing(&h2_sass).map_err(|e| e.to_string())?;
        let h2_f = select_function(&h2_fs, Some(&p.entry())).map_err(|e| e.to_string())?;
        let h2_facts = facts(h2_f, None).map_err(|e| e.to_string())?;
        let (pr, hr) = (regions_of(port_f, &port_facts), regions_of(h2_f, &h2_facts));
        let (pseq, hseq) = ([0, 1, 2].map(|i| normalised_sequence(&pr[i])), [0, 1, 2].map(|i| normalised_sequence(&hr[i])));
        let port_regs = rows.iter().find(|(n, _)| *n == format!("port_{id}")).and_then(|(_, f)| f.regs);
        let h2_regs = rows.iter().find(|(n, _)| *n == format!("h2_{id}")).and_then(|(_, f)| f.regs);
        h2.push(json!({
            "pick": id,
            "s2r_before_first_exit": {"port": port_facts.s2r_before_first_exit, "h2": h2_facts.s2r_before_first_exit},
            "registers": {"port": port_regs, "h2": h2_regs},
            "loop_normalised_sequence_equal": pseq[1] == hseq[1],
            "prologue_lcs_diff_spans": lcs_diff(&pseq[0], &hseq[0]).len(),
            "totals": {"port": port_facts.total, "h2": h2_facts.total},
        }));
    }
    doc.insert("h2".into(), Value::Array(h2));

    // Hashes of every file in variants/ (AT-3130 checks them), and the tool versions.
    let mut files: BTreeMap<String, String> = BTreeMap::new();
    let mut names: Vec<PathBuf> = std::fs::read_dir(&vdir).map_err(|e| e.to_string())?.filter_map(|e| e.ok()).map(|e| e.path()).collect();
    names.sort();
    for p in names {
        if p.is_file() {
            files.insert(p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), sha256_file(&p)?);
        }
    }
    let mut kernels: BTreeMap<String, String> = BTreeMap::new();
    for p in &PICKS {
        for ext in ["cu", "cubin", "sass"] {
            kernels.insert(format!("{}.{ext}", p.stem), sha256_file(&p.committed(ext))?);
        }
    }
    doc.insert("tools".into(), json!({
        "nvrtc": format!("{}.{}", nv.version().0, nv.version().1),
        "nvrtc_path": nv.path().to_string_lossy(),
        "nvrtc_sha256": sha256_file(nv.path())?,
        "nvrtc_options": build_options(),
        "cuobjdump": cuobjdump_version(),
        "sha256sum": first_line_of("sha256sum", &["--version"]),
        "generated_on_top_of": git_head(),
        "mv_cu_sha256": mv_sha,
    }));
    doc.insert("variants".into(), Value::Array(vjson));
    doc.insert("files".into(), json!(files));
    doc.insert("committed_kernels".into(), json!(kernels));
    doc.insert("facts".into(), json!(rows.iter().map(|(n, f)| (n.clone(), facts_json(f))).collect::<BTreeMap<_, _>>()));
    doc.insert("note".into(), json!("Static facts only. Nothing in this file is a statement about speed (design section 6)."));

    let json_text: String = serde_json::to_string_pretty(&Value::Object(doc.clone())).map_err(|e| e.to_string())?;
    std::fs::write(bench_dir().join("R5-STATIC.json"), format!("{json_text}\n")).map_err(|e| e.to_string())?;
    let md: String = report_markdown(&Value::Object(doc), &rows);
    std::fs::write(bench_dir().join("R5-STATIC.md"), md).map_err(|e| e.to_string())?;
    println!("R5-STATIC summary\n{TABLE_HEADER}");
    for (n, f) in &rows {
        println!("{}", table_row(n, f));
    }
    Ok(())
}

/// A JSON scalar as plain table text (strings without their quotes).
fn cell(v: &Value) -> String {
    v.as_str().map(str::to_owned).unwrap_or_else(|| v.to_string())
}

fn report_markdown(doc: &Value, rows: &[(String, Facts)]) -> String {
    let mut md = String::new();
    md.push_str("# R5-STATIC: static facts of the small-matrix matvec kernels\n\n");
    md.push_str("Generated by `cargo run -p axc-runtime-cuda --example r5_static -- report`. **These are static facts of listings. ");
    md.push_str("None of them is a statement about speed** (design `.pipeline/milestones/R5-small-matvec.md`, section 6): ");
    md.push_str("a variant whose facts look worse is still handed over, and one whose facts look better is not thereby faster.\n\n");
    md.push_str(&format!("Toolchain: {}\n\n", serde_json::to_string(&doc["tools"]).unwrap_or_default()));
    md.push_str("## S0: reproduction of the five committed kernels\n\n| pick | regenerated `.cu` identical | rebuilt cubin | local disassembly equals the committed `.sass` |\n|---|---|---|---|\n");
    if let Some(a) = doc["s0"].as_array() {
        for r in a {
            md.push_str(&format!("| {} | {} | {} | {} |\n", cell(&r["pick"]), cell(&r["regenerated_cu_identical"]), cell(&r["rebuilt_cubin"]), cell(&r["local_disassembly_equals_committed_sass"])));
        }
    }
    md.push_str("\n## S0.5: the copied spike sources against their copied cubins\n\n| file | result |\n|---|---|\n");
    if let Some(a) = doc["s0_5"].as_array() {
        for r in a {
            md.push_str(&format!("| {} | {} |\n", cell(&r["file"]), cell(&r["result"])));
        }
    }
    md.push_str("\n## S1/S2: facts per function\n\nColumns: non-NOP instructions; loop instructions (the predicated back edge of largest span); registers; LDG widths 128/64/32-bit (whole function); LDL+STL; loop `SEL`, `ISETP`, `LDC` counts; loop-relative index of the first and the last `LDG`; whether an `S2R` precedes the first `EXIT`.\n\n");
    md.push_str(TABLE_HEADER);
    md.push('\n');
    for (n, f) in rows {
        md.push_str(&table_row(n, f));
        md.push('\n');
    }
    md.push_str("\n## Variants\n\n| name | kind | base | the single change | changed lines (hand edits) |\n|---|---|---|---|---|\n");
    if let Some(a) = doc["variants"].as_array() {
        for r in a {
            if r["built"] == true {
                md.push_str(&format!("| {} | {} | {} | {} | {} |\n", r["name"].as_str().unwrap_or(""), r["kind"].as_str().unwrap_or(""), r["base"].as_str().unwrap_or(""), r["change"].as_str().unwrap_or(""), r["diff_changed_lines"]));
            } else {
                md.push_str(&format!("| {} | not built | | {} | |\n", r["name"].as_str().unwrap_or(""), r["reason"].as_str().unwrap_or("")));
            }
        }
    }
    md.push_str("\n## H2 (report only): guard 1 moved below the thread-id reads\n\n```json\n");
    md.push_str(&serde_json::to_string_pretty(&doc["h2"]).unwrap_or_default());
    md.push_str("\n```\n\n");
    md.push_str("## Notes\n\n- The `e5_*` rows are the disassembly of the timed nvcc-built `mv_sm121` as the spike recorded it; its provenance (nvcc version, build line) could not be established offline, so they are **unverified** and never a gate.\n");
    md.push_str("- The `mv_*` rows are NVRTC 13.0.88 builds of the copied `mv.cu` slice (design section 5.1), not the timed nvcc binary.\n");
    md.push_str("- The committed sm_121 cubins are tied to their `.cu` files only through AT-3130's rebuild check; AT-3129 compiles the `.cu` for the GPU it runs on.\n");
    md
}

// ── Command line ─────────────────────────────────────────────────────────────────────────────────────

const USAGE: &str = "usage:
  r5_static build  --nvrtc LIB (--cu FILE | --mv-slice MV.cu) [--wide] --out-dir DIR --name NAME
  r5_static facts  LISTING.sass [--function NAME] [--res FILE.res]
  r5_static report --nvrtc LIB";

fn cmd_build(args: &[String]) -> Result<(), String> {
    let (mut nvrtc, mut cu, mut mv, mut wide, mut out_dir, mut name) = (None, None, None, false, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--nvrtc" => nvrtc = Some(val()?),
            "--cu" => cu = Some(PathBuf::from(val()?)),
            "--mv-slice" => mv = Some(PathBuf::from(val()?)),
            "--wide" => wide = true,
            "--out-dir" => out_dir = Some(PathBuf::from(val()?)),
            "--name" => name = Some(val()?),
            other => return Err(format!("unknown option `{other}`\n{USAGE}")),
        }
    }
    let nv = open_nvrtc(&nvrtc.ok_or(format!("--nvrtc is required\n{USAGE}"))?)?;
    let mut text: String = match (cu, mv) {
        (Some(p), None) => std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?,
        (None, Some(p)) => {
            let mv_text: String = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            mv_slice(&mv_text, &sha256_hex(mv_text.as_bytes())?).map_err(|e| e.to_string())?
        }
        _ => return Err(format!("give exactly one of --cu and --mv-slice\n{USAGE}")),
    };
    if wide {
        text = wide_transform(&text).map_err(|e| e.to_string())?;
    }
    let (dir, name) = (out_dir.ok_or(format!("--out-dir is required\n{USAGE}"))?, name.ok_or(format!("--name is required\n{USAGE}"))?);
    let b: Built = build_to(&nv, &text, &dir, &name)?;
    println!(
        "{}.cu sha256 {}\n{}.cubin sha256 {}\nsha256sum: {}\ncuobjdump: {}\nnvrtc: {}.{}",
        name,
        sha256_hex(text.as_bytes())?,
        name,
        sha256_hex(&b.cubin)?,
        first_line_of("sha256sum", &["--version"]),
        cuobjdump_version(),
        nv.version().0,
        nv.version().1
    );
    Ok(())
}

fn cmd_facts(args: &[String]) -> Result<(), String> {
    let (mut listing, mut function, mut res) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--function" => function = Some(val()?),
            "--res" => res = Some(PathBuf::from(val()?)),
            other if !other.starts_with("--") && listing.is_none() => listing = Some(PathBuf::from(other)),
            other => return Err(format!("unknown option `{other}`\n{USAGE}")),
        }
    }
    let listing: PathBuf = listing.ok_or(format!("a listing is required\n{USAGE}"))?;
    let text: String = std::fs::read_to_string(&listing).map_err(|e| format!("{}: {e}", listing.display()))?;
    let fs: Vec<Function> = parse_listing(&text).map_err(|e| e.to_string())?;
    let f: &Function = select_function(&fs, function.as_deref()).map_err(|e| e.to_string())?;
    let usage: Option<ResUsage> = match res {
        Some(p) => parse_res_usage(&std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?).map_err(|e| e.to_string())?.get(&f.name).copied(),
        None => None,
    };
    let fa: Facts = facts(f, usage.as_ref()).map_err(|e| e.to_string())?;
    println!("{}", serde_json::to_string_pretty(&facts_json(&fa)).map_err(|e| e.to_string())?);
    Ok(())
}

fn main() -> std::process::ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let result: Result<(), String> = match argv.first().map(String::as_str) {
        Some("build") => cmd_build(&argv[1..]),
        Some("facts") => cmd_facts(&argv[1..]),
        Some("report") => match argv.get(1).map(String::as_str) {
            Some("--nvrtc") => match argv.get(2) {
                Some(lib) => cmd_report(lib),
                None => Err(format!("--nvrtc needs a value\n{USAGE}")),
            },
            _ => Err(format!("report needs --nvrtc LIB\n{USAGE}")),
        },
        _ => Err(USAGE.to_owned()),
    };
    match result {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("r5_static: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

// ── Tests ────────────────────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── Gates (design section 8) ─────────────────────────────────────────────────────────────────────

    /// `None` (the test returns early) when `AXC_ENABLE_R5_STATIC_TESTS` is unset. Any value but `1` fails.
    /// With `1`, `AXC_R5_NVRTC_LIB` must name NVRTC 13.0, or the test fails (a skipped run must not look green).
    fn static_gate(test: &str) -> Option<axc_runtime_cuda::Nvrtc> {
        match std::env::var("AXC_ENABLE_R5_STATIC_TESTS") {
            Err(_) => {
                eprintln!("{test}: AXC_ENABLE_R5_STATIC_TESTS not set; skipping");
                return None;
            }
            Ok(v) if v == "1" => {}
            Ok(v) => panic!("AXC_ENABLE_R5_STATIC_TESTS is set to `{v}`; set to 1 or unset"),
        }
        let lib: String = std::env::var("AXC_R5_NVRTC_LIB")
            .unwrap_or_else(|_| panic!("AXC_ENABLE_R5_STATIC_TESTS=1 but AXC_R5_NVRTC_LIB is unset (it must name NVRTC 13.0)"));
        Some(open_nvrtc(&lib).unwrap_or_else(|e| panic!("AXC_ENABLE_R5_STATIC_TESTS=1: {e}")))
    }

    /// The CUDA gate every CUDA test of the workspace uses.
    fn cuda_gate(test: &str) -> bool {
        match std::env::var("AXC_ENABLE_CUDA_TESTS") {
            Err(_) => {
                eprintln!("{test}: AXC_ENABLE_CUDA_TESTS not set; skipping");
                false
            }
            Ok(v) if v == "1" => true,
            Ok(v) => panic!("AXC_ENABLE_CUDA_TESTS is set to `{v}`; set to 1 or unset"),
        }
    }

    // ── AT-3124: facts on synthetic listings ─────────────────────────────────────────────────────────

    /// A listing of one function, 16 bytes per instruction. `text` is `[@guard ]MNEMONIC operands`.
    fn listing<S: AsRef<str>>(name: &str, insts: &[S]) -> String {
        let mut s = format!("\tcode for sm_121\n\t\tFunction : {name}\n\t.headerflags\t@\"EF_CUDA_SM121\"\n");
        for (i, t) in insts.iter().enumerate() {
            s.push_str(&format!("        /*{:04x}*/ {:<44} ;  /* 0x0000df00ff017b82 */\n", i * 16, t.as_ref()));
            s.push_str("                                                                                     /* 0x000fe20000000800 */\n");
        }
        s.push_str("\t\t..........\n\n\n");
        s
    }

    fn facts_of<S: AsRef<str>>(insts: &[S]) -> Result<Facts, FactsError> {
        let fs = parse_listing(&listing("k", insts)).expect("fixture parses");
        facts(&fs[0], None)
    }

    #[test]
    fn at_3124_no_backward_branch_is_an_error() {
        let e = facts_of(&["S2R R0, SR_TID.X", "BRA 0x40", "FADD R1, R1, R2", "EXIT"]).unwrap_err();
        assert_eq!(e, FactsError::NoPredicatedBackEdge);
        assert_eq!(e.to_string(), "no predicated back edge: the loop rule does not apply to this listing");
    }

    // A rotated loop whose only back edge is an unconditional `BRA` (W-r2-5): the tool does not guess.
    #[test]
    fn at_3124_rotated_loop_with_only_an_unconditional_back_edge_is_the_documented_error() {
        let e = facts_of(&["S2R R0, SR_TID.X", "FADD R1, R1, R2", "BRA 0x10", "EXIT"]).unwrap_err();
        assert_eq!(e, FactsError::NoPredicatedBackEdge);
        assert!(e.to_string().starts_with("no predicated back edge"));
    }

    #[test]
    fn at_3124_the_largest_predicated_span_is_the_loop() {
        let f = facts_of(&[
            "S2R R0, SR_TID.X",                  // 0x00
            "LDC R5, c[0x0][0x360]",             // 0x10 outer start
            "FADD R1, R1, R2",                   // 0x20
            "FADD R1, R1, R3",                   // 0x30 inner start
            "LDG.E.128 R8, desc[UR4][R2.64]",    // 0x40
            "@P1 BRA 0x30",                      // 0x50 inner back edge, span 0x20
            "FMUL R1, R1, R2",                   // 0x60
            "@!P0 BRA 0x10",                     // 0x70 outer back edge, span 0x60
            "STG.E desc[UR4][R2.64], R1",        // 0x80
            "EXIT",                              // 0x90
        ])
        .unwrap();
        assert_eq!((f.loop_target, f.loop_branch), (0x10, 0x70));
        assert_eq!((f.total, f.prologue.n, f.loop_.n, f.rest.n), (10, 1, 7, 2));
        assert_eq!(f.loop_.by_root["BRA"], 2);
        assert_eq!(f.ldc_in_loop, vec![0], "the LDC is the first instruction of the loop");
        assert_eq!((f.first_ldg_in_loop, f.last_ldg_in_loop), (Some(3), Some(3)));
    }

    #[test]
    fn at_3124_an_unpredicated_back_edge_next_to_a_predicated_one_is_ignored() {
        let f = facts_of(&[
            "S2R R0, SR_TID.X", // 0x00
            "FADD R1, R1, R2",  // 0x10
            "FADD R1, R1, R3",  // 0x20
            "FADD R1, R1, R4",  // 0x30
            "@P0 BRA 0x30",     // 0x40 predicated, span 0x10
            "FADD R1, R1, R5",  // 0x50
            "BRA 0x10",         // 0x60 unpredicated, span 0x50: larger, and ignored
            "EXIT",             // 0x70
        ])
        .unwrap();
        assert_eq!((f.loop_target, f.loop_branch), (0x30, 0x40));
        // A uniform-predicate branch (`BRA.U !UP0, target`) is predicated by its operand.
        let f = facts_of(&["S2R R0, SR_TID.X", "FADD R1, R1, R2", "BRA.U !UP0, 0x10", "EXIT"]).unwrap();
        assert_eq!((f.loop_target, f.loop_branch), (0x10, 0x20));
        // A guard on a uniform predicate too.
        let f = facts_of(&["S2R R0, SR_TID.X", "FADD R1, R1, R2", "@UP1 BRA 0x10", "EXIT"]).unwrap();
        assert_eq!((f.loop_target, f.loop_branch), (0x10, 0x20));
    }

    /// `prefix`, then a loop around `body` (its back edge targets the first body instruction), then `suffix`.
    fn looped(prefix: &[&str], body: &[&str], suffix: &[&str]) -> Vec<String> {
        let mut v: Vec<String> = prefix.iter().map(|s| (*s).to_owned()).collect();
        v.extend(body.iter().map(|s| (*s).to_owned()));
        v.push(format!("@P0 BRA {:#x}", 16 * prefix.len()));
        v.extend(suffix.iter().map(|s| (*s).to_owned()));
        v
    }

    #[test]
    fn at_3124_the_ldg_width_histogram() {
        let f = facts_of(&looped(
            &["S2R R0, SR_TID.X"],
            &[
                "LDG.E.128 R4, desc[UR4][R2.64]",
                "@P0 LDG.E.128.CONSTANT R8, desc[UR4][R2.64+0x10]",
                "LDG.E.64 R10, desc[UR4][R2.64]",
                "@!P1 LDG.E.64 R12, desc[UR4][R2.64]",
                "LDG.E R14, desc[UR4][R2.64]",
                "LDG.E.U8 R15, desc[UR4][R2.64]",
                "LDGSTS.E [R1], desc[UR4][R2.64]", // not an LDG
            ],
            &["LDG.E.128 R16, desc[UR4][R2.64]", "EXIT"],
        ))
        .unwrap();
        assert_eq!(f.ldg, LdgHist { w128: 3, w64: 2, w32: 2 });
        assert_eq!(f.ldg_loop, LdgHist { w128: 2, w64: 2, w32: 2 });
        assert_eq!(f.loop_.mem["LDG.E.128.CONSTANT"], 1);
        assert_eq!(f.loop_.mem["LDGSTS.E"], 1, "memory operations are counted by full mnemonic");
        assert_eq!((f.first_ldg_in_loop, f.last_ldg_in_loop), (Some(0), Some(5)));
    }

    #[test]
    fn at_3124_ldl_and_stl_are_counted() {
        let f = facts_of(&looped(&["S2R R0, SR_TID.X", "STL [R1], R2"], &["LDL.LU R3, [R1]", "LDL R4, [R1+0x4]"], &["EXIT"])).unwrap();
        assert_eq!(f.ldl_stl, 3);
        let f = facts_of(&looped(&["S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["EXIT"])).unwrap();
        assert_eq!(f.ldl_stl, 0);
    }

    #[test]
    fn at_3124_s2r_before_exit_and_exit_before_s2r() {
        let a = facts_of(&looped(&["S2R R0, SR_TID.X", "@P0 EXIT"], &["FADD R1, R1, R2"], &["EXIT"])).unwrap();
        assert!(a.s2r_before_first_exit);
        let b = facts_of(&looped(&["LDC R1, c[0x0][0x37c]", "@P0 EXIT", "S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["EXIT"])).unwrap();
        assert!(!b.s2r_before_first_exit);
        // S2UR is not S2R.
        let c = facts_of(&looped(&["S2UR UR4, SR_CTAID.X", "@P0 EXIT", "S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["EXIT"])).unwrap();
        assert!(!c.s2r_before_first_exit);
    }

    #[test]
    fn at_3124_s2r_cga_after_a_barrier() {
        let yes = facts_of(&looped(&["S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["BAR.SYNC.DEFER_BLOCKING 0x0", "S2R R2, SR_CgaCtaId", "EXIT"])).unwrap();
        assert!(yes.s2r_cga_after_bar);
        let no = facts_of(&looped(&["S2R R2, SR_CgaCtaId", "S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["BAR.SYNC.DEFER_BLOCKING 0x0", "EXIT"])).unwrap();
        assert!(!no.s2r_cga_after_bar);
    }

    #[test]
    fn at_3124_nops_are_not_counted() {
        let f = facts_of(&looped(&["S2R R0, SR_TID.X", "NOP"], &["FADD R1, R1, R2", "NOP"], &["EXIT", "NOP"])).unwrap();
        assert_eq!(f.total, 4);
    }

    #[test]
    fn at_3124_res_usage_parsing() {
        let text = "\nResource usage:\n Common:\n  GLOBAL:0\n Function k2:\n  REG:48 STACK:16 SHARED:1152 LOCAL:8 CONSTANT[0]:928 TEXTURE:0 SURFACE:0 SAMPLER:0\n Function k1:\n  REG:40 STACK:0 SHARED:128 LOCAL:0 CONSTANT[0]:920 TEXTURE:0 SURFACE:0 SAMPLER:0\n";
        let r = parse_res_usage(text).unwrap();
        assert_eq!(r["k1"], ResUsage { reg: 40, stack: 0, shared: 128, local: 0 });
        assert_eq!(r["k2"], ResUsage { reg: 48, stack: 16, shared: 1152, local: 8 });
        assert!(matches!(parse_res_usage("  REG:40 STACK:0 SHARED:0 LOCAL:0\n"), Err(FactsError::ResUsage(_))), "a REG line before any Function line");
        assert!(matches!(parse_res_usage(" Function k:\n  REG:x STACK:0 SHARED:0 LOCAL:0\n"), Err(FactsError::ResUsage(_))));
        let fs = parse_listing(&listing("k1", &looped(&["S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["EXIT"]))).unwrap();
        assert_eq!(facts(&fs[0], r.get("k1")).unwrap().regs, Some(40));
        assert_eq!(facts(&fs[0], None).unwrap().regs, None);
    }

    #[test]
    fn at_3124_two_functions_are_selected_by_name() {
        let a = listing("fa", &looped(&["S2R R0, SR_TID.X"], &["FADD R1, R1, R2"], &["EXIT"]));
        let b = listing("fb", &looped(&["S2R R0, SR_TID.X", "LDC R1, c[0x0][0x0]"], &["FADD R1, R1, R2", "FMUL R1, R1, R1"], &["EXIT", "EXIT"]));
        let fs = parse_listing(&format!("{a}{b}")).unwrap();
        assert_eq!(fs.len(), 2);
        assert_eq!(facts(select_function(&fs, Some("fa")).unwrap(), None).unwrap().total, 4);
        assert_eq!(facts(select_function(&fs, Some("fb")).unwrap(), None).unwrap().total, 7);
        assert_eq!(select_function(&fs, None).unwrap_err(), FactsError::AmbiguousFunction(2));
        assert_eq!(select_function(&fs, Some("fc")).unwrap_err(), FactsError::NoFunction("fc".into()));
        assert_eq!(select_function(&fs[..1], None).unwrap().name, "fa");
    }

    fn norm_of(text: &str) -> String {
        let fs = parse_listing(&listing("k", &[text])).unwrap();
        normalise(&fs[0].insts[0])
    }

    #[test]
    fn at_3124_normalisation() {
        // Equal under register renaming, `.reuse` flags and immediates.
        assert_eq!(norm_of("FFMA R1, R2, R3, R4"), norm_of("FFMA R9, R8.reuse, R7, R6"));
        assert_eq!(norm_of("IADD3 R1, PT, PT, R2, 0x10, RZ"), norm_of("IADD3 R7, PT, PT, R3, 0x2000, R4"));
        assert_eq!(norm_of("LDC R1, c[0x0][0x360]"), norm_of("LDC R5, c[0x0][0x37c]"));
        assert_eq!(norm_of("LDCU.64 UR10, c[0x0][0x380]"), norm_of("LDCU.64 UR8, c[0x0][0x358]"));
        assert_eq!(norm_of("@P0 BRA 0x14d0"), norm_of("@P3 BRA 0x2a0"));
        assert_eq!(norm_of("ISETP.GE.U32.AND P0, PT, R2, R3, PT"), norm_of("ISETP.GE.U32.AND P4, PT, R9, R1, PT"));
        // Unequal under an opcode change, a modifier change and a guard polarity change.
        assert_ne!(norm_of("FADD R1, R2, R3"), norm_of("FMUL R1, R2, R3"));
        assert_ne!(norm_of("ISETP.GE.U32.AND P0, PT, R2, R3, PT"), norm_of("ISETP.GT.U32.AND P0, PT, R2, R3, PT"));
        assert_ne!(norm_of("@P0 BRA 0x14d0"), norm_of("@!P0 BRA 0x14d0"));
        assert_ne!(norm_of("@P0 BRA 0x14d0"), norm_of("BRA 0x14d0"));
        // A register and an immediate in the same position are different.
        assert_ne!(norm_of("SHF.R.U32.HI R1, RZ, 0x5, R2"), norm_of("SHF.R.U32.HI R1, RZ, R5, R2"));
        assert_eq!(norm_of("@!P2 EXIT"), "@!P EXIT");
    }

    #[test]
    fn at_3124_lcs_diff_reports_one_inserted_span() {
        let a = ["A", "B", "C", "D"];
        let b = ["A", "B", "X", "Y", "C", "D"];
        assert_eq!(lcs_diff(&a, &b), vec![DiffSpan { a: (2, 2), b: (2, 4) }]);
        assert!(lcs_diff(&a, &a).is_empty());
        // A replacement and a deletion.
        assert_eq!(lcs_diff(&["A", "B", "C"], &["A", "Z", "C"]), vec![DiffSpan { a: (1, 2), b: (1, 2) }]);
        assert_eq!(lcs_diff(&["A", "B", "C"], &["A", "C"]), vec![DiffSpan { a: (1, 2), b: (1, 1) }]);
        // Two separate spans.
        assert_eq!(lcs_diff(&["A", "B", "C", "D"], &["X", "B", "C", "Y", "D"]).len(), 2);
    }

    #[test]
    fn at_3124_the_decode_region_is_the_innermost_pair_with_a_register_shift() {
        let body_nested = [
            "BSSY.RECONVERGENT B1, 0x200",
            "ISETP.GE.U32.AND P1, PT, R2, R3, PT",
            "BSSY.RECONVERGENT B2, 0x100",
            "SHF.R.U32.HI R5, RZ, R6, R7",
            "IADD3 R8, PT, PT, R5, 0x1, RZ",
            "BSYNC.RECONVERGENT B2",
            "FADD R1, R1, R2",
            "BSYNC.RECONVERGENT B1",
        ];
        let f = facts_of(&looped(&["S2R R0, SR_TID.X"], &body_nested, &["EXIT"])).unwrap();
        assert_eq!(f.decode_region, Some(4), "BSSY B2, SHF, IADD3, BSYNC B2");
        // The register shift only in the outer pair.
        let body_outer = [
            "BSSY.RECONVERGENT B1, 0x200",
            "SHF.L.U32 R5, R6, R7, RZ",
            "BSSY.RECONVERGENT B2, 0x100",
            "FADD R1, R1, R2",
            "BSYNC.RECONVERGENT B2",
            "BSYNC.RECONVERGENT B1",
        ];
        let f = facts_of(&looped(&["S2R R0, SR_TID.X"], &body_outer, &["EXIT"])).unwrap();
        assert_eq!(f.decode_region, Some(6));
        // An immediate shift amount does not count; neither does a pair outside the loop.
        let body_imm = ["BSSY.RECONVERGENT B1, 0x200", "SHF.R.U32.HI R5, RZ, 0x5, R7", "BSYNC.RECONVERGENT B1"];
        assert_eq!(facts_of(&looped(&["S2R R0, SR_TID.X"], &body_imm, &["EXIT"])).unwrap().decode_region, None);
        let f = facts_of(&looped(&["BSSY.RECONVERGENT B1, 0x200", "SHF.R.U32.HI R5, RZ, R6, R7", "BSYNC.RECONVERGENT B1"], &["FADD R1, R1, R2"], &["EXIT"])).unwrap();
        assert_eq!(f.decode_region, None);
    }

    #[test]
    fn at_3124_an_unparsable_instruction_line_is_an_error_naming_the_line() {
        // No `;` before the encoding comment.
        let text = "\t\tFunction : k\n        /*0000*/   FADD R1, R2, R3   /* 0x0000df00ff017b82 */\n";
        match parse_listing(text) {
            Err(FactsError::BadInstruction { line: 2, why, .. }) => assert_eq!(why, "no `;`"),
            other => panic!("expected BadInstruction at line 2, got {other:?}"),
        }
        let e = parse_listing(text).unwrap_err().to_string();
        assert!(e.contains("line 2") && e.contains("FADD R1, R2, R3"), "{e}");
        // A mnemonic that is not an opcode, a bad guard, and a missing encoding comment.
        for (bad, why) in [
            ("        /*0000*/   fadd R1, R2 ;   /* 0x0000df00ff017b82 */", "mnemonic"),
            ("        /*0000*/   @X9 FADD R1, R2 ;   /* 0x0000df00ff017b82 */", "guard is not a predicate"),
            ("        /*0000*/   FADD R1, R2 ;", "no encoding comment"),
        ] {
            let t = format!("\t\tFunction : k\n{bad}\n");
            match parse_listing(&t) {
                Err(FactsError::BadInstruction { why: w, .. }) => assert_eq!(w, why, "{bad}"),
                other => panic!("`{bad}`: expected BadInstruction, got {other:?}"),
            }
        }
        // An instruction before any function header.
        assert!(matches!(parse_listing("        /*0000*/   FADD R1, R2 ;   /* 0x0000df00ff017b82 */\n"), Err(FactsError::BadInstruction { .. })));
        // Header text and encoding continuation lines are not instructions.
        assert!(parse_listing("Fatbin elf code:\n=====\narch = sm_121\n\t\tFunction : k\n\t.headerflags\t@\"x\"\n                  /* 0x000fe20000000800 */\n").unwrap()[0].insts.is_empty());
    }

    // W6: a short offset and a label-form branch are parse errors, not silent skips or a misleading facts error.
    #[test]
    fn at_3124_short_offsets_and_label_branches_are_parse_errors() {
        let short = "\t\tFunction : k\n        /*0f0*/   FADD R1, R2, R3 ;   /* 0x0000df00ff017b82 */\n";
        match parse_listing(short) {
            Err(FactsError::BadInstruction { line: 2, why, .. }) => assert_eq!(why, "offset has fewer than 4 hex digits"),
            other => panic!("{other:?}"),
        }
        let label = "\t\tFunction : k\n        /*0000*/   FADD R1, R2, R3 ;   /* 0x0000df00ff017b82 */\n        /*0010*/   @P0 BRA `(.L_x_3) ;   /* 0x0000df00ff017b82 */\n";
        match parse_listing(label) {
            Err(FactsError::BadInstruction { line: 3, why, .. }) => assert_eq!(why, "BRA target is not an absolute hex address"),
            other => panic!("{other:?}"),
        }
        // Encoding continuation lines still are not instructions.
        assert!(parse_listing("\t\tFunction : k\n                /* 0x000fe20000000800 */\n").unwrap()[0].insts.is_empty());
    }

    // W5: the failing reproduction evidence is written, next to the good report, not over it.
    #[test]
    fn at_3124_a_failed_reproduction_writes_its_partial_results() {
        let dir = tempfile::tempdir().unwrap();
        let mut doc = serde_json::Map::new();
        doc.insert("s0".into(), json!([{"pick": "q4_lr160", "regenerated_cu_identical": false}]));
        let path = write_s0_failure(dir.path(), &doc).unwrap();
        assert_eq!(path.file_name().unwrap(), "R5-STATIC-S0-FAILED.json");
        let back: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(back["s0"][0]["pick"], "q4_lr160");
        assert!(!dir.path().join("R5-STATIC.json").exists());
    }

    #[test]
    fn at_3124_empty_function_is_an_error() {
        let fs = parse_listing(&listing("k", &[] as &[&str])).unwrap();
        assert_eq!(facts(&fs[0], None).unwrap_err(), FactsError::Empty("k".into()));
    }

    #[test]
    fn at_3124_sass_hash_lines_replace_control_flow_addresses_only() {
        let fs = parse_listing(&listing("k", &["@!P0 BRA 0x14d0", "IADD3 R1, R2, 0x14d0, RZ", "WARPSYNC.COLLECTIVE R8, 0x1800", "BAR.SYNC.DEFER_BLOCKING 0x0"])).unwrap();
        let l = sass_hash_lines(&fs[0]);
        assert_eq!(l[0], "@!P0 BRA <T>");
        assert_eq!(l[1], "IADD3 R1, R2, 0x14d0, RZ", "an immediate of a data instruction is kept");
        assert_eq!(l[2], "WARPSYNC.COLLECTIVE R8, 0x1800", "the engine's rule does not list WARPSYNC");
        assert_eq!(l[3], "BAR.SYNC.DEFER_BLOCKING <T>", "SYNC matches as a word of the mnemonic, as in sass_hash.py");
    }

    /// The labelled change detector: the facts of two committed listings, pinned with the files' SHA-256 to the
    /// values S1 records in R5-STATIC.json. It detects a change of the files or of the parser, nothing more.
    #[test]
    fn at_3124_change_detector_on_the_committed_listings() {
        for (p, sha, total, loop_n, ldg, ldl_stl) in [
            (pick("q4_lr256"), PIN_Q4_SHA, PIN_Q4.0, PIN_Q4.1, PIN_Q4.2, PIN_Q4.3),
            (pick("q6_lr256_bd256"), PIN_Q6_SHA, PIN_Q6.0, PIN_Q6.1, PIN_Q6.2, PIN_Q6.3),
        ] {
            let path: PathBuf = p.committed("sass");
            assert_eq!(sha256_file(&path).unwrap(), sha, "{} changed; if that is deliberate, re-bless the pins", p.stem);
            let fs = parse_listing(&std::fs::read_to_string(&path).unwrap()).unwrap();
            let f = facts(select_function(&fs, Some(&p.entry())).unwrap(), None).unwrap();
            assert_eq!((f.total, f.loop_.n, f.ldg, f.ldl_stl), (total, loop_n, ldg, ldl_stl), "{}", p.stem);
        }
    }
    // (total, loop, LDG histogram, LDL+STL), as `r5_static facts` printed them when S1 was recorded.
    const PIN_Q4_SHA: &str = "b9c3fb50f51d8dde9f1e4ccfa058f7f1c99e8e0670811b994aa2b504c2c1f417";
    const PIN_Q4: (usize, usize, LdgHist, usize) = (465, 291, LdgHist { w128: 10, w64: 0, w32: 0 }, 0);
    const PIN_Q6_SHA: &str = "864e706f937a386608545b6df1c1b8f471d968ad44e7582af7efa41519248718";
    const PIN_Q6: (usize, usize, LdgHist, usize) = (580, 322, LdgHist { w128: 5, w64: 0, w32: 0 }, 0);

    // ── AT-3125a: the emitter reproduces the committed `.cu` ─────────────────────────────────────────

    #[test]
    fn at_3125a_regenerated_cu_is_identical() {
        for p in &PICKS {
            let committed: String = std::fs::read_to_string(p.committed("cu")).unwrap();
            let regenerated: String = regenerate_port(p).unwrap_or_else(|e| panic!("{e}"));
            assert!(regenerated == committed, "{}: the regenerated `.cu` differs from the committed one", p.stem);
        }
        println!("AT-3125a ran: five committed .cu files regenerated byte for byte");
    }

    // ── AT-3126: the mv slice ────────────────────────────────────────────────────────────────────────

    fn mv_text() -> String {
        std::fs::read_to_string(r5_dir().join("mv.cu")).expect("the copied mv.cu")
    }

    #[test]
    fn at_3126_the_copied_mv_cu_has_the_pinned_sha_and_the_slice_has_its_definitions() {
        let mv = mv_text();
        assert_eq!(sha256_hex(mv.as_bytes()).unwrap(), MV_SHA256);
        let s = mv_slice(&mv, MV_SHA256).unwrap();
        assert!(s.starts_with("#include <cuda_fp16.h>\ntypedef unsigned int u32;"));
        for (_, text) in MV_DEFINITIONS {
            assert!(s.contains(text), "{text}");
        }
        assert!(s.contains("template __global__ void q4_v32<256,1,XF>(") && s.contains("template __global__ void q6_v14<384,1,XF>("));
        assert!(s.contains("#ifndef ABL"), "the ABL block is part of the span");
        // The span ends at the closing brace of q6_v14: the next kernel of mv.cu is not in it.
        let after: &str = &mv[mv.find("__global__ void q6_v14(").unwrap()..];
        let rest_after_brace: &str = after.split("\n}\n").nth(1).unwrap_or("");
        if let Some(first_line) = rest_after_brace.lines().find(|l| l.contains("__global__")) {
            assert!(!s.contains(first_line.trim()), "the slice must stop at q6_v14's closing brace");
        }
    }

    #[test]
    fn at_3126_a_changed_copy_or_a_missing_anchor_or_definition_is_refused() {
        let mv = mv_text();
        // One byte changed: its own SHA-256 is not the pinned one.
        let mut changed: Vec<u8> = mv.clone().into_bytes();
        let at = changed.len() / 2;
        changed[at] ^= 0x01;
        let changed: String = String::from_utf8_lossy(&changed).into_owned();
        let sha: String = sha256_hex(changed.as_bytes()).unwrap();
        assert_ne!(sha, MV_SHA256);
        assert!(matches!(mv_slice(&changed, &sha), Err(MvSliceError::Sha { .. })));
        // With the pinned SHA claimed (so that the structural checks run): an anchor removed.
        let no_anchor: String = mv.replacen("typedef unsigned int u32;", "typedef unsigned int u32_;", 1);
        assert_eq!(mv_slice(&no_anchor, MV_SHA256).unwrap_err(), MvSliceError::Anchor("typedef unsigned int u32;"));
        let no_kernel: String = mv.replace("__global__ void q6_v14(", "__global__ void q6_v15(");
        assert_eq!(mv_slice(&no_kernel, MV_SHA256).unwrap_err(), MvSliceError::Anchor("__global__ void q6_v14("));
        // A definition removed: each is named.
        for (name, text) in MV_DEFINITIONS {
            if name == "u32" || name == "q6_v14" {
                continue; // those two are the anchors
            }
            let broken: String = mv.replacen(text, "/* removed */", 1);
            assert_eq!(mv_slice(&broken, MV_SHA256).unwrap_err(), MvSliceError::Definition(name), "{name}");
        }
        assert!(mv_slice(&mv, MV_SHA256).is_ok());
    }

    #[test]
    #[ignore]
    fn at_3126_mv_slice_builds_with_the_four_symbols() {
        let Some(nv) = static_gate("AT-3126") else { return };
        let mv = mv_text();
        let slice = mv_slice(&mv, &sha256_hex(mv.as_bytes()).unwrap()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let b = build_to(&nv, &slice, dir.path(), "mv_slice").unwrap_or_else(|e| panic!("{e}"));
        let names: Vec<String> = parse_listing(&b.sass).unwrap().into_iter().map(|f| f.name).collect();
        for (inst, sym, _) in MV_INSTANTIATIONS {
            assert!(names.iter().any(|n| n == sym), "{inst}: `{sym}` is not in the cubin ({names:?})");
        }
        println!("AT-3126 ran: the mv slice builds; symbols {names:?}");
    }

    // ── AT-3127: the Wide text transform ─────────────────────────────────────────────────────────────

    // The expected text of each replaced helper, pinned here byte for byte and independently of the tool's
    // constants (A1): a branch condition that is never taken, or a wrong width, fails this comparison.
    const EXPECTED_SHL: &str = "// R5 Wide (text transform, not an emitter option): for a 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1).
template <typename T> __device__ __forceinline__ T axc_shl(T x, T n) {
  typedef typename axc_wide<T>::type U;
  if (sizeof(T) == 4) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(unsigned)((unsigned long long)(unsigned)x << s); }
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x << (unsigned)n) : (T)0;
}
";
    const EXPECTED_SHR: &str = "// R5 Wide (text transform, not an emitter option): for a signed 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1). It assumes `>>` on a negative signed
// operand is arithmetic: implementation-defined in C++17, arithmetic under NVVM, the same assumption axc_shr already
// makes (CU design section 5.1). An unsigned 32-bit instantiation (unreachable: HIR rejects shr on unsigned) keeps the guarded body.
template <typename T> __device__ __forceinline__ T axc_shr(T x, T n) {
  if (sizeof(T) == 4 && axc_is_signed<T>::value) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(int)((long long)(int)x >> s); }
  return ((typename axc_wide<T>::type)n < (typename axc_wide<T>::type)(sizeof(T) * 8))
             ? (T)(x >> (unsigned)n) : (T)(x < (T)0 ? (T)-1 : (T)0);
}
";
    const EXPECTED_LSHR: &str = "// R5 Wide (text transform, not an emitter option): for a 32-bit T a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1).
template <typename T> __device__ __forceinline__ T axc_lshr(T x, T n) {
  typedef typename axc_wide<T>::type U;
  if (sizeof(T) == 4) { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u; return (T)(unsigned)((unsigned long long)(unsigned)x >> s); }
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x >> (unsigned)n) : (T)0;
}
";

    fn committed_cu(p: &PortPick) -> String {
        std::fs::read_to_string(p.committed("cu")).unwrap()
    }

    #[test]
    fn at_3127_the_pinned_helpers_equal_the_emitters_prelude() {
        let mut needs = axc_codegen_cuda::prelude::Needs::default();
        needs.need(axc_codegen_cuda::prelude::Helper::IntOps);
        let prelude: String = axc_codegen_cuda::prelude::render(&needs);
        for (name, old, _) in WIDE_HELPERS {
            assert_eq!(prelude.matches(old).count(), 1, "the emitter's prelude must contain the pinned `{name}` exactly once");
        }
        // And in every committed `.cu`.
        for p in &PICKS {
            let cu = committed_cu(p);
            for (name, old, _) in WIDE_HELPERS {
                assert_eq!(cu.matches(old).count(), 1, "{}: `{name}`", p.stem);
            }
        }
    }

    #[test]
    fn at_3127_the_transform_writes_exactly_the_expected_helpers_on_all_five_kernels() {
        for p in &PICKS {
            let cu = committed_cu(p);
            let out = wide_transform(&cu).unwrap_or_else(|e| panic!("{}: {e}", p.stem));
            assert_ne!(out, cu, "{}", p.stem);
            // Each replaced definition equals its expected text byte for byte, exactly once.
            for (name, expected) in [("axc_shl", EXPECTED_SHL), ("axc_shr", EXPECTED_SHR), ("axc_lshr", EXPECTED_LSHR)] {
                assert_eq!(out.matches(expected).count(), 1, "{}: the expected `{name}` text", p.stem);
            }
            for (name, old, _) in WIDE_HELPERS {
                assert_eq!(out.matches(old).count(), 0, "{}: the guarded `{name}` must be gone", p.stem);
            }
            // The branches: `sizeof(T) == 4` on shl and lshr, a signed condition on shr.
            assert!(out.contains("axc_shl(T x, T n) {\n  typedef typename axc_wide<T>::type U;\n  if (sizeof(T) == 4) {"));
            assert!(out.contains("axc_lshr(T x, T n) {\n  typedef typename axc_wide<T>::type U;\n  if (sizeof(T) == 4) {"));
            assert!(out.contains("axc_shr(T x, T n) {\n  if (sizeof(T) == 4 && axc_is_signed<T>::value) {"));
            // W-r2-6: the comment on the arithmetic shift.
            assert!(out.contains("assumes `>>` on a negative signed\n// operand is arithmetic: implementation-defined in C++17, arithmetic under NVVM"), "{}", p.stem);
            // Every line outside the three helper definitions is unchanged: all changed spans lie in the helper region.
            let (a, b): (Vec<&str>, Vec<&str>) = (cu.lines().collect(), out.lines().collect());
            let region_start: usize = a.iter().position(|l| l.contains("T axc_shl(T x, T n)")).unwrap();
            let region_end: usize = a.iter().position(|l| l.contains("T axc_lshr(T x, T n)")).unwrap() + 4;
            let region_start_b: usize = b.iter().position(|l| l.starts_with("// R5 Wide")).unwrap();
            for s in lcs_diff(&a, &b) {
                assert!(s.a.0 >= region_start && s.a.1 <= region_end, "{}: a change outside the helper definitions at old lines {:?}", p.stem, s.a);
                assert!(s.b.0 >= region_start_b, "{}: a change outside the helper definitions at new lines {:?}", p.stem, s.b);
            }
            let outside = |t: &str| -> String {
                let mut s: String = t.to_owned();
                for (_, old, new) in WIDE_HELPERS {
                    s = s.replace(old, "").replace(new, "");
                }
                s
            };
            assert_eq!(outside(&cu), outside(&out), "{}: bytes outside the three definitions", p.stem);
        }
    }

    #[test]
    fn at_3127_applying_the_transform_to_its_own_output_fails() {
        let out = wide_transform(&committed_cu(pick("q4_lr256"))).unwrap();
        assert_eq!(wide_transform(&out).unwrap_err(), WideError::Helper { name: "axc_shl", found: 0 });
    }

    #[test]
    fn at_3127_a_missing_or_duplicated_helper_names_it() {
        let cu = committed_cu(pick("q4_lr256"));
        for (name, old, _) in WIDE_HELPERS {
            let missing = cu.replacen(old, "", 1);
            assert_eq!(wide_transform(&missing).unwrap_err(), WideError::Helper { name, found: 0 });
            let dup = format!("{cu}{old}");
            assert_eq!(wide_transform(&dup).unwrap_err(), WideError::Helper { name, found: 2 });
        }
        assert!(wide_transform("").is_err());
    }

    // ── AT-3128 (host-only part): a u32 `shr` is a compile error, so the omission stays deliberate (B1) ──

    fn shift_probe_source() -> String {
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/r5_shift_probe.axc")).expect("the shift probe fixture")
    }

    // Host-only: it always runs, whatever the CUDA and static gates say (W-r3-3).
    #[test]
    fn at_3128_a_u32_shr_fails_to_compile_with_shift_requires_signed_lhs() {
        let good = shift_probe_source();
        axc_driver::compile_source_cuda(&good, Some("r5_shift_probe"), &axc_codegen_cuda::CudaCodegenOptions::default()).expect("the probe compiles");
        let line = "ou[2u32 * g + 1u32] = lshr(u, v);";
        assert!(good.contains(line), "the fixture's lshr line changed: update this test");
        let bad: String = good.replacen(line, "ou[2u32 * g + 1u32] = shr(u, v);", 1);
        let err = axc_driver::compile_source_cuda(&bad, Some("r5_shift_probe"), &axc_codegen_cuda::CudaCodegenOptions::default()).expect_err("a u32 shr must not compile");
        let text = format!("{err} / {err:?}");
        assert!(text.contains("ShiftRequiresSignedLhs") || text.contains("requires a SIGNED integer"), "{text}");
    }

    // ── The CPU model of CU design section 5.1 and the probe's inputs ────────────────────────────────

    struct Xs(u64);
    impl Xs {
        fn next(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 16) as u32
        }
    }

    fn shl_u32(x: u32, n: u32) -> u32 {
        if n < 32 { x << n } else { 0 }
    }
    fn lshr_u32(x: u32, n: u32) -> u32 {
        if n < 32 { x >> n } else { 0 }
    }
    // i32 shifts: the amount is compared as unsigned, so a negative amount is "too large".
    fn shl_i32(x: i32, n: i32) -> i32 {
        if (n as u32) < 32 { ((x as u32) << (n as u32)) as i32 } else { 0 }
    }
    fn shr_i32(x: i32, n: i32) -> i32 {
        if (n as u32) < 32 { x >> (n as u32) } else if x < 0 { -1 } else { 0 }
    }

    fn probe_inputs() -> (Vec<u32>, Vec<u32>) {
        let mut xs: Vec<u32> = vec![0, 1, 0x8000_0000, 0xFFFF_FFFF, 0x1234_5678];
        let mut r = Xs(0x5EED_3128);
        xs.extend((0..59).map(|_| r.next()));
        let mut ns: Vec<u32> = (0..=40).collect();
        ns.extend([63, 64, 255, 1 << 31, u32::MAX, (-32i32) as u32]); // u32::MAX is -1 as i32
        (xs, ns)
    }

    #[test]
    fn at_3128_the_cpu_model_agrees_with_a_second_formulation() {
        // The model against 64-bit arithmetic (the Wide form itself): both are section 5.1 for every amount.
        let (xs, ns) = probe_inputs();
        assert_eq!((xs.len(), ns.len()), (64, 47));
        for &x in &xs {
            for &n in &ns {
                let s: u32 = n.min(32);
                assert_eq!(shl_u32(x, n), ((u64::from(x) << s) & 0xFFFF_FFFF) as u32);
                assert_eq!(lshr_u32(x, n), (u64::from(x) >> s) as u32);
                assert_eq!(shl_i32(x as i32, n as i32), ((u64::from(x) << s) & 0xFFFF_FFFF) as u32 as i32);
                assert_eq!(shr_i32(x as i32, n as i32), ((i64::from(x as i32)) >> s) as i32);
            }
        }
        assert_eq!(shr_i32(-5, 40), -1);
        assert_eq!(shr_i32(5, 40), 0);
        assert_eq!(shl_i32(1, -1), 0);
    }

    // ── GPU helpers ──────────────────────────────────────────────────────────────────────────────────

    fn gpu_context() -> axc_runtime_cuda::CudaContext {
        axc_runtime_cuda::set_process_alloc_cap(1 << 30);
        axc_runtime_cuda::CudaContext::new(axc_runtime_cuda::CudaContextOptions::default())
            .unwrap_or_else(|e| panic!("AXC_ENABLE_CUDA_TESTS=1 but CUDA cannot be initialised: {e}"))
    }

    fn push_blob(meta: &axc_codegen_cuda::CudaKernelMeta, vals: &[(&str, u32)]) -> Vec<u8> {
        let mut blob: Vec<u8> = vec![0; meta.binding_plan.push_constant_total_bytes as usize];
        for (name, v) in vals {
            let s = meta.binding_plan.scalars.iter().find(|s| s.name == *name).unwrap_or_else(|| panic!("no scalar `{name}`"));
            blob[s.offset as usize..s.offset as usize + 4].copy_from_slice(&v.to_le_bytes());
        }
        blob
    }

    fn le_u32s(v: &[u32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
    fn read_u32s(b: &[u8]) -> Vec<u32> {
        b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    fn read_f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    // AT-3128 (CUDA): the shift probe is bit-exact against the CPU model, guarded and Wide.
    #[test]
    #[ignore]
    fn at_3128_shift_probe_bit_exact_guarded_and_wide() {
        if !cuda_gate("AT-3128") {
            return;
        }
        let opts = axc_codegen_cuda::CudaCodegenOptions::default();
        let guarded = axc_driver::compile_source_cuda(&shift_probe_source(), Some("r5_shift_probe"), &opts).expect("the probe compiles");
        // Non-vacuity: the emitted text calls the three helpers, and the Wide source is a different text.
        for call in ["axc_shl<", "axc_lshr<", "axc_shr<"] {
            assert!(guarded.source.contains(call), "the probe must call {call}");
        }
        let mut wide = guarded.clone();
        wide.source = wide_transform(&guarded.source).expect("the transform applies to the probe");
        assert_ne!(wide.source, guarded.source);
        assert!(wide.source.contains("if (sizeof(T) == 4)") && !guarded.source.contains("if (sizeof(T) == 4)"));

        let (xs, ns) = probe_inputs();
        let total: usize = xs.len() * ns.len();
        let ctx = gpu_context();
        let mut results: Vec<(&str, Vec<u32>, Vec<u32>)> = Vec::new();
        for (label, art) in [("guarded", &guarded), ("wide", &wide)] {
            let k = ctx.load_kernel(art, &axc_runtime_cuda::CudaCompileOptions::default()).unwrap_or_else(|e| panic!("{label}: {e}"));
            let push = push_blob(&art.meta, &[("n", total as u32), ("na", ns.len() as u32)]);
            let outs = ctx
                .dispatch_once(&k, [total.div_ceil(64) as u32, 1, 1], &[&le_u32s(&xs), &le_u32s(&ns), &[], &[]], &[0, 0, (total * 8) as u64, (total * 8) as u64], &push)
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            results.push((label, read_u32s(&outs[2]), read_u32s(&outs[3])));
        }
        for (label, ou, oi) in &results {
            for g in 0..total {
                let (x, n) = (xs[g / ns.len()], ns[g % ns.len()]);
                let want = [shl_u32(x, n), lshr_u32(x, n)];
                assert_eq!(&ou[2 * g..2 * g + 2], &want, "{label}: u32 shl/lshr of {x:#x} by {n:#x}");
                let want = [shl_i32(x as i32, n as i32), shr_i32(x as i32, n as i32)];
                let got = [oi[2 * g] as i32, oi[2 * g + 1] as i32];
                assert_eq!(got, want, "{label}: i32 shl/shr of {:#x} by {}", x, n as i32);
            }
        }
        println!("AT-3128 ran: {total} (x, n) pairs, 4 operations, guarded and wide, all bit-exact against the CPU model");
    }

    // ── Synthetic Q4_K / Q6_K data for AT-3129 ───────────────────────────────────────────────────────

    fn synth_f16(r: &mut Xs) -> u16 {
        // A finite f16 in [2^-10, 2^-4): biased exponent 5..=11, any mantissa.
        let e: u16 = 5 + (r.next() % 7) as u16;
        (e << 10) | (r.next() & 0x3FF) as u16
    }

    fn synth_q4k(m: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut r = Xs(seed | 1);
        let mut out: Vec<u8> = Vec::with_capacity(m * (k / 256) * 144);
        for _ in 0..m * (k / 256) {
            out.extend_from_slice(&synth_f16(&mut r).to_le_bytes());
            out.extend_from_slice(&synth_f16(&mut r).to_le_bytes());
            out.extend((0..140).map(|_| r.next() as u8));
        }
        out
    }

    fn synth_q6k(m: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut r = Xs(seed | 1);
        let mut out: Vec<u8> = Vec::with_capacity(m * (k / 256) * 210);
        for _ in 0..m * (k / 256) {
            out.extend((0..208).map(|_| r.next() as u8));
            out.extend_from_slice(&synth_f16(&mut r).to_le_bytes());
        }
        out
    }

    fn synth_x(k: usize, seed: u64) -> Vec<f32> {
        let mut r = Xs(seed | 1);
        (0..k).map(|_| (r.next() >> 8) as f32 / (1u32 << 23) as f32 - 1.0).collect()
    }

    fn f16_at(b: &[u8], at: usize) -> f64 {
        f64::from(half::f16::from_bits(u16::from_le_bytes([b[at], b[at + 1]])).to_f32())
    }

    /// The f64 weights of one Q4_K block, as ggml dequantises them (`deq_q4k` of `matvec_pass`).
    fn deq_q4k_block(b: &[u8]) -> [f64; 256] {
        let (d, mn) = (f16_at(b, 0), f16_at(b, 2));
        let sc: &[u8] = &b[4..16];
        let mut q: &[u8] = &b[16..144];
        let mut y = [0f64; 256];
        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            for h in 0..2usize {
                let (s, m): (u8, u8) = if is < 4 {
                    (sc[is] & 63, sc[is + 4] & 63)
                } else {
                    ((sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4), (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4))
                };
                for l in 0..32usize {
                    let code: u8 = if h == 1 { q[l] >> 4 } else { q[l] & 0xF };
                    y[j + 32 * h + l] = d * f64::from(s) * f64::from(code) - mn * f64::from(m);
                }
                is += 1;
            }
            q = &q[32..];
        }
        y
    }

    /// y = W x in f64 and the per-row sum of |w x| (the bound of CU design section 9).
    fn q4k_oracle(weights: &[u8], x: &[f32], m: usize, k: usize) -> (Vec<f64>, Vec<f64>) {
        let bpr: usize = k / 256;
        let mut y = vec![0f64; m];
        let mut a = vec![0f64; m];
        for r in 0..m {
            for b in 0..bpr {
                let w = deq_q4k_block(&weights[(r * bpr + b) * 144..][..144]);
                for (j, wj) in w.iter().enumerate() {
                    let t: f64 = *wj * f64::from(x[256 * b + j]);
                    y[r] += t;
                    a[r] += t.abs();
                }
            }
        }
        (y, a)
    }

    /// Run `art` once on (w, x) and return y. The kernel's own meta gives the block size; `tpb` rows per block.
    fn run_matvec(ctx: &axc_runtime_cuda::CudaContext, art: &axc_codegen_cuda::CudaKernelArtifact, tpb: i64, weights: &[u8], x: &[f32], m: usize, k: usize) -> Result<Vec<u8>, String> {
        let kernel = ctx.load_kernel(art, &axc_runtime_cuda::CudaCompileOptions::default()).map_err(|e| e.to_string())?;
        let push = push_blob(&art.meta, &[("m", m as u32), ("k", k as u32)]);
        let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let grid = [m.div_ceil(tpb as usize) as u32, 1, 1];
        let outs = ctx.dispatch_once(&kernel, grid, &[weights, &xb, &[]], &[0, 0, (m * 4) as u64], &push).map_err(|e| e.to_string())?;
        Ok(outs[2].clone())
    }

    /// The current port at a pick, as the artifact the variants run under (its meta).
    fn port_artifact(p: &PortPick) -> axc_codegen_cuda::CudaKernelArtifact {
        let holes: BTreeMap<String, i64> = BTreeMap::from([("lr".to_owned(), p.lr), ("tpb".to_owned(), p.tpb)]);
        let text = std::fs::read_to_string(repo_root().join("examples").join(p.example)).unwrap();
        axc_driver::compile_source_cuda(&axc_driver::substitute_strategy_holes(&text, &holes), Some(p.kernel), &axc_codegen_cuda::CudaCodegenOptions::default())
            .unwrap_or_else(|e| panic!("{}: {e}", p.stem))
    }

    /// The runtime's NVRTC has no include path, so the mvt-derived sources (which `#include <cuda_fp16.h>` for exactly
    /// these two intrinsics) run on the GPU with this shim in its place: the same PTX conversion, nothing else changed.
    const FP16_SHIM: &str = "__device__ __forceinline__ unsigned short __ushort_as_half(unsigned short x) { return x; }\n__device__ __forceinline__ float __half2float(unsigned short h) { float f; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(f) : \"h\"(h)); return f; }";

    // AT-3129 (CUDA): every variant is correct on the GPU. Port-derived variants are bit-identical to the
    // current port at the same pick (same test, same device); mvt-derived ones are within CU design section 9
    // of the f64 oracle. The variant `.cu` is compiled for the GPU the test runs on, not for sm_121: the
    // committed sm_121 cubins are tied to these `.cu` files only through AT-3130's rebuild check.
    #[test]
    #[ignore]
    fn at_3129_variants_correct() {
        if !cuda_gate("AT-3129") {
            return;
        }
        let ctx = gpu_context();
        let mut checked: Vec<String> = Vec::new();
        for v in variants().iter().filter(|v| !v.name.starts_with("h5")) {
            let p: &PortPick = v.pick;
            let mut art = port_artifact(p);
            // The committed text, not a re-derivation (W4): AT-3130 ties each cubin to exactly these files.
            art.source = std::fs::read_to_string(variants_dir().join(format!("{}.cu", v.name))).unwrap_or_else(|e| panic!("{}.cu: {e}", v.name)).replace("#include <cuda_fp16.h>", FP16_SHIM);
            art.meta.entry_point = v.entry.clone();
            let mvt_derived: bool = v.name.starts_with("mvt");
            let shapes: &[(usize, usize)] = if p.id.starts_with("q4") { &[(1024, 4096), (1000, 4096), (100, 4608)] } else { &[(1024, 4096), (100, 2048), (256, 12288)] };
            for &(m, k) in shapes {
                let weights: Vec<u8> = if p.id.starts_with("q4") { synth_q4k(m, k, 3129 + m as u64) } else { synth_q6k(m, k, 3129 + m as u64) };
                let x: Vec<f32> = synth_x(k, 31 + k as u64);
                let got: Vec<u8> = run_matvec(&ctx, &art, p.tpb, &weights, &x, m, k).unwrap_or_else(|e| panic!("{} {m}x{k}: {e}", v.name));
                if mvt_derived {
                    let (y_ref, abs_dot) = q4k_oracle(&weights, &x, m, k);
                    let y: Vec<f32> = read_f32s(&got);
                    let num: f64 = y.iter().zip(&y_ref).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>().sqrt();
                    let den: f64 = y_ref.iter().map(|b| b * b).sum::<f64>().sqrt();
                    assert!(num / den <= 1e-5, "{} {m}x{k}: normwise error {}", v.name, num / den);
                    for r in 0..m {
                        assert!((f64::from(y[r]) - y_ref[r]).abs() <= 1e-5 * abs_dot[r], "{} {m}x{k} row {r}: {} vs {}", v.name, y[r], y_ref[r]);
                    }
                } else {
                    let port = run_matvec(&ctx, &port_artifact(p), p.tpb, &weights, &x, m, k).unwrap_or_else(|e| panic!("port {} {m}x{k}: {e}", p.id));
                    assert!(port.iter().any(|b| *b != 0), "{} {m}x{k}: the port's output is all zero bytes: the comparison would be vacuous", v.name);
                    assert!(got == port, "{} at {}: y is not bit-identical to the current port's on {m}x{k}", v.name, p.id);
                }
            }
            checked.push(format!("{}{}", v.name, if mvt_derived { " (f64 oracle)" } else { " (bit-identical)" }));
        }
        println!("AT-3129 ran: {} variants correct on the GPU: {}", checked.len(), checked.join(", "));
    }

    // ── AT-3125b: the committed cubins are reproduced ────────────────────────────────────────────────

    #[test]
    #[ignore]
    fn at_3125b_rebuilt_cubins_match() {
        let Some(nv) = static_gate("AT-3125b") else { return };
        let mut levels: Vec<String> = Vec::new();
        for p in &PICKS {
            let cu = std::fs::read_to_string(p.committed("cu")).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let b = build_to(&nv, &cu, dir.path(), p.stem).unwrap_or_else(|e| panic!("{e}"));
            let committed_cubin = std::fs::read(p.committed("cubin")).unwrap();
            let committed_sass = std::fs::read_to_string(p.committed("sass")).unwrap();
            let id = compare_builds(&b.cubin, &b.sass, &committed_cubin, &committed_sass).unwrap();
            assert_ne!(id, Identity::Differs, "{}: the rebuilt cubin's normalised SASS differs from the committed one", p.stem);
            // The local disassembly of the committed cubin equals the committed `.sass` instruction lines (S0.4).
            let disasm = cuobjdump(&["-sass"], &p.committed("cubin")).unwrap();
            assert_eq!(parse_listing(&disasm).unwrap(), parse_listing(&committed_sass).unwrap(), "{}: local cuobjdump differs from the committed .sass", p.stem);
            levels.push(format!("{}: {id:?}", p.id));
        }
        println!("AT-3125b ran: {} (cuobjdump: {})", levels.join("; "), cuobjdump_version());
    }

    // ── AT-3130: the report is complete and the Wide variants are not vacuous ────────────────────────

    #[test]
    #[ignore]
    fn at_3130_report_complete() {
        let Some(nv) = static_gate("AT-3130") else { return };
        let doc: Value = serde_json::from_str(&std::fs::read_to_string(bench_dir().join("R5-STATIC.json")).expect("R5-STATIC.json")).expect("valid JSON");
        let files: &serde_json::Map<String, Value> = doc["files"].as_object().expect("files");
        let vdir = variants_dir();

        // Every variant of section 5.4 has its four files, listed with the right SHA-256.
        let built: Vec<String> = doc["variants"].as_array().expect("variants").iter().filter(|v| v["built"] == true).map(|v| v["name"].as_str().unwrap().to_owned()).collect();
        let want: Vec<Variant> = variants();
        for v in &want {
            assert!(built.contains(&v.name), "variant `{}` is not in R5-STATIC.json", v.name);
            for ext in ["cu", "cubin", "sass", "res"] {
                let f = format!("{}.{ext}", v.name);
                let sha = files.get(&f).and_then(Value::as_str).unwrap_or_else(|| panic!("{f} is not listed in R5-STATIC.json"));
                assert_eq!(sha256_file(&vdir.join(&f)).unwrap(), sha, "{f}");
            }
            if let Source::Hand { .. } = v.source {
                assert!(vdir.join(format!("{}.diff", v.name)).is_file(), "{}.diff", v.name);
                assert!(files.contains_key(&format!("{}.diff", v.name)), "{}.diff is not listed", v.name);
            }
        }
        if h5_candidate_path().is_file() {
            for p in q6_picks() {
                assert!(built.contains(&format!("h5_{}", p.id)) && built.contains(&format!("h5_wide_{}", p.id)), "the H5 candidate exists, its variants must be in the report");
            }
        }
        for f in ["mv_slice.cu", "mv_slice.cubin", "mv_slice.sass", "mv_slice.res"] {
            assert_eq!(sha256_file(&vdir.join(f)).unwrap(), files[f].as_str().unwrap(), "{f}");
        }
        // Every file in variants/ is listed.
        for e in std::fs::read_dir(&vdir).unwrap() {
            let name = e.unwrap().file_name().to_string_lossy().into_owned();
            assert!(files.contains_key(&name), "{name} is in variants/ but not in R5-STATIC.json");
        }
        // The committed kernels' hashes.
        for (f, sha) in doc["committed_kernels"].as_object().unwrap() {
            assert_eq!(sha256_file(&bench_dir().join("kernels").join(f)).unwrap(), sha.as_str().unwrap(), "{f}");
        }
        // Facts are present and well formed for every function the report lists.
        for (name, f) in doc["facts"].as_object().unwrap() {
            assert!(f["total"].as_u64().unwrap_or(0) > 0 && f["loop_"]["n"].as_u64().unwrap_or(0) > 0, "{name}: facts are not well formed");
        }

        // spike/MANIFEST.sha256 matches the copied files.
        let spike = r5_dir().join("spike");
        let out = std::process::Command::new("sha256sum").arg("-c").arg("MANIFEST.sha256").current_dir(&spike).output().unwrap();
        assert!(out.status.success(), "MANIFEST.sha256 does not match: {}", String::from_utf8_lossy(&out.stdout));
        let listed: usize = std::fs::read_to_string(spike.join("MANIFEST.sha256")).unwrap().lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()).count();
        let on_disk: usize = walk_files(&spike).len() - 1; // every file but the manifest itself
        assert_eq!(listed, on_disk + 1, "the manifest lists every copied file (plus ../mv.cu)");

        // Rebuilding any variant from its committed `.cu` yields the committed cubin, or else identical normalised SASS.
        let mut levels: Vec<String> = Vec::new();
        for v in &want {
            let cu = std::fs::read_to_string(vdir.join(format!("{}.cu", v.name))).unwrap();
            let dir = tempfile::tempdir().unwrap();
            let b = build_to(&nv, &cu, dir.path(), &v.name).unwrap_or_else(|e| panic!("{e}"));
            let id = compare_builds(&b.cubin, &b.sass, &std::fs::read(vdir.join(format!("{}.cubin", v.name))).unwrap(), &std::fs::read_to_string(vdir.join(format!("{}.sass", v.name))).unwrap()).unwrap();
            assert_ne!(id, Identity::Differs, "{}: the committed cubin is not the build of the committed .cu", v.name);
            levels.push(format!("{}: {id:?}", v.name));
            // A mechanical variant's `.cu` is exactly what the transform writes.
            if let Source::Wide(_) = v.source {
                assert_eq!(variant_cu(v).unwrap(), cu, "{}: the committed .cu is not the transform of its base", v.name);
            }
        }
        // A transformed source compiled twice gives the same cubin.
        let cu = std::fs::read_to_string(vdir.join("port_wide_q4_lr256.cu")).unwrap();
        assert_eq!(compile_cubin(&nv, &cu).unwrap(), compile_cubin(&nv, &cu).unwrap(), "NVRTC is not deterministic on the Wide source");

        // A1: a Wide variant is not the code of its base. Its cubin differs from the base's committed cubin, and on
        // Q4 the loop has fewer clamp selects. A static fact about the code, not a claim about speed.
        for v in want.iter().filter(|v| matches!(v.source, Source::Wide(_))) {
            let base_cubin = base_cubin_path(v).unwrap_or_else(|| panic!("{}: no base cubin", v.name));
            assert_ne!(std::fs::read(&base_cubin).unwrap(), std::fs::read(vdir.join(format!("{}.cubin", v.name))).unwrap(), "{}: the Wide cubin equals its base's: the transform changed nothing", v.name);
            if v.name == "port_wide_q4_lr160" || v.name == "port_wide_q4_lr256" || v.name == "a4_wide" {
                let sel = |sass: PathBuf, entry: &str| -> usize {
                    let fs = parse_listing(&std::fs::read_to_string(sass).unwrap()).unwrap();
                    facts(select_function(&fs, Some(entry)).unwrap(), None).unwrap().loop_.by_root.get("SEL").copied().unwrap_or(0)
                };
                let (wide_sel, base_sel) = (sel(vdir.join(format!("{}.sass", v.name)), &v.entry), sel(base_cubin.with_extension("sass"), &v.entry));
                assert!(wide_sel < base_sel, "{}: loop SEL count {wide_sel} is not below its base's {base_sel}", v.name);
                levels.push(format!("{} loop SEL {base_sel} -> {wide_sel}", v.name));
            }
        }
        println!("AT-3130 ran: {} variants complete; rebuild levels: {}", want.len(), levels.join("; "));
    }

    fn walk_files(dir: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                out.extend(walk_files(&p));
            } else {
                out.push(p);
            }
        }
        out
    }

    // ── AT-3131 (static leg): H5 against the current Q6 port, at the three Q6 picks ──────────────────
    //
    // This is the static half of AT-3131; its GPU half (bit-identical on CUDA, within section 9 on Vulkan) is in
    // `crates/axc-driver/tests/cuda_differential.rs`. It lives here, under `AXC_ENABLE_R5_STATIC_TESTS`, next to the
    // facts code it uses (W-r3-2). Gate: the candidate's gating conditions are the LDG width histogram equal to the
    // port's and no LDL/STL (design section 6, H5). Registers and instruction counts are reported, not gated.
    #[test]
    #[ignore]
    fn at_3131_h5_static_facts_at_the_q6_picks() {
        let Some(nv) = static_gate("AT-3131") else { return };
        assert!(h5_candidate_path().is_file(), "examples/r5/q6k_matvec_v14_fs.axc must exist for AT-3131");
        let candidate: String = std::fs::read_to_string(h5_candidate_path()).unwrap();
        let mut lines: Vec<String> = Vec::new();
        for p in q6_picks() {
            let port_sass = std::fs::read_to_string(p.committed("sass")).unwrap();
            let port_fs = parse_listing(&port_sass).unwrap();
            let port = facts(select_function(&port_fs, Some(&p.entry())).unwrap(), None).unwrap();
            for wide in [false, true] {
                let mut cu: String = emit_cu(&candidate, p).unwrap_or_else(|e| panic!("{e}"));
                if wide {
                    cu = wide_transform(&cu).unwrap();
                }
                let dir = tempfile::tempdir().unwrap();
                let name = format!("h5{}_{}", if wide { "_wide" } else { "" }, p.id);
                let b = build_to(&nv, &cu, dir.path(), &name).unwrap_or_else(|e| panic!("{e}"));
                let h5 = function_facts(&b.sass, &b.res, &p.entry()).unwrap();
                if !wide {
                    assert_eq!(h5.ldg, port.ldg, "{}: H5's LDG width histogram must equal the port's", p.id);
                    assert_eq!(h5.ldl_stl, 0, "{}: H5 must have no LDL/STL", p.id);
                }
                lines.push(format!("{name}: regs {:?}, total {}, loop {}, LDG {:?}, LDL+STL {}", h5.regs, h5.total, h5.loop_.n, h5.ldg, h5.ldl_stl));
            }
            lines.push(format!("port_{}: total {}, loop {}, LDG {:?}", p.id, port.total, port.loop_.n, port.ldg));
        }
        println!("AT-3131 ran (static leg):\n  {}", lines.join("\n  "));
    }
}
