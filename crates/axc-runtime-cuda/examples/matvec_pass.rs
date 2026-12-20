//! CU3 measurement harness (design `.pipeline/milestones/CU-cuda-backend.md`, section 11, stage CU3).
//!
//! Times the `.axc` ports `examples/q4k_matvec_v32.axc` and `examples/q6k_matvec_v14.axc`, compiled
//! for CUDA through the textual path (`substitute_strategy_holes` then `compile_source_cuda`, what
//! `axc compile --target cuda --strategy-value` does), on the real tensors of a GGUF file, in the way
//! the hand-written reference `axiom-llm-engine/experiments/e0_cuda/mv.cu` times its kernels:
//!
//! - every tensor is read from the GGUF unchanged into its own device buffer, padded by 256 zero bytes;
//! - x is the E0 vector `x_<K>.bin` (f32); the oracle is y in f64 from the f32 weights dequantised
//!   exactly as ggml does (`deq_q4k` / `deq_q6k` of mv.cu);
//! - every tensor is checked BEFORE any time is taken: y is filled with NaN, the kernel is launched,
//!   and the normwise error against the oracle must be at most 1e-5 with no NaN in y;
//! - one pass = one launch per tensor, back to back, in file order, between two CUDA events
//!   (`axc_runtime_cuda::bench`); `--warmup` untimed passes, then `--reps` timed ones; the reported
//!   median is the upper median.
//!
//! Resident set: like `mv` with `--classes`, passes A and B (and `--class`) load only the tensors of
//! their class; pass C loads all tensors of the list.
//!
//! Host-side problem checks (`check_matvec_problem`: K % 256 for Q4_K, K % 2048 for Q6_K) run for
//! every tensor before anything is allocated: a guarded launch returns at once with NaN and must
//! never be timed (design section 8.5).
//!
//! `--sync once|each-pass|each-pass-spin` (R5.1): the host wait structure. `each-pass-spin` waits after
//! every pass by polling `cuEventQuery` (the pairing of `mv --sync each`); `each-pass` sleeps (the
//! pairing of `mv --sync each-block`). The primitives are similar, not identical. `--q6-source FILE`
//! (R5.4) replaces the Q6_K port by a candidate that must have the port's entry point and ABI.
//!
//! This is not a test. It sets its own allocation cap of 8 GiB.
//!
//! ```text
//! AXC_ENABLE_CUDA_TESTS=1 cargo run --release -p axc-runtime-cuda --example matvec_pass -- \
//!     --model M.gguf --tensors tensors.txt --pass A|B|C --reps 21 --warmup 3 --idle require --out out.json
//! ```

use axc_codegen_cuda::{CudaCodegenOptions, CudaKernelArtifact};
use axc_driver::q6k_oracle::{check_matvec_problem, MatvecPort, MatvecProblemError, Q4KColumns, Q6RowAlignment};
use axc_runtime_cuda::cache::{cache_key, cache_load};
use axc_runtime_cuda::{
    bench, bench_sync_each_pass, bench_sync_each_pass_spin, set_process_alloc_cap, BoundKernel, BufferRange, CommandStream, CudaBenchConfig, CudaCompileOptions,
    CudaBenchResult, CudaContext, CudaContextOptions, CudaError, CudaKernel, DeviceBuffer, IdlePolicy, IdleReport,
};
use std::collections::BTreeMap;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// The harness's own allocation cap (design section 10).
const ALLOC_CAP_BYTES: u64 = 8 << 30;
/// Zero bytes after every tensor, as `mv.cu` does (the Q6_K kernel reads up to 14 bytes past a block).
const PAD_BYTES: usize = 256;
/// The y buffer of `mv.cu`: the largest M of the model, in f32.
const Y_ROWS: usize = 151_936;
/// The correctness limit: normwise `|y - yref| / |yref|` (design section 9).
const NORMWISE_LIMIT: f64 = 1e-5;
/// The host oracle against the gguf-py reference files (AT-3100).
const ORACLE_REFERENCE_LIMIT: f64 = 1e-12;

/// Everything that stops a pass.
#[derive(Debug, thiserror::Error)]
enum MatvecPassError {
    #[error("usage: {0}")]
    Usage(String),
    #[error("{what} `{path}`: {source}")]
    Io { what: &'static str, path: PathBuf, source: std::io::Error },
    #[error("tensor list: {0}")]
    TensorList(String),
    #[error("picks: {0}")]
    Picks(String),
    #[error(transparent)]
    Q6RowAlignment(Q6RowAlignment),
    #[error(transparent)]
    Q4KColumns(Q4KColumns),
    #[error("the pass selects no tensor")]
    NoTensors,
    #[error("compiling `{kernel}` (lr = {lr}, tpb = {tpb}) for CUDA: {message}")]
    Compile { kernel: &'static str, lr: u32, tpb: u32, message: String },
    #[error(transparent)]
    Cuda(#[from] CudaError),
    #[error("x vector `{path}` must hold {want} f32 values")]
    XVector { path: PathBuf, want: usize },
    #[error("gguf-py reference `{path}` for `{tensor}` is missing or does not hold {want} f64 values")]
    OracleReferenceMissing { tensor: String, path: PathBuf, want: usize },
    #[error("host oracle of `{tensor}` differs from the gguf-py reference by {rel:e} (limit 1e-12)")]
    OracleReference { tensor: String, rel: f64 },
    #[error("`{tensor}`: output row {row} is NaN; no time is taken")]
    NanOutput { tensor: String, row: usize },
    #[error("--q6-source `{path}`: {what}")]
    Q6Source { path: PathBuf, what: String },
    #[error("`{tensor}`: normwise error {err:e} exceeds 1e-5; no time is taken")]
    Inaccurate { tensor: String, err: f64 },
}

impl From<MatvecProblemError> for MatvecPassError {
    fn from(e: MatvecProblemError) -> Self {
        match e {
            MatvecProblemError::Q4KColumns(e) => MatvecPassError::Q4KColumns(e),
            MatvecProblemError::Q6RowAlignment(e) => MatvecPassError::Q6RowAlignment(e),
        }
    }
}

/// How the host waits between passes (R5.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyncMode {
    /// One wait after the warm-up passes and one after the timed ones (the pre-registered structure).
    Once,
    /// A sleeping wait after every pass.
    EachPass,
    /// A spinning wait (`cuEventQuery`) after every pass.
    EachPassSpin,
}

impl SyncMode {
    fn parse(s: &str) -> Option<SyncMode> {
        match s {
            "once" => Some(SyncMode::Once),
            "each-pass" => Some(SyncMode::EachPass),
            "each-pass-spin" => Some(SyncMode::EachPassSpin),
            _ => None,
        }
    }
    /// The string of the JSON `"sync"` field.
    fn as_str(self) -> &'static str {
        match self {
            SyncMode::Once => "once",
            SyncMode::EachPass => "each-pass",
            SyncMode::EachPassSpin => "each-pass-spin",
        }
    }
}

/// The stream's host-wait counters, or their difference over one benchmark call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct HostWaits {
    total: u64,
    spin: u64,
    event_queries: u64,
}

impl HostWaits {
    fn of(s: &CommandStream) -> HostWaits {
        HostWaits { total: s.completed_wait_count(), spin: s.completed_spin_wait_count(), event_queries: s.event_query_count() }
    }
    fn since(self, before: HostWaits) -> HostWaits {
        HostWaits {
            total: self.total - before.total,
            spin: self.spin - before.spin,
            event_queries: self.event_queries - before.event_queries,
        }
    }
    fn json(self) -> serde_json::Value {
        serde_json::json!({"total": self.total, "spin": self.spin, "event_queries": self.event_queries})
    }
}

/// GGUF quantisation type of a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Quant {
    Q4K,
    Q6K,
}

impl Quant {
    fn block_bytes(self) -> usize {
        match self {
            Quant::Q4K => 144,
            Quant::Q6K => 210,
        }
    }
    fn port(self) -> MatvecPort {
        match self {
            Quant::Q4K => MatvecPort::Q4K,
            Quant::Q6K => MatvecPort::Q6K,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Quant::Q4K => "Q4_K",
            Quant::Q6K => "Q6_K",
        }
    }
    fn example_file(self) -> &'static str {
        match self {
            Quant::Q4K => "q4k_matvec_v32.axc",
            Quant::Q6K => "q6k_matvec_v14.axc",
        }
    }
    fn kernel(self) -> &'static str {
        match self {
            Quant::Q4K => "q4k_matvec_v32",
            Quant::Q6K => "q6k_matvec_v14",
        }
    }
    /// The `mv.cu` variant family this port is the `.axc` form of.
    fn family(self) -> &'static str {
        match self {
            Quant::Q4K => "q4_v32",
            Quant::Q6K => "q6_v14",
        }
    }
}

/// A class of tensors. Written M first everywhere (`Q4_K:12288:4096` is M = 12288, K = 4096).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Class {
    quant: Quant,
    m: usize,
    k: usize,
}

impl Class {
    fn key(&self) -> String {
        format!("{}:{}:{}", self.quant.label(), self.m, self.k)
    }
}

/// Parse `Q4_K:M:K`.
fn parse_class(s: &str) -> Option<Class> {
    let mut it = s.split(':');
    let quant = match it.next()? {
        "Q4_K" => Quant::Q4K,
        "Q6_K" => Quant::Q6K,
        _ => return None,
    };
    let m: usize = it.next()?.parse().ok()?;
    let k: usize = it.next()?.parse().ok()?;
    if it.next().is_some() {
        return None;
    }
    Some(Class { quant, m, k })
}

/// One line of E0's `tensors.txt`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TensorEntry {
    name: String,
    class: Class,
    offset: u64,
    bytes: usize,
}

/// Parse `tensors.txt`: `name type K M offset bytes` per line. **K comes before M** in this file.
fn parse_tensor_list(text: &str) -> Result<Vec<TensorEntry>, MatvecPassError> {
    let mut out: Vec<TensorEntry> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |what: &str| MatvecPassError::TensorList(format!("line {}: {what}: `{line}`", i + 1));
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() != 6 {
            return Err(bad("expected `name type K M offset bytes`"));
        }
        let quant = match f[1] {
            "Q4_K" => Quant::Q4K,
            "Q6_K" => Quant::Q6K,
            _ => return Err(bad("type must be Q4_K or Q6_K")),
        };
        let k: usize = f[2].parse().map_err(|_| bad("K is not a number"))?;
        let m: usize = f[3].parse().map_err(|_| bad("M is not a number"))?;
        let offset: u64 = f[4].parse().map_err(|_| bad("offset is not a number"))?;
        let bytes: usize = f[5].parse().map_err(|_| bad("bytes is not a number"))?;
        let want: Option<usize> = m.checked_mul(k / 256).and_then(|b| b.checked_mul(quant.block_bytes()));
        if want != Some(bytes) {
            return Err(bad("bytes is not M * (K / 256) * block size"));
        }
        out.push(TensorEntry { name: f[0].to_owned(), class: Class { quant, m, k }, offset, bytes });
    }
    Ok(out)
}

/// The `@strategy` values of one port instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Geometry {
    /// Lanes per row.
    lr: u32,
    /// Rows per CUDA block: BD / LR.
    tpb: u32,
}

impl Geometry {
    fn block(&self) -> u32 {
        self.lr * self.tpb
    }
}

/// Map an `mv.cu` variant name `q4_v32_lrL_r1_x32_bdB` / `q6_v14_lrL_r1_x32_bdB` to the port's
/// geometry: LR = L, TPB = B / L. `B % L != 0`, another family, or a family that does not match the
/// class's type is an error.
fn geometry_from_variant(quant: Quant, name: &str) -> Result<Geometry, MatvecPassError> {
    let bad = |why: &str| MatvecPassError::Picks(format!("variant `{name}` for a {} class: {why}", quant.label()));
    let rest: &str = name
        .strip_prefix(quant.family())
        .and_then(|r| r.strip_prefix("_lr"))
        .ok_or_else(|| bad("the name must be of the family the port implements"))?;
    let (l, rest) = rest.split_once("_r1_x32_bd").ok_or_else(|| bad("expected `_lrL_r1_x32_bdB`"))?;
    let lr: u32 = l.parse().map_err(|_| bad("L is not a number"))?;
    let bd: u32 = rest.parse().map_err(|_| bad("B is not a number"))?;
    if lr == 0 || !lr.is_multiple_of(32) {
        return Err(bad("L must be a positive multiple of 32"));
    }
    if bd == 0 || !bd.is_multiple_of(lr) {
        return Err(bad("B must be a positive multiple of L"));
    }
    Ok(Geometry { lr, tpb: bd / lr })
}

/// Parse a picks file: `Q4_K:M:K variant` per line.
fn parse_picks(text: &str) -> Result<BTreeMap<Class, (String, Geometry)>, MatvecPassError> {
    let mut out: BTreeMap<Class, (String, Geometry)> = BTreeMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        if f.len() != 2 {
            return Err(MatvecPassError::Picks(format!("expected `TYPE:M:K variant`: `{line}`")));
        }
        let class: Class = parse_class(f[0]).ok_or_else(|| MatvecPassError::Picks(format!("bad class `{}`", f[0])))?;
        let g: Geometry = geometry_from_variant(class.quant, f[1])?;
        out.insert(class, (f[1].to_owned(), g));
    }
    Ok(out)
}

/// What to run.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PassSpec {
    /// Pass A: Q4_K 12288x4096, LR = 160, BD = 160 (`q4_v32_lr160_r1_x32_bd160`).
    A,
    /// Pass B: Q6_K 4096x12288, LR = 384, BD = 384 (`q6_v14_lr384_r1_x32_bd384`).
    B,
    /// Pass C: every tensor of the list in file order, per class the geometry of the picks file.
    C,
    /// One class with the geometry of the picks file (the five ungated classes).
    Class(Class),
}

const PASS_A: (Class, &str) = (Class { quant: Quant::Q4K, m: 12288, k: 4096 }, "q4_v32_lr160_r1_x32_bd160");
const PASS_B: (Class, &str) = (Class { quant: Quant::Q6K, m: 4096, k: 12288 }, "q6_v14_lr384_r1_x32_bd384");

/// The tensors of a pass (file order) and the variant and geometry of each class in it.
#[allow(clippy::type_complexity)] // one return value, used once
fn select(
    spec: &PassSpec,
    all: &[TensorEntry],
    picks: Option<&BTreeMap<Class, (String, Geometry)>>,
) -> Result<(Vec<TensorEntry>, BTreeMap<Class, (String, Geometry)>), MatvecPassError> {
    let fixed = |(class, name): (Class, &str)| -> Result<_, MatvecPassError> {
        let g = geometry_from_variant(class.quant, name)?;
        let t: Vec<TensorEntry> = all.iter().filter(|t| t.class == class).cloned().collect();
        Ok((t, BTreeMap::from([(class, (name.to_owned(), g))])))
    };
    let need_picks = || picks.ok_or_else(|| MatvecPassError::Picks("this pass needs a picks file".to_owned()));
    let (tensors, geo) = match spec {
        PassSpec::A => fixed(PASS_A)?,
        PassSpec::B => fixed(PASS_B)?,
        PassSpec::Class(c) => {
            let p = need_picks()?.get(c).ok_or_else(|| MatvecPassError::Picks(format!("no pick for {}", c.key())))?;
            let t: Vec<TensorEntry> = all.iter().filter(|t| t.class == *c).cloned().collect();
            (t, BTreeMap::from([(*c, p.clone())]))
        }
        PassSpec::C => {
            let picks = need_picks()?;
            let mut geo = BTreeMap::new();
            for t in all {
                let p = picks.get(&t.class).ok_or_else(|| MatvecPassError::Picks(format!("no pick for {}", t.class.key())))?;
                geo.insert(t.class, p.clone());
            }
            (all.to_vec(), geo)
        }
    };
    if tensors.is_empty() {
        return Err(MatvecPassError::NoTensors);
    }
    Ok((tensors, geo))
}

/// The host-side problem checks for every tensor of the pass, before anything is allocated.
fn check_problems(tensors: &[TensorEntry]) -> Result<(), MatvecPassError> {
    for t in tensors {
        check_matvec_problem(t.class.quant.port(), t.class.k)?;
    }
    Ok(())
}

/// Workgroups of one launch: `ceil(M / tpb)`, which is `mv.cu`'s `nblocks(M * LR, BD)`.
fn groups(m: usize, g: Geometry) -> u32 {
    m.div_ceil(g.tpb as usize) as u32
}

// ── Host dequantisation for the oracle: f32 weights exactly as ggml computes them (mv.cu:689-722) ──

fn f16_at(b: &[u8], at: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[at], b[at + 1]])).to_f32()
}

fn deq_q4k(b: &[u8], y: &mut [f32; 256]) {
    let (d, mn) = (f16_at(b, 0), f16_at(b, 2));
    let sc: &[u8] = &b[4..16];
    let mut q: &[u8] = &b[16..144];
    let mut is: usize = 0;
    for j in (0..256).step_by(64) {
        for h in 0..2usize {
            let (s, m): (u8, u8) = if is < 4 {
                (sc[is] & 63, sc[is + 4] & 63)
            } else {
                ((sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4), (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4))
            };
            let (d1, m1): (f32, f32) = (d * f32::from(s), mn * f32::from(m));
            for l in 0..32usize {
                let code: u8 = if h == 1 { q[l] >> 4 } else { q[l] & 0xF };
                y[j + 32 * h + l] = d1 * f32::from(code) - m1;
            }
            is += 1;
        }
        q = &q[32..];
    }
}

fn deq_q6k(b: &[u8], y: &mut [f32; 256]) {
    let d: f32 = f16_at(b, 208);
    for half in 0..2usize {
        let n: usize = 128 * half;
        let ql: &[u8] = &b[64 * half..];
        let qh: &[u8] = &b[128 + 32 * half..];
        let sc: &[u8] = &b[192 + 8 * half..];
        for l in 0..32usize {
            let is: usize = l / 16;
            let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
            let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
            // C evaluates `d * sc * q` left to right in float: (d * sc) * q.
            y[n + l] = d * f32::from(sc[is] as i8) * f32::from(q1);
            y[n + l + 32] = d * f32::from(sc[is + 2] as i8) * f32::from(q2);
            y[n + l + 64] = d * f32::from(sc[is + 4] as i8) * f32::from(q3);
            y[n + l + 96] = d * f32::from(sc[is + 6] as i8) * f32::from(q4);
        }
    }
}

/// y = W x in f64, from the f32 weights, one value per row.
fn oracle(class: Class, weights: &[u8], x: &[f32]) -> Vec<f64> {
    let (bs, bpr) = (class.quant.block_bytes(), class.k / 256);
    let mut y: Vec<f64> = vec![0.0; class.m];
    let threads: usize = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let chunk: usize = class.m.div_ceil(threads).max(1);
    std::thread::scope(|s| {
        for (ci, ys) in y.chunks_mut(chunk).enumerate() {
            s.spawn(move || {
                let mut w = [0f32; 256];
                for (ri, out) in ys.iter_mut().enumerate() {
                    let r: usize = ci * chunk + ri;
                    let mut acc: f64 = 0.0;
                    for b in 0..bpr {
                        let p: &[u8] = &weights[(r * bpr + b) * bs..][..bs];
                        match class.quant {
                            Quant::Q4K => deq_q4k(p, &mut w),
                            Quant::Q6K => deq_q6k(p, &mut w),
                        }
                        for (wk, xk) in w.iter().zip(&x[256 * b..256 * b + 256]) {
                            acc += f64::from(*wk) * f64::from(*xk);
                        }
                    }
                    *out = acc;
                }
            });
        }
    });
    y
}

/// Normwise relative error `|y - yref|_2 / |yref|_2`.
fn normwise(y: impl Iterator<Item = f64>, yref: &[f64]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in y.zip(yref) {
        num += (a - b) * (a - b);
        den += b * b;
    }
    (num / den).sqrt()
}

// ── Command line ──────────────────────────────────────────────────────────────────────────────────

struct Args {
    model: PathBuf,
    tensors: PathBuf,
    spec: PassSpec,
    reps: u32,
    warmup: u32,
    idle: IdlePolicy,
    out: Option<PathBuf>,
    picks: PathBuf,
    refdir: PathBuf,
    dump_dir: Option<PathBuf>,
    /// The host wait structure (a post-hoc control unless `Once`, the pre-registered structure).
    sync: SyncMode,
    /// A replacement for `examples/q6k_matvec_v14.axc` (R5.4).
    q6_source: Option<PathBuf>,
}

const USAGE: &str = "matvec_pass --model GGUF --tensors tensors.txt (--pass A|B|C | --class TYPE:M:K) \
[--reps 21] [--warmup 3] [--idle require|record|ignore] [--idle-wait SECS] [--out FILE.json] \
[--picks picks.txt] [--ref DIR] [--dump-dir DIR] [--sync once|each-pass|each-pass-spin] [--q6-source FILE]";

fn parse_args(argv: &[String]) -> Result<Args, MatvecPassError> {
    let usage = |m: &str| MatvecPassError::Usage(format!("{m}\n{USAGE}"));
    let (mut model, mut tensors, mut spec, mut out, mut picks, mut refdir, mut dump_dir) = (None, None, None, None, None, None, None);
    let (mut reps, mut warmup, mut idle_name, mut idle_wait) = (21u32, 3u32, "require".to_owned(), 600u32);
    let mut sync = SyncMode::Once;
    let mut q6_source: Option<PathBuf> = None;
    let mut it = argv.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| usage(&format!("{a} needs a value")));
        match a.as_str() {
            "--model" => model = Some(PathBuf::from(val()?)),
            "--tensors" => tensors = Some(PathBuf::from(val()?)),
            "--pass" => {
                spec = Some(match val()?.as_str() {
                    "A" => PassSpec::A,
                    "B" => PassSpec::B,
                    "C" => PassSpec::C,
                    other => return Err(usage(&format!("unknown pass `{other}`"))),
                })
            }
            "--class" => {
                let v = val()?;
                spec = Some(PassSpec::Class(parse_class(&v).ok_or_else(|| usage(&format!("bad class `{v}`")))?));
            }
            "--reps" => reps = val()?.parse().map_err(|_| usage("--reps needs a number"))?,
            "--warmup" => warmup = val()?.parse().map_err(|_| usage("--warmup needs a number"))?,
            "--idle" => idle_name = val()?,
            "--idle-wait" => idle_wait = val()?.parse().map_err(|_| usage("--idle-wait needs seconds"))?,
            "--out" => out = Some(PathBuf::from(val()?)),
            "--picks" => picks = Some(PathBuf::from(val()?)),
            "--ref" => refdir = Some(PathBuf::from(val()?)),
            "--dump-dir" => dump_dir = Some(PathBuf::from(val()?)),
            "--sync" => {
                let v = val()?;
                sync = SyncMode::parse(&v).ok_or_else(|| usage(&format!("unknown sync mode `{v}`")))?;
            }
            "--q6-source" => q6_source = Some(PathBuf::from(val()?)),
            other => return Err(usage(&format!("unknown option `{other}`"))),
        }
    }
    let idle = match idle_name.as_str() {
        "require" => IdlePolicy::Require { wait_secs: idle_wait },
        "record" => IdlePolicy::Record,
        "ignore" => IdlePolicy::Ignore,
        other => return Err(usage(&format!("unknown idle policy `{other}`"))),
    };
    if reps == 0 {
        return Err(usage("--reps must be at least 1"));
    }
    if let Some(p) = &q6_source {
        if !p.is_file() {
            return Err(MatvecPassError::Q6Source { path: p.clone(), what: "no such file".to_owned() });
        }
    }
    let tensors: PathBuf = tensors.ok_or_else(|| usage("--tensors is required"))?;
    // Defaults: the engine copy, next to tensors.txt (experiments/e0_cuda).
    let e0_cuda: PathBuf = tensors.parent().map(Path::to_path_buf).unwrap_or_default();
    Ok(Args {
        model: model.ok_or_else(|| usage("--model is required"))?,
        spec: spec.ok_or_else(|| usage("--pass or --class is required"))?,
        reps,
        warmup,
        idle,
        out,
        picks: picks.unwrap_or_else(|| e0_cuda.join("results").join("picks_x32.txt")),
        refdir: refdir.unwrap_or_else(|| e0_cuda.join("..").join("e0").join("results").join("ref")),
        dump_dir,
        sync,
        q6_source,
        tensors,
    })
}

// ── The run ───────────────────────────────────────────────────────────────────────────────────────

fn read_text(what: &'static str, path: &Path) -> Result<String, MatvecPassError> {
    std::fs::read_to_string(path).map_err(|source| MatvecPassError::Io { what, path: path.to_owned(), source })
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Compile `text` (an example's source) at geometry `g` through the textual path.
fn compile_port(quant: Quant, text: &str, g: Geometry) -> Result<CudaKernelArtifact, MatvecPassError> {
    let holes: BTreeMap<String, i64> = BTreeMap::from([("lr".to_owned(), i64::from(g.lr)), ("tpb".to_owned(), i64::from(g.tpb))]);
    let src: String = axc_driver::substitute_strategy_holes(text, &holes);
    axc_driver::compile_source_cuda(&src, Some(quant.kernel()), &CudaCodegenOptions::default())
        .map_err(|e| MatvecPassError::Compile { kernel: quant.kernel(), lr: g.lr, tpb: g.tpb, message: e.to_string() })
}

/// A binding plan without its source spans: a candidate's header comments shift every byte offset, and
/// a position in the file is not part of the host-visible ABI.
fn plan_key(plan: &axc_hir::ParamBindingPlan) -> String {
    let bufs: Vec<String> = plan.buffers.iter().map(|b| format!("{}:{:?}:{}:{}", b.name, b.ty, b.position, b.buffer_position)).collect();
    let scalars: Vec<String> = plan.scalars.iter().map(|x| format!("{}:{:?}:{}:{}:{}", x.name, x.ty, x.offset, x.member_index, x.position)).collect();
    format!("buffers {bufs:?} scalars {scalars:?} push_constant_bytes {}", plan.push_constant_total_bytes)
}

/// A candidate source is only usable in place of the port when the host side cannot tell them apart: the same
/// entry point, parameter order, binding plan (names, types, positions, push-constant offsets; not source spans),
/// vector-buffer set, workgroup size and shared-memory size. (`@subgroup_size` is not in the sidecar meta, so it
/// is not compared here.) Each check has its own message.
fn check_same_abi(path: &Path, candidate: &CudaKernelArtifact, port: &CudaKernelArtifact) -> Result<(), MatvecPassError> {
    let bad = |what: String| MatvecPassError::Q6Source { path: path.to_owned(), what };
    let (c, p) = (&candidate.meta, &port.meta);
    if c.entry_point != p.entry_point {
        return Err(bad(format!("entry point `{}` differs from the port's `{}`", c.entry_point, p.entry_point)));
    }
    if c.param_order != p.param_order {
        return Err(bad("parameter order differs from the port's".to_owned()));
    }
    if plan_key(&c.binding_plan) != plan_key(&p.binding_plan) {
        return Err(bad("binding plan (names, types, positions or push-constant offsets) differs from the port's".to_owned()));
    }
    if c.vector_buffers != p.vector_buffers {
        return Err(bad("vector-buffer set differs from the port's".to_owned()));
    }
    if c.workgroup_size != p.workgroup_size {
        return Err(bad(format!("workgroup size {:?} differs from the port's {:?}", c.workgroup_size, p.workgroup_size)));
    }
    if c.shared_memory_bytes != p.shared_memory_bytes {
        return Err(bad(format!("shared memory {} bytes differs from the port's {}", c.shared_memory_bytes, p.shared_memory_bytes)));
    }
    Ok(())
}

/// Emit CUDA C for one port instance through the textual path. A `--q6-source` file replaces the Q6_K
/// port's text after its ABI has been checked against the port's at the same geometry.
fn emit(quant: Quant, g: Geometry, q6_source: Option<&Path>) -> Result<CudaKernelArtifact, MatvecPassError> {
    let path: PathBuf = repo_root().join("examples").join(quant.example_file());
    let port: CudaKernelArtifact = compile_port(quant, &read_text("example", &path)?, g)?;
    match (quant, q6_source) {
        (Quant::Q6K, Some(file)) => {
            // A candidate that does not compile, or has no kernel of the port's name, is not the port.
            let candidate: CudaKernelArtifact = compile_port(quant, &read_text("--q6-source", file)?, g)
                .map_err(|e| MatvecPassError::Q6Source { path: file.to_owned(), what: e.to_string() })?;
            check_same_abi(file, &candidate, &port)?;
            Ok(candidate)
        }
        _ => Ok(port),
    }
}

/// The xxh3-128 of an emitted `.cu` text, 32 hex digits: ties a result to the exact source it timed.
fn cu_xxh3(source: &str) -> String {
    format!("{:032x}", xxhash_rust::xxh3::xxh3_128(source.as_bytes()))
}

/// Push-constant blob with `m` and `k` at their std430 offsets.
fn push_constants(kernel: &CudaKernel, m: usize, k: usize) -> Vec<u8> {
    let plan = &kernel.meta().binding_plan;
    let mut blob: Vec<u8> = vec![0; plan.push_constant_total_bytes as usize];
    for (name, v) in [("m", m as u32), ("k", k as u32)] {
        let s = plan.scalars.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("the port has a scalar `{name}`"));
        blob[s.offset as usize..s.offset as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    blob
}

struct Loaded {
    entry: TensorEntry,
    /// Kept alive for the bound kernel.
    _dev: DeviceBuffer,
    bound: BoundKernel,
    groups: [u32; 3],
    push: Vec<u8>,
    yref: Vec<f64>,
    err: f64,
}

fn idle_json(r: &Option<IdleReport>) -> serde_json::Value {
    match r {
        None => serde_json::Value::Null,
        Some(r) => serde_json::json!({
            "nvml_available": r.nvml_available,
            "other_compute_pids": r.other_compute_pids,
            "graphics_pids": r.graphics_pids,
            "util_samples": r.util_samples,
            "idle": r.is_idle(),
        }),
    }
}

fn run(args: &Args) -> Result<serde_json::Value, MatvecPassError> {
    let all: Vec<TensorEntry> = parse_tensor_list(&read_text("tensor list", &args.tensors)?)?;
    let picks = match args.spec {
        PassSpec::A | PassSpec::B => None,
        _ => Some(parse_picks(&read_text("picks", &args.picks)?)?),
    };
    let (tensors, geo) = select(&args.spec, &all, picks.as_ref())?;
    // Before anything is allocated: a tensor whose K the port guards against is a hard error.
    check_problems(&tensors)?;

    set_process_alloc_cap(ALLOC_CAP_BYTES);
    let cache_dir: Option<PathBuf> = args.dump_dir.clone();
    let ctx = CudaContext::new(CudaContextOptions { cubin_cache_dir: cache_dir.clone(), ..CudaContextOptions::default() })?;
    let info = ctx.device_info().clone();
    let mut stream: CommandStream = ctx.command_stream()?;
    let copts = CudaCompileOptions::default();

    // Kernels: one per (port, geometry).
    let mut kernels: BTreeMap<(Quant, Geometry), CudaKernel> = BTreeMap::new();
    let mut cu_hashes: BTreeMap<(Quant, Geometry), String> = BTreeMap::new();
    let mut kernel_json: Vec<serde_json::Value> = Vec::new();
    for (class, (variant, g)) in &geo {
        if let std::collections::btree_map::Entry::Vacant(slot) = kernels.entry((class.quant, *g)) {
            let art: CudaKernelArtifact = emit(class.quant, *g, args.q6_source.as_deref())?;
            cu_hashes.insert((class.quant, *g), cu_xxh3(&art.source));
            let kernel: CudaKernel = ctx.load_kernel(&art, &copts)?;
            if let Some(dir) = &args.dump_dir {
                let stem: String = format!("{}_lr{}_bd{}", class.quant.kernel(), g.lr, g.block());
                let io = |what, path: PathBuf| move |source| MatvecPassError::Io { what, path, source };
                std::fs::write(dir.join(format!("{stem}.cu")), &art.source).map_err(io("dump", dir.join(&stem)))?;
                let key: u128 = cache_key(&art.source, &copts, kernel.image(), info.nvrtc_version, info.driver_version);
                if let Some(image) = cache_load(dir, key) {
                    std::fs::write(dir.join(format!("{stem}.cubin")), image).map_err(io("dump", dir.join(&stem)))?;
                }
            }
            slot.insert(kernel);
        }
        let k: &CudaKernel = &kernels[&(class.quant, *g)];
        kernel_json.push(kernel_entry_json(*class, variant, *g, k.meta().source_hash, &format!("{:?}", k.image()), &cu_hashes[&(class.quant, *g)]));
    }

    // x: the vectors of the E0 experiments, one per K. y: one buffer, as in mv.cu.
    let mut xhost: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut xdev: BTreeMap<usize, DeviceBuffer> = BTreeMap::new();
    for t in &tensors {
        let k: usize = t.class.k;
        if xhost.contains_key(&k) {
            continue;
        }
        let path: PathBuf = args.refdir.join(format!("x_{k}.bin"));
        let raw: Vec<u8> = std::fs::read(&path).map_err(|source| MatvecPassError::Io { what: "x vector", path: path.clone(), source })?;
        if raw.len() != k * 4 {
            return Err(MatvecPassError::XVector { path, want: k });
        }
        let d: DeviceBuffer = ctx.alloc(raw.len() as u64)?;
        stream.write(&d, 0, &raw)?;
        xhost.insert(k, raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
        xdev.insert(k, d);
    }
    let y: DeviceBuffer = ctx.alloc((Y_ROWS * 4) as u64)?;
    stream.submit_and_wait()?;

    // Load every tensor unchanged into its own padded buffer, and compute its oracle.
    let t_load = std::time::Instant::now();
    let model = std::fs::File::open(&args.model).map_err(|source| MatvecPassError::Io { what: "model", path: args.model.clone(), source })?;
    let mut loaded: Vec<Loaded> = Vec::with_capacity(tensors.len());
    let mut total_bytes: u64 = 0;
    let mut buf: Vec<u8> = Vec::new();
    for t in &tensors {
        buf.clear();
        buf.resize(t.bytes + PAD_BYTES, 0);
        model
            .read_exact_at(&mut buf[..t.bytes], t.offset)
            .map_err(|source| MatvecPassError::Io { what: "model read", path: args.model.clone(), source })?;
        let dev: DeviceBuffer = ctx.alloc(buf.len() as u64)?;
        stream.write(&dev, 0, &buf)?;
        stream.submit_and_wait()?;
        let yref: Vec<f64> = oracle(t.class, &buf[..t.bytes], &xhost[&t.class.k]);
        let g: Geometry = geo[&t.class].1;
        let kernel: &CudaKernel = &kernels[&(t.class.quant, g)];
        let bound: BoundKernel =
            kernel.bind(&[BufferRange::whole(&dev), BufferRange::whole(&xdev[&t.class.k]), BufferRange::whole(&y)])?;
        loaded.push(Loaded {
            entry: t.clone(),
            _dev: dev,
            bound,
            groups: [groups(t.class.m, g), 1, 1],
            push: push_constants(kernel, t.class.m, t.class.k),
            yref,
            err: f64::NAN,
        });
        total_bytes += t.bytes as u64;
    }
    eprintln!(
        "loaded {} tensors, {} bytes, oracle done in {:.1} s",
        loaded.len(),
        total_bytes,
        t_load.elapsed().as_secs_f64()
    );

    // The host oracle of the first tensor of each class against the gguf-py reference of E0.
    let mut oracle_checks: Vec<serde_json::Value> = Vec::new();
    let mut seen: Vec<Class> = Vec::new();
    for l in &loaded {
        let c: Class = l.entry.class;
        if seen.contains(&c) {
            continue;
        }
        seen.push(c);
        let path: PathBuf = args.refdir.join(format!("yref_{}_{}x{}.bin", c.quant.label(), c.m, c.k));
        match std::fs::read(&path) {
            Ok(raw) if raw.len() == c.m * 8 => {
                let r: Vec<f64> = raw.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes"))).collect();
                let rel: f64 = normwise(l.yref.iter().copied(), &r);
                oracle_checks.push(serde_json::json!({"tensor": l.entry.name, "class": c.key(), "rel_diff_vs_gguf_py": rel}));
                // `!(rel <= limit)` also refuses NaN.
                if rel.is_nan() || rel > ORACLE_REFERENCE_LIMIT {
                    return Err(MatvecPassError::OracleReference { tensor: l.entry.name.clone(), rel });
                }
            }
            // A missing or short reference fails the run (AT-3100): the check must not be skippable.
            _ => return Err(MatvecPassError::OracleReferenceMissing { tensor: l.entry.name.clone(), path, want: c.m }),
        }
    }

    // Correctness of every tensor BEFORE any time is taken. y is NaN first, so an unwritten row fails.
    let nan_fill: Vec<u8> = vec![0xFF; Y_ROWS * 4];
    let mut yraw: Vec<u8> = vec![0; Y_ROWS * 4];
    for l in &mut loaded {
        let m: usize = l.entry.class.m;
        stream.write(&y, 0, &nan_fill[..m * 4])?;
        stream.dispatch(&l.bound, l.groups, &l.push)?;
        stream.read(&y, 0, &mut yraw[..m * 4])?;
        let yv = || yraw[..m * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        if let Some(row) = yv().position(f32::is_nan) {
            return Err(MatvecPassError::NanOutput { tensor: l.entry.name.clone(), row });
        }
        l.err = normwise(yv().map(f64::from), &l.yref);
        if l.err.is_nan() || l.err > NORMWISE_LIMIT {
            return Err(MatvecPassError::Inaccurate { tensor: l.entry.name.clone(), err: l.err });
        }
    }
    let err_max: f64 = loaded.iter().map(|l| l.err).fold(0.0, f64::max);
    eprintln!("checked {} tensors against the f64 oracle: worst normwise error {err_max:.3e}", loaded.len());

    // Timing: one launch per tensor, back to back, in file order, between two events.
    let plan: Vec<(&BoundKernel, [u32; 3], &[u8])> = loaded.iter().map(|l| (&l.bound, l.groups, l.push.as_slice())).collect();
    let cfg = CudaBenchConfig { warmup_passes: args.warmup, timed_passes: args.reps, idle: args.idle };
    let waits_before: HostWaits = HostWaits::of(&stream);
    let res = match args.sync {
        SyncMode::Once => bench(&mut stream, &plan, &cfg)?,
        SyncMode::EachPass => bench_sync_each_pass(&mut stream, &plan, &cfg)?,
        SyncMode::EachPassSpin => bench_sync_each_pass_spin(&mut stream, &plan, &cfg)?,
    };
    let host_waits: HostWaits = HostWaits::of(&stream).since(waits_before);

    let mut per_class: BTreeMap<String, (usize, u64, f64)> = BTreeMap::new();
    for l in &loaded {
        let e = per_class.entry(l.entry.class.key()).or_insert((0, 0, 0.0));
        e.0 += 1;
        e.1 += l.entry.bytes as u64;
        e.2 = e.2.max(l.err);
    }
    let classes: Vec<serde_json::Value> = per_class
        .iter()
        .map(|(k, (n, b, e))| serde_json::json!({"class": k, "tensors": n, "bytes": b, "err_max": e}))
        .collect();
    let pass_name: String = match &args.spec {
        PassSpec::A => "A".to_owned(),
        PassSpec::B => "B".to_owned(),
        PassSpec::C => "C".to_owned(),
        PassSpec::Class(c) => format!("class {}", c.key()),
    };
    Ok(result_json(&ResultInputs {
        pass_name,
        tensors: loaded.len(),
        total_bytes,
        resident_bytes: axc_runtime_cuda::process_live_alloc_bytes(),
        kernel_json,
        classes,
        err_max,
        tensor_errors: loaded.iter().map(|l| (l.entry.name.clone(), l.err)).collect(),
        oracle_checks,
        sync: args.sync,
        warmup: args.warmup,
        res: &res,
        host_waits,
        idle_policy: format!("{:?}", args.idle),
        device: serde_json::json!({
            "name": info.name, "compute_capability": [info.compute_capability.0, info.compute_capability.1],
            "driver_version": info.driver_version, "nvrtc_version": [info.nvrtc_version.0, info.nvrtc_version.1],
            "nvrtc_path": info.nvrtc_path, "sm_count": info.sm_count,
        }),
        fmad: copts.fmad,
        q6_source: args.q6_source.as_deref(),
    }))
}

/// One entry of the result's `kernels` array.
fn kernel_entry_json(class: Class, variant: &str, g: Geometry, source_hash: u64, image: &str, cu_xxh3: &str) -> serde_json::Value {
    serde_json::json!({
        "class": class.key(), "mv_variant": variant, "kernel": class.quant.kernel(), "lr": g.lr, "tpb": g.tpb,
        "block": g.block(), "source_hash": format!("{source_hash:016x}"), "image": image, "cu_xxh3": cu_xxh3,
    })
}

/// Everything the result JSON is made of, as plain data (so a host-only test can build it).
struct ResultInputs<'a> {
    pass_name: String,
    tensors: usize,
    total_bytes: u64,
    resident_bytes: u64,
    kernel_json: Vec<serde_json::Value>,
    classes: Vec<serde_json::Value>,
    err_max: f64,
    tensor_errors: Vec<(String, f64)>,
    oracle_checks: Vec<serde_json::Value>,
    sync: SyncMode,
    warmup: u32,
    res: &'a CudaBenchResult,
    host_waits: HostWaits,
    idle_policy: String,
    device: serde_json::Value,
    fmad: bool,
    q6_source: Option<&'a Path>,
}

/// The result line. The keys the pinned harness wrote keep their names and values; `host_waits`,
/// the per-kernel `cu_xxh3` and (only with `--q6-source`) `q6_source` are additions.
fn result_json(i: &ResultInputs<'_>) -> serde_json::Value {
    let ms = |ns: u64| ns as f64 / 1e6;
    let gbps = |ns: u64| i.total_bytes as f64 / 1e6 / ms(ns);
    let mut v = serde_json::json!({
        "exp": "cu3_matvec_pass",
        "side": "axc",
        "pass": i.pass_name,
        "tensors": i.tensors,
        "bytes": i.total_bytes,
        "resident_bytes": i.resident_bytes,
        "alloc_cap_bytes": ALLOC_CAP_BYTES,
        "kernels": i.kernel_json,
        "classes": i.classes,
        "err_max": i.err_max,
        "err_limit": NORMWISE_LIMIT,
        "tensor_errors": i.tensor_errors.iter().map(|(n, e)| serde_json::json!([n, e])).collect::<Vec<_>>(),
        "oracle_checks": i.oracle_checks,
        "sync": i.sync.as_str(),
        "host_waits": i.host_waits.json(),
        "warmup": i.warmup,
        "samples": i.res.pass_ns.len(),
        "pass_ns": i.res.pass_ns,
        "event_ms_median": ms(i.res.median_ns),
        "event_ms_best": ms(i.res.min_ns),
        "event_ms_worst": ms(i.res.max_ns),
        "gbps_median": gbps(i.res.median_ns),
        "gbps_best": gbps(i.res.min_ns),
        "gbps_worst": gbps(i.res.max_ns),
        "median": "upper (sorted[n / 2])",
        "idle_policy": i.idle_policy,
        "idle_before": idle_json(&i.res.idle_before),
        "idle_after": idle_json(&i.res.idle_after),
        "device": i.device,
        "fmad": i.fmad,
    });
    if let (Some(p), Some(o)) = (i.q6_source, v.as_object_mut()) {
        o.insert("q6_source".to_owned(), serde_json::json!(p.to_string_lossy()));
    }
    v
}

fn main() -> std::process::ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args: Args = match parse_args(&argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return std::process::ExitCode::from(2);
        }
    };
    if let Some(d) = &args.dump_dir {
        if let Err(e) = std::fs::create_dir_all(d) {
            eprintln!("cannot create {d:?}: {e}");
            return std::process::ExitCode::from(2);
        }
    }
    match run(&args) {
        Ok(v) => {
            let line: String = v.to_string();
            println!("{line}");
            if let Some(out) = &args.out {
                if let Err(e) = std::fs::write(out, format!("{line}\n")) {
                    eprintln!("cannot write {out:?}: {e}");
                    return std::process::ExitCode::FAILURE;
                }
            }
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            // No result file is written: a refused or failed pass has no time.
            eprintln!("matvec_pass: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &str = "output.weight Q6_K 4096 151936 5956416 510504960\n\
                        blk.0.attn_k.weight Q4_K 4096 1024 866538304 2359296\n\
                        blk.0.ffn_down.weight Q6_K 12288 4096 900000000 41287680\n\
                        blk.0.ffn_gate.weight Q4_K 4096 12288 950000000 28311552\n";

    // K comes before M in tensors.txt; classes, picks and the pass table write M first.
    #[test]
    fn tensor_list_reads_k_before_m() {
        let t = parse_tensor_list(LIST).unwrap();
        assert_eq!(t.len(), 4);
        assert_eq!(t[0].class, Class { quant: Quant::Q6K, m: 151936, k: 4096 });
        assert_eq!(t[0].class.key(), "Q6_K:151936:4096");
        assert_eq!((t[1].offset, t[1].bytes), (866538304, 2359296));
        assert_eq!(t[3].class, PASS_A.0);
        assert_eq!(t[2].class, PASS_B.0);
    }

    #[test]
    fn tensor_list_refuses_a_size_mismatch_and_a_bad_line() {
        assert!(matches!(parse_tensor_list("a Q4_K 4096 1024 0 2359297\n"), Err(MatvecPassError::TensorList(_))));
        assert!(matches!(parse_tensor_list("a Q8_0 4096 1024 0 2359296\n"), Err(MatvecPassError::TensorList(_))));
        assert!(matches!(parse_tensor_list("a Q4_K 4096 1024 0\n"), Err(MatvecPassError::TensorList(_))));
    }

    // The picks map bdB to tpb = B / L; B % L != 0 and any other family are errors.
    #[test]
    fn variant_names_map_to_lr_and_tpb() {
        let g = |q, n| geometry_from_variant(q, n);
        assert_eq!(g(Quant::Q4K, "q4_v32_lr160_r1_x32_bd160").unwrap(), Geometry { lr: 160, tpb: 1 });
        assert_eq!(g(Quant::Q6K, "q6_v14_lr256_r1_x32_bd512").unwrap(), Geometry { lr: 256, tpb: 2 });
        assert_eq!(g(Quant::Q6K, "q6_v14_lr384_r1_x32_bd384").unwrap(), Geometry { lr: 384, tpb: 1 });
        for (q, bad) in [
            (Quant::Q4K, "q4_v32_lr160_r1_x32_bd256"), // B % L != 0
            (Quant::Q4K, "q4_v9_lr160_r1_x32_bd160"),  // another family
            (Quant::Q4K, "q6_v14_lr256_r1_x32_bd256"), // the other port's family
            (Quant::Q6K, "q4_v32_lr256_r1_x32_bd256"),
            (Quant::Q4K, "q4_v32_lr160_r2_x32_bd160"), // R = 2 is not ported
            (Quant::Q4K, "q4_v32_lr160_r1_x16_bd160"), // f16 x is not ported
            (Quant::Q4K, "q4_v32_lr100_r1_x32_bd200"), // L not a multiple of 32
            (Quant::Q4K, "q4_v32_lr0_r1_x32_bd0"),
            (Quant::Q4K, "read_warp_run1_bd256"),
        ] {
            assert!(matches!(g(q, bad), Err(MatvecPassError::Picks(_))), "{bad} must be refused");
        }
    }

    #[test]
    fn the_fixed_passes_have_the_pre_registered_geometry() {
        assert_eq!(geometry_from_variant(PASS_A.0.quant, PASS_A.1).unwrap(), Geometry { lr: 160, tpb: 1 });
        assert_eq!(geometry_from_variant(PASS_B.0.quant, PASS_B.1).unwrap(), Geometry { lr: 384, tpb: 1 });
        assert_eq!(PASS_A.0.key(), "Q4_K:12288:4096");
        assert_eq!(PASS_B.0.key(), "Q6_K:4096:12288");
    }

    #[test]
    fn pass_selection_and_picks() {
        let all = parse_tensor_list(LIST).unwrap();
        // A and B need no picks file and hold only their class (what `mv --classes` loads).
        let (t, g) = select(&PassSpec::A, &all, None).unwrap();
        assert_eq!((t.len(), t[0].name.as_str()), (1, "blk.0.ffn_gate.weight"));
        assert_eq!(g[&PASS_A.0].1, Geometry { lr: 160, tpb: 1 });
        let (t, _) = select(&PassSpec::B, &all, None).unwrap();
        assert_eq!(t[0].name, "blk.0.ffn_down.weight");
        // C needs a pick for every class, and keeps file order.
        assert!(matches!(select(&PassSpec::C, &all, None), Err(MatvecPassError::Picks(_))));
        let partial = parse_picks("Q4_K:12288:4096 q4_v32_lr160_r1_x32_bd160\n").unwrap();
        assert!(matches!(select(&PassSpec::C, &all, Some(&partial)), Err(MatvecPassError::Picks(_))));
        let picks = parse_picks(
            "Q4_K:1024:4096 q4_v32_lr256_r1_x32_bd256\nQ4_K:12288:4096 q4_v32_lr160_r1_x32_bd160\n\
             Q6_K:151936:4096 q6_v14_lr256_r1_x32_bd512\nQ6_K:4096:12288 q6_v14_lr384_r1_x32_bd384\n",
        )
        .unwrap();
        let (t, g) = select(&PassSpec::C, &all, Some(&picks)).unwrap();
        assert_eq!(t, all);
        assert_eq!(g[&all[0].class].1, Geometry { lr: 256, tpb: 2 });
        // A class pass takes its geometry from the picks.
        let c = Class { quant: Quant::Q4K, m: 1024, k: 4096 };
        let (t, g) = select(&PassSpec::Class(c), &all, Some(&picks)).unwrap();
        assert_eq!((t.len(), g[&c].1), (1, Geometry { lr: 256, tpb: 1 }));
        // No tensor of the class in the list.
        assert!(matches!(select(&PassSpec::A, &all[..2], None), Err(MatvecPassError::NoTensors)));
        // A picks line whose family does not match its class is refused.
        assert!(matches!(parse_picks("Q4_K:1024:4096 q6_v14_lr256_r1_x32_bd256\n"), Err(MatvecPassError::Picks(_))));
    }

    // AT-3081b at the harness: a Q6_K tensor with K = 2304 (bpr = 9) is refused with Q6RowAlignment
    // by the check that runs before anything is allocated; a Q4_K K that is not a multiple of 256 too.
    #[test]
    fn at_3081b_the_harness_refuses_misaligned_k_before_allocating() {
        let q6 = TensorEntry { name: "t".into(), class: Class { quant: Quant::Q6K, m: 8, k: 2304 }, offset: 0, bytes: 8 * 9 * 210 };
        match check_problems(std::slice::from_ref(&q6)) {
            Err(MatvecPassError::Q6RowAlignment(e)) => assert_eq!((e.k, e.bpr, e.row_bytes), (2304, 9, 1890)),
            other => panic!("expected Q6RowAlignment, got {other:?}"),
        }
        let q4 = TensorEntry { name: "t".into(), class: Class { quant: Quant::Q4K, m: 8, k: 4224 }, offset: 0, bytes: 8 * 16 * 144 };
        assert!(matches!(check_problems(&[q4]), Err(MatvecPassError::Q4KColumns(_))));
        let all = parse_tensor_list(LIST).unwrap();
        assert!(check_problems(&all).is_ok(), "the model's shapes pass");
    }

    #[test]
    fn groups_is_mv_nblocks() {
        // mv.cu: nblocks(teams * LR, BD) = ceil(M * LR / BD).
        for (m, lr, bd) in [(12288usize, 160u32, 160u32), (151936, 256, 512), (1001, 256, 512), (1, 256, 512)] {
            let g = Geometry { lr, tpb: bd / lr };
            let want = (m as u64 * u64::from(lr)).div_ceil(u64::from(bd)) as u32;
            assert_eq!(groups(m, g), want);
        }
    }

    // The oracle's dequantisation against an independent per-weight formula.
    #[test]
    fn deq_q4k_matches_the_ggml_formula() {
        let mut b = [0u8; 144];
        for (i, v) in b.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(2654435761).rotate_left(7) as u8;
        }
        b[0..2].copy_from_slice(&half::f16::from_f32(0.0123).to_bits().to_le_bytes());
        b[2..4].copy_from_slice(&half::f16::from_f32(0.0456).to_bits().to_le_bytes());
        let mut y = [0f32; 256];
        deq_q4k(&b, &mut y);
        let (d, mn) = (f16_at(&b, 0), f16_at(&b, 2));
        for (i, got) in y.iter().enumerate() {
            let is = i / 32;
            let (s, m) = if is < 4 {
                (b[4 + is] & 63, b[8 + is] & 63)
            } else {
                ((b[8 + is] & 15) | ((b[is] >> 6) << 4), (b[8 + is] >> 4) | ((b[4 + is] >> 6) << 4))
            };
            let byte = b[16 + 32 * (i / 64) + i % 32];
            let code = if (i / 32) % 2 == 1 { byte >> 4 } else { byte & 15 };
            assert_eq!(*got, d * f32::from(s) * f32::from(code) - mn * f32::from(m), "weight {i}");
        }
    }

    #[test]
    fn deq_q6k_matches_the_ggml_formula() {
        let mut b = [0u8; 210];
        for (i, v) in b.iter_mut().enumerate() {
            *v = (i as u32).wrapping_mul(40503).rotate_left(5) as u8 ^ 0x5A;
        }
        b[208..210].copy_from_slice(&half::f16::from_f32(0.0321).to_bits().to_le_bytes());
        let mut y = [0f32; 256];
        deq_q6k(&b, &mut y);
        let d = f16_at(&b, 208);
        for (i, got) in y.iter().enumerate() {
            // Weight i: half n = i / 128, quarter t = (i % 128) / 32, position l = i % 32.
            let (n, t, l) = (i / 128, (i % 128) / 32, i % 32);
            let lo = b[64 * n + l + 32 * (t % 2)];
            let nib = if t >= 2 { lo >> 4 } else { lo & 15 };
            let hi = (b[128 + 32 * n + l] >> (2 * t)) & 3;
            let q = i32::from(nib | (hi << 4)) - 32;
            let sc = b[192 + 8 * n + l / 16 + 2 * t] as i8;
            assert_eq!(*got, d * f32::from(sc) * q as f32, "weight {i}");
        }
    }

    #[test]
    fn oracle_and_normwise() {
        // Two rows of one Q4_K block each: the oracle is the f64 dot product of the dequantised row.
        let mut w = vec![0u8; 288];
        for (i, v) in w.iter_mut().enumerate() {
            *v = (i * 37 + 11) as u8;
        }
        for r in 0..2 {
            w[144 * r..144 * r + 2].copy_from_slice(&half::f16::from_f32(0.01).to_bits().to_le_bytes());
            w[144 * r + 2..144 * r + 4].copy_from_slice(&half::f16::from_f32(0.02).to_bits().to_le_bytes());
        }
        let x: Vec<f32> = (0..256).map(|i| (i as f32) / 128.0 - 1.0).collect();
        let c = Class { quant: Quant::Q4K, m: 2, k: 256 };
        let y = oracle(c, &w, &x);
        for (r, got) in y.iter().enumerate() {
            let mut d = [0f32; 256];
            deq_q4k(&w[144 * r..144 * r + 144], &mut d);
            let want: f64 = d.iter().zip(&x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            assert_eq!(*got, want);
        }
        assert_eq!(normwise([3.0, 4.0].into_iter(), &[3.0, 4.0]), 0.0);
        assert!((normwise([3.0, 4.5].into_iter(), &[3.0, 4.0]) - 0.1).abs() < 1e-15);
        assert!(normwise([f64::NAN, 4.0].into_iter(), &[3.0, 4.0]).is_nan());
    }

    #[test]
    fn arguments() {
        let v = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        let a = parse_args(&v("--model m.gguf --tensors e0_cuda/tensors.txt --pass C --reps 21 --warmup 3 --idle require")).unwrap();
        assert_eq!(a.spec, PassSpec::C);
        assert_eq!((a.reps, a.warmup), (21, 3));
        assert!(matches!(a.idle, IdlePolicy::Require { .. }));
        assert_eq!(a.picks, PathBuf::from("e0_cuda/results/picks_x32.txt"));
        assert_eq!(a.refdir, PathBuf::from("e0_cuda/../e0/results/ref"));
        let a = parse_args(&v("--model m --tensors t --class Q6_K:1024:4096 --idle record")).unwrap();
        assert_eq!(a.spec, PassSpec::Class(Class { quant: Quant::Q6K, m: 1024, k: 4096 }));
        assert!(parse_args(&v("--model m --tensors t --pass D")).is_err());
        assert!(parse_args(&v("--model m --tensors t --pass A --reps 0")).is_err());
        assert!(parse_args(&v("--model m --tensors t")).is_err());
        assert!(parse_args(&v("--model m --tensors t --pass A --idle sometimes")).is_err());
        assert_eq!(parse_args(&v("--model m --tensors t --pass A")).unwrap().sync, SyncMode::Once, "the pre-registered structure is the default");
        assert_eq!(parse_args(&v("--model m --tensors t --pass A --sync each-pass")).unwrap().sync, SyncMode::EachPass);
        assert_eq!(parse_args(&v("--model m --tensors t --pass A --sync each-pass-spin")).unwrap().sync, SyncMode::EachPassSpin);
        assert_eq!(parse_args(&v("--model m --tensors t --pass A --sync once")).unwrap().sync, SyncMode::Once);
        assert!(parse_args(&v("--model m --tensors t --pass A --sync sometimes")).is_err());
        assert!(parse_args(&v("--model m --tensors t --pass A --sync each-pass-spin-x")).is_err());
    }

    // ── R5.1 / R5.4 harness switches (AT-3123, AT-3132) ──────────────────────────────────────────────

    fn fixed_result() -> CudaBenchResult {
        CudaBenchResult {
            pass_ns: vec![1_000_000, 4_000_000, 2_000_000],
            median_ns: 2_000_000,
            min_ns: 1_000_000,
            max_ns: 4_000_000,
            idle_before: None,
            idle_after: None,
        }
    }

    fn fixed_inputs<'a>(res: &'a CudaBenchResult, sync: SyncMode, q6: Option<&'a Path>) -> ResultInputs<'a> {
        let class = Class { quant: Quant::Q4K, m: 1024, k: 4096 };
        ResultInputs {
            pass_name: "class Q4_K:1024:4096".to_owned(),
            tensors: 3,
            total_bytes: 1_000_000,
            resident_bytes: 2_000_000,
            kernel_json: vec![kernel_entry_json(class, "q4_v32_lr256_r1_x32_bd256", Geometry { lr: 256, tpb: 1 }, 0xabc, "Cubin", "feed")],
            classes: vec![serde_json::json!({"class": "Q4_K:1024:4096", "tensors": 3, "bytes": 1000000, "err_max": 1e-7})],
            err_max: 1e-7,
            tensor_errors: vec![("t0".to_owned(), 1e-7), ("t1".to_owned(), 5e-8)],
            oracle_checks: vec![serde_json::json!({"tensor": "t0", "class": "Q4_K:1024:4096", "rel_diff_vs_gguf_py": 0.0})],
            sync,
            warmup: 3,
            res,
            host_waits: HostWaits { total: 5, spin: 0, event_queries: 0 },
            idle_policy: "Record".to_owned(),
            device: serde_json::json!({"name": "dev", "sm_count": 48}),
            fmad: true,
            q6_source: q6,
        }
    }

    // AT-3123: the three sync strings, the parse, and the counters.
    #[test]
    fn at_3123_sync_modes_parse_and_print() {
        for (text, mode) in [("once", SyncMode::Once), ("each-pass", SyncMode::EachPass), ("each-pass-spin", SyncMode::EachPassSpin)] {
            assert_eq!(SyncMode::parse(text), Some(mode));
            assert_eq!(mode.as_str(), text, "the JSON string is the command-line string");
        }
        for bad in ["", "Once", "each", "each-pass-spin ", "spin", "each_pass"] {
            assert_eq!(SyncMode::parse(bad), None, "{bad:?} must be refused");
        }
    }

    #[test]
    fn at_3123_host_waits_are_counter_deltas() {
        let before = HostWaits { total: 7, spin: 2, event_queries: 40 };
        let after = HostWaits { total: 7 + 26, spin: 2 + 26, event_queries: 40 + 31 };
        let d = after.since(before);
        assert_eq!(d, HostWaits { total: 26, spin: 26, event_queries: 31 });
        assert_eq!(d.json(), serde_json::json!({"total": 26, "spin": 26, "event_queries": 31}));
    }

    // AT-3123: with the default structure the result keeps every key the pinned harness (85f58ed)
    // wrote, with the same values. The expected object is written out here by hand, not built by the
    // code under test.
    #[test]
    fn at_3123_default_output_keeps_every_pinned_key_and_value() {
        let res = fixed_result();
        let got = result_json(&fixed_inputs(&res, SyncMode::Once, None));
        let pinned = serde_json::json!({
            "exp": "cu3_matvec_pass", "side": "axc", "pass": "class Q4_K:1024:4096", "tensors": 3,
            "bytes": 1000000, "resident_bytes": 2000000, "alloc_cap_bytes": 8589934592u64,
            "kernels": [{"class": "Q4_K:1024:4096", "mv_variant": "q4_v32_lr256_r1_x32_bd256", "kernel": "q4k_matvec_v32",
                         "lr": 256, "tpb": 1, "block": 256, "source_hash": "0000000000000abc", "image": "Cubin"}],
            "classes": [{"class": "Q4_K:1024:4096", "tensors": 3, "bytes": 1000000, "err_max": 1e-7}],
            "err_max": 1e-7, "err_limit": 1e-5,
            "tensor_errors": [["t0", 1e-7], ["t1", 5e-8]],
            "oracle_checks": [{"tensor": "t0", "class": "Q4_K:1024:4096", "rel_diff_vs_gguf_py": 0.0}],
            "sync": "once", "warmup": 3, "samples": 3, "pass_ns": [1000000, 4000000, 2000000],
            "event_ms_median": 2.0, "event_ms_best": 1.0, "event_ms_worst": 4.0,
            "gbps_median": 0.5, "gbps_best": 1.0, "gbps_worst": 0.25,
            "median": "upper (sorted[n / 2])", "idle_policy": "Record",
            "idle_before": null, "idle_after": null,
            "device": {"name": "dev", "sm_count": 48}, "fmad": true,
        });
        let (g, p) = (got.as_object().unwrap(), pinned.as_object().unwrap());
        for (k, want) in p {
            if k == "kernels" {
                // Each kernel entry keeps its pinned keys; `cu_xxh3` is the one addition.
                let (gk, wk) = (g[k][0].as_object().unwrap(), want[0].as_object().unwrap());
                for (kk, vv) in wk {
                    assert_eq!(&gk[kk], vv, "kernels[0].{kk}");
                }
                assert_eq!(gk["cu_xxh3"], "feed");
                assert_eq!(gk.len(), wk.len() + 1);
                continue;
            }
            assert_eq!(&g[k], want, "key `{k}`");
        }
        let mut extra: Vec<&String> = g.keys().filter(|k| !p.contains_key(*k)).collect();
        extra.sort();
        assert_eq!(extra, vec!["host_waits"], "the default output adds exactly host_waits (and the kernels' cu_xxh3)");
        assert_eq!(g["host_waits"], serde_json::json!({"total": 5, "spin": 0, "event_queries": 0}));
        assert!(!g.contains_key("q6_source"), "no switch, no q6_source key");
    }

    #[test]
    fn at_3123_the_sync_field_carries_each_mode() {
        let res = fixed_result();
        for mode in [SyncMode::Once, SyncMode::EachPass, SyncMode::EachPassSpin] {
            assert_eq!(result_json(&fixed_inputs(&res, mode, None))["sync"], mode.as_str());
        }
    }

    fn temp_source(dir: &tempfile::TempDir, name: &str, text: &str) -> PathBuf {
        let p = dir.path().join(name);
        std::fs::write(&p, text).unwrap();
        p
    }

    fn q6_text() -> String {
        std::fs::read_to_string(repo_root().join("examples").join(Quant::Q6K.example_file())).unwrap()
    }

    const G256: Geometry = Geometry { lr: 256, tpb: 1 };

    // AT-3132: `--q6-source` parsing.
    #[test]
    fn at_3132_q6_source_parsing() {
        let v = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
        let dir = tempfile::tempdir().unwrap();
        let f = temp_source(&dir, "c.axc", &q6_text());
        let line = format!("--model m --tensors t --pass A --q6-source {}", f.display());
        assert_eq!(parse_args(&v(&line)).unwrap().q6_source, Some(f.clone()));
        assert_eq!(parse_args(&v("--model m --tensors t --pass A")).unwrap().q6_source, None);
        assert!(matches!(
            parse_args(&v("--model m --tensors t --pass A --q6-source /nonexistent/r5/none.axc")),
            Err(MatvecPassError::Q6Source { .. })
        ));
        assert!(parse_args(&v("--model m --tensors t --pass A --q6-source")).is_err(), "the switch needs a value");
    }

    // AT-3132 (W2): a source whose entry point or parameter order differs is refused; the port's own text is accepted.
    #[test]
    fn at_3132_q6_source_must_match_the_ports_abi() {
        let dir = tempfile::tempdir().unwrap();
        let text = q6_text();
        let same = temp_source(&dir, "same.axc", &text);
        let art = emit(Quant::Q6K, G256, Some(&same)).expect("the port's own text is a valid candidate");
        assert_eq!(art.meta.entry_point, "axk_q6k_matvec_v14");

        let renamed = temp_source(&dir, "renamed.axc", &text.replace("fn q6k_matvec_v14(", "fn q6k_matvec_other("));
        assert!(matches!(emit(Quant::Q6K, G256, Some(&renamed)), Err(MatvecPassError::Q6Source { .. })), "another entry point");

        let sig = "fn q6k_matvec_v14(m: u32, k: u32,";
        assert!(text.contains(sig), "the port's signature changed: update this test");
        let swapped = temp_source(&dir, "swapped.axc", &text.replace(sig, "fn q6k_matvec_v14(k: u32, m: u32,"));
        match emit(Quant::Q6K, G256, Some(&swapped)) {
            Err(MatvecPassError::Q6Source { what, .. }) => assert!(what.starts_with("binding plan"), "swapping the scalars moves their push-constant offsets, so the plan check fires: `{what}`"),
            other => panic!("a swapped parameter order must be refused, got {:?}", other.map(|a| a.meta.entry_point)),
        }
        // The Q4_K port ignores the switch.
        assert!(emit(Quant::Q4K, Geometry { lr: 256, tpb: 1 }, Some(&swapped)).is_ok());
    }

    fn h5_path() -> PathBuf {
        repo_root().join("examples/r5/q6k_matvec_v14_fs.axc")
    }

    // AT-3132 (B1): the real H5 candidate is accepted at all three Q6 picks, and is the source that is emitted.
    #[test]
    fn at_3132_the_real_h5_candidate_is_accepted_and_emitted_at_the_three_q6_picks() {
        for g in [Geometry { lr: 256, tpb: 1 }, Geometry { lr: 256, tpb: 2 }, Geometry { lr: 384, tpb: 1 }] {
            let port = emit(Quant::Q6K, g, None).unwrap();
            let h5 = emit(Quant::Q6K, g, Some(&h5_path())).unwrap_or_else(|e| panic!("{g:?}: the H5 candidate must be accepted: {e}"));
            assert_ne!(h5.source, port.source, "{g:?}: --q6-source must change the emitted source");
            let direct = compile_port(Quant::Q6K, &std::fs::read_to_string(h5_path()).unwrap(), g).unwrap();
            assert_eq!(h5.source, direct.source, "{g:?}: the emitted source is the candidate's own compile");
            assert_ne!(cu_xxh3(&h5.source), cu_xxh3(&port.source));
            assert_eq!(cu_xxh3(&h5.source), cu_xxh3(&direct.source));
        }
    }

    // AT-3132 (B2): the key names the hand-off documents are the ones the code writes.
    #[test]
    fn at_3132_the_handoff_documents_the_real_host_waits_keys() {
        let doc = std::fs::read_to_string(repo_root().join(".pipeline/benchmarks/cuda/R5-HANDOFF.md")).expect("R5-HANDOFF.md");
        let json = HostWaits { total: 1, spin: 1, event_queries: 1 }.json();
        let keys: Vec<&String> = json.as_object().unwrap().keys().collect();
        assert_eq!(keys.len(), 3);
        for k in keys {
            assert!(doc.contains(&format!("`{k}`")), "the hand-off does not name the host_waits key `{k}`");
        }
        for stale in ["completed_spin_waits", "`completed_waits`"] {
            assert!(!doc.contains(stale), "the hand-off still names `{stale}`");
        }
    }

    // AT-3132 (B1): extra leading comment lines shift every span and must not matter.
    #[test]
    fn at_3132_leading_comment_lines_do_not_change_the_abi_check() {
        let dir = tempfile::tempdir().unwrap();
        let shifted = temp_source(&dir, "shifted.axc", &format!("// one\n// two\n// three\n{}", q6_text()));
        let art = emit(Quant::Q6K, G256, Some(&shifted)).expect("a comment-shifted copy of the port is the same ABI");
        assert_eq!(art.meta.entry_point, "axk_q6k_matvec_v14");
    }

    // AT-3132 (W7): each field of the ABI check has a refusal that shows which check fired.
    #[test]
    fn at_3132_each_abi_field_is_checked_on_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let text = q6_text();
        let refused = |name: &str, t: String| -> String {
            match emit(Quant::Q6K, G256, Some(&temp_source(&dir, name, &t))) {
                Err(MatvecPassError::Q6Source { what, .. }) => what,
                other => panic!("{name}: must be refused, got {:?}", other.map(|a| a.meta.entry_point)),
            }
        };
        // A different workgroup size.
        let wg = "@workgroup(";
        assert!(text.contains(wg), "the port's @workgroup annotation changed: update this test");
        let at = text.find(wg).unwrap();
        let close = at + text[at..].find(')').unwrap();
        let other: String = format!("{}@workgroup(?lr * ?tpb * 2, 1, 1){}", &text[..at], &text[close + 1..]);
        let what = refused("wg.axc", other);
        assert!(what.starts_with("workgroup size"), "{what}");
    }

    // AT-3132: the JSON records q6_source and every kernel's cu_xxh3.
    #[test]
    fn at_3132_json_records_q6_source_and_cu_xxh3() {
        let res = fixed_result();
        let p = Path::new("examples/r5/q6k_matvec_v14_fs.axc");
        let v = result_json(&fixed_inputs(&res, SyncMode::Once, Some(p)));
        assert_eq!(v["q6_source"], "examples/r5/q6k_matvec_v14_fs.axc");
        assert_eq!(v["kernels"][0]["cu_xxh3"], "feed");
        // A known XXH3-128 value: the empty input.
        assert_eq!(cu_xxh3(""), "99aa06d3014798d86001c324468d497f");
        let art = emit(Quant::Q4K, G256, None).unwrap();
        let h = cu_xxh3(&art.source);
        assert_eq!(h.len(), 32);
        assert_ne!(h, cu_xxh3(&format!("{}\n", art.source)), "the hash follows the text");
    }
}
