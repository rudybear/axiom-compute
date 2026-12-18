//! Score Q4_K_M matmul kernels for accuracy and speed. Used by axiom-genome's GPU genome.
//!
//! Reads a JSON job on stdin and writes one JSON object per kernel to stdout:
//!
//! ```json
//! {"m":4096,"n":512,"k":14336,"rounds":9,
//!  "kernels":[{"id":"leader","path":"a.axc","tile_m":32,"tile_n":32}]}
//! ```
//!
//! Every kernel takes `(M, N, K, n_blocks_per_row)` and buffers `(q, x, C)`, and computes one
//! `tile_m` x `tile_n` output tile per workgroup. `assignments` optionally fills @strategy
//! holes. Alternatively `passes` lists several dispatches with named buffers (see `build`).
//! Accuracy is the normwise relative error against an f64 reference at the full K, on a small
//! output: `normwise_error` against the Q4_K weights as defined, `normwise_error_f16_weights`
//! against weights rounded to f16 one by one (which kernels that stage f16 weights match). `normwise_vs_first` compares the
//! timed full-size output with the first kernel's. Kernels are timed in interleaved rounds, so load
//! from other GPU users affects them alike: compare `ratio` (speed relative to the first
//! kernel in the same round) rather than absolute TFLOPS on a busy GPU. `best_tflops` uses GPU
//! timestamps. With `"wall_seconds": S`, `wall_tflops` is the mean wall-clock rate over S
//! seconds, which is what llama.cpp's `test-backend-ops perf` measures.

use std::collections::BTreeMap;
use std::io::Read;

use axc_driver::compile_source_with_assignments;
use axc_runtime::{KernelHandle, ResidentBenchConfig, ResidentBuffers, VulkanContext};
use half::f16;
use serde_json::{json, Value};

/// Output shape of the accuracy check. Covers one tile of the largest genome.
const CHECK_M: usize = 256;
const CHECK_N: usize = 128;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn weights(m: usize, blocks: usize) -> Vec<u8> {
    let mut r: Rng = Rng(0xC0FFEE | 1);
    let mut q: Vec<u8> = Vec::with_capacity(m * blocks * 144);
    for _ in 0..m * blocks {
        let d: f32 = 0.02 + (r.next() % 16) as f32 * 0.002;
        let dmin: f32 = 0.01 + (r.next() % 8) as f32 * 0.001;
        q.extend(f16::from_f32(d).to_le_bytes());
        q.extend(f16::from_f32(dmin).to_le_bytes());
        q.extend((0..140).map(|_| (r.next() >> 24) as u8));
    }
    q
}

fn activations(k: usize, n: usize) -> Vec<f16> {
    let mut r: Rng = Rng(0xBADF00D | 1);
    (0..k * n).map(|_| f16::from_f32((r.next() >> 20) as u16 as f32 / 32768.0 - 1.0)).collect()
}

/// Decode one 144-byte Q4_K block (ggml `dequantize_row_q4_K`). With `round`, each weight is
/// rounded to f16, as kernels that stage dequantized weights in f16 do.
fn decode_block(b: &[u8], round: bool, out: &mut Vec<f64>) {
    let half_at = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
    let (d, dmin, s) = (half_at(0), half_at(2), &b[4..16]);
    for is in 0..8 {
        let (sc, mn): (u8, u8) = if is < 4 {
            (s[is] & 63, s[is + 4] & 63)
        } else {
            ((s[is + 4] & 15) | (s[is - 4] >> 6 << 4), (s[is + 4] >> 4) | (s[is] >> 6 << 4))
        };
        let (scale, min): (f32, f32) = (d * sc as f32, dmin * mn as f32);
        for l in 0..32 {
            let byte: u8 = b[16 + (is / 2) * 32 + l];
            let nib: u8 = if is % 2 == 0 { byte & 15 } else { byte >> 4 };
            let w: f32 = scale * nib as f32 - min;
            out.push(if round { f16::from_f32(w).to_f64() } else { w as f64 });
        }
    }
}

fn reference(q: &[u8], x: &[f16], m: usize, n: usize, blocks: usize, round: bool) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
    let mut c: Vec<f64> = vec![0.0; m * n];
    for (row, out) in c.chunks_exact_mut(n).enumerate() {
        let mut w: Vec<f64> = Vec::with_capacity(blocks * 256);
        for b in q[row * blocks * 144..(row + 1) * blocks * 144].chunks_exact(144) {
            decode_block(b, round, &mut w);
        }
        for (wk, xk) in w.iter().zip(x.chunks_exact(n)) {
            for (o, xv) in out.iter_mut().zip(xk) {
                *o += wk * xv;
            }
        }
    }
    c
}

/// One dispatch of a kernel, with its own device buffers.
struct Pass {
    handle: KernelHandle,
    resident: ResidentBuffers,
    cfg: ResidentBenchConfig,
    /// Byte size to read back per binding (0 for inputs).
    out_sizes: Vec<u64>,
    names: Vec<String>,
}

/// A kernel: one or more passes run in order. The device buffers of each pass are separate,
/// so a pass's inputs are filled once from the earlier passes' outputs, outside the timing.
struct Candidate {
    passes: Vec<Pass>,
}

fn bytes(x: &[f16]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Load-time repacks of the Q4_K weights, by buffer name.
///
/// - `q_scales`: per row and 32-weight sub-block, `d * sc` and `dmin * m` as two f32. The same
///   f32 products the kernels compute from the packed 6-bit fields.
/// - `q_nibbles`: per row, the 4-bit codes in K order, eight per little-endian u32.
fn repack(name: &str, q: &[u8]) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::new();
    for b in q.chunks_exact(144) {
        let half_at = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
        let (d, dmin, s) = (half_at(0), half_at(2), &b[4..16]);
        for is in 0..8 {
            match name {
                "q_scales" => {
                    let (sc, mn): (u8, u8) = if is < 4 {
                        (s[is] & 63, s[is + 4] & 63)
                    } else {
                        ((s[is + 4] & 15) | (s[is - 4] >> 6 << 4), (s[is + 4] >> 4) | (s[is] >> 6 << 4))
                    };
                    out.extend((d * sc as f32).to_le_bytes());
                    out.extend((dmin * mn as f32).to_le_bytes());
                }
                "q_nibbles" => {
                    for w in 0..4 {
                        let mut word: u32 = 0;
                        for l in 0..8 {
                            let byte: u8 = b[16 + (is / 2) * 32 + w * 8 + l];
                            let nib: u8 = if is % 2 == 0 { byte & 15 } else { byte >> 4 };
                            word |= (nib as u32) << (4 * l);
                        }
                        out.extend(word.to_le_bytes());
                    }
                }
                _ => return None,
            }
        }
    }
    Some(out)
}

fn main() {
    let mut text: String = String::new();
    std::io::stdin().read_to_string(&mut text).expect("read stdin");
    let job: Value = serde_json::from_str(&text).expect("job must be JSON");
    let dim = |v: &Value, key: &str| v[key].as_u64().unwrap_or_else(|| panic!("missing {key}")) as usize;
    let (m, n, k, rounds) = (dim(&job, "m"), dim(&job, "n"), dim(&job, "k"), dim(&job, "rounds"));
    assert!(k % 256 == 0 && rounds > 0, "K must be a multiple of 256");
    let wall_seconds: f64 = job["wall_seconds"].as_f64().unwrap_or(0.0);
    let blocks: usize = k / 256;

    let vk: VulkanContext = VulkanContext::new().expect("Vulkan device");
    let (cq, cx) = (weights(CHECK_M, blocks), activations(k, CHECK_N));
    // Two references: the Q4_K weights as defined, and the same rounded to f16 one by one.
    let references: [Vec<f64>; 2] =
        [false, true].map(|round| reference(&cq, &cx, CHECK_M, CHECK_N, blocks, round));
    let cx: Vec<u8> = bytes(&cx);
    let (q, x) = (weights(m, blocks), bytes(&activations(k, n)));
    // Index 0 is the accuracy-check problem, index 1 the timed one.
    let problems: [(&[u8], &[u8], usize, usize); 2] = [(&cq, &cx, CHECK_M, CHECK_N), (&q, &x, m, n)];

    let build = |kernel: &Value| -> Result<([f64; 2], Candidate), String> {
        let holes: BTreeMap<String, i64> = match &kernel["assignments"] {
            Value::Null => BTreeMap::new(),
            v => serde_json::from_value(v.clone()).map_err(|e| e.to_string())?,
        };
        // The short form `{path, tile_m, tile_n}` is one pass over (q, x, C).
        let passes: Vec<Value> = match kernel["passes"].as_array() {
            Some(p) => p.clone(),
            None => {
                let (tm, tn) = (dim(kernel, "tile_m"), dim(kernel, "tile_n"));
                if [m % tm, n % tn, CHECK_M % tm, CHECK_N % tn] != [0; 4] {
                    return Err("shape is not a multiple of the tile".to_string());
                }
                let groups = |m: usize, n: usize| json!([n / tn, m / tm, 1]);
                vec![json!({
                    "path": kernel["path"], "buffers": ["q", "x", "C"],
                    "out": {"C": [CHECK_M * CHECK_N * 4, m * n * 4]},
                    "groups": [groups(CHECK_M, CHECK_N), groups(m, n)],
                })]
            }
        };
        let mut error: [f64; 2] = [f64::NAN; 2];
        let mut timed: Vec<Pass> = Vec::new();
        for (which, (q, x, m, n)) in problems.into_iter().enumerate() {
            // Buffer contents by name: inputs, repacks, and the outputs of earlier passes.
            let mut data: BTreeMap<String, Vec<u8>> = BTreeMap::new();
            for (index, pass) in passes.iter().enumerate() {
                let path: &str = match &pass["path"] {
                    Value::Array(pair) => pair[which].as_str(),
                    one => one.as_str(),
                }
                .ok_or("missing path")?;
                let src: String = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
                let (spv, meta) = compile_source_with_assignments(&src, &holes).map_err(|e| format!("{e:?}"))?;
                let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let plan = &meta.binding_plan;
                let handle: KernelHandle = vk
                    .prepare_kernel(&words, plan, plan.push_constant_total_bytes, &meta.entry_point)
                    .map_err(|e| e.to_string())?;
                let mut push_constants: Vec<u8> = vec![0; plan.push_constant_total_bytes as usize];
                for s in &plan.scalars {
                    let v: usize = match s.name.as_str() {
                        "M" => m,
                        "N" => n,
                        "K" => k,
                        "n_blocks_per_row" => blocks,
                        other => return Err(format!("unexpected parameter {other}")),
                    };
                    push_constants[s.offset as usize..][..4].copy_from_slice(&(v as u32).to_le_bytes());
                }
                let g: Vec<u32> = pass["groups"][which]
                    .as_array()
                    .ok_or("missing groups")?
                    .iter()
                    .map(|v| v.as_u64().unwrap_or(0) as u32)
                    .collect();
                if g.len() != 3 || g.contains(&0) {
                    return Err("groups must be three positive counts".to_string());
                }
                let names: Vec<String> = pass["buffers"]
                    .as_array()
                    .ok_or("missing buffers")?
                    .iter()
                    .map(|v| v.as_str().unwrap_or("").to_string())
                    .collect();
                let mut out_sizes: Vec<u64> = Vec::new();
                for name in &names {
                    let size: u64 = pass["out"][name][which].as_u64().unwrap_or(0);
                    out_sizes.push(size);
                    if !data.contains_key(name) {
                        let bytes: Vec<u8> = match name.as_str() {
                            "q" => q.to_vec(),
                            "x" => x.to_vec(),
                            _ if size > 0 => vec![0; size as usize],
                            other => repack(other, q).ok_or(format!("unknown buffer {other}"))?,
                        };
                        data.insert(name.clone(), bytes);
                    }
                }
                let inputs: Vec<&[u8]> = names.iter().map(|name| data[name].as_slice()).collect();
                let resident = vk.upload_resident(&handle, &inputs, &out_sizes).map_err(|e| e.to_string())?;
                let cfg = ResidentBenchConfig { workgroups: (g[0], g[1], g[2]), push_constants };
                vk.dispatch_resident(&handle, &resident, &cfg).map_err(|e| e.to_string())?;
                let pass: Pass = Pass { handle, resident, cfg, out_sizes, names };
                // The timed problem's output is only needed by later passes.
                if which == 0 || index + 1 < passes.len() {
                    let out = vk
                        .readback_resident(&pass.handle, &pass.resident, &pass.out_sizes)
                        .map_err(|e| e.to_string())?;
                    for ((name, bytes), size) in pass.names.iter().zip(out).zip(&pass.out_sizes) {
                        if *size > 0 {
                            data.insert(name.clone(), bytes);
                        }
                    }
                }
                if which == 1 {
                    timed.push(pass);
                }
            }
            if which == 0 {
                let c: &Vec<u8> = data.get("C").ok_or("no pass writes C")?;
                if c.len() != CHECK_M * CHECK_N * 4 {
                    return Err("C has the wrong size".to_string());
                }
                let got: Vec<f64> =
                    c.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64).collect();
                error = references.each_ref().map(|expected| {
                    let diff: f64 = got.iter().zip(expected).map(|(g, e)| (g - e).powi(2)).sum::<f64>().sqrt();
                    diff / expected.iter().map(|v| v * v).sum::<f64>().sqrt()
                });
            }
        }
        Ok((error, Candidate { passes: timed }))
    };

    /// GPU time of one run of every pass.
    fn run(vk: &VulkanContext, cand: &Candidate) -> Result<u64, String> {
        let mut total: u64 = 0;
        for p in &cand.passes {
            total += vk.dispatch_resident(&p.handle, &p.resident, &p.cfg).map_err(|e| e.to_string())?.kernel_ns;
        }
        Ok(total)
    }

    let kernels: &Vec<Value> = job["kernels"].as_array().expect("kernels must be an array");
    let mut built: Vec<Result<([f64; 2], Candidate), String>> = kernels.iter().map(build).collect();
    let mut times: Vec<Vec<u64>> = vec![Vec::new(); built.len()];
    for round in 0..rounds + 1 {
        for (c, t) in built.iter_mut().zip(&mut times) {
            let Ok((_, cand)) = c else { continue };
            let mut best: u64 = u64::MAX;
            for _ in 0..3 {
                match run(&vk, cand) {
                    Ok(ns) => best = best.min(ns),
                    Err(e) => {
                        *c = Err(e);
                        break;
                    }
                }
            }
            // Round 0 warms up.
            if round > 0 && c.is_ok() {
                t.push(best);
            }
        }
    }

    // Mean wall-clock time per dispatch over a sustained run, as llama.cpp's
    // `test-backend-ops perf` reports it. Includes submission and waiting for the GPU.
    let wall: Vec<Option<f64>> = built
        .iter()
        .map(|c| {
            let (_, cand) = c.as_ref().ok()?;
            let start = std::time::Instant::now();
            let mut runs: u32 = 0;
            while start.elapsed().as_secs_f64() < wall_seconds {
                run(&vk, cand).ok()?;
                runs += 1;
            }
            (runs > 0).then(|| start.elapsed().as_nanos() as f64 / runs as f64)
        })
        .collect();

    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let base: Vec<u64> = times[0].clone();
    let full_output = |c: &Candidate| -> Vec<f32> {
        let p: &Pass = c.passes.last().expect("one pass");
        let at: usize = p.names.iter().position(|name| name == "C").expect("last pass writes C");
        let out = vk.readback_resident(&p.handle, &p.resident, &p.out_sizes).expect("readback");
        out[at].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    };
    let first: Option<Vec<f32>> = built[0].as_ref().ok().map(|(_, c)| full_output(c));
    for (((kernel, result), t), wall) in kernels.iter().zip(&built).zip(&times).zip(&wall) {
        let line: Value = match result {
            Err(e) => json!({ "id": kernel["id"], "error": e }),
            Ok((err, cand)) => {
                let vs_first: Option<f64> = first.as_ref().map(|f| {
                    let sum = |it: &mut dyn Iterator<Item = f64>| it.map(|v| v * v).sum::<f64>().sqrt();
                    let out: Vec<f32> = full_output(cand);
                    sum(&mut out.iter().zip(f).map(|(a, b)| *a as f64 - *b as f64)) / sum(&mut f.iter().map(|v| *v as f64))
                });
                let min: u64 = *t.iter().min().expect("rounds > 0");
                let ratio: Value = if base.len() == t.len() {
                    json!(median(base.iter().zip(t).map(|(b, t)| *b as f64 / *t as f64).collect()))
                } else {
                    Value::Null
                };
                json!({
                    "id": kernel["id"], "normwise_error": err[0], "normwise_error_f16_weights": err[1], "normwise_vs_first": vs_first, "ns": t, "ratio": ratio,
                    "best_tflops": 2.0 * (m * n * k) as f64 / min as f64 / 1e3,
                    "wall_tflops": wall.map(|w| 2.0 * (m * n * k) as f64 / w / 1e3),
                    "device": vk.physical_device_name(),
                })
            }
        };
        println!("{line}");
    }
}
