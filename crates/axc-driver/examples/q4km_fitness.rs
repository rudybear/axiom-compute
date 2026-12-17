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
//! holes. Accuracy is the normwise relative error
//! against an f64 reference at the full K, on a small output. `normwise_vs_first` compares the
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

/// Decode one 144-byte Q4_K block (ggml `dequantize_row_q4_K`), rounded to f16 like the kernels.
fn decode_block(b: &[u8], out: &mut Vec<f64>) {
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
            out.push(f16::from_f32(scale * nib as f32 - min).to_f64());
        }
    }
}

fn reference(q: &[u8], x: &[f16], m: usize, n: usize, blocks: usize) -> Vec<f64> {
    let x: Vec<f64> = x.iter().map(|v| v.to_f64()).collect();
    let mut c: Vec<f64> = vec![0.0; m * n];
    for (row, out) in c.chunks_exact_mut(n).enumerate() {
        let mut w: Vec<f64> = Vec::with_capacity(blocks * 256);
        for b in q[row * blocks * 144..(row + 1) * blocks * 144].chunks_exact(144) {
            decode_block(b, &mut w);
        }
        for (wk, xk) in w.iter().zip(x.chunks_exact(n)) {
            for (o, xv) in out.iter_mut().zip(xk) {
                *o += wk * xv;
            }
        }
    }
    c
}

struct Candidate {
    handle: KernelHandle,
    resident: ResidentBuffers,
    cfg: ResidentBenchConfig,
}

fn bytes(x: &[f16]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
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
    let expected: Vec<f64> = reference(&cq, &cx, CHECK_M, CHECK_N, blocks);
    let norm: f64 = expected.iter().map(|v| v * v).sum::<f64>().sqrt();
    let cx: Vec<u8> = bytes(&cx);
    let (q, x) = (weights(m, blocks), bytes(&activations(k, n)));

    let build = |kernel: &Value| -> Result<(f64, Candidate), String> {
        let path: &str = kernel["path"].as_str().ok_or("missing path")?;
        let src: String = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
        let holes: BTreeMap<String, i64> = match &kernel["assignments"] {
            Value::Null => BTreeMap::new(),
            v => serde_json::from_value(v.clone()).map_err(|e| e.to_string())?,
        };
        let (spv, meta) = compile_source_with_assignments(&src, &holes).map_err(|e| format!("{e:?}"))?;
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let plan = &meta.binding_plan;
        let handle: KernelHandle = vk
            .prepare_kernel(&words, plan, plan.push_constant_total_bytes, &meta.entry_point)
            .map_err(|e| e.to_string())?;
        let (tm, tn) = (dim(kernel, "tile_m"), dim(kernel, "tile_n"));
        if [m % tm, n % tn, CHECK_M % tm, CHECK_N % tn] != [0; 4] {
            return Err("shape is not a multiple of the tile".to_string());
        }
        let config = |m: usize, n: usize| {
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
            Ok(ResidentBenchConfig { workgroups: ((n / tn) as u32, (m / tm) as u32, 1), push_constants })
        };

        let run = |q: &[u8], x: &[u8], m: usize, n: usize| -> Result<Candidate, String> {
            let size: usize = m * n * 4;
            let resident = vk
                .upload_resident(&handle, &[q, x, &vec![0; size]], &[0, 0, size as u64])
                .map_err(|e| e.to_string())?;
            Ok(Candidate { handle: handle.clone(), resident, cfg: config(m, n)? })
        };
        let check: Candidate = run(&cq, &cx, CHECK_M, CHECK_N)?;
        vk.dispatch_resident(&check.handle, &check.resident, &check.cfg).map_err(|e| e.to_string())?;
        let out = vk
            .readback_resident(&check.handle, &check.resident, &[0, 0, (CHECK_M * CHECK_N * 4) as u64])
            .map_err(|e| e.to_string())?;
        let diff: f64 = out[2]
            .chunks_exact(4)
            .zip(&expected)
            .map(|(b, e)| (f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64 - e).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok((diff / norm, run(&q, &x, m, n)?))
    };

    let kernels: &Vec<Value> = job["kernels"].as_array().expect("kernels must be an array");
    let mut built: Vec<Result<(f64, Candidate), String>> = kernels.iter().map(build).collect();
    let mut times: Vec<Vec<u64>> = vec![Vec::new(); built.len()];
    for round in 0..rounds + 1 {
        for (c, t) in built.iter_mut().zip(&mut times) {
            let Ok((_, cand)) = c else { continue };
            let mut best: u64 = u64::MAX;
            for _ in 0..3 {
                match vk.dispatch_resident(&cand.handle, &cand.resident, &cand.cfg) {
                    Ok(r) => best = best.min(r.kernel_ns),
                    Err(e) => {
                        *c = Err(e.to_string());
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
                vk.dispatch_resident(&cand.handle, &cand.resident, &cand.cfg).ok()?;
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
        let out = vk
            .readback_resident(&c.handle, &c.resident, &[0, 0, (m * n * 4) as u64])
            .expect("readback");
        out[2].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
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
                    "id": kernel["id"], "normwise_error": err, "normwise_vs_first": vs_first, "ns": t, "ratio": ratio,
                    "best_tflops": 2.0 * (m * n * k) as f64 / min as f64 / 1e3,
                    "wall_tflops": wall.map(|w| 2.0 * (m * n * k) as f64 / w / 1e3),
                    "device": vk.physical_device_name(),
                })
            }
        };
        println!("{line}");
    }
}
