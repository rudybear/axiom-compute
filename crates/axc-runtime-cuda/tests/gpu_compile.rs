//! AT-3057: every emitted `.cu` is compiled by NVRTC (and every eligible example loaded).
//!
//! Owner of the emitted-CUDA compile check (design r4.2): it also compiles every golden of
//! `axc-codegen-cuda` and the `cu_names` output, so an identifier collision (AT-3050) is caught
//! by a compiler. Gated on `AXC_ENABLE_CUDA_TESTS`; with the variable set, missing NVRTC fails.

mod common;

use axc_runtime_cuda::CudaCompileOptions;
use common::*;
use std::collections::BTreeMap;

/// The first value of every `name: ?[v, ...]` hole on a non-comment `@strategy {` line.
fn first_hole_values(src: &str) -> BTreeMap<String, i64> {
    let mut out = BTreeMap::new();
    for line in src.lines() {
        let t = line.trim_start();
        if t.starts_with("//") || !t.starts_with("@strategy") || !t.contains('{') {
            continue;
        }
        let mut rest = t;
        while let Some(q) = rest.find(": ?[") {
            let name: String = rest[..q].chars().rev().take_while(|c| c.is_alphanumeric() || *c == '_').collect::<Vec<_>>().into_iter().rev().collect();
            let after = &rest[q + 4..];
            let num: String = after.trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
            if let Ok(v) = num.parse::<i64>() {
                out.entry(name).or_insert(v);
            }
            rest = after;
        }
    }
    out
}

/// Kernel names declared in `src` (`@kernel ... fn name(`).
fn kernel_names(src: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut want_fn = false;
    for line in src.lines() {
        let t = line.trim_start();
        if t.starts_with("//") {
            continue;
        }
        if t.starts_with("@kernel") {
            want_fn = true;
        }
        if want_fn {
            if let Some(i) = t.find("fn ") {
                let n: String = t[i + 3..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if !n.is_empty() {
                    names.push(n);
                    want_fn = false;
                }
            }
        }
    }
    names
}

#[test]
#[ignore]
fn at_3057_every_eligible_example_compiles_with_nvrtc() {
    let Some(_g) = gate("AT-3057") else { return };
    let ctx = context();
    let mut eligible: Vec<String> = Vec::new();
    let mut ineligible: Vec<String> = Vec::new();
    let mut files: Vec<_> = std::fs::read_dir(repo_root().join("examples")).unwrap().map(|e| e.unwrap().path()).collect();
    files.sort();
    for path in files {
        if path.extension().and_then(|e| e.to_str()) != Some("axc") {
            continue;
        }
        let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
        let raw = std::fs::read_to_string(&path).unwrap();
        let holes = first_hole_values(&raw);
        let src = if holes.is_empty() { raw.clone() } else { axc_driver::substitute_strategy_holes(&raw, &holes) };
        for k in kernel_names(&raw) {
            // Eligible = the CUDA support check passes (`compile_source_cuda` runs it).
            match axc_driver::compile_source_cuda(&src, Some(&k), &axc_codegen_cuda::CudaCodegenOptions::default()) {
                Ok(art) => {
                    ctx.load_kernel(&art, &CudaCompileOptions::default())
                        .unwrap_or_else(|e| panic!("{stem}/{k}: NVRTC compile or module load failed: {e}"));
                    eligible.push(format!("{stem}/{k}"));
                }
                Err(_) => ineligible.push(format!("{stem}/{k}")),
            }
        }
    }
    eprintln!("AT-3057 eligible ({}): {}", eligible.len(), eligible.join(", "));
    eprintln!("AT-3057 not eligible ({}): {}", ineligible.len(), ineligible.join(", "));
    for must in [
        "saxpy/saxpy", "vector_add/vector_add", "subgroup_reduce/subgroup_reduce_demo", "shared_reduce/shared_reduce",
        "local_histogram/local_histogram", "two_pass_reduce/partial_reduce", "two_pass_reduce/final_reduce",
        "q4k_matvec_warp/q4k_matvec_warp", "q4km_dequant_matvec/q4km_dequant_matvec",
    ] {
        assert!(eligible.iter().any(|e| e == must), "{must} must be eligible; got {eligible:?}");
    }
}

#[test]
#[ignore]
fn at_3057_every_golden_compiles_with_nvrtc() {
    let Some(_g) = gate("AT-3057") else { return };
    let ctx = context();
    let dir = repo_root().join("crates/axc-codegen-cuda/tests/golden");
    let mut n = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|e| e.to_str()) != Some("cu") {
            continue;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        ctx.compile_check(&text, &CudaCompileOptions::default())
            .unwrap_or_else(|e| panic!("golden {p:?} does not compile: {e}"));
        n += 1;
    }
    eprintln!("AT-3057: {n} goldens compiled");
    assert!(n >= 8, "expected at least the 8 CU1a goldens, found {n}");
}

#[test]
#[ignore]
fn at_3057_cu_names_kernels_compile_and_load() {
    let Some(_g) = gate("AT-3057") else { return };
    let ctx = context();
    let src = fixture_source("cu_names.axc");
    for k in ["expf", "min", "template", "threadIdx"] {
        let art = emit(&src, k);
        let kernel = ctx
            .load_kernel(&art, &CudaCompileOptions::default())
            .unwrap_or_else(|e| panic!("cu_names kernel `{k}` fails NVRTC: {e}"));
        assert_eq!(kernel.meta().entry_point, format!("axk_{k}"));
    }
}

#[test]
#[ignore]
fn at_3057_every_cuda_fixture_compiles() {
    let Some(_g) = gate("AT-3057") else { return };
    let ctx = context();
    let dir = repo_root().join("crates/axc-driver/tests/fixtures/cuda");
    let mut n = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|e| e.to_str()) != Some("axc") {
            continue;
        }
        let src = std::fs::read_to_string(&p).unwrap();
        for k in kernel_names(&src) {
            if let Ok(art) = axc_driver::compile_source_cuda(&src, Some(&k), &axc_codegen_cuda::CudaCodegenOptions::default()) {
                ctx.compile_check(&art.source, &CudaCompileOptions::default())
                    .unwrap_or_else(|e| panic!("{p:?}/{k}: {e}"));
                n += 1;
            }
        }
    }
    eprintln!("AT-3057: {n} fixture kernels compiled");
    assert!(n >= 25, "{n}");
}
