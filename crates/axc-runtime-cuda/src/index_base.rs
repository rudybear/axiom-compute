//! E1: the launch check of `@hoist_index_base` (design `E1-hoist-index-base.md`, section 3.3).
//!
//! The annotation's bound is a trusted claim about the kernel. What the runtime can check, at every launch, is
//! that the bound evaluated from the launch's own scalar arguments does not exceed 2^32: then the claim
//! `base + index < bound` implies the u32 sum does not wrap, so the rewritten read is the language's read.
//! Everything here is a pure function over the sidecar and the push-constant blob: no driver, no allocation at
//! launch time (the terms are resolved at load time).

use axc_codegen_cuda::{BoundTermMeta, CudaKernelMeta};
use axc_hir::ScalarTy;

use crate::error::{CudaError, IndexBaseRefusal};

/// The largest bound a launch may have (2^32).
pub const MAX_BOUND: u64 = 1 << 32;

/// A bound term with each scalar resolved to its push-constant byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PreparedTerm {
    Lit(u64),
    Scalar { offset: u32 },
    Add(Box<PreparedTerm>, Box<PreparedTerm>),
    Mul(Box<PreparedTerm>, Box<PreparedTerm>),
    Div(Box<PreparedTerm>, Box<PreparedTerm>),
}

/// One annotation, ready to evaluate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PreparedHoist {
    pub(crate) kernel: String,
    pub(crate) param: String,
    pub(crate) bound_text: String,
    pub(crate) term: PreparedTerm,
}

fn resolve(t: &BoundTermMeta, meta: &CudaKernelMeta, param: &str) -> Result<PreparedTerm, CudaError> {
    Ok(match t {
        BoundTermMeta::Lit(v) => PreparedTerm::Lit(*v),
        BoundTermMeta::Scalar { member_index, .. } => {
            let slot = meta.binding_plan.scalars.iter().find(|s| s.member_index == *member_index);
            match slot {
                Some(s) if s.ty == ScalarTy::U32 => PreparedTerm::Scalar { offset: s.offset },
                _ => {
                    return Err(CudaError::IndexBaseBadScalar {
                        kernel: meta.kernel_name.clone(),
                        param: param.to_owned(),
                        member_index: *member_index,
                    })
                }
            }
        }
        BoundTermMeta::Add(a, b) => PreparedTerm::Add(Box::new(resolve(a, meta, param)?), Box::new(resolve(b, meta, param)?)),
        BoundTermMeta::Mul(a, b) => PreparedTerm::Mul(Box::new(resolve(a, meta, param)?), Box::new(resolve(b, meta, param)?)),
        BoundTermMeta::Div(a, b) => PreparedTerm::Div(Box::new(resolve(a, meta, param)?), Box::new(resolve(b, meta, param)?)),
    })
}

/// Resolve every `index_base_hoists` entry of `meta` (called once, at load). A scalar that is not a u32 push-constant
/// slot refuses the load: it can only come from a tampered sidecar.
pub(crate) fn prepare_index_base(meta: &CudaKernelMeta) -> Result<Box<[PreparedHoist]>, CudaError> {
    meta.index_base_hoists
        .iter()
        .map(|h| {
            Ok(PreparedHoist {
                kernel: meta.kernel_name.clone(),
                param: h.param.clone(),
                bound_text: h.bound_text.clone(),
                term: resolve(&h.bound, meta, &h.param)?,
            })
        })
        .collect::<Result<Vec<PreparedHoist>, CudaError>>()
        .map(Vec::into_boxed_slice)
}

/// The u32 at `offset` in the std430 push-constant blob, little-endian.
pub(crate) fn push_u32(push_constants: &[u8], offset: u32) -> Result<u32, CudaError> {
    let start = offset as usize;
    match push_constants.get(start..start.saturating_add(4)) {
        Some(b) => Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        None => Err(CudaError::PushConstantSizeMismatch { expected: offset.saturating_add(4), got: push_constants.len() }),
    }
}

fn eval(t: &PreparedTerm, push_constants: &[u8]) -> Result<u64, IndexBaseRefusalOrIo> {
    Ok(match t {
        PreparedTerm::Lit(v) => *v,
        PreparedTerm::Scalar { offset } => u64::from(push_u32(push_constants, *offset).map_err(IndexBaseRefusalOrIo::Io)?),
        PreparedTerm::Add(a, b) => eval(a, push_constants)?
            .checked_add(eval(b, push_constants)?)
            .ok_or(IndexBaseRefusalOrIo::Refusal(IndexBaseRefusal::Overflow))?,
        PreparedTerm::Mul(a, b) => eval(a, push_constants)?
            .checked_mul(eval(b, push_constants)?)
            .ok_or(IndexBaseRefusalOrIo::Refusal(IndexBaseRefusal::Overflow))?,
        PreparedTerm::Div(a, b) => {
            let (n, d) = (eval(a, push_constants)?, eval(b, push_constants)?);
            n.checked_div(d).ok_or(IndexBaseRefusalOrIo::Refusal(IndexBaseRefusal::DivByZero))?
        }
    })
}

enum IndexBaseRefusalOrIo {
    Refusal(IndexBaseRefusal),
    Io(CudaError),
}

/// The launch check: evaluate every bound in checked u64 arithmetic and refuse the launch if a divisor is 0, any
/// step overflows, or a bound exceeds 2^32. Pure; it is the first statement of `CommandStream::dispatch`.
pub(crate) fn check_index_base(prepared: &[PreparedHoist], push_constants: &[u8]) -> Result<(), CudaError> {
    for h in prepared {
        let refuse = |reason: IndexBaseRefusal| CudaError::IndexBasePrecondition {
            kernel: h.kernel.clone(),
            param: h.param.clone(),
            bound_text: h.bound_text.clone(),
            reason,
        };
        match eval(&h.term, push_constants) {
            Ok(v) if v > MAX_BOUND => return Err(refuse(IndexBaseRefusal::BoundAbove2p32 { value: v })),
            Ok(_) => {}
            Err(IndexBaseRefusalOrIo::Refusal(r)) => return Err(refuse(r)),
            Err(IndexBaseRefusalOrIo::Io(e)) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::module::check_schema;
    use axc_codegen_cuda::{emit_cuda, CudaCodegenOptions, CudaKernelMeta};

    fn q4_meta() -> CudaKernelMeta {
        let a: std::collections::BTreeMap<String, i64> = [("lr".to_owned(), 256), ("tpb".to_owned(), 1)].into_iter().collect();
        let src = std::fs::read_to_string(format!("{}/../../examples/q4k_matvec_v32.axc", env!("CARGO_MANIFEST_DIR"))).unwrap();
        let src = axc_driver::substitute_strategy_holes(&src, &a);
        let (ast, lex, perr) = axc_parser::parse(&src);
        assert!(lex.is_empty() && perr.is_empty());
        let (hir, errs, _) = axc_hir::lower_module(&ast);
        assert!(errs.is_empty(), "{errs:?}");
        emit_cuda(&hir, &CudaCodegenOptions::default()).unwrap().meta
    }

    fn push(meta: &CudaKernelMeta, m: u32, k: u32) -> Vec<u8> {
        let mut blob = vec![0u8; meta.binding_plan.push_constant_total_bytes as usize];
        for s in &meta.binding_plan.scalars {
            let v = if s.name == "m" { m } else if s.name == "k" { k } else { 0 };
            blob[s.offset as usize..s.offset as usize + 4].copy_from_slice(&v.to_le_bytes());
        }
        blob
    }

    fn prepared(meta: &CudaKernelMeta) -> Box<[PreparedHoist]> {
        prepare_index_base(meta).expect("prepares")
    }

    // AT-3154 (a): the load rule.
    #[test]
    fn at_3154_the_schema_load_rule() {
        let mut m = q4_meta();
        assert_eq!(m.schema_version, 1002);
        assert!(check_schema(&m).is_ok(), "1002 with the field");
        m.index_base_hoists.clear();
        assert!(matches!(check_schema(&m), Err(CudaError::MetaSchemaMismatch { got: 1002, expected: 1001 })), "1002 without the field");
        m.schema_version = 1001;
        assert!(check_schema(&m).is_ok(), "1001 with no field");
        let mut with = q4_meta();
        with.schema_version = 1001;
        assert!(matches!(check_schema(&with), Err(CudaError::MetaSchemaMismatch { got: 1001, expected: 1002 })), "1001 with the field");
        with.schema_version = 1003;
        assert!(matches!(check_schema(&with), Err(CudaError::MetaSchemaMismatch { got: 1003, expected: 1002 })));
        m.schema_version = 1003;
        assert!(matches!(check_schema(&m), Err(CudaError::MetaSchemaMismatch { got: 1003, expected: 1001 })));
    }

    // AT-3154 (a), r4 (design 3.9): the source hash at load.
    #[test]
    fn at_3154_the_source_hash_is_checked_for_1002_only() {
        use crate::module::check_source_hash;
        let meta = q4_meta();
        let art = axc_codegen_cuda::CudaKernelArtifact { source: "// whatever".to_owned(), meta: meta.clone() };
        // The meta's own hash is of the emitted text, so an edited source is refused with both values.
        let got = xxhash_rust::xxh3::xxh3_64(b"// whatever");
        match check_source_hash(&art) {
            Err(CudaError::SourceHashMismatch { expected, got: g, .. }) => assert_eq!((expected, g), (meta.source_hash, got)),
            other => panic!("{other:?}"),
        }
        // The emitted pair is accepted.
        let mut ok = art.clone();
        ok.meta.source_hash = got;
        assert!(check_source_hash(&ok).is_ok());
        // 1001 with a mismatching hash is still accepted (the R5 variant path).
        let mut old = art;
        old.meta.index_base_hoists.clear();
        old.meta.schema_version = 1001;
        assert!(check_source_hash(&old).is_ok());
    }

    #[test]
    fn at_3154_prepare_refuses_a_non_u32_or_missing_slot() {
        let mut meta = q4_meta();
        assert_eq!(prepared(&meta).len(), 1);
        // A slot that does not exist.
        let mut bad = meta.clone();
        bad.index_base_hoists[0].bound = BoundTermMeta::Scalar { member_index: 77, name: "zz".into() };
        assert!(matches!(prepare_index_base(&bad), Err(CudaError::IndexBaseBadScalar { member_index: 77, .. })));
        // A slot that is not u32.
        meta.binding_plan.scalars[0].ty = ScalarTy::F32;
        assert!(matches!(prepare_index_base(&meta), Err(CudaError::IndexBaseBadScalar { member_index: 0, .. })));
    }

    // AT-3154 (b): evaluation.
    fn lit(v: u64) -> Box<BoundTermMeta> {
        Box::new(BoundTermMeta::Lit(v))
    }
    fn sc(i: u32, n: &str) -> Box<BoundTermMeta> {
        Box::new(BoundTermMeta::Scalar { member_index: i, name: n.into() })
    }
    fn with_bound(b: BoundTermMeta) -> (CudaKernelMeta, Box<[PreparedHoist]>) {
        let mut meta = q4_meta();
        meta.index_base_hoists[0].bound = b;
        let p = prepared(&meta);
        (meta, p)
    }
    fn reason(r: Result<(), CudaError>) -> IndexBaseRefusal {
        match r {
            Err(CudaError::IndexBasePrecondition { reason, .. }) => reason,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn at_3154_evaluation_floor_division_zero_divisor_and_overflow() {
        // floor division: div(k, 256) at k = 4351 is 16, not 17.
        let (meta, p) = with_bound(BoundTermMeta::Div(sc(1, "k"), lit(256)));
        assert!(check_index_base(&p, &push(&meta, 1, 4351)).is_ok());
        let (meta, p) = with_bound(BoundTermMeta::Add(Box::new(BoundTermMeta::Div(sc(1, "k"), lit(256))), lit(1 << 32)));
        // 16 + 2^32 > 2^32: refused with the exact value, so floor(4351/256) = 16.
        assert_eq!(reason(check_index_base(&p, &push(&meta, 1, 4351))), IndexBaseRefusal::BoundAbove2p32 { value: (1 << 32) + 16 });
        // a divisor of 0 at run time: div(256, k) at k = 0.
        let (meta, p) = with_bound(BoundTermMeta::Div(lit(256), sc(1, "k")));
        assert_eq!(reason(check_index_base(&p, &push(&meta, 1, 0))), IndexBaseRefusal::DivByZero);
        assert!(check_index_base(&p, &push(&meta, 1, 8)).is_ok());
        // five nested mul of 4294967295.
        let mut t = BoundTermMeta::Lit(4_294_967_295);
        for _ in 0..4 {
            t = BoundTermMeta::Mul(Box::new(t), lit(4_294_967_295));
        }
        let (meta, p) = with_bound(t);
        assert_eq!(reason(check_index_base(&p, &push(&meta, 1, 256))), IndexBaseRefusal::Overflow);
        // an intermediate overflow that a div would bring back under 2^32: still refused.
        let inner = BoundTermMeta::Mul(lit(4_294_967_295), Box::new(BoundTermMeta::Mul(lit(4_294_967_295), lit(4_294_967_295))));
        let (meta, p) = with_bound(BoundTermMeta::Div(Box::new(inner), lit(4_294_967_295)));
        assert_eq!(reason(check_index_base(&p, &push(&meta, 1, 256))), IndexBaseRefusal::Overflow);
    }

    /// QA F-1: the one number the soundness argument rests on. A bound of exactly 2^32 is accepted, 2^32 + 1 is refused
    /// with its value, 2^32 - 1 is accepted. Built from literals and a scalar, so it does not depend on Q4's factor 9.
    #[test]
    fn at_3154_the_bound_2_pow_32_is_accepted_and_one_above_is_refused() {
        let two32: u64 = 1 << 32;
        for (term, want) in [
            (BoundTermMeta::Lit(two32), Ok(())),
            (BoundTermMeta::Lit(two32 - 1), Ok(())),
            (BoundTermMeta::Lit(two32 + 1), Err(two32 + 1)),
            // 2^16 * 2^16, and one more.
            (BoundTermMeta::Mul(lit(1 << 16), lit(1 << 16)), Ok(())),
            (BoundTermMeta::Add(Box::new(BoundTermMeta::Mul(lit(1 << 16), lit(1 << 16))), lit(1)), Err(two32 + 1)),
            // a scalar times a literal: m * 16 at m = 2^28 and 2^28 + 1.
            (BoundTermMeta::Mul(sc(0, "m"), lit(16)), Ok(())),
        ] {
            let (meta, p) = with_bound(term.clone());
            let r = check_index_base(&p, &push(&meta, 1 << 28, 1));
            match want {
                Ok(()) => assert!(r.is_ok(), "{term:?}: {r:?}"),
                Err(v) => assert_eq!(reason(r), IndexBaseRefusal::BoundAbove2p32 { value: v }, "{term:?}"),
            }
        }
        let (meta, p) = with_bound(BoundTermMeta::Mul(sc(0, "m"), lit(16)));
        assert_eq!(reason(check_index_base(&p, &push(&meta, (1 << 28) + 1, 1))), IndexBaseRefusal::BoundAbove2p32 { value: two32 + 16 });
        assert!(check_index_base(&p, &push(&meta, (1 << 28) - 1, 1)).is_ok());
    }

    #[test]
    fn at_3154_push_u32_is_little_endian_and_refuses_past_the_blob() {
        let blob = [0u8, 0, 0, 0, 0x78, 0x56, 0x34, 0x12];
        assert_eq!(push_u32(&blob, 4).unwrap(), 0x1234_5678);
        assert_eq!(push_u32(&blob, 0).unwrap(), 0);
        assert!(matches!(push_u32(&blob, 5), Err(CudaError::PushConstantSizeMismatch { .. })));
        assert!(matches!(push_u32(&blob, 8), Err(CudaError::PushConstantSizeMismatch { .. })));
        assert!(matches!(push_u32(&blob, u32::MAX), Err(CudaError::PushConstantSizeMismatch { .. })));
    }

    // AT-3154 (c): the Q4 table.
    #[test]
    fn at_3154_the_q4_table() {
        let meta = q4_meta();
        let p = prepared(&meta);
        for k in [4096u32, 4608, 12288, 256 * 65536] {
            let nv = 9 * u64::from(k / 256);
            let m_max = (MAX_BOUND / nv) as u32;
            assert!(check_index_base(&p, &push(&meta, m_max, k)).is_ok(), "k={k} m={m_max}");
            assert!(u64::from(m_max) * nv <= MAX_BOUND);
            let e = reason(check_index_base(&p, &push(&meta, m_max + 1, k)));
            assert_eq!(e, IndexBaseRefusal::BoundAbove2p32 { value: u64::from(m_max + 1) * nv }, "k={k}");
        }
        for (m, k) in [(1024u32, 4096u32), (4096, 4096), (12288, 4096), (4096, 12288)] {
            assert!(check_index_base(&p, &push(&meta, m, k)).is_ok(), "{m}x{k}");
        }
        // M = 0 and the invalid-K guard path both pass: the bound is 0 and m * 9 * 16.
        assert!(check_index_base(&p, &push(&meta, 0, 4096)).is_ok());
        assert!(check_index_base(&p, &push(&meta, 300, 4224)).is_ok());
        // The refusal names the kernel, the buffer and the bound text.
        let msg = check_index_base(&p, &push(&meta, 29_826_162, 4096)).unwrap_err().to_string();
        assert!(msg.contains("q4k_matvec_v32") && msg.contains("mul(m, mul(9, div(k, 256)))") && msg.contains("above 2^32"), "{msg}");
    }

    #[test]
    fn at_3154_a_kernel_without_hoists_prepares_nothing_and_checks_nothing() {
        let (ast, _, _) = axc_parser::parse("@kernel @workgroup(32,1,1) fn z(n: u32, y: buffer[u32]) -> void { y[0u32] = n; return; }");
        let (hir, _, _) = axc_hir::lower_module(&ast);
        let meta = emit_cuda(&hir, &CudaCodegenOptions::default()).unwrap().meta;
        let p = prepare_index_base(&meta).unwrap();
        assert!(p.is_empty());
        assert!(check_index_base(&p, &[]).is_ok());
    }
}
