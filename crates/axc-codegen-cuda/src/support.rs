//! What the CUDA backend cannot (yet) emit, and the shared-memory arena layout (design §4.2).
//!
//! [`check_cuda_support`] collects *all* problems rather than stopping at the first: CUDA-only
//! restrictions, uniformity violations (errors here, warnings on SPIR-V), and the target
//! independent codegen limits. A program the SPIR-V backend accepts is accepted here unless
//! one of the variants below says otherwise.

use axc_hir::control_flow::{HirElse, HirIf};
use axc_hir::{
    analyze_uniformity, check_codegen_limits, HirExpr, HirExprKind, HirStmt, Kernel, KernelBody,
    LimitViolation, NonUniformReason, ScalarTy, SubgroupFacts, UniformitySite,
};
use axc_hir::expr::{BindingTy, UnaryOp};
use axc_lexer::Span;

/// Static `__shared__` is capped at 48 KiB on every supported device.
pub const STATIC_SHARED_LIMIT_BYTES: u32 = 49_152;

/// One reason a kernel cannot be emitted as CUDA C.
#[derive(Debug, Clone, PartialEq, thiserror::Error, miette::Diagnostic)]
pub enum CudaUnsupported {
    /// Cooperative-matrix (tensor-core) kernels stay on Vulkan.
    #[error("cooperative-matrix construct `{builtin}` is Vulkan-only; the CUDA target does not support it")]
    CooperativeMatrix { builtin: &'static str, span: Span },
    /// A collective, shuffle or barrier that is not reached by every lane or thread it needs.
    #[error("{site} is not reached uniformly: it is {reason}; on CUDA a lane that skips a full-mask collective or `__syncthreads` is undefined behaviour")]
    NonUniform { site: UniformitySite, reason: NonUniformReason, span: Span },
    /// A target-independent codegen limit (the CUDA target accepts no more than SPIR-V).
    #[error("{0}")]
    Limit(LimitViolation),
    /// Static `__shared__` memory exceeds 48 KiB.
    #[error("shared memory arena needs {bytes} bytes; the static `__shared__` limit is {limit}")]
    SharedMemoryExceedsStaticLimit { bytes: u32, limit: u32 },
    /// CUDA warps are 32 lanes.
    #[error("`@subgroup_size({declared})` cannot be honoured on CUDA: warps have 32 lanes")]
    SubgroupSizeUnsupported { declared: u32 },
    /// A literal shuffle lane or xor mask of at least 32: a CUDA warp has 32 lanes.
    #[error("`{op}` with the literal {value}: a CUDA warp has 32 lanes, so the lane or mask must be at most 31")]
    ShuffleLaneOutOfRange { op: &'static str, value: u64, span: Span },
    /// f16 arithmetic and comparison arrive in CU5; f16 storage and conversions work today.
    #[error("f16 arithmetic or comparison is not yet supported on the CUDA target (f16 storage, copies and conversions are)")]
    F16ArithmeticNotYetSupported { span: Span },
}

/// Where each `shared[T, N]` array sits in the single emitted arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaLayout {
    /// Byte offset of each array, in declaration order.
    pub offsets: Vec<u32>,
    /// Arena size: the end of the last array rounded up to 16. Zero when there are no arrays.
    pub total_bytes: u32,
}

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

/// Lay the kernel's shared arrays out in declaration order, each at an offset aligned to
/// `max(16, element size)`, and round the total up to 16.
///
/// The checked size is the emitted size: the emitter declares exactly one
/// `__shared__ __align__(16) unsigned char axc_smem[total_bytes]` (design CRITICAL-6).
pub fn arena_layout(kernel: &Kernel) -> ArenaLayout {
    let mut offsets: Vec<u32> = Vec::new();
    let mut cursor: u64 = 0;
    if let KernelBody::Typed(tb) = &kernel.body {
        for s in &tb.shared {
            let align: u64 = u64::from(s.ty.elem_byte_size()).max(16);
            let off: u64 = align_up(cursor, align);
            offsets.push(u32::try_from(off).unwrap_or(u32::MAX));
            cursor = off + s.ty.total_byte_size();
        }
    }
    let total: u64 = align_up(cursor, 16);
    ArenaLayout { offsets, total_bytes: u32::try_from(total).unwrap_or(u32::MAX) }
}

/// Collect every reason `kernel` cannot be emitted as CUDA C. Empty means it can.
pub fn check_cuda_support(kernel: &Kernel) -> Vec<CudaUnsupported> {
    let mut out: Vec<CudaUnsupported> = Vec::new();

    if kernel.annotations.cooperative_matrix {
        out.push(CudaUnsupported::CooperativeMatrix { builtin: "@cooperative_matrix", span: kernel.span });
    }
    if let KernelBody::Typed(tb) = &kernel.body {
        if !tb.coopmat2.decode_fns.is_empty() {
            out.push(CudaUnsupported::CooperativeMatrix { builtin: "@decode function", span: kernel.span });
        }
        // One diagnostic for the matrix bindings as a whole: they all say the same thing.
        if let Some(b) = tb.bindings.iter().find(|b| matches!(b.ty, BindingTy::CoopMatrix(_))) {
            out.push(CudaUnsupported::CooperativeMatrix { builtin: "matrix binding", span: b.span });
        }
        let mut w: Walker<'_> = Walker { out: &mut out };
        w.stmts(&tb.stmts);
    }

    for f in axc_hir::shuffle_literals_out_of_range(&kernel.body) {
        out.push(CudaUnsupported::ShuffleLaneOutOfRange { op: f.op.source_name(), value: f.value, span: f.span });
    }
    for v in analyze_uniformity(kernel, SubgroupFacts::CUDA) {
        out.push(CudaUnsupported::NonUniform { site: v.site, reason: v.reason, span: v.span });
    }
    for l in check_codegen_limits(kernel) {
        out.push(CudaUnsupported::Limit(l));
    }

    let layout: ArenaLayout = arena_layout(kernel);
    if layout.total_bytes > STATIC_SHARED_LIMIT_BYTES {
        out.push(CudaUnsupported::SharedMemoryExceedsStaticLimit {
            bytes: layout.total_bytes,
            limit: STATIC_SHARED_LIMIT_BYTES,
        });
    }
    out
}

/// Finds the constructs that are rejected by looking at one node (coopmat, f16 arithmetic).
struct Walker<'o> {
    out: &'o mut Vec<CudaUnsupported>,
}

impl Walker<'_> {
    fn stmts(&mut self, stmts: &[HirStmt]) {
        for s in stmts {
            self.stmt(s);
        }
    }

    fn if_stmt(&mut self, i: &HirIf) {
        self.expr(&i.cond);
        self.stmts(&i.then_block);
        match i.else_arm.as_deref() {
            None => {}
            Some(HirElse::Block(b)) => self.stmts(b),
            Some(HirElse::If(n)) => self.if_stmt(n),
        }
    }

    fn stmt(&mut self, s: &HirStmt) {
        match s {
            HirStmt::Let { init, .. } => self.expr(init),
            HirStmt::Assign { value, .. } => self.expr(value),
            HirStmt::BufferWrite { index, value, .. }
            | HirStmt::SharedWrite { index, value, .. }
            | HirStmt::LocalArrayWrite { index, value, .. } => {
                self.expr(index);
                self.expr(value);
            }
            HirStmt::VectorLoad4 { vec_index, .. } => self.expr(vec_index),
            HirStmt::If(i) => self.if_stmt(i),
            HirStmt::ForRange(f) => {
                self.expr(&f.start);
                self.expr(&f.end);
                self.stmts(&f.body);
            }
            HirStmt::While(w) => {
                self.expr(&w.cond);
                self.stmts(&w.body);
            }
            HirStmt::CoopMatStore { layout, span, element_offset, stride, .. } => {
                let name: &'static str = match layout {
                    axc_hir::coopmat::CoopMatStoreLayout::RowMajor => "coopmat_store",
                    axc_hir::coopmat::CoopMatStoreLayout::ColMajor => "coopmat_store_col",
                };
                self.out.push(CudaUnsupported::CooperativeMatrix { builtin: name, span: *span });
                self.expr(element_offset);
                self.expr(stride);
            }
            HirStmt::Return { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }

    fn expr(&mut self, e: &HirExpr) {
        match &e.kind {
            HirExprKind::IntLit { .. }
            | HirExprKind::FloatLit { .. }
            | HirExprKind::BoolLit(_)
            | HirExprKind::LocalRead(_)
            | HirExprKind::GidBuiltin { .. }
            | HirExprKind::LocalInvocationIdBuiltin { .. } => {}
            HirExprKind::Unary { op, operand } => {
                if *op == UnaryOp::Neg && operand.ty == ScalarTy::F16 {
                    self.out.push(CudaUnsupported::F16ArithmeticNotYetSupported { span: e.span });
                }
                self.expr(operand);
            }
            HirExprKind::Binary { lhs, rhs, .. } => {
                if lhs.ty == ScalarTy::F16 || rhs.ty == ScalarTy::F16 || e.ty == ScalarTy::F16 {
                    self.out.push(CudaUnsupported::F16ArithmeticNotYetSupported { span: e.span });
                }
                self.expr(lhs);
                self.expr(rhs);
            }
            HirExprKind::ShortCircuit { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            HirExprKind::BitwiseBuiltin { args, .. }
            | HirExprKind::SubgroupBuiltin { args, .. }
            | HirExprKind::ExtInstBuiltin { args, .. }
            | HirExprKind::Q4_0Builtin { args, .. } => {
                for a in args {
                    self.expr(a);
                }
            }
            HirExprKind::BufferRead { index, .. }
            | HirExprKind::SharedRead { index, .. }
            | HirExprKind::LocalArrayRead { index, .. } => self.expr(index),
            HirExprKind::ScalarCast { arg, .. } => self.expr(arg),
            HirExprKind::CoopMatBuiltin { op, args, .. } => {
                self.out.push(CudaUnsupported::CooperativeMatrix { builtin: op.source_name(), span: e.span });
                for a in args {
                    self.expr(a);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel_of(src: &str) -> Kernel {
        let (ast, lex, parse) = axc_parser::parse(src);
        assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
        let (hir, errs, _) = axc_hir::lower_module(&ast);
        assert!(errs.is_empty(), "hir errors: {errs:?}");
        hir.kernels.into_iter().next().expect("one kernel")
    }

    #[test]
    fn arena_alignment_and_rounding() {
        let k = kernel_of("@kernel @workgroup(64,1,1) fn k() -> void { shared a: shared[u8, 17]; shared b: shared[f64, 3]; shared c: shared[u8, 1]; return; }");
        let l = arena_layout(&k);
        // a: 0..17; b aligned to 16 -> 32..56; c aligned to 16 -> 64..65; total 80.
        assert_eq!(l.offsets, vec![0, 32, 64]);
        assert_eq!(l.total_bytes, 80);
    }

    #[test]
    fn no_shared_means_no_arena() {
        let k = kernel_of("@kernel @workgroup(64,1,1) fn k() -> void { return; }");
        assert_eq!(arena_layout(&k).total_bytes, 0);
        assert!(check_cuda_support(&k).is_empty());
    }

    #[test]
    fn subgroup_size_variant_displays() {
        let m = CudaUnsupported::SubgroupSizeUnsupported { declared: 64 }.to_string();
        assert!(m.contains("64") && m.contains("32 lanes"), "{m}");
    }
}
