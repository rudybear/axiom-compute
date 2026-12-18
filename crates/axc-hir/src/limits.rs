//! Target-independent codegen limitations, checked on typed HIR (CU1a, design §3.1).
//!
//! Some programs are well-typed but cannot be lowered by any backend today. They used to
//! surface as a SPIR-V codegen error (`BodyCodegenError::ReturnInsideLoopDeferred`). The
//! CUDA backend must accept no more than SPIR-V does, so the rule lives here, in one HIR
//! pass that both drivers call before codegen. The SPIR-V codegen backstop is unchanged.

use axc_lexer::Span;
use crate::control_flow::{HirElse, HirIf};
use crate::expr::HirStmt;
use crate::hir::{Kernel, KernelBody};

/// Which limitation a [`LimitViolation`] reports. One variant per rule in this module.
///
/// The `classify` inventory test in `axc-codegen` maps every `BodyCodegenError` variant to
/// one of these (or to "coopmat only" / "internal"), so a new codegen limitation cannot be
/// added without either mirroring it here or saying why not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitKind {
    /// `return;` lexically inside a `while` or `for` body.
    ReturnInsideLoop,
}

/// Every rule this module implements, for the inventory test.
pub const ALL_LIMIT_KINDS: &[LimitKind] = &[LimitKind::ReturnInsideLoop];

/// One violated codegen limit.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum LimitViolation {
    /// The message is word-for-word the one `BodyCodegenError::ReturnInsideLoopDeferred`
    /// has always printed, so the SPIR-V path reports the same text as before.
    #[error("return inside a loop is not yet supported in M1.3 (AT-323); restructure as `break;` + result variable, or move the return to after the loop")]
    ReturnInsideLoop { span: Span },
}

impl LimitViolation {
    /// The rule that produced this violation.
    pub fn kind(&self) -> LimitKind {
        match self {
            LimitViolation::ReturnInsideLoop { .. } => LimitKind::ReturnInsideLoop,
        }
    }

    /// Source span of the offending construct.
    pub fn span(&self) -> Span {
        match self {
            LimitViolation::ReturnInsideLoop { span } => *span,
        }
    }
}

/// Collect every codegen limitation `kernel` violates, in source order.
///
/// Pure and total: an empty kernel has none.
pub fn check_codegen_limits(kernel: &Kernel) -> Vec<LimitViolation> {
    let mut out: Vec<LimitViolation> = Vec::new();
    if let KernelBody::Typed(tb) = &kernel.body {
        walk(&tb.stmts, 0, &mut out);
    }
    out
}

fn walk(stmts: &[HirStmt], loop_depth: u32, out: &mut Vec<LimitViolation>) {
    for s in stmts {
        match s {
            HirStmt::Return { span } => {
                if loop_depth > 0 {
                    out.push(LimitViolation::ReturnInsideLoop { span: *span });
                }
            }
            HirStmt::If(i) => walk_if(i, loop_depth, out),
            HirStmt::ForRange(f) => walk(&f.body, loop_depth + 1, out),
            HirStmt::While(w) => walk(&w.body, loop_depth + 1, out),
            HirStmt::Let { .. }
            | HirStmt::Assign { .. }
            | HirStmt::BufferWrite { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::CoopMatStore { .. }
            | HirStmt::SharedWrite { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayWrite { .. }
            | HirStmt::VectorLoad4 { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }
}

fn walk_if(i: &HirIf, loop_depth: u32, out: &mut Vec<LimitViolation>) {
    walk(&i.then_block, loop_depth, out);
    match i.else_arm.as_deref() {
        None => {}
        Some(HirElse::Block(b)) => walk(b, loop_depth, out),
        Some(HirElse::If(inner)) => walk_if(inner, loop_depth, out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower_module;

    fn kernel_of(src: &str) -> Kernel {
        let (ast, lex, parse) = axc_parser::parse(src);
        assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
        let (hir, errs, _) = lower_module(&ast);
        assert!(errs.is_empty(), "hir errors: {errs:?}");
        hir.kernels.into_iter().next().expect("one kernel")
    }

    #[test]
    fn return_in_while_is_flagged() {
        let k = kernel_of("@kernel @workgroup(1,1,1) fn k(n: u32) -> void { let mut i: u32 = 0u32; while i < n { if i == 3u32 { return; } i = i + 1u32; } return; }");
        let v = check_codegen_limits(&k);
        assert_eq!(v.len(), 1, "{v:?}");
        assert_eq!(v[0].kind(), LimitKind::ReturnInsideLoop);
    }

    #[test]
    fn return_in_for_else_if_is_flagged() {
        let k = kernel_of("@kernel @workgroup(1,1,1) fn k(n: u32) -> void { for i in range(0u32, n) { if i == 1u32 { let a: u32 = 1u32; } else if i == 2u32 { return; } } return; }");
        assert_eq!(check_codegen_limits(&k).len(), 1);
    }

    #[test]
    fn return_outside_loop_is_clean() {
        let k = kernel_of("@kernel @workgroup(1,1,1) fn k(n: u32) -> void { if n == 0u32 { return; } for i in range(0u32, n) { let a: u32 = i; } return; }");
        assert!(check_codegen_limits(&k).is_empty());
    }

    #[test]
    fn empty_kernel_is_clean() {
        let k = kernel_of("@kernel @workgroup(1,1,1) fn k() -> void { return; }");
        assert!(check_codegen_limits(&k).is_empty());
    }

    #[test]
    fn message_matches_codegen_backstop() {
        let v = LimitViolation::ReturnInsideLoop { span: Span { start: 0, end: 1 } };
        let m = v.to_string();
        assert!(m.starts_with("return inside a loop is not yet supported in M1.3 (AT-323)"), "{m}");
    }

    #[test]
    fn all_kinds_inventory_is_nonempty_and_unique() {
        assert!(!ALL_LIMIT_KINDS.is_empty());
        assert_eq!(ALL_LIMIT_KINDS[0], LimitKind::ReturnInsideLoop);
    }
}
