//! Literal shuffle lanes and xor masks that no 32-lane subgroup has (CU2 fix round, design §0.5
//! item 9). One walker, used by the HIR lowering (`HirError` under `@subgroup_size(32)`, a warning
//! otherwise) and by the CUDA support check (`CudaUnsupported::ShuffleLaneOutOfRange`).
//!
//! Only a LITERAL operand is checked: a lane computed at run time is the program's own business
//! (the SPIR-V result for an out-of-range lane is undefined, and CUDA wraps it with `& 31`).

use axc_lexer::Span;
use crate::control_flow::{HirElse, HirIf};
use crate::expr::{HirExpr, HirExprKind, HirStmt};
use crate::hir::KernelBody;
use crate::subgroup::SubgroupOp;

/// A `subgroup_shuffle` lane or `subgroup_shuffle_xor` mask literal that is at least 32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShuffleLiteralLane {
    /// `Shuffle` or `ShuffleXor`.
    pub op: SubgroupOp,
    /// The literal value.
    pub value: u64,
    /// Span of the whole call.
    pub span: Span,
}

/// Every literal lane or mask of at least 32 in a kernel body, in source order.
pub fn shuffle_literals_out_of_range(body: &KernelBody) -> Vec<ShuffleLiteralLane> {
    let mut out: Vec<ShuffleLiteralLane> = Vec::new();
    if let KernelBody::Typed(tb) = body {
        stmts(&tb.stmts, &mut out);
    }
    out
}

fn stmts(list: &[HirStmt], out: &mut Vec<ShuffleLiteralLane>) {
    for s in list {
        stmt(s, out);
    }
}

fn if_stmt(i: &HirIf, out: &mut Vec<ShuffleLiteralLane>) {
    expr(&i.cond, out);
    stmts(&i.then_block, out);
    match i.else_arm.as_deref() {
        None => {}
        Some(HirElse::Block(b)) => stmts(b, out),
        Some(HirElse::If(n)) => if_stmt(n, out),
    }
}

fn stmt(s: &HirStmt, out: &mut Vec<ShuffleLiteralLane>) {
    match s {
        HirStmt::Let { init, .. } => expr(init, out),
        HirStmt::Assign { value, .. } => expr(value, out),
        HirStmt::BufferWrite { index, value, .. }
        | HirStmt::SharedWrite { index, value, .. }
        | HirStmt::LocalArrayWrite { index, value, .. } => {
            expr(index, out);
            expr(value, out);
        }
        HirStmt::VectorLoad4 { vec_index, .. } => expr(vec_index, out),
        HirStmt::If(i) => if_stmt(i, out),
        HirStmt::ForRange(f) => {
            expr(&f.start, out);
            expr(&f.end, out);
            stmts(&f.body, out);
        }
        HirStmt::While(w) => {
            expr(&w.cond, out);
            stmts(&w.body, out);
        }
        HirStmt::CoopMatStore { element_offset, stride, .. } => {
            expr(element_offset, out);
            expr(stride, out);
        }
        HirStmt::Return { .. }
        | HirStmt::Break { .. }
        | HirStmt::Continue { .. }
        | HirStmt::Barrier { .. }
        | HirStmt::SharedDeclMarker { .. }
        | HirStmt::LocalArrayDeclMarker { .. } => {}
    }
}

fn expr(e: &HirExpr, out: &mut Vec<ShuffleLiteralLane>) {
    match &e.kind {
        HirExprKind::IntLit { .. }
        | HirExprKind::FloatLit { .. }
        | HirExprKind::BoolLit(_)
        | HirExprKind::LocalRead(_)
        | HirExprKind::GidBuiltin { .. }
        | HirExprKind::LocalInvocationIdBuiltin { .. } => {}
        HirExprKind::Unary { operand, .. } => expr(operand, out),
        HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::ShortCircuit { lhs, rhs, .. } => {
            expr(lhs, out);
            expr(rhs, out);
        }
        HirExprKind::SubgroupBuiltin { op, args } => {
            if matches!(op, SubgroupOp::Shuffle | SubgroupOp::ShuffleXor) {
                if let Some(HirExprKind::IntLit { value }) = args.get(1).map(|a| &a.kind) {
                    if value.bits >= 32 {
                        out.push(ShuffleLiteralLane { op: *op, value: value.bits, span: e.span });
                    }
                }
            }
            for a in args {
                expr(a, out);
            }
        }
        HirExprKind::BitwiseBuiltin { args, .. }
        | HirExprKind::ExtInstBuiltin { args, .. }
        | HirExprKind::Q4_0Builtin { args, .. }
        | HirExprKind::CoopMatBuiltin { args, .. } => {
            for a in args {
                expr(a, out);
            }
        }
        HirExprKind::BufferRead { index, .. }
        | HirExprKind::SharedRead { index, .. }
        | HirExprKind::LocalArrayRead { index, .. } => expr(index, out),
        HirExprKind::ScalarCast { arg, .. } => expr(arg, out),
    }
}
