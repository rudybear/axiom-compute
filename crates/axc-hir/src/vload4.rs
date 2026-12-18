//! `vload4` support (CU2, design §8.1): the whole-kernel rule on vector buffers.
//!
//! A buffer that is the source of a `vload4` is declared on SPIR-V as a runtime array of
//! `vec4`, with a 16-byte stride. Scalar `buf[i]` reads and writes are still possible (they
//! become a two-index access chain), but every other way of touching the buffer assumes an
//! element-typed array: `ptr_read_*` is byte addressed, coopmat load/store use an element
//! pointer and a stride, `coopmat_load_decode` goes through a decode function. Those are
//! rejected for such a buffer (`Vload4BufferUsedByOtherAccess`).
//!
//! The pass here is pure: it walks the typed statements of a kernel and reports every
//! such use together with the buffer-only slot (the 0-based position among buffer params).

use axc_lexer::Span;

use crate::control_flow::HirElse;
use crate::coopmat::CoopMatLoadSource;
use crate::expr::{HirExpr, HirExprKind, HirStmt};

/// One non-scalar use of a buffer: the buffer-only slot, what used it, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtherBufferUse {
    /// 0-based position of the buffer among the buffer params.
    pub slot: u32,
    /// What touched the buffer (`ptr_read_u8_zext`, `coopmat_load`, ...).
    pub what: &'static str,
    /// Source span of the use.
    pub span: Span,
}

/// Collect the buffer slots that are the source of some `vload4` in `stmts`.
pub fn vector_load_slots(stmts: &[HirStmt]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    walk_stmts(stmts, &mut |s| {
        if let HirStmt::VectorLoad4 { buffer_binding, .. } = s {
            if !out.contains(buffer_binding) {
                out.push(*buffer_binding);
            }
        }
    }, &mut |_| {});
    out.sort_unstable();
    out
}

/// Collect the ids of the local arrays that are the destination of some `vload4`.
pub fn vector_load_dst_arrays(stmts: &[HirStmt]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    walk_stmts(stmts, &mut |s| {
        if let HirStmt::VectorLoad4 { local_array_id, .. } = s {
            if !out.contains(local_array_id) {
                out.push(*local_array_id);
            }
        }
    }, &mut |_| {});
    out.sort_unstable();
    out
}

/// Collect every use of a buffer other than scalar `buf[i]` / `buf[i] = v` / `vload4`.
pub fn other_buffer_uses(stmts: &[HirStmt]) -> Vec<OtherBufferUse> {
    let out: std::cell::RefCell<Vec<OtherBufferUse>> = std::cell::RefCell::new(Vec::new());
    walk_stmts(
        stmts,
        &mut |s| {
            if let HirStmt::CoopMatStore { store_source, span, .. } = s {
                match store_source {
                    CoopMatLoadSource::Buffer(slot) => {
                        out.borrow_mut().push(OtherBufferUse { slot: *slot, what: "coopmat_store", span: *span })
                    }
                    CoopMatLoadSource::BufferDecode { slot, .. } => {
                        out.borrow_mut().push(OtherBufferUse { slot: *slot, what: "coopmat_store", span: *span })
                    }
                    CoopMatLoadSource::Shared(_) => {}
                }
            }
        },
        &mut |e| match &e.kind {
            HirExprKind::Q4_0Builtin { op, buf_param_index: Some(slot), .. } => {
                out.borrow_mut().push(OtherBufferUse { slot: *slot, what: op_name_of_q4(*op), span: e.span });
            }
            HirExprKind::CoopMatBuiltin { source: Some(src), .. } => match src {
                CoopMatLoadSource::Buffer(slot) => {
                    out.borrow_mut().push(OtherBufferUse { slot: *slot, what: "coopmat_load", span: e.span })
                }
                CoopMatLoadSource::BufferDecode { slot, .. } => {
                    out.borrow_mut().push(OtherBufferUse { slot: *slot, what: "coopmat_load_decode", span: e.span })
                }
                CoopMatLoadSource::Shared(_) => {}
            },
            _ => {}
        },
    );
    out.into_inner()
}

fn op_name_of_q4(op: crate::q4_0::Q4_0Builtin) -> &'static str {
    use crate::q4_0::Q4_0Builtin as B;
    match op {
        B::PtrReadU8Zext => "ptr_read_u8_zext",
        B::PtrReadU16Zext => "ptr_read_u16_zext",
        _ => "a byte-pointer builtin",
    }
}

/// Walk every statement (recursively, including nested blocks) calling `on_stmt`, and every
/// expression reachable from them (recursively) calling `on_expr`.
fn walk_stmts(
    stmts: &[HirStmt],
    on_stmt: &mut dyn FnMut(&HirStmt),
    on_expr: &mut dyn FnMut(&HirExpr),
) {
    for s in stmts {
        on_stmt(s);
        match s {
            HirStmt::Let { init, .. } => walk_expr(init, on_expr),
            HirStmt::Assign { value, .. } => walk_expr(value, on_expr),
            HirStmt::BufferWrite { index, value, .. }
            | HirStmt::SharedWrite { index, value, .. }
            | HirStmt::LocalArrayWrite { index, value, .. } => {
                walk_expr(index, on_expr);
                walk_expr(value, on_expr);
            }
            HirStmt::VectorLoad4 { vec_index, .. } => walk_expr(vec_index, on_expr),
            HirStmt::CoopMatStore { element_offset, stride, .. } => {
                walk_expr(element_offset, on_expr);
                walk_expr(stride, on_expr);
            }
            HirStmt::If(i) => walk_if(i, on_stmt, on_expr),
            HirStmt::ForRange(f) => {
                walk_expr(&f.start, on_expr);
                walk_expr(&f.end, on_expr);
                walk_stmts(&f.body, on_stmt, on_expr);
            }
            HirStmt::While(w) => {
                walk_expr(&w.cond, on_expr);
                walk_stmts(&w.body, on_stmt, on_expr);
            }
            HirStmt::Return { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }
}

fn walk_if(
    i: &crate::control_flow::HirIf,
    on_stmt: &mut dyn FnMut(&HirStmt),
    on_expr: &mut dyn FnMut(&HirExpr),
) {
    walk_expr(&i.cond, on_expr);
    walk_stmts(&i.then_block, on_stmt, on_expr);
    match i.else_arm.as_deref() {
        None => {}
        Some(HirElse::Block(b)) => walk_stmts(b, on_stmt, on_expr),
        Some(HirElse::If(inner)) => walk_if(inner, on_stmt, on_expr),
    }
}

fn walk_expr(e: &HirExpr, on_expr: &mut dyn FnMut(&HirExpr)) {
    on_expr(e);
    match &e.kind {
        HirExprKind::IntLit { .. }
        | HirExprKind::FloatLit { .. }
        | HirExprKind::BoolLit(_)
        | HirExprKind::LocalRead(_)
        | HirExprKind::GidBuiltin { .. }
        | HirExprKind::LocalInvocationIdBuiltin { .. } => {}
        HirExprKind::Unary { operand, .. } => walk_expr(operand, on_expr),
        HirExprKind::ScalarCast { arg, .. } => walk_expr(arg, on_expr),
        HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::ShortCircuit { lhs, rhs, .. } => {
            walk_expr(lhs, on_expr);
            walk_expr(rhs, on_expr);
        }
        HirExprKind::BufferRead { index, .. }
        | HirExprKind::SharedRead { index, .. }
        | HirExprKind::LocalArrayRead { index, .. } => walk_expr(index, on_expr),
        HirExprKind::BitwiseBuiltin { args, .. }
        | HirExprKind::SubgroupBuiltin { args, .. }
        | HirExprKind::CoopMatBuiltin { args, .. }
        | HirExprKind::Q4_0Builtin { args, .. }
        | HirExprKind::ExtInstBuiltin { args, .. } => {
            for a in args {
                walk_expr(a, on_expr);
            }
        }
    }
}
