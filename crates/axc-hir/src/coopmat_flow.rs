//! Whole-body checks on cooperative-matrix data flow.
//!
//! Run once per kernel body, after expression typechecking, over the typed HIR.
//!
//! # 1. Matrix assignments the code generator cannot merge (hard error)
//!
//! A cooperative-matrix binding is an SSA value, not a variable: `x = ...;` rebinds the
//! name to a new SSA id. The only control-flow merge the code generator implements is the
//! `OpPhi` at the header of a `for ... in range(...)` loop whose body assigns the binding
//! at its top level (`emit_for_range` in axc-codegen). Every other assignment that crosses
//! a control-flow construct between the binding's declaration and the assignment is
//! rejected here with `TypecheckError::CoopMatAssignNotMergeable`:
//!
//! - inside an `if` / `else` body: after the merge block the rebound id does not dominate
//!   its uses (spirv-val: "ID ... defined in block ... does not dominate its use");
//! - inside a `while` body: no phi is emitted for `while` at all;
//! - inside two nested `for` loops when the OUTER loop body does not itself assign the
//!   binding at its top level: the outer loop then has no phi, the inner loop's phi takes
//!   the pre-outer-loop value on every outer iteration, and the accumulation is silently
//!   reset (the M3.6 r1 miscompile recorded in DESIGN.md §3.1.19).
//!
//! An assignment in the same block as the declaration, or one that crosses only `for`
//! loops each of which assigns the binding at the top level of its body, is accepted.
//!
//! # 2. `coopmat_scale` scalar that depends on a per-invocation value (warning)
//!
//! SPV_KHR_cooperative_matrix requires every operand of an instruction on cooperative
//! matrices to be "dynamically uniform within every instance of the Scope of the
//! cooperative matrix", which for `coopmat_scale(a, s)` includes the scalar `s`.
//!
//! The compiler has no sound value-uniformity analysis, and cannot have a useful one
//! without more information: the idiom every shipped kernel uses to obtain a
//! subgroup-uniform value is `gid(0) / 32` (or `local_invocation_id(0) / subgroup_size()`),
//! which is uniform only because the workgroup is laid out in 32-lane subgroups — a
//! property of the device, checked at dispatch time, not of the source. A sound check
//! would have to reject that idiom; a check that accepts it is not sound.
//!
//! What is implemented is therefore a WARNING, not a rejection:
//! `HirWarning::CoopMatScaleScalarNotProvablyUniform` when the scalar data-depends on a
//! per-invocation builtin (`gid`, `local_invocation_id`, `subgroup_invocation_id`,
//! `subgroup_elect`), directly or through local bindings and local arrays
//! (flow-insensitive). It is deliberately incomplete — it does NOT see:
//!
//! - control dependence (a scalar assigned under an `if` whose condition is per-invocation);
//! - memory contents (a buffer / shared-array element read at a uniform index is assumed
//!   uniform, although other invocations may have written different values through it).
//!
//! The absence of the warning is not a proof of uniformity; the requirement stays the
//! kernel author's obligation and is documented with the builtin (DESIGN.md §3.1.47).

use std::collections::{BTreeMap, BTreeSet};

use axc_lexer::Span;

use crate::control_flow::{HirElse, HirForRange};
use crate::coopmat::CoopMatBuiltin;
use crate::expr::{Binding, BindingId, BindingTy, HirExpr, HirExprKind, HirStmt};
use crate::subgroup::SubgroupOp;
use crate::typecheck::{CoopMatAssignRejection, TypecheckError};
use crate::validate::HirWarning;

/// Run both checks. See the module documentation.
pub(crate) fn check_coopmat_flow(
    bindings: &[Binding],
    stmts: &[HirStmt],
    errors: &mut Vec<TypecheckError>,
    warns: &mut Vec<HirWarning>,
) {
    let matrices: BTreeMap<BindingId, &str> = bindings
        .iter()
        .filter(|b| matches!(b.ty, BindingTy::CoopMatrix(_)))
        .map(|b| (b.id, b.name.as_str()))
        .collect();
    if matrices.is_empty() {
        // No matrix binding: no matrix assignment and no coopmat_scale can exist.
        return;
    }

    let mut merge = MergeCheck { matrices: &matrices, decl_depth: BTreeMap::new(), frames: Vec::new(), errors };
    merge.block(stmts);

    let tainted = per_invocation_taint(stmts);
    let mut spans: Vec<Span> = Vec::new();
    for_each_expr(stmts, &mut |e| collect_nonuniform_scale(e, &tainted, &mut spans));
    for span in spans {
        warns.push(HirWarning::CoopMatScaleScalarNotProvablyUniform { span });
    }
}

// ── 1. mergeable-assignment check ─────────────────────────────────────────────

enum Frame {
    If,
    While,
    /// A `for` body; the set is the matrix bindings assigned at the TOP LEVEL of that body.
    For(BTreeSet<BindingId>),
}

struct MergeCheck<'a> {
    matrices: &'a BTreeMap<BindingId, &'a str>,
    /// `frames.len()` at the binding's `let`.
    decl_depth: BTreeMap<BindingId, usize>,
    frames: Vec<Frame>,
    errors: &'a mut Vec<TypecheckError>,
}

impl MergeCheck<'_> {
    fn block(&mut self, stmts: &[HirStmt]) {
        for stmt in stmts {
            match stmt {
                HirStmt::Let { binding, .. } => {
                    if self.matrices.contains_key(binding) {
                        self.decl_depth.insert(*binding, self.frames.len());
                    }
                }
                HirStmt::Assign { binding, span, .. } => self.assign(*binding, *span),
                HirStmt::If(hir_if) => {
                    self.frames.push(Frame::If);
                    self.block(&hir_if.then_block);
                    let mut else_arm: Option<&HirElse> = hir_if.else_arm.as_deref();
                    while let Some(arm) = else_arm {
                        match arm {
                            HirElse::Block(stmts) => {
                                self.block(stmts);
                                else_arm = None;
                            }
                            HirElse::If(nested) => {
                                self.block(&nested.then_block);
                                else_arm = nested.else_arm.as_deref();
                            }
                        }
                    }
                    self.frames.pop();
                }
                HirStmt::While(hir_while) => {
                    self.frames.push(Frame::While);
                    self.block(&hir_while.body);
                    self.frames.pop();
                }
                HirStmt::ForRange(hir_for) => {
                    self.frames.push(Frame::For(top_level_assigns(hir_for)));
                    self.block(&hir_for.body);
                    self.frames.pop();
                }
                HirStmt::Return { .. }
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

    fn assign(&mut self, binding: BindingId, span: Span) {
        let Some(name) = self.matrices.get(&binding) else { return };
        // A binding whose `let` failed to typecheck has no HIR `Let`; it already has an error.
        let Some(&depth) = self.decl_depth.get(&binding) else { return };
        // Innermost construct first, so the diagnostic names the closest offender.
        let rejection: Option<CoopMatAssignRejection> = self.frames[depth.min(self.frames.len())..]
            .iter()
            .rev()
            .find_map(|frame| match frame {
                Frame::If => Some(CoopMatAssignRejection::InsideIf),
                Frame::While => Some(CoopMatAssignRejection::InsideWhile),
                Frame::For(assigned) if !assigned.contains(&binding) =>
                    Some(CoopMatAssignRejection::OuterForDoesNotAssign),
                Frame::For(_) => None,
            });
        if let Some(reason) = rejection {
            self.errors.push(TypecheckError::CoopMatAssignNotMergeable {
                name: (*name).to_owned(),
                reason,
                span,
            });
        }
    }
}

/// Bindings assigned directly in `hir_for.body` (not inside a nested construct).
fn top_level_assigns(hir_for: &HirForRange) -> BTreeSet<BindingId> {
    hir_for
        .body
        .iter()
        .filter_map(|s| match s {
            HirStmt::Assign { binding, .. } => Some(*binding),
            _ => None,
        })
        .collect()
}

// ── 2. per-invocation taint ───────────────────────────────────────────────────

#[derive(Default)]
struct Taint {
    bindings: BTreeSet<BindingId>,
    local_arrays: BTreeSet<u32>,
}

/// Flow-insensitive data-dependence closure: a scalar binding / local array is tainted
/// when any value stored to it depends on a per-invocation builtin or on a tainted
/// binding / local array. `for` induction variables are tainted when a bound is.
fn per_invocation_taint(stmts: &[HirStmt]) -> Taint {
    let mut taint = Taint::default();
    loop {
        let before: usize = taint.bindings.len() + taint.local_arrays.len();
        taint_block(stmts, &mut taint);
        if taint.bindings.len() + taint.local_arrays.len() == before {
            return taint;
        }
    }
}

fn taint_block(stmts: &[HirStmt], taint: &mut Taint) {
    for stmt in stmts {
        match stmt {
            HirStmt::Let { binding, init: value, .. } | HirStmt::Assign { binding, value, .. } => {
                if depends_on_invocation(value, taint) {
                    taint.bindings.insert(*binding);
                }
            }
            HirStmt::LocalArrayWrite { local_array_id, index, value, .. } => {
                if depends_on_invocation(index, taint) || depends_on_invocation(value, taint) {
                    taint.local_arrays.insert(*local_array_id);
                }
            }
            HirStmt::VectorLoad4 { local_array_id, vec_index, .. } => {
                if depends_on_invocation(vec_index, taint) {
                    taint.local_arrays.insert(*local_array_id);
                }
            }
            HirStmt::If(hir_if) => {
                taint_block(&hir_if.then_block, taint);
                let mut else_arm: Option<&HirElse> = hir_if.else_arm.as_deref();
                while let Some(arm) = else_arm {
                    match arm {
                        HirElse::Block(stmts) => {
                            taint_block(stmts, taint);
                            else_arm = None;
                        }
                        HirElse::If(nested) => {
                            taint_block(&nested.then_block, taint);
                            else_arm = nested.else_arm.as_deref();
                        }
                    }
                }
            }
            HirStmt::While(hir_while) => taint_block(&hir_while.body, taint),
            HirStmt::ForRange(hir_for) => {
                if depends_on_invocation(&hir_for.start, taint) || depends_on_invocation(&hir_for.end, taint) {
                    taint.bindings.insert(hir_for.induction);
                }
                taint_block(&hir_for.body, taint);
            }
            HirStmt::Return { .. }
            | HirStmt::BufferWrite { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::CoopMatStore { .. }
            | HirStmt::SharedWrite { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }
}

/// True if the VALUE of `expr` data-depends on a per-invocation builtin.
fn depends_on_invocation(expr: &HirExpr, taint: &Taint) -> bool {
    match &expr.kind {
        HirExprKind::IntLit { .. } | HirExprKind::FloatLit { .. } | HirExprKind::BoolLit(_) => false,
        HirExprKind::LocalRead(bid) => taint.bindings.contains(bid),
        HirExprKind::GidBuiltin { .. } | HirExprKind::LocalInvocationIdBuiltin { .. } => true,
        HirExprKind::SubgroupBuiltin { op, args } => match op {
            // Different in every invocation of the subgroup by definition.
            SubgroupOp::InvocationId | SubgroupOp::Elect => true,
            // A shuffle's result differs between lanes whatever the arguments are.
            SubgroupOp::Shuffle | SubgroupOp::ShuffleXor => true,
            // The same in every invocation of the subgroup, whatever the argument.
            SubgroupOp::Size
            | SubgroupOp::Reduce(_)
            | SubgroupOp::BroadcastFirst
            | SubgroupOp::All
            | SubgroupOp::Any => {
                let _ = args;
                false
            }
        },
        HirExprKind::Unary { operand, .. } => depends_on_invocation(operand, taint),
        HirExprKind::ScalarCast { arg, .. } => depends_on_invocation(arg, taint),
        HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::ShortCircuit { lhs, rhs, .. } =>
            depends_on_invocation(lhs, taint) || depends_on_invocation(rhs, taint),
        HirExprKind::BitwiseBuiltin { args, .. }
        | HirExprKind::Q4_0Builtin { args, .. }
        | HirExprKind::ExtInstBuiltin { args, .. } => args.iter().any(|a| depends_on_invocation(a, taint)),
        // Memory contents are assumed uniform; only the index is followed (module doc).
        HirExprKind::BufferRead { index, .. } | HirExprKind::SharedRead { index, .. } =>
            depends_on_invocation(index, taint),
        HirExprKind::LocalArrayRead { local_array_id, index } =>
            taint.local_arrays.contains(local_array_id) || depends_on_invocation(index, taint),
        // A matrix value is not a scalar; it never reaches a scalar position.
        HirExprKind::CoopMatBuiltin { .. } => false,
    }
}

/// Push the span of the scalar operand of every `coopmat_scale` inside `expr` (including
/// nested matrix operands) whose scalar depends on a per-invocation value.
fn collect_nonuniform_scale(expr: &HirExpr, taint: &Taint, out: &mut Vec<Span>) {
    if let HirExprKind::CoopMatBuiltin { op, args, .. } = &expr.kind {
        if *op == CoopMatBuiltin::Scale {
            if let Some(scalar) = args.get(1) {
                if depends_on_invocation(scalar, taint) {
                    out.push(scalar.span);
                }
            }
        }
        for arg in args {
            collect_nonuniform_scale(arg, taint, out);
        }
    }
}

/// Call `f` on the value expression of every `let` / assignment in `stmts`, recursively.
/// Matrix-valued expressions only occur there.
fn for_each_expr(stmts: &[HirStmt], f: &mut impl FnMut(&HirExpr)) {
    for stmt in stmts {
        match stmt {
            HirStmt::Let { init: value, .. } | HirStmt::Assign { value, .. } => f(value),
            HirStmt::If(hir_if) => {
                for_each_expr(&hir_if.then_block, f);
                let mut else_arm: Option<&HirElse> = hir_if.else_arm.as_deref();
                while let Some(arm) = else_arm {
                    match arm {
                        HirElse::Block(stmts) => {
                            for_each_expr(stmts, f);
                            else_arm = None;
                        }
                        HirElse::If(nested) => {
                            for_each_expr(&nested.then_block, f);
                            else_arm = nested.else_arm.as_deref();
                        }
                    }
                }
            }
            HirStmt::While(hir_while) => for_each_expr(&hir_while.body, f),
            HirStmt::ForRange(hir_for) => for_each_expr(&hir_for.body, f),
            HirStmt::Return { .. }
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
