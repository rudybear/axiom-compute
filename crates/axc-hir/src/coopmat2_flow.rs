//! Whole-body checks for the cooperative-matrix-2 surface, run once per kernel body over
//! the typed HIR (after expression typechecking, like `coopmat_flow`).
//!
//! # 1. Decode loads and shared memory (hard errors)
//!
//! A `coopmat_load_decode(buf, f, ...)` calls the decode function `f` once per matrix
//! element, from ANY invocation of the matrix's scope and in any order. If `f` reads a
//! shared array `s`, every invocation's writes to `s` must therefore be complete and
//! visible before any invocation starts the load, and no invocation may write `s` again
//! until every invocation has finished the load. The only construct that gives either
//! guarantee is `workgroup_barrier()`. The rule checked here, exactly:
//!
//! > On no control-flow path through the kernel body may a WRITE to a shared array `s`
//! > and a DECODE LOAD through a function that reads `s` both occur, in either order,
//! > without a `workgroup_barrier()` executed between them.
//!
//! - A WRITE to `s` is `s[i] = v;`, `coopmat_store(m, s, ..)` or
//!   `coopmat_store_bits(m, s, ..)` (`coopmat_store_col` only takes a buffer).
//! - Paths are the paths of the structured control flow, with every `if` / `else` arm and
//!   every loop trip count (zero, one, many) considered possible, whatever the conditions
//!   are. A loop body's end flows into its start (the back edge), so a load at the top of
//!   a body and a write at its bottom conflict from the second iteration on unless a
//!   barrier is executed between the write and the next iteration's load. `break` and
//!   `continue` leave the body with the state they are reached in. Statements after a
//!   `return` are analysed as if reachable.
//! - Additionally, a write in one arm of an `if` and a decode load in another arm of the
//!   same `if` are rejected (two invocations can take different arms concurrently).
//!
//! It is a "may" dataflow analysis with two sets per program point: the shared arrays
//! written since the last barrier and the shared arrays read by a decode load since the
//! last barrier. A barrier empties both; a join is a union; loops are iterated to a fixed
//! point. A write to an array in the second set, or a load reading an array in the first,
//! is the error.
//!
//! What it does NOT see (all remain the kernel author's obligation):
//!
//! - which elements are written or read: disjoint index ranges of one array conflict;
//! - conditions: a write under `if false` conflicts; so does a write and a load in two
//!   consecutive `if`s whose conditions are mutually exclusive;
//! - two invocations that are in DIFFERENT iterations of a loop whose trip count differs
//!   between invocations (a barrier in such a loop is already undefined behaviour in
//!   Vulkan, and the compiler has no uniformity analysis to reject it);
//! - plain `s[i]` reads in the kernel body, which have their own (older, index-aware)
//!   analysis in the typechecker (`SharedReadWithoutBarrier`).
//!
//! # 2. Workgroup-scope matrix operations in divergent control flow (hard error)
//!
//! An operation on a workgroup-scope cooperative matrix is carried out by the whole
//! workgroup: its operands must be dynamically uniform within the workgroup and every
//! invocation must execute it. The compiler has no value-uniformity analysis (see
//! `coopmat_flow`), so the check is the syntactic one `BarrierInDivergentContext` uses:
//! any `coopmat_*` call producing or consuming a workgroup-scope matrix inside an `if` /
//! `else` body is rejected (`TypecheckError::CoopMatWorkgroupOpInDivergentContext`),
//! whatever the condition is. `for` and `while` bodies are not rejected: the loops that
//! carry workgroup-scope accumulators have workgroup-uniform bounds (derived from the
//! workgroup id or from kernel parameters), and telling those from invocation-dependent
//! bounds needs the uniformity analysis the compiler does not have. A workgroup-scope
//! operation in a loop whose trip count differs between invocations is undefined
//! behaviour that this check does not catch.

use std::collections::{BTreeMap, BTreeSet};

use axc_lexer::Span;

use crate::control_flow::HirElse;
use crate::coopmat::{CoopMatKey, CoopMatLoadSource, CoopMatScopeHir};
use crate::coopmat2::{DecodeFn, SharedWriteDecodeRace, TensorLoadRejection};
use crate::expr::{Binding, BindingId, BindingTy, HirExpr, HirExprKind, HirStmt};
use crate::shared::SharedDecl;
use crate::typecheck::TypecheckError;

/// Run both checks. See the module documentation.
pub(crate) fn check_coopmat2_flow(
    bindings: &[Binding],
    stmts: &[HirStmt],
    decode_fns: &[DecodeFn],
    shared: &[SharedDecl],
    errors: &mut Vec<TypecheckError>,
) {
    let matrices: BTreeMap<BindingId, CoopMatKey> = bindings
        .iter()
        .filter_map(|b| match b.ty {
            BindingTy::CoopMatrix(key) => Some((b.id, key)),
            BindingTy::Scalar(_) => None,
        })
        .collect();
    if matrices.is_empty() {
        // No matrix binding: no decode load and no workgroup-scope operation can exist.
        return;
    }
    let mut flow = Flow {
        matrices: &matrices,
        decode_fns,
        shared,
        state: State::default(),
        if_depth: 0,
        loop_escapes: Vec::new(),
        report: true,
        errors,
    };
    flow.block(stmts);
}

/// Shared arrays (`SharedId.0`) touched since the last barrier on some path.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct State {
    written: BTreeSet<u32>,
    decode_read: BTreeSet<u32>,
}

impl State {
    fn join(&mut self, other: &State) {
        self.written.extend(other.written.iter().copied());
        self.decode_read.extend(other.decode_read.iter().copied());
    }

    fn conflicts(&self) -> BTreeSet<u32> {
        self.written.intersection(&self.decode_read).copied().collect()
    }
}

struct Flow<'a> {
    matrices: &'a BTreeMap<BindingId, CoopMatKey>,
    decode_fns: &'a [DecodeFn],
    shared: &'a [SharedDecl],
    state: State,
    /// Nesting depth of `if` / `else` bodies (the `BarrierInDivergentContext` notion).
    if_depth: u32,
    /// One entry per enclosing loop: the join of the states at its `break` / `continue`s.
    loop_escapes: Vec<State>,
    /// False while a loop body is iterated to its fixed point; diagnostics are emitted
    /// by the one pass made afterwards from the fixed-point entry state.
    report: bool,
    errors: &'a mut Vec<TypecheckError>,
}

impl Flow<'_> {
    fn shared_name(&self, id: u32) -> String {
        self.shared.get(id as usize).map(|d| d.name.clone()).unwrap_or_default()
    }

    fn block(&mut self, stmts: &[HirStmt]) {
        for stmt in stmts {
            self.stmt(stmt);
        }
    }

    fn stmt(&mut self, stmt: &HirStmt) {
        match stmt {
            HirStmt::Let { init: value, .. } | HirStmt::Assign { value, .. } => self.expr(value),
            HirStmt::Barrier { .. } => {
                self.state.written.clear();
                self.state.decode_read.clear();
            }
            HirStmt::SharedWrite { shared_id, span, .. } => self.shared_write(*shared_id, *span),
            HirStmt::CoopMatStore { matrix_binding, store_source, span, .. } => {
                let workgroup: bool = self
                    .matrices
                    .get(matrix_binding)
                    .is_some_and(|key| key.scope == CoopMatScopeHir::Workgroup);
                if workgroup {
                    self.workgroup_op("coopmat_store", *span);
                }
                if let CoopMatLoadSource::Shared(shared_id) = store_source {
                    self.shared_write(*shared_id, *span);
                }
            }
            HirStmt::If(hir_if) => {
                let entry: State = self.state.clone();
                let mut arms: Vec<State> = Vec::new();
                self.if_depth += 1;
                self.block(&hir_if.then_block);
                arms.push(std::mem::replace(&mut self.state, entry.clone()));
                let mut has_final_else: bool = false;
                let mut else_arm: Option<&HirElse> = hir_if.else_arm.as_deref();
                while let Some(arm) = else_arm {
                    match arm {
                        HirElse::Block(stmts) => {
                            self.block(stmts);
                            has_final_else = true;
                            else_arm = None;
                        }
                        HirElse::If(nested) => {
                            self.block(&nested.then_block);
                            else_arm = nested.else_arm.as_deref();
                        }
                    }
                    arms.push(std::mem::replace(&mut self.state, entry.clone()));
                }
                self.if_depth -= 1;
                // Without a final `else` the construct can also be skipped.
                let mut merged: State = if has_final_else { State::default() } else { entry.clone() };
                for arm in &arms {
                    merged.join(arm);
                }
                // A write in one arm and a decode load in another: each arm alone is clean.
                let mut already: BTreeSet<u32> = entry.conflicts();
                for arm in &arms {
                    already.extend(arm.conflicts());
                }
                for shared_id in merged.conflicts().difference(&already) {
                    if self.report {
                        self.errors.push(TypecheckError::SharedWriteRacesDecodeLoad {
                            shared: self.shared_name(*shared_id),
                            race: SharedWriteDecodeRace::InAnotherBranch,
                            span: hir_if.span,
                        });
                    }
                }
                self.state = merged;
            }
            HirStmt::ForRange(hir_for) => self.loop_body(&hir_for.body),
            HirStmt::While(hir_while) => self.loop_body(&hir_while.body),
            HirStmt::Break { .. } | HirStmt::Continue { .. } => {
                if let Some(escape) = self.loop_escapes.last_mut() {
                    escape.join(&self.state);
                }
            }
            HirStmt::Return { .. }
            | HirStmt::BufferWrite { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayWrite { .. }
            | HirStmt::VectorLoad4 { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }

    /// One pass over a loop body from `entry`; returns the state at the end of the body
    /// (including every `break` / `continue`).
    fn body_pass(&mut self, body: &[HirStmt], entry: &State) -> State {
        self.state = entry.clone();
        self.loop_escapes.push(State::default());
        self.block(body);
        let escapes: State = self.loop_escapes.pop().unwrap_or_default();
        self.state.join(&escapes);
        self.state.clone()
    }

    fn loop_body(&mut self, body: &[HirStmt]) {
        let report: bool = self.report;
        self.report = false;
        // Fixed point of `entry = entry ∪ end_of_body(entry)`. The sets only grow and are
        // bounded by the number of shared arrays, so this terminates.
        let mut entry: State = self.state.clone();
        loop {
            let end: State = self.body_pass(body, &entry);
            let mut next: State = entry.clone();
            next.join(&end);
            if next == entry {
                break;
            }
            entry = next;
        }
        self.report = report;
        if report {
            self.body_pass(body, &entry);
        }
        // After the loop: zero iterations (`entry` includes the pre-loop state) or any
        // number of them (`entry` includes the end-of-body state).
        self.state = entry;
    }

    fn shared_write(&mut self, shared_id: u32, span: Span) {
        if self.state.decode_read.contains(&shared_id) && self.report {
            self.errors.push(TypecheckError::SharedWriteRacesDecodeLoad {
                shared: self.shared_name(shared_id),
                race: SharedWriteDecodeRace::AfterDecodeLoad,
                span,
            });
        }
        self.state.written.insert(shared_id);
    }

    fn workgroup_op(&mut self, name: &'static str, span: Span) {
        if self.if_depth > 0 && self.report {
            self.errors.push(TypecheckError::CoopMatWorkgroupOpInDivergentContext { name, span });
        }
    }

    /// Matrix-valued expressions only occur as the value of a `let` / assignment, with
    /// matrix operands nested in `args`; a scalar expression contains none.
    fn expr(&mut self, e: &HirExpr) {
        let HirExprKind::CoopMatBuiltin { op, args, result_ty, source, operand_tys } = &e.kind else {
            return;
        };
        // Operands are evaluated before the operation.
        for arg in args {
            self.expr(arg);
        }
        let workgroup: bool = result_ty.scope == CoopMatScopeHir::Workgroup
            || operand_tys.iter().any(|key| key.scope == CoopMatScopeHir::Workgroup);
        if workgroup {
            self.workgroup_op(op.source_name(), e.span);
        }
        if let Some(CoopMatLoadSource::BufferDecode { decode_fn, .. }) = source {
            let Some(func) = self.decode_fns.iter().find(|f| f.id == *decode_fn) else {
                return;
            };
            for shared_id in &func.shared_reads {
                if self.state.written.contains(shared_id) && self.report {
                    self.errors.push(TypecheckError::CoopMatTensorLoadInvalid {
                        name: op.source_name(),
                        rejection: TensorLoadRejection::DecodeReadsSharedBeforeBarrier {
                            shared: self.shared_name(*shared_id),
                        },
                        span: e.span,
                    });
                }
                self.state.decode_read.insert(*shared_id);
            }
        }
    }
}
