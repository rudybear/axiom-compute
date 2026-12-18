//! Uniformity analysis (CU1a, design §3.3 and §4.1), shared by both targets.
//!
//! Warp collectives (`subgroup_reduce_*`, `subgroup_all`, ...) and `workgroup_barrier` are
//! only well defined when every lane (or every thread of the block) reaches them together.
//! SPIR-V tolerates a violation on most drivers; CUDA lowers collectives with full masks and
//! `__syncthreads`, where a lane that does not arrive is undefined behaviour. This pass
//! finds every such site. The CUDA driver turns the findings into errors, the SPIR-V driver
//! prints them as warnings.
//!
//! # Method
//! A value has a level in the lattice `Varying < Warp < Block < Dispatch`: the widest group
//! of invocations over which it is guaranteed equal. Every program point also has a
//! *control level*: the level of the weakest condition that decides whether a lane gets
//! there. A collective needs control level `>= Warp`, a barrier `>= Block`.
//!
//! Levels of mutable bindings depend on the body, and the body's control levels depend on
//! the bindings, so everything is solved as a greatest fixpoint: every level starts at
//! `Dispatch` and only ever decreases, which terminates in a lattice of height four. Loop
//! back edges are handled by remembering, per loop, the lowest level of any `break`,
//! `continue` or `return` seen in it and applying that to the *whole* loop body (including
//! the points before the exit) on the next pass.
//!
//! Non-obvious design points are called out where they are implemented:
//! warp-index forms (a)-(d), the workgroup-index rule, the loop-condition rule, and the
//! "most specific reason first" ordering.

use std::collections::HashMap;

use axc_lexer::Span;
use crate::buffer::BufferAccess;
use crate::control_flow::{HirElse, HirForRange, HirIf, HirWhile};
use crate::expr::{
    BinOp, BindingId, BitwiseOp, HirExpr, HirExprKind, HirStmt, ShortCircuitOp, KernelBodyTyped,
};
use crate::hir::{Kernel, KernelBody};
use crate::param::Ty as ParamTy;
use crate::subgroup::SubgroupOp;
use crate::ty::ScalarTy;

/// What the target guarantees about subgroups.
///
/// CUDA: `{ size: Some(32), linear: true }`. SPIR-V: `{ None, false }` until a kernel can
/// declare `@subgroup_size(32)` (CU2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubgroupFacts {
    /// Subgroup size the target guarantees, when it does.
    pub size: Option<u32>,
    /// True when subgroups are formed from consecutive linear local invocation indices.
    pub linear: bool,
}

impl SubgroupFacts {
    /// The CUDA guarantee: 32-lane warps of consecutive linear thread indices.
    pub const CUDA: SubgroupFacts = SubgroupFacts { size: Some(32), linear: true };
    /// Vulkan with nothing declared: neither the size nor the lane mapping is promised.
    pub const SPIRV_UNKNOWN: SubgroupFacts = SubgroupFacts { size: None, linear: false };
}

/// How widely a value is known to be equal. Ordered: `Varying < Warp < Block < Dispatch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Uniformity {
    /// May differ between any two invocations.
    Varying,
    /// Equal across the invocations of one warp.
    Warp,
    /// Equal across the invocations of one workgroup.
    Block,
    /// Equal across the whole dispatch.
    Dispatch,
}

/// The kind of site that needs uniform control flow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformitySite {
    /// A warp collective (`subgroup_elect`, `subgroup_reduce_*`, `subgroup_broadcast_first`,
    /// `subgroup_all`, `subgroup_any`). The payload is the HIR subgroup op.
    Collective(SubgroupOp),
    /// A lane-addressed shuffle (CU2; no HIR construct produces it in CU1a).
    Shuffle,
    /// `workgroup_barrier()`.
    Barrier,
}

impl std::fmt::Display for UniformitySite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            UniformitySite::Collective(op) => write!(f, "`{}`", op.source_name()),
            UniformitySite::Shuffle => f.write_str("a subgroup shuffle"),
            UniformitySite::Barrier => f.write_str("`workgroup_barrier`"),
        }
    }
}

/// Why control flow at a site is not uniform enough. The reason is the innermost cap that
/// brought the control level down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonUniformReason {
    /// Inside an `if`/`else` arm whose condition is not uniform enough.
    InsideIf,
    /// Inside a `while` body whose condition is not uniform enough.
    InsideWhile,
    /// In the right operand of `and`/`or` whose left operand is not uniform enough.
    InShortCircuitRhs,
    /// In a `for` whose start or end is not uniform enough.
    InLoopWithNonUniformBound,
    /// In a loop with a `break` or `continue` under a non-uniform condition.
    InLoopWithConditionalBreakOrContinue,
    /// In a loop with a `return` under a non-uniform condition.
    InLoopWithConditionalReturn,
    /// After a `return` under a non-uniform condition.
    AfterConditionalReturn,
    /// A collective in a workgroup whose invocation count is not a multiple of the warp size.
    PartialWarp,
    /// In a `while` condition, reached through the back edge after a conditional
    /// `break`/`continue`.
    InLoopConditionAfterConditionalBreakOrContinue,
    /// In a `while` condition, reached through the back edge after a conditional `return`.
    InLoopConditionAfterConditionalReturn,
    /// In a `while` condition whose own value differs between lanes, so only some lanes are
    /// still in the loop at the next check.
    InLoopConditionAfterDivergentExit,
}

/// One site that does not get the uniform control flow it needs.
#[derive(Clone, Debug, PartialEq)]
pub struct UniformityViolation {
    /// What kind of site this is.
    pub site: UniformitySite,
    /// The control level the site needs.
    pub required: Uniformity,
    /// The control level it actually gets.
    pub got: Uniformity,
    /// The innermost cap that lowered the level (or `PartialWarp`).
    pub reason: NonUniformReason,
    /// Span of the site (the call expression for collectives, the statement for barriers).
    pub span: Span,
}

impl std::fmt::Display for NonUniformReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            NonUniformReason::InsideIf => "inside an `if` whose condition differs between lanes",
            NonUniformReason::InsideWhile => "inside a `while` whose condition differs between lanes",
            NonUniformReason::InShortCircuitRhs => {
                "inside the right-hand side of `and`/`or`, which only some lanes evaluate"
            }
            NonUniformReason::InLoopWithNonUniformBound => {
                "inside a `for` loop whose bounds differ between lanes"
            }
            NonUniformReason::InLoopWithConditionalBreakOrContinue => {
                "inside a loop where some lanes `break` or `continue` early"
            }
            NonUniformReason::InLoopWithConditionalReturn => {
                "inside a loop where some lanes `return` early"
            }
            NonUniformReason::AfterConditionalReturn => {
                "after a `return` that only some lanes take"
            }
            NonUniformReason::PartialWarp => {
                "in a workgroup whose size is not a multiple of the 32-lane warp"
            }
            NonUniformReason::InLoopConditionAfterConditionalBreakOrContinue => {
                "in a `while` condition that is reached again after some lanes left the loop with `break` or `continue`"
            }
            NonUniformReason::InLoopConditionAfterConditionalReturn => {
                "in a `while` condition that is reached again after some lanes left the kernel with `return`"
            }
            NonUniformReason::InLoopConditionAfterDivergentExit => {
                "in a `while` condition whose value differs between lanes, so only some lanes are still in the loop"
            }
        })
    }
}

impl std::fmt::Display for UniformityViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "uniformity: {} needs {:?}-uniform control flow but is reached under {:?}-level control, {} (bytes {}..{})",
            self.site, self.required, self.got, self.reason, self.span.start, self.span.end,
        )
    }
}

/// The control level at a program point and the cap that set it.
#[derive(Clone, Copy, Debug)]
struct Ctl {
    level: Uniformity,
    reason: Option<NonUniformReason>,
}

impl Ctl {
    const TOP: Ctl = Ctl { level: Uniformity::Dispatch, reason: None };

    /// Lower the level to `level` if that is strictly lower. A cap that does not lower the
    /// level did not bring it down, so it does not take over the reason.
    fn cap(self, level: Uniformity, reason: NonUniformReason) -> Ctl {
        if level < self.level {
            Ctl { level, reason: Some(reason) }
        } else {
            self
        }
    }
}

/// Per-loop state carried between fixpoint passes.
#[derive(Clone, Copy, Debug)]
struct LoopState {
    /// Lowest control level of any `break`/`continue` aimed at this loop.
    brk: Uniformity,
    /// Lowest control level of any `return` inside this loop.
    ret: Uniformity,
    /// Lowest level the `while` condition's value has had (`while` only).
    cond_value: Uniformity,
}

impl LoopState {
    const TOP: LoopState =
        LoopState { brk: Uniformity::Dispatch, ret: Uniformity::Dispatch, cond_value: Uniformity::Dispatch };
}

/// Which lane-index builtin an immutable `let` was bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneTerm {
    Gid,
    Lid,
}

struct Analyzer<'a> {
    kernel: &'a Kernel,
    facts: SubgroupFacts,
    wg: [u32; 3],
    /// Binding id -> index into `levels`.
    index_of: HashMap<BindingId, usize>,
    levels: Vec<Uniformity>,
    lane_terms: HashMap<BindingId, LaneTerm>,
    loops: Vec<LoopState>,
    /// Loop counter within the current pass (traversal order is deterministic).
    next_loop: usize,
    /// Indices into `loops` of the loops enclosing the current point, innermost last.
    loop_stack: Vec<usize>,
    /// "Lane-exit cap": the level every later point is capped at after a conditional `return`.
    after_return: Ctl,
    changed: bool,
    violations: Vec<UniformityViolation>,
}

/// Run the uniformity analysis on one kernel.
///
/// Returns every site whose control level is lower than it needs, in source order. An empty
/// vector means the kernel is uniform under `facts`. The analysis is conservative: it may
/// reject a kernel that is in fact fine, never the reverse.
pub fn analyze_uniformity(kernel: &Kernel, facts: SubgroupFacts) -> Vec<UniformityViolation> {
    let tb: &KernelBodyTyped = match &kernel.body {
        KernelBody::Empty => return Vec::new(),
        KernelBody::Typed(tb) => tb,
    };

    let mut a: Analyzer<'_> = Analyzer {
        kernel,
        facts,
        wg: [kernel.annotations.workgroup.x, kernel.annotations.workgroup.y, kernel.annotations.workgroup.z],
        index_of: tb.bindings.iter().enumerate().map(|(i, b)| (b.id, i)).collect(),
        levels: vec![Uniformity::Dispatch; tb.bindings.len()],
        lane_terms: HashMap::new(),
        loops: Vec::new(),
        next_loop: 0,
        loop_stack: Vec::new(),
        after_return: Ctl::TOP,
        changed: false,
        violations: Vec::new(),
    };
    let mut loop_count: usize = 0;
    a.prescan(&tb.stmts, tb, &mut loop_count);
    a.loops = vec![LoopState::TOP; loop_count];

    // Every pass can only lower a level, and there are 3 levels to lose per binding and
    // per loop component, so this bound is never reached; it only guards a logic error.
    let max_passes: usize = (tb.bindings.len() + 3 * loop_count) * 3 + 4;
    for _ in 0..max_passes {
        a.changed = false;
        a.next_loop = 0;
        a.loop_stack.clear();
        a.after_return = Ctl::TOP;
        a.violations.clear();
        a.walk_block(&tb.stmts, Ctl::TOP);
        if !a.changed {
            break;
        }
    }
    a.violations
}

impl<'a> Analyzer<'a> {
    /// Collect the lane terms and count the loops (in the same order `walk_block` visits).
    fn prescan(&mut self, stmts: &[HirStmt], tb: &KernelBodyTyped, loops: &mut usize) {
        for s in stmts {
            match s {
                HirStmt::Let { binding, init, .. } => {
                    let immutable: bool = self
                        .index_of
                        .get(binding)
                        .map(|&i| !tb.bindings[i].is_mutable)
                        .unwrap_or(false);
                    if immutable {
                        match &init.kind {
                            HirExprKind::GidBuiltin { axis: 0 } => {
                                self.lane_terms.insert(*binding, LaneTerm::Gid);
                            }
                            HirExprKind::LocalInvocationIdBuiltin { axis: 0 } => {
                                self.lane_terms.insert(*binding, LaneTerm::Lid);
                            }
                            _ => {}
                        }
                    }
                }
                HirStmt::If(i) => self.prescan_if(i, tb, loops),
                HirStmt::ForRange(f) => {
                    *loops += 1;
                    self.prescan(&f.body, tb, loops);
                }
                HirStmt::While(w) => {
                    *loops += 1;
                    self.prescan(&w.body, tb, loops);
                }
                HirStmt::Assign { .. }
                | HirStmt::Return { .. }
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

    fn prescan_if(&mut self, i: &HirIf, tb: &KernelBodyTyped, loops: &mut usize) {
        self.prescan(&i.then_block, tb, loops);
        match i.else_arm.as_deref() {
            None => {}
            Some(HirElse::Block(b)) => self.prescan(b, tb, loops),
            Some(HirElse::If(inner)) => self.prescan_if(inner, tb, loops),
        }
    }

    // ── control level helpers ───────────────────────────────────────────────

    /// The effective control level: the structural one, further capped by earlier
    /// conditional returns.
    fn eff(&self, ctl: Ctl) -> Ctl {
        if self.after_return.level < ctl.level {
            self.after_return
        } else {
            ctl
        }
    }

    fn lower_binding(&mut self, id: BindingId, level: Uniformity) {
        if let Some(&i) = self.index_of.get(&id) {
            if level < self.levels[i] {
                self.levels[i] = level;
                self.changed = true;
            }
        }
    }

    fn binding_level(&self, id: BindingId) -> Uniformity {
        if id.0 >= 0x8000_0000 {
            // Sentinel `BindingId(u32::MAX - position)`: a scalar push-constant parameter.
            return Uniformity::Dispatch;
        }
        match self.index_of.get(&id) {
            Some(&i) => self.levels[i],
            None => Uniformity::Varying,
        }
    }

    fn require(
        &mut self,
        site: UniformitySite,
        required: Uniformity,
        ctl: Ctl,
        span: Span,
    ) {
        let ctl: Ctl = self.eff(ctl);
        if ctl.level < required {
            self.violations.push(UniformityViolation {
                site,
                required,
                got: ctl.level,
                reason: ctl.reason.unwrap_or(NonUniformReason::InsideIf),
                span,
            });
        }
    }

    // ── statements ──────────────────────────────────────────────────────────

    fn walk_block(&mut self, stmts: &[HirStmt], ctl: Ctl) {
        for s in stmts {
            self.walk_stmt(s, ctl);
        }
    }

    fn walk_stmt(&mut self, s: &HirStmt, ctl: Ctl) {
        match s {
            HirStmt::Let { binding, init, .. } => {
                let lv: Uniformity = self.visit(init, ctl);
                let c: Ctl = self.eff(ctl);
                self.lower_binding(*binding, lv.min(c.level));
            }
            HirStmt::Assign { binding, value, .. } => {
                let lv: Uniformity = self.visit(value, ctl);
                let c: Ctl = self.eff(ctl);
                self.lower_binding(*binding, lv.min(c.level));
            }
            HirStmt::Return { .. } => {
                let c: Ctl = self.eff(ctl);
                for &l in &self.loop_stack.clone() {
                    if c.level < self.loops[l].ret {
                        self.loops[l].ret = c.level;
                        self.changed = true;
                    }
                }
                if c.level < self.after_return.level {
                    self.after_return =
                        Ctl { level: c.level, reason: Some(NonUniformReason::AfterConditionalReturn) };
                }
            }
            HirStmt::BufferWrite { index, value, .. }
            | HirStmt::SharedWrite { index, value, .. }
            | HirStmt::LocalArrayWrite { index, value, .. } => {
                self.visit(index, ctl);
                self.visit(value, ctl);
            }
            HirStmt::VectorLoad4 { vec_index, .. } => {
                self.visit(vec_index, ctl);
            }
            HirStmt::If(i) => self.walk_if(i, ctl),
            HirStmt::ForRange(f) => self.walk_for(f, ctl),
            HirStmt::While(w) => self.walk_while(w, ctl),
            HirStmt::Break { .. } | HirStmt::Continue { .. } => {
                let c: Ctl = self.eff(ctl);
                if let Some(&l) = self.loop_stack.last() {
                    if c.level < self.loops[l].brk {
                        self.loops[l].brk = c.level;
                        self.changed = true;
                    }
                }
            }
            HirStmt::Barrier { span, .. } => {
                self.require(UniformitySite::Barrier, Uniformity::Block, ctl, *span);
            }
            HirStmt::CoopMatStore { element_offset, stride, .. } => {
                self.visit(element_offset, ctl);
                self.visit(stride, ctl);
            }
            HirStmt::SharedDeclMarker { .. } | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }

    fn walk_if(&mut self, i: &HirIf, ctl: Ctl) {
        let lc: Uniformity = self.visit(&i.cond, ctl);
        let inner: Ctl = self.eff(ctl).cap(lc, NonUniformReason::InsideIf);
        self.walk_block(&i.then_block, inner);
        match i.else_arm.as_deref() {
            None => {}
            Some(HirElse::Block(b)) => self.walk_block(b, inner),
            // The `else if` condition runs only on the lanes that failed the first test.
            Some(HirElse::If(next)) => self.walk_if(next, inner),
        }
    }

    fn walk_for(&mut self, f: &HirForRange, ctl: Ctl) {
        let id: usize = self.next_loop;
        self.next_loop += 1;
        // Headers are evaluated once, before the loop, at the control level of the statement.
        let ls: Uniformity = self.visit(&f.start, ctl);
        let le: Uniformity = self.visit(&f.end, ctl);
        let c: Ctl = self.eff(ctl);
        self.lower_binding(f.induction, ls.min(le).min(c.level));

        let st: LoopState = self.loops[id];
        let body: Ctl = c
            .cap(ls.min(le), NonUniformReason::InLoopWithNonUniformBound)
            .cap(st.brk, NonUniformReason::InLoopWithConditionalBreakOrContinue)
            .cap(st.ret, NonUniformReason::InLoopWithConditionalReturn);
        self.loop_stack.push(id);
        self.walk_block(&f.body, body);
        self.loop_stack.pop();
    }

    fn walk_while(&mut self, w: &HirWhile, ctl: Ctl) {
        let id: usize = self.next_loop;
        self.next_loop += 1;
        let c: Ctl = self.eff(ctl);
        let st: LoopState = self.loops[id];

        // The condition runs once per iteration; from the second one on it is reached
        // through the back edge, only by lanes still in the loop. Its control level is the
        // minimum of the statement's, the loop caps, and the condition's own earlier value.
        // Most specific reason first: break/continue, then return, then divergent exit.
        let cond_ctl: Ctl = c
            .cap(st.brk, NonUniformReason::InLoopConditionAfterConditionalBreakOrContinue)
            .cap(st.ret, NonUniformReason::InLoopConditionAfterConditionalReturn)
            .cap(st.cond_value, NonUniformReason::InLoopConditionAfterDivergentExit);
        let lv: Uniformity = self.visit(&w.cond, cond_ctl);
        if lv < self.loops[id].cond_value {
            self.loops[id].cond_value = lv;
            self.changed = true;
        }

        let st: LoopState = self.loops[id];
        // An exit under a divergent condition also makes the counter (and so the condition)
        // divergent. Report the exit, which is the root cause, rather than `InsideWhile`:
        // the exit caps are applied first and win ties.
        let body: Ctl = c
            .cap(st.brk, NonUniformReason::InLoopWithConditionalBreakOrContinue)
            .cap(st.ret, NonUniformReason::InLoopWithConditionalReturn)
            .cap(st.cond_value, NonUniformReason::InsideWhile);
        self.loop_stack.push(id);
        self.walk_block(&w.body, body);
        self.loop_stack.pop();
    }

    // ── expressions ─────────────────────────────────────────────────────────

    /// Visit `e` at control level `ctl`: record violations of any site inside it and return
    /// the expression's own level.
    fn visit(&mut self, e: &HirExpr, ctl: Ctl) -> Uniformity {
        match &e.kind {
            HirExprKind::IntLit { .. } | HirExprKind::FloatLit { .. } | HirExprKind::BoolLit(_) => {
                Uniformity::Dispatch
            }
            HirExprKind::LocalRead(id) => self.binding_level(*id),
            HirExprKind::Unary { operand, .. } => self.visit(operand, ctl),
            HirExprKind::Binary { lhs, rhs, .. } => {
                let fallback: Uniformity = self.visit(lhs, ctl).min(self.visit(rhs, ctl));
                self.index_rule(e).map_or(fallback, |r| r.max(fallback))
            }
            HirExprKind::BitwiseBuiltin { args, .. } => {
                let mut fallback: Uniformity = Uniformity::Dispatch;
                for a in args {
                    fallback = fallback.min(self.visit(a, ctl));
                }
                self.index_rule(e).map_or(fallback, |r| r.max(fallback))
            }
            HirExprKind::ShortCircuit { op, lhs, rhs } => {
                let ll: Uniformity = self.visit(lhs, ctl);
                // The right operand runs only on the lanes that did not short-circuit.
                let rctl: Ctl = self.eff(ctl).cap(ll, NonUniformReason::InShortCircuitRhs);
                let rl: Uniformity = self.visit(rhs, rctl);
                match op {
                    ShortCircuitOp::And | ShortCircuitOp::Or => ll.min(rl),
                }
            }
            HirExprKind::BufferRead { param_position, index, .. } => {
                let il: Uniformity = self.visit(index, ctl);
                if self.param_is_readonly(*param_position) { il } else { Uniformity::Varying }
            }
            HirExprKind::GidBuiltin { .. } | HirExprKind::LocalInvocationIdBuiltin { .. } => {
                Uniformity::Varying
            }
            HirExprKind::SubgroupBuiltin { op, args } => {
                let mut arg_level: Uniformity = Uniformity::Dispatch;
                for a in args {
                    arg_level = arg_level.min(self.visit(a, ctl));
                }
                let _ = arg_level;
                if op.is_collective() || op.is_shuffle() {
                    let site: UniformitySite = if op.is_shuffle() {
                        UniformitySite::Shuffle
                    } else {
                        UniformitySite::Collective(*op)
                    };
                    self.require(site, Uniformity::Warp, ctl, e.span);
                    if let Some(size) = self.facts.size {
                        let product: u64 = u64::from(self.wg[0]) * u64::from(self.wg[1]) * u64::from(self.wg[2]);
                        if size != 0 && !product.is_multiple_of(u64::from(size)) {
                            self.violations.push(UniformityViolation {
                                site,
                                required: Uniformity::Warp,
                                got: Uniformity::Varying,
                                reason: NonUniformReason::PartialWarp,
                                span: e.span,
                            });
                        }
                    }
                }
                match op {
                    SubgroupOp::Reduce(_) | SubgroupOp::BroadcastFirst | SubgroupOp::All | SubgroupOp::Any => {
                        Uniformity::Warp
                    }
                    SubgroupOp::Elect
                    | SubgroupOp::InvocationId
                    | SubgroupOp::Shuffle
                    | SubgroupOp::ShuffleXor => Uniformity::Varying,
                    SubgroupOp::Size => Uniformity::Dispatch,
                }
            }
            HirExprKind::CoopMatBuiltin { args, .. } => {
                let mut l: Uniformity = Uniformity::Dispatch;
                for a in args {
                    l = l.min(self.visit(a, ctl));
                }
                l
            }
            HirExprKind::Q4_0Builtin { op, args, buf_param_index } => {
                use crate::q4_0::Q4_0Builtin;
                match op {
                    Q4_0Builtin::PtrReadU8Zext | Q4_0Builtin::PtrReadU16Zext => {
                        // args[0] is a placeholder for the buffer parameter; args[1] is the offset.
                        let ol: Uniformity = match args.get(1) {
                            Some(off) => self.visit(off, ctl),
                            None => Uniformity::Varying,
                        };
                        let readonly: bool = buf_param_index
                            .and_then(|i| self.kernel.binding_plan.buffers.get(i as usize))
                            .map(|b| b.ty.access == BufferAccess::ReadOnly)
                            .unwrap_or(false);
                        if readonly { ol } else { Uniformity::Varying }
                    }
                    Q4_0Builtin::F16BitsToF32
                    | Q4_0Builtin::F16BitsFromF32
                    | Q4_0Builtin::F32FromU32
                    | Q4_0Builtin::F32ToF16 => {
                        let mut l: Uniformity = Uniformity::Dispatch;
                        for a in args {
                            l = l.min(self.visit(a, ctl));
                        }
                        l
                    }
                }
            }
            HirExprKind::ExtInstBuiltin { args, .. } => {
                let mut l: Uniformity = Uniformity::Dispatch;
                for a in args {
                    l = l.min(self.visit(a, ctl));
                }
                l
            }
            HirExprKind::ScalarCast { arg, .. } => self.visit(arg, ctl),
            HirExprKind::SharedRead { index, .. } | HirExprKind::LocalArrayRead { index, .. } => {
                self.visit(index, ctl);
                Uniformity::Varying
            }
        }
    }

    fn param_is_readonly(&self, position: u32) -> bool {
        self.kernel
            .params
            .iter()
            .find(|p| p.position == position)
            .map(|p| matches!(&p.ty, ParamTy::Buffer(b) if b.access == BufferAccess::ReadOnly))
            .unwrap_or(false)
    }

    // ── index rules ─────────────────────────────────────────────────────────

    /// The warp-index and workgroup-index rules (§4.1): a function of a lane index whose
    /// value is constant over a warp (or over a whole workgroup) despite the lane index
    /// being Varying. Returns `None` when `e` matches neither.
    fn index_rule(&self, e: &HirExpr) -> Option<Uniformity> {
        if self.block_index_form(e) {
            return Some(Uniformity::Block);
        }
        if self.warp_index_form(e) {
            return Some(Uniformity::Warp);
        }
        None
    }

    /// The lane-index term `T`: exactly `gid(0)`, `local_invocation_id(0)`, or an immutable
    /// `let` bound directly to one of them.
    fn lane_term(&self, e: &HirExpr) -> Option<LaneTerm> {
        if e.ty != ScalarTy::U32 {
            return None;
        }
        match &e.kind {
            HirExprKind::GidBuiltin { axis: 0 } => Some(LaneTerm::Gid),
            HirExprKind::LocalInvocationIdBuiltin { axis: 0 } => Some(LaneTerm::Lid),
            HirExprKind::LocalRead(id) => self.lane_terms.get(id).copied(),
            _ => None,
        }
    }

    /// `T / k` with `T` restricted to `gid(0)`, literal `k > 0`, `k % X == 0`, workgroup
    /// `(X,1,1)` with `X` a power of two.
    fn block_index_form(&self, e: &HirExpr) -> bool {
        // X must be a power of two: `gid(0)` wraps at 2^32, and only a power-of-two X divides
        // 2^32, so no workgroup straddles the wrap (a divisor like 96 would put the lanes of
        // one block on both sides of it).
        if self.wg[1] != 1 || self.wg[2] != 1 || !self.wg[0].is_power_of_two() {
            return false;
        }
        if let HirExprKind::Binary { op: BinOp::Div, lhs, rhs } = &e.kind {
            if self.lane_term(lhs) == Some(LaneTerm::Gid) {
                if let Some(k) = lit_u32(rhs) {
                    return k > 0 && k % self.wg[0] == 0;
                }
            }
        }
        false
    }

    /// Warp-index forms (a)-(d). Needs `facts.linear`, `facts.size == Some(32)` and a
    /// workgroup `(X,1,1)` with `X % 32 == 0`, so the lane-index values of one warp are 32
    /// consecutive integers starting at a multiple of 32.
    fn warp_index_form(&self, e: &HirExpr) -> bool {
        if !(self.facts.linear
            && self.facts.size == Some(32)
            && self.wg[1] == 1
            && self.wg[2] == 1
            && self.wg[0] > 0
            && self.wg[0].is_multiple_of(32))
        {
            return false;
        }
        if e.ty != ScalarTy::U32 {
            return false;
        }
        match &e.kind {
            // (a) T / k ; (c) (T % m) / k
            HirExprKind::Binary { op: BinOp::Div, lhs, rhs } => match lit_u32(rhs) {
                Some(k) if k > 0 && k % 32 == 0 => self.is_t(lhs) || self.is_t_mod_m(lhs),
                _ => false,
            },
            // (d) (T / k) % m, lshr(T, s) % m
            HirExprKind::Binary { op: BinOp::Rem, lhs, rhs } => match lit_u32(rhs) {
                Some(m) if m > 0 => self.is_form_ab(lhs),
                _ => false,
            },
            HirExprKind::BitwiseBuiltin { op: BitwiseOp::Lshr, args } if args.len() == 2 => {
                // (b) lshr(T, s) ; (c) lshr(T % m, s)
                match lit_u32(&args[1]) {
                    Some(s) if (5..32).contains(&s) => self.is_t(&args[0]) || self.is_t_mod_m(&args[0]),
                    _ => false,
                }
            }
            // (d) (T / k) & c, lshr(T, s) & c
            HirExprKind::BitwiseBuiltin { op: BitwiseOp::Band, args } if args.len() == 2 => {
                lit_u32(&args[1]).is_some() && self.is_form_ab(&args[0])
            }
            _ => false,
        }
    }

    fn is_t(&self, e: &HirExpr) -> bool {
        self.lane_term(e).is_some()
    }

    /// `T % m` with a literal `m > 0`, `m % 32 == 0`.
    fn is_t_mod_m(&self, e: &HirExpr) -> bool {
        if e.ty != ScalarTy::U32 {
            return false;
        }
        if let HirExprKind::Binary { op: BinOp::Rem, lhs, rhs } = &e.kind {
            if let Some(m) = lit_u32(rhs) {
                return m > 0 && m % 32 == 0 && self.is_t(lhs);
            }
        }
        false
    }

    /// Form (a) `T / k` (`k > 0`, `k % 32 == 0`) or form (b) `lshr(T, s)` (`5 <= s < 32`).
    fn is_form_ab(&self, e: &HirExpr) -> bool {
        if e.ty != ScalarTy::U32 {
            return false;
        }
        match &e.kind {
            HirExprKind::Binary { op: BinOp::Div, lhs, rhs } => {
                matches!(lit_u32(rhs), Some(k) if k > 0 && k % 32 == 0) && self.is_t(lhs)
            }
            HirExprKind::BitwiseBuiltin { op: BitwiseOp::Lshr, args } if args.len() == 2 => {
                matches!(lit_u32(&args[1]), Some(s) if (5..32).contains(&s)) && self.is_t(&args[0])
            }
            _ => false,
        }
    }
}

/// The value of a `u32` integer literal.
fn lit_u32(e: &HirExpr) -> Option<u32> {
    match &e.kind {
        HirExprKind::IntLit { value } if value.ty == ScalarTy::U32 && e.ty == ScalarTy::U32 => {
            u32::try_from(value.bits).ok()
        }
        _ => None,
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

    fn run(body: &str, wg: &str) -> Vec<UniformityViolation> {
        let src = format!(
            "@kernel @workgroup({wg}) fn k(n: u32, x: buffer[f32]) -> void {{ let lid: u32 = local_invocation_id(0u32); {body} return; }}"
        );
        analyze_uniformity(&kernel_of(&src), SubgroupFacts::CUDA)
    }

    fn reasons(v: &[UniformityViolation]) -> Vec<NonUniformReason> {
        v.iter().map(|x| x.reason).collect()
    }

    #[test]
    fn lattice_order() {
        assert!(Uniformity::Varying < Uniformity::Warp);
        assert!(Uniformity::Warp < Uniformity::Block);
        assert!(Uniformity::Block < Uniformity::Dispatch);
    }

    #[test]
    fn collective_at_top_level_is_clean() {
        assert!(run("let s: u32 = subgroup_reduce_add(lid);", "64,1,1").is_empty());
    }

    #[test]
    fn collective_in_varying_if() {
        let v = run("if lid < 5u32 { let s: u32 = subgroup_reduce_add(lid); }", "64,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::InsideIf]);
    }

    #[test]
    fn collective_after_varying_return() {
        let v = run("if lid < 5u32 { return; } let s: u32 = subgroup_reduce_add(lid);", "64,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::AfterConditionalReturn]);
    }

    #[test]
    fn collective_after_dispatch_return_is_clean() {
        assert!(run("if n > 5u32 { return; } let s: u32 = subgroup_reduce_add(lid);", "64,1,1").is_empty());
    }

    #[test]
    fn partial_warp() {
        let v = run("let s: u32 = subgroup_reduce_add(lid);", "48,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::PartialWarp]);
        assert!(run("let a: u32 = lid;", "48,1,1").is_empty());
    }

    #[test]
    fn partial_warp_not_checked_without_known_size() {
        let k = kernel_of("@kernel @workgroup(48,1,1) fn k() -> void { let s: u32 = subgroup_reduce_add(1u32); return; }");
        assert!(analyze_uniformity(&k, SubgroupFacts::SPIRV_UNKNOWN).is_empty());
    }

    #[test]
    fn barrier_in_for_bounded_by_warp_value() {
        let v = run(
            "let m: u32 = subgroup_reduce_max(lid); for i in range(0u32, m) { workgroup_barrier(); }",
            "64,1,1",
        );
        assert_eq!(reasons(&v), vec![NonUniformReason::InLoopWithNonUniformBound]);
        assert_eq!(v[0].required, Uniformity::Block);
        assert_eq!(v[0].got, Uniformity::Warp);
    }

    #[test]
    fn barrier_in_for_bounded_by_param_is_clean() {
        assert!(run("for i in range(0u32, n) { workgroup_barrier(); }", "64,1,1").is_empty());
    }

    #[test]
    fn warp_index_forms_accept_and_reject() {
        // (a)
        assert!(run("let w: u32 = lid / 64u32; for i in range(w, n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1").is_empty());
        // (b)
        assert!(run("for i in range(lshr(lid, 5u32), n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1").is_empty());
        // not a lane-index term
        let v = run("for i in range(lshr(lid + 16u32, 5u32), n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::InLoopWithNonUniformBound]);
        let v = run("for i in range((lid % 48u32) / 32u32, n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::InLoopWithNonUniformBound]);
    }

    #[test]
    fn zero_literals_are_not_warp_forms() {
        let v = run("for i in range(lid / 0u32, n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1");
        assert_eq!(v.len(), 1);
        let v = run("for i in range(lid % 0u32 / 32u32, n) { let s: u32 = subgroup_reduce_add(i); }", "128,1,1");
        assert_eq!(v.len(), 1);
    }

    #[test]
    fn warp_forms_need_32_aligned_workgroup() {
        let v = run("for i in range(lid / 32u32, n) { let s: u32 = subgroup_reduce_add(i); }", "16,1,1");
        // 16 % 32 != 0, so the rule does not apply (and the workgroup is a partial warp).
        assert!(reasons(&v).contains(&NonUniformReason::InLoopWithNonUniformBound));
    }

    #[test]
    fn short_circuit_rhs() {
        let v = run("let g: bool = lid < n and subgroup_all(lid > 0u32);", "64,1,1");
        assert_eq!(reasons(&v), vec![NonUniformReason::InShortCircuitRhs]);
    }
}
