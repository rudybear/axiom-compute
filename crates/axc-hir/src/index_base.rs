//! E1: `@hoist_index_base(buffer, bound)`, the HIR side (design `E1-hoist-index-base.md`, sections 2.1 to 2.4).
//!
//! The annotation is a *trusted claim*: form verified, bound trusted, launch checked against 2^32, optional
//! device trap. This module checks the form, finds the rewritten sites by the target-independent rule of
//! section 2.2, and stores the result on `KernelBodyTyped::index_base`. Only the CUDA emitter reads it; the
//! SPIR-V path validates and ignores it.

use std::collections::{BTreeMap, BTreeSet};

use axc_lexer::{Span, Spanned};
use axc_parser::ast::AnnotationArg;

use crate::buffer::BufferAccess;
use crate::expr::{Binding, BindingId, BinOp, BindingTy, HirExpr, HirExprKind, HirStmt};
use crate::param::{KernelParam, Ty};
use crate::ty::ScalarTy;
use crate::validate::HirError;
use crate::control_flow::HirElse;

/// The largest literal in a bound, and the largest bound the runtime accepts (2^32).
pub const MAX_BOUND: u64 = 1 << 32;

/// Which units a buffer's index counts in (design 2.2 rule 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexBaseView {
    /// `vload4`: 16-byte vectors.
    Vec4,
    /// `B[idx]`: elements of the buffer's element type.
    Scalar,
}

/// A lowered bound term. `Scalar` names a u32 scalar parameter by its HIR parameter position.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundTerm {
    Lit(u64),
    Scalar { position: u32, name: String },
    Add(Box<BoundTerm>, Box<BoundTerm>),
    Mul(Box<BoundTerm>, Box<BoundTerm>),
    Div(Box<BoundTerm>, Box<BoundTerm>),
}

impl BoundTerm {
    /// The canonical text, as in `mul(m, mul(9, div(k, 256)))`: whitespace in the source does not matter.
    pub fn text(&self) -> String {
        match self {
            BoundTerm::Lit(v) => v.to_string(),
            BoundTerm::Scalar { name, .. } => name.clone(),
            BoundTerm::Add(a, b) => format!("add({}, {})", a.text(), b.text()),
            BoundTerm::Mul(a, b) => format!("mul({}, {})", a.text(), b.text()),
            BoundTerm::Div(a, b) => format!("div({}, {})", a.text(), b.text()),
        }
    }
}

/// One annotation, after validation.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexBaseEntry {
    pub param_position: u32,
    pub buffer_position: u32,
    pub view: IndexBaseView,
    pub bound: BoundTerm,
    pub bound_text: String,
    pub sites: u32,
}

/// A (buffer, base binding) pair; its hoisted pointer is `axc_ib<n>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBasePair {
    pub n: u32,
    pub param_position: u32,
    pub base: BindingId,
    pub view: IndexBaseView,
}

/// One rewritten read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexBaseSite {
    pub pair: u32,
    pub site: u32,
    pub base_on_left: bool,
}

/// Everything the CUDA emitter needs; `Default` is "no annotation".
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexBaseHoists {
    /// One per annotation, in annotation order.
    pub entries: Vec<IndexBaseEntry>,
    /// In `N` order.
    pub pairs: Vec<IndexBasePair>,
    /// Key: `(span.start, span.end)` of the index expression of the read.
    pub sites: BTreeMap<(u32, u32), IndexBaseSite>,
}

/// One raw `@hoist_index_base(...)` annotation: its arguments and span.
pub struct RawHoist<'a> {
    pub args: &'a [Spanned<AnnotationArg>],
    pub span: Span,
}

fn term_text(a: &AnnotationArg) -> String {
    match a {
        AnnotationArg::Int(v) => v.to_string(),
        AnnotationArg::Ident(n) => n.clone(),
        AnnotationArg::HoleRef(n) => format!("?{n}"),
        AnnotationArg::Call { name, args } => {
            format!("{name}({})", args.iter().map(|x| term_text(&x.node)).collect::<Vec<_>>().join(", "))
        }
        other => format!("{other:?}"),
    }
}

/// Lower one bound term and return it with its worst case (design 2.1). `Err((term, reason))` names the offender.
fn lower_term(a: &AnnotationArg, params: &[KernelParam]) -> Result<(BoundTerm, u128), (String, String)> {
    let bad = |reason: &str| -> (String, String) { (term_text(a), reason.to_owned()) };
    match a {
        AnnotationArg::Int(v) => {
            if *v < 0 || (*v as u64) > MAX_BOUND {
                return Err(bad("an integer literal must be within 0 ..= 2^32"));
            }
            Ok((BoundTerm::Lit(*v as u64), *v as u128))
        }
        AnnotationArg::Ident(n) => match params.iter().find(|p| &p.name == n) {
            Some(KernelParam { ty: Ty::Scalar(ScalarTy::U32), position, .. }) => {
                Ok((BoundTerm::Scalar { position: *position, name: n.clone() }, u32::MAX as u128))
            }
            Some(_) => Err(bad("the identifier is not a u32 scalar parameter")),
            None => Err(bad("the identifier is not a parameter of the kernel")),
        },
        AnnotationArg::HoleRef(_) => Err(bad("a strategy hole reference is not allowed here (substitute it first with --strategy-value)")),
        AnnotationArg::Call { name, args } => {
            if !matches!(name.as_str(), "add" | "mul" | "div") {
                return Err(bad("only add, mul and div are allowed"));
            }
            if args.len() != 2 {
                return Err(bad("add, mul and div take exactly two arguments"));
            }
            let (l, wl) = lower_term(&args[0].node, params)?;
            let (r, wr) = lower_term(&args[1].node, params)?;
            let worst: u128 = match name.as_str() {
                "add" => wl + wr,
                "mul" => wl * wr,
                _ => match &r {
                    BoundTerm::Lit(0) => return Err(bad("a literal divisor must not be 0")),
                    BoundTerm::Lit(d) => wl / (*d as u128),
                    _ => wl,
                },
            };
            if worst >= (1u128 << 64) {
                return Err(bad("the worst case of this term is not below 2^64"));
            }
            let t = match name.as_str() {
                "add" => BoundTerm::Add(Box::new(l), Box::new(r)),
                "mul" => BoundTerm::Mul(Box::new(l), Box::new(r)),
                _ => BoundTerm::Div(Box::new(l), Box::new(r)),
            };
            Ok((t, worst))
        }
        _ => Err(bad("not an integer, a parameter name or add/mul/div")),
    }
}

/// A read of a buffer found by the walk.
struct Walker<'a> {
    /// annotated buffer param position -> index of its entry in `entries`.
    annotated: BTreeMap<u32, usize>,
    bindings: &'a [Binding],
    /// Let-declared bindings: id -> number of loops enclosing the declaration.
    decl_depth: BTreeMap<BindingId, usize>,
    inductions: BTreeSet<BindingId>,
    depth: usize,
    pairs: Vec<IndexBasePair>,
    sites: BTreeMap<(u32, u32), IndexBaseSite>,
    next_site: u32,
    /// Per entry: views seen.
    views: Vec<BTreeSet<u8>>,
    per_entry_sites: Vec<u32>,
    /// Spans of every candidate read (rewritten or not), for the ambiguity guard.
    candidate_spans: Vec<(u32, u32)>,
    ambiguous: Option<Span>,
}

impl<'a> Walker<'a> {
    fn qualifies(&self, e: &HirExpr) -> Option<BindingId> {
        let HirExprKind::LocalRead(id) = &e.kind else { return None };
        if id.0 >= 0x8000_0000 || self.inductions.contains(id) {
            return None;
        }
        let d = *self.decl_depth.get(id)?;
        let b = self.bindings.iter().find(|b| b.id == *id)?;
        if b.is_mutable || b.ty != BindingTy::Scalar(ScalarTy::U32) {
            return None;
        }
        if self.depth > 0 && d < self.depth {
            Some(*id)
        } else {
            None
        }
    }

    /// Consider a read of `param_position` whose index is `index`.
    fn read(&mut self, param_position: u32, index: &HirExpr, view: IndexBaseView) {
        let Some(&entry) = self.annotated.get(&param_position) else { return };
        let key = (index.span.start, index.span.end);
        if self.candidate_spans.contains(&key) && self.ambiguous.is_none() {
            self.ambiguous = Some(index.span);
        }
        self.candidate_spans.push(key);
        let HirExprKind::Binary { op: BinOp::Add, lhs, rhs } = &index.kind else { return };
        if index.ty != ScalarTy::U32 {
            return;
        }
        let (ql, qr) = (self.qualifies(lhs), self.qualifies(rhs));
        let (base, on_left) = match (ql, qr) {
            (Some(b), None) => (b, true),
            (None, Some(b)) => (b, false),
            _ => return,
        };
        let pair = match self.pairs.iter().find(|p| p.param_position == param_position && p.base == base) {
            Some(p) => p.n,
            None => {
                let n = self.pairs.len() as u32;
                self.pairs.push(IndexBasePair { n, param_position, base, view });
                n
            }
        };
        let site = self.next_site;
        self.next_site += 1;
        self.sites.insert(key, IndexBaseSite { pair, site, base_on_left: on_left });
        self.per_entry_sites[entry] += 1;
        self.views[entry].insert(if view == IndexBaseView::Vec4 { 0 } else { 1 });
    }

    fn expr(&mut self, e: &HirExpr) {
        match &e.kind {
            HirExprKind::BufferRead { param_position, index, .. } => {
                self.read(*param_position, index, IndexBaseView::Scalar);
                self.expr(index);
            }
            HirExprKind::Unary { operand, .. } => self.expr(operand),
            HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::ShortCircuit { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            HirExprKind::BitwiseBuiltin { args, .. }
            | HirExprKind::SubgroupBuiltin { args, .. }
            | HirExprKind::CoopMatBuiltin { args, .. }
            | HirExprKind::Q4_0Builtin { args, .. }
            | HirExprKind::ExtInstBuiltin { args, .. } => args.iter().for_each(|a| self.expr(a)),
            HirExprKind::ScalarCast { arg, .. } => self.expr(arg),
            HirExprKind::SharedRead { index, .. } | HirExprKind::LocalArrayRead { index, .. } => self.expr(index),
            HirExprKind::IntLit { .. }
            | HirExprKind::FloatLit { .. }
            | HirExprKind::BoolLit(_)
            | HirExprKind::LocalRead(_)
            | HirExprKind::GidBuiltin { .. }
            | HirExprKind::LocalInvocationIdBuiltin { .. } => {}
        }
    }

    fn block(&mut self, stmts: &[HirStmt]) {
        for s in stmts {
            self.stmt(s);
        }
    }

    fn stmt(&mut self, s: &HirStmt) {
        match s {
            HirStmt::Let { binding, init, .. } => {
                self.expr(init);
                self.decl_depth.insert(*binding, self.depth);
            }
            HirStmt::Assign { value, .. } => self.expr(value),
            HirStmt::BufferWrite { index, value, .. }
            | HirStmt::SharedWrite { index, value, .. }
            | HirStmt::LocalArrayWrite { index, value, .. } => {
                self.expr(index);
                self.expr(value);
            }
            HirStmt::If(i) => self.hir_if(i),
            HirStmt::ForRange(f) => {
                // The range bounds are evaluated once, before the loop (design 2.2 rule 4).
                self.expr(&f.start);
                self.expr(&f.end);
                self.inductions.insert(f.induction);
                self.depth += 1;
                self.decl_depth.insert(f.induction, self.depth);
                self.block(&f.body);
                self.depth -= 1;
            }
            HirStmt::While(w) => {
                // The condition is evaluated on every iteration: it is inside the loop.
                self.depth += 1;
                self.expr(&w.cond);
                self.block(&w.body);
                self.depth -= 1;
            }
            HirStmt::CoopMatStore { element_offset, stride, .. } => {
                self.expr(element_offset);
                self.expr(stride);
            }
            HirStmt::VectorLoad4 { param_position, vec_index, .. } => {
                self.read(*param_position, vec_index, IndexBaseView::Vec4);
                self.expr(vec_index);
            }
            HirStmt::Return { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }

    fn hir_if(&mut self, i: &crate::control_flow::HirIf) {
        self.expr(&i.cond);
        self.block(&i.then_block);
        match i.else_arm.as_deref() {
            None => {}
            Some(HirElse::Block(b)) => self.block(b),
            Some(HirElse::If(n)) => self.hir_if(n),
        }
    }
}

/// Validate the annotations of one kernel and compute its sites. `stmts` and `bindings` are the typed body's
/// (empty for an empty body). Errors are pushed together; on any error the result is `Default`.
pub fn analyse(
    anns: &[RawHoist<'_>],
    params: &[KernelParam],
    stmts: &[HirStmt],
    bindings: &[Binding],
    errors: &mut Vec<HirError>,
) -> IndexBaseHoists {
    if anns.is_empty() {
        return IndexBaseHoists::default();
    }
    let before: usize = errors.len();
    let mut entries: Vec<IndexBaseEntry> = Vec::new();
    let mut entry_spans: Vec<(String, Span)> = Vec::new();
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    for a in anns {
        let [buf, bound] = a.args else {
            errors.push(HirError::HoistIndexBaseBadBound {
                term: format!("{} argument(s)", a.args.len()),
                reason: "@hoist_index_base takes exactly (buffer, bound)".into(),
                span: a.span,
            });
            continue;
        };
        let AnnotationArg::Ident(name) = &buf.node else {
            errors.push(HirError::HoistIndexBaseUnknownBuffer { name: term_text(&buf.node), span: a.span });
            continue;
        };
        let Some(p) = params.iter().find(|p| &p.name == name) else {
            errors.push(HirError::HoistIndexBaseUnknownBuffer { name: name.clone(), span: a.span });
            continue;
        };
        let readonly = matches!(&p.ty, Ty::Buffer(b) if b.access == BufferAccess::ReadOnly);
        if !readonly {
            errors.push(HirError::HoistIndexBaseNotReadonly { name: name.clone(), span: a.span });
            continue;
        }
        let lowered = lower_term(&bound.node, params);
        if !seen.insert(p.position) {
            errors.push(HirError::HoistIndexBaseDuplicate { name: name.clone(), span: a.span });
            continue;
        }
        let term = match lowered {
            Ok((t, _)) => t,
            Err((term, reason)) => {
                errors.push(HirError::HoistIndexBaseBadBound { term, reason, span: a.span });
                continue;
            }
        };
        let buffer_position: u32 = params.iter().filter(|q| matches!(q.ty, Ty::Buffer(_)) && q.position < p.position).count() as u32;
        entries.push(IndexBaseEntry {
            param_position: p.position,
            buffer_position,
            view: IndexBaseView::Scalar,
            bound_text: term.text(),
            bound: term,
            sites: 0,
        });
        entry_spans.push((name.clone(), a.span));
    }

    let mut w = Walker {
        annotated: entries.iter().enumerate().map(|(i, e)| (e.param_position, i)).collect(),
        bindings,
        decl_depth: BTreeMap::new(),
        inductions: BTreeSet::new(),
        depth: 0,
        pairs: Vec::new(),
        sites: BTreeMap::new(),
        next_site: 0,
        views: vec![BTreeSet::new(); entries.len()],
        per_entry_sites: vec![0; entries.len()],
        candidate_spans: Vec::new(),
        ambiguous: None,
    };
    w.block(stmts);

    if let Some(span) = w.ambiguous {
        errors.push(HirError::HoistIndexBaseAmbiguousSite { span });
    }
    for (i, e) in entries.iter_mut().enumerate() {
        let (name, span) = &entry_spans[i];
        e.sites = w.per_entry_sites[i];
        if e.sites == 0 {
            errors.push(HirError::HoistIndexBaseNoSite { name: name.clone(), span: *span });
        } else if w.views[i].len() > 1 {
            errors.push(HirError::HoistIndexBaseMixedViews { name: name.clone(), span: *span });
        } else if w.views[i].contains(&0) {
            e.view = IndexBaseView::Vec4;
        }
    }
    if errors.len() > before {
        return IndexBaseHoists::default();
    }
    IndexBaseHoists { entries, pairs: w.pairs, sites: w.sites }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hir::KernelBody;
    use crate::lower::lower_module;
    use axc_parser::parse;

    /// Lower `src` and return the kernel's result plus the errors (whole-module).
    fn lower(src: &str) -> (IndexBaseHoists, Vec<HirError>) {
        let (ast, lex_errs, parse_errs) = parse(src);
        assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
        assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
        let (m, errors, _w) = lower_module(&ast);
        let ib = match m.kernels.first().map(|k| &k.body) {
            Some(KernelBody::Typed(tb)) => tb.index_base.clone(),
            _ => IndexBaseHoists::default(),
        };
        (ib, errors)
    }

    fn kernel(ann: &str, body: &str) -> String {
        format!("@kernel @workgroup(32,1,1) {ann} fn k(n: u32, m: u32, f: f32, w: readonly_buffer[u32], x: readonly_buffer[f32], y: buffer[u32]) -> void {{ {body} return; }}")
    }

    fn ok(ann: &str, body: &str) -> IndexBaseHoists {
        let (ib, errors) = lower(&kernel(ann, body));
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        ib
    }

    fn errs(ann: &str, body: &str) -> Vec<HirError> {
        let (ib, errors) = lower(&kernel(ann, body));
        assert!(ib == IndexBaseHoists::default() || errors.is_empty());
        errors
    }

    const A: &str = "@hoist_index_base(w, n)";
    const LOOP_READ: &str = "let base: u32 = n * 2u32; for i in range(0u32, n) { y[i] = w[base + i]; }";

    // ── AT-3152 (rule, at the HIR level; the emitted text is asserted in axc-codegen-cuda) ─────────────

    #[test]
    fn at_3152_the_basic_site() {
        let ib = ok(A, LOOP_READ);
        assert_eq!(ib.entries.len(), 1);
        assert_eq!(ib.entries[0].view, IndexBaseView::Scalar);
        assert_eq!(ib.entries[0].sites, 1);
        assert_eq!(ib.entries[0].bound_text, "n");
        assert_eq!(ib.pairs.len(), 1);
        assert_eq!(ib.sites.len(), 1);
        assert!(ib.sites.values().next().unwrap().base_on_left);
    }

    #[test]
    fn at_3152_the_base_on_the_right_is_a_site_too() {
        let ib = ok(A, "let base: u32 = n * 2u32; for i in range(0u32, n) { y[i] = w[i + base]; }");
        assert!(!ib.sites.values().next().unwrap().base_on_left);
    }

    #[test]
    fn at_3152_two_pairs_numbered_in_first_site_order_and_sites_in_walk_order() {
        let ib = ok(
            "@hoist_index_base(w, n)",
            "let a: u32 = n; let b: u32 = n + 1u32; for i in range(0u32, n) { y[i] = w[b + i] + w[a + i] + w[b + 2u32]; }",
        );
        assert_eq!(ib.pairs.len(), 2);
        let bases: Vec<u32> = ib.pairs.iter().map(|p| p.base.0).collect();
        assert_eq!(ib.pairs[0].n, 0);
        assert_eq!(ib.pairs[1].n, 1);
        assert_ne!(bases[0], bases[1]);
        let mut by_site: Vec<(u32, u32)> = ib.sites.values().map(|s| (s.site, s.pair)).collect();
        by_site.sort();
        assert_eq!(by_site, vec![(0, 0), (1, 1), (2, 0)]);
    }

    #[test]
    fn at_3152_identical_index_text_in_two_statements_gives_two_sites() {
        let ib = ok(A, "let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + i]; y[i + 1u32] = w[base + i]; }");
        assert_eq!(ib.sites.len(), 2);
        let mut s: Vec<u32> = ib.sites.values().map(|s| s.site).collect();
        s.sort();
        assert_eq!(s, vec![0, 1]);
    }

    #[test]
    fn at_3152_a_while_loop_and_nested_loops_and_a_let_mut_source_and_a_read_outside_loops() {
        // while: the base declared before the loop.
        let ib = ok(A, "let base: u32 = n; let mut i: u32 = 0u32; while i < n { y[i] = w[base + i]; i = i + 1u32; }");
        assert_eq!(ib.sites.len(), 1);
        // nested loops, base in the outer body, read in the inner loop.
        let ib = ok(A, "for j in range(0u32, n) { let base: u32 = j * 2u32; for i in range(0u32, n) { y[i] = w[base + i]; } }");
        assert_eq!(ib.sites.len(), 1);
        // a base initialised from a `let mut` qualifies.
        let ib = ok(A, "let mut t: u32 = n; t = t + 1u32; let base: u32 = t; for i in range(0u32, n) { y[i] = w[base + i]; }");
        assert_eq!(ib.sites.len(), 1);
        // one base used by a loop read and by a read outside every loop: only the loop read is a site.
        let ib = ok(A, "let base: u32 = n; y[0u32] = w[base + 1u32]; for i in range(0u32, n) { y[i] = w[base + i]; }");
        assert_eq!(ib.sites.len(), 1);
        assert_eq!(ib.pairs.len(), 1);
        // an other operand that contains the base.
        let ib = ok(A, "let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + (base + 1u32)]; }");
        assert_eq!(ib.sites.len(), 1);
    }

    #[test]
    fn at_3152_reads_in_loop_headers() {
        // a `while` condition is inside the loop: rewritten.
        let ib = ok(A, "let base: u32 = n; let mut i: u32 = 0u32; while w[base + i] < 5u32 { i = i + 1u32; }");
        assert_eq!(ib.sites.len(), 1);
        // a `for` range bound with no enclosing loop is outside the loop: not rewritten (so: NoSite).
        let e = errs(A, "let base: u32 = n; for i in range(0u32, w[base + 1u32]) { y[i] = 1u32; }");
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseNoSite { .. }]), "{e:?}");
    }

    fn no_site(body: &str) {
        let e = errs(A, body);
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseNoSite { .. }]), "{body}: {e:?}");
    }

    #[test]
    fn at_3152_the_non_sites() {
        no_site("let mut base: u32 = n; for i in range(0u32, n) { y[i] = w[base + i]; }");
        no_site("for i in range(0u32, n) { y[i] = w[n + i]; }"); // a parameter
        no_site("for i in range(0u32, n) { for j in range(0u32, n) { y[j] = w[i + j]; } }"); // a for variable on the left, j on the right
        no_site("for i in range(0u32, n) { let base: u32 = i; y[i] = w[base + i]; }"); // declared inside the loop
        no_site("let base: u32 = n; for i in range(0u32, n) { let base: u32 = i; y[i] = w[base + 1u32]; }"); // shadowed in the loop
        no_site("let a: u32 = n; let b: u32 = m; for i in range(0u32, n) { y[i] = w[a + b]; }"); // both qualify
        no_site("let base: u32 = n; for i in range(0u32, n) { y[i] = w[base * i]; }"); // not an add
        no_site("let base: u32 = n; for i in range(0u32, n) { y[i] = w[i + 1u32]; }"); // no qualifying operand
        no_site("let base: u32 = n; for i in range(0u32, n) { y[base + i] = 1u32; }"); // a write
    }

    #[test]
    fn at_3152_an_unannotated_buffer_is_never_touched() {
        let ib = ok(A, &format!("{LOOP_READ} let b2: u32 = n; for i in range(0u32, n) {{ let t: f32 = x[b2 + i]; y[i] = 1u32; }}"));
        assert_eq!(ib.sites.len(), 1);
    }

    // ── AT-3153 (HIR errors) ──────────────────────────────────────────────────────────────────────────

    #[test]
    fn at_3153_unknown_buffer_and_not_readonly() {
        let e = errs("@hoist_index_base(zz, n)", LOOP_READ);
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseUnknownBuffer { name, .. }] if name == "zz"), "{e:?}");
        let e = errs("@hoist_index_base(y, n)", LOOP_READ);
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseNotReadonly { name, .. }] if name == "y"), "{e:?}");
    }

    fn bad_bound(bound: &str, why: &str) {
        let e = errs(&format!("@hoist_index_base(w, {bound})"), LOOP_READ);
        match e.as_slice() {
            [HirError::HoistIndexBaseBadBound { reason, .. }] => assert!(reason.contains(why), "{bound}: {reason}"),
            other => panic!("{bound}: {other:?}"),
        }
    }

    #[test]
    fn at_3153_bad_bounds() {
        bad_bound("mul(4294967295, mul(4294967295, mul(4294967295, mul(4294967295, 4294967295))))", "2^64");
        bad_bound("div(n, 0)", "divisor");
        bad_bound("f", "not a u32 scalar parameter");
        bad_bound("w", "not a u32 scalar parameter");
        bad_bound("nope", "not a parameter");
        bad_bound("4294967297", "within 0 ..= 2^32");
        bad_bound("sub(n, 1)", "only add, mul and div");
        bad_bound("add(n)", "exactly two arguments");
        bad_bound("true", "not an integer");
    }

    /// QA F-2: the cap is pinned at exactly 2^64: a worst case of 2^64 - 1 is accepted, 2^64 is refused.
    #[test]
    fn at_3153_the_cap_is_exactly_2_pow_64() {
        let accepted = |b: &str| {
            let ib = ok(&format!("@hoist_index_base(w, {b})"), LOOP_READ);
            assert_eq!(ib.entries.len(), 1, "{b}");
        };
        let refused = |b: &str| {
            let e = errs(&format!("@hoist_index_base(w, {b})"), LOOP_READ);
            assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseBadBound { reason, .. }] if reason.contains("2^64")), "{b}: {e:?}");
        };
        accepted("mul(4294967295, 4294967295)"); // 2^64 - 2^33 + 1
        accepted("mul(4294967296, 4294967295)"); // 2^64 - 2^32
        accepted("add(mul(4294967296, 4294967295), 4294967295)"); // 2^64 - 1
        refused("mul(4294967296, 4294967296)"); // 2^64
        refused("add(mul(4294967296, 4294967295), 4294967296)"); // 2^64
        refused("mul(add(m, n), 4294967295)"); // an identifier counts as 2^32 - 1: about 2^65
        // The cap applies to every term, not only the top: the inner product is 2^64 even though the divisor halves it.
        refused("div(mul(4294967296, 4294967296), 2)");
        // A literal divisor lowers the worst case of the term it divides: 2^64 - 2^32 over 2 is accepted.
        accepted("div(mul(4294967296, 4294967295), 2)");
    }

    #[test]
    fn at_3153_a_hole_in_the_bound_is_rejected_on_unsubstituted_source() {
        let src = "@kernel @workgroup(32,1,1) @strategy { lr: ?[256] } @hoist_index_base(w, add(n, ?lr)) fn k(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void { let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + i]; } return; }";
        let (_, e) = lower(src);
        assert!(e.iter().any(|x| matches!(x, HirError::HoistIndexBaseBadBound { reason, .. } if reason.contains("hole"))), "{e:?}");
        // After a textual substitution the bound is a literal and the source is accepted.
        let sub = src.replace("?lr", "256");
        let (ib, e) = lower(&sub);
        let hard: Vec<&HirError> = e.iter().filter(|x| !matches!(x, HirError::UndefinedStrategyHole { .. })).collect();
        assert!(hard.is_empty(), "{hard:?}");
        assert_eq!(ib.entries[0].bound_text, "add(n, 256)");
    }

    #[test]
    fn at_3153_duplicate_nosite_mixed_views_and_two_errors() {
        let e = errs("@hoist_index_base(w, n) @hoist_index_base(w, m)", LOOP_READ);
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseDuplicate { name, .. }] if name == "w"), "{e:?}");
        no_site("let base: u32 = n; y[0u32] = w[base + 1u32];");
        let e = errs(
            A,
            "array v: array[u32, 4]; let base: u32 = n; for i in range(0u32, n) { vload4(v, 0u32, w, base + i); y[i] = w[base + i]; }",
        );
        assert!(matches!(e.as_slice(), [HirError::HoistIndexBaseMixedViews { .. }]), "{e:?}");
        let e = errs("@hoist_index_base(zz, n) @hoist_index_base(x, n)", LOOP_READ);
        assert_eq!(e.len(), 2, "{e:?}");
        assert!(matches!(&e[0], HirError::HoistIndexBaseUnknownBuffer { .. }));
        assert!(matches!(&e[1], HirError::HoistIndexBaseNoSite { .. }));
    }

    #[test]
    fn at_3153_vector_view_is_recorded() {
        let ib = ok(A, "array v: array[u32, 4]; let base: u32 = n; for i in range(0u32, n) { vload4(v, 0u32, w, base + i); y[i] = v[0u32]; }");
        assert_eq!(ib.entries[0].view, IndexBaseView::Vec4);
        assert_eq!(ib.pairs[0].view, IndexBaseView::Vec4);
    }

    #[test]
    fn at_3153_ambiguous_site_is_found_on_a_hand_built_body() {
        let src = kernel(A, LOOP_READ);
        let (ast, _, _) = parse(&src);
        let (m, errors, _) = lower_module(&ast);
        assert!(errors.is_empty());
        let k = &m.kernels[0];
        let KernelBody::Typed(tb) = &k.body else { panic!() };
        // The same statements twice: every read span appears twice.
        let mut stmts = tb.stmts.clone();
        stmts.extend(tb.stmts.iter().cloned());
        let args = match &parse(&src).0.items[0].node {
            axc_parser::ast::Item::Kernel(kd) => kd.annotations.iter().find(|a| a.node.name.node == "hoist_index_base").unwrap().clone(),
        };
        let raw = RawHoist { args: &args.node.args, span: args.span };
        let mut errors: Vec<HirError> = Vec::new();
        let r = analyse(&[raw], &k.params, &stmts, &tb.bindings, &mut errors);
        assert!(errors.iter().any(|e| matches!(e, HirError::HoistIndexBaseAmbiguousSite { .. })), "{errors:?}");
        assert_eq!(r, IndexBaseHoists::default());
    }

    #[test]
    fn at_3153_a_canonical_bound_text_ignores_layout() {
        let a = ok("@hoist_index_base(w,   mul( m ,mul(9,div(n,256))) )", LOOP_READ);
        assert_eq!(a.entries[0].bound_text, "mul(m, mul(9, div(n, 256)))");
    }
}
