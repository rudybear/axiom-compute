//! Typed HIR to self-contained CUDA C text (design §3, §5, §6).
//!
//! The emitter walks the same one-kernel `HirModule` the SPIR-V backend consumes. Wherever
//! SPIR-V leaves a result undefined and C++ has undefined *behaviour*, it emits a defined
//! computation instead (§5): integer arithmetic on unsigned types, guarded shifts and
//! divisions, `= {}` local arrays, saturating float to int conversions. Every expression is
//! fully parenthesised and every operand carries exactly its C type, so the output does not
//! depend on C++ precedence or promotion rules.

use axc_hir::control_flow::{HirElse, HirForRange, HirIf, HirWhile};
use axc_hir::expr::{BinOp, BindingTy, BitwiseOp, ShortCircuitOp, UnaryOp};
use axc_hir::{
    BufferAccess, ExtInstBuiltin, HirExpr, HirExprKind, HirModule, HirStmt, Kernel, KernelBody,
    KernelBodyTyped, ParamTy, Q4_0Builtin, ScalarCastBuiltin, ScalarTy, SubgroupOp,
    SubgroupReduceKind,
};
use axc_lexer::Span;
use xxhash_rust::xxh3::xxh3_64;

use crate::meta::{
    BoundStatusMeta, BoundTermMeta, CudaCodegenOptionsMeta, CudaKernelMeta, CudaParamKind, IndexBaseHoistMeta,
    IndexBaseViewMeta, CUDA_META_SCHEMA_INDEX_BASE, CUDA_META_SCHEMA_VERSION, MIN_COMPUTE_CAPABILITY,
};
use axc_hir::index_base::{BoundTerm, IndexBaseView};
use std::collections::BTreeMap;
use crate::names;
use crate::prelude::{self, Helper, Needs};
use crate::support::{arena_layout, check_cuda_support, ArenaLayout, CudaUnsupported};

/// Options that change the emitted source (and therefore the sidecar).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCodegenOptions {
    /// Emit `__builtin_assume_aligned(p, 16)` for every buffer. Sound because the runtime
    /// requires 16-byte-aligned binding offsets. Default `true`.
    pub assume_buffer_align_16: bool,
    /// E1: emit the checked build of `@hoist_index_base` (`axc compile --cuda-check-index-wrap`): every rewritten
    /// read asserts `base + index < bound` on the device. A test build, never the shipped form. Default `false`.
    /// On a kernel without sites it changes nothing.
    pub check_index_wrap: bool,
}

impl Default for CudaCodegenOptions {
    fn default() -> Self {
        Self { assume_buffer_align_16: true, check_index_wrap: false }
    }
}

/// An emitted kernel: the `.cu` text and its sidecar.
#[derive(Clone, Debug, PartialEq)]
pub struct CudaKernelArtifact {
    /// Self-contained CUDA C, deterministic for a given input and options.
    pub source: String,
    /// What a host needs to launch it.
    pub meta: CudaKernelMeta,
}

/// Why emission failed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CudaCodegenError {
    /// The module has no kernels.
    #[error("HIR module contains no kernels")]
    NoKernels,
    /// `emit_cuda` emits one kernel per call; the driver splits multi-kernel files.
    #[error("emit_cuda operates on exactly one kernel; split upstream (got {got})")]
    TooManyKernels { got: usize },
    /// `@strategy` holes must be substituted before codegen.
    #[error("kernel `{kernel_name}` has unresolved @strategy holes `{holes:?}`; resolve them before emitting CUDA")]
    UnresolvedStrategyHole { kernel_name: String, holes: Vec<String> },
    /// A `shared[T, ?name]` length must be a literal before codegen.
    #[error("kernel `{kernel_name}` has an unresolved shared-array length hole `?{name}`; resolve it before emitting CUDA")]
    UnresolvedSharedLenHole { kernel_name: String, name: String },
    /// An invariant the support check guarantees was violated; a bug in this crate.
    #[error("internal CUDA codegen invariant violated: {what}")]
    Internal { what: &'static str },
    /// One or more constructs the CUDA target cannot emit; every one is listed.
    #[error("{}", render_unsupported(.0))]
    Unsupported(Vec<CudaUnsupported>),
}

fn render_unsupported(v: &[CudaUnsupported]) -> String {
    let mut s: String = format!("CUDA target: {} unsupported construct(s)", v.len());
    for u in v {
        s.push_str("\n  - ");
        s.push_str(&u.to_string());
    }
    s
}

/// Emit CUDA C for the single kernel of `module`.
///
/// Runs [`check_cuda_support`] first and fails with every problem it found, so a kernel that
/// reaches the text emitter is one the emitter handles completely.
pub fn emit_cuda(module: &HirModule, opts: &CudaCodegenOptions) -> Result<CudaKernelArtifact, CudaCodegenError> {
    let kernel: &Kernel = match module.kernels.as_slice() {
        [] => return Err(CudaCodegenError::NoKernels),
        [k] => k,
        many => return Err(CudaCodegenError::TooManyKernels { got: many.len() }),
    };
    if let Some(strategy) = &kernel.annotations.strategy {
        return Err(CudaCodegenError::UnresolvedStrategyHole {
            kernel_name: kernel.name.clone(),
            holes: strategy.map.keys().cloned().collect(),
        });
    }
    if let KernelBody::Typed(tb) = &kernel.body {
        if let Some(s) = tb.shared.iter().find(|s| s.len_hole.is_some()) {
            return Err(CudaCodegenError::UnresolvedSharedLenHole {
                kernel_name: kernel.name.clone(),
                name: s.len_hole.clone().unwrap_or_default(),
            });
        }
    }
    let problems: Vec<CudaUnsupported> = check_cuda_support(kernel);
    if !problems.is_empty() {
        return Err(CudaCodegenError::Unsupported(problems));
    }

    let layout: ArenaLayout = arena_layout(kernel);
    let mut em: Emitter<'_> = Emitter::new(kernel, opts, &layout);
    let body_text: String = em.emit_body()?;
    let sig: String = em.signature();
    let source: String = em.assemble(&body_text, &sig);

    let hoists: Vec<IndexBaseHoistMeta> = index_base_meta(kernel)?;
    let meta: CudaKernelMeta = CudaKernelMeta {
        schema_version: if hoists.is_empty() { CUDA_META_SCHEMA_VERSION } else { CUDA_META_SCHEMA_INDEX_BASE },
        kernel_name: kernel.name.clone(),
        entry_point: names::entry_point(&kernel.name),
        workgroup_size: [
            kernel.annotations.workgroup.x,
            kernel.annotations.workgroup.y,
            kernel.annotations.workgroup.z,
        ],
        binding_plan: kernel.binding_plan.clone(),
        param_order: kernel
            .params
            .iter()
            .map(|p| match &p.ty {
                ParamTy::Buffer(_) => kernel
                    .binding_plan
                    .buffers
                    .iter()
                    .find(|b| b.position == p.position)
                    .map(|b| CudaParamKind::Buffer { buffer_position: b.buffer_position })
                    .ok_or(CudaCodegenError::Internal { what: "a buffer parameter has no binding slot" }),
                ParamTy::Scalar(_) => kernel
                    .binding_plan
                    .scalars
                    .iter()
                    .find(|s| s.position == p.position)
                    .map(|s| CudaParamKind::Scalar { member_index: s.member_index })
                    .ok_or(CudaCodegenError::Internal { what: "a scalar parameter has no push-constant slot" }),
            })
            .collect::<Result<Vec<CudaParamKind>, CudaCodegenError>>()?,
        vector_buffers: match &kernel.body {
            KernelBody::Typed(tb) => axc_hir::vload4::vector_load_slots(&tb.stmts),
            KernelBody::Empty => Vec::new(),
        },
        shared_memory_bytes: layout.total_bytes,
        uses_warp_collectives: em.uses_collectives,
        min_compute_capability: MIN_COMPUTE_CAPABILITY,
        source_hash: xxh3_64(source.as_bytes()),
        codegen_options: CudaCodegenOptionsMeta {
            assume_buffer_align_16: opts.assume_buffer_align_16,
            // The option only has an effect on a kernel with sites; elsewhere the sidecar is unchanged.
            check_index_wrap: opts.check_index_wrap && !hoists.is_empty(),
        },
        index_base_hoists: hoists,
    };
    Ok(CudaKernelArtifact { source, meta })
}

/// The sidecar's `index_base_hoists` (design 4): one entry per annotation with rewritten reads.
fn index_base_meta(kernel: &Kernel) -> Result<Vec<IndexBaseHoistMeta>, CudaCodegenError> {
    let KernelBody::Typed(tb) = &kernel.body else { return Ok(Vec::new()) };
    fn term(t: &BoundTerm, kernel: &Kernel) -> Result<BoundTermMeta, CudaCodegenError> {
        Ok(match t {
            BoundTerm::Lit(v) => BoundTermMeta::Lit(*v),
            BoundTerm::Scalar { position, name } => {
                let slot = kernel
                    .binding_plan
                    .scalars
                    .iter()
                    .find(|s| s.position == *position)
                    .ok_or(CudaCodegenError::Internal { what: "a bound scalar has no push-constant slot" })?;
                BoundTermMeta::Scalar { member_index: slot.member_index, name: name.clone() }
            }
            BoundTerm::Add(a, b) => BoundTermMeta::Add(Box::new(term(a, kernel)?), Box::new(term(b, kernel)?)),
            BoundTerm::Mul(a, b) => BoundTermMeta::Mul(Box::new(term(a, kernel)?), Box::new(term(b, kernel)?)),
            BoundTerm::Div(a, b) => BoundTermMeta::Div(Box::new(term(a, kernel)?), Box::new(term(b, kernel)?)),
        })
    }
    let mut out: Vec<IndexBaseHoistMeta> = Vec::new();
    for e in tb.index_base.entries.iter().filter(|e| e.sites > 0) {
        let param = kernel
            .params
            .iter()
            .find(|p| p.position == e.param_position)
            .ok_or(CudaCodegenError::Internal { what: "a hoisted buffer has no parameter" })?;
        out.push(IndexBaseHoistMeta {
            buffer_position: e.buffer_position,
            param: param.name.clone(),
            view: match e.view {
                IndexBaseView::Vec4 => IndexBaseViewMeta::Vec4,
                IndexBaseView::Scalar => IndexBaseViewMeta::Scalar,
            },
            sites: e.sites,
            bound: term(&e.bound, kernel)?,
            bound_text: e.bound_text.clone(),
            bound_status: BoundStatusMeta::Trusted,
        });
    }
    Ok(out)
}

/// The emitter's exactly-once check on the site table (design 2.4): every key must have been reached once.
fn check_site_hits(
    sites: &BTreeMap<(u32, u32), axc_hir::index_base::IndexBaseSite>,
    hits: &BTreeMap<(u32, u32), u32>,
) -> Result<(), CudaCodegenError> {
    for key in sites.keys() {
        if hits.get(key).copied().unwrap_or(0) != 1 {
            return Err(CudaCodegenError::Internal { what: "index-base site mismatch" });
        }
    }
    if hits.keys().any(|k| !sites.contains_key(k)) {
        return Err(CudaCodegenError::Internal { what: "index-base site mismatch" });
    }
    Ok(())
}

// ── the emitter ─────────────────────────────────────────────────────────────

/// The C types are fixed by `ScalarTy`; f16 is the prelude's `axc_f16`.
fn c_type_name(ty: ScalarTy) -> &'static str {
    match ty {
        ScalarTy::I8 => "signed char",
        ScalarTy::I16 => "short",
        ScalarTy::I32 => "int",
        ScalarTy::I64 => "long long",
        ScalarTy::U8 => "unsigned char",
        ScalarTy::U16 => "unsigned short",
        ScalarTy::U32 => "unsigned",
        ScalarTy::U64 => "unsigned long long",
        ScalarTy::F16 => "axc_f16",
        ScalarTy::F32 => "float",
        ScalarTy::F64 => "double",
        ScalarTy::Bool => "bool",
    }
}

/// The unsigned type integer arithmetic on `ty` is computed in (at least 32 bits).
fn wide_unsigned(ty: ScalarTy) -> &'static str {
    if ty.bit_width() == 64 { "unsigned long long" } else { "unsigned" }
}

/// Sign-extended or zero-extended value of an integer literal's bits.
fn literal_value(ty: ScalarTy, bits: u64) -> i128 {
    let w: u32 = ty.bit_width();
    if ty.is_signed_integer() {
        let shift: u32 = 64 - w;
        i128::from(((bits << shift) as i64) >> shift)
    } else {
        i128::from(bits)
    }
}

struct Emitter<'k> {
    kernel: &'k Kernel,
    tb: Option<&'k KernelBodyTyped>,
    opts: &'k CudaCodegenOptions,
    layout: &'k ArenaLayout,
    needs: Needs,
    uses_collectives: bool,
    out: String,
    depth: usize,
    /// E1: how often each `index_base.sites` key was reached while emitting.
    site_hits: BTreeMap<(u32, u32), u32>,
}

impl<'k> Emitter<'k> {
    fn new(kernel: &'k Kernel, opts: &'k CudaCodegenOptions, layout: &'k ArenaLayout) -> Self {
        let tb: Option<&KernelBodyTyped> = match &kernel.body {
            KernelBody::Typed(tb) => Some(tb),
            KernelBody::Empty => None,
        };
        Emitter { kernel, tb, opts, layout, needs: Needs::default(), uses_collectives: false, out: String::new(), depth: 1, site_hits: BTreeMap::new() }
    }

    /// The C type of `ty`; records that the f16 prelude is needed.
    fn cty(&mut self, ty: ScalarTy) -> &'static str {
        if ty == ScalarTy::F16 {
            self.needs.need(Helper::F16);
        }
        c_type_name(ty)
    }

    fn line(&mut self, s: &str) {
        for _ in 0..self.depth {
            self.out.push_str("  ");
        }
        self.out.push_str(s);
        self.out.push('\n');
    }

    // ── signature and frame ─────────────────────────────────────────────────

    fn signature(&mut self) -> String {
        let mut params: Vec<String> = Vec::new();
        for p in &self.kernel.params {
            let name: String = names::param(p.position, &p.name);
            match &p.ty {
                ParamTy::Buffer(b) => {
                    let t: &'static str = self.cty(b.elem);
                    match b.access {
                        BufferAccess::ReadOnly => params.push(format!("const {t}* __restrict__ {name}")),
                        BufferAccess::ReadWrite | BufferAccess::WriteOnly => params.push(format!("{t}* {name}")),
                    }
                }
                ParamTy::Scalar(s) => {
                    let t: &'static str = self.cty(*s);
                    params.push(format!("{t} {name}"));
                }
            }
        }
        let wg = &self.kernel.annotations.workgroup;
        format!(
            "extern \"C\" __global__ void __launch_bounds__({}) {}({})",
            u64::from(wg.x) * u64::from(wg.y) * u64::from(wg.z),
            names::entry_point(&self.kernel.name),
            params.join(", "),
        )
    }

    fn emit_body(&mut self) -> Result<String, CudaCodegenError> {
        let Some(tb) = self.tb else {
            self.line("return;");
            return Ok(std::mem::take(&mut self.out));
        };

        if self.opts.check_index_wrap && !tb.index_base.sites.is_empty() {
            self.needs.need(Helper::IndexBaseCheck);
            let lines: Vec<String> = tb
                .index_base
                .entries
                .iter()
                .filter(|e| e.sites > 0)
                .map(|e| Ok(format!("const unsigned long long axc_ib_bound{} = {};", e.buffer_position, self.bound_c_text(&e.bound)?)))
                .collect::<Result<Vec<String>, CudaCodegenError>>()?;
            for l in lines {
                self.line(&l);
            }
        }
        if self.layout.total_bytes > 0 {
            let total: u32 = self.layout.total_bytes;
            self.line(&format!("__shared__ __align__(16) unsigned char axc_smem[{total}];"));
            for (i, s) in tb.shared.iter().enumerate() {
                let t: &'static str = self.cty(s.ty.elem);
                let off: u32 = self.layout.offsets.get(i).copied().unwrap_or(0);
                let n: String = names::shared(s.id.0, &s.name);
                self.line(&format!("{t}* {n} = ({t}*)(axc_smem + {off});"));
            }
        }
        if self.opts.assume_buffer_align_16 {
            let lines: Vec<String> = self
                .kernel
                .params
                .iter()
                .filter_map(|p| match &p.ty {
                    ParamTy::Buffer(b) => {
                        let n: String = names::param(p.position, &p.name);
                        let t: &'static str = c_type_name(b.elem);
                        let q: &str = if b.access == BufferAccess::ReadOnly { "const " } else { "" };
                        Some(format!("{n} = ({q}{t}*)__builtin_assume_aligned({n}, 16);"))
                    }
                    ParamTy::Scalar(_) => None,
                })
                .collect();
            for l in lines {
                self.line(&l);
            }
        }
        for la in &tb.local_arrays {
            let t: &'static str = self.cty(la.ty.elem);
            let n: String = names::local_array(la.id.0, &la.name);
            self.line(&format!("{t} {n}[{}] = {{}};", la.ty.len));
        }
        self.stmts(&tb.stmts)?;
        check_site_hits(&tb.index_base.sites, &self.site_hits)?;
        Ok(std::mem::take(&mut self.out))
    }

    /// The C text of a bound in 64-bit arithmetic (the checked build; exact because of the HIR cap).
    fn bound_c_text(&self, t: &BoundTerm) -> Result<String, CudaCodegenError> {
        Ok(match t {
            BoundTerm::Lit(v) => format!("{v}ull"),
            BoundTerm::Scalar { position, .. } => format!("(unsigned long long){}", self.param_name_at(*position)?),
            BoundTerm::Add(a, b) => format!("({} + {})", self.bound_c_text(a)?, self.bound_c_text(b)?),
            BoundTerm::Mul(a, b) => format!("({} * {})", self.bound_c_text(a)?, self.bound_c_text(b)?),
            BoundTerm::Div(a, b) => format!("axc_ib_div({}, {})", self.bound_c_text(a)?, self.bound_c_text(b)?),
        })
    }

    /// E1: if `index` is the index expression of a rewritten read, the whole subscript `axc_ib<N>[...]`.
    fn hoisted_read(&mut self, index: &HirExpr) -> Result<Option<String>, CudaCodegenError> {
        let Some(tb) = self.tb else { return Ok(None) };
        let key: (u32, u32) = (index.span.start, index.span.end);
        let Some(site) = tb.index_base.sites.get(&key) else { return Ok(None) };
        *self.site_hits.entry(key).or_insert(0) += 1;
        let HirExprKind::Binary { lhs, rhs, .. } = &index.kind else {
            return Err(CudaCodegenError::Internal { what: "index-base site mismatch" });
        };
        let (base_e, other_e): (&HirExpr, &HirExpr) = if site.base_on_left { (lhs, rhs) } else { (rhs, lhs) };
        let n: u32 = site.pair;
        let other: String = self.expr(other_e)?;
        if self.opts.check_index_wrap {
            let pair = tb.index_base.pairs.get(n as usize).ok_or(CudaCodegenError::Internal { what: "index-base site mismatch" })?;
            let entry = tb
                .index_base
                .entries
                .iter()
                .find(|e| e.param_position == pair.param_position)
                .ok_or(CudaCodegenError::Internal { what: "index-base site mismatch" })?;
            let base: String = self.expr(base_e)?;
            return Ok(Some(format!("axc_ib{n}[axc_ib_chk({base}, {other}, axc_ib_bound{}, {}u)]", entry.buffer_position, site.site)));
        }
        Ok(Some(format!("axc_ib{n}[{other}]")))
    }

    /// E1: the pointer lines of every pair whose base is `binding`, emitted right after its declaration.
    fn hoist_pointer_lines(&mut self, binding: axc_hir::BindingId) -> Result<(), CudaCodegenError> {
        let Some(tb) = self.tb else { return Ok(()) };
        for pair in tb.index_base.pairs.iter().filter(|p| p.base == binding) {
            let p: String = self.param_name_at(pair.param_position)?;
            let base: String = self.binding_name(binding)?;
            let elem: ScalarTy = match self.kernel.params.iter().find(|q| q.position == pair.param_position).map(|q| &q.ty) {
                Some(ParamTy::Buffer(b)) => b.elem,
                _ => return Err(CudaCodegenError::Internal { what: "a hoisted buffer has no parameter" }),
            };
            let n: u32 = pair.n;
            match pair.view {
                IndexBaseView::Vec4 => {
                    let vt: &'static str = match elem {
                        ScalarTy::U32 => "uint4",
                        ScalarTy::I32 => "int4",
                        ScalarTy::F32 => "float4",
                        _ => return Err(CudaCodegenError::Internal { what: "vload4 on an unsupported element type" }),
                    };
                    self.line(&format!("const {vt}* axc_ib{n} = reinterpret_cast<const {vt}*>({p}) + (unsigned long long){base};"));
                }
                IndexBaseView::Scalar => {
                    let t: &'static str = self.cty(elem);
                    self.line(&format!("const {t}* axc_ib{n} = {p} + (unsigned long long){base};"));
                }
            }
        }
        Ok(())
    }

    fn assemble(&mut self, body: &str, sig: &str) -> String {
        let k: &Kernel = self.kernel;
        let mut s: String = String::new();
        s.push_str("// Generated by axc (CUDA backend, stage CU1a). Do not edit.\n");
        s.push_str(&format!("// kernel: {}   entry: {}\n", banner_text(&k.name), names::entry_point(&k.name)));
        let wg = &k.annotations.workgroup;
        s.push_str(&format!("// @workgroup({}, {}, {})\n", wg.x, wg.y, wg.z));
        if let Some(i) = &k.annotations.intent {
            s.push_str(&format!("// @intent: {}\n", banner_text(i)));
        }
        if let Some(c) = &k.annotations.complexity {
            s.push_str(&format!("// @complexity: {c:?}\n"));
        }
        if k.annotations.subgroup_uniform {
            s.push_str("// @subgroup_uniform\n");
        }
        if let Some(log) = &k.annotations.opt_log {
            s.push_str(&format!("// @optimization_log: {} entries\n", log.entries.len()));
        }
        s.push('\n');
        s.push_str(&prelude::render(&self.needs));
        s.push('\n');
        s.push_str(sig);
        s.push_str(" {\n");
        s.push_str(body);
        s.push_str("}\n");
        s
    }

    // ── statements ──────────────────────────────────────────────────────────

    fn stmts(&mut self, stmts: &[HirStmt]) -> Result<(), CudaCodegenError> {
        for s in stmts {
            self.stmt(s)?;
        }
        Ok(())
    }

    fn block(&mut self, stmts: &[HirStmt]) -> Result<(), CudaCodegenError> {
        self.depth += 1;
        let r: Result<(), CudaCodegenError> = self.stmts(stmts);
        self.depth -= 1;
        r
    }

    fn binding_name(&self, id: axc_hir::BindingId) -> Result<String, CudaCodegenError> {
        match self.tb.and_then(|tb| tb.bindings.iter().find(|b| b.id == id)) {
            Some(b) => Ok(names::local(b.id.0, &b.name)),
            None => Err(CudaCodegenError::Internal { what: "a local binding has no entry in the typed body" }),
        }
    }

    fn stmt(&mut self, s: &HirStmt) -> Result<(), CudaCodegenError> {
        match s {
            HirStmt::Let { binding, init, .. } => {
                let mutable: bool = self
                    .tb
                    .and_then(|tb| tb.bindings.iter().find(|b| b.id == *binding))
                    .is_some_and(|b| b.is_mutable);
                let ty: ScalarTy = match self.tb.and_then(|tb| tb.bindings.iter().find(|b| b.id == *binding)) {
                    Some(b) => match b.ty {
                        BindingTy::Scalar(t) => t,
                        BindingTy::CoopMatrix(_) => return Err(unsupported_coopmat("matrix binding", init.span)),
                    },
                    None => return Err(CudaCodegenError::Internal { what: "a `let` binding has no entry in the typed body" }),
                };
                let t: &'static str = self.cty(ty);
                let name: String = self.binding_name(*binding)?;
                let v: String = self.expr(init)?;
                let q: &str = if mutable { "" } else { "const " };
                self.line(&format!("{q}{t} {name} = {v};"));
                self.hoist_pointer_lines(*binding)?;
            }
            HirStmt::Assign { binding, value, .. } => {
                let name: String = self.binding_name(*binding)?;
                let v: String = self.expr(value)?;
                self.line(&format!("{name} = {v};"));
            }
            HirStmt::Return { .. } => self.line("return;"),
            HirStmt::BufferWrite { param_position, index, value, .. } => {
                let p: String = self.param_name_at(*param_position)?;
                let i: String = self.expr(index)?;
                let v: String = self.expr(value)?;
                self.line(&format!("{p}[{i}] = {v};"));
            }
            HirStmt::If(i) => self.if_chain(i)?,
            HirStmt::ForRange(f) => self.for_range(f)?,
            HirStmt::While(w) => self.while_loop(w)?,
            HirStmt::Break { .. } => self.line("break;"),
            HirStmt::Continue { .. } => self.line("continue;"),
            HirStmt::Barrier { .. } => self.line("__syncthreads();"),
            HirStmt::CoopMatStore { span, .. } => return Err(unsupported_coopmat("coopmat_store", *span)),
            HirStmt::SharedWrite { shared_id, index, value, .. } => {
                let n: String = self.shared_name(*shared_id)?;
                let i: String = self.expr(index)?;
                let v: String = self.expr(value)?;
                self.line(&format!("{n}[{i}] = {v};"));
            }
            HirStmt::LocalArrayWrite { local_array_id, index, value, .. } => {
                let n: String = self.local_array_name(*local_array_id)?;
                let i: String = self.expr(index)?;
                let v: String = self.expr(value)?;
                self.line(&format!("{n}[{i}] = {v};"));
            }
            HirStmt::VectorLoad4 { local_array_id, dst_at, param_position, elem, vec_index, .. } => {
                // One 16-byte load through a `T4*` view of the parameter, then four scalar
                // stores into the local array (`LDG.E.128` after NVRTC).
                let n: String = self.local_array_name(*local_array_id)?;
                let p: String = self.param_name_at(*param_position)?;
                let hoisted: Option<String> = self.hoisted_read(vec_index)?;
                let i: String = if hoisted.is_some() { String::new() } else { self.expr(vec_index)? };
                let vt: &'static str = match elem {
                    ScalarTy::U32 => "uint4",
                    ScalarTy::I32 => "int4",
                    ScalarTy::F32 => "float4",
                    _ => return Err(CudaCodegenError::Internal { what: "vload4 on an unsupported element type" }),
                };
                self.line("{");
                self.depth += 1;
                match hoisted {
                    Some(h) => self.line(&format!("const {vt} axc_v = {h};")),
                    None => self.line(&format!("const {vt} axc_v = reinterpret_cast<const {vt}*>({p})[{i}];")),
                }
                for (k, c) in ["x", "y", "z", "w"].iter().enumerate() {
                    self.line(&format!("{n}[{}u] = axc_v.{c};", *dst_at as usize + k));
                }
                self.depth -= 1;
                self.line("}");
            }
            // Shared pointers and local arrays are declared once, at the top of the kernel.
            HirStmt::SharedDeclMarker { .. } | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
        Ok(())
    }

    fn if_chain(&mut self, i: &HirIf) -> Result<(), CudaCodegenError> {
        let c: String = self.expr(&i.cond)?;
        self.line(&format!("if ({c}) {{"));
        self.block(&i.then_block)?;
        self.if_tail(i.else_arm.as_deref())
    }

    /// Close the current arm and emit what follows it: nothing, `else`, or `else if`.
    fn if_tail(&mut self, arm: Option<&HirElse>) -> Result<(), CudaCodegenError> {
        match arm {
            None => self.line("}"),
            Some(HirElse::Block(b)) => {
                self.line("} else {");
                self.block(b)?;
                self.line("}");
            }
            Some(HirElse::If(next)) => {
                let c: String = self.expr(&next.cond)?;
                self.line(&format!("}} else if ({c}) {{"));
                self.block(&next.then_block)?;
                self.if_tail(next.else_arm.as_deref())?;
            }
        }
        Ok(())
    }

    fn for_range(&mut self, f: &HirForRange) -> Result<(), CudaCodegenError> {
        let iv: String = self.binding_name(f.induction)?;
        let e: String = names::loop_end(f.induction.0);
        let start: String = self.expr(&f.start)?;
        let end: String = self.expr(&f.end)?;
        let step: u32 = f.step.value;
        self.line("{");
        self.depth += 1;
        self.line(&format!("const unsigned {e} = {end};"));
        self.line(&format!("for (unsigned {iv} = {start}; {iv} < {e}; {iv} += {step}u) {{"));
        self.block(&f.body)?;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        Ok(())
    }

    fn while_loop(&mut self, w: &HirWhile) -> Result<(), CudaCodegenError> {
        let c: String = self.expr(&w.cond)?;
        self.line(&format!("while ({c}) {{"));
        self.block(&w.body)?;
        self.line("}");
        Ok(())
    }

    // ── names ───────────────────────────────────────────────────────────────

    fn param_name_at(&self, position: u32) -> Result<String, CudaCodegenError> {
        match self.kernel.params.iter().find(|p| p.position == position) {
            Some(p) => Ok(names::param(p.position, &p.name)),
            None => Err(CudaCodegenError::Internal { what: "a parameter position has no parameter" }),
        }
    }

    fn shared_name(&self, id: u32) -> Result<String, CudaCodegenError> {
        match self.tb.and_then(|tb| tb.shared.iter().find(|s| s.id.0 == id)) {
            Some(s) => Ok(names::shared(s.id.0, &s.name)),
            None => Err(CudaCodegenError::Internal { what: "a shared array has no entry in the typed body" }),
        }
    }

    fn local_array_name(&self, id: u32) -> Result<String, CudaCodegenError> {
        match self.tb.and_then(|tb| tb.local_arrays.iter().find(|s| s.id.0 == id)) {
            Some(s) => Ok(names::local_array(s.id.0, &s.name)),
            None => Err(CudaCodegenError::Internal { what: "a local array has no entry in the typed body" }),
        }
    }

    // ── expressions ─────────────────────────────────────────────────────────

    fn expr(&mut self, e: &HirExpr) -> Result<String, CudaCodegenError> {
        match &e.kind {
            HirExprKind::IntLit { value } => Ok(self.int_literal(value.ty, value.bits)),
            HirExprKind::FloatLit { value } => Ok(self.float_literal(value.ty, value.bits)),
            HirExprKind::BoolLit(b) => Ok(if *b { "true".to_owned() } else { "false".to_owned() }),
            HirExprKind::LocalRead(id) => {
                if id.0 >= 0x8000_0000 {
                    // Sentinel `BindingId(u32::MAX - position)`: a scalar parameter.
                    self.param_name_at(u32::MAX - id.0)
                } else {
                    self.binding_name(*id)
                }
            }
            HirExprKind::Unary { op, operand } => self.unary(*op, operand, e),
            HirExprKind::Binary { op, lhs, rhs } => self.binary(*op, lhs, rhs, e),
            HirExprKind::ShortCircuit { op, lhs, rhs } => {
                let l: String = self.expr(lhs)?;
                let r: String = self.expr(rhs)?;
                let o: &str = match op {
                    ShortCircuitOp::And => "&&",
                    ShortCircuitOp::Or => "||",
                };
                Ok(format!("({l} {o} {r})"))
            }
            HirExprKind::BitwiseBuiltin { op, args } => self.bitwise(*op, args, e.ty),
            HirExprKind::BufferRead { param_position, index, .. } => {
                if let Some(h) = self.hoisted_read(index)? {
                    return Ok(h);
                }
                let p: String = self.param_name_at(*param_position)?;
                let i: String = self.expr(index)?;
                Ok(format!("{p}[{i}]"))
            }
            HirExprKind::GidBuiltin { axis } => {
                let a: char = axis_char(*axis);
                Ok(format!("(blockIdx.{a} * blockDim.{a} + threadIdx.{a})"))
            }
            HirExprKind::LocalInvocationIdBuiltin { axis } => Ok(format!("threadIdx.{}", axis_char(*axis))),
            HirExprKind::SubgroupBuiltin { op, args } => self.subgroup(*op, args, e.ty),
            HirExprKind::CoopMatBuiltin { op, .. } => Err(unsupported_coopmat(op.source_name(), e.span)),
            HirExprKind::Q4_0Builtin { op, args, buf_param_index } => self.q4_0(*op, args, *buf_param_index),
            HirExprKind::ExtInstBuiltin { op, args } => {
                let mut a: Vec<String> = Vec::new();
                for x in args {
                    a.push(self.expr(x)?);
                }
                let f: &str = match op {
                    ExtInstBuiltin::Exp => "expf",
                    ExtInstBuiltin::Floor => "floorf",
                    ExtInstBuiltin::Round => "rintf",
                    ExtInstBuiltin::Abs => "fabsf",
                    ExtInstBuiltin::Fmin => "fminf",
                    ExtInstBuiltin::Fmax => "fmaxf",
                    ExtInstBuiltin::Sqrt => "sqrtf",
                    ExtInstBuiltin::InverseSqrt => "rsqrtf",
                };
                Ok(format!("{f}({})", a.join(", ")))
            }
            HirExprKind::ScalarCast { op, arg } => {
                let a: String = self.expr(arg)?;
                Ok(self.scalar_cast(*op, &a))
            }
            HirExprKind::SharedRead { shared_id, index } => {
                let n: String = self.shared_name(*shared_id)?;
                let i: String = self.expr(index)?;
                Ok(format!("{n}[{i}]"))
            }
            HirExprKind::LocalArrayRead { local_array_id, index } => {
                let n: String = self.local_array_name(*local_array_id)?;
                let i: String = self.expr(index)?;
                Ok(format!("{n}[{i}]"))
            }
        }
    }

    fn int_literal(&mut self, ty: ScalarTy, bits: u64) -> String {
        let v: i128 = literal_value(ty, bits);
        match ty {
            ScalarTy::U32 => format!("{v}u"),
            ScalarTy::U64 => format!("{v}ull"),
            ScalarTy::U8 | ScalarTy::U16 => format!("(({})({v}u))", c_type_name(ty)),
            ScalarTy::I32 => {
                if v == i128::from(i32::MIN) { "(-2147483647 - 1)".to_owned() } else if v < 0 { format!("({v})") } else { format!("{v}") }
            }
            ScalarTy::I64 => {
                if v == i128::from(i64::MIN) { "(-9223372036854775807ll - 1ll)".to_owned() } else if v < 0 { format!("({v}ll)") } else { format!("{v}ll") }
            }
            ScalarTy::I8 | ScalarTy::I16 => format!("(({})({v}))", c_type_name(ty)),
            // Not integer types: the typechecker never builds an IntLit of these.
            ScalarTy::F16 | ScalarTy::F32 | ScalarTy::F64 | ScalarTy::Bool => format!("{v}"),
        }
    }

    fn float_literal(&mut self, ty: ScalarTy, bits: u64) -> String {
        match ty {
            ScalarTy::F32 => format!("__int_as_float(0x{:08x}u)", bits as u32),
            ScalarTy::F64 => format!("__longlong_as_double(0x{bits:016x}ll)"),
            ScalarTy::F16 => {
                self.needs.need(Helper::F16);
                format!("axc_f16{{0x{:04x}u}}", bits as u16)
            }
            _ => format!("{bits}"),
        }
    }

    fn unary(&mut self, op: UnaryOp, operand: &HirExpr, e: &HirExpr) -> Result<String, CudaCodegenError> {
        let x: String = self.expr(operand)?;
        match op {
            UnaryOp::LogicalNot => Ok(format!("(!{x})")),
            UnaryOp::Neg => match e.ty {
                ScalarTy::F32 | ScalarTy::F64 => Ok(format!("(-{x})")),
                ScalarTy::F16 => Err(CudaCodegenError::Unsupported(vec![CudaUnsupported::F16ArithmeticNotYetSupported { span: e.span }])),
                t => {
                    let (c, u) = (c_type_name(t), wide_unsigned(t));
                    Ok(format!("(({c})(({u})0 - ({u}){x}))"))
                }
            },
        }
    }

    fn binary(&mut self, op: BinOp, lhs: &HirExpr, rhs: &HirExpr, e: &HirExpr) -> Result<String, CudaCodegenError> {
        let operand_ty: ScalarTy = lhs.ty;
        if operand_ty == ScalarTy::F16 || e.ty == ScalarTy::F16 {
            return Err(CudaCodegenError::Unsupported(vec![CudaUnsupported::F16ArithmeticNotYetSupported { span: e.span }]));
        }
        let l: String = self.expr(lhs)?;
        let r: String = self.expr(rhs)?;
        let cmp: Option<&str> = match op {
            BinOp::Eq => Some("=="),
            BinOp::Lt => Some("<"),
            BinOp::LtEq => Some("<="),
            BinOp::Gt => Some(">"),
            BinOp::GtEq => Some(">="),
            BinOp::Neq => None,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Rem => None,
        };
        if let Some(c) = cmp {
            return Ok(format!("({l} {c} {r})"));
        }
        if op == BinOp::Neq {
            if operand_ty.is_float() {
                self.needs.need(Helper::FloatNe);
                return Ok(format!("axc_fne({l}, {r})"));
            }
            return Ok(format!("({l} != {r})"));
        }

        // Arithmetic.
        if operand_ty.is_float() {
            return Ok(match op {
                BinOp::Add => format!("({l} + {r})"),
                BinOp::Sub => format!("({l} - {r})"),
                BinOp::Mul => format!("({l} * {r})"),
                BinOp::Div => format!("({l} / {r})"),
                BinOp::Rem => format!("{}({l}, {r})", if operand_ty == ScalarTy::F64 { "fmod" } else { "fmodf" }),
                BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                    return Err(CudaCodegenError::Internal { what: "comparison reached float arithmetic" });
                }
            });
        }
        let (c, u) = (c_type_name(operand_ty), wide_unsigned(operand_ty));
        let plain_unsigned: bool = matches!(operand_ty, ScalarTy::U32 | ScalarTy::U64);
        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul => {
                let o: &str = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    _ => "*",
                };
                if plain_unsigned {
                    Ok(format!("({l} {o} {r})"))
                } else {
                    Ok(format!("(({c})(({u}){l} {o} ({u}){r}))"))
                }
            }
            BinOp::Div | BinOp::Rem => {
                let is_div: bool = op == BinOp::Div;
                let divisor: Option<i128> = match &rhs.kind {
                    HirExprKind::IntLit { value } => Some(literal_value(value.ty, value.bits)),
                    _ => None,
                };
                match divisor {
                    Some(0) => Ok(format!("(({c})0)")),
                    Some(-1) if operand_ty.is_signed_integer() => {
                        if is_div {
                            Ok(format!("(({c})(({u})0 - ({u}){l}))"))
                        } else {
                            Ok(format!("(({c})0)"))
                        }
                    }
                    Some(_) => Ok(format!("(({c})({l} {} {r}))", if is_div { "/" } else { "%" })),
                    None => {
                        self.needs.need(Helper::IntOps);
                        Ok(format!("axc_{}<{c}>({l}, {r})", if is_div { "div" } else { "rem" }))
                    }
                }
            }
            BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                Err(CudaCodegenError::Internal { what: "comparison reached integer arithmetic" })
            }
        }
    }

    fn bitwise(&mut self, op: BitwiseOp, args: &[HirExpr], ty: ScalarTy) -> Result<String, CudaCodegenError> {
        let mut a: Vec<String> = Vec::new();
        for x in args {
            a.push(self.expr(x)?);
        }
        let (c, u) = (c_type_name(ty), wide_unsigned(ty));
        let plain: bool = matches!(ty, ScalarTy::U32 | ScalarTy::U64);
        match op {
            BitwiseOp::Band | BitwiseOp::Bor | BitwiseOp::Bxor => {
                let o: &str = match op {
                    BitwiseOp::Band => "&",
                    BitwiseOp::Bor => "|",
                    _ => "^",
                };
                let (l, r) = (a.first().cloned().unwrap_or_default(), a.get(1).cloned().unwrap_or_default());
                if plain { Ok(format!("({l} {o} {r})")) } else { Ok(format!("(({c})(({u}){l} {o} ({u}){r}))")) }
            }
            BitwiseOp::Bnot => {
                let x: String = a.first().cloned().unwrap_or_default();
                Ok(format!("(({c})(~({u}){x}))"))
            }
            BitwiseOp::Shl | BitwiseOp::Shr | BitwiseOp::Lshr => {
                let x: String = a.first().cloned().unwrap_or_default();
                let n: String = a.get(1).cloned().unwrap_or_default();
                let w: i128 = i128::from(ty.bit_width());
                let lit: Option<i128> = match args.get(1).map(|e| &e.kind) {
                    Some(HirExprKind::IntLit { value }) => Some(literal_value(value.ty, value.bits)),
                    _ => None,
                };
                let helper: &str = match op {
                    BitwiseOp::Shl => "shl",
                    BitwiseOp::Shr => "shr",
                    _ => "lshr",
                };
                match lit {
                    // A shift amount in range is a plain C shift.
                    Some(v) if (0..w).contains(&v) => Ok(match op {
                        BitwiseOp::Shl => format!("(({c})(({u}){x} << {v}))"),
                        BitwiseOp::Shr => format!("(({c})({x} >> {v}))"),
                        _ => format!("(({c})(({u}){x} >> {v}))"),
                    }),
                    // Any other literal amount has a constant result (PTX clamping).
                    Some(_) if op != BitwiseOp::Shr => Ok(format!("(({c})0)")),
                    _ => {
                        self.needs.need(Helper::IntOps);
                        Ok(format!("axc_{helper}<{c}>({x}, {n})"))
                    }
                }
            }
        }
    }

    fn subgroup(&mut self, op: SubgroupOp, args: &[HirExpr], ty: ScalarTy) -> Result<String, CudaCodegenError> {
        let mut a: Vec<String> = Vec::new();
        for x in args {
            a.push(self.expr(x)?);
        }
        let x: String = a.first().cloned().unwrap_or_default();
        // True only when a `__*_sync` intrinsic is emitted: `subgroup_elect`,
        // `subgroup_invocation_id` and `subgroup_size` read the lane id and need no sync.
        if matches!(
            op,
            SubgroupOp::Reduce(_)
                | SubgroupOp::BroadcastFirst
                | SubgroupOp::All
                | SubgroupOp::Any
                | SubgroupOp::Shuffle
                | SubgroupOp::ShuffleXor
        ) {
            self.uses_collectives = true;
        }
        match op {
            SubgroupOp::InvocationId => {
                self.needs.need(Helper::LaneId);
                Ok("axc_laneid()".to_owned())
            }
            SubgroupOp::Size => Ok("32u".to_owned()),
            SubgroupOp::Elect => {
                self.needs.need(Helper::LaneId);
                Ok("(axc_laneid() == 0u)".to_owned())
            }
            SubgroupOp::Reduce(kind) => {
                let k: &str = match kind {
                    SubgroupReduceKind::Add => "add",
                    SubgroupReduceKind::Min => "min",
                    SubgroupReduceKind::Max => "max",
                };
                match ty {
                    ScalarTy::I32 | ScalarTy::U32 => Ok(format!("__reduce_{k}_sync(0xffffffffu, {x})")),
                    ScalarTy::F32 | ScalarTy::F64 => {
                        let (suffix, h): (&str, Helper) = match (ty, kind) {
                            (ScalarTy::F32, SubgroupReduceKind::Add) => ("f32", Helper::ReduceAddF32),
                            (ScalarTy::F32, SubgroupReduceKind::Min) => ("f32", Helper::ReduceMinF32),
                            (ScalarTy::F32, SubgroupReduceKind::Max) => ("f32", Helper::ReduceMaxF32),
                            (_, SubgroupReduceKind::Add) => ("f64", Helper::ReduceAddF64),
                            (_, SubgroupReduceKind::Min) => ("f64", Helper::ReduceMinF64),
                            (_, SubgroupReduceKind::Max) => ("f64", Helper::ReduceMaxF64),
                        };
                        self.needs.need(h);
                        Ok(format!("axc_reduce_{k}_{suffix}({x})"))
                    }
                    // The typechecker admits only i32, u32, f32 and f64 here.
                    _ => Err(CudaCodegenError::Internal { what: "subgroup reduce on an unsupported element type" }),
                }
            }
            SubgroupOp::BroadcastFirst => {
                if ty == ScalarTy::Bool {
                    Ok(format!("((bool)__shfl_sync(0xffffffffu, (unsigned){x}, 0))"))
                } else {
                    Ok(format!("__shfl_sync(0xffffffffu, {x}, 0)"))
                }
            }
            SubgroupOp::Shuffle | SubgroupOp::ShuffleXor => {
                let lane: String = a.get(1).cloned().unwrap_or_default();
                let f: &str = if op == SubgroupOp::Shuffle { "__shfl_sync" } else { "__shfl_xor_sync" };
                Ok(format!("{f}(0xffffffffu, {x}, (int){lane})"))
            }
            SubgroupOp::All => Ok(format!("(__all_sync(0xffffffffu, {x}) != 0)")),
            SubgroupOp::Any => Ok(format!("(__any_sync(0xffffffffu, {x}) != 0)")),
        }
    }

    fn q4_0(&mut self, op: Q4_0Builtin, args: &[HirExpr], buf: Option<u32>) -> Result<String, CudaCodegenError> {
        match op {
            Q4_0Builtin::PtrReadU8Zext | Q4_0Builtin::PtrReadU16Zext => {
                // args[0] is a placeholder for the buffer parameter; the slot is `buf`.
                let slot: Option<&axc_hir::BufferBindingSlot> = buf.and_then(|i| self.kernel.binding_plan.buffers.get(i as usize));
                let name: String = match slot {
                    Some(s) => names::param(s.position, &s.name),
                    None => return Err(CudaCodegenError::Internal { what: "ptr_read on an unknown buffer slot" }),
                };
                let off: String = match args.get(1) {
                    Some(o) => self.expr(o)?,
                    None => "0u".to_owned(),
                };
                if op == Q4_0Builtin::PtrReadU8Zext {
                    Ok(format!("((unsigned){name}[{off}])"))
                } else {
                    self.needs.need(Helper::LdU16);
                    Ok(format!("axc_ld_u16({name}, {off})"))
                }
            }
            Q4_0Builtin::F16BitsToF32 => {
                self.needs.need(Helper::F16);
                let x: String = self.expr_arg(args, 0)?;
                Ok(format!("axc_f16_bits_to_f32({x})"))
            }
            Q4_0Builtin::F16BitsFromF32 => {
                self.needs.need(Helper::F16);
                let x: String = self.expr_arg(args, 0)?;
                Ok(format!("axc_f16_bits_from_f32({x})"))
            }
            Q4_0Builtin::F32FromU32 => {
                let x: String = self.expr_arg(args, 0)?;
                Ok(format!("((float){x})"))
            }
            Q4_0Builtin::F32ToF16 => {
                self.needs.need(Helper::F16);
                let x: String = self.expr_arg(args, 0)?;
                Ok(format!("axc_f32_to_f16({x})"))
            }
        }
    }

    fn expr_arg(&mut self, args: &[HirExpr], i: usize) -> Result<String, CudaCodegenError> {
        match args.get(i) {
            Some(a) => self.expr(a),
            None => Ok("0".to_owned()),
        }
    }

    fn scalar_cast(&mut self, op: ScalarCastBuiltin, x: &str) -> String {
        match op {
            ScalarCastBuiltin::F32FromF16 => {
                self.needs.need(Helper::F16);
                format!("axc_f16_to_f32({x})")
            }
            ScalarCastBuiltin::F32FromI32 => format!("((float){x})"),
            ScalarCastBuiltin::I32FromF32 => format!("__float2int_rz({x})"),
            ScalarCastBuiltin::U32FromF32 => format!("__float2uint_rz({x})"),
            ScalarCastBuiltin::I32FromU32 => format!("((int){x})"),
            ScalarCastBuiltin::U32FromI32 => format!("((unsigned){x})"),
            ScalarCastBuiltin::U8FromU32 => format!("((unsigned char){x})"),
            ScalarCastBuiltin::I8FromI32 => format!("((signed char){x})"),
            ScalarCastBuiltin::U32FromU8 => format!("((unsigned){x})"),
            ScalarCastBuiltin::I32FromI8 => format!("((int){x})"),
        }
    }
}

fn axis_char(axis: u32) -> char {
    match axis {
        0 => 'x',
        1 => 'y',
        _ => 'z',
    }
}

fn unsupported_coopmat(builtin: &'static str, span: Span) -> CudaCodegenError {
    CudaCodegenError::Unsupported(vec![CudaUnsupported::CooperativeMatrix { builtin, span }])
}

/// Make free text safe inside a `//` banner line.
fn banner_text(s: &str) -> String {
    s.chars().map(|c| if c == '\n' || c == '\r' { ' ' } else { c }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn literal_value_sign_extends() {
        assert_eq!(literal_value(ScalarTy::I8, 0xff), -1);
        assert_eq!(literal_value(ScalarTy::I32, 0x8000_0000), i128::from(i32::MIN));
        assert_eq!(literal_value(ScalarTy::U32, 0xffff_ffff), 4_294_967_295);
        assert_eq!(literal_value(ScalarTy::I64, u64::MAX), -1);
    }

    #[test]
    fn banner_text_has_no_newline() {
        assert_eq!(banner_text("a\nb"), "a b");
    }
}

#[cfg(test)]
mod e1_tests {
    use super::*;
    use axc_hir::index_base::IndexBaseSite;

    #[test]
    fn at_3152_check_site_hits_requires_each_key_exactly_once() {
        let site = IndexBaseSite { pair: 0, site: 0, base_on_left: true };
        let sites: BTreeMap<(u32, u32), IndexBaseSite> = [((1, 2), site.clone()), ((3, 4), site)].into_iter().collect();
        let once: BTreeMap<(u32, u32), u32> = [((1, 2), 1), ((3, 4), 1)].into_iter().collect();
        assert!(check_site_hits(&sites, &once).is_ok());
        let unreached: BTreeMap<(u32, u32), u32> = [((1, 2), 1)].into_iter().collect();
        assert_eq!(check_site_hits(&sites, &unreached).unwrap_err(), CudaCodegenError::Internal { what: "index-base site mismatch" });
        let twice: BTreeMap<(u32, u32), u32> = [((1, 2), 2), ((3, 4), 1)].into_iter().collect();
        assert_eq!(check_site_hits(&sites, &twice).unwrap_err(), CudaCodegenError::Internal { what: "index-base site mismatch" });
        let stray: BTreeMap<(u32, u32), u32> = [((1, 2), 1), ((3, 4), 1), ((5, 6), 1)].into_iter().collect();
        assert!(check_site_hits(&sites, &stray).is_err());
        assert!(check_site_hits(&BTreeMap::new(), &BTreeMap::new()).is_ok());
    }
}
