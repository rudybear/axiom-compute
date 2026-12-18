//! Typechecking of the cooperative-matrix-2 surface: `@decode fn` declarations and the
//! tensor-addressed loads. Data types and the language rules are documented in
//! `crate::coopmat2`.

use axc_lexer::Span;
use axc_parser::ast as past;

use super::{check_expr, typecheck_block_stmts, typeref_to_scalar, TypeChecker, TypecheckError};
use crate::buffer::BufferAccess;
use crate::coopmat::{is_allowed_coopmat_element, CoopMatBuiltin, CoopMatKey, CoopMatLoadSource};
use crate::coopmat2::{DecodeFn, DecodeFnRejection, TensorLoadRejection, DECODE_FN_PARAM_COUNT};
use crate::expr::{BindingId, HirExpr, HirExprKind, HirStmt};
use crate::param::Ty as ParamTy;
use crate::ty::ScalarTy;

fn reject(tc: &mut TypeChecker<'_>, name: &str, rejection: DecodeFnRejection, span: Span) {
    tc.errors.push(TypecheckError::DecodeFnInvalid { name: name.to_owned(), rejection, span });
}

/// Typecheck a `@decode fn` declaration and, if it is valid, record it in `tc.coopmat2`.
///
/// `at_kernel_scope` is false for a declaration inside an `if` / `for` / `while` body.
pub(super) fn check_decode_fn_decl(
    tc: &mut TypeChecker<'_>,
    decl: &past::DecodeFnDecl,
    stmt_span: Span,
    at_kernel_scope: bool,
) {
    let name: &str = &decl.name.node;
    if !at_kernel_scope {
        reject(tc, name, DecodeFnRejection::NotAtKernelScope, stmt_span);
        return;
    }
    let errors_before: usize = tc.errors.len();

    // ── Name ──────────────────────────────────────────────────────────────────
    let name_taken: bool = tc.find_param(name).is_some()
        || tc.find_binding(name).is_some()
        || tc.find_shared(name).is_some()
        || tc.local_array_name_map.contains_key(name)
        || tc.coopmat2.decode_fns.iter().any(|f| f.name == name)
        || name == "matrix"
        || axc_lexer::is_reserved_subgroup_builtin(name)
        || axc_lexer::is_reserved_vload_builtin(name)
        || crate::q4_0::is_reserved_q4_0_builtin(name)
        || crate::ext_inst::is_reserved_ext_inst_builtin(name)
        || crate::cast::is_reserved_scalar_cast_builtin(name);
    if crate::coopmat::is_reserved_coopmat_builtin(name) {
        tc.errors.push(TypecheckError::ReservedCoopMatBuiltinName {
            name: name.to_owned(),
            span: decl.name.span,
        });
    } else if name_taken {
        reject(tc, name, DecodeFnRejection::NameCollision, decl.name.span);
    }

    // ── Signature ─────────────────────────────────────────────────────────────
    if decl.params.len() != DECODE_FN_PARAM_COUNT {
        reject(tc, name, DecodeFnRejection::WrongParamCount { found: decl.params.len() }, decl.name.span);
    }
    for (index, param) in decl.params.iter().enumerate() {
        if typeref_to_scalar(&param.node.ty.node) != Ok(ScalarTy::U32) {
            reject(tc, name, DecodeFnRejection::ParamNotU32 { index }, param.node.ty.span);
        }
        let pname: &str = &param.node.name.node;
        if tc.find_param(pname).is_some() || tc.find_shared(pname).is_some() {
            reject(
                tc,
                name,
                DecodeFnRejection::ParamNameCollision { name: pname.to_owned() },
                param.node.name.span,
            );
        }
    }
    let ret: Option<ScalarTy> = match typeref_to_scalar(&decl.return_type.node) {
        Ok(ty) if is_allowed_coopmat_element(ty) => Some(ty),
        _ => {
            reject(tc, name, DecodeFnRejection::ReturnTypeUnsupported, decl.return_type.span);
            None
        }
    };

    // ── Body shape: immutable scalar lets, then one `return <expr>;` ──────────
    let stmts = &decl.body.node.stmts;
    let (lets, ret_expr_ast) = match stmts.split_last() {
        Some((last, lets)) => match &last.node {
            past::Stmt::Return(Some(expr)) => (lets, Some(expr)),
            _ => {
                reject(tc, name, DecodeFnRejection::MissingReturnValue, last.span);
                (lets, None)
            }
        },
        None => {
            reject(tc, name, DecodeFnRejection::MissingReturnValue, decl.body.span);
            (&stmts[..], None)
        }
    };
    for stmt in lets {
        let allowed: bool = matches!(
            &stmt.node,
            past::Stmt::Let { is_mut: false, ty, .. } if typeref_to_scalar(&ty.node).is_ok()
        );
        if !allowed {
            reject(tc, name, DecodeFnRejection::BodyStatementNotAllowed, stmt.span);
        }
        // Like a parameter, a `let` may not shadow a kernel parameter (scalar or buffer)
        // or a shared array: the body reads those by name.
        if let past::Stmt::Let { name: let_name, .. } = &stmt.node {
            if tc.find_param(&let_name.node).is_some() || tc.find_shared(&let_name.node).is_some() {
                reject(
                    tc,
                    name,
                    DecodeFnRejection::LetNameCollision { name: let_name.node.clone() },
                    let_name.span,
                );
            }
        }
    }
    if tc.errors.len() != errors_before {
        return;
    }
    let (Some(ret), Some(ret_expr_ast)) = (ret, ret_expr_ast) else {
        return;
    };

    // ── Body types: a fresh checker that sees the kernel's parameters and shared arrays
    //    but none of its `let` bindings, local arrays or decode functions. ─────────────
    let mut sub: TypeChecker<'_> = TypeChecker::new(tc.params);
    sub.shared_decls = tc.shared_decls.clone();
    sub.shared_name_map = tc.shared_name_map.clone();
    let mut params: [BindingId; DECODE_FN_PARAM_COUNT] = [BindingId(0); DECODE_FN_PARAM_COUNT];
    for (index, param) in decl.params.iter().enumerate() {
        match sub.register_binding(&param.node.name.node, ScalarTy::U32, false, param.node.name.span) {
            Some(bid) => params[index] = bid,
            None => {
                tc.errors.append(&mut sub.errors);
                return;
            }
        }
    }
    let hir_lets: Vec<HirStmt> = typecheck_block_stmts(&mut sub, lets);
    let ret_hir: Option<HirExpr> = check_expr(&mut sub, &ret_expr_ast.node, ret_expr_ast.span, Some(ret));
    if let Some(ref expr) = ret_hir {
        if expr.ty != ret && sub.errors.is_empty() {
            sub.errors.push(TypecheckError::DecodeFnInvalid {
                name: name.to_owned(),
                rejection: DecodeFnRejection::ReturnTypeMismatch {
                    expected: ret.display_name(),
                    got: expr.ty.display_name(),
                },
                span: ret_expr_ast.span,
            });
        }
    }

    // ── Purity: walk every expression of the body ────────────────────────────────────
    let mut shared_reads: Vec<u32> = Vec::new();
    {
        let mut walk = PurityWalk { tc_params: tc.params, shared_reads: &mut shared_reads, found: Vec::new() };
        for stmt in &hir_lets {
            if let HirStmt::Let { init, .. } = stmt {
                walk.expr(init);
            }
        }
        if let Some(ref expr) = ret_hir {
            walk.expr(expr);
        }
        for (rejection, span) in walk.found {
            sub.errors.push(TypecheckError::DecodeFnInvalid { name: name.to_owned(), rejection, span });
        }
    }
    shared_reads.sort_unstable();
    shared_reads.dedup();

    let sub_failed: bool = !sub.errors.is_empty();
    tc.errors.append(&mut sub.errors);
    tc.warns.append(&mut sub.warns);
    let Some(ret_expr) = ret_hir else {
        return;
    };
    if sub_failed {
        return;
    }
    let id: u32 = tc.coopmat2.decode_fns.len() as u32;
    tc.coopmat2.decode_fns.push(DecodeFn {
        id,
        name: name.to_owned(),
        ret,
        bindings: sub.bindings,
        params,
        stmts: hir_lets,
        ret_expr,
        shared_reads,
        span: stmt_span,
    });
}

/// Finds what a decode function body must not contain, and the shared arrays it reads.
struct PurityWalk<'a> {
    tc_params: &'a [crate::param::KernelParam],
    shared_reads: &'a mut Vec<u32>,
    found: Vec<(DecodeFnRejection, Span)>,
}

impl PurityWalk<'_> {
    fn expr(&mut self, e: &HirExpr) {
        match &e.kind {
            HirExprKind::IntLit { .. }
            | HirExprKind::FloatLit { .. }
            | HirExprKind::BoolLit(_)
            | HirExprKind::LocalRead(_) => {}
            HirExprKind::Unary { operand, .. } => self.expr(operand),
            HirExprKind::Binary { lhs, rhs, .. } | HirExprKind::ShortCircuit { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            HirExprKind::BitwiseBuiltin { args, .. } | HirExprKind::ExtInstBuiltin { args, .. } => {
                args.iter().for_each(|a| self.expr(a));
            }
            HirExprKind::ScalarCast { arg, .. } => self.expr(arg),
            HirExprKind::BufferRead { param_position, index, .. } => {
                let readonly: bool = self.tc_params.iter().any(|p| {
                    p.position == *param_position
                        && matches!(&p.ty, ParamTy::Buffer(bt) if bt.access == BufferAccess::ReadOnly)
                });
                if !readonly {
                    self.found.push((DecodeFnRejection::ReadsWritableBuffer, e.span));
                }
                self.expr(index);
            }
            HirExprKind::SharedRead { shared_id, index } => {
                self.shared_reads.push(*shared_id);
                self.expr(index);
            }
            HirExprKind::GidBuiltin { .. } | HirExprKind::LocalInvocationIdBuiltin { .. } => {
                self.found.push((DecodeFnRejection::ReadsInvocationIdentity, e.span));
            }
            HirExprKind::SubgroupBuiltin { args, .. } => {
                self.found.push((DecodeFnRejection::SubgroupBuiltin, e.span));
                args.iter().for_each(|a| self.expr(a));
            }
            HirExprKind::Q4_0Builtin { args, buf_param_index, .. } => {
                if buf_param_index.is_some() {
                    self.found.push((DecodeFnRejection::UnsupportedBufferBuiltin, e.span));
                }
                args.iter().for_each(|a| self.expr(a));
            }
            // Neither can be produced inside a decode function: a matrix value needs a
            // matrix-typed `let` (rejected above) and no local array is in scope. Reported
            // rather than assumed.
            HirExprKind::CoopMatBuiltin { .. } | HirExprKind::LocalArrayRead { .. } => {
                self.found.push((DecodeFnRejection::BodyStatementNotAllowed, e.span));
            }
        }
    }
}

fn load_reject(tc: &mut TypeChecker<'_>, op: CoopMatBuiltin, rejection: TensorLoadRejection, span: Span) {
    tc.errors.push(TypecheckError::CoopMatTensorLoadInvalid { name: op.source_name(), rejection, span });
}

/// Typecheck `coopmat_load_tensor`, `coopmat_load_tensor_t` and `coopmat_load_decode` as
/// the initialiser of a binding of type `matrix_key`.
pub(super) fn check_tensor_load(
    tc: &mut TypeChecker<'_>,
    op: CoopMatBuiltin,
    args: &[axc_lexer::Spanned<past::Expr>],
    span: Span,
    matrix_key: CoopMatKey,
) -> Option<HirExpr> {
    if args.len() != op.arity() {
        tc.errors.push(TypecheckError::CoopMatArity {
            name: op.source_name(),
            expected: op.arity(),
            found: args.len(),
            span,
        });
        return None;
    }

    // Argument 0: a buffer parameter.
    let (slot, buf_elem, buf_access): (u32, ScalarTy, BufferAccess) = {
        let found = match &args[0].node {
            past::Expr::Ident(name) => {
                let mut slot: u32 = 0;
                let mut found: Option<(u32, ScalarTy, BufferAccess)> = None;
                for p in tc.params {
                    if let ParamTy::Buffer(ref bt) = p.ty {
                        if &p.name == name {
                            found = Some((slot, bt.elem, bt.access));
                            break;
                        }
                        slot += 1;
                    }
                }
                found
            }
            _ => None,
        };
        match found {
            Some(f) => f,
            None => {
                load_reject(tc, op, TensorLoadRejection::SourceNotBufferParam, args[0].span);
                return None;
            }
        }
    };
    if buf_access == BufferAccess::WriteOnly {
        load_reject(tc, op, TensorLoadRejection::SourceNotReadable, args[0].span);
        return None;
    }

    // Argument 1 of coopmat_load_decode: the decode function.
    let (source, first_layout_arg): (CoopMatLoadSource, usize) = if op == CoopMatBuiltin::LoadDecode {
        let func = match &args[1].node {
            past::Expr::Ident(name) => tc.coopmat2.decode_fns.iter().find(|f| &f.name == name),
            _ => None,
        };
        let Some(func) = func else {
            load_reject(tc, op, TensorLoadRejection::NotADecodeFn, args[1].span);
            return None;
        };
        let (func_id, func_ret) = (func.id, func.ret);
        tc.decode_fns_referenced.insert(func_id);
        if func_ret != matrix_key.elem {
            load_reject(
                tc,
                op,
                TensorLoadRejection::DecodeReturnTypeMismatch {
                    matrix: matrix_key.elem.display_name(),
                    decode: func_ret.display_name(),
                },
                args[1].span,
            );
            return None;
        }
        // The shared arrays the function reads are checked against the kernel's writes
        // and barriers by `crate::coopmat2_flow`, over the whole body.
        (CoopMatLoadSource::BufferDecode { slot, decode_fn: func_id }, 2)
    } else {
        if buf_elem != matrix_key.elem {
            load_reject(
                tc,
                op,
                TensorLoadRejection::ElementTypeMismatch {
                    matrix: matrix_key.elem.display_name(),
                    buffer: buf_elem.display_name(),
                },
                args[0].span,
            );
            return None;
        }
        (CoopMatLoadSource::Buffer(slot), 1)
    };

    // The remaining arguments are u32 layout values.
    let mut hir_args: Vec<HirExpr> = Vec::with_capacity(args.len() - first_layout_arg);
    for (index, arg) in args.iter().enumerate().skip(first_layout_arg) {
        let errors_before: usize = tc.errors.len();
        let hir = check_expr(tc, &arg.node, arg.span, Some(ScalarTy::U32))?;
        if hir.ty != ScalarTy::U32 {
            if tc.errors.len() == errors_before {
                load_reject(
                    tc,
                    op,
                    TensorLoadRejection::ArgNotU32 { index, got: hir.ty.display_name() },
                    arg.span,
                );
            }
            return None;
        }
        hir_args.push(hir);
    }

    check_literal_layout(tc, op, &hir_args, matrix_key, span);

    tc.coopmat2.uses_tensor_addressing = true;
    if op == CoopMatBuiltin::LoadTensorT {
        tc.coopmat2.uses_tensor_view = true;
    }
    Some(HirExpr {
        kind: HirExprKind::CoopMatBuiltin {
            op,
            args: hir_args,
            result_ty: matrix_key,
            source: Some(source),
            operand_tys: vec![],
        },
        ty: ScalarTy::U32, // sentinel: the value is a cooperative matrix
        span,
    })
}

/// The value of a `u32` integer literal.
fn u32_literal(e: &HirExpr) -> Option<u32> {
    match &e.kind {
        HirExprKind::IntLit { value } if value.ty == ScalarTy::U32 => u32::try_from(value.bits).ok(),
        _ => None,
    }
}

/// Diagnose what the integer-literal layout arguments of a tensor / decode load already
/// show to be wrong. `layout` is `[dim0, dim1, off0, off1]` (`coopmat_load_tensor`,
/// `coopmat_load_tensor_t`) or `[dim0, dim1, block0, block1, off0, off1]`
/// (`coopmat_load_decode`).
///
/// - A block size that is the literal 0.
/// - A slice outside the stated layout: the tensor layout is created with
///   `TensorClampMode::Undefined`, under which the slice `[off, off + extent)` of each
///   dimension must lie inside `[0, dim)`. `extent` is the matrix's row count on
///   dimension 0 and its column count on dimension 1 (the other way round for
///   `coopmat_load_tensor_t`, whose view swaps the dimensions). Checked when `dim` is a
///   literal: `extent > dim` whatever the offset is, and `off + extent > dim` when the
///   offset is a literal too.
///
/// Anything that is not a literal (a `let` binding, a kernel parameter, `gid`-derived
/// arithmetic) is not looked at: staying inside the layout is then the kernel's obligation.
fn check_literal_layout(
    tc: &mut TypeChecker<'_>,
    op: CoopMatBuiltin,
    layout: &[HirExpr],
    matrix_key: CoopMatKey,
    span: Span,
) {
    let (dims, blocks, offs): (&[HirExpr], &[HirExpr], &[HirExpr]) = match (op, layout.len()) {
        (CoopMatBuiltin::LoadDecode, 6) => (&layout[0..2], &layout[2..4], &layout[4..6]),
        (CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT, 4) => (&layout[0..2], &[], &layout[2..4]),
        _ => return,
    };
    for (axis, block) in blocks.iter().enumerate() {
        if u32_literal(block) == Some(0) {
            load_reject(tc, op, TensorLoadRejection::BlockSizeZero { axis }, block.span);
        }
    }
    let extents: [u32; 2] = if op == CoopMatBuiltin::LoadTensorT {
        [matrix_key.n, matrix_key.m]
    } else {
        [matrix_key.m, matrix_key.n]
    };
    for (axis, ((dim_expr, off_expr), extent)) in dims.iter().zip(offs).zip(extents).enumerate() {
        let Some(dim) = u32_literal(dim_expr) else { continue };
        let offset: Option<u32> = u32_literal(off_expr);
        let outside: bool = match offset {
            Some(off) => u64::from(off) + u64::from(extent) > u64::from(dim),
            None => extent > dim,
        };
        if outside {
            let at: Span = if offset.is_some() { off_expr.span } else { span };
            load_reject(tc, op, TensorLoadRejection::SliceOutsideLayout { axis, offset, extent, dim }, at);
        }
    }
}

/// Reject every decode function no `coopmat_load_decode` names. Run at the end of the
/// kernel body. A function whose declaration was itself rejected is not recorded and is
/// not reported again.
pub(super) fn reject_unused_decode_fns(tc: &mut TypeChecker<'_>) {
    let unused: Vec<(String, Span)> = tc
        .coopmat2
        .decode_fns
        .iter()
        .filter(|f| !tc.decode_fns_referenced.contains(&f.id))
        .map(|f| (f.name.clone(), f.span))
        .collect();
    for (name, span) in unused {
        reject(tc, &name, DecodeFnRejection::Unused, span);
    }
}
