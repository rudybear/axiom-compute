//! HIR for the `VK_NV_cooperative_matrix2` language surface.
//!
//! - the scope tag of `matrix[T, M, N, use, scope]`;
//! - tensor-addressed loads: `coopmat_load_tensor`, `coopmat_load_tensor_t`;
//! - per-element decode functions (`@decode fn`) and `coopmat_load_decode`.
//!
//! The typechecking itself is in `typecheck/cm2.rs` (it needs the typechecker's state).

use axc_lexer::Span;
use axc_parser::ast::CoopMatScopeAst;

use crate::coopmat::CoopMatScopeHir;
use crate::expr::{Binding, BindingId, HirExpr, HirStmt};
use crate::ty::ScalarTy;

/// The scope tag of a `matrix[T, M, N, use, scope]` type reference.
pub fn scope_ast_to_hir(scope: CoopMatScopeAst) -> CoopMatScopeHir {
    match scope {
        CoopMatScopeAst::Subgroup => CoopMatScopeHir::Subgroup,
        CoopMatScopeAst::Workgroup => CoopMatScopeHir::Workgroup,
    }
}

/// Number of parameters of a decode function: `(block0, block1, in0, in1)`.
pub const DECODE_FN_PARAM_COUNT: usize = 4;

/// A typechecked `@decode fn`.
///
/// ```text
/// @decode fn name(block0: u32, block1: u32, in0: u32, in1: u32) -> T {
///     let ...;            // zero or more immutable scalar lets
///     return <expr>;      // exactly one, last
/// }
/// ```
///
/// Semantics: a pure function from a tensor coordinate to a matrix component.
/// `coopmat_load_decode` calls it once (or more: the implementation may repeat calls, in
/// any order, from any invocation of the matrix's scope) per matrix element with
/// `(block0, block1)` the element's block coordinate and `(in0, in1)` its coordinate
/// inside the block. To make "pure" hold by construction the body is straight-line (lets
/// and one return), may read only its parameters, its own lets, the kernel's scalar
/// parameters, `readonly_buffer` parameters and shared arrays, and may not use an
/// invocation-identity builtin (`gid`, `local_invocation_id`), a subgroup builtin, a
/// barrier or any cooperative-matrix builtin. The last three are SPIR-V's "tangled
/// instructions", which SPV_NV_cooperative_matrix2 forbids inside a `DecodeFunc`.
#[derive(Debug, Clone)]
pub struct DecodeFn {
    /// Index into `CoopMat2Body::decode_fns`.
    pub id: u32,
    pub name: String,
    /// Return type: the component type of the matrices this function can fill.
    pub ret: ScalarTy,
    /// The function's own binding table: the four `u32` parameters first, then its lets.
    pub bindings: Vec<Binding>,
    /// Binding ids of the four parameters, in declaration order.
    pub params: [BindingId; DECODE_FN_PARAM_COUNT],
    /// The `let` statements, in order.
    pub stmts: Vec<HirStmt>,
    /// The returned expression, of type `ret`.
    pub ret_expr: HirExpr,
    /// Shared arrays (`SharedId.0`) the body reads. A `coopmat_load_decode` through this
    /// function needs a `workgroup_barrier()` between it and every write of each, in
    /// either order (the rule is stated in `crate::coopmat2_flow`).
    pub shared_reads: Vec<u32>,
    pub span: Span,
}

/// What a kernel body uses of cooperative-matrix 2 beyond matrix scopes.
#[derive(Debug, Clone, Default)]
pub struct CoopMat2Body {
    /// Decode functions in declaration order.
    pub decode_fns: Vec<DecodeFn>,
    /// The body calls `coopmat_load_tensor`, `coopmat_load_tensor_t` or
    /// `coopmat_load_decode`.
    pub uses_tensor_addressing: bool,
    /// The body calls `coopmat_load_tensor_t` (the load goes through a tensor view).
    pub uses_tensor_view: bool,
}

/// Why a `@decode fn` declaration is rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeFnRejection {
    /// Declared inside an `if` / `for` / `while` body.
    NotAtKernelScope,
    /// The name is already a parameter, binding, shared array, local array, decode
    /// function or builtin.
    NameCollision,
    /// Not exactly four parameters.
    WrongParamCount { found: usize },
    /// Parameter `index` (0-based) is not `u32`.
    ParamNotU32 { index: usize },
    /// A parameter is named like a kernel parameter or a shared array.
    ParamNameCollision { name: String },
    /// The return type is not a cooperative-matrix component type.
    ReturnTypeUnsupported,
    /// A body statement other than an immutable scalar `let` or the final `return`.
    BodyStatementNotAllowed,
    /// The body does not end in `return <expr>;`.
    MissingReturnValue,
    /// The returned expression does not have the declared return type.
    ReturnTypeMismatch { expected: &'static str, got: &'static str },
    /// `gid(..)` / `local_invocation_id(..)`: the call may run on any invocation.
    ReadsInvocationIdentity,
    /// A subgroup builtin (a tangled instruction).
    SubgroupBuiltin,
    /// Reads a buffer the kernel may write (`buffer[T]` / `writeonly_buffer[T]`).
    ReadsWritableBuffer,
    /// A byte-pointer buffer builtin (`ptr_read_*`), not supported inside a decode function.
    UnsupportedBufferBuiltin,
    /// A `let` in the body is named like a kernel parameter (scalar or buffer) or a shared
    /// array, which it would shadow.
    LetNameCollision { name: String },
    /// No `coopmat_load_decode` in the kernel names the function. An unused decode function
    /// is rejected rather than silently dropped: emitting it would make the module declare
    /// capabilities (and SPIR-V 1.6) that nothing in it needs.
    Unused,
}

impl std::fmt::Display for DecodeFnRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeFnRejection::NotAtKernelScope => {
                write!(f, "a decode function must be declared at the top level of the kernel body")
            }
            DecodeFnRejection::NameCollision => write!(f, "the name is already in use"),
            DecodeFnRejection::WrongParamCount { found } => write!(
                f,
                "a decode function takes exactly four `u32` parameters \
                 (block0, block1, in0, in1); found {found}"
            ),
            DecodeFnRejection::ParamNotU32 { index } => {
                write!(f, "parameter {index} must have type `u32`")
            }
            DecodeFnRejection::ParamNameCollision { name } => {
                write!(f, "parameter `{name}` is named like a kernel parameter or shared array")
            }
            DecodeFnRejection::ReturnTypeUnsupported => {
                write!(f, "the return type must be a cooperative-matrix component type")
            }
            DecodeFnRejection::BodyStatementNotAllowed => write!(
                f,
                "the body may contain only immutable scalar `let` statements followed by one \
                 `return <expr>;`"
            ),
            DecodeFnRejection::MissingReturnValue => {
                write!(f, "the body must end in `return <expr>;`")
            }
            DecodeFnRejection::ReturnTypeMismatch { expected, got } => {
                write!(f, "the returned expression has type `{got}`, the function returns `{expected}`")
            }
            DecodeFnRejection::ReadsInvocationIdentity => write!(
                f,
                "`gid` / `local_invocation_id` are not allowed: a decode function may be called \
                 from any invocation"
            ),
            DecodeFnRejection::SubgroupBuiltin => {
                write!(f, "subgroup builtins are not allowed in a decode function")
            }
            DecodeFnRejection::ReadsWritableBuffer => {
                write!(f, "a decode function may read only `readonly_buffer` parameters")
            }
            DecodeFnRejection::UnsupportedBufferBuiltin => {
                write!(f, "byte-pointer buffer builtins are not supported in a decode function")
            }
            DecodeFnRejection::LetNameCollision { name } => {
                write!(f, "`let {name}` is named like a kernel parameter or shared array")
            }
            DecodeFnRejection::Unused => write!(
                f,
                "it is never used: a decode function must be named by at least one \
                 `coopmat_load_decode` in the kernel (remove it otherwise)"
            ),
        }
    }
}

/// Why a `coopmat_load_tensor` / `coopmat_load_tensor_t` / `coopmat_load_decode` call is
/// rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorLoadRejection {
    /// The first argument is not the name of a buffer parameter.
    SourceNotBufferParam,
    /// The buffer is `writeonly_buffer`.
    SourceNotReadable,
    /// `coopmat_load_tensor*`: the buffer's element type is not the matrix component type.
    ElementTypeMismatch { matrix: &'static str, buffer: &'static str },
    /// A layout argument (0-based index among the call's arguments) is not `u32`.
    ArgNotU32 { index: usize, got: &'static str },
    /// `coopmat_load_decode`: the second argument is not the name of a decode function.
    NotADecodeFn,
    /// `coopmat_load_decode`: the decode function returns another type than the matrix
    /// component type.
    DecodeReturnTypeMismatch { matrix: &'static str, decode: &'static str },
    /// `coopmat_load_decode`: the decode function reads a shared array that may have been
    /// written since the last `workgroup_barrier()` (see `crate::coopmat2_flow`).
    DecodeReadsSharedBeforeBarrier { shared: String },
    /// `coopmat_load_decode`: block size `axis` (0 or 1) is the literal 0.
    BlockSizeZero { axis: usize },
    /// The slice `[offset, offset + extent)` of tensor dimension `axis` lies outside the
    /// stated dimension `dim`. Raised only when `dim` is an integer literal and `offset`
    /// is an integer literal (or when `extent` alone already exceeds `dim`, in which case
    /// `offset` is `None`).
    SliceOutsideLayout { axis: usize, offset: Option<u32>, extent: u32, dim: u32 },
}

/// How a write to a shared array conflicts with a decode load that reads the array
/// (`TypecheckError::SharedWriteRacesDecodeLoad`). The rule is stated in
/// `crate::coopmat2_flow`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharedWriteDecodeRace {
    /// The write can follow the load with no `workgroup_barrier()` between them (in
    /// straight-line code, or around a loop's back edge).
    AfterDecodeLoad,
    /// The write is in one arm of an `if` and the load in another arm of the same `if`.
    InAnotherBranch,
}

impl std::fmt::Display for SharedWriteDecodeRace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            SharedWriteDecodeRace::AfterDecodeLoad => {
                "can be written after a `coopmat_load_decode` whose decode function reads it, \
                 with no `workgroup_barrier()` between the load and the write; another \
                 invocation may still be decoding"
            }
            SharedWriteDecodeRace::InAnotherBranch => {
                "is written in one branch of this `if` and read by the decode function of a \
                 `coopmat_load_decode` in another branch; invocations taking different \
                 branches would race"
            }
        })
    }
}

impl std::fmt::Display for TensorLoadRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorLoadRejection::SourceNotBufferParam => {
                write!(f, "the first argument must be the name of a buffer parameter")
            }
            TensorLoadRejection::SourceNotReadable => {
                write!(f, "the buffer is write-only")
            }
            TensorLoadRejection::ElementTypeMismatch { matrix, buffer } => write!(
                f,
                "the matrix component type is `{matrix}` but the buffer holds `{buffer}`"
            ),
            TensorLoadRejection::ArgNotU32 { index, got } => {
                write!(f, "argument {index} must be `u32`, got `{got}`")
            }
            TensorLoadRejection::NotADecodeFn => {
                write!(f, "the second argument must be the name of a `@decode fn` declared above")
            }
            TensorLoadRejection::DecodeReturnTypeMismatch { matrix, decode } => write!(
                f,
                "the matrix component type is `{matrix}` but the decode function returns `{decode}`"
            ),
            TensorLoadRejection::DecodeReadsSharedBeforeBarrier { shared } => write!(
                f,
                "the decode function reads shared array `{shared}`, which was written since the \
                 last `workgroup_barrier()`; every invocation's writes must be visible before the load"
            ),
            TensorLoadRejection::BlockSizeZero { axis } => {
                write!(f, "block size {axis} is 0; a block holds at least one element")
            }
            TensorLoadRejection::SliceOutsideLayout { axis, offset: Some(offset), extent, dim } => write!(
                f,
                "the slice of dimension {axis} starts at {offset} and is {extent} long, which \
                 lies outside the stated dimension of {dim}"
            ),
            TensorLoadRejection::SliceOutsideLayout { axis, offset: None, extent, dim } => write!(
                f,
                "the slice of dimension {axis} is {extent} long, more than the stated dimension of {dim}"
            ),
        }
    }
}
