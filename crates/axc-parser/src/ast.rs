//! Abstract Syntax Tree node types for AXIOM-Compute.
//!
//! Every node is wrapped in `Spanned<T>` so that diagnostic messages can
//! point at the exact source location. M1.1 adds scalar types, let/let-mut
//! bindings, assignments, and a full Pratt-parsed expression tree.
//! M1.3 adds structured control flow: if/else, for-range, while, break, continue.

use axc_lexer::{Spanned, IntSuffix, FloatSuffix};

/// Top-level module: a sequence of items.
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub items: Vec<Spanned<Item>>,
}

/// A top-level declaration.
///
/// M0 only supports kernels; other forms produce `ParseError::UnknownItem`.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Kernel(KernelDecl),
}

/// A `@kernel fn name() -> void { … }` declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelDecl {
    pub annotations: Vec<Spanned<Annotation>>,
    pub name: Spanned<String>,
    pub params: Vec<Spanned<Param>>,
    pub return_type: Spanned<TypeRef>,
    pub body: Spanned<Block>,
}

/// A single function parameter (`name: type`).
///
/// M0 rejects any params with `ParseError::UnsupportedInM1_1 { detail: "kernel parameters" }`.
/// The field is kept for forward-compatibility so the AST shape is stable into M1.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: Spanned<String>,
    pub ty: Spanned<TypeRef>,
}

/// Scalar element type for buffer parameters and cooperative-matrix elements.
///
/// M1.2: I32, U32, I64, U64, F32, F64 for buffer[T].
/// M2.1: adds I8, U8, F16 for cooperative-matrix element types.
///       F16 is also allowed as a buffer element (triggers StorageBuffer16BitAccess cap).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScalarTypeRef {
    I8,
    U8,
    I32,
    U32,
    I64,
    U64,
    /// IEEE-754 binary16 half-precision float.
    F16,
    /// Google bfloat16 (brain float). NOT a valid cooperative-matrix element
    /// type in M2.1; the parser accepts this token so the HIR can emit a
    /// precise `CoopMatrixElementTypeUnsupported` diagnostic (AT-609).
    Bf16,
    F32,
    F64,
}

/// The `use` tag in a `matrix[T, M, N, use]` type reference.
///
/// These are NOT lexer keywords — they are plain `Ident` tokens matched by the
/// parser when consuming the 4th positional argument of a `matrix` type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopMatUseAst {
    /// `a` → MatrixA (MatrixAKHR = 0 in SPIR-V).
    A,
    /// `b` → MatrixB (MatrixBKHR = 1 in SPIR-V).
    B,
    /// `accumulator` → MatrixAccumulator (MatrixAccumulatorKHR = 2 in SPIR-V).
    Accumulator,
}

/// The optional scope tag in a `matrix[T, M, N, use, scope]` type reference.
///
/// Plain `Ident` tokens, like the `use` tag. The four-argument form
/// `matrix[T, M, N, use]` is the subgroup-scope type it has always been.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatScopeAst {
    /// `subgroup` (or no fifth argument): SPIR-V `Scope` = `Subgroup`.
    Subgroup,
    /// `workgroup`: SPIR-V `Scope` = `Workgroup` (SPV_NV_cooperative_matrix2).
    Workgroup,
}

/// A type reference in source (return type of a kernel declaration, let binding type,
/// or kernel parameter type).
///
/// M0 only permitted `void`. M1.1 adds scalar types (§3.1 subset).
/// M1.2 adds buffer types with an element type.
/// M2.1 adds F16 scalar and `matrix[T, M, N, use]` cooperative-matrix type.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeRef {
    Void,
    Bool,
    I32,
    U32,
    I64,
    U64,
    /// M2.1: IEEE-754 binary16 float (half precision).
    F16,
    F32,
    F64,
    /// `buffer[elem]` — readable and writable SSBO.
    Buffer(ScalarTypeRef),
    /// `readonly_buffer[elem]` — read-only SSBO.
    ReadonlyBuffer(ScalarTypeRef),
    /// `writeonly_buffer[elem]` — write-only SSBO.
    WriteonlyBuffer(ScalarTypeRef),
    /// `matrix[T, M, N, use]` — cooperative-matrix type (M2.1+).
    ///
    /// `elem` is the element scalar type. `m` and `n` are positive integer literals
    /// (1..=65535). `use_` is `a`, `b`, or `accumulator`.
    CoopMatrix {
        elem: ScalarTypeRef,
        m: u32,
        n: u32,
        use_: CoopMatUseAst,
        /// `subgroup` unless the fifth argument says `workgroup`.
        scope: CoopMatScopeAst,
    },
    /// `shared[elem, N]` — workgroup-local array type (M3.2+).
    ///
    /// `elem` is a scalar element type (Bool not allowed).
    /// `N` is a compile-time unsuffixed positive integer literal (1..=65536).
    /// Only valid as the type in a `Stmt::SharedDecl`; rejected in parameter position.
    Shared {
        elem: ScalarTypeRef,
        /// Number of elements (validated N > 0, N <= MAX_SHARED_ELEMS at HIR lower time).
        len: u32,
    },
    /// `array[elem, N]` — per-invocation (thread-private) sized local array type (M3.20+).
    ///
    /// `elem` is a scalar element type (Bool not allowed).
    /// `N` is a compile-time unsuffixed positive integer literal (1..=MAX_LOCAL_ARRAY_ELEMS).
    /// Only valid as the type in a `Stmt::LocalArrayDecl`; rejected in parameter position.
    LocalArray {
        elem: ScalarTypeRef,
        /// Number of elements (validated N > 0, N <= MAX_LOCAL_ARRAY_ELEMS at HIR lower time).
        len: u32,
    },
}

/// The result of parsing a `shared[elem, N]` length position (M3.22).
///
/// `parse_shared_len` returns this so the two call sites (`shared[..]` in type
/// position, and the `shared name: shared[..];` declaration statement) can each
/// decide how to represent a hole. `array[elem, N]`'s length parser (local-array,
/// M3.20) has NO equivalent — `?N` there still hard-rejects at parse (deliberate
/// asymmetry, see the shared-only / local-array-deferred decision, M3.22 spec §3).
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedSharedLen {
    /// An unsuffixed positive integer literal, already range-checked.
    Lit(u32),
    /// `?name` — a hole reference site in length position.
    Hole(String),
}

/// An annotation on a kernel: `@name` or `@name(arg, …)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Annotation {
    /// The bare annotation name (e.g. `"kernel"` for `@kernel`).
    pub name: Spanned<String>,
    pub args: Vec<Spanned<AnnotationArg>>,
}

/// A single argument inside an annotation argument list.
///
/// `Call` is used for compound forms like `O(1)` inside `@complexity(O(1))`.
///
/// # M2.3 additions
///
/// `Hole` and `HoleRef` are the two strategy-hole AST nodes:
///
/// - `Hole { name, candidates }`: declared in `@strategy { k: ?[v1, v2, ...] }`.
///   The `name` field is set by the parser from the surrounding `Call` name when
///   lowering the curly-brace sugar `{ k: ?[...] }` → `(k(?[...]))`.
///
/// - `HoleRef(name)`: reference site `?ident` — appears wherever an integer literal
///   is accepted inside an annotation arg list (e.g. `@workgroup(?workgroup_x, 1, 1)`).
///   The enumerator resolves HoleRefs during source-text substitution; codegen rejects
///   any HIR module that still contains an unresolved HoleRef.
///
/// Grammar:
/// - After `?`: peek the next token.
///   - `[` → parse a `Hole` candidate list (declaration site).
///   - Ident → produce `HoleRef(ident_name)` (reference site via `OptHole` token).
///   - Anything else → `ParseError::QuestionMarkExpectsBracketOrIdent`.
#[derive(Debug, Clone, PartialEq)]
pub enum AnnotationArg {
    Int(i64),
    String(String),
    Bool(bool),
    Ident(String),
    Call { name: String, args: Vec<Spanned<AnnotationArg>> },
    /// `?[v1, v2, ...]` — strategy-hole declaration site inside `@strategy`.
    ///
    /// `name` is the hole's identifier (taken from the enclosing Call's name when
    /// the curly-brace sugar `{ k: ?[...] }` is lowered).
    /// `candidates` preserves user-source order (first element = ordinal-0 baseline).
    Hole { name: String, candidates: Vec<i64> },
    /// `?ident` — strategy-hole reference site.
    ///
    /// May appear anywhere an integer literal is accepted inside an annotation arg list.
    /// Must reference a hole declared in `@strategy { ident: ?[...] }` on the same kernel;
    /// the HIR validator rejects dangling references with `UndefinedStrategyHole`.
    HoleRef(String),
    /// `{ key: value, ... }` — a record of `RecordField`s, produced by
    /// `@optimization_log { ... }` block parsing (M3.19 / FG.3).
    ///
    /// # AST shape (the r2-pinned decision — see `parser.rs::parse_optimization_log_block`)
    ///
    /// `@optimization_log`'s `Annotation.args` is a flat `Vec<Spanned<AnnotationArg>>`
    /// where each element is EITHER:
    ///
    /// - `Record { fields }` — a **block-level scalar** (currently only `version`),
    ///   held DIRECTLY (not `Call`-wrapped); or
    /// - `Call { name: "entry", args: [Record { fields }] }` — one `entry { ... }`
    ///   declaration, `Call`-wrapped so downstream match arms stay uniform with
    ///   `@strategy`'s `Call`-wrapped hole declarations (mirrors AT-2900).
    ///
    /// `Record` is intentionally NOT reused as a general-purpose nested-value
    /// carrier: `RecordField.value` is the CLOSED `RecordValue` enum below, which
    /// has no `Record`/`Call`/`Hole` variant, so `entry { entry { ... } } ` and
    /// `k: { ... }` are structurally impossible to parse (§1.3a of the spec) —
    /// nesting stops at exactly one level (`Annotation.args` → `Record`/`Call`),
    /// never inside a `RecordValue`.
    Record { fields: Vec<Spanned<RecordField>> },
    /// CU2 fix round (design §8.4): a constant expression in a `@workgroup` argument,
    /// `term (('*' | '/') term)*` with at least one operator. Produced ONLY by `@workgroup`
    /// (through `Parser::parse_workgroup_arg`); a lone literal or a lone `?hole` stays
    /// [`AnnotationArg::Int`] / [`AnnotationArg::HoleRef`], so every source that does not use
    /// the feature parses to the identical AST. Every other annotation can never contain it.
    ConstExpr(Spanned<ConstExpr>),
}

/// `first (op term)*`, evaluated LEFT TO RIGHT by `axc_hir::fold_const_expr` (`8 / 4 * 2` is 4).
#[derive(Debug, Clone, PartialEq)]
pub struct ConstExpr {
    pub first: ConstTerm,
    pub rest: Vec<(ConstOp, ConstTerm)>,
}

/// The two operators of a constant expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstOp {
    Mul,
    Div,
}

/// One operand of a constant expression.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstTerm {
    /// An integer literal in any form the lexer accepts (hex included). A leading `-` makes the
    /// value negative (rejected by the folder as `Negative`).
    Int { value: i128, suffix: Option<axc_lexer::IntSuffix> },
    /// `?name`: a strategy-hole reference.
    Hole { name: String },
}

/// One `key: value` pair inside an `@optimization_log` block-level scalar or
/// `entry { ... }` (M3.19 / FG.3, §1.2/§1.3a).
#[derive(Debug, Clone, PartialEq)]
pub struct RecordField {
    pub key: Spanned<String>,
    pub value: Spanned<RecordValue>,
}

/// The CLOSED value grammar for `RecordField.value` (M3.19 §1.3a — the
/// "grammar-forever pin"). Exactly three scalar shapes; deliberately NOT
/// `Spanned<AnnotationArg>` (which would admit nested records, `Call`, and
/// `Hole`/`HoleRef` — see `AnnotationArg::Record`'s doc comment). This makes
/// `entry { entry { ... } } `, `k: f(3)`, and `k: ?x` structurally
/// unrepresentable, not merely rejected by a later validation pass.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordValue {
    Str(String),
    Int(i64),
    Ident(String),
}

/// The body of a function: a braced list of statements.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Spanned<Stmt>>,
}

/// The else-arm of an if statement.
///
/// `Block` is a plain else-block; `If` is an else-if (recursive nesting).
/// The `If` variant's inner `Stmt` is ALWAYS `Stmt::If`.
#[derive(Debug, Clone, PartialEq)]
pub enum ElseArm {
    /// `else { block }`
    Block(Spanned<Block>),
    /// `else if cond { block } ...` — stored as the nested `Stmt::If`, boxed to avoid
    /// infinite recursive sizing in the enum.
    If(Box<Spanned<Stmt>>),
}

/// `@decode fn name(p0: u32, p1: u32, p2: u32, p3: u32) -> T { let ...; return expr; }`
///
/// A per-element decode function for `coopmat_load_decode` (SPV_NV_cooperative_matrix2
/// `DecodeFunc`). Declared as a statement at the top level of a kernel body, so it can
/// read that kernel's buffer / scalar parameters and shared arrays. The parser accepts
/// any parameter list, return type and body; the typechecker enforces the restrictions.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeFnDecl {
    pub name: Spanned<String>,
    pub params: Vec<Spanned<Param>>,
    pub return_type: Spanned<TypeRef>,
    pub body: Spanned<Block>,
}

/// A statement inside a kernel body.
///
/// M1.1 adds Let and Assign. Return remains from M0.
/// M1.2 adds IndexAssign for buffer writes.
/// M1.3 adds If, For, While, Break, Continue for structured control flow.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// `return;` or `return expr;` (only void return is used in M1.1).
    Return(Option<Spanned<Expr>>),
    /// `let [mut] name: type = expr;`
    Let {
        is_mut: bool,
        name: Spanned<String>,
        ty: Spanned<TypeRef>,
        init: Spanned<Expr>,
    },
    /// `name = expr;` (assignment to existing scalar binding).
    Assign {
        target: Spanned<String>,
        value: Spanned<Expr>,
    },
    /// `name[index] = expr;` (write to a buffer parameter).
    IndexAssign {
        target: Spanned<String>,
        index: Spanned<Expr>,
        value: Spanned<Expr>,
    },
    /// `if cond { then } [else { else } | else if cond { ... }]`
    If {
        cond: Spanned<Expr>,
        then_block: Spanned<Block>,
        else_arm: Option<Box<ElseArm>>,
    },
    /// `for var in range(start, end [, step]) { body }`
    ///
    /// `range` is a special form recognized by the parser when immediately
    /// following the `in` keyword; it is NOT a general function call.
    For {
        var: Spanned<String>,
        start: Spanned<Expr>,
        end: Spanned<Expr>,
        /// `None` means no explicit step was written → HIR uses step=1.
        step: Option<Spanned<Expr>>,
        body: Spanned<Block>,
    },
    /// `while cond { body }`
    While {
        cond: Spanned<Expr>,
        body: Spanned<Block>,
    },
    /// `break;`
    Break,
    /// `continue;`
    Continue,
    /// `@decode fn name(...) -> T { ... }` — see [`DecodeFnDecl`].
    DecodeFn(DecodeFnDecl),
    /// A bare `IDENT(args);` call to a reserved subgroup builtin at statement position.
    ///
    /// Only `workgroup_barrier()` returns void and is the canonical use here.
    /// All other reserved builtin names at statement position are rejected at HIR
    /// typecheck with `NonVoidSubgroupCallAsStatement`. The parser does NOT check
    /// return type; that is HIR's responsibility.
    ///
    /// The inner `Expr` is always `Expr::Call { name, args }`.
    BuiltinCallStmt { call: Spanned<Expr> },
    /// `shared name: shared[elem, N];` — workgroup-shared array declaration (M3.2+).
    ///
    /// The leading `shared` keyword introduces the declaration.
    /// The type is `shared[elem, N]` where `elem` is a scalar type and `N` is a
    /// compile-time unsuffixed positive integer literal.
    ///
    /// Shared arrays are KERNEL-WIDE workgroup storage; they are NOT parameters
    /// (consumes no descriptor), and may NOT be used as return types or let-binding types.
    SharedDecl {
        /// Source-level name of the shared array.
        name: axc_lexer::Spanned<String>,
        /// Element type scalar reference.
        elem: ScalarTypeRef,
        /// Length (number of elements), as a spanned u32 for error messages.
        ///
        /// M3.22: when `len_hole.is_some()`, this holds the placeholder `1` —
        /// the real length is not known until the hole is resolved (either by
        /// textual substitution before parse, or by the enumerator's
        /// `resolve_single_variant`, see `axc_hir::shared::SharedDecl::len_hole`).
        len: axc_lexer::Spanned<u32>,
        /// M3.22: `?name` in length position (`shared[T, ?name]`) — additive,
        /// `None` for the common literal-length case. See `ParsedSharedLen`.
        len_hole: Option<axc_lexer::Spanned<String>>,
    },
    /// `array name: array[elem, N];` — per-invocation local array declaration (M3.20+).
    ///
    /// The leading `array` keyword introduces the declaration. The type is
    /// `array[elem, N]` where `elem` is a scalar type and `N` is a compile-time
    /// unsuffixed positive integer literal.
    ///
    /// Local arrays are per-invocation (Function-storage) — NOT parameters
    /// (consume no descriptor), and may NOT be used as return types or let-binding
    /// types. Only valid at the top level of a kernel body (nested decls are a HIR
    /// hard error — `HirError::LocalArrayDeclNotAtBlockScope`, see M3.20 spec §5.1).
    LocalArrayDecl {
        /// Source-level name of the local array.
        name: axc_lexer::Spanned<String>,
        /// Element type scalar reference.
        elem: ScalarTypeRef,
        /// Length (number of elements), as a spanned u32 for error messages.
        len: axc_lexer::Spanned<u32>,
    },
}

/// Binary arithmetic / comparison operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Neq,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

/// Unary operator (prefix).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Arithmetic negation (`-x`).
    Neg,
    /// Logical NOT (`not x`); operand must be bool.
    LogicalNot,
}

/// Short-circuit logical operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShortCircuitOp {
    /// `a and b` — false if LHS is false (RHS not evaluated).
    And,
    /// `a or b` — true if LHS is true (RHS not evaluated).
    Or,
}

/// An expression.
///
/// M1.1 adds a full expression tree. The `IntLit` shape changes from M0's
/// `IntLit(i128)` to `IntLit { value, suffix }` to carry suffix information.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    BoolLit(bool),
    /// Integer literal with optional type suffix.
    IntLit {
        value: i128,
        suffix: Option<IntSuffix>,
    },
    /// Float literal with optional type suffix.
    FloatLit {
        value: f64,
        suffix: Option<FloatSuffix>,
    },
    /// Identifier reference (variable read).
    Ident(String),
    /// Unary prefix operator.
    Unary {
        op: UnaryOp,
        operand: Box<Spanned<Expr>>,
    },
    /// Binary infix operator (arithmetic, comparison).
    Binary {
        op: BinOp,
        lhs: Box<Spanned<Expr>>,
        rhs: Box<Spanned<Expr>>,
    },
    /// Short-circuit logical operator (and / or).
    ShortCircuit {
        op: ShortCircuitOp,
        lhs: Box<Spanned<Expr>>,
        rhs: Box<Spanned<Expr>>,
    },
    /// Built-in function call: `band(a, b)`, `shl(a, n)`, etc.
    Call {
        name: Spanned<String>,
        args: Vec<Spanned<Expr>>,
    },
    /// Parenthesized expression: `(expr)`.
    Paren(Box<Spanned<Expr>>),
    /// Array index expression: `expr[expr]`.
    ///
    /// Used for buffer reads: `buf[i]`.
    Index {
        base: Box<Spanned<Expr>>,
        index: Box<Spanned<Expr>>,
    },
}
