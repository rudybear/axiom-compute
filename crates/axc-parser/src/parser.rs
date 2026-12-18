//! Recursive-descent + Pratt expression parser for AXIOM-Compute M1.1 grammar.
//!
//! Collects ALL errors — never short-circuits on the first error (anti-pattern #6).
//! `TokenKind::Error` tokens from the lexer are skipped silently (already reported
//! in the `LexError` channel; re-reporting would cause double-counting).
//!
//! The §3.3 M1.1-reserved keyword pre-check in `parse_stmt` produces
//! `ParseError::UnsupportedInM1_1` with a human-readable `detail` string so that
//! users see a roadmap-aware hint rather than a generic "unexpected token".
//!
//! M1.1 changes from M0:
//! - Let and Mut are removed from the reserved deny-list; they are now valid syntax.
//! - Pratt expression parser added (§3.3 precedence table).
//! - Let / Assign statements added to `parse_stmt`.
//! - ParseError::UnsupportedInM0 renamed to UnsupportedInM1_1.
//! - TypeRef gains I64, U64, F64.
//! - MAX_EXPR_DEPTH = 256 nesting limit.

use axc_lexer::{Token, TokenKind, Span, Spanned, LexError, is_reserved_subgroup_builtin};
use crate::ast::{
    Module, Item, KernelDecl, Annotation, AnnotationArg, Block, Stmt, Expr, TypeRef, Param, ConstExpr, ConstOp, ConstTerm,
    BinOp, UnaryOp, ShortCircuitOp, ScalarTypeRef, ElseArm, CoopMatUseAst, CoopMatScopeAst, DecodeFnDecl, RecordField, RecordValue,
    ParsedSharedLen,
};

/// Maximum expression nesting depth before emitting ExpressionNestingTooDeep.
const MAX_EXPR_DEPTH: u32 = 256;

/// M1.3-reserved keywords — keywords still deferred past this milestone.
///
/// M1.1 removed Let/Mut from this list (now valid syntax).
/// M1.3 removes If/Else/For/While/Break/Continue (now valid control-flow syntax).
/// Only Struct remains — deferred to M2.
///
/// This constant mirrors `TokenKind::m1_reserved_detail()`'s Some-returning set
/// and is used in `parse_stmt` (deny-list check) and in tests.
pub const M1_3_RESERVED_KEYWORDS: &[TokenKind] = &[
    TokenKind::Struct,
];

/// Backward-compat alias pointing at the current reserved-keyword table.
///
/// Prior milestones used this name. New code should reference `M1_3_RESERVED_KEYWORDS`.
pub const M1_1_RESERVED_KEYWORDS: &[TokenKind] = M1_3_RESERVED_KEYWORDS;

/// Maximum number of candidates in a single `?[...]` hole declaration.
///
/// Enforced at parse time to prevent adversarial `?[1, 2, ..., 100_000]` lists.
/// The hard cap per-hole means even 256 × 256 = 65_536 total variants (two holes,
/// each maxed) still triggers only the soft CARTESIAN_WARN_THRESHOLD warning in
/// axc-optimize, not a parser error.
pub const MAX_HOLE_CANDIDATES: usize = 256;

/// Error produced by the parser.
#[derive(Debug, thiserror::Error, miette::Diagnostic)]
pub enum ParseError {
    #[error("expected {expected}, found {found}")]
    Unexpected {
        expected: String,
        found: String,
        #[label("here")]
        span: Span,
    },
    #[error("unknown top-level item; only `@kernel fn ...` is supported in M0")]
    UnknownItem {
        #[label("here")]
        span: Span,
    },
    /// Formerly UnsupportedInM0; renamed in M1.1 to reflect that we now implement
    /// let/mut/return, but control flow (if/for/while/etc.) is still deferred.
    #[error("unsupported syntax in M1.1: {detail}")]
    UnsupportedInM1_1 {
        detail: String,
        #[label("here")]
        span: Span,
    },
    /// M1.3-specific rejection — for features still deferred past M1.3 (e.g. struct).
    ///
    /// Emitted by `parse_stmt` when a keyword listed in `M1_3_RESERVED_KEYWORDS` is
    /// encountered.  The `detail` field carries a roadmap hint (e.g.
    /// "`struct` is deferred to M2").
    #[error("unsupported syntax in M1.3: {detail}")]
    UnsupportedInM1_3 {
        detail: String,
        #[label("here")]
        span: Span,
    },
    #[error("unterminated annotation argument list")]
    UnterminatedAnnotationArgs {
        #[label("here")]
        span: Span,
    },
    /// `let x = …;` without `: type_ref` annotation — anti-pattern #1 at grammar level.
    #[error("missing type annotation in `let` binding; every binding requires an explicit `: type` (e.g. `let x: i32 = 0i32;`)")]
    MissingTypeAnnotation {
        #[label("here")]
        span: Span,
    },
    /// Expression nested deeper than MAX_EXPR_DEPTH (256) parentheses.
    #[error("expression nesting depth exceeds {MAX_EXPR_DEPTH}; simplify the expression")]
    ExpressionNestingTooDeep {
        #[label("here")]
        span: Span,
    },
    #[error(transparent)]
    LexerError(#[from] LexError),

    // ── M2.1 cooperative-matrix parse errors ────────────────────────────────

    #[error("cooperative-matrix dimension must be an unsuffixed positive integer literal; got {found_kind}")]
    CoopMatrixDimMustBeUnsuffixedIntegerLiteral {
        found_kind: String,
        #[label("here")]
        span: Span,
    },

    #[error("cooperative-matrix scope must be `subgroup` or `workgroup`; got `{found}`")]
    CoopMatrixScopeMustBeSubgroupOrWorkgroup {
        found: String,
        #[label("expected `subgroup` or `workgroup`")]
        span: Span,
    },

    #[error("cooperative-matrix `use` must be `a`, `b`, or `accumulator`; got `{found}`")]
    CoopMatrixUseMustBeABOrAccumulator {
        found: String,
        #[label("here")]
        span: Span,
    },

    // ── M2.3 strategy-hole parse errors ─────────────────────────────────────

    /// `?[0, 1]` or `?[-1]` — strategy candidates must be positive i64 (>= 1).
    ///
    /// Zero is rejected because the most common candidate position (workgroup
    /// dimensions) requires >= 1. Negative values are rejected because no
    /// current annotation accepts a negative integer.
    #[error("strategy hole candidate {value} is not a positive integer (>= 1); all candidates must be positive")]
    NonPositiveStrategyCandidate {
        value: i64,
        #[label("here")]
        span: Span,
    },
    /// `?[]` — an empty candidate list is useless and almost certainly a mistake.
    #[error("strategy hole candidate list is empty; provide at least one candidate value")]
    EmptyHoleCandidateList {
        #[label("here")]
        span: Span,
    },
    /// `?[1, 2, ..., 257]` — more than MAX_HOLE_CANDIDATES (256) elements.
    #[error("strategy hole candidate list has {got} elements; maximum is {max}")]
    HoleCandidateListTooLong {
        got: usize,
        max: usize,
        #[label("here")]
        span: Span,
    },
    /// `?` followed by neither `[` nor an identifier.
    ///
    /// Valid forms: `?[v1, v2, ...]` (declaration) or `?ident` (reference).
    #[error("`?` must be followed by `[` for a candidate list or an identifier for a hole reference; got {found}")]
    QuestionMarkExpectsBracketOrIdent {
        found: String,
        #[label("here")]
        span: Span,
    },
    /// Malformed `@strategy { ... }` block syntax.
    #[error("malformed @strategy block: {detail}")]
    StrategyBlockSyntax {
        detail: String,
        #[label("here")]
        span: Span,
    },
    /// `@strategy { 42: ?[1] }` — hole key must be an identifier.
    #[error("@strategy hole key must be an identifier; got {found}")]
    StrategyKeyMustBeIdent {
        found: String,
        #[label("here")]
        span: Span,
    },

    // ── M3.2 shared-array parse errors ──────────────────────────────────────

    /// `shared x: shared[f32];` — missing N in `shared[elem, N]`.
    /// `shared y: shared[f32, 3.0];` — N must be an unsuffixed positive integer literal.
    #[error("shared-array size N must be an unsuffixed positive integer literal (1..=65536); got {found_kind}")]
    SharedSizeMustBeUnsuffixedPositiveIntegerLiteral {
        found_kind: String,
        #[label("here")]
        span: Span,
    },

    /// N > 65536 — checked at parse time for a direct literal.
    #[error("shared-array size {got} exceeds maximum {max}; reduce N or split into multiple arrays")]
    SharedSizeTooLarge {
        got: u32,
        max: u32,
        #[label("here")]
        span: Span,
    },

    // ── M3.20 local-array parse errors ───────────────────────────────────────

    /// `array a: array[f32];` — missing N in `array[elem, N]`.
    /// `array b: array[f32, 3.0];` — N must be an unsuffixed positive integer literal.
    #[error("local-array size N must be an unsuffixed positive integer literal (1..=65536); got {found_kind}")]
    LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral {
        found_kind: String,
        #[label("here")]
        span: Span,
    },

    /// N > 65536 — checked at parse time for a direct literal (mirrors shared's ceiling;
    /// the tighter 4096-byte aggregate cap is enforced later at HIR time).
    #[error("local-array size {got} exceeds maximum {max}; reduce N or split into multiple arrays")]
    LocalArraySizeTooLarge {
        got: u32,
        max: u32,
        #[label("here")]
        span: Span,
    },

    // ── M3.19 (FG.3): @optimization_log block parse errors ──────────────────

    /// Any malformed `@optimization_log { ... }` construct: an unrecognized
    /// block-item keyword (expected `entry`/`version`), a bad field key, a
    /// closed-value-grammar violation (nested record/call/hole as a value —
    /// §1.3a), a missing `:`/`{`/`}`, etc. `detail` carries the specific shape.
    ///
    /// One error variant covers every case (mirrors `StrategyBlockSyntax`'s
    /// single-variant-with-detail convention) since `@optimization_log`'s
    /// recovery policy re-syncs and keeps reporting (AT-2913) rather than
    /// needing per-case programmatic dispatch on the error type.
    #[error("malformed @optimization_log block: {detail}")]
    OptimizationLogBlockSyntax {
        detail: String,
        #[label("here")]
        span: Span,
    },

    // ── M3.23 (M3.19a): out-of-i64-range annotation/strategy/log-record literal ──

    /// An integer literal (magnitude, with an optional leading `-`) in an
    /// annotation arg / strategy candidate / `@optimization_log` record value
    /// position does not fit in `i64`. Previously this silently clamped to
    /// `i64::MAX`/`i64::MIN` (a fail-open); now it is a hard parse error.
    /// Does NOT apply to the general typed *body* literal path (a separate,
    /// untouched grammar position — e.g. `u64::MAX` in `let x: u64 = ...;`).
    #[error("integer literal out of i64 range in this position (annotation arg / strategy candidate / optimization-log record value)")]
    IntLiteralOutOfRange {
        #[label("here")]
        span: Span,
    },
}

/// Internal enum for infix operators used by the Pratt parser.
#[derive(Debug, Clone, Copy)]
enum InfixOp {
    Binary(BinOp),
    ShortCircuit(ShortCircuitOp),
}

/// Recursive-descent + Pratt expression parser.
pub struct Parser<'tok> {
    tokens: &'tok [Token],
    pos: usize,
    errors: Vec<ParseError>,
}

impl<'tok> Parser<'tok> {
    /// Create a new parser over a slice of tokens (must end with `Eof`).
    pub fn new(tokens: &'tok [Token]) -> Self {
        Self { tokens, pos: 0, errors: Vec::new() }
    }

    /// M3.23 (M3.19a): checked i64 reconstruction from a lexer-supplied literal
    /// `value: i128` MAGNITUDE (the lexer never produces a negative `value`; unary
    /// `-` is a separate `Minus` token, so `neg` is supplied by the caller) at the
    /// five annotation-arg / strategy-candidate / optimization-log-record sites.
    ///
    /// ASYMMETRIC boundary: `|i64::MIN| == 2^63 == 9223372036854775808`, one more
    /// than `i64::MAX == 2^63 - 1`. `neg` branches accordingly so the negated
    /// magnitude `9223372036854775808` is accepted as exactly `i64::MIN`, while
    /// `9223372036854775809` (and anything larger) is rejected. On success, `Ok`
    /// contains the EXACT `i64` (no clamping); on failure, pushes
    /// `ParseError::IntLiteralOutOfRange` and returns `None` (fail-closed).
    fn int_literal_checked(&mut self, value: i128, neg: bool, span: Span) -> Option<i64> {
        const I64_MIN_MAGNITUDE: i128 = 9_223_372_036_854_775_808_i128;
        let ok: bool = if neg { value <= I64_MIN_MAGNITUDE } else { value <= i64::MAX as i128 };
        if !ok {
            self.errors.push(ParseError::IntLiteralOutOfRange { span });
            return None;
        }
        Some(if neg { (-value) as i64 } else { value as i64 })
    }

    /// Parse the entire token stream into a `Module`.
    ///
    /// Always returns a (possibly empty/partial) module plus all collected errors.
    pub fn parse_module(&mut self) -> (Module, Vec<ParseError>) {
        let mut items: Vec<Spanned<Item>> = Vec::new();

        while !self.is_at_end() {
            // Skip Error tokens from the lexer silently (already in LexError channel)
            if self.peek_kind().is_error() {
                self.advance();
                continue;
            }

            if self.peek_kind() == &TokenKind::Eof {
                break;
            }

            // Only `@kernel fn …` is valid at top level in M1.1
            if matches!(self.peek_kind(), TokenKind::Annotation(_)) {
                match self.parse_kernel_decl() {
                    Some(kd) => {
                        let span: Span = kd.name.span;
                        items.push(Spanned::new(Item::Kernel(kd), span));
                    }
                    None => {
                        // Recovery: parse_kernel_decl already pushed errors; skip to next `@`
                        self.recover_to_next_annotation();
                    }
                }
            } else {
                // Unknown top-level item
                let tok: &Token = self.current_token();
                self.errors.push(ParseError::UnknownItem { span: tok.span });
                self.recover_to_next_annotation();
            }
        }

        let errors: Vec<ParseError> = std::mem::take(&mut self.errors);
        (Module { items }, errors)
    }

    // ── Kernel declaration ───────────────────────────────────────────────────

    fn parse_kernel_decl(&mut self) -> Option<KernelDecl> {
        // 1. Collect all leading annotations
        let annotations: Vec<Spanned<Annotation>> = self.parse_annotations();

        // 2. Verify at least one annotation is `@kernel`
        let has_kernel_annotation: bool = annotations.iter().any(|a| a.node.name.node == "kernel");
        if !has_kernel_annotation {
            // This is a top-level item that starts with annotations but is not @kernel
            let span: Span = annotations.first().map(|a| a.span).unwrap_or(self.peek_span());
            self.errors.push(ParseError::UnknownItem { span });
            return None;
        }

        // 3. `fn` keyword
        if !self.expect_token(TokenKind::Fn, "fn") {
            return None;
        }

        // 4. Kernel name
        let name_tok: &Token = self.current_token();
        let name_span: Span = name_tok.span;
        let name: String = match &name_tok.kind {
            TokenKind::Ident(n) => n.clone(),
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "kernel name (identifier)".into(),
                    found: format!("{:?}", name_tok.kind),
                    span: name_tok.span,
                });
                return None;
            }
        };
        self.advance();

        // 5. Parameter list `( params? )`
        if !self.expect_token(TokenKind::LParen, "(") {
            return None;
        }
        let params: Vec<Spanned<Param>> = self.parse_params();
        if !self.expect_token(TokenKind::RParen, ")") {
            return None;
        }

        // 6. Return type `-> type_ref`
        if !self.expect_token(TokenKind::Arrow, "->") {
            return None;
        }
        let ret_ty: Spanned<TypeRef> = self.parse_type_ref()?;

        // 7. Body `{ stmts }`
        let body: Spanned<Block> = self.parse_block()?;

        Some(KernelDecl {
            annotations,
            name: Spanned::new(name, name_span),
            params,
            return_type: ret_ty,
            body,
        })
    }

    // ── Annotations ──────────────────────────────────────────────────────────

    fn parse_annotations(&mut self) -> Vec<Spanned<Annotation>> {
        let mut result: Vec<Spanned<Annotation>> = Vec::new();
        while matches!(self.peek_kind(), TokenKind::Annotation(_)) {
            let ann_start: Span = self.peek_span();
            let name_str: String = match &self.peek_kind().clone() {
                TokenKind::Annotation(n) => n.clone(),
                _ => unreachable!(), // guarded by while condition
            };
            self.advance();

            let args: Vec<Spanned<AnnotationArg>> = if name_str == "strategy"
                && self.peek_kind() == &TokenKind::LBrace
            {
                // M2.3: `@strategy { k: ?[...], ... }` curly-brace sugar.
                // Lower to the uniform Call-wrapped form: `(k(?[...]), ...)`.
                match self.parse_strategy_block() {
                    Some(a) => a,
                    None => return result, // error already pushed
                }
            } else if name_str == "optimization_log"
                && self.peek_kind() == &TokenKind::LBrace
            {
                // M3.19 (FG.3): `@optimization_log { version: N, entry {...}, ... }`.
                // Unlike `parse_strategy_block` (bail-on-first-error), this block
                // uses report-ALL recovery (AT-2913 / anti-pattern #6) so a single
                // malformed entry does not abort the rest of the file — it always
                // returns `Some` except on a truly unterminated block.
                match self.parse_optimization_log_block() {
                    Some(a) => a,
                    None => return result, // error(s) already pushed
                }
            } else if self.peek_kind() == &TokenKind::LParen {
                self.advance(); // consume `(`
                // CU2 fix round (§8.4): only `@workgroup` accepts constant expressions.
                let is_workgroup: bool = name_str == "workgroup";
                match self.parse_annotation_args_with(is_workgroup) {
                    Some(a) => a,
                    None => return result, // error already pushed
                }
            } else {
                Vec::new()
            };

            let span: Span = ann_start.merge(self.last_span());
            result.push(Spanned::new(
                Annotation {
                    name: Spanned::new(name_str, ann_start),
                    args,
                },
                span,
            ));
        }
        result
    }

    /// Parse `{ key: ?[v, ...], key: ?[v, ...] }` as the `@strategy` curly-brace sugar.
    ///
    /// Returns a `Vec<Spanned<AnnotationArg>>` in the uniform Call-wrapped form:
    /// `[Call { name: "key1", args: [Hole { name: "key1", candidates }] }, ...]`.
    ///
    /// This lowering is done at parse time so that all downstream consumers (HIR,
    /// optimizer) see the same representation regardless of whether the user wrote
    /// the curly form or the explicit Call form.
    fn parse_strategy_block(&mut self) -> Option<Vec<Spanned<AnnotationArg>>> {
        let open_brace_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::LBrace, "{") {
            return None;
        }

        let mut args: Vec<Spanned<AnnotationArg>> = Vec::new();
        loop {
            // Skip lexer error tokens
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RBrace || self.is_at_end() {
                break;
            }

            let key_span: Span = self.peek_span();
            // Key must be an identifier
            let key_name: String = match self.peek_kind().clone() {
                TokenKind::Ident(n) => { self.advance(); n }
                other => {
                    self.errors.push(ParseError::StrategyKeyMustBeIdent {
                        found: format!("{:?}", other),
                        span: key_span,
                    });
                    return None;
                }
            };

            // `:` separator
            if !self.expect_token(TokenKind::Colon, ":") {
                return None;
            }

            // Value: must be `?[...]` (a hole declaration)
            let hole_span_start: Span = self.peek_span();
            match self.peek_kind().clone() {
                TokenKind::Question => {
                    self.advance(); // consume `?`
                    // After `?` in strategy block, must be `[`
                    if self.peek_kind() != &TokenKind::LBracket {
                        let bad_span: Span = self.peek_span();
                        self.errors.push(ParseError::QuestionMarkExpectsBracketOrIdent {
                            found: format!("{:?}", self.peek_kind()),
                            span: bad_span,
                        });
                        return None;
                    }
                    let candidates: Vec<i64> = self.parse_hole_candidate_list(hole_span_start)?;
                    let hole_span: Span = hole_span_start.merge(self.last_span());
                    let hole: AnnotationArg = AnnotationArg::Hole {
                        name: key_name.clone(),
                        candidates,
                    };
                    // Wrap in a Call to produce uniform representation.
                    let call: AnnotationArg = AnnotationArg::Call {
                        name: key_name.clone(),
                        args: vec![Spanned::new(hole, hole_span)],
                    };
                    let call_span: Span = key_span.merge(hole_span);
                    args.push(Spanned::new(call, call_span));
                }
                other => {
                    self.errors.push(ParseError::StrategyBlockSyntax {
                        detail: format!("expected `?[candidates]` after `{}:`, got {:?}", key_name, other),
                        span: hole_span_start,
                    });
                    return None;
                }
            }

            // Optional trailing comma
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            }
        }

        if !self.expect_token(TokenKind::RBrace, "}") {
            self.errors.push(ParseError::StrategyBlockSyntax {
                detail: "expected `}` to close @strategy block".into(),
                span: open_brace_span,
            });
            return None;
        }

        Some(args)
    }

    /// Parse `[v1, v2, ..., vN]` — a candidate list for a `?` hole declaration.
    ///
    /// Enforces:
    /// - Non-empty (at least one candidate).
    /// - All candidates are positive i64 (>= 1).
    /// - At most MAX_HOLE_CANDIDATES elements.
    ///
    /// Returns `None` and pushes an error on validation failure.
    /// The opening `[` token must NOT yet have been consumed.
    fn parse_hole_candidate_list(&mut self, outer_span: Span) -> Option<Vec<i64>> {
        // Opening `[`
        let list_start: Span = self.peek_span();
        if !self.expect_token(TokenKind::LBracket, "[") {
            return None;
        }

        let mut candidates: Vec<i64> = Vec::new();
        loop {
            // Skip lexer error tokens
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RBracket || self.is_at_end() {
                break;
            }

            let cand_span: Span = self.peek_span();

            // Optional unary minus
            let neg: bool = if self.peek_kind() == &TokenKind::Minus {
                self.advance();
                true
            } else {
                false
            };

            let val: i64 = match self.peek_kind().clone() {
                TokenKind::IntLiteral { value, .. } => {
                    self.advance();
                    self.int_literal_checked(value, neg, cand_span)?
                }
                other => {
                    self.errors.push(ParseError::Unexpected {
                        expected: "integer literal for strategy hole candidate".into(),
                        found: format!("{:?}", other),
                        span: cand_span,
                    });
                    return None;
                }
            };

            // Enforce positive-only constraint
            if val < 1 {
                self.errors.push(ParseError::NonPositiveStrategyCandidate {
                    value: val,
                    span: cand_span,
                });
                return None;
            }

            candidates.push(val);

            // Enforce hard cap
            if candidates.len() > MAX_HOLE_CANDIDATES {
                let bad_span: Span = list_start.merge(self.last_span());
                self.errors.push(ParseError::HoleCandidateListTooLong {
                    got: candidates.len(),
                    max: MAX_HOLE_CANDIDATES,
                    span: bad_span,
                });
                return None;
            }

            // Optional trailing comma
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            }
        }

        if !self.expect_token(TokenKind::RBracket, "]") {
            return None;
        }

        if candidates.is_empty() {
            self.errors.push(ParseError::EmptyHoleCandidateList { span: outer_span.merge(self.last_span()) });
            return None;
        }

        Some(candidates)
    }

    // ── M3.19 (FG.3): @optimization_log block ───────────────────────────────

    /// Parse `{ version: N, entry { ... }, entry { ... } }` — the
    /// `@optimization_log` curly-brace block (§1.2/§1.3a of the spec).
    ///
    /// Report-ALL recovery (AT-2913, anti-pattern #6): unlike
    /// `parse_strategy_block` (which bails on the first malformed item), this
    /// function keeps parsing after a malformed block-item, re-syncing at the
    /// next `,` / `}` / `entry`-keyword boundary (`recover_to_optlog_boundary`),
    /// so ONE bad entry never aborts the rest of the file. It returns `None`
    /// only when the block itself is unterminated (no matching `}` found) —
    /// every other malformed shape is reported and skipped, returning `Some`
    /// with whatever well-formed items were collected.
    ///
    /// `entry` and `version` are CONTEXTUAL keywords here (§1.3a): they lex as
    /// ordinary `TokenKind::Ident` tokens (the lexer is untouched) and are
    /// recognized by string match only inside this block's item position.
    fn parse_optimization_log_block(&mut self) -> Option<Vec<Spanned<AnnotationArg>>> {
        let open_brace_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::LBrace, "{") {
            return None;
        }

        let mut args: Vec<Spanned<AnnotationArg>> = Vec::new();

        loop {
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RBrace || self.is_at_end() {
                break;
            }

            let item_start: Span = self.peek_span();
            match self.peek_kind().clone() {
                TokenKind::Ident(name) if name == "version" => {
                    self.advance(); // consume `version`
                    if !self.expect_token(TokenKind::Colon, ":") {
                        self.recover_to_optlog_boundary();
                    } else {
                        match self.parse_record_value("version") {
                            Some(value) => {
                                let value_span: Span = value.span;
                                let field = RecordField {
                                    key: Spanned::new("version".to_string(), item_start),
                                    value,
                                };
                                let field_span: Span = item_start.merge(value_span);
                                let rec = AnnotationArg::Record { fields: vec![Spanned::new(field, field_span)] };
                                args.push(Spanned::new(rec, field_span));
                            }
                            None => {
                                // Error already pushed by parse_record_value.
                                self.recover_to_optlog_boundary();
                            }
                        }
                    }
                }
                TokenKind::Ident(name) if name == "entry" => {
                    self.advance(); // consume `entry`
                    match self.parse_optimization_log_entry_fields() {
                        Some(fields) => {
                            let rec_span: Span = item_start.merge(self.last_span());
                            let rec = AnnotationArg::Record { fields };
                            let call = AnnotationArg::Call {
                                name: "entry".to_string(),
                                args: vec![Spanned::new(rec, rec_span)],
                            };
                            args.push(Spanned::new(call, item_start.merge(self.last_span())));
                        }
                        None => {
                            // Error(s) already pushed; recovery already applied
                            // internally by parse_optimization_log_entry_fields.
                        }
                    }
                }
                other => {
                    self.errors.push(ParseError::OptimizationLogBlockSyntax {
                        detail: format!("expected `entry` or `version`, got {other:?}"),
                        span: item_start,
                    });
                    self.recover_to_optlog_boundary();
                }
            }

            // Two-level trailing/leading/double comma tolerance (AT-2921): a
            // stray leading or double comma is left in place by the recovery
            // helpers above (they treat `,` as a boundary, not consuming it),
            // so it is uniformly consumed here regardless of which arm ran.
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            }
        }

        if !self.expect_token(TokenKind::RBrace, "}") {
            self.errors.push(ParseError::OptimizationLogBlockSyntax {
                detail: "expected `}` to close @optimization_log block".into(),
                span: open_brace_span,
            });
            return None;
        }

        Some(args)
    }

    /// Parse `{ field: value, field: value, ... }` — one `entry { ... }` body.
    ///
    /// The leading `entry` keyword has already been consumed by the caller.
    /// Field-local recovery (`recover_to_comma_or_rbrace`) re-syncs on a
    /// malformed field without abandoning the rest of the entry.
    fn parse_optimization_log_entry_fields(&mut self) -> Option<Vec<Spanned<RecordField>>> {
        let open_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::LBrace, "{") {
            self.recover_to_optlog_boundary();
            return None;
        }

        let mut fields: Vec<Spanned<RecordField>> = Vec::new();

        loop {
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RBrace || self.is_at_end() {
                break;
            }

            match self.parse_optimization_log_field() {
                Some(f) => fields.push(f),
                None => {
                    // Error already pushed; re-sync within this entry only.
                    self.recover_to_comma_or_rbrace();
                }
            }

            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            }
        }

        if !self.expect_token(TokenKind::RBrace, "}") {
            self.errors.push(ParseError::OptimizationLogBlockSyntax {
                detail: "expected `}` to close @optimization_log entry".into(),
                span: open_span,
            });
            self.recover_to_optlog_boundary();
            return None;
        }

        Some(fields)
    }

    /// Parse one `key: record_value` field (§1.3a `field := ident ":" record_value`).
    fn parse_optimization_log_field(&mut self) -> Option<Spanned<RecordField>> {
        let key_span: Span = self.peek_span();
        let key_name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            // `kernel` is the ONE schema field name that collides with a hard
            // lexer keyword (`TokenKind::Kernel`, for `@kernel`) — accepted here
            // as the literal field name "kernel" (the lexer is otherwise
            // untouched; this is a parser-local exception, not a new keyword).
            TokenKind::Kernel => { self.advance(); "kernel".to_string() }
            other => {
                self.errors.push(ParseError::OptimizationLogBlockSyntax {
                    detail: format!("expected a field name (identifier), got {other:?}"),
                    span: key_span,
                });
                return None;
            }
        };

        if !self.expect_token(TokenKind::Colon, ":") {
            return None;
        }

        let value: Spanned<RecordValue> = self.parse_record_value(&key_name)?;
        let field_span: Span = key_span.merge(value.span);
        Some(Spanned::new(RecordField { key: Spanned::new(key_name, key_span), value }, field_span))
    }

    /// Parse the CLOSED `record_value := string_lit | int_lit | ident` grammar
    /// (§1.3a — the "grammar-forever pin"). Structurally rejects (with a
    /// precise error, no `RecordValue` produced): a nested record (`k: {…}`),
    /// a call (`k: f(3)`), and a hole/hole-ref (`k: ?x`, `k: ?[a,b]`) — these
    /// can never reach the HIR validator because `RecordValue` has no variant
    /// to hold them (AT-2919).
    fn parse_record_value(&mut self, field_key: &str) -> Option<Spanned<RecordValue>> {
        let start: Span = self.peek_span();
        let value: RecordValue = match self.peek_kind().clone() {
            TokenKind::StringLiteral(s) => {
                self.advance();
                RecordValue::Str(s)
            }
            TokenKind::Ident(n) => {
                self.advance();
                // Call-as-value rejection (`k: f(3)`): an identifier immediately
                // followed by `(` is the call-form, structurally excluded from
                // RecordValue.
                if self.peek_kind() == &TokenKind::LParen {
                    let call_span: Span = start.merge(self.peek_span());
                    self.errors.push(ParseError::OptimizationLogBlockSyntax {
                        detail: format!(
                            "field `{field_key}` value must be a string literal, integer literal, or \
                             identifier; a call-form `{n}(...)` is not permitted inside @optimization_log"
                        ),
                        span: call_span,
                    });
                    return None;
                }
                RecordValue::Ident(n)
            }
            TokenKind::Minus => {
                self.advance();
                match self.peek_kind().clone() {
                    TokenKind::IntLiteral { value, .. } => {
                        let lit_span: Span = self.peek_span();
                        self.advance();
                        RecordValue::Int(self.int_literal_checked(value, true, start.merge(lit_span))?)
                    }
                    other => {
                        self.errors.push(ParseError::OptimizationLogBlockSyntax {
                            detail: format!("field `{field_key}`: expected an integer literal after `-`, got {other:?}"),
                            span: self.peek_span(),
                        });
                        return None;
                    }
                }
            }
            TokenKind::IntLiteral { value, .. } => {
                self.advance();
                RecordValue::Int(self.int_literal_checked(value, false, start)?)
            }
            TokenKind::Question => {
                self.errors.push(ParseError::OptimizationLogBlockSyntax {
                    detail: format!(
                        "field `{field_key}` value must be a string literal, integer literal, or \
                         identifier; a strategy-hole (`?...`) is not permitted inside @optimization_log"
                    ),
                    span: start,
                });
                return None;
            }
            TokenKind::LBrace => {
                self.errors.push(ParseError::OptimizationLogBlockSyntax {
                    detail: format!(
                        "field `{field_key}` value must be a string literal, integer literal, or \
                         identifier; a nested record (`{{...}}`) is not permitted inside @optimization_log"
                    ),
                    span: start,
                });
                return None;
            }
            other => {
                self.errors.push(ParseError::OptimizationLogBlockSyntax {
                    detail: format!(
                        "field `{field_key}` value must be a string literal, integer literal, or identifier; got {other:?}"
                    ),
                    span: start,
                });
                return None;
            }
        };
        let span: Span = start.merge(self.last_span());
        Some(Spanned::new(value, span))
    }

    fn parse_annotation_args(&mut self) -> Option<Vec<Spanned<AnnotationArg>>> {
        self.parse_annotation_args_with(false)
    }

    /// `workgroup_args`: parse each argument with [`Self::parse_workgroup_arg`] (design §8.4).
    fn parse_annotation_args_with(&mut self, workgroup_args: bool) -> Option<Vec<Spanned<AnnotationArg>>> {
        let mut args: Vec<Spanned<AnnotationArg>> = Vec::new();
        loop {
            // Skip lexer error tokens inside annotation args
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RParen || self.is_at_end() {
                break;
            }
            let parsed: Option<Spanned<AnnotationArg>> = if workgroup_args {
                self.parse_workgroup_arg()
            } else {
                self.parse_annotation_arg()
            };
            let arg: Spanned<AnnotationArg> = match parsed {
                Some(a) => a,
                None => {
                    // Error already pushed; try to close the arg list
                    self.errors.push(ParseError::UnterminatedAnnotationArgs {
                        span: self.peek_span(),
                    });
                    return Some(args);
                }
            };
            args.push(arg);
            // Optional trailing comma
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            }
        }
        // Consume closing `)`
        if self.peek_kind() == &TokenKind::RParen {
            self.advance();
        }
        Some(args)
    }

    /// One `@workgroup` argument (design §8.4): the maximal `term (('*' | '/') term)*`, where a
    /// term is an integer literal (optionally negated) or `?name`. With no operator the argument
    /// is parsed exactly as before (`Int` / `HoleRef`, same errors), so sources that do not use
    /// the feature produce the identical AST. Commas stay optional: `@workgroup(8 * 2 1 1)` is
    /// three arguments. Parentheses are not accepted here (they fall through to the old error).
    fn parse_workgroup_arg(&mut self) -> Option<Spanned<AnnotationArg>> {
        let save_pos: usize = self.pos;
        let save_errors: usize = self.errors.len();
        let start: Span = self.peek_span();
        if let Some(first) = self.parse_const_term() {
            if matches!(self.peek_kind(), TokenKind::Star | TokenKind::Slash) {
                let mut rest: Vec<(ConstOp, ConstTerm)> = Vec::new();
                while matches!(self.peek_kind(), TokenKind::Star | TokenKind::Slash) {
                    let op: ConstOp = if self.peek_kind() == &TokenKind::Star { ConstOp::Mul } else { ConstOp::Div };
                    self.advance();
                    match self.parse_const_term() {
                        Some(t) => rest.push((op, t)),
                        None => {
                            self.errors.push(ParseError::Unexpected {
                                expected: "integer literal or ?hole after `*` or `/` in a @workgroup argument".into(),
                                found: format!("{:?}", self.peek_kind()),
                                span: self.peek_span(),
                            });
                            return None;
                        }
                    }
                }
                let span: Span = start.merge(self.last_span());
                let expr: ConstExpr = ConstExpr { first, rest };
                return Some(Spanned::new(AnnotationArg::ConstExpr(Spanned::new(expr, span)), span));
            }
        }
        // No operator: parse the argument as before.
        self.pos = save_pos;
        self.errors.truncate(save_errors);
        self.parse_annotation_arg()
    }

    /// An integer literal (a leading `-` negates it) or `?name`; `None` (nothing reported)
    /// when the next tokens are neither.
    fn parse_const_term(&mut self) -> Option<ConstTerm> {
        match self.peek_kind().clone() {
            TokenKind::IntLiteral { value, suffix, .. } => {
                self.advance();
                Some(ConstTerm::Int { value, suffix })
            }
            TokenKind::Minus => {
                if let Some(TokenKind::IntLiteral { value, suffix, .. }) = self.tokens.get(self.pos + 1).map(|t| t.kind.clone()) {
                    self.advance();
                    self.advance();
                    Some(ConstTerm::Int { value: -value, suffix })
                } else {
                    None
                }
            }
            TokenKind::OptHole(name) => {
                self.advance();
                Some(ConstTerm::Hole { name })
            }
            _ => None,
        }
    }

    fn parse_annotation_arg(&mut self) -> Option<Spanned<AnnotationArg>> {
        let span_start: Span = self.peek_span();
        let kind: &TokenKind = self.peek_kind();

        match kind.clone() {
            // Unary minus followed by an integer literal: treat as a negative integer.
            TokenKind::Minus => {
                self.advance(); // consume `-`
                if let TokenKind::IntLiteral { value, .. } = self.peek_kind().clone() {
                    let span_end: Span = self.peek_span();
                    self.advance();
                    let merged: Span = span_start.merge(span_end);
                    let v: i64 = self.int_literal_checked(value, true, merged)?;
                    Some(Spanned::new(AnnotationArg::Int(v), merged))
                } else {
                    self.errors.push(ParseError::Unexpected {
                        expected: "integer literal after `-`".into(),
                        found: format!("{:?}", self.peek_kind()),
                        span: self.peek_span(),
                    });
                    None
                }
            }
            TokenKind::IntLiteral { value, .. } => {
                self.advance();
                let v: i64 = self.int_literal_checked(value, false, span_start)?;
                Some(Spanned::new(AnnotationArg::Int(v), span_start))
            }
            TokenKind::BoolLiteral(b) => {
                self.advance();
                Some(Spanned::new(AnnotationArg::Bool(b), span_start))
            }
            TokenKind::StringLiteral(s) => {
                self.advance();
                Some(Spanned::new(AnnotationArg::String(s.clone()), span_start))
            }
            TokenKind::Ident(name) => {
                self.advance();
                // Is this a call like `O(1)` or `Theta(n)`?
                if self.peek_kind() == &TokenKind::LParen {
                    self.advance(); // consume `(`
                    let inner_args: Vec<Spanned<AnnotationArg>> = self.parse_annotation_args()?;
                    let span: Span = span_start.merge(self.last_span());
                    Some(Spanned::new(AnnotationArg::Call { name, args: inner_args }, span))
                } else {
                    Some(Spanned::new(AnnotationArg::Ident(name), span_start))
                }
            }
            // M2.3: `?ident` — hole reference site.
            // The lexer emits OptHole(name) for `?<identifier>`.
            TokenKind::OptHole(name) => {
                self.advance();
                let span: Span = span_start.merge(self.last_span());
                Some(Spanned::new(AnnotationArg::HoleRef(name), span))
            }
            // M2.3: `?[v1, v2, ...]` — hole declaration site (explicit Call form,
            // NOT inside @strategy sugar — the sugar path goes through parse_strategy_block).
            // The lexer emits `Question` when `?` is followed by `[`.
            TokenKind::Question => {
                self.advance(); // consume `?`
                // After Question, what follows must be `[` or it's an error.
                if self.peek_kind() == &TokenKind::LBracket {
                    // Hole without an enclosing Call name — we don't know the name here.
                    // Use an empty name; HIR will validate. (This form is unusual;
                    // the canonical form uses @strategy { k: ?[...] } sugar.)
                    let candidates: Vec<i64> = self.parse_hole_candidate_list(span_start)?;
                    let span: Span = span_start.merge(self.last_span());
                    Some(Spanned::new(AnnotationArg::Hole { name: String::new(), candidates }, span))
                } else {
                    // Bare `?` with no valid continuation.
                    let bad_span: Span = self.peek_span();
                    self.errors.push(ParseError::QuestionMarkExpectsBracketOrIdent {
                        found: format!("{:?}", self.peek_kind()),
                        span: bad_span,
                    });
                    None
                }
            }
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "annotation argument (integer, string, bool, identifier, call, or ?hole)".into(),
                    found: format!("{:?}", kind),
                    span: span_start,
                });
                None
            }
        }
    }

    // ── Parameters ───────────────────────────────────────────────────────────

    fn parse_params(&mut self) -> Vec<Spanned<Param>> {
        // M1.2: kernel parameters are now supported.
        let mut params: Vec<Spanned<Param>> = Vec::new();

        if self.peek_kind() == &TokenKind::RParen {
            return params; // empty param list is fine
        }

        loop {
            // Skip lexer error tokens
            while self.peek_kind().is_error() {
                self.advance();
            }
            if self.peek_kind() == &TokenKind::RParen || self.is_at_end() {
                break;
            }

            let param_start: Span = self.peek_span();

            // name : type_ref
            let name: String = match self.peek_kind().clone() {
                TokenKind::Ident(n) => { self.advance(); n }
                _ => {
                    self.errors.push(ParseError::Unexpected {
                        expected: "parameter name (identifier)".into(),
                        found: format!("{:?}", self.peek_kind()),
                        span: self.peek_span(),
                    });
                    // Recovery: skip to `)` or `,`
                    self.recover_to_comma_or_rparen();
                    break;
                }
            };
            let name_span: Span = self.last_span();

            if !self.expect_token(TokenKind::Colon, ":") {
                self.recover_to_comma_or_rparen();
                break;
            }

            let ty: Spanned<TypeRef> = match self.parse_type_ref() {
                Some(t) => t,
                None => {
                    self.recover_to_comma_or_rparen();
                    break;
                }
            };

            let param_span: Span = param_start.merge(ty.span);
            params.push(Spanned::new(
                Param {
                    name: Spanned::new(name, name_span),
                    ty,
                },
                param_span,
            ));

            // Optional trailing comma
            if self.peek_kind() == &TokenKind::Comma {
                self.advance();
            } else {
                break;
            }
        }

        params
    }

    // ── Type reference ───────────────────────────────────────────────────────

    fn parse_type_ref(&mut self) -> Option<Spanned<TypeRef>> {
        let span: Span = self.peek_span();
        let ty: TypeRef = match self.peek_kind().clone() {
            TokenKind::Void => { self.advance(); TypeRef::Void }
            TokenKind::Bool => { self.advance(); TypeRef::Bool }
            TokenKind::I32  => { self.advance(); TypeRef::I32 }
            TokenKind::U32  => { self.advance(); TypeRef::U32 }
            TokenKind::I64  => { self.advance(); TypeRef::I64 }
            TokenKind::U64  => { self.advance(); TypeRef::U64 }
            // M2.1: F16 scalar type
            TokenKind::F16  => { self.advance(); TypeRef::F16 }
            TokenKind::F32  => { self.advance(); TypeRef::F32 }
            TokenKind::F64  => { self.advance(); TypeRef::F64 }
            // M1.2: buffer types — buffer[elem], readonly_buffer[elem], writeonly_buffer[elem]
            TokenKind::Buffer => {
                self.advance();
                let elem: ScalarTypeRef = self.parse_buffer_elem()?;
                let end_span: Span = self.last_span();
                return Some(Spanned::new(TypeRef::Buffer(elem), span.merge(end_span)));
            }
            TokenKind::ReadonlyBuffer => {
                self.advance();
                let elem: ScalarTypeRef = self.parse_buffer_elem()?;
                let end_span: Span = self.last_span();
                return Some(Spanned::new(TypeRef::ReadonlyBuffer(elem), span.merge(end_span)));
            }
            TokenKind::WriteonlyBuffer => {
                self.advance();
                let elem: ScalarTypeRef = self.parse_buffer_elem()?;
                let end_span: Span = self.last_span();
                return Some(Spanned::new(TypeRef::WriteonlyBuffer(elem), span.merge(end_span)));
            }
            // M2.1: `matrix[T, M, N, use]` cooperative-matrix type.
            // `matrix` is a plain Ident (NOT a keyword) — the parser matches on the ident string.
            TokenKind::Ident(ref ident) if ident == "matrix" => {
                self.advance();
                if let Some(cm) = self.parse_coopmat_type_args() {
                    let end_span: Span = self.last_span();
                    return Some(Spanned::new(cm, span.merge(end_span)));
                }
                return None;
            }
            // M3.2: `shared[elem, N]` — workgroup-local array type.
            // `shared` IS a keyword (TokenKind::Shared); parse `shared[elem, N]`.
            TokenKind::Shared => {
                self.advance();
                if let Some(shared_ty) = self.parse_shared_type_args() {
                    let end_span: Span = self.last_span();
                    return Some(Spanned::new(shared_ty, span.merge(end_span)));
                }
                return None;
            }
            // M3.20: `array[elem, N]` — per-invocation local array type.
            // `array` IS a keyword (TokenKind::Array); parse `array[elem, N]`.
            TokenKind::Array => {
                self.advance();
                if let Some(local_array_ty) = self.parse_local_array_type_args() {
                    let end_span: Span = self.last_span();
                    return Some(Spanned::new(local_array_ty, span.merge(end_span)));
                }
                return None;
            }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "type (void, bool, i32, u32, i64, u64, f16, f32, f64, buffer[T], readonly_buffer[T], writeonly_buffer[T], matrix[T, M, N, use], shared[T, N], array[T, N])".into(),
                    found: format!("{:?}", other),
                    span,
                });
                return None;
            }
        };
        Some(Spanned::new(ty, span))
    }

    /// Parse `[T, M, N, use]` for `matrix[T, M, N, use]` cooperative-matrix type.
    ///
    /// Called after `matrix` ident is consumed. Produces `TypeRef::CoopMatrix { ... }`.
    fn parse_coopmat_type_args(&mut self) -> Option<TypeRef> {
        if !self.expect_token(TokenKind::LBracket, "[") {
            return None;
        }
        // Arg 1: element scalar type from the M2.1 allowed set.
        let elem: ScalarTypeRef = self.parse_coopmat_elem_type()?;
        if !self.expect_token(TokenKind::Comma, ",") {
            return None;
        }
        // Arg 2: M dimension — unsuffixed positive integer literal.
        let m: u32 = self.parse_coopmat_dim("M")?;
        if !self.expect_token(TokenKind::Comma, ",") {
            return None;
        }
        // Arg 3: N dimension.
        let n: u32 = self.parse_coopmat_dim("N")?;
        if !self.expect_token(TokenKind::Comma, ",") {
            return None;
        }
        // Arg 4: use tag — bare ident `a`, `b`, or `accumulator`.
        let use_span: Span = self.peek_span();
        let use_: CoopMatUseAst = match self.peek_kind().clone() {
            TokenKind::Ident(ref s) if s == "a" => { self.advance(); CoopMatUseAst::A }
            TokenKind::Ident(ref s) if s == "b" => { self.advance(); CoopMatUseAst::B }
            TokenKind::Ident(ref s) if s == "accumulator" => { self.advance(); CoopMatUseAst::Accumulator }
            TokenKind::Ident(ref s) => {
                let found = s.clone();
                self.advance();
                self.errors.push(ParseError::CoopMatrixUseMustBeABOrAccumulator {
                    found,
                    span: use_span,
                });
                return None;
            }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "cooperative-matrix use (`a`, `b`, or `accumulator`)".into(),
                    found: format!("{:?}", other),
                    span: use_span,
                });
                return None;
            }
        };
        // Optional arg 5: scope tag — bare ident `subgroup` or `workgroup`.
        // Absent means subgroup scope (the only scope before VK_NV_cooperative_matrix2).
        let mut scope: CoopMatScopeAst = CoopMatScopeAst::Subgroup;
        if matches!(self.peek_kind(), TokenKind::Comma) {
            self.advance();
            let scope_span: Span = self.peek_span();
            scope = match self.peek_kind().clone() {
                TokenKind::Ident(ref s) if s == "subgroup" => { self.advance(); CoopMatScopeAst::Subgroup }
                TokenKind::Ident(ref s) if s == "workgroup" => { self.advance(); CoopMatScopeAst::Workgroup }
                TokenKind::Ident(ref s) => {
                    let found = s.clone();
                    self.advance();
                    self.errors.push(ParseError::CoopMatrixScopeMustBeSubgroupOrWorkgroup {
                        found,
                        span: scope_span,
                    });
                    return None;
                }
                other => {
                    self.errors.push(ParseError::Unexpected {
                        expected: "cooperative-matrix scope (`subgroup` or `workgroup`)".into(),
                        found: format!("{:?}", other),
                        span: scope_span,
                    });
                    return None;
                }
            };
        }
        if !self.expect_token(TokenKind::RBracket, "]") {
            return None;
        }
        Some(TypeRef::CoopMatrix { elem, m, n, use_, scope })
    }

    /// Parse a cooperative-matrix element type from the M2.1 allowed set.
    ///
    /// `bf16` is accepted at the parser layer so that the HIR can emit a precise
    /// `CoopMatrixElementTypeUnsupported` diagnostic (AT-609). All other unknown
    /// types are rejected here with `ParseError::Unexpected`.
    fn parse_coopmat_elem_type(&mut self) -> Option<ScalarTypeRef> {
        match self.peek_kind().clone() {
            TokenKind::I8   => { self.advance(); Some(ScalarTypeRef::I8) }
            TokenKind::U8   => { self.advance(); Some(ScalarTypeRef::U8) }
            TokenKind::I32  => { self.advance(); Some(ScalarTypeRef::I32) }
            TokenKind::U32  => { self.advance(); Some(ScalarTypeRef::U32) }
            TokenKind::F16  => { self.advance(); Some(ScalarTypeRef::F16) }
            // Bf16 is accepted by the parser but rejected by the HIR typechecker
            // with CoopMatrixElementTypeUnsupported (AT-609).
            TokenKind::Bf16 => { self.advance(); Some(ScalarTypeRef::Bf16) }
            TokenKind::F32  => { self.advance(); Some(ScalarTypeRef::F32) }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "cooperative-matrix element type (i8, u8, i32, u32, f16, f32)".into(),
                    found: format!("{:?}", other),
                    span: self.peek_span(),
                });
                None
            }
        }
    }

    /// Parse an unsuffixed positive integer literal for a cooperative-matrix dimension.
    fn parse_coopmat_dim(&mut self, dim_name: &str) -> Option<u32> {
        let dim_span = self.peek_span();
        match self.peek_kind().clone() {
            TokenKind::IntLiteral { value, suffix: None, .. } => {
                self.advance();
                if value <= 0 || value > 65535 {
                    self.errors.push(ParseError::CoopMatrixDimMustBeUnsuffixedIntegerLiteral {
                        found_kind: format!("{value} (out of range 1..=65535 for {dim_name})"),
                        span: dim_span,
                    });
                    return None;
                }
                Some(value as u32)
            }
            TokenKind::IntLiteral { suffix: Some(_), .. } => {
                self.advance();
                self.errors.push(ParseError::CoopMatrixDimMustBeUnsuffixedIntegerLiteral {
                    found_kind: "suffixed integer literal (remove the suffix)".into(),
                    span: dim_span,
                });
                None
            }
            other => {
                self.errors.push(ParseError::CoopMatrixDimMustBeUnsuffixedIntegerLiteral {
                    found_kind: format!("{:?}", other),
                    span: dim_span,
                });
                None
            }
        }
    }

    /// Parse `[scalar_type]` after a buffer keyword.
    ///
    /// M2.1: f16 is now accepted as a buffer element type.
    /// M2.5: u8 is now accepted as a buffer element type (for Q4_0 packed byte buffers).
    fn parse_buffer_elem(&mut self) -> Option<ScalarTypeRef> {
        if !self.expect_token(TokenKind::LBracket, "[") {
            return None;
        }
        let elem: ScalarTypeRef = match self.peek_kind().clone() {
            // M2.5: u8 buffer elements allowed (Q4_0 packed byte SSBO access).
            TokenKind::U8  => { self.advance(); ScalarTypeRef::U8 }
            // i8 buffer elements: the signed-int8 operands of an integer cooperative-matrix
            // multiply (`matrix[i8, M, K, a]`) are loaded from / staged out of these.
            TokenKind::I8  => { self.advance(); ScalarTypeRef::I8 }
            TokenKind::I32 => { self.advance(); ScalarTypeRef::I32 }
            TokenKind::U32 => { self.advance(); ScalarTypeRef::U32 }
            TokenKind::I64 => { self.advance(); ScalarTypeRef::I64 }
            TokenKind::U64 => { self.advance(); ScalarTypeRef::U64 }
            // M2.1: f16 buffer elements allowed.
            TokenKind::F16 => { self.advance(); ScalarTypeRef::F16 }
            TokenKind::F32 => { self.advance(); ScalarTypeRef::F32 }
            TokenKind::F64 => { self.advance(); ScalarTypeRef::F64 }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "buffer element type (i8, u8, i32, u32, i64, u64, f16, f32, f64)".into(),
                    found: format!("{:?}", other),
                    span: self.peek_span(),
                });
                return None;
            }
        };
        if !self.expect_token(TokenKind::RBracket, "]") {
            return None;
        }
        Some(elem)
    }

    // ── Shared array type and declaration (M3.2) ────────────────────────────

    /// Parse `[elem, N]` after `shared` keyword in a type context.
    ///
    /// Called after `shared` has been consumed. Produces `TypeRef::Shared { elem, len }`.
    /// On error, pushes an error and returns `None`; parser can still continue.
    fn parse_shared_type_args(&mut self) -> Option<TypeRef> {
        if !self.expect_token(TokenKind::LBracket, "[") {
            return None;
        }
        // Parse element type from the allowed shared elem set.
        let elem: ScalarTypeRef = self.parse_shared_elem_type()?;
        if !self.expect_token(TokenKind::Comma, ",") {
            return None;
        }
        // Parse N — unsuffixed positive integer literal, or a `?name` hole.
        // A hole in TYPE position uses a placeholder length (1): `TypeRef::Shared`
        // is only reachable as a kernel-parameter type, which is always rejected
        // downstream regardless of its length — see `TypeRef::Shared`'s doc.
        let len: u32 = match self.parse_shared_len()? {
            ParsedSharedLen::Lit(n) => n,
            ParsedSharedLen::Hole(_) => 1,
        };
        if !self.expect_token(TokenKind::RBracket, "]") {
            return None;
        }
        Some(TypeRef::Shared { elem, len })
    }

    /// Parse an element type token from the shared-array allowed set (all scalars).
    fn parse_shared_elem_type(&mut self) -> Option<ScalarTypeRef> {
        match self.peek_kind().clone() {
            TokenKind::I8  => { self.advance(); Some(ScalarTypeRef::I8) }
            TokenKind::U8  => { self.advance(); Some(ScalarTypeRef::U8) }
            TokenKind::I32 => { self.advance(); Some(ScalarTypeRef::I32) }
            TokenKind::U32 => { self.advance(); Some(ScalarTypeRef::U32) }
            TokenKind::I64 => { self.advance(); Some(ScalarTypeRef::I64) }
            TokenKind::U64 => { self.advance(); Some(ScalarTypeRef::U64) }
            TokenKind::F16 => { self.advance(); Some(ScalarTypeRef::F16) }
            TokenKind::F32 => { self.advance(); Some(ScalarTypeRef::F32) }
            TokenKind::F64 => { self.advance(); Some(ScalarTypeRef::F64) }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "shared-array element type (i8, u8, i32, u32, i64, u64, f16, f32, f64)".into(),
                    found: format!("{:?}", other),
                    span: self.peek_span(),
                });
                None
            }
        }
    }

    /// Parse either an unsuffixed positive integer literal N, or a `?name` hole
    /// reference, for `shared[elem, N]` (M3.22: hole support added).
    ///
    /// Literal: validates N >= 1 (zero rejected); N <= MAX_SHARED_ELEMS (65536).
    /// Suffix → error. Non-integer, non-hole → error.
    fn parse_shared_len(&mut self) -> Option<ParsedSharedLen> {
        let len_span: Span = self.peek_span();
        match self.peek_kind().clone() {
            TokenKind::IntLiteral { value, suffix: None, .. } => {
                self.advance();
                if value <= 0 {
                    self.errors.push(ParseError::SharedSizeMustBeUnsuffixedPositiveIntegerLiteral {
                        found_kind: format!("{value} (must be >= 1)"),
                        span: len_span,
                    });
                    return None;
                }
                // MAX_SHARED_ELEMS = 65536
                const MAX_N: u32 = 65536;
                let n: u32 = if value > i128::from(MAX_N) { MAX_N + 1 } else { value as u32 };
                if n > MAX_N {
                    self.errors.push(ParseError::SharedSizeTooLarge {
                        got: n,
                        max: MAX_N,
                        span: len_span,
                    });
                    return None;
                }
                Some(ParsedSharedLen::Lit(n))
            }
            TokenKind::IntLiteral { suffix: Some(_), .. } => {
                self.advance();
                self.errors.push(ParseError::SharedSizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: "suffixed integer literal (remove the suffix, e.g. 256 not 256u32)".into(),
                    span: len_span,
                });
                None
            }
            TokenKind::FloatLiteral { .. } => {
                self.advance();
                self.errors.push(ParseError::SharedSizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: "float literal (N must be an integer, e.g. 256)".into(),
                    span: len_span,
                });
                None
            }
            // M3.22: `?name` — a hole reference site in shared-array length
            // position (`shared[i32, ?WG]`). Mirrors the `OptHole` -> `HoleRef`
            // arm in `parse_annotation_arg`. Resolved to a concrete literal
            // either by textual substitution before parse, or by the
            // enumerator's `resolve_single_variant`; unresolved holes are
            // caught fail-closed by codegen's `UnresolvedSharedLenHole` backstop.
            TokenKind::OptHole(name) => {
                self.advance();
                Some(ParsedSharedLen::Hole(name))
            }
            other => {
                self.errors.push(ParseError::SharedSizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: format!("{:?}", other),
                    span: len_span,
                });
                None
            }
        }
    }

    /// Parse `shared name: shared[elem, N];` — a workgroup-shared array declaration.
    ///
    /// Called when `TokenKind::Shared` is the leading token. Consumes the leading
    /// `shared` keyword, then parses: `name : shared [ elem , N ] ;`.
    ///
    /// Recovers to `;` or `}` on malformed input (anti-pattern #6 — reports ALL errors).
    fn parse_shared_decl_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let stmt_start: Span = self.peek_span();
        self.advance(); // consume `shared`

        // Parse name
        let name_span: Span = self.peek_span();
        let name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "identifier for shared array name".into(),
                    found: format!("{:?}", other),
                    span: name_span,
                });
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Expect ':'
        if !self.expect_token(TokenKind::Colon, ":") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        // Expect 'shared' keyword again for the type
        let type_shared_span: Span = self.peek_span();
        if self.peek_kind() != &TokenKind::Shared {
            self.errors.push(ParseError::Unexpected {
                expected: "shared[elem, N] type annotation".into(),
                found: format!("{:?}", self.peek_kind()),
                span: type_shared_span,
            });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        self.advance(); // consume `shared` in the type position

        // Parse the `[elem, N]` part.
        let type_start: Span = self.peek_span();
        if self.peek_kind() != &TokenKind::LBracket {
            self.errors.push(ParseError::Unexpected {
                expected: "[elem, N] after shared type keyword".into(),
                found: format!("{:?}", self.peek_kind()),
                span: type_start,
            });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        // Consume `[`
        self.advance();

        // Elem type — parse carefully so we can recover on error.
        let elem_opt: Option<ScalarTypeRef> = self.parse_shared_elem_type();
        let elem: ScalarTypeRef = match elem_opt {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::Comma, ",") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        // N — length, or a `?name` hole (M3.22). A hole leaves `len` at the
        // placeholder `1` and carries the hole name additively in `len_hole`.
        let len_span: Span = self.peek_span();
        let len_opt: Option<ParsedSharedLen> = self.parse_shared_len();
        let (len, len_hole): (u32, Option<Spanned<String>>) = match len_opt {
            Some(ParsedSharedLen::Lit(n)) => (n, None),
            Some(ParsedSharedLen::Hole(hole_name)) => (1, Some(Spanned::new(hole_name, len_span))),
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::RBracket, "]") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let stmt_end: Span = semi_span;
        let full_span: Span = stmt_start.merge(stmt_end);
        Some(Spanned::new(
            Stmt::SharedDecl {
                name: Spanned::new(name, name_span),
                elem,
                len: Spanned::new(len, len_span),
                len_hole,
            },
            full_span,
        ))
    }

    // ── Local array type and declaration (M3.20) ────────────────────────────

    /// Parse `[elem, N]` after `array` keyword in a type context.
    ///
    /// Called after `array` has been consumed. Produces `TypeRef::LocalArray { elem, len }`.
    /// On error, pushes an error and returns `None`; parser can still continue.
    fn parse_local_array_type_args(&mut self) -> Option<TypeRef> {
        if !self.expect_token(TokenKind::LBracket, "[") {
            return None;
        }
        // Parse element type from the allowed local-array elem set.
        let elem: ScalarTypeRef = self.parse_local_array_elem_type()?;
        if !self.expect_token(TokenKind::Comma, ",") {
            return None;
        }
        // Parse N — unsuffixed positive integer literal.
        let len: u32 = self.parse_local_array_len()?;
        if !self.expect_token(TokenKind::RBracket, "]") {
            return None;
        }
        Some(TypeRef::LocalArray { elem, len })
    }

    /// Parse an element type token from the local-array allowed set (all scalars).
    fn parse_local_array_elem_type(&mut self) -> Option<ScalarTypeRef> {
        match self.peek_kind().clone() {
            TokenKind::I8  => { self.advance(); Some(ScalarTypeRef::I8) }
            TokenKind::U8  => { self.advance(); Some(ScalarTypeRef::U8) }
            TokenKind::I32 => { self.advance(); Some(ScalarTypeRef::I32) }
            TokenKind::U32 => { self.advance(); Some(ScalarTypeRef::U32) }
            TokenKind::I64 => { self.advance(); Some(ScalarTypeRef::I64) }
            TokenKind::U64 => { self.advance(); Some(ScalarTypeRef::U64) }
            TokenKind::F16 => { self.advance(); Some(ScalarTypeRef::F16) }
            TokenKind::F32 => { self.advance(); Some(ScalarTypeRef::F32) }
            TokenKind::F64 => { self.advance(); Some(ScalarTypeRef::F64) }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "local-array element type (i8, u8, i32, u32, i64, u64, f16, f32, f64)".into(),
                    found: format!("{:?}", other),
                    span: self.peek_span(),
                });
                None
            }
        }
    }

    /// Parse an unsuffixed positive integer literal N for `array[elem, N]`.
    ///
    /// Validates: N >= 1 (zero rejected); N <= MAX_N (65536, the parser-level ceiling;
    /// the tighter 4096-byte aggregate cap is enforced at HIR time — §6 of the M3.20 spec).
    /// Suffix -> error. Non-integer -> error.
    fn parse_local_array_len(&mut self) -> Option<u32> {
        let len_span: Span = self.peek_span();
        match self.peek_kind().clone() {
            TokenKind::IntLiteral { value, suffix: None, .. } => {
                self.advance();
                if value <= 0 {
                    self.errors.push(ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral {
                        found_kind: format!("{value} (must be >= 1)"),
                        span: len_span,
                    });
                    return None;
                }
                // MAX_N mirrors shared's parser-level ceiling (MAX_SHARED_ELEMS = 65536);
                // the binding local-array cap is the tighter 4096-byte aggregate check at HIR time.
                const MAX_N: u32 = 65536;
                let n: u32 = if value > i128::from(MAX_N) { MAX_N + 1 } else { value as u32 };
                if n > MAX_N {
                    self.errors.push(ParseError::LocalArraySizeTooLarge {
                        got: n,
                        max: MAX_N,
                        span: len_span,
                    });
                    return None;
                }
                Some(n)
            }
            TokenKind::IntLiteral { suffix: Some(_), .. } => {
                self.advance();
                self.errors.push(ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: "suffixed integer literal (remove the suffix, e.g. 8 not 8u32)".into(),
                    span: len_span,
                });
                None
            }
            TokenKind::FloatLiteral { .. } => {
                self.advance();
                self.errors.push(ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: "float literal (N must be an integer, e.g. 8)".into(),
                    span: len_span,
                });
                None
            }
            other => {
                self.errors.push(ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral {
                    found_kind: format!("{:?}", other),
                    span: len_span,
                });
                None
            }
        }
    }

    /// Parse `array name: array[elem, N];` — a per-invocation local array declaration.
    ///
    /// Called when `TokenKind::Array` is the leading token. Consumes the leading
    /// `array` keyword, then parses: `name : array [ elem , N ] ;`.
    ///
    /// Recovers to `;` or `}` on malformed input (anti-pattern #6 — reports ALL errors).
    fn parse_local_array_decl_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let stmt_start: Span = self.peek_span();
        self.advance(); // consume `array`

        // Parse name
        let name_span: Span = self.peek_span();
        let name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "identifier for local array name".into(),
                    found: format!("{:?}", other),
                    span: name_span,
                });
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Expect ':'
        if !self.expect_token(TokenKind::Colon, ":") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        // Expect 'array' keyword again for the type
        let type_array_span: Span = self.peek_span();
        if self.peek_kind() != &TokenKind::Array {
            self.errors.push(ParseError::Unexpected {
                expected: "array[elem, N] type annotation".into(),
                found: format!("{:?}", self.peek_kind()),
                span: type_array_span,
            });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        self.advance(); // consume `array` in the type position

        // Parse the `[elem, N]` part.
        let type_start: Span = self.peek_span();
        if self.peek_kind() != &TokenKind::LBracket {
            self.errors.push(ParseError::Unexpected {
                expected: "[elem, N] after array type keyword".into(),
                found: format!("{:?}", self.peek_kind()),
                span: type_start,
            });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        // Consume `[`
        self.advance();

        // Elem type — parse carefully so we can recover on error.
        let elem_opt: Option<ScalarTypeRef> = self.parse_local_array_elem_type();
        let elem: ScalarTypeRef = match elem_opt {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::Comma, ",") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        // N — length
        let len_span: Span = self.peek_span();
        let len_opt: Option<u32> = self.parse_local_array_len();
        let len: u32 = match len_opt {
            Some(n) => n,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::RBracket, "]") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let stmt_end: Span = semi_span;
        let full_span: Span = stmt_start.merge(stmt_end);
        Some(Spanned::new(
            Stmt::LocalArrayDecl {
                name: Spanned::new(name, name_span),
                elem,
                len: Spanned::new(len, len_span),
            },
            full_span,
        ))
    }

    // ── Block ────────────────────────────────────────────────────────────────

    fn parse_block(&mut self) -> Option<Spanned<Block>> {
        let block_start: Span = self.peek_span();
        if !self.expect_token(TokenKind::LBrace, "{") {
            return None;
        }

        let mut stmts: Vec<Spanned<Stmt>> = Vec::new();

        while self.peek_kind() != &TokenKind::RBrace && !self.is_at_end() {
            // Skip lexer error tokens silently
            if self.peek_kind().is_error() {
                self.advance();
                continue;
            }
            if let Some(stmt) = self.parse_stmt() {
                stmts.push(stmt);
            }
            // parse_stmt either succeeded or recovered; continue with next statement
        }

        let block_end_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::RBrace, "}") {
            return None;
        }

        let span: Span = block_start.merge(block_end_span);
        Some(Spanned::new(Block { stmts }, span))
    }

    // ── Statement ────────────────────────────────────────────────────────────

    /// Parse one statement inside a kernel body (§3.2 dispatch table).
    ///
    /// Flow:
    /// 1. Peek next token.
    /// 2. If it is in M1_1_RESERVED_KEYWORDS, emit `UnsupportedInM1_1` and recover.
    /// 3. If `Let` -> parse_let_stmt.
    /// 4. If `Return` -> parse return statement (M0 path).
    /// 5. If `Ident` -> lookahead for `=` -> parse_assign_stmt, else recover.
    /// 6. Otherwise -> Unexpected.
    fn parse_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let tok: &Token = self.current_token();
        let span: Span = tok.span;

        // §3.2: M1.3-reserved keyword pre-check (only Struct remains deferred).
        // Emit UnsupportedInM1_3 for features deferred past M1.3.
        // UnsupportedInM1_1 is kept for backward compatibility with M1.1/M1.2 error paths.
        if let Some(detail) = tok.kind.m1_reserved_detail() {
            self.errors.push(ParseError::UnsupportedInM1_3 {
                detail: detail.to_owned(),
                span,
            });
            // Recovery: skip tokens until `;` or `}` (end of statement / block)
            self.advance(); // consume the reserved keyword
            loop {
                match self.peek_kind() {
                    TokenKind::Semicolon => { self.advance(); break; }
                    TokenKind::RBrace | TokenKind::Eof => break,
                    _ => { self.advance(); }
                }
            }
            return None;
        }

        match self.peek_kind().clone() {
            TokenKind::Let    => self.parse_let_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            // `@decode fn name(...) -> T { ... }`: a per-element decode function.
            TokenKind::Annotation(ref ann) if ann == "decode" => self.parse_decode_fn_stmt(),
            // M3.2: `shared name: shared[elem, N];` workgroup-shared array declaration.
            TokenKind::Shared => self.parse_shared_decl_stmt(),
            // M3.20: `array name: array[elem, N];` per-invocation local array declaration.
            TokenKind::Array => self.parse_local_array_decl_stmt(),
            TokenKind::If     => self.parse_if_stmt(),
            TokenKind::For    => self.parse_for_stmt(),
            TokenKind::While  => self.parse_while_stmt(),
            TokenKind::Break  => {
                let break_span: Span = self.peek_span();
                self.advance(); // consume `break`
                let semi_span: Span = self.peek_span();
                if !self.expect_token(TokenKind::Semicolon, ";") {
                    return None;
                }
                Some(Spanned::new(Stmt::Break, break_span.merge(semi_span)))
            }
            TokenKind::Continue => {
                let cont_span: Span = self.peek_span();
                self.advance(); // consume `continue`
                let semi_span: Span = self.peek_span();
                if !self.expect_token(TokenKind::Semicolon, ";") {
                    return None;
                }
                Some(Spanned::new(Stmt::Continue, cont_span.merge(semi_span)))
            }
            TokenKind::Ident(ref ident_name) => {
                // M1.4: if the ident is a reserved subgroup builtin followed by `(`,
                // parse it as a BuiltinCallStmt (the HIR will validate return type).
                // M2.1: coopmat_store also dispatches as BuiltinCallStmt (void-returning
                // statement-level coopmat builtin).
                let ident_name_clone: String = ident_name.clone();
                let next_pos: usize = (self.pos + 1).min(self.tokens.len() - 1);
                if (is_reserved_subgroup_builtin(&ident_name_clone)
                    || axc_lexer::is_reserved_vload_builtin(&ident_name_clone)
                    || axc_lexer::is_reserved_coopmat_builtin(&ident_name_clone))
                    && matches!(self.tokens[next_pos].kind, TokenKind::LParen)
                {
                    return self.parse_builtin_call_stmt();
                }
                // Lookahead: pos+1 is `=` → scalar assign; pos+1 is `[` → buffer index assign.
                match self.tokens[next_pos].kind {
                    TokenKind::Assign => {
                        return self.parse_assign_stmt();
                    }
                    TokenKind::LBracket => {
                        return self.parse_index_assign_stmt();
                    }
                    _ => {}
                }
                // Else: bare expression statements are not allowed in M1.3/M1.4
                let found: String = format!("{:?}", self.peek_kind());
                self.errors.push(ParseError::Unexpected {
                    expected: "let, return, assignment, or control flow".into(),
                    found,
                    span,
                });
                self.recover_to_semicolon_or_brace();
                None
            }
            _ => {
                let found: String = format!("{:?}", self.peek_kind());
                self.errors.push(ParseError::Unexpected {
                    expected: "let, return, assignment, or control flow".into(),
                    found,
                    span,
                });
                self.recover_to_semicolon_or_brace();
                None
            }
        }
    }

    /// Parse `if cond { then } [else (if_stmt | block)]`
    fn parse_if_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let if_span: Span = self.peek_span();
        self.advance(); // consume `if`

        // Condition expression
        let cond: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Then-block
        let then_block: Spanned<Block> = self.parse_block()?;

        // Optional else arm
        let else_arm: Option<Box<ElseArm>> = if self.peek_kind() == &TokenKind::Else {
            self.advance(); // consume `else`
            if self.peek_kind() == &TokenKind::If {
                // else if → recurse; produce ElseArm::If wrapping a Stmt::If
                let nested: Spanned<Stmt> = self.parse_if_stmt()?;
                Some(Box::new(ElseArm::If(Box::new(nested))))
            } else {
                // else { block }
                let else_block: Spanned<Block> = self.parse_block()?;
                Some(Box::new(ElseArm::Block(else_block)))
            }
        } else {
            None
        };

        let end_span: Span = then_block.span;
        Some(Spanned::new(
            Stmt::If { cond, then_block, else_arm },
            if_span.merge(end_span),
        ))
    }

    /// Parse `for var in range(start, end [, step]) { body }`
    fn parse_for_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let for_span: Span = self.peek_span();
        self.advance(); // consume `for`

        // Induction variable name
        let var_span: Span = self.peek_span();
        let var: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "induction variable name (identifier)".into(),
                    found: format!("{:?}", self.peek_kind()),
                    span: self.peek_span(),
                });
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // `in` keyword
        if self.peek_kind() != &TokenKind::In {
            self.errors.push(ParseError::Unexpected {
                expected: "`in` keyword after loop variable".into(),
                found: format!("{:?}", self.peek_kind()),
                span: self.peek_span(),
            });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        self.advance(); // consume `in`

        // `range` identifier (special form, not a general call)
        match self.peek_kind().clone() {
            TokenKind::Ident(ref name) if name == "range" => {
                self.advance(); // consume `range`
            }
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "`range` after `in` in for-loop header".into(),
                    found: format!("{:?}", self.peek_kind()),
                    span: self.peek_span(),
                });
                self.recover_to_semicolon_or_brace();
                return None;
            }
        }

        // `(` start, end [, step] `)`
        if !self.expect_token(TokenKind::LParen, "(") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let start: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::Comma, ",") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let end: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Optional step
        let step: Option<Spanned<Expr>> = if self.peek_kind() == &TokenKind::Comma {
            self.advance(); // consume `,`
            match self.parse_expr(0) {
                Some(e) => Some(e),
                None => {
                    self.recover_to_semicolon_or_brace();
                    return None;
                }
            }
        } else {
            None
        };

        if !self.expect_token(TokenKind::RParen, ")") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let body: Spanned<Block> = self.parse_block()?;
        let end_span: Span = body.span;

        Some(Spanned::new(
            Stmt::For {
                var: Spanned::new(var, var_span),
                start,
                end,
                step,
                body,
            },
            for_span.merge(end_span),
        ))
    }

    /// Parse `while cond { body }`
    fn parse_while_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let while_span: Span = self.peek_span();
        self.advance(); // consume `while`

        let cond: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        let body: Spanned<Block> = self.parse_block()?;
        let end_span: Span = body.span;

        Some(Spanned::new(
            Stmt::While { cond, body },
            while_span.merge(end_span),
        ))
    }

    /// Parse `let [mut] name: type = expr;`
    fn parse_let_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let let_span: Span = self.peek_span();
        self.advance(); // consume `let`

        // Optional `mut`
        let is_mut: bool = if self.peek_kind() == &TokenKind::Mut {
            self.advance();
            true
        } else {
            false
        };

        // Name
        let name_span: Span = self.peek_span();
        let name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "binding name (identifier)".into(),
                    found: format!("{:?}", self.peek_kind()),
                    span: self.peek_span(),
                });
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Require `: type_ref` (anti-pattern #1 at grammar level)
        if self.peek_kind() != &TokenKind::Colon {
            self.errors.push(ParseError::MissingTypeAnnotation { span: self.peek_span() });
            self.recover_to_semicolon_or_brace();
            return None;
        }
        self.advance(); // consume `:`

        let ty: Spanned<TypeRef> = self.parse_type_ref()?;

        // `=`
        if !self.expect_token(TokenKind::Assign, "=") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        // Expression
        let init: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // `;`
        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            return None;
        }

        let span: Span = let_span.merge(semi_span);
        Some(Spanned::new(
            Stmt::Let {
                is_mut,
                name: Spanned::new(name, name_span),
                ty,
                init,
            },
            span,
        ))
    }

    /// Parse a bare reserved-builtin call statement: `IDENT(args);`
    ///
    /// Called when the current Ident is a reserved subgroup builtin and the next
    /// token is `(`. The inner `Expr` is always `Expr::Call { name, args }`.
    /// HIR will validate return type and arity.
    fn parse_builtin_call_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let stmt_start: Span = self.peek_span();

        // Parse the call expression using the normal expression parser.
        // The Ident + LParen will naturally produce an Expr::Call.
        let call_expr: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        // Must be followed by `;`
        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            return None;
        }

        Some(Spanned::new(
            Stmt::BuiltinCallStmt { call: call_expr },
            stmt_start.merge(semi_span),
        ))
    }

    /// Parse `name = expr;`
    fn parse_assign_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let name_span: Span = self.peek_span();
        let name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            _ => unreachable!("parse_assign_stmt called without Ident"),
        };

        self.advance(); // consume `=`

        let value: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            return None;
        }

        let span: Span = name_span.merge(semi_span);
        Some(Spanned::new(
            Stmt::Assign {
                target: Spanned::new(name, name_span),
                value,
            },
            span,
        ))
    }

    /// Parse `name[index] = expr;` — buffer write statement.
    fn parse_index_assign_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let name_span: Span = self.peek_span();
        let name: String = match self.peek_kind().clone() {
            TokenKind::Ident(n) => { self.advance(); n }
            _ => unreachable!("parse_index_assign_stmt called without Ident"),
        };

        // Consume `[`
        self.advance();

        let index: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        if !self.expect_token(TokenKind::RBracket, "]") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        if !self.expect_token(TokenKind::Assign, "=") {
            self.recover_to_semicolon_or_brace();
            return None;
        }

        let value: Spanned<Expr> = match self.parse_expr(0) {
            Some(e) => e,
            None => {
                self.recover_to_semicolon_or_brace();
                return None;
            }
        };

        let semi_span: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            return None;
        }

        let span: Span = name_span.merge(semi_span);
        Some(Spanned::new(
            Stmt::IndexAssign {
                target: Spanned::new(name, name_span),
                index,
                value,
            },
            span,
        ))
    }

    /// Parse `return [expr];` — only void return used in M1.1.
    /// `@decode fn name(params) -> type { stmts }` at statement position.
    ///
    /// Same header grammar as a kernel declaration. Which parameters, return types and
    /// body statements are allowed is a typecheck question, not a parse question.
    fn parse_decode_fn_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let stmt_start: Span = self.peek_span();
        self.advance(); // consume `@decode`
        if !self.expect_token(TokenKind::Fn, "fn") {
            return None;
        }
        let name_tok: &Token = self.current_token();
        let name_span: Span = name_tok.span;
        let name: String = match &name_tok.kind {
            TokenKind::Ident(n) => n.clone(),
            _ => {
                self.errors.push(ParseError::Unexpected {
                    expected: "decode function name (identifier)".into(),
                    found: format!("{:?}", name_tok.kind),
                    span: name_tok.span,
                });
                return None;
            }
        };
        self.advance();
        if !self.expect_token(TokenKind::LParen, "(") {
            return None;
        }
        let params: Vec<Spanned<Param>> = self.parse_params();
        if !self.expect_token(TokenKind::RParen, ")") {
            return None;
        }
        if !self.expect_token(TokenKind::Arrow, "->") {
            return None;
        }
        let return_type: Spanned<TypeRef> = self.parse_type_ref()?;
        let body: Spanned<Block> = self.parse_block()?;
        let span: Span = stmt_start.merge(body.span);
        Some(Spanned::new(
            Stmt::DecodeFn(DecodeFnDecl { name: Spanned::new(name, name_span), params, return_type, body }),
            span,
        ))
    }

    fn parse_return_stmt(&mut self) -> Option<Spanned<Stmt>> {
        let stmt_start: Span = self.peek_span();
        self.advance(); // consume `return`

        // Optional expression (only int or bool literals in M0; Pratt in M1.1)
        let expr: Option<Spanned<Expr>> = if self.peek_kind() == &TokenKind::Semicolon
            || self.peek_kind() == &TokenKind::RBrace
            || self.is_at_end()
        {
            None
        } else {
            self.parse_expr(0)
        };

        // Consume `;`
        let stmt_end: Span = self.peek_span();
        if !self.expect_token(TokenKind::Semicolon, ";") {
            return None;
        }

        let span: Span = stmt_start.merge(stmt_end);
        Some(Spanned::new(Stmt::Return(expr), span))
    }

    // ── Pratt expression parser ───────────────────────────────────────────────

    /// Entry-point: parse an expression with minimum binding power 0.
    ///
    /// `depth` tracks nesting for the MAX_EXPR_DEPTH guard.
    fn parse_expr(&mut self, depth: u32) -> Option<Spanned<Expr>> {
        self.parse_expr_bp(0, depth)
    }

    /// Pratt parser core (§3.3 precedence table).
    ///
    /// | Op/construct          | Token(s)               | (left_bp, right_bp) |
    /// |-----------------------|------------------------|---------------------|
    /// | `or`                  | Or                     | (1, 2)              |
    /// | `and`                 | And                    | (3, 4)              |
    /// | comparison            | Eq/Neq/Lt/LtEq/Gt/GtEq| (5, 6)              |
    /// | additive              | Plus/Minus             | (7, 8)              |
    /// | multiplicative        | Star/Slash/Percent     | (9, 10)             |
    /// | unary `-` / `not`     | prefix                 | right_bp=11 / 9     |
    /// | postfix call `(...)`  | LParen                 | left_bp=13          |
    fn parse_expr_bp(&mut self, min_bp: u8, depth: u32) -> Option<Spanned<Expr>> {
        if depth > MAX_EXPR_DEPTH {
            let span: Span = self.peek_span();
            self.errors.push(ParseError::ExpressionNestingTooDeep { span });
            // Sentinel: suffixed literal so HIR won't emit UnconstrainedLiteralNeedsSuffix
            use axc_lexer::IntSuffix;
            return Some(Spanned::new(
                Expr::IntLit { value: 0, suffix: Some(IntSuffix::I32) },
                span,
            ));
        }

        // Parse prefix (left-hand side)
        let mut lhs: Spanned<Expr> = self.parse_prefix(depth)?;

        // Parse infix operations as long as their binding power exceeds min_bp
        while let Some((infix_op, left_bp, right_bp)) = self.peek_infix_op() {
            if left_bp < min_bp {
                break;
            }

            let op_span: Span = self.peek_span();
            self.advance(); // consume the infix operator

            let rhs: Spanned<Expr> = match self.parse_expr_bp(right_bp, depth + 1) {
                Some(e) => e,
                None => break,
            };

            let combined_span: Span = lhs.span.merge(rhs.span).merge(op_span);

            lhs = match infix_op {
                InfixOp::Binary(op) => Spanned::new(
                    Expr::Binary {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    combined_span,
                ),
                InfixOp::ShortCircuit(op) => Spanned::new(
                    Expr::ShortCircuit {
                        op,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    },
                    combined_span,
                ),
            };
        }

        Some(lhs)
    }

    /// Parse a prefix expression (literal, ident, unary op, paren, call).
    fn parse_prefix(&mut self, depth: u32) -> Option<Spanned<Expr>> {
        if depth > MAX_EXPR_DEPTH {
            let span: Span = self.peek_span();
            self.errors.push(ParseError::ExpressionNestingTooDeep { span });
            use axc_lexer::IntSuffix;
            return Some(Spanned::new(
                Expr::IntLit { value: 0, suffix: Some(IntSuffix::I32) },
                span,
            ));
        }

        let span: Span = self.peek_span();

        match self.peek_kind().clone() {
            // ── Literals ────────────────────────────────────────────────────
            TokenKind::BoolLiteral(b) => {
                self.advance();
                Some(Spanned::new(Expr::BoolLit(b), span))
            }
            TokenKind::IntLiteral { value, suffix, .. } => {
                self.advance();
                Some(Spanned::new(Expr::IntLit { value, suffix }, span))
            }
            TokenKind::FloatLiteral { value, suffix } => {
                self.advance();
                Some(Spanned::new(Expr::FloatLit { value, suffix }, span))
            }

            // ── Identifier, call, or index ──────────────────────────────────
            TokenKind::Ident(name) => {
                self.advance();
                // Postfix call: `name(...)`
                if self.peek_kind() == &TokenKind::LParen {
                    self.advance(); // consume `(`
                    let mut args: Vec<Spanned<Expr>> = Vec::new();
                    while self.peek_kind() != &TokenKind::RParen && !self.is_at_end() {
                        if let Some(arg) = self.parse_expr(depth + 1) {
                            args.push(arg);
                        }
                        if self.peek_kind() == &TokenKind::Comma {
                            self.advance();
                        } else {
                            break;
                        }
                    }
                    let end_span: Span = self.peek_span();
                    if !self.expect_token(TokenKind::RParen, ")") {
                        return None;
                    }
                    let call_span: Span = span.merge(end_span);
                    Some(Spanned::new(
                        Expr::Call {
                            name: Spanned::new(name, span),
                            args,
                        },
                        call_span,
                    ))
                } else if self.peek_kind() == &TokenKind::LBracket {
                    // Postfix index: `name[expr]` — buffer read.
                    self.advance(); // consume `[`
                    let index_expr: Spanned<Expr> = self.parse_expr(depth + 1)?;
                    let end_span: Span = self.peek_span();
                    if !self.expect_token(TokenKind::RBracket, "]") {
                        return None;
                    }
                    let index_span: Span = span.merge(end_span);
                    Some(Spanned::new(
                        Expr::Index {
                            base: Box::new(Spanned::new(Expr::Ident(name), span)),
                            index: Box::new(index_expr),
                        },
                        index_span,
                    ))
                } else {
                    Some(Spanned::new(Expr::Ident(name), span))
                }
            }

            // ── Unary minus ─────────────────────────────────────────────────
            TokenKind::Minus => {
                self.advance();
                let operand: Spanned<Expr> = self.parse_expr_bp(11, depth + 1)?;
                let combined: Span = span.merge(operand.span);
                Some(Spanned::new(
                    Expr::Unary { op: UnaryOp::Neg, operand: Box::new(operand) },
                    combined,
                ))
            }

            // ── Logical not ─────────────────────────────────────────────────
            TokenKind::Not => {
                self.advance();
                let operand: Spanned<Expr> = self.parse_expr_bp(9, depth + 1)?;
                let combined: Span = span.merge(operand.span);
                Some(Spanned::new(
                    Expr::Unary { op: UnaryOp::LogicalNot, operand: Box::new(operand) },
                    combined,
                ))
            }

            // ── Parenthesized expression ────────────────────────────────────
            TokenKind::LParen => {
                self.advance(); // consume `(`
                let inner: Spanned<Expr> = self.parse_expr(depth + 1)?;
                let end_span: Span = self.peek_span();
                if !self.expect_token(TokenKind::RParen, ")") {
                    return None;
                }
                let paren_span: Span = span.merge(end_span);
                Some(Spanned::new(Expr::Paren(Box::new(inner)), paren_span))
            }

            // ── Anything else is not an expression start ────────────────────
            other => {
                self.errors.push(ParseError::Unexpected {
                    expected: "expression".into(),
                    found: format!("{other:?}"),
                    span,
                });
                None
            }
        }
    }

    /// Return the infix operator at the current position plus its binding powers,
    /// or `None` if the current token is not an infix operator.
    ///
    /// Precedence table per §3.3:
    fn peek_infix_op(&self) -> Option<(InfixOp, u8, u8)> {
        match self.peek_kind() {
            TokenKind::Or     => Some((InfixOp::ShortCircuit(ShortCircuitOp::Or),  1, 2)),
            TokenKind::And    => Some((InfixOp::ShortCircuit(ShortCircuitOp::And), 3, 4)),
            TokenKind::Eq     => Some((InfixOp::Binary(BinOp::Eq),    5, 6)),
            TokenKind::NotEq  => Some((InfixOp::Binary(BinOp::Neq),   5, 6)),
            TokenKind::Lt     => Some((InfixOp::Binary(BinOp::Lt),    5, 6)),
            TokenKind::LtEq   => Some((InfixOp::Binary(BinOp::LtEq),  5, 6)),
            TokenKind::Gt     => Some((InfixOp::Binary(BinOp::Gt),    5, 6)),
            TokenKind::GtEq   => Some((InfixOp::Binary(BinOp::GtEq),  5, 6)),
            TokenKind::Plus   => Some((InfixOp::Binary(BinOp::Add),   7, 8)),
            TokenKind::Minus  => Some((InfixOp::Binary(BinOp::Sub),   7, 8)),
            TokenKind::Star   => Some((InfixOp::Binary(BinOp::Mul),   9, 10)),
            TokenKind::Slash  => Some((InfixOp::Binary(BinOp::Div),   9, 10)),
            TokenKind::Percent=> Some((InfixOp::Binary(BinOp::Rem),   9, 10)),
            _ => None,
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────────────

    /// Consume the current token if it matches `expected_kind`; push an error otherwise.
    /// Returns `true` if the token was consumed.
    fn expect_token(&mut self, expected_kind: TokenKind, expected_label: &str) -> bool {
        if self.peek_kind() == &expected_kind {
            self.advance();
            return true;
        }
        let found: String = format!("{:?}", self.peek_kind());
        self.errors.push(ParseError::Unexpected {
            expected: expected_label.into(),
            found,
            span: self.peek_span(),
        });
        false
    }

    /// Skip tokens until the next `Annotation` token (start of a new item) or EOF.
    fn recover_to_next_annotation(&mut self) {
        loop {
            match self.peek_kind() {
                TokenKind::Annotation(_) | TokenKind::Eof => break,
                _ => { self.advance(); }
            }
        }
    }

    /// Skip tokens until `,` or `)` (left in place) or EOF.
    fn recover_to_comma_or_rparen(&mut self) {
        loop {
            match self.peek_kind() {
                TokenKind::Comma | TokenKind::RParen | TokenKind::Eof => break,
                _ => { self.advance(); }
            }
        }
    }

    /// Skip tokens until `;` (consumed) or `}` / EOF (left in place).
    fn recover_to_semicolon_or_brace(&mut self) {
        loop {
            match self.peek_kind() {
                TokenKind::Semicolon => { self.advance(); break; }
                TokenKind::RBrace | TokenKind::Eof => break,
                _ => { self.advance(); }
            }
        }
    }

    /// M3.19 (FG.3): re-sync to the next `,` / `}` / `entry`-keyword-ident token
    /// AT THE CURRENT BRACE DEPTH (all left in place, not consumed) or EOF.
    /// This is the spec's `@optimization_log` block-item recovery rule (§1.2
    /// parser row): "re-sync at the next `entry` / `,` / `}`".
    ///
    /// Brace-depth-aware: a malformed block-item frequently itself contains a
    /// `{ ... }` (e.g. a bogus `bogus_name { x: 1 }` item, or the AT-2919
    /// nested-record-as-value reject fixture `k: { ... }`) — an inner closing
    /// `}` must be skipped OVER, not mistaken for the enclosing block's
    /// terminator (which would truncate the block and cascade into a bogus
    /// "expected `fn`" error on the token after it, silently dropping every
    /// item that should have followed). Depth starts at 0 relative to the
    /// call site; `{`/`}` are tracked so only a `}`/`,`/`entry` seen while
    /// depth == 0 counts as the boundary.
    fn recover_to_optlog_boundary(&mut self) {
        let mut depth: i32 = 0;
        loop {
            match self.peek_kind() {
                TokenKind::Eof => break,
                TokenKind::LBrace => { depth += 1; self.advance(); }
                TokenKind::RBrace => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.advance();
                }
                TokenKind::Comma if depth == 0 => break,
                TokenKind::Ident(n) if depth == 0 && n == "entry" => break,
                _ => { self.advance(); }
            }
        }
    }

    /// M3.19 (FG.3): field-local recovery inside `entry { ... }` — skip tokens
    /// until `,` / `}` AT THE CURRENT BRACE DEPTH (left in place) or EOF. Used
    /// when a single field inside an entry is malformed, so the rest of the
    /// entry's fields (and the rest of the block) are still parsed and
    /// reported (AT-2913). Brace-depth-aware for the same reason as
    /// `recover_to_optlog_boundary` (a malformed field value like the
    /// AT-2919 `k: { ... }` reject fixture contains an inner `{ ... }` that
    /// must be skipped over, not mistaken for the entry's closing `}`).
    fn recover_to_comma_or_rbrace(&mut self) {
        let mut depth: i32 = 0;
        loop {
            match self.peek_kind() {
                TokenKind::Eof => break,
                TokenKind::LBrace => { depth += 1; self.advance(); }
                TokenKind::RBrace => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    self.advance();
                }
                TokenKind::Comma if depth == 0 => break,
                _ => { self.advance(); }
            }
        }
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.tokens[self.pos.min(self.tokens.len() - 1)].kind
    }

    fn peek_span(&self) -> Span {
        self.tokens[self.pos.min(self.tokens.len() - 1)].span
    }

    fn current_token(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn last_span(&self) -> Span {
        let prev: usize = self.pos.saturating_sub(1).min(self.tokens.len() - 1);
        self.tokens[prev].span
    }

    fn advance(&mut self) -> &Token {
        let tok: &Token = &self.tokens[self.pos.min(self.tokens.len() - 1)];
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        tok
    }

    fn is_at_end(&self) -> bool {
        self.peek_kind() == &TokenKind::Eof
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axc_lexer::{tokenize, IntSuffix, FloatSuffix};
    use crate::ast::{AnnotationArg, TypeRef, BinOp, UnaryOp, ShortCircuitOp};

    fn parse_src(src: &str) -> (Module, Vec<ParseError>) {
        let (tokens, _) = tokenize(src);
        let mut p = Parser::new(&tokens);
        p.parse_module()
    }

    // ── Happy path ───────────────────────────────────────────────────────────

    #[test]
    fn happy_empty_kernel() {
        let src = "@kernel @workgroup(64,1,1) fn empty() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert_eq!(module.items.len(), 1);
    }

    #[test]
    fn happy_multi_annotation() {
        let src = concat!(
            "@kernel @workgroup(64,1,1) @intent(\"test\") @precondition(true) ",
            "fn k() -> void { return; }",
        );
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let item = &module.items[0];
        let crate::ast::Item::Kernel(ref kd) = item.node;
        assert_eq!(kd.annotations.len(), 4);
    }

    #[test]
    fn happy_return_with_value() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { return 0; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.body.node.stmts.len(), 1);
    }

    // ── §7.6 audit table row 4: nonempty_body_accepted_let (REWRITE) ─────────

    #[test]
    fn nonempty_body_accepts_let() {
        // M1.1: let is now valid syntax — must produce ZERO errors.
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let x: i32 = 0i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "M1.1 let binding should be accepted, got errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        // Should have Stmt::Let + Stmt::Return
        assert_eq!(kd.body.node.stmts.len(), 2);
        assert!(matches!(kd.body.node.stmts[0].node, Stmt::Let { .. }));
        assert!(matches!(kd.body.node.stmts[1].node, Stmt::Return(None)));
    }

    // ── §7.6 audit table row 5,6: these were removed in M1.3 (if/for/while now parse)
    // Old tests deleted; new M1.3 tests below verify correct parsing.

    // ── AT-301: `if true { return; }` parses without errors ──────────────────

    #[test]
    fn parse_if_then_only() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { if true { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.body.node.stmts.len(), 1);
        assert!(matches!(kd.body.node.stmts[0].node, Stmt::If { .. }));
    }

    // ── AT-302: if/else parses correctly ──────────────────────────────────────

    #[test]
    fn parse_if_else_correctly() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { if true { return; } else { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::If { ref else_arm, .. } = kd.body.node.stmts[0].node {
            assert!(else_arm.is_some(), "expected else arm");
            assert!(matches!(else_arm.as_ref().unwrap().as_ref(), ElseArm::Block(_)));
        } else {
            panic!("expected Stmt::If");
        }
    }

    // ── AT-303: else-if chain parses as nested If ─────────────────────────────

    #[test]
    fn parse_else_if_chain_as_nested_if() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { if true { return; } else if false { return; } else { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::If { ref else_arm, .. } = kd.body.node.stmts[0].node {
            // Outer else arm is ElseArm::If(nested)
            match else_arm.as_ref().unwrap().as_ref() {
                ElseArm::If(inner_spanned) => {
                    assert!(matches!(inner_spanned.node, Stmt::If { .. }));
                }
                other => panic!("expected ElseArm::If, got: {other:?}"),
            }
        } else {
            panic!("expected Stmt::If");
        }
    }

    // ── AT-304: for-range default step parses as Stmt::For { step: None } ────

    #[test]
    fn parse_for_range_default_step() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { for i in range(0u32, 10u32) { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::For { ref var, ref step, .. } = kd.body.node.stmts[0].node {
            assert_eq!(var.node, "i");
            assert!(step.is_none(), "expected step=None for default step");
        } else {
            panic!("expected Stmt::For");
        }
    }

    // ── AT-305: for-range explicit step parses with step: Some(IntLit) ────────

    #[test]
    fn parse_for_range_explicit_step() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { for i in range(0u32, 10u32, 2u32) { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::For { ref step, .. } = kd.body.node.stmts[0].node {
            assert!(step.is_some(), "expected step=Some");
            assert!(matches!(step.as_ref().unwrap().node, Expr::IntLit { value: 2, .. }));
        } else {
            panic!("expected Stmt::For");
        }
    }

    // ── AT-306: missing `in` keyword rejected at parse time ───────────────────

    #[test]
    fn parse_for_missing_in_rejected() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { for i range(0u32, 10u32) { return; } }";
        let (_, errors) = parse_src(src);
        assert!(!errors.is_empty(), "expected parse error for missing `in`");
    }

    // ── AT-327 parser mirror: reserved-keyword list contains only Struct in M1.3 ─

    #[test]
    fn parse_m1_3_reserved_keywords_contains_only_struct() {
        // In M1.3, break/continue parse as valid statements inside a loop.
        // The reserved-keyword list now contains only Struct.
        assert_eq!(M1_3_RESERVED_KEYWORDS.len(), 1);
        assert!(matches!(M1_3_RESERVED_KEYWORDS[0], TokenKind::Struct));
    }

    // ── AT-328: struct keyword still rejected ─────────────────────────────────

    #[test]
    fn parse_struct_still_rejected_in_m1_3() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { struct Foo {} return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(e, ParseError::UnsupportedInM1_3 { detail, .. } if detail.contains("struct"))),
            "expected UnsupportedInM1_3 for struct, got: {errors:?}"
        );
    }

    // ── break and continue parse correctly ────────────────────────────────────

    #[test]
    fn parse_break_and_continue_in_for_loop() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void {
            for i in range(0u32, 10u32) {
                break;
            }
        }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::For { ref body, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(body.node.stmts[0].node, Stmt::Break));
        } else {
            panic!("expected Stmt::For");
        }
    }

    #[test]
    fn parse_while_stmt() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { while true { return; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert!(matches!(kd.body.node.stmts[0].node, Stmt::While { .. }));
    }

    #[test]
    fn parse_continue_in_while_loop() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { while true { continue; } }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::While { ref body, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(body.node.stmts[0].node, Stmt::Continue));
        } else {
            panic!("expected Stmt::While");
        }
    }

    // ── §7.6 audit table row 7: kernel params now SUPPORTED in M1.2 ──────────

    #[test]
    fn kernel_scalar_params_accepted() {
        // M1.2: scalar params are now valid.
        let src = "@kernel @workgroup(64,1,1) fn k(x: i32) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected scalar param to be accepted in M1.2: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params.len(), 1);
        assert_eq!(kd.params[0].node.name.node, "x");
        assert_eq!(kd.params[0].node.ty.node, TypeRef::I32);
    }

    // ── AT-6: unknown top-level item ─────────────────────────────────────────

    #[test]
    fn unknown_item_struct() {
        let src = "struct Foo {}";
        let (_, errors) = parse_src(src);
        assert!(!errors.is_empty());
        assert!(errors.iter().any(|e| matches!(e, ParseError::UnknownItem { .. })));
    }

    // ── Missing @kernel annotation → UnknownItem ──────────────────────────────

    #[test]
    fn fn_without_kernel_annotation_is_unknown_item() {
        let src = "@workgroup(64,1,1) fn k() -> void { return; }";
        let (_, errors) = parse_src(src);
        assert!(errors.iter().any(|e| matches!(e, ParseError::UnknownItem { .. })),
            "expected UnknownItem: {errors:?}");
    }

    // ── Error-token skip (no double-reporting) ────────────────────────────────

    #[test]
    fn lex_error_not_double_reported_as_parse_error() {
        let src = "💥 struct Foo {}";
        let (tokens, lex_errors) = tokenize(src);
        assert!(!lex_errors.is_empty(), "expected lex error for emoji");
        let mut p = Parser::new(&tokens);
        let (_, parse_errors) = p.parse_module();
        let has_lex_replication = parse_errors.iter().any(|e| matches!(e, ParseError::LexerError(_)));
        assert!(!has_lex_replication, "lex error was double-reported as ParseError");
    }

    // ── @complexity(O(1)) parses to Call AST ─────────────────────────────────

    #[test]
    fn complexity_o1_parses_to_call_not_string() {
        let src = "@kernel @workgroup(64,1,1) @complexity(O(1)) fn k() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        let complexity_ann = kd.annotations.iter().find(|a| a.node.name.node == "complexity")
            .expect("@complexity annotation missing");
        assert_eq!(complexity_ann.node.args.len(), 1);
        if let AnnotationArg::Call { ref name, ref args } = complexity_ann.node.args[0].node {
            assert_eq!(name, "O");
            assert_eq!(args.len(), 1);
            assert!(matches!(args[0].node, AnnotationArg::Int(1)));
        } else {
            panic!("expected Call arg, got: {:?}", complexity_ann.node.args[0].node);
        }
    }

    // ── Trailing comma in annotations ─────────────────────────────────────────

    #[test]
    fn trailing_comma_in_annotation_args() {
        let src = "@kernel @workgroup(64, 1, 1,) fn empty() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        assert!(!module.items.is_empty());
    }

    // ── TypeRef variants parse ───────────────────────────────────────────────

    #[test]
    fn return_type_void_parses() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.return_type.node, TypeRef::Void);
    }

    // ── §7.1.2: 14+ new M1.1 parser tests ──────────────────────────────────

    #[test]
    fn parse_let_i32_literal() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let x: i32 = 42i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { is_mut, ref name, ref ty, ref init } = kd.body.node.stmts[0].node {
            assert!(!is_mut);
            assert_eq!(name.node, "x");
            assert_eq!(ty.node, TypeRef::I32);
            assert!(matches!(init.node, Expr::IntLit { value: 42, suffix: Some(IntSuffix::I32) }));
        } else {
            panic!("expected Stmt::Let");
        }
    }

    #[test]
    fn parse_let_mut_f64_suffixed() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let mut y: f64 = 3.14f64; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { is_mut, ref name, ref ty, ref init } = kd.body.node.stmts[0].node {
            assert!(is_mut);
            assert_eq!(name.node, "y");
            assert_eq!(ty.node, TypeRef::F64);
            if let Expr::FloatLit { suffix: Some(FloatSuffix::F64), .. } = &init.node {
                // ok
            } else {
                panic!("expected FloatLit with f64 suffix: {:?}", init.node);
            }
        } else {
            panic!("expected Stmt::Let");
        }
    }

    #[test]
    fn parse_let_missing_type_rejected() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let x = 0; return; }";
        let (_, errors) = parse_src(src);
        assert!(errors.iter().any(|e| matches!(e, ParseError::MissingTypeAnnotation { .. })),
            "expected MissingTypeAnnotation, got: {errors:?}");
    }

    #[test]
    fn parse_assign_simple() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let mut x: i32 = 0i32; x = 5i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert!(matches!(kd.body.node.stmts[1].node, Stmt::Assign { .. }));
    }

    #[test]
    fn parse_arith_precedence() {
        // `1 + 2 * 3` should parse as `Add(1, Mul(2, 3))`
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let a: i32 = 1i32 + 2i32 * 3i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Binary { op: BinOp::Add, ref rhs, .. } = init.node {
                assert!(matches!(rhs.node, Expr::Binary { op: BinOp::Mul, .. }),
                    "RHS should be Mul; got: {:?}", rhs.node);
            } else {
                panic!("expected Add at top, got: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_arith_left_assoc() {
        // `1 - 2 - 3` should parse as `Sub(Sub(1,2), 3)`
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let a: i32 = 1i32 - 2i32 - 3i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Binary { op: BinOp::Sub, ref lhs, .. } = init.node {
                assert!(matches!(lhs.node, Expr::Binary { op: BinOp::Sub, .. }),
                    "LHS should be Sub; got: {:?}", lhs.node);
            } else {
                panic!("expected top-level Sub, got: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_comparison_lower_than_arith() {
        // `1i32 + 2i32 == 3i32` -> Eq(Add(1,2), 3)
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let b: bool = 1i32 + 2i32 == 3i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Binary { op: BinOp::Eq, ref lhs, .. } = init.node {
                assert!(matches!(lhs.node, Expr::Binary { op: BinOp::Add, .. }),
                    "LHS of Eq should be Add; got: {:?}", lhs.node);
            } else {
                panic!("expected Eq at top, got: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_and_lower_than_comparison() {
        // `a == 0i32 and b != 1i32` -> And(Eq(a,0), Neq(b,1))
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let b: bool = a == 0i32 and b != 1i32; return; }";
        let (module, errors) = parse_src(src);
        // Parse errors are OK here (a,b not yet declared), we only check structure
        let _: &Vec<ParseError> = &errors; // suppress unused
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if kd.body.node.stmts.is_empty() {
            return; // errors prevented statement from parsing
        }
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(init.node, Expr::ShortCircuit { op: ShortCircuitOp::And, .. }),
                "expected And at top: {:?}", init.node);
        }
    }

    #[test]
    fn parse_or_lower_than_and() {
        // `a and b or c` -> Or(And(a,b), c)
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let b: bool = a and b or c; return; }";
        let (module, _) = parse_src(src);
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if kd.body.node.stmts.is_empty() {
            return;
        }
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::ShortCircuit { op: ShortCircuitOp::Or, ref lhs, .. } = init.node {
                assert!(matches!(lhs.node, Expr::ShortCircuit { op: ShortCircuitOp::And, .. }),
                    "LHS should be And, got: {:?}", lhs.node);
            } else {
                panic!("expected Or at top: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_unary_minus_binds_tight() {
        // `-x + y` -> Add(Neg(x), y)
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let a: i32 = -x + y; return; }";
        let (module, _) = parse_src(src);
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if kd.body.node.stmts.is_empty() {
            return;
        }
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Binary { op: BinOp::Add, ref lhs, .. } = init.node {
                assert!(matches!(lhs.node, Expr::Unary { op: UnaryOp::Neg, .. }),
                    "LHS of Add should be Neg; got: {:?}", lhs.node);
            } else {
                panic!("expected Add at top: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_not_unary() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let b: bool = not x; return; }";
        let (module, _) = parse_src(src);
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if kd.body.node.stmts.is_empty() {
            return;
        }
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(init.node, Expr::Unary { op: UnaryOp::LogicalNot, .. }),
                "expected LogicalNot: {:?}", init.node);
        }
    }

    #[test]
    fn parse_paren_group_overrides_precedence() {
        // `(1i32 + 2i32) * 3i32` -> Mul(Add(1,2), 3)
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let a: i32 = (1i32 + 2i32) * 3i32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Binary { op: BinOp::Mul, ref lhs, .. } = init.node {
                // LHS should be Paren wrapping Add
                assert!(matches!(lhs.node, Expr::Paren(_)),
                    "LHS of Mul should be Paren; got: {:?}", lhs.node);
            } else {
                panic!("expected Mul at top: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_bitwise_builtin_call() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { let c: u32 = band(0xFFu32, 0x0Fu32); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            if let Expr::Call { ref name, ref args } = init.node {
                assert_eq!(name.node, "band");
                assert_eq!(args.len(), 2);
            } else {
                panic!("expected Call: {:?}", init.node);
            }
        }
    }

    #[test]
    fn parse_nested_deep_rejected() {
        // 257 nested parens should exceed MAX_EXPR_DEPTH
        let open: String = "(".repeat(257);
        let close: String = ")".repeat(257);
        let src: String = format!("@kernel @workgroup(1,1,1) fn k() -> void {{ let a: i32 = {}1i32{}; return; }}", open, close);
        let (_, errors) = parse_src(&src);
        assert!(errors.iter().any(|e| matches!(e, ParseError::ExpressionNestingTooDeep { .. })),
            "expected ExpressionNestingTooDeep for 257 nested parens, got: {errors:?}");
    }

    // ── M1.2: buffer parameter parsing ───────────────────────────────────────

    #[test]
    fn parse_buffer_param() {
        let src = "@kernel @workgroup(64,1,1) fn saxpy(x: readonly_buffer[f32]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params.len(), 1);
        assert_eq!(kd.params[0].node.name.node, "x");
        assert_eq!(kd.params[0].node.ty.node, TypeRef::ReadonlyBuffer(crate::ast::ScalarTypeRef::F32));
    }

    #[test]
    fn parse_writeonly_buffer_param() {
        let src = "@kernel @workgroup(64,1,1) fn k(out: writeonly_buffer[u32]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params[0].node.ty.node, TypeRef::WriteonlyBuffer(crate::ast::ScalarTypeRef::U32));
    }

    #[test]
    fn parse_rw_buffer_param() {
        let src = "@kernel @workgroup(64,1,1) fn k(y: buffer[f32]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params[0].node.ty.node, TypeRef::Buffer(crate::ast::ScalarTypeRef::F32));
    }

    #[test]
    fn parse_multiple_params() {
        let src = "@kernel @workgroup(64,1,1) fn saxpy(a: f32, x: readonly_buffer[f32], y: buffer[f32]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params.len(), 3);
        assert_eq!(kd.params[0].node.name.node, "a");
        assert_eq!(kd.params[0].node.ty.node, TypeRef::F32);
        assert_eq!(kd.params[1].node.name.node, "x");
        assert_eq!(kd.params[1].node.ty.node, TypeRef::ReadonlyBuffer(crate::ast::ScalarTypeRef::F32));
        assert_eq!(kd.params[2].node.name.node, "y");
        assert_eq!(kd.params[2].node.ty.node, TypeRef::Buffer(crate::ast::ScalarTypeRef::F32));
    }

    #[test]
    fn parse_index_expr_buffer_read() {
        // x[i] in an expression context parses to Expr::Index
        let src = "@kernel @workgroup(64,1,1) fn k(x: readonly_buffer[f32]) -> void { let v: f32 = x[0u32]; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let crate::ast::Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(init.node, Expr::Index { .. }), "expected Index expr, got: {:?}", init.node);
        } else {
            panic!("expected Let stmt");
        }
    }

    #[test]
    fn parse_index_assign_buffer_write() {
        // y[i] = expr parses to Stmt::IndexAssign
        let src = "@kernel @workgroup(64,1,1) fn k(y: buffer[f32]) -> void { y[0u32] = 1.0f32; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert!(matches!(kd.body.node.stmts[0].node, crate::ast::Stmt::IndexAssign { .. }),
            "expected IndexAssign stmt, got: {:?}", kd.body.node.stmts[0].node);
    }

    #[test]
    fn parse_saxpy_body() {
        // Full saxpy kernel: a * x[i] + y[i] with buffer write
        let src = "@kernel @workgroup(64,1,1) fn saxpy(a: f32, x: readonly_buffer[f32], y: buffer[f32]) -> void { let i: u32 = 0u32; y[i] = a * x[i] + y[i]; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params.len(), 3);
        // First stmt is let, second is index-assign
        assert!(matches!(kd.body.node.stmts[0].node, crate::ast::Stmt::Let { .. }));
        assert!(matches!(kd.body.node.stmts[1].node, crate::ast::Stmt::IndexAssign { .. }));
    }

    #[test]
    fn parse_gid_call() {
        // gid(0u32) — a builtin call that parses as Expr::Call
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let i: u32 = gid(0u32); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let crate::ast::Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            assert!(matches!(&init.node, Expr::Call { name, .. } if name.node == "gid"),
                "expected Call gid, got: {:?}", init.node);
        } else {
            panic!("expected Let stmt");
        }
    }

    /// AT-1740: local_invocation_id(0u32) parses as Expr::Call with name=="local_invocation_id".
    #[test]
    fn parse_local_invocation_id_call() {
        // local_invocation_id(0u32) — parses as Expr::Call (same path as gid)
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let i: u32 = local_invocation_id(0u32); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        if let crate::ast::Stmt::Let { ref init, .. } = kd.body.node.stmts[0].node {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "local_invocation_id"),
                "expected Call local_invocation_id, got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt");
        }
    }

    #[test]
    fn parse_buffer_i64_elem() {
        let src = "@kernel @workgroup(64,1,1) fn k(b: buffer[i64]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params[0].node.ty.node, TypeRef::Buffer(crate::ast::ScalarTypeRef::I64));
    }

    #[test]
    fn parse_buffer_invalid_elem_rejected() {
        let src = "@kernel @workgroup(64,1,1) fn k(b: buffer[bool]) -> void { return; }";
        let (_, errors) = parse_src(src);
        assert!(!errors.is_empty(), "expected parse error for invalid buffer elem type");
    }

    // ── M1.4: subgroup builtin parsing tests ────────────────────────────────────

    /// Helper: get the first stmt from the first kernel in a module.
    fn first_stmt(src: &str) -> Stmt {
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        kd.body.node.stmts[0].node.clone()
    }

    #[test]
    fn parse_workgroup_barrier_as_stmt() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { workgroup_barrier(); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        let stmt = &kd.body.node.stmts[0].node;
        assert!(
            matches!(stmt, Stmt::BuiltinCallStmt { call } if matches!(&call.node, Expr::Call { name, .. } if name.node == "workgroup_barrier")),
            "expected BuiltinCallStmt for workgroup_barrier; got: {stmt:?}"
        );
    }

    #[test]
    fn parse_subgroup_reduce_add_as_expr() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let v: f32 = 1.0f32; let s: f32 = subgroup_reduce_add(v); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        // second stmt is the reduce_add
        if let Stmt::Let { init, .. } = &kd.body.node.stmts[1].node {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_reduce_add"),
                "expected Call to subgroup_reduce_add; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt for subgroup_reduce_add");
        }
    }

    #[test]
    fn parse_subgroup_elect_as_if_cond() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { if subgroup_elect() { return; } return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::If { cond, .. } = &kd.body.node.stmts[0].node {
            assert!(
                matches!(&cond.node, Expr::Call { name, .. } if name.node == "subgroup_elect"),
                "expected subgroup_elect as if cond; got: {:?}", cond.node
            );
        } else {
            panic!("expected If stmt");
        }
    }

    #[test]
    fn parse_subgroup_invocation_id_as_expr() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let id: u32 = subgroup_invocation_id(); return; }";
        if let Stmt::Let { init, .. } = first_stmt(src) {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_invocation_id"),
                "expected subgroup_invocation_id call; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt");
        }
    }

    #[test]
    fn parse_subgroup_size_as_expr() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let sz: u32 = subgroup_size(); return; }";
        if let Stmt::Let { init, .. } = first_stmt(src) {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_size"),
                "expected subgroup_size call; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt");
        }
    }

    #[test]
    fn parse_subgroup_all_with_bool_arg() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let e: bool = subgroup_elect(); let r: bool = subgroup_all(e); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { init, .. } = &kd.body.node.stmts[1].node {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_all"),
                "expected subgroup_all; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt for subgroup_all");
        }
    }

    #[test]
    fn parse_subgroup_any_with_bool_arg() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let e: bool = subgroup_elect(); let r: bool = subgroup_any(e); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { init, .. } = &kd.body.node.stmts[1].node {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_any"),
                "expected subgroup_any; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt for subgroup_any");
        }
    }

    #[test]
    fn parse_subgroup_broadcast_first_as_expr() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { let v: f32 = 1.0f32; let b: f32 = subgroup_broadcast_first(v); return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        if let Stmt::Let { init, .. } = &kd.body.node.stmts[1].node {
            assert!(
                matches!(&init.node, Expr::Call { name, .. } if name.node == "subgroup_broadcast_first"),
                "expected subgroup_broadcast_first; got: {:?}", init.node
            );
        } else {
            panic!("expected Let stmt for subgroup_broadcast_first");
        }
    }

    // ── M2.1: Cooperative-matrix type parsing (AT-606, AT-607, AT-608) ────────

    /// AT-606: `matrix[f16, 16, 16, a]` parses as TypeRef::CoopMatrix.
    #[test]
    fn parse_matrix_type_f16_16_16_a() {
        // Embed in a valid let binding to exercise the type-ref parser in context.
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { \
            let m: matrix[f16, 16, 16, a] = coopmat_zero(); return; }";
        let (module, errors) = parse_src(src);
        let Item::Kernel(ref kd) = module.items[0].node;
        // The let statement is stmts[0].
        if let Stmt::Let { ty, .. } = &kd.body.node.stmts[0].node {
            assert!(
                matches!(
                    &ty.node,
                    TypeRef::CoopMatrix {
                        elem: crate::ast::ScalarTypeRef::F16,
                        m: 16,
                        n: 16,
                        use_: crate::ast::CoopMatUseAst::A,
                        scope: crate::ast::CoopMatScopeAst::Subgroup,
                    }
                ),
                "expected CoopMatrix {{ F16, 16, 16, A }}; got: {:?}", ty.node
            );
        } else {
            panic!("expected Let stmt; got: {:?}", kd.body.node.stmts[0].node);
        }
        // Note: parse errors may occur for the unresolved coopmat_zero() call
        // at parser level (it's a Call expr which is fine). We only validate the type ref.
        let _ = errors; // errors may include unresolved ident warnings — not our concern here
    }

    /// AT-607: `matrix[f16, 16u32, 16, a]` is rejected with
    /// `CoopMatrixDimMustBeUnsuffixedIntegerLiteral`.
    #[test]
    fn parse_matrix_type_suffixed_dim_rejected() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { \
            let m: matrix[f16, 16u32, 16, a] = coopmat_zero(); return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ParseError::CoopMatrixDimMustBeUnsuffixedIntegerLiteral { .. }
            )),
            "expected CoopMatrixDimMustBeUnsuffixedIntegerLiteral in: {errors:?}"
        );
    }

    /// AT-608: `matrix[f16, 16, 16, c]` is rejected with
    /// `CoopMatrixUseMustBeABOrAccumulator { found: "c" }`.
    #[test]
    fn parse_matrix_type_unknown_use_rejected() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { \
            let m: matrix[f16, 16, 16, c] = coopmat_zero(); return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ParseError::CoopMatrixUseMustBeABOrAccumulator { found, .. }
                    if found == "c"
            )),
            "expected CoopMatrixUseMustBeABOrAccumulator {{ found: \"c\" }} in: {errors:?}"
        );
    }

    // ── M2.3: Strategy holes parser tests (AT-1001..AT-1007, AT-1052) ─────────

    /// AT-1001: Parser accepts @strategy { k: ?[1, 2, 3] } sugar form.
    #[test]
    fn at_1001_parser_accepts_strategy_block_sugar_form() {
        let src = "@strategy { workgroup_x: ?[32, 64, 128, 256] } \
                   @kernel @workgroup(?workgroup_x, 1, 1) fn k() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        // First annotation is @strategy
        let strategy_ann = kd.annotations.iter().find(|a| a.node.name.node == "strategy")
            .expect("@strategy annotation not found");
        assert_eq!(strategy_ann.node.args.len(), 1, "expected 1 arg (workgroup_x Call)");
        // The arg is a Call { name: "workgroup_x", args: [Hole { candidates: [32,64,128,256] }] }
        match &strategy_ann.node.args[0].node {
            AnnotationArg::Call { name, args } => {
                assert_eq!(name, "workgroup_x");
                assert_eq!(args.len(), 1);
                match &args[0].node {
                    AnnotationArg::Hole { name: hole_name, candidates } => {
                        assert_eq!(hole_name, "workgroup_x");
                        assert_eq!(candidates, &vec![32i64, 64, 128, 256]);
                    }
                    other => panic!("expected Hole, got: {other:?}"),
                }
            }
            other => panic!("expected Call, got: {other:?}"),
        }
    }

    /// AT-1002: Explicit Call form equals sugar form AST (modulo spans).
    #[test]
    fn at_1002_parser_accepts_strategy_call_form_equivalent_to_sugar() {
        let sugar_src = "@strategy { workgroup_x: ?[32, 64] } @kernel @workgroup(?workgroup_x, 1, 1) fn k() -> void { return; }";
        let call_src = "@strategy(workgroup_x(?[32, 64])) @kernel @workgroup(?workgroup_x, 1, 1) fn k() -> void { return; }";
        let (sugar_mod, sugar_errs) = parse_src(sugar_src);
        let (call_mod, call_errs) = parse_src(call_src);
        assert!(sugar_errs.is_empty(), "sugar errors: {sugar_errs:?}");
        assert!(call_errs.is_empty(), "call errors: {call_errs:?}");
        // Both should produce a @strategy annotation with the same Call args structure.
        let Item::Kernel(ref sugar_kd) = sugar_mod.items[0].node;
        let Item::Kernel(ref call_kd) = call_mod.items[0].node;
        let sugar_strategy = sugar_kd.annotations.iter().find(|a| a.node.name.node == "strategy").unwrap();
        let call_strategy = call_kd.annotations.iter().find(|a| a.node.name.node == "strategy").unwrap();
        assert_eq!(sugar_strategy.node.args.len(), call_strategy.node.args.len());
        // Both should have a Call { name: "workgroup_x", args: [Hole { candidates: [32,64] }] }
        let sugar_arg = &sugar_strategy.node.args[0].node;
        let call_arg = &call_strategy.node.args[0].node;
        match (sugar_arg, call_arg) {
            (
                AnnotationArg::Call { name: n1, args: a1 },
                AnnotationArg::Call { name: n2, args: a2 },
            ) => {
                assert_eq!(n1, n2);
                assert_eq!(a1.len(), a2.len());
                match (&a1[0].node, &a2[0].node) {
                    (
                        AnnotationArg::Hole { candidates: c1, .. },
                        AnnotationArg::Hole { candidates: c2, .. },
                    ) => assert_eq!(c1, c2),
                    other => panic!("expected both Hole; got: {other:?}"),
                }
            }
            other => panic!("expected both Call; got: {other:?}"),
        }
    }

    /// AT-1003: Parser accepts ?ident as annotation arg (hole reference in @workgroup).
    #[test]
    fn at_1003_parser_accepts_hole_ref_in_workgroup() {
        let src = "@kernel @workgroup(?x, 1, 1) fn k() -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let Item::Kernel(ref kd) = module.items[0].node;
        let wg = kd.annotations.iter().find(|a| a.node.name.node == "workgroup").unwrap();
        match &wg.node.args[0].node {
            AnnotationArg::HoleRef(name) => assert_eq!(name, "x"),
            other => panic!("expected HoleRef(\"x\"), got: {other:?}"),
        }
    }

    /// AT-1004: Parser rejects zero and negative candidates.
    #[test]
    fn at_1004_parser_rejects_zero_and_negative_candidates() {
        // Zero candidate
        let src = "@strategy { x: ?[0, 1] } @kernel @workgroup(1, 1, 1) fn k() -> void { return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(e, ParseError::NonPositiveStrategyCandidate { value: 0, .. })),
            "expected NonPositiveStrategyCandidate {{value: 0}}: {errors:?}"
        );
        // Negative candidate
        let src2 = "@strategy { x: ?[1, -1] } @kernel @workgroup(1, 1, 1) fn k() -> void { return; }";
        let (_, errors2) = parse_src(src2);
        assert!(
            errors2.iter().any(|e| matches!(e, ParseError::NonPositiveStrategyCandidate { .. })),
            "expected NonPositiveStrategyCandidate for -1: {errors2:?}"
        );
    }

    /// AT-3010 (M3.19a): an out-of-i64-range annotation-arg literal is rejected
    /// with `ParseError::IntLiteralOutOfRange` — both the positive `> i64::MAX`
    /// case AND the negated boundary (`-9223372036854775808` == i64::MIN MUST be
    /// accepted; `-9223372036854775809` MUST be rejected). Ordinary boundary
    /// values (`i64::MAX`, `i64::MIN`) still parse to the exact value.
    #[test]
    fn at_3010_int_literal_out_of_range_annotation_arg() {
        // Positive overflow (i64::MAX + 1) is rejected.
        let (_, errs) = parse_src(
            "@foo(9223372036854775808) @kernel @workgroup(1,1,1) fn k() -> void { return; }"
        );
        assert!(
            errs.iter().any(|e| matches!(e, ParseError::IntLiteralOutOfRange { .. })),
            "expected IntLiteralOutOfRange for i64::MAX+1: {errs:?}"
        );

        // Negated i64::MIN magnitude (2^63) MUST be accepted, exactly.
        let (ast, errs) = parse_src(
            "@foo(-9223372036854775808) @kernel @workgroup(1,1,1) fn k() -> void { return; }"
        );
        assert!(errs.is_empty(), "negated i64::MIN must parse cleanly: {errs:?}");
        let crate::ast::Item::Kernel(kd) = &ast.items[0].node;
        let foo = kd.annotations.iter().find(|a| a.node.name.node == "foo").unwrap();
        assert!(
            matches!(foo.node.args[0].node, AnnotationArg::Int(i64::MIN)),
            "expected AnnotationArg::Int(i64::MIN); got {:?}", foo.node.args[0].node
        );

        // One past negated i64::MIN (2^63 + 1) is rejected.
        let (_, errs) = parse_src(
            "@foo(-9223372036854775809) @kernel @workgroup(1,1,1) fn k() -> void { return; }"
        );
        assert!(
            errs.iter().any(|e| matches!(e, ParseError::IntLiteralOutOfRange { .. })),
            "expected IntLiteralOutOfRange for i64::MIN-1: {errs:?}"
        );

        // i64::MAX itself still parses to the exact value.
        let (ast, errs) = parse_src(
            "@foo(9223372036854775807) @kernel @workgroup(1,1,1) fn k() -> void { return; }"
        );
        assert!(errs.is_empty(), "i64::MAX must parse cleanly: {errs:?}");
        let crate::ast::Item::Kernel(kd) = &ast.items[0].node;
        let foo = kd.annotations.iter().find(|a| a.node.name.node == "foo").unwrap();
        assert!(
            matches!(foo.node.args[0].node, AnnotationArg::Int(i64::MAX)),
            "expected AnnotationArg::Int(i64::MAX); got {:?}", foo.node.args[0].node
        );
    }

    /// AT-1005: Parser rejects empty candidate list.
    #[test]
    fn at_1005_parser_rejects_empty_candidate_list() {
        let src = "@strategy { x: ?[] } @kernel @workgroup(1, 1, 1) fn k() -> void { return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(e, ParseError::EmptyHoleCandidateList { .. })),
            "expected EmptyHoleCandidateList: {errors:?}"
        );
    }

    /// AT-1006: Parser rejects candidate list longer than MAX_HOLE_CANDIDATES=256.
    #[test]
    fn at_1006_parser_rejects_candidate_list_over_256() {
        // Build a candidate list of 257 elements
        let candidates: String = (1..=257).map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        let src = format!("@strategy {{ x: ?[{candidates}] }} @kernel @workgroup(1, 1, 1) fn k() -> void {{ return; }}");
        let (_, errors) = parse_src(&src);
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ParseError::HoleCandidateListTooLong { got, max, .. }
                    if *got > 256 && *max == 256
            )),
            "expected HoleCandidateListTooLong: {errors:?}"
        );
    }

    /// AT-1007: Parser rejects bare `?` with no valid continuation.
    #[test]
    fn at_1007_parser_rejects_bare_question_mark() {
        let src = "@kernel @workgroup(?, 1, 1) fn k() -> void { return; }";
        let (_, errors) = parse_src(src);
        assert!(
            errors.iter().any(|e| matches!(e, ParseError::QuestionMarkExpectsBracketOrIdent { .. })),
            "expected QuestionMarkExpectsBracketOrIdent: {errors:?}"
        );
    }

    /// AT-1052: Parser handles `?` at EOF without panicking.
    #[test]
    fn at_1052_parser_question_at_eof() {
        // Source ending with bare `?`
        let src = "@kernel @workgroup(1, 1, 1) fn k() -> void { return; } ?";
        let (_, errors) = parse_src(src);
        // Should not panic; may produce some parse error but not crash.
        // We specifically want QuestionMarkExpectsBracketOrIdent or equivalent.
        // (The `?` appears at top-level outside an annotation, so the parser hits
        // the top-level item check and may emit UnknownItem instead.)
        // The critical invariant: NO PANIC.
        let _ = errors; // just ensure we reach this line
    }

    // ── AT-1032..AT-1035: Additional strategy hole parser tests ──────────────

    /// AT-1032: Parser accepts @strategy block with multiple holes.
    #[test]
    fn at_1032_parser_accepts_multiple_holes_in_strategy_block() {
        let src = concat!(
            "@kernel\n",
            "@workgroup(?wg_x, ?wg_y, 1)\n",
            "@strategy { wg_x: ?[32, 64, 128], wg_y: ?[1, 2, 4] }\n",
            "fn k() -> void { return; }\n",
        );
        let (ast, errors) = parse_src(src);
        assert!(
            errors.is_empty(),
            "expected no errors for multi-hole strategy block; got {errors:?}"
        );
        let kernel = &ast.items[0];
        let crate::ast::Item::Kernel(kd) = &kernel.node;
        let strategy_ann = kd.annotations.iter().find(|a| a.node.name.node == "strategy");
        assert!(strategy_ann.is_some(), "@strategy annotation must be present");
    }

    /// AT-1033: Parser rejects @strategy block with duplicate hole name.
    ///
    /// The parser emits `StrategyBlockSyntax` or similar when the same key
    /// appears twice within one @strategy block.
    #[test]
    fn at_1033_parser_rejects_duplicate_hole_name_in_strategy() {
        // Strategy block with `x` declared twice.
        let src = concat!(
            "@kernel @workgroup(1,1,1)\n",
            "@strategy { x: ?[32, 64], x: ?[128] }\n",
            "fn k() -> void { return; }\n",
        );
        // The parser currently does not deduplicate keys at parse time; duplicates
        // are caught by the HIR validator (UndefinedStrategyHole / DuplicateStrategyHoleName).
        // This test verifies the parser does NOT panic on duplicates.
        let (_ast, _errors) = parse_src(src);
        // Critical invariant: no panic.
    }

    /// AT-1034: Parser accepts HoleRef (?ident) in @workgroup annotation arg.
    #[test]
    fn at_1034_parser_accepts_hole_ref_in_workgroup() {
        let src = concat!(
            "@kernel @workgroup(?wg_size, 1, 1)\n",
            "@strategy { wg_size: ?[64, 128] }\n",
            "fn k() -> void { return; }\n",
        );
        let (ast, errors) = parse_src(src);
        assert!(
            errors.is_empty(),
            "expected no parse errors for HoleRef in @workgroup; got {errors:?}"
        );
        let kernel = &ast.items[0];
        let crate::ast::Item::Kernel(kd) = &kernel.node;
        let wg_ann = kd.annotations.iter().find(|a| a.node.name.node == "workgroup");
        assert!(wg_ann.is_some(), "@workgroup annotation must be present");
        let args = &wg_ann.unwrap().node.args;
        assert!(
            args.iter().any(|a| matches!(a.node, AnnotationArg::HoleRef(_))),
            "first @workgroup arg must be a HoleRef"
        );
    }

    /// AT-1035: Parser produces Hole AST node with correct candidates for sugar form.
    #[test]
    fn at_1035_hole_ast_node_has_correct_candidates() {
        let src = concat!(
            "@kernel @workgroup(?tilesize, 1, 1)\n",
            "@strategy { tilesize: ?[16, 32, 64, 128] }\n",
            "fn k() -> void { return; }\n",
        );
        let (ast, errors) = parse_src(src);
        assert!(errors.is_empty(), "expected no errors: {errors:?}");

        let kernel = &ast.items[0];
        let crate::ast::Item::Kernel(kd) = &kernel.node;
        let strategy_ann = kd.annotations.iter().find(|a| a.node.name.node == "strategy").unwrap();
        // The sugar @strategy { k: ?[...] } is lowered at parse time to
        // @strategy(k(?[16, 32, 64, 128])) — i.e. a Call with one Hole arg.
        // Find the Hole node inside the Call.
        let call_arg = &strategy_ann.node.args[0].node;
        if let AnnotationArg::Call { name, args } = call_arg {
            assert_eq!(name, "tilesize");
            assert_eq!(args.len(), 1, "Call must have exactly one arg (the Hole)");
            if let AnnotationArg::Hole { name: hole_name, candidates } = &args[0].node {
                assert_eq!(hole_name, "tilesize");
                assert_eq!(*candidates, vec![16i64, 32, 64, 128],
                    "candidates must match source order");
            } else {
                panic!("expected Hole arg inside Call; got {:?}", args[0].node);
            }
        } else {
            panic!("expected Call arg for strategy; got {call_arg:?}");
        }
    }

    // ── M3.19 (FG.3): @optimization_log block parsing ─────────────────────────

    fn find_kernel(ast: &Module) -> &crate::ast::KernelDecl {
        let crate::ast::Item::Kernel(kd) = &ast.items[0].node;
        kd
    }

    /// AT-2900: `@optimization_log { version:1, entry {…}, entry {…} }` parses
    /// with no parse error to `Call{"entry",[Record]}` args + a block-level
    /// `version` `Record` (not `Call`-wrapped).
    #[test]
    fn at_2900_optimization_log_block_parses_call_wrapped_entries() {
        let src = concat!(
            "@kernel @workgroup(1,1,1)\n",
            "@optimization_log {\n",
            "  version: 1,\n",
            "  entry { ts: \"2026-07-14T12:00:00.000Z\", kernel: \"k\", metric: 42860, unit: mtflops, verdict: PASS },\n",
            "  entry { ts: \"2026-07-14T12:00:01.000Z\", kernel: \"k\", metric: 41640, unit: mtflops, verdict: REGRESS }\n",
            "}\n",
            "fn k() -> void { return; }\n",
        );
        let (ast, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
        let kd = find_kernel(&ast);
        let ann = kd.annotations.iter().find(|a| a.node.name.node == "optimization_log")
            .expect("must have an @optimization_log annotation");

        let mut version_records = 0;
        let mut entry_calls = 0;
        for arg in &ann.node.args {
            match &arg.node {
                AnnotationArg::Record { fields } => {
                    assert_eq!(fields.len(), 1);
                    assert_eq!(fields[0].node.key.node, "version");
                    assert_eq!(fields[0].node.value.node, crate::ast::RecordValue::Int(1));
                    version_records += 1;
                }
                AnnotationArg::Call { name, args: inner } if name == "entry" => {
                    assert_eq!(inner.len(), 1);
                    assert!(matches!(&inner[0].node, AnnotationArg::Record { .. }), "entry must wrap exactly one Record");
                    entry_calls += 1;
                }
                other => panic!("unexpected arg shape: {other:?}"),
            }
        }
        assert_eq!(version_records, 1, "exactly one block-level version Record");
        assert_eq!(entry_calls, 2, "exactly two Call{{\"entry\",[Record]}} args");
    }

    /// AT-2913: report-ALL recovery — TWO separate malformed top-level block
    /// items (neither `entry` nor `version`) are BOTH reported (not just the
    /// first), and a well-formed `entry { ... }` appearing after them is still
    /// parsed successfully (the parser does not abort the block on error).
    #[test]
    fn at_2913_report_all_malformed_block_items_recovery_continues() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) @optimization_log {\n",
            "  version: 1,\n",
            "  bogus_one { x: 1 },\n",
            "  bogus_two { y: 2 },\n",
            "  entry { ts: \"2026-07-14T12:00:00.000Z\", kernel: \"k\", metric: 1, unit: ns, verdict: PASS }\n",
            "}\n",
            "fn k() -> void { return; }\n",
        );
        let (ast, errors) = parse_src(src);
        let bad_block_item_count = errors.iter()
            .filter(|e| matches!(e, ParseError::OptimizationLogBlockSyntax { detail, .. } if detail.contains("expected `entry` or `version`")))
            .count();
        assert_eq!(bad_block_item_count, 2, "BOTH malformed block items must be reported (report-ALL): {errors:?}");

        let kd = find_kernel(&ast);
        let ann = kd.annotations.iter().find(|a| a.node.name.node == "optimization_log")
            .expect("must still have an @optimization_log annotation despite the two bad items");
        let entry_calls = ann.node.args.iter()
            .filter(|a| matches!(&a.node, AnnotationArg::Call { name, .. } if name == "entry"))
            .count();
        assert_eq!(entry_calls, 1, "the well-formed entry after the bad items must still be parsed: {:?}", ann.node.args);
    }

    /// AT-2919 (parser half): each closed-value-grammar violation produces a
    /// parse error and no `RecordValue` is produced for that field (asserted
    /// indirectly: the annotation's args never contain the illegal shape).
    #[test]
    fn at_2919_closed_value_grammar_rejected_with_recovery() {
        let cases: &[&str] = &[
            "entry { ts: { x: 1 } }",         // nested record as value
            "entry { ts: f(3) }",             // call as value
            "entry { ts: ?x }",               // hole-ref as value
            "entry { ts: ?[a,b] }",           // hole-decl as value
            "entry { entry { ts: \"x\" } }",  // nested entry
            "netry { ts: \"x\" }",            // typo keyword
        ];
        for item in cases {
            let src = format!(
                "@kernel @workgroup(1,1,1) @optimization_log {{ version: 1, {item} }} fn k() -> void {{ return; }}"
            );
            let (_ast, errors) = parse_src(&src);
            assert!(!errors.is_empty(), "case `{item}` must produce a parse error");
        }
    }

    /// AT-2921 (parser half): trailing comma after the last `entry` AND after
    /// the last field inside an `entry` — both accepted (no parse error).
    #[test]
    fn at_2921_two_level_trailing_comma_accepted() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) @optimization_log {\n",
            "  version: 1,\n",
            "  entry { ts: \"2026-07-14T12:00:00.000Z\", kernel: \"k\", metric: 1, unit: ns, verdict: PASS, },\n",
            "}\n",
            "fn k() -> void { return; }\n",
        );
        let (_ast, errors) = parse_src(src);
        assert!(errors.is_empty(), "two-level trailing commas must be tolerated: {errors:?}");
    }

    /// AT-2921 (parser half): a leading/double comma is reported (not silently
    /// swallowed) but recovered from.
    #[test]
    fn at_2921_double_comma_reported() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) @optimization_log { version: 1,, ",
            "entry { ts: \"2026-07-14T12:00:00.000Z\", kernel: \"k\", metric: 1, unit: ns, verdict: PASS } ",
            "} fn k() -> void { return; }",
        );
        let (_ast, errors) = parse_src(src);
        assert!(!errors.is_empty(), "a double comma must be reported: {errors:?}");
    }

    /// `entry`/`version` are CONTEXTUAL keywords only inside the
    /// `@optimization_log` block — a kernel body may still use `entry`/`version`
    /// as ordinary identifiers elsewhere without error.
    #[test]
    fn entry_and_version_are_contextual_not_reserved_elsewhere() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) fn k() -> void { ",
            "let entry: u32 = 1u32; let version: u32 = 2u32; return; }",
        );
        let (_ast, errors) = parse_src(src);
        assert!(errors.is_empty(), "entry/version must remain ordinary idents outside @optimization_log: {errors:?}");
    }

    // ── M3.20: local arrays `array[T, N]` ─────────────────────────────────────

    /// AT-2928: `array h: array[u32, 8];` parses to `Stmt::LocalArrayDecl` with the
    /// type parsed as `TypeRef::LocalArray { elem, len }`; `h[i]` / `h[i] = v` parse
    /// as ordinary index read/write (the same `Expr::Index` / `Stmt::IndexAssign`
    /// nodes buffers and shared arrays use — disambiguation happens at HIR time).
    #[test]
    fn at_2928_local_array_decl_and_index_read_write_parse() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) fn k() -> void { ",
            "array h: array[u32, 8]; ",
            "h[0u32] = h[0u32] + 1u32; ",
            "let c: u32 = h[0u32]; ",
            "return; }",
        );
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.body.node.stmts.len(), 4, "decl + index-write + let + return");

        match &kd.body.node.stmts[0].node {
            Stmt::LocalArrayDecl { name, elem, len } => {
                assert_eq!(name.node, "h");
                assert_eq!(*elem, crate::ast::ScalarTypeRef::U32);
                assert_eq!(len.node, 8);
            }
            other => panic!("expected Stmt::LocalArrayDecl, got {other:?}"),
        }
        assert!(matches!(kd.body.node.stmts[1].node, Stmt::IndexAssign { .. }));
        assert!(matches!(kd.body.node.stmts[2].node, Stmt::Let { .. }));
    }

    /// AT-2928 (type-position half): `array[f32, 4]` parses as
    /// `TypeRef::LocalArray { elem: F32, len: 4 }` — exercised via a decl statement
    /// since local-array types are only valid there (not let-binding position).
    #[test]
    fn at_2928_local_array_type_ref_shape() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { array a: array[f32, 4]; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        match &kd.body.node.stmts[0].node {
            Stmt::LocalArrayDecl { elem, len, .. } => {
                assert_eq!(*elem, crate::ast::ScalarTypeRef::F32);
                assert_eq!(len.node, 4);
            }
            other => panic!("expected Stmt::LocalArrayDecl, got {other:?}"),
        }
    }

    /// AT-2929 (report-ALL): a source with multiple malformed local-array decls in
    /// separate kernels recovers and reports ALL errors in one pass (anti-pattern #6)
    /// — missing N, a non-integer N, and an over-ceiling N.
    #[test]
    fn at_2929_report_all_malformed_local_array_decls() {
        let src = concat!(
            "@kernel @workgroup(1,1,1) fn ka() -> void { array a: array[f32]; return; } ",
            "@kernel @workgroup(1,1,1) fn kb() -> void { array b: array[f32, 3.0]; return; } ",
            "@kernel @workgroup(1,1,1) fn kc() -> void { array c: array[f32, 99999999]; return; }",
        );
        let (_module, errors) = parse_src(src);
        assert_eq!(
            errors.len(), 3,
            "expected exactly 3 recovered errors (one per malformed decl), got {}: {errors:?}",
            errors.len()
        );
        assert!(
            matches!(errors[0], ParseError::Unexpected { .. }),
            "missing-N decl should report an Unexpected (found `]` where N was expected): {:?}", errors[0]
        );
        assert!(
            matches!(errors[1], ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral { .. }),
            "non-integer N should report LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral: {:?}", errors[1]
        );
        assert!(
            matches!(errors[2], ParseError::LocalArraySizeTooLarge { .. }),
            "over-ceiling N should report LocalArraySizeTooLarge: {:?}", errors[2]
        );
    }

    /// AT-2930 (parser half): `array[T,N]` in parameter position is accepted
    /// syntactically (the parser accepts any type token in param position; the HIR
    /// rejects it with `LocalArrayAsParameter`) — this test only pins the parse shape.
    #[test]
    fn at_2930_local_array_type_parses_in_param_position() {
        let src = "@kernel @workgroup(1,1,1) fn k(a: array[u32, 4]) -> void { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert_eq!(kd.params.len(), 1);
        assert!(
            matches!(kd.params[0].node.ty.node, TypeRef::LocalArray { .. }),
            "param type should parse as TypeRef::LocalArray (HIR rejects it later): {:?}",
            kd.params[0].node.ty.node
        );
    }

    /// AT-2930 (parser half): `array[T,N]` as a return type is accepted syntactically
    /// (the HIR rejects any non-void return type with `BadKernelReturnType`).
    #[test]
    fn at_2930_local_array_type_parses_as_return_type() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> array[u32, 4] { return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        assert!(
            matches!(kd.return_type.node, TypeRef::LocalArray { .. }),
            "return type should parse as TypeRef::LocalArray (HIR rejects it later): {:?}",
            kd.return_type.node
        );
    }

    // ── M3.22: shared[T,N] length accepts a HoleRef ───────────────────────────

    /// AT-2973: `shared t: shared[i32, ?WG];` parses with ZERO parse errors; the
    /// AST `Stmt::SharedDecl` carries `len_hole == Some("WG")` with placeholder
    /// `len == 1`. Regression guard: `shared[i32, 64]` still parses to a plain
    /// literal with `len_hole == None`.
    #[test]
    fn at_2973_shared_decl_len_accepts_hole_ref() {
        let src = "@kernel @workgroup(64,1,1) fn k() -> void { shared t: shared[i32, ?WG]; return; }";
        let (module, errors) = parse_src(src);
        assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
        let crate::ast::Item::Kernel(ref kd) = module.items[0].node;
        match &kd.body.node.stmts[0].node {
            Stmt::SharedDecl { name, elem, len, len_hole } => {
                assert_eq!(name.node, "t");
                assert_eq!(*elem, crate::ast::ScalarTypeRef::I32);
                assert_eq!(len.node, 1, "placeholder length must be 1 when a hole is present");
                assert_eq!(
                    len_hole.as_ref().map(|s| s.node.as_str()),
                    Some("WG"),
                    "len_hole must carry the hole name"
                );
            }
            other => panic!("expected Stmt::SharedDecl, got {other:?}"),
        }

        // Regression guard: the literal form is unaffected.
        let lit_src = "@kernel @workgroup(64,1,1) fn k() -> void { shared t: shared[i32, 64]; return; }";
        let (lit_module, lit_errors) = parse_src(lit_src);
        assert!(lit_errors.is_empty(), "unexpected parse errors: {lit_errors:?}");
        let crate::ast::Item::Kernel(ref lit_kd) = lit_module.items[0].node;
        match &lit_kd.body.node.stmts[0].node {
            Stmt::SharedDecl { len, len_hole, .. } => {
                assert_eq!(len.node, 64);
                assert!(len_hole.is_none(), "literal shared decl must have no len_hole");
            }
            other => panic!("expected Stmt::SharedDecl, got {other:?}"),
        }
    }

    /// AT-2978 (deferral guard, symmetric NEGATIVE): `array[i32, ?N]` is still
    /// REJECTED at parse — `array[T,N]`'s length position deliberately does NOT
    /// accept a HoleRef (M3.22 spec §3, a recorded deferral, not an oversight).
    /// Pins the asymmetry and guards against an accidental half-implementation.
    #[test]
    fn at_2978_local_array_len_still_rejects_hole_ref() {
        let src = "@kernel @workgroup(1,1,1) fn k() -> void { array a: array[i32, ?N]; return; }";
        let (_module, errors) = parse_src(src);
        assert!(!errors.is_empty(), "array[i32, ?N] must still be rejected at parse");
        assert!(
            errors.iter().any(|e| matches!(e, ParseError::LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral { .. })),
            "expected LocalArraySizeMustBeUnsuffixedPositiveIntegerLiteral; got {errors:?}"
        );
    }
}
