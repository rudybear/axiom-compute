//! Constant-expression folding for `@workgroup` arguments and `for` steps (CU2 fix round,
//! design §8.4).
//!
//! One function, [`fold_const_expr`], is used by every path: the textual path (holes already
//! substituted, the `hole` callback returns `None`), the HIR-level path of `axc optimize`
//! (`resolve_single_variant`, the callback reads the variant's assignment by hole name) and the
//! `for`-step site of the typechecker (which converts its `Expr` chain to a [`ConstExpr`] first).
//!
//! Rules: evaluation is LEFT TO RIGHT with checked arithmetic; every operand and every
//! intermediate is at most `u32::MAX`; a negative term, a zero result and a division by zero are
//! `OutOfRange`; a division with a remainder is `NonExactDivision`, so `?lr / 32` is a checked
//! statement that LR is a multiple of 32; a suffix must be absent or `u32`.

use axc_lexer::IntSuffix;
pub use axc_parser::ast::{ConstExpr, ConstOp, ConstTerm};

/// Why a term or the result is out of range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstRangeReason {
    /// A negative literal or hole value.
    Negative,
    /// The final value is 0.
    Zero,
    /// A division by 0.
    DivByZero,
    /// An operand or an intermediate exceeds `u32::MAX`.
    Overflow,
}

/// Why a constant expression cannot be folded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConstExprError {
    #[error("NonExactDivision: {lhs} / {rhs} leaves a remainder")]
    NonExactDivision { lhs: u64, rhs: u64 },
    #[error("OutOfRange: {what:?}")]
    OutOfRange { what: ConstRangeReason },
    #[error("UnresolvedHole: `?{name}` has no value")]
    UnresolvedHole { name: String },
    #[error("BadSuffix: the suffix `{suffix}` is not `u32`")]
    BadSuffix { suffix: String },
}

fn suffix_name(s: IntSuffix) -> &'static str {
    match s {
        IntSuffix::I8 => "i8",
        IntSuffix::I16 => "i16",
        IntSuffix::I32 => "i32",
        IntSuffix::I64 => "i64",
        IntSuffix::U8 => "u8",
        IntSuffix::U16 => "u16",
        IntSuffix::U32 => "u32",
        IntSuffix::U64 => "u64",
    }
}

fn range(what: ConstRangeReason) -> ConstExprError {
    ConstExprError::OutOfRange { what }
}

fn checked_u32(v: i128) -> Result<u32, ConstExprError> {
    if v < 0 {
        Err(range(ConstRangeReason::Negative))
    } else {
        u32::try_from(v).map_err(|_| range(ConstRangeReason::Overflow))
    }
}

fn term_value(t: &ConstTerm, hole: &dyn Fn(&str) -> Option<i64>) -> Result<u32, ConstExprError> {
    match t {
        ConstTerm::Int { value, suffix } => {
            if let Some(s) = suffix {
                if *s != IntSuffix::U32 {
                    return Err(ConstExprError::BadSuffix { suffix: suffix_name(*s).to_owned() });
                }
            }
            checked_u32(*value)
        }
        ConstTerm::Hole { name } => match hole(name) {
            None => Err(ConstExprError::UnresolvedHole { name: name.clone() }),
            Some(v) => checked_u32(i128::from(v)),
        },
    }
}

/// Fold `e` to a `u32`. `hole` gives the value of `?name` (`None` = unresolved).
pub fn fold_const_expr(e: &ConstExpr, hole: &dyn Fn(&str) -> Option<i64>) -> Result<u32, ConstExprError> {
    let mut acc: u32 = term_value(&e.first, hole)?;
    for (op, t) in &e.rest {
        let v: u32 = term_value(t, hole)?;
        acc = match op {
            ConstOp::Mul => acc.checked_mul(v).ok_or_else(|| range(ConstRangeReason::Overflow))?,
            ConstOp::Div => {
                if v == 0 {
                    return Err(range(ConstRangeReason::DivByZero));
                }
                if !acc.is_multiple_of(v) {
                    return Err(ConstExprError::NonExactDivision { lhs: u64::from(acc), rhs: u64::from(v) });
                }
                acc / v
            }
        };
    }
    if acc == 0 {
        return Err(range(ConstRangeReason::Zero));
    }
    Ok(acc)
}

/// True when `e` mentions a `?hole`.
pub fn const_expr_has_holes(e: &ConstExpr) -> bool {
    matches!(e.first, ConstTerm::Hole { .. }) || e.rest.iter().any(|(_, t)| matches!(t, ConstTerm::Hole { .. }))
}

/// Every hole name `e` mentions, in order of appearance.
pub fn const_expr_hole_names(e: &ConstExpr) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    if let ConstTerm::Hole { name } = &e.first {
        out.push(name);
    }
    for (_, t) in &e.rest {
        if let ConstTerm::Hole { name } = t {
            out.push(name);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int(v: i128) -> ConstTerm {
        ConstTerm::Int { value: v, suffix: None }
    }
    fn expr(first: ConstTerm, rest: Vec<(ConstOp, ConstTerm)>) -> ConstExpr {
        ConstExpr { first, rest }
    }
    fn none(_: &str) -> Option<i64> {
        None
    }

    #[test]
    fn folds_left_to_right() {
        // 8 / 4 * 2 = (8 / 4) * 2 = 4
        let e = expr(int(8), vec![(ConstOp::Div, int(4)), (ConstOp::Mul, int(2))]);
        assert_eq!(fold_const_expr(&e, &none), Ok(4));
        // 16 / 3 * 3 is NOT 16: the division comes first and leaves a remainder.
        let e = expr(int(16), vec![(ConstOp::Div, int(3)), (ConstOp::Mul, int(3))]);
        assert_eq!(fold_const_expr(&e, &none), Err(ConstExprError::NonExactDivision { lhs: 16, rhs: 3 }));
    }

    #[test]
    fn each_error_case() {
        let big = i128::from(u32::MAX);
        assert_eq!(
            fold_const_expr(&expr(int(big), vec![(ConstOp::Mul, int(big)), (ConstOp::Mul, int(2))]), &none),
            Err(range(ConstRangeReason::Overflow)),
            "4294967295 * 4294967295 * 2 overflows without a panic"
        );
        assert_eq!(fold_const_expr(&expr(int(big + 1), vec![]), &none), Err(range(ConstRangeReason::Overflow)));
        assert_eq!(fold_const_expr(&expr(int(-64), vec![]), &none), Err(range(ConstRangeReason::Negative)));
        assert_eq!(fold_const_expr(&expr(int(0), vec![]), &none), Err(range(ConstRangeReason::Zero)));
        assert_eq!(fold_const_expr(&expr(int(4), vec![(ConstOp::Div, int(0))]), &none), Err(range(ConstRangeReason::DivByZero)));
        assert_eq!(
            fold_const_expr(&expr(ConstTerm::Hole { name: "lr".into() }, vec![]), &none),
            Err(ConstExprError::UnresolvedHole { name: "lr".into() })
        );
        let h = |n: &str| if n == "neg" { Some(-4_i64) } else { Some(64) };
        assert_eq!(fold_const_expr(&expr(ConstTerm::Hole { name: "neg".into() }, vec![]), &h), Err(range(ConstRangeReason::Negative)));
        assert_eq!(fold_const_expr(&expr(ConstTerm::Hole { name: "a".into() }, vec![(ConstOp::Div, int(32))]), &h), Ok(2));
        let h2 = |_: &str| Some(4_294_967_360_i64);
        assert_eq!(fold_const_expr(&expr(ConstTerm::Hole { name: "a".into() }, vec![]), &h2), Err(range(ConstRangeReason::Overflow)));
    }

    #[test]
    fn suffix_must_be_absent_or_u32() {
        let u = ConstTerm::Int { value: 8, suffix: Some(IntSuffix::U32) };
        let i = ConstTerm::Int { value: 2, suffix: Some(IntSuffix::I32) };
        assert_eq!(fold_const_expr(&expr(u.clone(), vec![(ConstOp::Mul, int(2))]), &none), Ok(16));
        assert_eq!(
            fold_const_expr(&expr(u, vec![(ConstOp::Mul, i)]), &none),
            Err(ConstExprError::BadSuffix { suffix: "i32".into() })
        );
    }
}
