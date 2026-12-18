//! HIR data types for the explicit scalar conversion builtins.
//!
//! The language has no implicit conversions (anti-pattern #1) and no generic `as`
//! operator, so every scalar conversion is a named builtin whose source and result
//! types are fixed by its name: `<to>_from_<from>(x)`. This module is pure HIR data
//! (no type-checking logic, no codegen dependency), laid out like `q4_0.rs` and
//! `ext_inst.rs`.
//!
//! | builtin            | SPIR-V op        | semantics                                   |
//! |--------------------|------------------|---------------------------------------------|
//! | `f32_from_f16(x)`  | `OpFConvert`     | exact widening                              |
//! | `f32_from_i32(x)`  | `OpConvertSToF`  | exact for \|x\| <= 2^24; see below            |
//! | `i32_from_f32(x)`  | `OpConvertFToS`  | truncate toward zero; see below             |
//! | `u32_from_f32(x)`  | `OpConvertFToU`  | truncate toward zero; see below             |
//! | `i32_from_u32(x)`  | `OpBitcast`      | same 32 bits                                |
//! | `u32_from_i32(x)`  | `OpBitcast`      | same 32 bits                                |
//! | `u8_from_u32(x)`   | `OpUConvert`     | keep the low 8 bits                         |
//! | `i8_from_i32(x)`   | `OpSConvert`     | keep the low 8 bits                         |
//! | `u32_from_u8(x)`   | `OpUConvert`     | zero-extend                                 |
//! | `i32_from_i8(x)`   | `OpSConvert`     | sign-extend                                 |
//!
//! **Float-to-integer range.** `OpConvertFToS` / `OpConvertFToU` are UNDEFINED in
//! SPIR-V when the truncated value does not fit the result type; that covers NaN, the
//! infinities, anything outside `[-2^31, 2^31)` for `i32_from_f32`, and anything
//! outside `[0, 2^32)` (every negative value below -1 included) for `u32_from_f32`.
//! Drivers disagree on the result (saturate, wrap, 0x80000000), so a kernel must
//! clamp first, e.g. `i32_from_f32(fmax(fmin(x, 127.0f32), -128.0f32))`.
//!
//! **Integer-to-float rounding.** `f32_from_i32` is exact for `|x| <= 2^24`. Larger
//! magnitudes are correctly rounded, but Vulkan leaves the rounding direction
//! (nearest-even or toward zero) to the device unless float-controls execution modes
//! are requested, which this compiler does not emit.
//!
//! The `f32_from_u32` / `f32_to_f16` / `f16_bits_to_f32` conversions predate this
//! module and stay in `q4_0.rs`. `f16_bits_from_f32(x: f32) -> u32` (round to f16, return
//! the bit pattern in the low 16 bits) lives there too, next to its inverse: it is three
//! instructions and its name is not a `<to>_from_<from>` type pair, so it does not fit
//! the one-instruction table above.

use crate::ty::ScalarTy;

/// The SPIR-V conversion instruction a scalar cast lowers to.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarCastKind {
    /// `OpFConvert` (float width change).
    FConvert,
    /// `OpConvertSToF` (signed integer to float).
    SToF,
    /// `OpConvertFToS` (float to signed integer, truncating toward zero).
    FToS,
    /// `OpConvertFToU` (float to unsigned integer, truncating toward zero).
    FToU,
    /// `OpBitcast` (same-width signedness reinterpretation).
    Bitcast,
    /// `OpUConvert` (unsigned width change: truncate or zero-extend).
    UConvert,
    /// `OpSConvert` (signed width change: truncate or sign-extend).
    SConvert,
}

/// The explicit scalar conversion builtins.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarCastBuiltin {
    /// `f32_from_f16(x: f16) -> f32`: exact widening.
    F32FromF16,
    /// `f32_from_i32(x: i32) -> f32`.
    F32FromI32,
    /// `i32_from_f32(x: f32) -> i32`: truncation toward zero; undefined out of range.
    I32FromF32,
    /// `u32_from_f32(x: f32) -> u32`: truncation toward zero; undefined out of range.
    U32FromF32,
    /// `i32_from_u32(x: u32) -> i32`: bit reinterpretation.
    I32FromU32,
    /// `u32_from_i32(x: i32) -> u32`: bit reinterpretation.
    U32FromI32,
    /// `u8_from_u32(x: u32) -> u8`: keeps the low 8 bits.
    U8FromU32,
    /// `i8_from_i32(x: i32) -> i8`: keeps the low 8 bits.
    I8FromI32,
    /// `u32_from_u8(x: u8) -> u32`: zero-extension.
    U32FromU8,
    /// `i32_from_i8(x: i8) -> i32`: sign-extension.
    I32FromI8,
}

impl ScalarCastBuiltin {
    /// Every variant, in declaration order.
    pub const ALL: [ScalarCastBuiltin; 10] = [
        ScalarCastBuiltin::F32FromF16,
        ScalarCastBuiltin::F32FromI32,
        ScalarCastBuiltin::I32FromF32,
        ScalarCastBuiltin::U32FromF32,
        ScalarCastBuiltin::I32FromU32,
        ScalarCastBuiltin::U32FromI32,
        ScalarCastBuiltin::U8FromU32,
        ScalarCastBuiltin::I8FromI32,
        ScalarCastBuiltin::U32FromU8,
        ScalarCastBuiltin::I32FromI8,
    ];

    /// The canonical source-code name for this builtin.
    pub fn source_name(self) -> &'static str {
        match self {
            ScalarCastBuiltin::F32FromF16 => "f32_from_f16",
            ScalarCastBuiltin::F32FromI32 => "f32_from_i32",
            ScalarCastBuiltin::I32FromF32 => "i32_from_f32",
            ScalarCastBuiltin::U32FromF32 => "u32_from_f32",
            ScalarCastBuiltin::I32FromU32 => "i32_from_u32",
            ScalarCastBuiltin::U32FromI32 => "u32_from_i32",
            ScalarCastBuiltin::U8FromU32  => "u8_from_u32",
            ScalarCastBuiltin::I8FromI32  => "i8_from_i32",
            ScalarCastBuiltin::U32FromU8  => "u32_from_u8",
            ScalarCastBuiltin::I32FromI8  => "i32_from_i8",
        }
    }

    /// Parse a source-level call name into a `ScalarCastBuiltin`, or `None`.
    pub fn from_source_name(s: &str) -> Option<ScalarCastBuiltin> {
        ScalarCastBuiltin::ALL.into_iter().find(|c| c.source_name() == s)
    }

    /// The single argument's required type.
    pub fn arg_ty(self) -> ScalarTy {
        match self {
            ScalarCastBuiltin::F32FromF16 => ScalarTy::F16,
            ScalarCastBuiltin::F32FromI32 => ScalarTy::I32,
            ScalarCastBuiltin::I32FromF32 => ScalarTy::F32,
            ScalarCastBuiltin::U32FromF32 => ScalarTy::F32,
            ScalarCastBuiltin::I32FromU32 => ScalarTy::U32,
            ScalarCastBuiltin::U32FromI32 => ScalarTy::I32,
            ScalarCastBuiltin::U8FromU32  => ScalarTy::U32,
            ScalarCastBuiltin::I8FromI32  => ScalarTy::I32,
            ScalarCastBuiltin::U32FromU8  => ScalarTy::U8,
            ScalarCastBuiltin::I32FromI8  => ScalarTy::I8,
        }
    }

    /// The result type.
    pub fn return_ty(self) -> ScalarTy {
        match self {
            ScalarCastBuiltin::F32FromF16 => ScalarTy::F32,
            ScalarCastBuiltin::F32FromI32 => ScalarTy::F32,
            ScalarCastBuiltin::I32FromF32 => ScalarTy::I32,
            ScalarCastBuiltin::U32FromF32 => ScalarTy::U32,
            ScalarCastBuiltin::I32FromU32 => ScalarTy::I32,
            ScalarCastBuiltin::U32FromI32 => ScalarTy::U32,
            ScalarCastBuiltin::U8FromU32  => ScalarTy::U8,
            ScalarCastBuiltin::I8FromI32  => ScalarTy::I8,
            ScalarCastBuiltin::U32FromU8  => ScalarTy::U32,
            ScalarCastBuiltin::I32FromI8  => ScalarTy::I32,
        }
    }

    /// The SPIR-V instruction this builtin lowers to.
    pub fn kind(self) -> ScalarCastKind {
        match self {
            ScalarCastBuiltin::F32FromF16 => ScalarCastKind::FConvert,
            ScalarCastBuiltin::F32FromI32 => ScalarCastKind::SToF,
            ScalarCastBuiltin::I32FromF32 => ScalarCastKind::FToS,
            ScalarCastBuiltin::U32FromF32 => ScalarCastKind::FToU,
            ScalarCastBuiltin::I32FromU32 => ScalarCastKind::Bitcast,
            ScalarCastBuiltin::U32FromI32 => ScalarCastKind::Bitcast,
            ScalarCastBuiltin::U8FromU32  => ScalarCastKind::UConvert,
            ScalarCastBuiltin::I8FromI32  => ScalarCastKind::SConvert,
            ScalarCastBuiltin::U32FromU8  => ScalarCastKind::UConvert,
            ScalarCastBuiltin::I32FromI8  => ScalarCastKind::SConvert,
        }
    }

    /// A one-line statement of the conversion's value semantics, appended to
    /// diagnostics so the range/truncation rule is visible where the call is written.
    pub fn semantics_note(self) -> &'static str {
        match self {
            ScalarCastBuiltin::F32FromF16 => "widens exactly",
            ScalarCastBuiltin::F32FromI32 =>
                "is exact for magnitudes up to 2^24; above that the rounding direction \
                 is the device's",
            ScalarCastBuiltin::I32FromF32 =>
                "truncates toward zero; the result is undefined for NaN and for values \
                 outside [-2^31, 2^31), so clamp first",
            ScalarCastBuiltin::U32FromF32 =>
                "truncates toward zero; the result is undefined for NaN, for negative \
                 values and for values >= 2^32, so clamp first",
            ScalarCastBuiltin::I32FromU32 | ScalarCastBuiltin::U32FromI32 =>
                "reinterprets the same 32 bits",
            ScalarCastBuiltin::U8FromU32 | ScalarCastBuiltin::I8FromI32 =>
                "keeps the low 8 bits",
            ScalarCastBuiltin::U32FromU8 => "zero-extends",
            ScalarCastBuiltin::I32FromI8 => "sign-extends",
        }
    }
}

/// Sorted-for-binary-search list of the scalar cast builtin names.
///
/// Used by the HIR reserved-name check to reject `let i32_from_f32 = ...` etc.
/// MUST remain sorted lexicographically and in step with `ScalarCastBuiltin::ALL`;
/// both are verified by the unit tests below.
pub const RESERVED_SCALAR_CAST_BUILTIN_NAMES: &[&str] = &[
    "f32_from_f16",
    "f32_from_i32",
    "i32_from_f32",
    "i32_from_i8",
    "i32_from_u32",
    "i8_from_i32",
    "u32_from_f32",
    "u32_from_i32",
    "u32_from_u8",
    "u8_from_u32",
];

/// Returns `true` if `name` is a reserved scalar cast builtin identifier.
pub fn is_reserved_scalar_cast_builtin(name: &str) -> bool {
    RESERVED_SCALAR_CAST_BUILTIN_NAMES.binary_search(&name).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_cast_source_name_round_trips_for_every_variant() {
        for cast in ScalarCastBuiltin::ALL {
            assert_eq!(
                ScalarCastBuiltin::from_source_name(cast.source_name()),
                Some(cast),
                "round-trip failed for {}", cast.source_name()
            );
        }
    }

    #[test]
    fn scalar_cast_name_spells_its_own_signature() {
        // `<to>_from_<from>`: the name is the signature, so a table typo is caught here.
        for cast in ScalarCastBuiltin::ALL {
            let expected: String =
                format!("{}_from_{}", cast.return_ty().display_name(), cast.arg_ty().display_name());
            assert_eq!(cast.source_name(), expected);
        }
    }

    #[test]
    fn scalar_cast_unknown_names_are_none() {
        for name in ["", "f32_from_u32", "f32_to_f16", "i8_from_u32", "u8_from_i32",
                     "i32_from_u8", "u32_from_i8", "F32_FROM_F16", "f16_from_f32"] {
            assert_eq!(ScalarCastBuiltin::from_source_name(name), None, "{name}");
        }
    }

    #[test]
    fn scalar_cast_kind_matches_the_type_pair() {
        for cast in ScalarCastBuiltin::ALL {
            let (from, to) = (cast.arg_ty(), cast.return_ty());
            let expected: ScalarCastKind = if from.is_float() && to.is_float() {
                ScalarCastKind::FConvert
            } else if from.is_float() {
                if to.is_signed_integer() { ScalarCastKind::FToS } else { ScalarCastKind::FToU }
            } else if to.is_float() {
                assert!(from.is_signed_integer(), "f32_from_u32 lives in q4_0.rs");
                ScalarCastKind::SToF
            } else if from.bit_width() == to.bit_width() {
                assert_ne!(from, to);
                ScalarCastKind::Bitcast
            } else {
                // Width changes never change signedness: OpSConvert/OpUConvert on a
                // mixed pair would make the extension rule depend on the reader's guess.
                assert_eq!(from.is_signed_integer(), to.is_signed_integer());
                if from.is_signed_integer() { ScalarCastKind::SConvert } else { ScalarCastKind::UConvert }
            };
            assert_eq!(cast.kind(), expected, "{}", cast.source_name());
        }
    }

    #[test]
    fn float_to_int_notes_state_the_undefined_range() {
        assert!(ScalarCastBuiltin::I32FromF32.semantics_note().contains("undefined"));
        assert!(ScalarCastBuiltin::U32FromF32.semantics_note().contains("undefined"));
        assert!(ScalarCastBuiltin::U32FromF32.semantics_note().contains("negative"));
    }

    #[test]
    fn reserved_scalar_cast_names_are_sorted_and_complete() {
        let mut sorted: Vec<&str> = RESERVED_SCALAR_CAST_BUILTIN_NAMES.to_vec();
        sorted.sort_unstable();
        assert_eq!(RESERVED_SCALAR_CAST_BUILTIN_NAMES, sorted.as_slice());
        assert_eq!(RESERVED_SCALAR_CAST_BUILTIN_NAMES.len(), ScalarCastBuiltin::ALL.len());
        for cast in ScalarCastBuiltin::ALL {
            assert!(is_reserved_scalar_cast_builtin(cast.source_name()), "{}", cast.source_name());
        }
        assert!(!is_reserved_scalar_cast_builtin("f32_from_u32"));
        assert!(!is_reserved_scalar_cast_builtin("band"));
    }
}
