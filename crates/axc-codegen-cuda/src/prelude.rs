//! The prelude every emitted `.cu` carries (design §2, §5).
//!
//! The source has no `#include` (NVRTC cannot open `<cuda_fp16.h>` without `-I`), so every
//! type and helper the body uses is defined here. Helpers are emitted only when the body
//! needs them, in a fixed order, so the output is deterministic and small.
//!
//! Operations whose operands would be evaluated twice by an inline expansion (guarded shifts
//! and divisions, ordered float `!=`) are template/inline helpers instead; the guard
//! expressions are the ones §5.1 and §5.2 specify.

use std::collections::BTreeSet;

/// One group of helper definitions. Declaration order is emission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Helper {
    /// `axc_f16` and the inline-PTX conversions.
    F16,
    /// Guarded integer shifts, division and remainder.
    IntOps,
    /// Ordered float `!=`.
    FloatNe,
    /// `%laneid`.
    LaneId,
    /// Butterfly reductions for f32 / f64.
    ReduceAddF32,
    ReduceMinF32,
    ReduceMaxF32,
    ReduceAddF64,
    ReduceMinF64,
    ReduceMaxF64,
    /// Little-endian two-byte load from a byte buffer.
    LdU16,
    /// E1: the checked build's `axc_ib_div` / `axc_ib_chk` (rendered last, only when needed).
    IndexBaseCheck,
}

/// The set of helpers a kernel body uses.
#[derive(Debug, Default)]
pub struct Needs {
    set: BTreeSet<Helper>,
}

impl Needs {
    /// Record that `h` is used.
    pub fn need(&mut self, h: Helper) {
        self.set.insert(h);
    }
}

const HEADER: &str = "\
// ---- axc prelude: self-contained, no #include ----
static_assert(sizeof(signed char) == 1 && sizeof(short) == 2 && sizeof(int) == 4 &&
              sizeof(long long) == 8 && sizeof(float) == 4 && sizeof(double) == 8,
              \"axc: unexpected builtin type sizes\");
";

fn text(h: Helper) -> &'static str {
    match h {
        Helper::F16 => "\
struct axc_f16 { unsigned short bits; };
static_assert(sizeof(axc_f16) == 2, \"axc: axc_f16 must be 2 bytes\");
__device__ __forceinline__ float axc_f16_bits_to_f32(unsigned bits) {
  float r; asm(\"cvt.f32.f16 %0, %1;\" : \"=f\"(r) : \"h\"((unsigned short)bits)); return r;
}
__device__ __forceinline__ unsigned axc_f16_bits_from_f32(float x) {
  unsigned short h; asm(\"cvt.rn.f16.f32 %0, %1;\" : \"=h\"(h) : \"f\"(x)); return (unsigned)h;
}
__device__ __forceinline__ float axc_f16_to_f32(axc_f16 h) { return axc_f16_bits_to_f32(h.bits); }
__device__ __forceinline__ axc_f16 axc_f32_to_f16(float x) {
  axc_f16 r; r.bits = (unsigned short)axc_f16_bits_from_f32(x); return r;
}
",
        Helper::IntOps => "\
template <unsigned N> struct axc_uint_n;
template <> struct axc_uint_n<32> { typedef unsigned type; };
template <> struct axc_uint_n<64> { typedef unsigned long long type; };
template <typename T> struct axc_wide { typedef typename axc_uint_n<(sizeof(T) < 4 ? 32 : sizeof(T) * 8)>::type type; };
template <typename T> struct axc_is_signed { static constexpr bool value = ((T)-1) < ((T)0); };
// Shifts reproduce PTX clamping; nothing reaches a C shift by a negative or oversized amount.
template <typename T> __device__ __forceinline__ T axc_shl(T x, T n) {
  typedef typename axc_wide<T>::type U;
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x << (unsigned)n) : (T)0;
}
template <typename T> __device__ __forceinline__ T axc_shr(T x, T n) {
  return ((typename axc_wide<T>::type)n < (typename axc_wide<T>::type)(sizeof(T) * 8))
             ? (T)(x >> (unsigned)n) : (T)(x < (T)0 ? (T)-1 : (T)0);
}
template <typename T> __device__ __forceinline__ T axc_lshr(T x, T n) {
  typedef typename axc_wide<T>::type U;
  return ((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x >> (unsigned)n) : (T)0;
}
// Division by zero is 0; MIN / -1 wraps; MIN % -1 is 0. SPIR-V leaves these undefined.
template <typename T> __device__ __forceinline__ T axc_div(T a, T b) {
  typedef typename axc_wide<T>::type U;
  if (b == (T)0) return (T)0;
  if (axc_is_signed<T>::value && b == (T)-1) return (T)((U)0 - (U)a);
  return (T)(a / b);
}
template <typename T> __device__ __forceinline__ T axc_rem(T a, T b) {
  if (b == (T)0) return (T)0;
  if (axc_is_signed<T>::value && b == (T)-1) return (T)0;
  return (T)(a % b);
}
",
        Helper::FloatNe => "\
// Ordered not-equal: false when either operand is NaN (OpFOrdNotEqual).
__device__ __forceinline__ bool axc_fne(float a, float b) { return (a < b || a > b); }
__device__ __forceinline__ bool axc_fne(double a, double b) { return (a < b || a > b); }
",
        Helper::LaneId => "\
__device__ __forceinline__ unsigned axc_laneid() {
  unsigned r; asm volatile(\"mov.u32 %0, %%laneid;\" : \"=r\"(r)); return r;
}
",
        Helper::ReduceAddF32 => "\
__device__ __forceinline__ float axc_reduce_add_f32(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::ReduceMinF32 => "\
__device__ __forceinline__ float axc_reduce_min_f32(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::ReduceMaxF32 => "\
__device__ __forceinline__ float axc_reduce_max_f32(float v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::ReduceAddF64 => "\
__device__ __forceinline__ double axc_reduce_add_f64(double v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = __dadd_rn(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::ReduceMinF64 => "\
__device__ __forceinline__ double axc_reduce_min_f64(double v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmin(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::ReduceMaxF64 => "\
__device__ __forceinline__ double axc_reduce_max_f64(double v) {
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) v = fmax(v, __shfl_xor_sync(0xffffffffu, v, m));
  return v;
}
",
        Helper::LdU16 => "\
__device__ __forceinline__ unsigned axc_ld_u16(const unsigned char* p, unsigned off) {
  return (unsigned)p[off] | ((unsigned)p[off + 1u] << 8);
}
",
        Helper::IndexBaseCheck => "\
static __device__ __forceinline__ unsigned long long axc_ib_div(unsigned long long n, unsigned long long d) {
  return d == 0ull ? 0ull : n / d;
}
static __device__ __forceinline__ unsigned axc_ib_chk(unsigned base, unsigned other, unsigned long long bound, unsigned site) {
  if ((unsigned long long)base + (unsigned long long)other >= bound) {
    __assertfail(\"@hoist_index_base: base + index >= bound\", \"axc_ib_chk\", site, \"axc_ib_chk\", sizeof(char));
    __trap();
  }
  return other;
}
",
    }
}

/// Render the prelude for `needs`.
pub fn render(needs: &Needs) -> String {
    let mut s: String = String::from(HEADER);
    for h in &needs.set {
        s.push_str(text(*h));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_needs_is_just_the_header() {
        let p = render(&Needs::default());
        assert!(p.contains("static_assert"));
        assert!(!p.contains("axc_f16"));
    }

    #[test]
    fn helpers_render_in_declaration_order() {
        let mut n = Needs::default();
        n.need(Helper::LaneId);
        n.need(Helper::F16);
        let p = render(&n);
        assert!(p.find("struct axc_f16").unwrap() < p.find("axc_laneid").unwrap());
    }

    #[test]
    fn int_ops_carry_the_specified_guards() {
        let mut n = Needs::default();
        n.need(Helper::IntOps);
        let p = render(&n);
        assert!(p.contains("(U)n < (U)(sizeof(T) * 8)"));
        assert!(p.contains("b == (T)0"));
    }
}
