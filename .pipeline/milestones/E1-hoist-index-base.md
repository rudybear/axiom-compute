# E1: `@hoist_index_base`, a loop-invariant 64-bit base for readonly buffer reads (CUDA)

**Status:** PROPOSED (r2), for both design reviewers. No code before both APPROVE (CLAUDE.md hard rule 4). This
milestone changes compiler crates, so it gets the full pipeline. r2 answers both r1 reviews; the change log is §13.
**Author:** Architect agent
**Date:** 2026-12-21
**Branch:** `feat/cuda-backend`
**AT range:** AT-3150 … AT-3159. R5 Addendum B reserved AT-3150 … 3154 for E1; AT-3146 … 3149 stay unused.
**Origin:** R5 Addendum B (`.pipeline/milestones/R5-small-matvec.md`, B.3–B.6). Its rule was to build E1 only if the
engine's confirming session passed.

**What the user is told, verbatim, wherever the annotation is documented** (DESIGN.md, the CU design section,
CLAUDE.md, CHANGELOG, the example's comment, the sidecar documentation):

> `@hoist_index_base`: form verified, bound trusted, launch checked against 2^32, optional device trap.

Each part is explained in §3. The annotation is a **trusted claim**, not verified intent. It is not in the same
class as `@precondition`, whose debug mode evaluates the stated predicate itself.

---

## 0. Why now, and what ships

**The confirming session passed.**
- Source: the engine's `reference/results/m2/confirm_q4/RESULT-attempt2.md`.
- Independent verification: `…/scratchpad/cu/engine_confirmq4_verify.json` (CONFIRMED_WITH_FINDINGS, outcome
  CONFIRMS).
- The session was pre-registered and position-controlled (a Williams square, with the port in two slots).

Results:
- `port_rowptr_q4_lr256` against the port, on Q4_K 1024x4096: **1.0661 ± 0.0013**, lower bound 1.0635. All 12 rounds
  fall between 1.0537 and 1.0734.
- The other Q4 classes:
  - 4096x12288: 1.0094, faster;
  - 4096x4096 at lr160: 1.0091, faster;
  - 12288x4096 at lr160: 1.0087 ± 0.0088, indistinguishable.

  Nothing was slower.

**What ships is exactly what was timed.** With the annotation, the emitted CUDA C for
`examples/q4k_matvec_v32.axc` at both picks equals, byte for byte, the two `.cu` files the engine timed:

| pick | file | SHA-256 |
|---|---|---|
| lr256 | `.pipeline/benchmarks/cuda/r5/variants/port_rowptr_q4_lr256.cu` | `9120bece597ea3dd59a87dd1bab0158d3b410b7e3eb5da5244921a39cbbf161a` |
| lr160 | `.pipeline/benchmarks/cuda/r5/variants/port_rowptr_q4_lr160.cu` | `53c5910e32b159c9598b54a1a32210da0bc80db528218975c2612582a274b44b` |

AT-3150 checks this.
- The device-trap build of §3.4 is a **test build**. Its text differs, and it is never the shipped form.
- Because the `.cu` text is identical, any given NVRTC produces the same cubin for the emitted kernel as for the
  timed variant. This holds for the engine's NVRTC, not only for 13.0.88 (§5.3).
- With NVRTC 13.0.88 for sm_121, the cubins are R5's committed `port_rowptr` cubins (AT-3156).

**What it buys:** about 0.27 % of a token at depth 0 (engine arithmetic), plus whatever 4096x12288 contributes.

---

## 1. The construct, in one paragraph

The port reads `vload4(v, 0u32, w, rbase + vi)`. Buffer indices are u32 with wrapping arithmetic (CU design §5.1),
so the emitter writes `reinterpret_cast<const uint4*>(p2_w)[(b8_rbase + b13_vi)]`.
- NVVM may not split that address into a loop-invariant `p2_w + 16·rbase` and a per-iteration part, because the two
  differ when the u32 sum wraps.
- So ptxas reloads `p2_w` from constant memory inside the loop, ahead of the per-lane load (R5 B.3, measured).

E1 emits `const uint4* axc_ib0 = reinterpret_cast<const uint4*>(p2_w) + (unsigned long long)b8_rbase;` once, after
the declaration of `rbase`, and reads `axc_ib0[b13_vi]`.
- This is the same address whenever the u32 sum does not wrap.
- When it wraps, the result departs from the language. That is why E1 has to be requested with a claim, and why
  the claim is checked where it can be (§3).

---

## 2. How it is requested: `@hoist_index_base(<buffer>, <bound>)` (decision)

```
@hoist_index_base(w, mul(m, mul(9, div(k, 256))))
```

**Annotation only. No compile flag turns the rewrite on.** A flag would make one `.axc` mean two programs depending
on the command line. The annotation states both the intent (hoist reads of `w`) and the claim that licenses it.

### 2.0 The claim, on u32 values (W3)

Take every **executed** rewritten read of `<buffer>` (§2.2). Let `b` be the u32 value of its base operand and `o`
the u32 value of its other operand. `o` is the value the language computes for that operand, with any wrapping
inside it (for example `9u32 * fb`). The claim is:

    b + o < bound            (computed in ℕ, in the read's index units, §2.2 rule 5)

The rewritten read accesses element `b + o` of the view. The language accesses element `(b + o) mod 2^32`. **The two
agree exactly when `b + o < 2^32`.** The runtime ensures `bound ≤ 2^32` (§3.3), so the claim implies agreement.

### 2.1 The bound grammar

```
term := INT                    (0 ≤ INT ≤ 2^32, decimal, no suffix)
      | IDENT                  (a u32 scalar parameter of the kernel)
      | add(term, term) | mul(term, term) | div(term, term)     (div = floor division)
```

These are existing `AnnotationArg` forms (`Int`, `Ident`, nested `Call`), so the parser does not change. An r1
reviewer confirmed this by compiling an annotated copy: `0 lex errors, 0 parse errors`, and the HIR whitelist error
as the only error.

**Static checks, in HIR (`HoistIndexBaseBadBound`, naming the offending term):**
- every IDENT is a u32 scalar parameter;
- every INT is within 0 ..= 2^32;
- a literal divisor is not 0;
- only `add`/`mul`/`div`, each with exactly two arguments;
- no hole reference (see W4 below);
- **the 64-bit cap (B1):** every subterm's worst case is below 2^64.
  - Worst cases: an IDENT counts as 2^32 − 1 and an INT as its value; `add` and `mul` take the sum and product of the
    worst cases. `div(a, b)` takes `worst(a)` divided by `b` when `b` is an INT, and `worst(a)` otherwise.
  - The cap makes 64-bit evaluation exact on both the host (§3.3) and the device (§3.4).
  - For Q4 the worst case is about 9·2^56.

**Strategy holes (W4).** A `?name` in the bound is a `HoleRef`, and HIR rejects it (`HoistIndexBaseBadBound`).
- This covers every compile that lowers unsubstituted source: the default SPIR-V compile, `axc optimize` and the
  enumerator.
- `axc compile --strategy-value` and the harnesses substitute holes **textually before HIR**
  (`axc-driver/src/lib.rs:588`), so a hole there reaches HIR as a literal and is accepted.
- That is sound. The bound is evaluated as written for that compile, and the claim is the author's for that
  substituted program.
- A test covers both paths (AT-3153).

**For Q4 the bound is `m·9·(k/256) = m·nv`.**
- R5 B.3.0 proved that every executed weight index is at most `m·nv − 1`:
  - the row is clamped to `m − 1`;
  - the per-lane read happens only under `vi < nv`;
  - the straddle read uses `9·fb ≤ v0 < nv`.
- The example's comment carries that derivation (§8).

**At most one annotation per buffer.** Several buffers may each have one.

### 2.2 The rule (target-independent, in HIR)

A read is a **rewritten site** iff **all** of the following hold.

1. **It reads a buffer named by an annotation, and that buffer is a `readonly_buffer` parameter.** Two forms
   qualify: `vload4(dst, at, B, idx)` with `B` that buffer (a `HirStmt::VectorLoad4`), or the scalar read `B[idx]`
   (a `HirExprKind::BufferRead`). Writes are never rewritten, and buffers that are not named are never touched.
2. **The top node of its index expression is a u32 `add`.**
3. **Exactly one operand of that `add` is a qualifying base binding.** That operand is the *base*; the other is the
   *other operand*.
   - The base may be on either side. `vi + rbase` is rewritten exactly like `rbase + vi`.
   - If both operands qualify, or neither does, the read is not rewritten.
4. **A qualifying base binding** is an immutable `let` of type u32 declared in the kernel body. It is not a
   `let mut`, not a parameter (sentinel `BindingId ≥ 0x8000_0000`), and not a `for` induction variable.
   - Its declaration lies **outside the innermost loop (`for` or `while`) that encloses the read**, and such a loop
     exists.
   - "Innermost" and "any enclosing loop" mean the same here. If the innermost enclosing loop contains the
     declaration, every outer loop contains it too.
   - Bindings are compared by HIR binding id, so shadowing is handled. A `let` initialised from a `let mut` qualifies:
     its value is fixed at the declaration, and so is the pointer.
5. **The view** is `vec4` for a `vload4` read, where the index counts 16-byte vectors. It is `scalar` for `B[idx]`,
   where the index counts elements of `B`'s element type.
   - All sites of one buffer share one view (`HoistIndexBaseMixedViews` otherwise).
   - The bound is in that view's units.

**Pairs, names and numbering.**
- A **pair** is (buffer, base binding). Pairs are numbered `N = 0, 1, …` in the order of their first site in a
  pre-order, source-order walk of the kernel body. The hoisted pointer of pair N is named `axc_ib<N>`.
- **Sites** are numbered `s = 0, 1, …` in the same walk, in the order they are met, across all buffers.
- The site number is stored with the site (§2.4). The emitter never derives it from its own walk.
- **Naming safety.** User identifiers are always emitted with a numbered prefix (`b<N>_`, `p<N>_`, …). The prefix
  `axc_ib` is reserved for E1, and a unit test asserts that no other emitter-generated name starts with it.

On the Q4 example the rule yields one pair (`w`, `rbase`) with two sites:
- site 0 is the per-lane read `rbase + vi`;
- site 1 is the straddle read `rbase + 9u32 * fb`.

The `x` reads are not on an annotated buffer, and `y` is written.

### 2.3 What HIR rejects (on both targets)

| condition | error |
|---|---|
| the first argument does not name a parameter | `HoistIndexBaseUnknownBuffer` |
| the parameter is not a `readonly_buffer` | `HoistIndexBaseNotReadonly` |
| a bound term fails §2.1 (unknown or non-u32 identifier, literal out of range, literal zero divisor, other call name, wrong arity, a hole reference, the 64-bit cap) | `HoistIndexBaseBadBound` (names the term and the reason) |
| two annotations name the same buffer | `HoistIndexBaseDuplicate` |
| no read of the buffer matches the rule | `HoistIndexBaseNoSite` (the annotation can never be silently inert) |
| the sites of one buffer use both views | `HoistIndexBaseMixedViews` |
| two candidate reads of annotated buffers have the same index-expression span (§2.4) | `HoistIndexBaseAmbiguousSite` (an internal-invariant guard, fail closed) |

All errors are reported together. They are new variants of `HirError` (`crates/axc-hir/src/validate.rs`), each with
a `thiserror` message and a miette label.

### 2.4 Where the result lives, and how the emitter finds a site (B1, B2 of the optimistic review)

**Storage: a new field on `KernelBodyTyped`** (`crates/axc-hir/src/expr.rs:441`):

```rust
pub index_base: crate::index_base::IndexBaseHoists,   // Default = no annotation
```

The precedent is `coopmat2: crate::coopmat2::CoopMat2Body`. It is not a `KernelAnnotations` field.
- `KernelAnnotations` is rebuilt field by field after hole resolution (`axc-optimize/src/enumerator.rs:191`). A new
  field there would be dropped silently unless copied.
- The enumerator carries the typed body by `tb.clone()` (`resolve_shared_len_holes`, enumerator.rs:233-250), so a
  body field survives hole resolution without new code.

Every struct-literal construction of `KernelBodyTyped` in the workspace is listed below. The Coder re-runs the grep
`KernelBodyTyped {`, and QA checks the list.

| site | change |
|---|---|
| `axc-hir/src/typecheck.rs:1914` (the real construction) | `index_base: Default::default()`; filled by lowering afterwards |
| `axc-hir/src/typecheck.rs:5956`, `:5971`, `:6239` (error-path fallbacks) | `index_base: Default::default()` |
| `axc-optimize/src/enumerator.rs:681` (a test fixture, `make_kernel_with_shared_len_hole`) | `index_base: Default::default()`, a one-line mechanical edit |

Nothing else changes in axc-optimize.
- `KernelAnnotations` is untouched, so its literal sites are untouched: `grid_search.rs:320`, `:358`;
  `enumerator.rs:191`, `:354`, `:698`, `:804`; `axc-codegen/src/emit.rs:1236`; `axc-driver/src/optimize.rs:289`;
  `axc-hir/src/lower.rs:403`.
- `Kernel` literals use `KernelBody::Empty` or an existing typed body.
- `axc-codegen` (SPIR-V) builds no `KernelBodyTyped` and does not change.

**The type** (new module `crates/axc-hir/src/index_base.rs`):

```rust
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IndexBaseHoists {
    pub entries: Vec<IndexBaseEntry>,           // one per annotation, in annotation order
    pub pairs: Vec<IndexBasePair>,              // N order
    pub sites: BTreeMap<(u32, u32), IndexBaseSite>, // key: (span.start, span.end) of the index expression
}
pub struct IndexBaseEntry { pub param_position: u32, pub buffer_position: u32, pub view: IndexBaseView,
                            pub bound: BoundTerm, pub bound_text: String, pub sites: u32 }
pub struct IndexBasePair  { pub n: u32, pub param_position: u32, pub base: BindingId, pub view: IndexBaseView }
pub struct IndexBaseSite  { pub pair: u32, pub site: u32, pub base_on_left: bool }
pub enum IndexBaseView { Vec4, Scalar }
pub enum BoundTerm { Lit(u64), Scalar { position: u32, name: String },
                     Add(Box<BoundTerm>, Box<BoundTerm>), Mul(..), Div(..) }
```

Lowering fills the field after the body is typechecked. The precedent is `lower_debug_checks` and
`derive_coopmat_shape` in `lower.rs`. The whitelist arm `"hoist_index_base"` sits next to `"precondition"`
(lower.rs ≈ 120-250).

**The site key.** A site is identified by the span `(start, end)` of its index expression: `vec_index.span` for
`VectorLoad4`, `index.span` for `BufferRead`. Both `HirExpr` nodes carry a `span`. `axc_lexer::Span` is not `Ord`,
so the key is the pair of `u32`, and the lexer does not change. Two guards make the key safe:
- HIR collects the spans of **all** candidate reads of annotated buffers, rewritten or not. If two are equal, it
  reports `HoistIndexBaseAmbiguousSite`. No desugaring today duplicates a buffer read's index expression, so this
  is an invariant check.
- The emitter counts its hits. Every key in `sites` must be looked up exactly once while emitting. If one is never
  reached or reached twice, emission fails with `CudaCodegenError::Internal { what: "index-base site mismatch" }`.
  A unit test feeds a hand-built mismatched table (AT-3152).

The emitter looks up the key at the two read arms (`emit.rs:409`, `HirStmt::VectorLoad4`; `emit.rs:537`,
`HirExprKind::BufferRead`). It emits pointer lines at the `Let` arm (emit.rs ≈ 360-370) by looking up the pairs
whose `base` is that binding id.

### 2.5 What is emitted (CUDA)

**The pointer line.** It is emitted after the base binding's declaration statement (W7), with the same indentation,
one line per pair, in N order:
- `vec4`: `const uint4* axc_ib<N> = reinterpret_cast<const uint4*>(<param>) + (unsigned long long)<base>;`
- `scalar`: `const <T>* axc_ib<N> = <param> + (unsigned long long)<base>;`

For `vec4` the vector type follows the element type, as the existing `vload4` arm does: `uint4`, `int4` or `float4`.
`<param>` and `<base>` are the emitted C names (`p2_w`, `b8_rbase`), and `<T>` is the C element type
(`c_type_name`).

**Nothing extra on the pointer.** There is no `__restrict__` and no alignment hint: R5 measured that they change
nothing. The pointee is `const` because only `readonly_buffer` is eligible.

**The read.** Only the address changes:
- `reinterpret_cast<const <vt>*>(<param>)[<idx>]` becomes `axc_ib<N>[<other>]`;
- `<param>[<idx>]` becomes `axc_ib<N>[<other>]`.

`<other>` is the emitter's existing text for the other operand, with a binary expression parenthesised as today:
`b13_vi`, `(9u * b17_fb)`.

**Scope.** The pointer is declared in the same block as the base binding, so every read that names the binding is in
its scope.

**Nothing else changes.** The prelude, launch bounds, the `assume_aligned` lines and the header are untouched, and
a kernel without the annotation emits exactly today's text (AT-3151).
- The header lists only `@workgroup`, `@intent` and `@complexity`. It keeps its explicit list, so the annotation is
  not printed. The byte promise requires this.

---

## 3. Soundness: what is verified, checked and trusted (decision)

> `@hoist_index_base`: form verified, bound trusted, launch checked against 2^32, optional device trap.

### 3.1 Form verified (compile time, both targets)

The compiler verifies:
- the annotation's form and the bound grammar, including the 64-bit cap (§2.1);
- that the rewrite touches only the sites of §2.2;
- that at least one site exists, and that the sites of a buffer share one view.

AT-3152 and AT-3153 test this on positive and negative fixtures.

### 3.2 Bound trusted (not proved)

The author's claim (§2.0) is **trusted**. Nothing in E1 proves it for all inputs.
- The sidecar entry says so: `"bound_status": "trusted"`.
- Automatic derivation would turn trusted into verified. It needs path-sensitive facts: the row clamp, `vi < nv`
  through a `bool` binding, and the floor-division and loop lemmas for the straddle read. The pessimistic r1
  review sketches them. It is recorded as a follow-up milestone, an "affine guarded index" derivation, and it would
  still need the launch check of §3.3, because `row·nv` itself must not wrap.

For Q4 the claim is proved by hand (R5 B.3.0) and checked in four places:
- by R5's index model over the boundary region, run against the emitter's text (AT-3154 (d));
- by the device trap on the GPU, for every executed read of every tested shape and pick (AT-3155 (b));
- by differential bit identity against the un-annotated kernel (AT-3155 (a));
- by the launch check, for `bound ≤ 2^32` (AT-3154, AT-3155 (d)).

### 3.3 Launch checked against 2^32 (`axc-runtime-cuda`, every launch)

**Load time.** `load_kernel` (module.rs) calls
`prepare_index_base(meta: &CudaKernelMeta) -> Result<Box<[PreparedHoist]>, CudaError>` and stores the result in
`KernelInner`.
- It resolves each `{"scalar": {"member_index": i}}` to the push-constant byte offset of slot `i`.
- It requires that slot to be `ScalarTy::U32`, refusing the load otherwise with `IndexBaseBadScalar`. A mismatch
  can only come from a tampered sidecar.
- Doing this at load time means a launch allocates nothing (W6).

**Launch time.** `check_index_base(prepared: &[PreparedHoist], push_constants: &[u8]) -> Result<(), CudaError>` is
a pure function. It is the **first statement** of `CommandStream::dispatch`, before `same_device`, `check_not_busy`,
`mark` and `pack_args`. `dispatch` is the only `cuLaunchKernel` call site (`stream.rs:259`); `dispatch_once`, the
bench paths, `matvec_pass` and the engine's `exec.rs`/`pass.rs`/`runner.rs` all go through it.

For each entry it evaluates `bound` in **checked `u64` arithmetic**: `checked_add`, `checked_mul`, and `checked_div`
for floor division. Each IDENT is decoded by the u32 helper:

```rust
/// The u32 at `offset` in the std430 push-constant blob, little-endian.
fn push_u32(push_constants: &[u8], offset: u32) -> Result<u32, CudaError>   // PushConstantSizeMismatch if out of range
```

It **refuses the launch** with
`CudaError::IndexBasePrecondition { kernel, param, bound_text, reason }`, where `reason` is an
`IndexBaseRefusal`:
- `DivByZero`: a divisor evaluated to 0;
- `Overflow`: any intermediate overflowed `u64`. HIR's cap makes this unreachable for sidecars the compiler
  writes; it guards tampered or hand-written sidecars, and the launch is refused (fail closed) even when a later
  `div` would bring the value back under 2^32;
- `BoundAbove2p32 { value }`: the bound exceeded 2^32.

With `bound ≤ 2^32` and the claim, `b + o < 2^32`, so no rewritten read wraps.

**No binding-length check.**
- Wrapping is the only place the rewrite departs from the language, and an out-of-bounds read is already undefined
  in the language.
- A length check would also refuse legal launches that never reach a read, such as the invalid-K guard path.

**Hot-path cost (W6).** A few integer operations per entry, no allocation. The cost is outside the timed evidence
(the engine timed raw launches), and the engine's re-baseline after the pin move covers it.

### 3.4 Optional device trap (`--cuda-check-index-wrap`; a test build, never the shipped form)

**Turning it on.** `axc compile --target cuda --cuda-check-index-wrap` sets the codegen option
`CudaCodegenOptions::check_index_wrap` (default `false`).
- The CUDA target cannot take `--debug` until CU5 (`cli.rs:146`), so the option has its own flag.
- **The CU5 rule, decided now (W10):** `--debug` on the CUDA target will imply `check_index_wrap`.
- The flag is refused with `--target spirv` (exit 2).
- On a kernel without sites it has no effect, and the sidecar is unchanged.

**It checks the claim itself on real executions, not only "no wrap" (B3).** For a kernel with sites the checked
build adds four things.

1. **A prelude helper**, `Helper::IndexBaseCheck`, rendered after every existing helper and only when needed, so
   the default prelude is unchanged (R5's AT-3127 pins it). Its exact text:

   ```c
   static __device__ __forceinline__ unsigned long long axc_ib_div(unsigned long long n, unsigned long long d) {
     return d == 0ull ? 0ull : n / d;
   }
   static __device__ __forceinline__ unsigned axc_ib_chk(unsigned base, unsigned other, unsigned long long bound, unsigned site) {
     if ((unsigned long long)base + (unsigned long long)other >= bound) {
       __assertfail("@hoist_index_base: base + index >= bound", "axc_ib_chk", site, "axc_ib_chk", sizeof(char));
       __trap();
     }
     return other;
   }
   ```

2. **One bound line per annotated buffer**, as the first lines of the kernel body:
   `const unsigned long long axc_ib_bound<B> = <bound C text>;`, where `B` is the buffer position. The bound C text
   is built as follows:
   - INT becomes `<v>ull`;
   - IDENT becomes `(unsigned long long)<pname>`;
   - `add`/`mul` become `(a + b)`/`(a * b)`;
   - `div` becomes `axc_ib_div(a, b)`.

   The 64-bit cap (§2.1) makes this exact. A zero divisor gives bound 0, so every read traps (fail closed). The
   runtime refuses zero divisors before launch anyway.

3. **Every site's index** becomes `axc_ib<N>[axc_ib_chk(<base>, <other>, axc_ib_bound<B>, <s>u)]`, with `s` the
   stored site number.

4. **The sidecar** records `"check_index_wrap": true` in `codegen_options`.

Since `bound ≤ 2^32` at launch, `b + o ≥ bound` also covers every wrap.

**Verified CPU-only for the Architect** (NVRTC 13.0.88, sm_121, scratch
`/tmp/claude-1000/s/439074639991/scratchpad/e1r2/`):
- NVRTC accepts `__assertfail` and `assert` **without any `#include`**.
- The cubin carries `__assertfail` as a driver-resolved extern (`EIATTR_EXTERNS`, relocation `R_CUDA_64`).
- Each failing check compiles to `CALL.ABS.NOINC` followed by `BPT.TRAP 0x1`.
- In the loop the guarded `LDG` is issued only **after** its check's branch, so a failing check cannot be preceded
  by the bad load. This holds because `__trap()` makes the failure path non-returning.

**Not verified: how the failure surfaces through the runtime.** This is **spike S-1**, the first thing the Coder
runs, before any other E1 code, on the workstation GPU (correctness only) in a child process.
- Expected: the wait after the launch (`submit_and_wait`) returns `CudaError::Driver { code: 710 }`
  (CUDA_ERROR_ASSERT, which `ffi::is_sticky` already lists). The driver prints the assert message to stderr.
- **Fallback A.** If the code is a fixed value other than 710 and other than 700 (for example 715 from the
  `__trap()`), AT-3157 pins that value. The Coder records the change in the QA report.
- **Fallback B.** If the code is 700 (illegal address) or varies over three runs, the Coder stops and returns the
  issue to the Architect (CLAUDE.md hard rule 5).
- S-1 also records whether the message appears on stderr. AT-3157 asserts the message only if it does.

**The trap's limits.** It checks the claim on the executions it sees, not for all inputs. That is why the bound
remains "trusted".

### 3.5 UB statement (W5, L2)

**The C++ rule.** The pointer `param + base` is formed at the base's declaration, possibly on paths where no read
follows. In C++ ([expr.add]), forming a pointer beyond the array object is undefined at evaluation, not merely
when the pointer is used.

**What E1 relies on.** E1 relies on NVRTC/NVVM lowering it to a `getelementptr` whose result is unused on those
paths. In LLVM an out-of-range `inbounds` result is poison only if used. So this is **C++-level UB tolerated by the
NVVM lowering**, in the same way the prelude relies on NVVM for the arithmetic right shift. The statement goes in
the new CU design section (§8).

**It does not arise for Q4.** The pointer is formed after both guards, with `row ≤ m − 1`, so
`rbase = row·nv ≤ (m−1)·nv` lies inside a correctly sized `w`.

**It is not new risk.** R5's timed `port_rowptr` cubins already do this.

### 3.6 The SPIR-V / Vulkan backend, and what catches a bogus annotation (W1)

**SPIR-V output.** On SPIR-V the annotation is validated (§2.3) and otherwise inert: no rewrite, no check and
byte-identical output (AT-3151 (c)). The Vulkan path keeps u32 semantics everywhere and does not evaluate the bound.

**The asymmetry is intended.** A launch with `bound > 2^32` is refused on CUDA and runs on Vulkan with the defined
wrapping semantics.

**Known gap (W1, thesis-relevant).** Since the SPIR-V is byte-identical, an agent that adds a **wrong**
`@hoist_index_base` passes every Vulkan-side check (`axc rewrite-verify`, the oracle, and the CUDA-vs-Vulkan
differential, which cannot see a wrap-only divergence below 16 GiB), while the CUDA kernel's domain changes. What catches it today:
- HIR, if the form is wrong;
- the launch check, if the bound as written exceeds 2^32;
- the device trap, in a checked build, on any execution that violates the claim. Silent divergence is possible only
  where `b + o ≥ 2^32`.

What does not catch it: nothing on Vulkan. Recorded as risk 1 (§10), with a named follow-up: `rewrite-verify`, and
any agent gate, flags an added or changed `@hoist_index_base` as an unverified trusted claim.

**A concrete silent-divergence construction** (the pessimistic r1 review):
- Kernel: `@hoist_index_base(w, n)`, `let base: u32 = off;`, a loop reading `w[base + i]`.
- Launch: `off = 2^32 − 16`, `n = 64`, and `w` bound with more than 2^32 elements (16 GiB+).
- The bound is 64, so the launch is accepted. The rewrite reads `w[2^32 + i − 16]`, while the language reads
  `w[i − 16]`: a different element.
- With a smaller binding, the rewrite reads 16 GiB or more past the base.

**Why no GPU test can show the divergence (W8).** The diverging addresses lie `2^32` elements apart, at least
16 GiB, beyond the 1 GiB test cap. The substitutes are AT-3154 (host refusal at the boundary) and AT-3157 (the trap
fires on a false claim, with and without a wrap).

### 3.7 Hand-off requirement for other consumers (W2)

"Fails closed against old runtimes" holds for `axc-runtime-cuda` only. The rule for everyone else goes in the CU
design section, the sidecar documentation and `R5-HANDOFF.md`:

> A consumer that compiles the emitted `.cu`, or loads its cubin, without `axc-runtime-cuda` must, for every launch
> of a kernel whose sidecar has `index_base_hoists`, evaluate each `bound` from that launch's arguments in checked
> 64-bit arithmetic. It must refuse the launch if a divisor is 0, if any step overflows, or if the bound exceeds
> 2^32.

**CUDA graphs.** A launch captured into a graph is checked once, at capture time (`dispatch`). A replay with
patched parameters bypasses the check. The engine uses no graphs today, as the pessimistic review verified in its
`exec.rs`, `pass.rs` and `runner.rs`. A future graph path must re-check on every parameter patch.

---

## 4. The CUDA sidecar: per-kernel schema 1001/1002 (B3 of the optimistic review)

**Constants** (`crates/axc-codegen-cuda/src/meta.rs`):
- `CUDA_META_SCHEMA_VERSION: u32 = 1001` keeps its name and value. It is the schema of every kernel without sites.
- A new `CUDA_META_SCHEMA_INDEX_BASE: u32 = 1002` is the schema of a kernel with at least one site.
- Both are outside the Vulkan loader's 1..=5.

**Serialisation.** Two fields are added, both skipped when empty or false, so every 1001 sidecar stays
byte-identical:

```rust
// CudaCodegenOptionsMeta (stays Copy, Eq; its one literal, emit.rs:156, gains the field)
#[serde(default, skip_serializing_if = "is_false")]
pub check_index_wrap: bool,

// CudaKernelMeta, a new LAST field, after `codegen_options` (serde writes struct order)
#[serde(default, skip_serializing_if = "Vec::is_empty")]
pub index_base_hoists: Vec<IndexBaseHoistMeta>,
```

`fn is_false(b: &bool) -> bool { !*b }` lives in meta.rs. Old sidecars, which lack both fields, still deserialise.

```rust
pub struct IndexBaseHoistMeta {
    pub buffer_position: u32, pub param: String, pub view: IndexBaseViewMeta,   // "vec4" | "scalar"
    pub sites: u32, pub bound: BoundTermMeta, pub bound_text: String,
    pub bound_status: BoundStatusMeta,                                       // "trusted" (the only value)
}
#[serde(rename_all = "lowercase")]
pub enum BoundTermMeta { Lit(u64), Scalar { member_index: u32, name: String },
                         Add(Box<BoundTermMeta>, Box<BoundTermMeta>), Mul(..), Div(..) }
```

`BoundTermMeta` is externally tagged. Q4's entry serialises as:

```json
"index_base_hoists": [
  { "buffer_position": 0, "param": "w", "view": "vec4", "sites": 2,
    "bound": {"mul": [{"scalar": {"member_index": 0, "name": "m"}},
                      {"mul": [{"lit": 9}, {"div": [{"scalar": {"member_index": 1, "name": "k"}}, {"lit": 256}]}]}]},
    "bound_text": "mul(m, mul(9, div(k, 256)))", "bound_status": "trusted" }
]
```

**Emission** (`emit.rs:118`, the only `CudaKernelMeta` literal in the workspace):
`schema_version = if hoists.is_empty() { 1001 } else { 1002 }`. Positions are mapped from HIR to the binding plan
(`member_index`, `buffer_position`) as `param_order` already does.

**Load rule** (`axc-runtime-cuda/src/module.rs:113`, replacing the strict equality). Let `want` be 1002 if
`index_base_hoists` is non-empty, else 1001. The load is accepted iff `schema_version == want`. Otherwise it fails
with the existing `MetaSchemaMismatch { got, expected: want }`. So:
- 1001 with no field: accepted;
- 1002 with a non-empty field: accepted;
- 1002 without the field, 1001 with the field, and any other number: refused.

A pre-E1 runtime refuses 1002, since it compares against 1001 strictly. That is fail-closed. The error enum does
not change.

**Assertions on 1001 today.** Each is checked and keeps its meaning, because its subject has no annotation:
- `meta.rs:73` (`CUDA_META_SCHEMA_VERSION == 1001`; a sibling assertion that 1002 lies outside 1..=5 is added);
- `axc-codegen-cuda/tests/golden.rs:156`;
- `axc-driver/tests/cuda_cli.rs:58`.

No existing test's expectation text changes.

**Readers of the sidecar** (from the optimistic review):
- `axc-runtime-cuda/src/module.rs`;
- `examples/matvec_pass.rs`;
- `examples/r5_static.rs`;
- `tests/common/mod.rs`;
- `axc-codegen-cuda/tests/golden.rs`;
- `axc-driver/tests/{cuda_cli,cuda_differential}.rs`;
- `axc-driver/src/q6k_oracle.rs`.

They all obtain metas from `emit_cuda` or deserialise them, and none builds a `CudaKernelMeta` literal. The engine
builds none and reads only `binding_plan`, through the runtime. Neither axc-py nor the MCP server reads CUDA sidecars.

---

## 5. Scope

**In scope:**
- the annotation;
- the HIR site analysis and errors;
- the CUDA emission;
- the sidecar (§4);
- the launch check;
- `--cuda-check-index-wrap`;
- annotating **`examples/q4k_matvec_v32.axc` only**;
- the R5 continuity work (§5.2);
- `scripts/cuda_identity.py` and its committed report;
- documentation.

**Out of scope:**
- any other kernel, Q6 included (its row term sits inside a shift, R5 B.4);
- automatic bound derivation (§3.2);
- the `rewrite-verify` gate for trusted claims (§3.6);
- read-write buffers and writes;
- a SPIR-V rewrite;
- the MCP server;
- timing claims;
- the engine's pin;
- refreshing the stale allowed-annotation list in `UnknownAnnotationInM0`'s message (§13, L3).

### 5.1 What is touched

| crate / path | change |
|---|---|
| `axc-hir` | new `index_base.rs`; `expr.rs` (field); `lower.rs` (whitelist arm, bound lowering, analysis call); `validate.rs` (7 error variants); `typecheck.rs` (4 literals); `lib.rs` (module) |
| `axc-codegen-cuda` | `emit.rs` (pointer line, read rewrite, site-hit count, bound lines, schema choice); `prelude.rs` (`Helper::IndexBaseCheck`); `meta.rs` (§4); `lib.rs` (exports); tests |
| `axc-runtime-cuda` | new `src/index_base.rs` (`prepare_index_base`, `check_index_base`, `push_u32`); `module.rs` (load rule, prepare); `stream.rs` (one call, first in `dispatch`); `error.rs` (`IndexBasePrecondition`, `IndexBaseBadScalar`, `IndexBaseRefusal`); `examples/r5_static.rs` (§5.2); `tests/e1_trap.rs` and the fixture `tests/fixtures/cu_e1_wrap.axc` |
| `axc-driver` | `cli.rs` and the compile path (flag); `tests/e1_cuda.rs` (new); `tests/cuda_differential.rs` (AT-3155) |
| `axc-optimize` | `src/enumerator.rs:681`, one line in a test fixture (§2.4) |
| `examples/q4k_matvec_v32.axc` | the annotation line plus comment lines |
| `scripts/` | `cuda_identity.py`, `e1_expected.txt` |
| docs and records | §8, plus `.pipeline/benchmarks/cuda/E1-IDENTITY.txt` |

**Not touched:** axc-lexer, axc-parser, axc-codegen (SPIR-V), axc-runtime (Vulkan), axc-py, the MCP server, and
axc-optimize apart from the one line.

**Existing tests that now run the annotated kernel (W11).** They must pass unmodified, and they now also exercise
the launch-check path:
- `cu2_cli.rs` AT-3091 and its neighbours: the Q4 picks, including `(128, 32)` and `(64, 32)`;
- `cuda_differential.rs` AT-3089 (shapes and picks), AT-3090b, both `guard_invalid_k` calls at lr32/tpb2 and
  lr256/tpb1, and the K = 4352 cases near lines 1807 and 1828.

### 5.2 R5 continuity, AT-3133 and the `85f58ed` line (B4 of the optimistic review, B5 of the pessimistic review)

**AT-3133 ends at E1.**
- R5's guarantee that no compiler crate changed held for every R5 commit, `85f58ed`..`2adeca6`. It is historical
  from E1 on, because E1 changes `axc-hir`, `axc-codegen-cuda`, `axc-driver/src` and `examples/q4k_matvec_v32.axc`
  by design.
- Before its first code commit, the Coder runs the old line once, as
  `git diff --exit-code 85f58ed <E1_BASE> -- <R5's path list>`. The output, nothing and exit 0, goes into the E1 QA
  report. This proves the guarantee held up to E1.
- `<E1_BASE>` is the last E1 design commit, the one both reviewers approve.

**CLAUDE.md:**
- **Removed:** the `git diff --exit-code 85f58ed -- …` line under the R5 static block.
- **Added:** an "E1 identity" block (§7, QA commands) with `cuda_identity.py` and `spirv_identity.py` run against a
  worktree of `<E1_BASE>`.
- **Unchanged:** the R5 static command stays as it is and keeps running AT-3125a/3127/3129/3141/3143, plus E1's
  AT-3156 and AT-3159 (same gates).

The R5 milestone text, `R5-HANDOFF.md` and the CHANGELOG get a sentence saying AT-3133 is historical as of E1 (§8).

**What protects R5's records after E1:**
- AT-3125a: the port, regenerated from `q4_port_source()`, equals the committed `kernels/*.cu`;
- AT-3127: the prelude helpers are pinned; the default prelude is unchanged;
- AT-3156: the emitter's Q4 cubins equal the committed `port_rowptr` cubins;
- AT-3159: `R5-STATIC.json` and `.md` regenerate equal, with the head stamp masked;
- `cuda_identity.py`: every other example's `.cu` and sidecar are unchanged.

**`q4_port_source()` in `r5_static.rs`.**
- It applies to `q4k_matvec_v32.axc` only.
- It returns the example's text minus the single line whose trimmed text starts with `@hoist_index_base(`, and it
  fails if there is not exactly one such line.
- Comment lines added by E1 do not matter: neither codegen emits source text or line information (the SPIR-V
  deny-list in `axc-codegen/src/emit.rs:1194`; the `.cu` prints only the three named annotations).
- Call sites: `regenerate_port` (r5_static.rs:819-821) and the test helper `port_artifact` (:2593-2595), both
  through one function `port_source(p: &PortPick)`. That function calls `q4_port_source()` when
  `p.example == "q4k_matvec_v32.axc"` and reads the file unchanged otherwise. Q6 picks and the H5 file are
  untouched.

**`R5-STATIC.*` regeneration** (AT-3159):
- The report gains an output-directory parameter. The default stays `bench_dir()`, so the CLI behaviour is
  unchanged.
- The test writes into a unique temp dir and compares with the committed files after **masking the head stamp**:
  the 40-hex value after `"generated_on_top_of":` is replaced by a placeholder in both texts, in the JSON and in
  the `.md` "Toolchain" line. The comparison is then byte for byte.
- The other toolchain fields (`nvrtc_path`, `nvrtc_sha256`, the tool versions) must match. That holds when the test
  is run, as CLAUDE.md's R5 static line runs it, with `AXC_R5_NVRTC_LIB` set to the library recorded there. With
  another library the test fails, as R5's own tests do.

`matvec_pass` keeps emitting from the example, so after a pin move its Q4 kernels **are** the rowptr form. That is
the adoption.

### 5.3 What the engine does to adopt (its decision; this milestone does not move the pin)

1. Move the pin to the E1 merge commit and rebuild the harness.
   - The Q4 kernels it emits are then byte-identical to the timed `port_rowptr_q4_*.cu`. Under the engine's NVRTC,
     whatever its version, the cubins are byte-identical to those it builds from the timed files.
   - Every other kernel's `.cu` and sidecar are byte-identical to the previous pin (`E1-IDENTITY.txt`), so their
     cubins are byte-identical under any one NVRTC. This is the engine's exit criterion for this step.
2. The Q4 sidecars have schema 1002, and the runtime from the same pin checks `m·9·(k/256) ≤ 2^32` per launch.
   Every engine shape is far below that.
3. Re-baseline under its ruling 2.
4. The hand-off requirement of §3.7 applies if the engine ever launches outside `CommandStream::dispatch`, for
   example through graphs.

---

## 6. M1: what is shipped, and what is recorded (decision, unchanged from r1)

**Only the confirmed form ships:** the `axc_ib0` form the confirming session timed. That means the u32 `rbase` kept,
a 64-bit pointer added, and no `__restrict__`. AT-3150 makes the shipped and timed texts identical.

**Two candidates are recorded, not built,** for a later position-controlled session the engine may choose to run:
1. **The 64-bit-row spelling (`a4_rowptr`).** It measured about 1.1 % more, but across sessions, not
   position-controlled. It is a different construct: it hoists an expression with 64-bit arithmetic, which changes
   the result beyond the u32 limit.
2. **The `h2` scheduling effect.**
   - `h2_q4_lr256` measured +1.3 % on 1024x4096 and +1.6 % on 4096x12288, post hoc. `h2_q4_lr160` measured
     +0.95 % on 12288x4096 (exploratory).
   - It is an NVRTC scheduling accident of a guard move, and it costs 44 registers.
   - Combined with E1, it is an untimed, source-only candidate.

`R5-HANDOFF.md` gets both, together with the verifier's finding: the delivered spelling gives about 6.6 %, not R5's
about 8 %, and the static facts do not tell the spellings apart.

---

## 7. Acceptance tests

**Gates (as in CLAUDE.md):**
- host-only tests run in `cargo test --workspace`;
- static tests need `AXC_ENABLE_R5_STATIC_TESTS=1` and `AXC_R5_NVRTC_LIB`;
- CUDA tests need `AXC_ENABLE_CUDA_TESTS=1`;
- differential tests also need `AXC_ENABLE_GPU_TESTS=1` and the NVIDIA ICD.

Which runs where:
- **Host-only CI:** AT-3150 … 3154 and AT-3158.
- **Workstation QA only:** AT-3155 and AT-3157 (GPU), AT-3156 (NVRTC 13.0.88), and AT-3159's static half.

No test measures time. Memory per test ≤ 1 GiB.

**Spike S-1 runs before everything (§3.4).** Its result (call, code, name, stderr) goes in the QA report, and
AT-3157 is written against it.

**AT-3150** (host-only, `crates/axc-driver/tests/e1_cuda.rs`) `e1_byte_identity_with_the_timed_cu`.
- The annotated example is compiled for CUDA at lr256/tpb1 and at lr160/tpb1.
- The `.cu` SHA-256 values equal §0's, and the files equal the committed `variants/port_rowptr_q4_*.cu` byte for
  byte.
- The sidecar has schema 1002 and exactly the `index_base_hoists` JSON of §4, with no `check_index_wrap` key.

**AT-3151** (host-only plus scripts) `e1_unchanged_without_the_annotation`.
- (a) The `axc-codegen-cuda` goldens pass untouched, and `git diff <E1_BASE> -- crates/axc-codegen-cuda/tests/golden`
  is empty.
- (b) `cuda_identity.py` (§7.1) reports every top-level example identical (rc, stderr, `.cu`, sidecar) except
  `q4k_matvec_v32.axc`, which is listed in `scripts/e1_expected.txt`. Its report is committed as
  `.pipeline/benchmarks/cuda/E1-IDENTITY.txt`.
- (c) `spirv_identity.py` reports `N/N identical`, `q4k_matvec_v32.axc` included (`.spv` and Vulkan sidecar).
- (d) `q4_port_source()` emits `.cu` byte-identical to the committed
  `.pipeline/benchmarks/cuda/kernels/q4k_matvec_v32_lr{256_bd256,160_bd160}.cu`.

**AT-3152** (host-only, `axc-hir` and `axc-codegen-cuda` unit tests) `e1_rule`. Small fixture kernels, with the exact
emitted text asserted.

Rewritten:
- the base on the left;
- the base on the right, which gives the same text;
- a scalar view (`const float* axc_ib0 = p1_x + (unsigned long long)b3_off;`);
- two pairs (two bases on one buffer, and two buffers), numbered in first-site order, with site numbers in walk
  order;
- the same buffer read twice with textually identical indices in two statements: two sites, distinct numbers;
- the base declared in a branch, with the read in a loop inside that branch;
- a `while` loop;
- **nested loops with the base declared in the outer loop body** and the read in the inner loop: the pointer line
  sits inside the outer body (L1, W9);
- a base initialised from a `let mut` (W9);
- one base used by a loop read and by a read outside every loop: only the loop read is rewritten, and the pointer
  is still emitted (W9);
- an other operand that contains the base, `rbase + (rbase + 1u32)`: rewritten to `axc_ib0[(b<k>_rbase + 1u)]`
  (W9).

Not rewritten (the text is identical to the un-annotated kernel's, apart from any site elsewhere):
- a `let mut` base;
- a parameter;
- a `for` variable;
- a base declared inside the innermost loop;
- **a base shadowed inside the loop by a same-named `let`**: no rewrite after the shadow (W9);
- both operands qualifying;
- a top node that is not an `add`;
- an `add` with no qualifying operand;
- a write;
- an unannotated readonly buffer.

Plus:
- no other emitter-generated name starts with `axc_ib`;
- the emitter's site-hit check fails with `Internal` on a hand-built table that has an unreached key, and on one
  with a key reached twice.

**AT-3153** (host-only) `e1_hir_errors`.
- Every row of §2.3 except `AmbiguousSite` has a fixture that yields exactly that error.
- `AmbiguousSite` is tested on the analysis function with a hand-built body.
- A two-error fixture reports both errors.
- `BadBound` fixtures:
  - a five-deep `mul` of `4294967295` (the 64-bit cap);
  - `div(k, 0)`;
  - a non-u32 identifier;
  - `?lr` in the bound of an unsubstituted source (W4).
- The same `?lr` source compiled with `--strategy-value lr=256` is accepted, and the sidecar shows `{"lit": 256}`
  (W4).
- `NoSite` is reported for `--target cuda` and for the default SPIR-V compile (CLI subprocess: exit code and
  message).

**AT-3154** (host-only, `axc-runtime-cuda` unit tests; pure functions, no driver) `e1_launch_check`.
- (a) **Load rule:**
  - 1001 with no field: accepted;
  - 1002 with the field: accepted;
  - 1002 without the field: refused;
  - 1001 with the field: refused;
  - 1003: refused.

  Each refusal carries the `got` and `expected` values. `prepare_index_base` refuses a `member_index` that names a
  non-u32 slot, or that does not exist.
- (b) **Evaluation:**
  - floor division;
  - `DivByZero` when `k` makes a divisor 0 (`div(256, k)` with `k = 0`);
  - **`Overflow`** for a hand-built meta with five nested `mul` of `4294967295`;
  - **`Overflow`** for `div(mul(4294967295, mul(4294967295, 4294967295)), 4294967295)`, an intermediate overflow
    that a `div` would bring back under 2^32: refused, fail-closed (B1);
  - `push_u32` reads little-endian at the slot offset, and refuses an offset past the blob.
- (c) **The Q4 table:** for each `k` in {4096, 4608, 12288, 256·2^16}:
  - the largest `m` with `m·9·(k/256) ≤ 2^32` is accepted;
  - `m + 1` gives `BoundAbove2p32` with the exact value;
  - the engine's four Q4 shapes are accepted.
- (d) **R5's index model tied to the emitter:**
  - The AT-3145 model runs against the annotated example's emitted `.cu`. The test asserts that the `.cu` contains
    the expressions the model copies: `axc_ib0[b13_vi]`, `axc_ib0[(9u * b17_fb)]`,
    `(unsigned long long)b8_rbase` and `const unsigned b8_rbase = (b6_row * b5_nv);`.
  - Every hoisted index is below `m·nv` for every enumerated row of the accepted shapes in (c).
- The order inside `dispatch` (the check runs first) is established by code review: QA confirms it in the diff.
  AT-3155 (d) shows it on the device.

**AT-3155** (CUDA + GPU, `crates/axc-driver/tests/cuda_differential.rs`) `e1_q4_differential`. Run on the shapes
AT-3089 uses, the engine's four Q4 shapes, and the picks lr256/tpb1, lr160/tpb1 and lr32/tpb2 (the last as in
`guard_invalid_k`).
- (a) The annotated build against the un-annotated build (`q4_port_source()`): y is bit-identical. Anti-vacuity:
  y is not all zero, and the two `.cu` texts differ.
- (b) **The checked annotated build (`check_index_wrap: true`) on every shape and pick:**
  - no launch fails;
  - y is bit-identical to (a)'s;
  - the checked `.cu` contains `axc_ib_chk(` exactly twice, with site numbers `0u` and `1u`, plus one
    `axc_ib_bound0` line.

  This is the GPU check of Q4's claim on every tested execution (B3).
- (c) The edge cases run through the annotated build, both unchecked and checked:
  - M = 0 writes nothing (one block, sentinel y, last and in its own context, as R5 AT-3143(b));
  - invalid K gives the NaN fill, bit-identical to the un-annotated kernel.

  Both launches pass the launch check: the bound is 0, and `m·9·16` respectively. No rewritten read executes.
- (d) **Refusal on the device:**
  - Small real buffers are bound, and `dispatch` is called with `m = ⌊2^32/(9·16)⌋ + 1`, `k = 4096`. It returns
    `IndexBasePrecondition { reason: BoundAbove2p32 }`.
  - A correct launch then follows on the same context and stream, and returns the right y.
  - If the refused call had launched, its reads would have faulted and poisoned the context. So the follow-up
    proves that nothing was launched and nothing was left marked busy.
- (e) The annotated example passes `port_case`: the f64 oracle and the CUDA-vs-Vulkan bound of CU §9. On Vulkan the
  annotation is inert.

**AT-3156** (static, `r5_static.rs`) `e1_emitter_cubins_load_order`.
- The annotated example's `.cu` at both picks, built with NVRTC 13.0.88 for sm_121: the cubin bytes equal R5's
  committed `port_rowptr_q4_lr{256,160}.cubin`.
- The load-order check gives `lane_first = true`, `w_reloads_in_loop = 0`, one lane LDG and one straddle LDG, and
  40 registers.

**AT-3157** (CUDA, `crates/axc-runtime-cuda/tests/e1_trap.rs`; each trapping case runs in its own child process, as
AT-3074 in `tests/gpu_stream.rs:368-413`) `e1_device_trap`.

The fixture `tests/fixtures/cu_e1_wrap.axc`:

```
@kernel
@workgroup(32, 1, 1)
@intent("E1 device-trap fixture")
@complexity(O(n))
@hoist_index_base(w, add(n, 16))
fn cu_e1_wrap(off: u32, n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void {
    let base: u32 = off;
    if gid(0u32) == 0u32 {
        for i in range(0u32, n) { y[i] = w[base + (i + 16u32)]; }
    }
    return;
}
```

Here `w[j] = 3j + 1`, and `n = 64` in every case.

| case | build | `off` | `w` length | expected |
|---|---|---|---|---|
| C0, the control (a check that always fires fails here) | checked and unchecked | 0 | 80 words | success; `y[i] = w[i + 16]` |
| C1, a false claim **without a wrap**, every address in bounds | unchecked | 100 | 180 words | success; `y[i] = w[116 + i]` |
| C1 | checked | 100 | 180 words | the wait fails with `Driver { code: 710 }` (or S-1's pinned code) |
| C2, a wrap | checked | `0xFFFFFFF0` | 80 words | the same code |

In C2 the first sum is 2^32. The language reads `w[0]`, in bounds. The unchecked build is never launched in C2.

**Why these cases discriminate:**
- In C1 every address is in bounds, and the unchecked build succeeds. So the failing code can only come from the
  check. It is asserted to equal 710 and to differ from 700 (CUDA_ERROR_ILLEGAL_ADDRESS).
- C0 rules out a check that fires unconditionally.
- C2 shows that the check runs before the wrapped load.

Also asserted:
- each child prints a sentinel, which the parent checks;
- the assert message on stderr, only if S-1 showed it appears;
- the checked `.cu` contains `__assertfail` exactly once (in the helper), and the unchecked one does not contain
  it.

**AT-3158** (host-only, CLI subprocess, `e1_cuda.rs`) `e1_cli`.
- `--cuda-check-index-wrap` with `--target cuda` exits 0, and the sidecar has `"check_index_wrap": true`.
  Without the flag the key is absent.
- On an unannotated kernel the flag gives a sidecar and `.cu` byte-identical to those built without it.
- With `--target spirv` the flag is refused with exit 2 and a message.
- An annotated kernel compiled for SPIR-V prints no `warning:`.

**AT-3159** (static plus host, `r5_static.rs`) `e1_r5_continuity`.
- `q4_port_source()` equals the example minus exactly the annotation line. It errors on zero lines or on two.
- `port_source` returns the Q6 example's text unchanged.
- R5's AT-3125a, AT-3127, AT-3129, AT-3141 and AT-3143 pass unchanged under their gates.
- The report regenerates into a temp dir and equals the committed `R5-STATIC.json` and `.md`, with the head stamp
  masked (§5.2).

### 7.1 `scripts/cuda_identity.py` (M3 of the optimistic review)

**Interface.** It mirrors `spirv_identity.py`: `--base-axc`, `--new-axc`, `--examples`, `--new-examples`, `--out`,
`--expect-changed FILE`, plus `--report FILE`.

**Hole values.** It imports `first_values` from `spirv_identity.py`, so the hole rule is identical: the first value
of every hole on each non-comment `@strategy {` line.

**What it runs.** For every top-level `*.axc` in `--examples`, non-recursive, it runs both binaries as:

    axc compile <file> --target cuda --all -o <out>/<side>/<stem>.cu --strategy-value name=v ...

Each side has its own output directory.

**"Identical" means, per example, all of the following:**
- equal exit codes;
- equal stderr, with the input and output paths replaced by fixed placeholders;
- the same set of produced file names;
- every produced file equal byte for byte, both the `.cu` and the `.cu.axc.meta.json` of every kernel.

**Other outcomes:**
- An example that fails on both sides with the same exit code and stderr counts as identical, listed `both-fail`.
  The coopmat examples that the CUDA target rejects land here.
- `--expect-changed FILE` takes one `<example>.axc <reason…>` per line, with `#` starting a comment. The check
  passes only if the set of changed examples equals the listed set.
- For E1, `scripts/e1_expected.txt` contains one line: `q4k_matvec_v32.axc e1-annotation`.

**Report.** The `--report` text holds:
- the base and new commit hashes;
- the SHA-256 of both `axc` binaries;
- one line per example: `identical`, `both-fail` or `expected-change`;
- the final `N/N identical (1 expected change)`.

It is committed as `.pipeline/benchmarks/cuda/E1-IDENTITY.txt`. This is the engine's "no other kernel changed"
evidence.

The script is not run in CI, like `spirv_identity.py`. It needs no GPU and no NVRTC.

### 7.2 QA commands

```
cargo test --workspace
cargo test -p axc-runtime-cuda --lib      # three times (AT-3154 is pure, but the crate's fake-driver tests share a lock)
AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda --test e1_trap -- --ignored --nocapture --test-threads=1
AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    cargo test -p axc-driver --features cuda --test cuda_differential -- --ignored --test-threads=1 e1_
# R5 static line as in CLAUDE.md (runs AT-3156, AT-3159 with R5's tests), WITHOUT the retired git-diff line
# E1 identity (the block that replaces the 85f58ed line in CLAUDE.md):
git worktree add "$SCRATCH/e1-base" <E1_BASE>
(cd "$SCRATCH/e1-base" && cargo build --release -p axc-driver) && cargo build --release -p axc-driver
python3 scripts/cuda_identity.py --base-axc "$SCRATCH/e1-base/target/release/axc" --new-axc target/release/axc \
    --examples "$SCRATCH/e1-base/examples" --new-examples examples --out "$SCRATCH/cuid" \
    --expect-changed scripts/e1_expected.txt --report .pipeline/benchmarks/cuda/E1-IDENTITY.txt
python3 scripts/spirv_identity.py --base-axc "$SCRATCH/e1-base/target/release/axc" --new-axc target/release/axc \
    --examples "$SCRATCH/e1-base/examples" --new-examples examples --out "$SCRATCH/spid"
git diff --exit-code 85f58ed <E1_BASE> -- crates/axc-lexer crates/axc-parser crates/axc-hir crates/axc-codegen \
    crates/axc-codegen-cuda crates/axc-driver/src crates/axc-optimize crates/axc-runtime ':(glob)examples/*.axc'   # once; AT-3133's last run
```

Plus the full CUDA QA lines of CLAUDE.md. The existing Q4 tests must pass unmodified (§5.1, W11).

---

## 8. Documentation

- **`examples/q4k_matvec_v32.axc`:** the annotation and a comment. The comment gives R5 B.3.0's derivation of
  `m·9·(k/256)`, the verbatim sentence from the top of this document, and a pointer to E1.
- **CU-cuda-backend.md:** a new section on `@hoist_index_base` covering:
  - the claim on u32 values;
  - the rule;
  - the emitted form;
  - the sidecar of §4;
  - the launch check;
  - the device trap and the CU5 `--debug` rule;
  - the C++ UB statement (§3.5);
  - the Vulkan inertness and the known gap (§3.6);
  - the hand-off requirement (§3.7).
- **DESIGN.md:** the annotation, under **trusted claims (not verified)**, with the verbatim sentence. If DESIGN.md
  has no such group, add one, and do not list the annotation among the verified annotations. Correct any
  comparison with `@precondition`.
- **CHANGELOG.md:** `[Unreleased] — E1 (AT-3150..3159)`, with the verbatim sentence and a note that AT-3133 is
  historical as of E1.
- **CLAUDE.md:**
  - the feature-set line, with the verbatim sentence;
  - `--cuda-check-index-wrap`;
  - the E1 identity block, which **replaces** the `85f58ed` line (§5.2);
  - the hand-off requirement, one line.
- **`R5-HANDOFF.md`:** the adoption steps (§5.3), the two recorded candidates (§6), the hand-off requirement (§3.7)
  and AT-3133's end.
- **`R5-small-matvec.md`:** one status line saying AT-3133 is historical as of E1 (no other edit).

---

## 9. Estimate (M5 of the optimistic review)

| part | lines |
|---|---|
| HIR: annotation arm, bound lowering and the 64-bit cap, site analysis (loop/binding depth, span guard), 7 errors with messages | 350–500 |
| CUDA codegen: pointer line, read rewrite, site-hit count, bound lines, `Helper::IndexBaseCheck`, option, meta types and serde, schema choice | 200–300 |
| runtime: load rule, `prepare_index_base`, `check_index_base`, `push_u32`, error types | 180–260 |
| driver: CLI flag; `r5_static` (`port_source`, report output dir) | 80–130 |
| `scripts/cuda_identity.py` | 180–230 |
| tests AT-3150 … 3159, spike S-1, fixtures | 950–1,250 |
| documentation | text |

The total is about **1,950–2,650 lines**. **Plan for two pipeline cycles.** The HIR analysis is new code with a
soundness role, and spike S-1 can trigger fallback A.

---

## 10. Risks

1. **The trusted claim (W1).** A wrong bound on some future kernel silently changes CUDA results wherever
   `b + o ≥ 2^32` (§3.6 construction).
   - Mitigations: HIR form checks, `NoSite`, the 64-bit cap, the launch check, and the device trap in tests.
   - Gaps: nothing on Vulkan catches it. The follow-ups are the `rewrite-verify` trusted-claim gate and automatic
     derivation.
2. **Consumers outside `axc-runtime-cuda`** get no check unless they follow §3.7, and graph replays with patched
   parameters bypass it.
3. **Spike S-1 fails** (the trap's code is 700 or unstable). Fallback B returns the issue to the Architect. Nothing
   that ships depends on the trap.
4. **NVRTC versions.** The performance evidence is for NVRTC 13.0.88 on sm_121. The text identity holds for any
   NVRTC.
5. **The schema bump.** A pre-E1 runtime cannot load the Q4 kernel. That is intended: it fails closed.
6. **R5 tests silently changing meaning.** Handled by `port_source`/`q4_port_source()` and AT-3159. AT-3133 is
   retired explicitly, not left failing.
7. **The span key.** It is guarded twice (§2.4). A future desugaring that duplicates an index expression is
   refused by `AmbiguousSite`, never miscompiled.

---

## 11. Coder must not

- change the emitted text of any kernel without the annotation, or re-bless any golden;
- emit anything for the annotation on SPIR-V;
- add `__restrict__`, alignment hints or a 64-bit row computation to the emitted form, or emit any check in the
  default build (each would break AT-3150);
- annotate any example other than `q4k_matvec_v32.axc`;
- describe the annotation as verified, or in other words than the verbatim sentence;
- write AT-3157 before spike S-1 has run;
- time anything, push, ssh, or touch `.pipeline/history/*.jsonl` or the engine repository.

---

## 12. Architect output

```json
{
  "verdict": "PROPOSED",
  "agent": "architect",
  "milestone_id": "E1-hoist-index-base",
  "revision": "r2",
  "summary": "Ship the confirmed row-pointer form as @hoist_index_base(buffer, bound): form verified, bound trusted, launch checked against 2^32, optional device trap. HIR computes rewritten sites into KernelBodyTyped.index_base (keyed by index-expression span, guarded twice); the CUDA emitter hoists axc_ib<N> after the base's declaration; SPIR-V is inert and byte-identical. Sidecar schema 1002 only for kernels with sites (serde-skipped fields keep 1001 byte-identical). The runtime evaluates the bound in checked u64 as the first step of dispatch and refuses on overflow, zero divisor or > 2^32. The opt-in checked build asserts base+index < bound per read via __assertfail (spike S-1 pins the error code); AT-3155 runs it on every Q4 shape. Only q4k_matvec_v32.axc is annotated; its .cu equals the timed files (AT-3150). AT-3133 retires at E1; cuda_identity.py's committed report and AT-3159 protect R5's records.",
  "acceptance_tests": ["AT-3150", "AT-3151", "AT-3152", "AT-3153", "AT-3154", "AT-3155", "AT-3156", "AT-3157", "AT-3158", "AT-3159"],
  "spikes": ["S-1"],
  "crates_touched": ["axc-hir", "axc-codegen-cuda", "axc-runtime-cuda", "axc-driver", "axc-optimize (one test-fixture line)"],
  "crates_not_touched": ["axc-lexer", "axc-parser", "axc-codegen", "axc-runtime", "axc-py"],
  "spirv_capabilities_required": [],
  "open_questions": []
}
```

---

## 13. Change log, r1 → r2

**Optimistic review (`e1_design_optimistic_r1.json`):**

| item | resolution |
|---|---|
| B1: the result's location breaks the crates said to be untouched | The result lives on `KernelBodyTyped.index_base` (§2.4), carried through hole resolution by the body clone. Every `KernelBodyTyped` literal is listed: 4 in axc-hir and 1 test line in axc-optimize. `KernelAnnotations` and its 9 literal sites are untouched. §5.1 and §12 are corrected. |
| B2: how the emitter recognises a site | The key is the `(start, end)` span of the index expression, with the HIR uniqueness guard `AmbiguousSite` and the emitter's exactly-once hit count. Site numbers are stored by HIR in walk order (§2.2, §2.4). |
| B3: the schema against the serde code | §4: two constants; `skip_serializing_if` on both new fields; the load rule `schema == (field ? 1002 : 1001)`; `emit.rs:118` is the only meta literal; the 1001 assertions are listed and unchanged. |
| B4: AT-3159 byte identity, the AT-3133 line, the `q4_port_source` call sites | §5.2: the head stamp is masked, with a report output dir; AT-3133 is retired with a last run recorded; the CLAUDE.md line is replaced by the E1 identity block; `port_source` is keyed on the Q4 example; the call sites are named. |
| B5: AT-3154 cannot run on the fake driver | AT-3154 tests pure functions (`prepare_index_base`, `check_index_base`, `push_u32`) with no driver. The ordering is shown by code review and on the device (AT-3155 (d)). "Zero launch calls" is dropped. |
| M1: u128 overflow | Checked u64 with an `Overflow` refusal (§3.3), plus HIR's 64-bit cap (§2.1). Tests are in AT-3153 and AT-3154 (b). |
| M2: "pack_args already decodes" | Corrected. `push_u32` is specified, and the slot type is checked at load (§3.3). |
| M3: `cuda_identity.py` | Specified in §7.1. The report is committed as `E1-IDENTITY.txt`, and the expected-change file format is given. |
| M4: the helper text and stderr line | The exact helper text is in §3.4. The stderr assertion depends on S-1. The test file and the leg are named (§7). |
| M5: the estimate | 1,950–2,650 lines, two cycles (§9). |
| L1: an outer-loop base fixture | Added to AT-3152. |
| L2: the UB note's anchor | §3.5. It goes into the new CU design section (§8). |
| L3: the CLAUDE.md list and validate.rs's message | CLAUDE.md items are added (§8). **Not adopted:** the `UnknownAnnotationInM0` message list. It is already stale (it omits `@strategy`, `@subgroup_size` and `@optimization_log`), refreshing it is a separate cleanup, and changing it here would alter an unrelated diagnostic (§5, out of scope). |

**Pessimistic review (`e1_design_pessimistic_r1.json`):**

| item | resolution |
|---|---|
| B1: u128 overflow wraps into acceptance | Checked u64; overflow refuses even when a later `div` would bring the value back; HIR's 64-bit cap; both test chains are in AT-3154 (b). |
| B2: AT-3157 cannot tell the trap from a fault | The check fails through `__assertfail` + `__trap()`: code 710, asserted to differ from 700. Case C1 (a false claim, every address in bounds, the unchecked build succeeds) makes 710 attributable only to the check. The C0 control and the C2 wrap are added. NVRTC acceptance and the load ordering are verified CPU-only. How the failure surfaces is spike S-1, with fallbacks A and B (§3.4). |
| B3: no GPU check of the Q4 claim | AT-3155 (b) runs the checked Q4 build on every shape and pick, the edge cases included. The trap now checks `b + o < bound`, the claim itself, not only no-wrap. |
| B4: dishonest user-facing wording | The verbatim sentence is in every user-facing place (top of document, §8). "Verified intent" and "same trust class as `@precondition`" are removed. The annotation goes under trusted claims, and the sidecar has `"bound_status": "trusted"`. |
| B5: AT-3133 and the `85f58ed` line fail by construction | Retired explicitly, with a last run up to `<E1_BASE>`; replaced in CLAUDE.md; recorded in R5-HANDOFF, CHANGELOG and the R5 milestone (§5.2, §8). |
| W1: a bogus annotation passes Vulkan checks | §3.6 says what catches it and what does not. Recorded as risk 1, with the `rewrite-verify` follow-up. |
| W2: consumers outside the runtime | The hand-off requirement and the graph caveat (§3.7). |
| W3: the claim on u32 values | §2.0. |
| W4: strategy holes | §2.1, with tests for both paths in AT-3153. |
| W5: C++ UB | §3.5. |
| W6: hot-path cost | Pre-lowered at load, no allocation per launch. The cost is outside the timed evidence and is covered by the re-baseline (§3.3). |
| W7: "after the declaration line" | Now "after the declaration statement" (§2.5). |
| W8: silent divergence is untestable | §3.6, with the reason and the substitutes. |
| W9: missing fixtures | All five are added to AT-3152. |
| W10: CU5 `--debug` | `--debug` will imply `check_index_wrap` (§3.4). |
| W11: affected existing tests | Listed in §5.1. |
