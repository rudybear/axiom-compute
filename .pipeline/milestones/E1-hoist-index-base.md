# E1: `@hoist_index_base`, a loop-invariant 64-bit base for readonly buffer reads (CUDA)

**Status:** APPROVED (r3); **r7 adds the request's assignment to the gate's compared set and states what a
certificate covers** (§18); **r6 records four implementation rulings on §3.8** (§17); **r5 makes §3.8's comparison cover the whole declared strategy space** (B-r4-1, §16);
**r4 amended §3.8 after code review** (the pessimistic code reviewer's B1, W2 and W3:
the gate now compares the claimed kernels' CUDA output, across every kernel of the file; schema-1002 loads check
the source hash; §15). Both reviewers approved r2 (the pessimistic reviewer on conditions A1 and A2, with no
further round). r3 folds in A1, A2, C1, N1–N3 and the r2 warnings, and adds the `rewrite-verify` trusted-claim gate
(§3.8), so the Coder implements from this one text. The change logs are §13 (r1 → r2) and §14 (r2 → r3). This
milestone changes compiler crates, so it gets the full pipeline.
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
   - **Loop headers (r3, W2).** A read in a `while` condition is inside that `while` loop, since it is evaluated on
     every iteration. A read in a `for` range bound (start, end or step) is outside that `for` loop, since it is
     evaluated once, before the loop. The innermost enclosing loop of a `for`-bound read is therefore the next loop
     out, if any.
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
  `axc_ib` is reserved for E1. A unit test asserts that every emitter-generated name starting with it is one of
  E1's own: `axc_ib<N>` (N a decimal number), `axc_ib_div`, `axc_ib_chk` or `axc_ib_bound<B>`. These cannot
  collide, because `axc_ib<N>` continues with a digit and the others with `_` (r3, A2).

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

**A false claim without a wrap is harmless (r3, W3).** If `b + o ≥ bound` but `b + o < 2^32`, the rewritten read
accesses the same element as the language, and the result is the language's. Only the checked build objects
(AT-3157 C1). So the bound matters only through the 2^32 launch check, and **the trusted risk is exactly the wrap
risk**: a wrong claim changes results only on an executed read with `b + o ≥ 2^32`.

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

**Verified CPU-only for the Architect, against NVRTC 13.0.88 only** (sm_121, scratch
`/tmp/claude-1000/s/439074639991/scratchpad/e1r2/`):
- NVRTC 13.0.88 accepts `__assertfail` and `assert` **without any `#include`**. `__assertfail` is an undocumented
  NVRTC builtin, and no other NVRTC version was checked (r3, W4/N2). The checked build is test-only, so this is no
  shipping risk. The emitter adds no declaration. If another NVRTC rejects the helper, the checked build fails to
  compile there: loudly, never silently.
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
- The QA report states which NVRTC library and version S-1 ran with.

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

**A bogus annotation and the Vulkan side (W1).** The SPIR-V is byte-identical with or without the annotation. So
the oracle and the CUDA-vs-Vulkan differential cannot see a wrong `@hoist_index_base`; the differential cannot see
a wrap-only divergence at the sizes tests use. Without E1's gate, `axc rewrite-verify` would return PASS for a
rewrite that adds one. What catches a wrong annotation:
- HIR, if the form is wrong;
- **`axc rewrite-verify` and the MCP `verify_rewrite` tool, which REJECT any rewrite that adds or changes a
  `@hoist_index_base` (§3.8, built in E1).** The project's verifier therefore never certifies a trusted claim it
  has not seen;
- the launch check, if the bound as written exceeds 2^32;
- the device trap, in a checked build, on any execution that violates the claim. Silent divergence is possible only
  where `b + o ≥ 2^32`.

A hand-written annotation is still trusted, and only the launch check and the trap guard it (risk 1, §10).

**Divergence at ordinary sizes (r3, W1).** `b + o ≥ 2^32` is not only a 16 GiB matter. The u32 "negative offset"
idiom reaches it on any buffer:
- `w[base + (i - 1u32)]` at `i = 0` is legal, with defined wrapping in the language.
- The rule matches it: a top-level `add`, a qualifying base, and a subtraction as the other operand.
- With a bogus bound such as `n`, the launch check passes, and the rewrite reads about 2^32 elements past the base.
  That is UB: usually a fault, possibly silent data.
- The checked build catches it on any tested input, because `b + o ≥ 2^32 ≥ bound`. The `rewrite-verify` gate
  rejects the rewrite that introduces the annotation.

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

### 3.8 The trusted-claim gate in `axc rewrite-verify` (r3, decision: built in E1; r4: what is compared)

**Why it is in E1.** Once the annotation exists, a verifier that returns PASS for a rewrite adding an unchecked
claim contradicts the thesis: the compiler verifies what the LLM claims. Deferral would rest on there being no
agent-facing CUDA path today. That is a fact about the present, not a guard, so the gate ships with the
annotation. It is CPU-only.

**What r3 missed (code review B1, reproduced).** The claim (§2.0) is a statement about the reads it covers and
about the values of their base and other operands, not about the annotation's text. r3's gate compared only
(buffer, bound text). A rewrite can keep `@hoist_index_base(x, add(n, n))` word for word and still change the
claim's meaning:
- **A new site.** `x[(base + i) - 1u32]` is not a site. `x[base + (i - 1u32)]` is a site, and it is equal in u32
  arithmetic. At `i = 0` the CUDA build reads about 2^32 elements past the base, while the language reads
  `x[n - 1]`. The launch check passes, and the Vulkan differential passes.
- **A new meaning for an existing site.** The site's rendering is unchanged, but the base's initialiser or a loop
  bound changes, so the values of `b + o` change.

**Decision (r4): option (a), conservative.** A rewrite that **keeps or adds** a claim on a kernel is accepted by
the gate only if that kernel's CUDA program is **unchanged**. Removing a claim still passes.

**Why (a) and not (b).** Option (b) compared canonical site renderings: buffer, base binding, other operand, and
site count and order. It does not see the second case above. The claim's meaning depends on everything that
determines the operand values: the base's initialiser chain, loop bounds, guards and clamps. Covering all of that
is exactly the bound-derivation problem E1 does not solve (§3.2). A trusted claim is the author's statement about
one specific program, so any change to that program voids it.

**What this means for the tool.** `rewrite-verify` cannot certify a rewrite of a kernel that keeps a claim. That is
the right behaviour for a trusted claim. The route to a verified rewrite is:
1. the rewrite drops the claim, and the gate passes;
2. a person re-adds the claim to the verified program and re-establishes it (hand proof, plus the checked-build
   tests).

**"Unchanged", made precise (r5: over the whole declared strategy space, B-r4-1).** Hole substitution
(`substitute_strategy_holes`, `lib.rs:584-596`) replaces each `?name` and strips every `@strategy` block before
the front end. So a comparison at one assignment cannot see a widened candidate list, or a literal turned into a
hole. The gate therefore **ignores the request's assignments** and compares the whole space.

1. **Identical strategy space.** Take the file-level hole map: every hole declared in any `@strategy` block of the
   file, name → candidate list in source order. It is read from the **parsed AST** (`axc_parser`), not from the
   text and not from HIR. It is the map textual substitution acts on.
   - **r6 correction.** Raw text with a hole reference in an expression (`range(0u32, ?t)`) does **not** parse. So the
     map is read from the AST of the token stream in which every `?ident` reference token (`TokenKind::OptHole`)
     is replaced by the integer literal `1`. Declarations `?[…]` are other tokens and are untouched.
   - If the rewritten file cannot be read this way and has **no** `@hoist_index_base` annotation token, the gate
     passes: there is no claim to keep or add. The file has already compiled for SPIR-V at step 1.
   - If the rewritten file has the token, or the original file cannot be read while the rewrite has a claim, the
     result is `Verdict::Error`, stage `interface` (fail closed).
   If the rewritten file has any claim, the two files' maps must be equal: the same names, and the same candidate
   lists in the same order. Otherwise the result is Reject, with the differing hole names in `strategy_changed`.
2. **Every assignment.** The space is the cartesian product of the candidate lists. When several declarations name
   the same hole (two kernels of one file), that hole's axis is the **ordered, de-duplicated union** of their lists
   (r6). Substitution is file-global, so any value of any declaration can reach every kernel. Enumerating the union
   is at least as strict as each kernel's own list; the cap counts the union product. The maps compared in step 1
   still keep each declaration's own list, so a change to any one declaration is `strategy_changed`; a file without holes has one
   empty assignment. If the product has more than **256** assignments, the result is Reject with
   `space_exceeds_cap = Some(size)`, fail closed. Otherwise, for **every** assignment and every claimed kernel `K`,
   `K` is emitted on both sides. Emission uses default options (no trap), through the same substitution and front
   end as `compile_module_all_cuda`, but silent (no warnings printed). `K` is unchanged iff, at every assignment:
   - the emitted `.cu` text is byte-identical; and
   - the sidecar's `index_base_hoists` are equal.

   Any difference, or an emission failure on either side at any assignment, puts `K` in `body_changed`. A front
   end that fails on either side at some assignment puts every claimed kernel in `body_changed`. This is
   over-strict when both sides fail alike, for example at a union value outside one kernel's own list, but never
   lenient.
   - **Changed bounds (r6).** For a buffer already reported in `changed`, the hoist entry's bound fields (`bound`,
     `bound_text`, `bound_status`) are left out of this comparison, while `buffer_position`, `param`, `view` and
     `sites` still count. The bound is not in the default `.cu`, so a bound-only edit gives `changed` with
     `body_changed == []`, as AT-3158 (b) "changed bound" states. The verdict is Reject in either case, so this only
     keeps the report precise.
3. **The request's assignment is compared too (r7, code re-review B1-r2; replaces r5's "the request's assignments
   play no part").**
   - Neither `rewrite-verify` nor `substitute_strategy_holes` limits an assignment to the declared candidates, and
     the Vulkan differential runs at the request's assignment.
   - So a rewrite identical at every candidate value can differ at the request's value. Reproduced: `t: ?[5]`, with
     `(n + ?t) - ?t` in the original against `(n + ?t) - 5` in the rewrite, verified with `--strategy-value t=99`.
     The CUDA reads 16 GiB past the base, while the language, and so the differential, agree.
   - Decision **(a)**. The compared set is the candidate product **plus the request's assignment `req.assignments`
     exactly as the step-1 compiles used it**, added as one more point when it is not already in the product. The
     step-1 compiles succeeded at that point on both sides, so an emission or front-end failure there is a
     difference and rejects. The cap of 256 counts the product; the request's point is the one extra.
   - With an empty request on a file that references holes, step 1 has already failed (unresolved holes). With no
     hole references, the empty point is equivalent to every product point.
   - A hole that is used but declared nowhere, and not assigned by the request, stays unsubstituted. Emission then
     fails, and the gate rejects (fail closed).
   - **Not adopted:** (b), refusing off-candidate request values whenever a claim is kept. (a) already covers the
     request's point, and (b) would add a rule that the compile paths do not follow (§3.8.1).

**What a certificate covers (r7; stated in DESIGN.md and the M3.16 sub-kind line too).** A `rewrite-verify` PASS on
a file whose rewrite keeps a claim certifies that every claimed kernel's CUDA program, and its claims, are
unchanged at exactly:
- every assignment of the declared candidate product; and
- the request's assignment.

Compiling the certified file later at any other `--strategy-value` lies outside the certificate, on CUDA as on
Vulkan, whose differential also ran at the request's assignment only.

For Q4 the space is 1×1 (`lr: ?[256]`, `tpb: ?[1]`), so AT-3150 and the Q4 cases are unaffected.

### 3.8.1 Off-candidate values at compile time (r7)

**They are accepted, and must stay accepted.** `axc compile --strategy-value`, `substitute_strategy_holes` and the
engine's harness (`axiom-llm-engine/crates/engine/src/kernels.rs:41` calls `substitute_strategy_holes` with its
own values) accept any value. The shipped Q4 picks rely on this:
- `lr=160` is not in `lr: ?[256]`, yet it is one of AT-3150's two byte-identical picks;
- it is the engine's 12288x4096 and 4096x4096 Q4 pick;
- AT-3155 also runs lr32/tpb2.

Rejecting off-candidate values for claimed kernels would break the shipped form and the adoption. A candidate list
is the autotuner's search space, not the set of legal programs. Rejecting them everywhere would change behaviour for
every unclaimed kernel, and is **out of scope**.

**Why this is not a hole.**
- The claim is the author's statement about the source **as compiled at whatever assignment the author uses**,
  not only at the candidates. Holes are refused inside the bound (§2.1), so the bound is assignment-independent.
- The author of a claim whose truth depends on a hole value must prove it for every value they compile at, or must
  not annotate. The same holds for the CUDA and Vulkan compile paths alike.
- For Q4 the hand proof (R5 B.3.0: the row clamp, `vi < nv`, `9·fb ≤ v0 < nv`) does not depend on `lr` or `tpb`.
  AT-3155 (b) checks the claim on the GPU at lr256, lr160 and lr32/tpb2, two of them off-candidate.
- The launch check and the opt-in device trap apply at every assignment.
- The gap would be an **agent** compiling a certified rewrite at an uncertified value. The certificate does not
  cover that (above). Any agent-facing CUDA path must compile at the certified assignments: the candidate product
  or the verified request's assignment. Recorded in §10 risk 1.

The `.cu` text is a function of the kernel's HIR only (§5.2): comments and layout do not matter, while every change
to a statement, an expression, a binding or the `@intent` text does. This is stricter than "same claim meaning",
never weaker. Equal `.cu` text means the same CUDA program, so the claim's meaning is the same.

**Every kernel of the file (r4, code review W3).** The gate does not follow the request's `--kernel` selection. It
lowers both whole files and considers every kernel `K` of the rewritten file that has at least one claim:
- if the original has no kernel named `K`: reject (`added`, all of `K`'s claims);
- otherwise apply the r3 claim comparison per buffer (`added`, `changed`) and the r4 program comparison
  (`body_changed`).

Kernels without claims in the rewrite are not examined, so removing claims passes. CUDA emission of a claimed
kernel failing on either side rejects, fail closed, with the codegen error in the detail. Kernels without claims
are not emitted, so an unrelated cooperative-matrix kernel in the file does not block the gate.

**Where.** `crates/axc-driver/src/rewrite_verify.rs`:
- `index_base_claims` becomes per file. It returns, for each kernel name, the claim map (buffer → canonical bound
  text) and, for each kernel with claims, its default CUDA artifact (or the codegen error).
- `diff_trusted_claims` takes the two per-file maps.
- `index_base_claims` reuses `front_end` and `emit_cuda`, but prints nothing.

**When it runs.** In `verify_rewrite`, immediately after the interface gate (`diff_interface`) and before the
preflight. Both sources have already compiled for SPIR-V, so lowering cannot fail. If it does, that is
`Verdict::Error` with stage `interface`.

**The mismatch kind.** It is still the one closed-set variant `"sub": "trusted_claim_changed"`, with a third field:

```rust
TrustedClaimChanged {
    added: Vec<String>,          // "K.w: <bound text>", sorted
    changed: Vec<String>,        // "K.w: <bound text>" (the rewritten text), sorted
    body_changed: Vec<String>,   // kernel names whose claimed CUDA program differs (or fails to emit) at some assignment, sorted
    strategy_changed: Vec<String>,  // r5: hole names declared on one side only or with different candidate lists, sorted
    space_exceeds_cap: Option<u64>, // r5: the product size when it exceeds 256 (no kernel is emitted then)
}
```

The reason is the existing `interface_mismatch` kind, and `Verdict` is unchanged. Entries are now qualified by
kernel name. The r3 entries were unqualified, and AT-3158 (b) is updated to match. The M3.16 spec line, DESIGN.md
and the CHANGELOG say what is compared: claims per kernel, and the claimed kernels' CUDA output. The MCP
`verify_rewrite` tool inherits the gate through the same core.

**Scope.** About 60–90 lines of code on top of r3's gate, plus AT-3158 (b) r4. It touches only
`axc-driver/src/rewrite_verify.rs`.

### 3.9 The source hash at load (r4, code review W2)

**Decision: a partial fix in E1, the rest recorded.** `load_kernel` compiles `art.source` but takes the launch
check from `art.meta`, and nothing ties the two together.
- **Fix.** For a **schema-1002** sidecar, `load_kernel` requires `xxh3_64(art.source) == art.meta.source_hash`.
  Otherwise it refuses the load with a new `CudaError::SourceHashMismatch { kernel, expected, got }`, before
  NVRTC. This ties a launch check to the source it was emitted with: a 1002 sidecar paired with an edited or stale
  `.cu` is refused. It affects no existing path. Every 1002 artifact comes straight from `emit_cuda`, including
  the checked build, whose meta has its own hash.
- **Not fixed: dropping the hoists and writing schema 1001.** Neither a hash check on 1001 nor refusing `axc_ib`
  text under 1001 can be added:
  - R5's tools and tests load the timed `port_rowptr` variant text with the port's 1001 meta (`r5_static.rs`
    `port_artifact`, ≈ 2620) on purpose. These are hand variants, timed unchecked.
  - Refusing would break AT-3129/3141/3143.
- **What the check covers, and what it does not (r7, code re-review W2-r2).**
  - It covers a **schema-1002** sidecar paired with a `.cu` other than the one it was emitted with (edited or
    stale). That load is refused.
  - It does **not** cover a sidecar edited down to **schema 1001** with `index_base_hoists` removed, kept next to the
    hoisted `.cu`. That pair loads with no launch check and no hash check, because 1001 loads are never
    hash-checked.
  - The possible close is recorded as a follow-up: tag R5's hand-variant loads explicitly as unchecked variants,
    then hash-check 1001 too.
- **Why leaving that open is acceptable.** The sidecar is a trusted input of the runtime, like the binding plan,
  whose tampering already permits out-of-bounds launches. The engine compiles from `.axc` in-process
  (`kernels.rs`, verified by the reviewer). Consumers that keep files apart are bound by §3.7.

The case is recorded in §10 risk 2.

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
- the `rewrite-verify` trusted-claim gate (§3.8);
- documentation.

**Out of scope:**
- any other kernel, Q6 included (its row term sits inside a shift, R5 B.4);
- automatic bound derivation (§3.2);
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
| `axc-driver` | `cli.rs` and the compile path (flag); `src/rewrite_verify.rs` (the §3.8 gate, the `TrustedClaimChanged` variant, and any `match` on `InterfaceMismatch` that must name it); `tests/e1_cuda.rs` (new); `tests/cuda_differential.rs` (AT-3155) |
| `axc-optimize` | `src/enumerator.rs:681`, one line in a test fixture (§2.4) |
| `examples/q4k_matvec_v32.axc` | the annotation line plus comment lines |
| `scripts/` | `cuda_identity.py`, `e1_expected.txt` |
| docs and records | §8, plus `.pipeline/benchmarks/cuda/E1-IDENTITY.txt` |

**Not touched:** axc-lexer, axc-parser, axc-codegen (SPIR-V), axc-runtime (Vulkan), axc-py, and axc-optimize apart
from the one line. The MCP server's code is untouched: its `verify_rewrite` tool calls the core in
`rewrite_verify.rs`, so it gets the gate through that call (§3.8). `.pipeline/milestones/M3.16-axc-rewrite.md` gets
one line for the new sub-kind.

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

**`R5-STATIC.*` regeneration** (AT-3159). Decision (r3, C1): an output-directory parameter. A scratch worktree is
not used.
- **Inputs are always read from the committed tree** (`repo_root()`): the Hand variants' `.cu` and `.diff`
  (`variants_dir()`), the committed `kernels/*`, the spike files, `mv.cu`, the E5 raw files and the examples.
- **Every output goes under the out dir:** the variants' `.cu`, `.cubin`, `.sass` and resource files in
  `<out>/variants/`, and `<out>/R5-STATIC.json` and `<out>/R5-STATIC.md`.
- **The Hand `.cu` and `.diff` files are copied into `<out>/variants/` first.** They are inputs that also appear in
  the report's file list. After that:
  - every read of a file the run itself produces goes to `<out>/variants/`, for example the Wide-of-variant bases'
    `NAME.cubin` (r5_static.rs ≈ 1375);
  - the `files` hash block (≈ 1237, 1439) is computed over `<out>/variants/`.
- **The default out dir is `bench_dir()`**, with `<out>/variants/` equal to `variants_dir()`, and the copy is
  skipped when source and destination are the same path. So the CLI behaviour and the committed outputs are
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
   - `cuda_identity.py` covers one pick per example: the first value of every hole. The engine's five timed picks
     go beyond that: Q4 lr256 and lr160; Q6 lr256/bd256, lr256/bd512 and lr384. They are covered by R5's AT-3125a,
     which regenerates the five committed `kernels/*.cu` from `examples/` (the Q4 picks through
     `q4_port_source()`) and compares them byte for byte, and for Q4 by AT-3150 (r3, N1).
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
- (a) The `axc-codegen-cuda` goldens pass untouched, and no existing golden file changed or was deleted:
  `git diff --diff-filter=MD --exit-code <E1_BASE> -- crates/axc-codegen-cuda/tests/golden`. New golden files are
  allowed (r3, N3).
  - **r4, code review W1 (for the Coder): the history half fails closed.** It is `#[ignore]` and gated by a new
    `AXC_ENABLE_HISTORY_TESTS`:
    - unset: prints "skipping" and passes;
    - `1`: runs, and **fails** if `<E1_BASE>` is not in the checkout (the message says to fetch full history);
    - any other value: fails ("set to 1 or unset").
  - The implemented test silently passed when `177f29c` was absent, which is always the case in CI's depth-1
    checkout. It used `--diff-filter=M`, so a deleted golden passed.
  - CI does not set the gate. Workstation QA runs it with `AXC_ENABLE_HISTORY_TESTS=1`, and CLAUDE.md lists the
    variable next to the other gates.
  - The goldens themselves still run unconditionally in `cargo test -p axc-codegen-cuda`.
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
- every emitter-generated name starting with `axc_ib` is `axc_ib<N>`, `axc_ib_div`, `axc_ib_chk` or
  `axc_ib_bound<B>` (A2);
- reads in loop headers (W2): a read in a `while` condition, with the base declared before the `while`, is
  rewritten; a read in a `for` range bound, with no enclosing loop, is not rewritten;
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
  - 1003: refused;
  - **(r4, §3.9) 1002 with a `source` whose xxh3 differs from `source_hash`: refused with `SourceHashMismatch`
    before NVRTC. 1001 with a mismatched hash is still accepted (the R5 variant path).**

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
  - the checked `.cu` has exactly two call sites, counted as occurrences of `[axc_ib_chk(`. One ends `, 0u)]` and
    the other `, 1u)]`. The definition is not counted (r3, A2). The text `const unsigned long long axc_ib_bound0 =`
    occurs exactly once.

  This is the GPU check of Q4's claim on every tested execution (B3).
- (c) The edge cases run through the annotated build, both unchecked and checked:
  - M = 0 writes nothing (one block, sentinel y, last and in its own context, as R5 AT-3143(b));
  - invalid K gives the NaN fill, bit-identical to the un-annotated kernel.

  Both launches pass the launch check: the bound is 0, and `m·9·16` respectively. No rewritten read executes.
- (d) **Refusal on the device (r3, A1).** Pick lr256/tpb1 (workgroup 256), and `groups = [1, 1, 1]`.
  - **Buffers:**
    - `w` holds one row at `k = 4096`: 144 vectors, 2,304 bytes of valid Q4_K blocks with a non-zero scale;
    - `x` holds 4,096 f32 values, all 1.0;
    - `y` holds 16 bytes, filled with the sentinel `0xA5` bytes and uploaded before the refused call.
  - **Why a launch would show.** With these parameters a launched kernel reads row 0 in bounds and writes `y[0]`,
    because team 0 is live for any `m ≥ 1`. A refused call that nevertheless launched would therefore change `y`.
  - **The refused call.** `dispatch` with `m = ⌊2^32/(9·16)⌋ + 1 = 29,826,162` and `k = 4096` returns
    `IndexBasePrecondition { reason: BoundAbove2p32 }`.
  - **No launch happened.** The stream is synchronised (`submit_and_wait`), `y` is downloaded, and it equals the
    sentinel bytes exactly.
  - **Nothing was left busy or poisoned.** A correct launch with `m = 1`, `k = 4096` follows on the same context
    and stream, with the same bound buffers. It succeeds, `y[0]` changes from the sentinel, and it equals the
    un-annotated kernel's `y[0]` bit for bit.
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

In C2 the first sum is 2^32. The language reads `w[0]`, in bounds. **The unchecked build is never launched in C2.**
It would read 16 GiB past the base. The test carries a comment saying so, so that a later edit does not add an
unchecked C2 run that poisons a shared context (r3, W5).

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

**AT-3158** (host-only) `e1_cli_and_verifier`. Parts (a) are CLI subprocess tests in `e1_cuda.rs`; part (b) is in
`rewrite_verify.rs` tests, with one CLI subprocess case in `e1_cuda.rs`.

(a) The CLI:
- `--cuda-check-index-wrap` with `--target cuda` exits 0, and the sidecar has `"check_index_wrap": true`.
  Without the flag the key is absent.
- On an unannotated kernel the flag gives a sidecar and `.cu` byte-identical to those built without it.
- With `--target spirv` the flag is refused with exit 2 and a message.
- An annotated kernel compiled for SPIR-V prints no `warning:`.

(b) The trusted-claim gate (§3.8, r4). The fixtures are small kernels (the `saxpy.axc` class, as AT-2854) named `k`
unless stated otherwise, with a loop read that the rule matches. Every case runs with `vk = None`, since the gate
fires before the preflight, as AT-2854's REJECT does. Entries are kernel-qualified.
- **Added:** the original has no annotation, and the rewrite adds `@hoist_index_base(x, n)`. The result is
  `Verdict::Reject`, stage `interface`, reason `interface_mismatch`, `sub == "trusted_claim_changed"`,
  `added == ["k.x: n"]`, `changed == []` and `body_changed == ["k"]`. The rewrite's `.cu` differs, since it has
  `axc_ib0`.
- **Changed bound:** the original has `@hoist_index_base(x, n)` and the rewrite `@hoist_index_base(x, add(n, 1))`,
  with the body otherwise identical. The result is Reject with `changed == ["k.x: add(n, 1)"]` and
  `body_changed == []`.
- **New site, same claim text (the code review B1 reproduction).** Both sides carry
  `@hoist_index_base(x, add(n, n))` and `let base: u32 = n;`. The original reads `x[base + i] + x[(base + i) - 1u32]`
  (one site); the rewrite reads `x[base + i] + x[base + (i - 1u32)]` (two sites). The result is Reject with
  `added == []`, `changed == []` and `body_changed == ["k"]`. Before r4 the gate did not fire here.
- **Base initialiser changed, sites unchanged.** Both sides carry the same claim and the same reads `x[base + i]`.
  The original has `let base: u32 = n;` and the rewrite `let base: u32 = n + 8u32;`. Every site renders the same.
  The result is Reject with `body_changed == ["k"]`. This case shows why option (b) was not chosen.
- **Loop bound changed.** The same claim and reads, with `range(0u32, n)` becoming `range(0u32, n + 1u32)`. The result
  is Reject with `body_changed == ["k"]`.
- **Same program, cosmetic edits inside the claimed kernel.** Both sides carry `@hoist_index_base(x, n)` and the same
  statements. The rewrite changes comments, whitespace and line breaks **inside the claimed kernel's body**,
  including between the tokens of a site's index expression, plus the annotation's spacing. The gate does not fire: the verdict is not
  Reject, and with `vk = None` it reaches the preflight's `Error`.
- **Removed:** the original has the annotation and the rewrite drops it, with its body changed too. The gate does
  not fire.
- **Another kernel of the file (W3).** A two-kernel file. The request selects `--kernel a`, and the rewrite adds a
  claim only to kernel `b`, which also exists in the original. The result is Reject with `added == ["b.x: n"]` and
  `body_changed == ["b"]`. A claim on a kernel `c` that is absent from the original gives `added` with `c`'s
  entries.
- **Candidate widening (r5).** The original has `@strategy { lr: ?[256] }` and the rewrite `@strategy { lr: ?[256, 512] }`,
  with an identical claimed body (the workgroup uses `?lr`). The result is Reject with `strategy_changed == ["lr"]`.
- **Literal to hole (r5).** The original has `range(0u32, 256u32)`, and the rewrite has `range(0u32, ?t)` with
  `@strategy { t: ?[256, 1000000] }`. The result is Reject with `strategy_changed == ["t"]`, whatever the emitted
  text at `t = 256`.
- **Identical strategy block, cosmetic edits (r5).** Both files have `@strategy { lr: ?[256, 512] }` (spaced
  differently in the rewrite) and the same claimed program, with comment edits. Both assignments are emitted and
  compared, and the gate does not fire.
- **The request's off-candidate assignment (r7, the B1-r2 reproduction).** Both files declare `@strategy { t: ?[5] }`
  and `@hoist_index_base(x, add(n, n))`.
  - The original has `let base: u32 = (n + ?t) - ?t;` and reads `x[base + ((i + ?t) - ?t)]`.
  - The rewrite has `let base: u32 = (n + ?t) - 5u32;` and reads `x[base + ((i + 5u32) - ?t)]`.
  - With the request `t=99`: Reject, with `body_changed == ["k"]`.
  - With the request `t=5`: the gate does not fire. The point is in the product, and the texts are identical there.
  - The test also asserts its premise: `diff_trusted_claims` on the `t=5` maps is `None`, and on the `t=99` maps it
    is `Some`.
- **A difference at a non-request assignment only (r5; fixture fixed in r6).** Both files declare
  `@strategy { lr: ?[64, 128] }`. The loop bound is `?lr` in one file and `64u32` in the other. The request gives
  `lr=64`. The test asserts its premise at `lr=64`: the two `.cu` texts are identical, **and**
  `diff_trusted_claims` on the two `lr=64` maps returns `None`. The full gate then rejects with
  `body_changed == ["k"]` (the texts differ at 128).
  - The implemented sub-case `x[base + i + 1u32]` against `+ 2u32`, labelled "dead at lr = 64", differs at every
    assignment, so it does not test this property. It is relabelled "differs at every assignment" or removed: it
    duplicates the base-initialiser case.
- **Cap (r5).** Holes whose product has 257 or more assignments, identical on both sides. The result is Reject with
  `space_exceeds_cap == Some(n)`, and no emission happens.
- **Request assignments that add no difference (r5, reworded in r7).** The "added" pair, with empty assignments
  and with an assignment of an unused name (`zzz=1`), gives the same Reject detail.
- **Emission failure fails closed.** A hand-built per-file map in which one claimed kernel's CUDA emission is an
  error gives `body_changed` with that kernel's name. This is a unit test of `diff_trusted_claims`.
- **The CLI:** `axc rewrite-verify ORIG REWRITTEN` on the B1 reproduction pair exits 1 (the existing REJECT mapping,
  `rewrite_verify.rs:959`), and its JSON carries `"sub": "trusted_claim_changed"` and `"body_changed": ["k"]`.
  This is a subprocess test, per the M3.18 rule for exit-code contracts.
- `index_base_claims` on the Q4 example gives `{"q4k_matvec_v32": {"w": "mul(m, mul(9, div(k, 256)))"}}`, with an
  artifact whose `.cu` equals AT-3150's lr256 file under the assignment `lr=256, tpb=1`.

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
| driver: CLI flag; `r5_static` (`port_source`, report output dir, input/output split) | 100–160 |
| `rewrite-verify` trusted-claim gate (§3.8) and AT-3158 (b) | 90–140 |
| r5: strategy-space identity (parsed AST), enumeration of up to 256 assignments, the new AT-3158 (b) cases | 80–130 |
| r4: per-file CUDA-program comparison in the gate, the 1002 source-hash check, the new AT-3158 (b) and AT-3154 (a) cases, the history gate | 150–230 |
| `scripts/cuda_identity.py` | 180–230 |
| tests AT-3150 … 3159, spike S-1, fixtures | 950–1,250 |
| documentation | text |

The total is about **2,050–2,800 lines** (r3 adds the gate and the report's input/output split). **Plan for two pipeline cycles.** The HIR analysis is new code with a
soundness role, and spike S-1 can trigger fallback A.

---

## 10. Risks

1. **The trusted claim (W1).** A wrong bound on a hand-written annotation changes CUDA results exactly where
   `b + o ≥ 2^32` (§3.2). That can happen at ordinary sizes through the u32 negative-offset idiom (§3.6).
   - Mitigations: HIR form checks, `NoSite`, the 64-bit cap, the launch check, and the device trap in tests.
   - `rewrite-verify` rejects an agent rewrite that adds a claim, changes one, or changes a claimed kernel's
     program at any compared assignment: the candidate product plus the request's (§3.8, r4 and r7).
   - Remaining: a certified file compiled later at an uncertified `--strategy-value` (§3.8.1). Agent-facing CUDA
     paths must compile at certified assignments.
   - Gaps: nothing on Vulkan evaluates the claim. Automatic derivation is the follow-up that would make it
     verified.
2. **Consumers outside `axc-runtime-cuda`** get no check unless they follow §3.7, and graph replays with patched
   parameters bypass it. **A sidecar edited to schema 1001 without its hoists** loads a hoisted `.cu` with no
   launch check (§3.9). This stays open, because R5's variant path loads hoisted text under 1001 on purpose; the
   sidecar is a trusted input. A 1002 sidecar paired with a different source is refused (§3.9).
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
- change the `Verdict` set or any existing `InterfaceMismatch` sub-kind (the gate adds exactly one sub-kind);
- weaken §3.8's comparison to anything less than the claimed kernels' byte-identical `.cu` plus equal hoist entries
  at **every** assignment of an identical strategy space, restrict it to the `--kernel` selection or the request's
  assignments, or raise the 256 cap;
- launch the unchecked build in AT-3157 C2;
- time anything, push, ssh, or touch `.pipeline/history/*.jsonl` or the engine repository.

---

## 12. Architect output

```json
{
  "verdict": "APPROVED",
  "agent": "architect",
  "milestone_id": "E1-hoist-index-base",
  "revision": "r5",
  "summary": "Ship the confirmed row-pointer form as @hoist_index_base(buffer, bound): form verified, bound trusted, launch checked against 2^32, optional device trap. HIR computes rewritten sites into KernelBodyTyped.index_base (keyed by index-expression span, guarded twice); the CUDA emitter hoists axc_ib<N> after the base's declaration; SPIR-V is inert and byte-identical. Sidecar schema 1002 only for kernels with sites (serde-skipped fields keep 1001 byte-identical). The runtime evaluates the bound in checked u64 as the first step of dispatch and refuses on overflow, zero divisor or > 2^32. The opt-in checked build asserts base+index < bound per read via __assertfail (spike S-1 pins the error code); AT-3155 runs it on every Q4 shape. Only q4k_matvec_v32.axc is annotated; its .cu equals the timed files (AT-3150). AT-3133 retires at E1; cuda_identity.py's committed report and AT-3159 protect R5's records. r3: axc rewrite-verify (and MCP verify_rewrite) REJECTs a rewrite that adds or changes a @hoist_index_base (sub-kind trusted_claim_changed). r4: it also REJECTs any rewrite whose claimed kernels' CUDA output differs (byte-identical .cu required), over every kernel of the file; schema-1002 loads check the source hash.",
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

---

## 14. Change log, r2 → r3 (both reviewers approved r2; no further review round)

**Pessimistic review (`e1_design_pessimistic_r2.json`):**

| item | resolution |
|---|---|
| A1: AT-3155 (d) could pass if the refused call launched | `y` is filled with a sentinel before the refused call, the stream is synchronised, and `y` must be unchanged. The groups (`[1,1,1]`, lr256/tpb1) and buffer sizes are fixed so that a launch must write `y[0]`. The correct follow-up must change `y[0]` to the un-annotated value. |
| A2: the `axc_ib_chk(` count included the definition | AT-3155 (b) counts call sites (`[axc_ib_chk(`, exactly 2, ending `0u)]` and `1u)]`). The AT-3152 and §2.2 reserved-prefix rule allows E1's own `axc_ib_div`, `axc_ib_chk` and `axc_ib_bound<B>`. |
| W1: the `rewrite-verify` gate (strong recommendation) | **Built in E1** (§3.8): REJECT on an added or changed claim, a new `trusted_claim_changed` sub-kind, AT-3158 (b), and one line in the M3.16 spec. The negative-offset idiom is added to §3.6, and risk 1 is updated. |
| W2: reads in loop headers | Defined in §2.2 rule 4: a `while` condition is inside the loop, a `for` range bound is outside. One AT-3152 fixture for each. |
| W3: a false claim without a wrap is harmless | One paragraph in §3.2: the trusted risk is exactly the wrap risk. |
| W4: `__assertfail` against other NVRTCs | §3.4 says it was verified against 13.0.88 only. It is test-only, and it would fail loudly elsewhere. The QA report names S-1's NVRTC. No guarded declaration is emitted. |
| W5: unchecked C2 | Kept never launched, with a mandatory comment in the test, and added to §11. |

**Optimistic review (`e1_design_optimistic_r2.json`):**

| item | resolution |
|---|---|
| C1: report inputs against outputs | §5.2 decides on the output-directory parameter: inputs from the committed tree; every output under the out dir; the Hand `.cu` and `.diff` copied into `<out>/variants/` first; same-run products and the `files` hashes taken from `<out>/variants/`. The default is unchanged. |
| N1: the engine's five picks against the first-value identity report | One sentence in §5.3: AT-3125a regenerates the five committed `kernels/*.cu`, and AT-3150 covers Q4. |
| N2: `__assertfail` and other NVRTCs | As W4. |
| N3: a new golden file would fail AT-3151 (a) | `git diff --diff-filter=M` (no existing golden file changed). |

**Estimate:** 2,050–2,800 lines, two cycles (§9).

---

## 15. Change log, r3 → r4 (after code review of 3fcea2f..06fd58c)

| item | resolution |
|---|---|
| Pessimistic code review B1: the gate compared only (buffer, bound text), so a rewrite could keep the text and add a site (reproduced: the negative-offset read becomes a site and reads ~16 GiB out of bounds) | §3.8 decides on **option (a)**. A kept or added claim passes only if the claimed kernel's default CUDA `.cu` is byte-identical and its hoist entries are equal. Removing a claim passes. Option (b), comparing site renderings, is rejected because a claim's meaning also depends on the base's initialiser chain, loop bounds and guards, which renderings do not capture. New AT-3158 (b) cases: the reproduction, a base-initialiser change, a loop-bound change, and a cosmetic-only control. |
| W2: nothing ties the sidecar's check to the loaded source | §3.9: schema-1002 loads require `xxh3(source) == source_hash` (`SourceHashMismatch`, AT-3154 (a)). Dropping the hoists and writing 1001 stays open, with reasons (R5's deliberate variant loads; the sidecar is a trusted input; the engine compiles in-process). Recorded in risk 2. |
| W3: the gate saw only the `--kernel` selection | The gate covers every kernel of both files (§3.8), with kernel-qualified entries. AT-3158 (b) has a two-kernel case. |
| W1 (Coder): AT-3151 (a) passed silently without the base commit, and `--diff-filter=M` let deletions pass | `--diff-filter=MD`. The test is `#[ignore]`, behind `AXC_ENABLE_HISTORY_TESTS` (unset skips; `1` fails if the base is absent; any other value fails). It runs in workstation QA, and CLAUDE.md lists the gate. |

**Docs to update with the code:**
- §3.8 changes what DESIGN.md, the CHANGELOG, the CU section and the M3.16 sub-kind line say the gate compares:
  "claims per kernel, and the claimed kernels' CUDA output, over every kernel of the file".
- CLAUDE.md gains `AXC_ENABLE_HISTORY_TESTS`.

**Estimate:** +150–230 lines (§9).

---

## 16. Change log, r4 → r5 (the pessimistic reviewer's sight check of r4)

| item | resolution |
|---|---|
| B-r4-1: the gate compared the `.cu` at one hole assignment, and substitution strips `@strategy`, so candidate widening or a literal-to-hole rewrite passed | §3.8: the file-level hole map (from the parsed AST) must be identical whenever the rewrite has a claim, and the claimed kernels' `.cu` and hoist entries must be equal at **every** assignment of the product. The cap is 256 assignments; above it the gate rejects. The request's assignments are ignored: the gate always enumerates, so "no assignment given" is not a separate case. A hole that is used but undeclared fails emission and is rejected. New fields `strategy_changed` and `space_exceeds_cap`. New AT-3158 (b) cases: widening, literal to hole, an identical block with cosmetic edits, a difference only at a non-request value, the cap, and request independence. |
| The cosmetic-only control | Now varies comments, whitespace and line breaks inside the claimed kernel's body, including inside a site's index expression. |

Everything else in r4 stands (option (a), the laundering chain rejected, the 1001-sidecar risk). **Estimate:**
+80–130 lines (§9).

---

## 17. Change log, r5 → r6 (implementation rulings, code at `c95ecb4`)

| item | ruling |
|---|---|
| (1) The raw file does not parse with a hole reference in an expression | **Accepted.** The map is read from the AST of the token stream with each `OptHole` reference replaced by `1`. Unreadable with no `@hoist_index_base` token: pass (no claim; the file compiled at step 1). Unreadable with the token, or the original unreadable while the rewrite has a claim: `Verdict::Error`, stage `interface` (fail closed). §3.8 step 1's premise is corrected. |
| (2) Bound fields left out of the program comparison for buffers in `changed` | **Accepted.** This is consistent with `body_changed == []` for a bound-only edit: the bound is not in the default `.cu`, sites and view still count, and the verdict is Reject regardless. |
| (3) A hole declared by several kernels with different lists | **Accepted:** the axis is the ordered, de-duplicated union. That is sound because substitution is file-global and the union is a superset. The step-1 maps keep per-declaration lists, so any declaration change is still `strategy_changed`. Over-strict failures at union values are accepted (fail closed). |
| (4) The "difference only at a non-request assignment" fixture | **Partly unsound as implemented.** The `+ 1u32` against `+ 2u32` sub-case differs at every assignment and does not test the property: relabel or remove it. The `?lr` against `64u32` loop-bound sub-case is the correct fixture; add `assert!(diff_trusted_claims(&o64, &r64).is_none())` to its premise check. For the Coder, through the orchestrator. |

---

## 18. Change log, r6 → r7 (pessimistic code re-review, `codereview_pessimistic_e1_r2.json`)

| item | resolution |
|---|---|
| B1-r2: the gate compared only the candidate values; a request at an off-candidate value (reproduced: `t: ?[5]`, request `t=99`) certified a rewrite whose CUDA reads 16 GiB past the base | **(a):** the gate compares the candidate product **plus the request's assignment**. A failure at that point rejects. §3.8 and DESIGN.md state that a certificate covers exactly those assignments. (b) is not adopted. Rejecting off-candidate values everywhere is out of scope. New AT-3158 (b) case from the reproduction (`t=99` rejected, `t=5` passes, with premise asserts). |
| Can a consumer compile a claimed kernel off-candidate? | **Yes, and it stays so** (§3.8.1). The shipped Q4 lr160 pick and the engine's harness depend on it. The claim is the author's statement for every assignment compiled. Q4's proof is lr/tpb-independent and GPU-checked at two off-candidate picks. An agent compiling a certified rewrite at an uncertified value is outside the certificate: risk 1, with the agent-facing rule. |
| W2-r2: say what the source-hash check does not cover | §3.9 lists what it covers and what it does not. The 1001 close (tagging R5's variant loads) is recorded as a follow-up. |

**For the Coder (through the orchestrator):**
1. In `trusted_claim_gate`, take the request's assignment as a parameter and compare at it as one extra point
   (§3.8 step 3). Update the doc comments that say the request plays no part.
2. Add the B1-r2 AT-3158 (b) case above.
3. **Ruling (4) of r6.** In `at_3158_strategy_space_cases`, relabel the `x[base + i + 1u32]` against `+ 2u32`
   sub-case as "differs at every assignment", or remove it. In the `?lr` against `64u32` sub-case, add
   `assert!(diff_trusted_claims(&o64, &r64).is_none())` to the premise check.
4. Update DESIGN.md, the CHANGELOG and the M3.16 sub-kind line with the certificate's coverage, and the CU section's
   §3.9 coverage text.

