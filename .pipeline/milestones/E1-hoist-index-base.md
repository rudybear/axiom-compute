# E1 — `@hoist_index_base`: a loop-invariant 64-bit base for readonly buffer reads (CUDA)

**Status:** PROPOSED (r1), for both design reviewers. No code before both APPROVE (CLAUDE.md hard rule 4). This
milestone changes compiler crates, so it gets the full pipeline.
**Author:** Architect agent
**Date:** 2026-12-21
**Branch:** `feat/cuda-backend`
**AT range:** AT-3150 … AT-3159. AT-3150 … 3154 were reserved for E1 by R5 Addendum B; AT-3146 … 3149 stay unused.
**Origin:** R5 Addendum B (`.pipeline/milestones/R5-small-matvec.md`, B.3–B.6). Its rule: build E1 only if the
engine's confirming session passes.

---

## 0. Why now, and what is shipped

**The confirming session passed.** Source: the engine's `reference/results/m2/confirm_q4/RESULT-attempt2.md`; the
independent verification is `…/scratchpad/cu/engine_confirmq4_verify.json` (CONFIRMED_WITH_FINDINGS, outcome
CONFIRMS). It was pre-registered and position-controlled (a Williams square, the port in two slots).
- `port_rowptr_q4_lr256` against the port on Q4_K 1024x4096: **1.0661 ± 0.0013**, lower bound 1.0635; all 12
  rounds between 1.0537 and 1.0734.
- The other Q4 classes: 1.0094 (4096x12288, faster), 1.0091 (4096x4096 at lr160, faster) and 1.0087 ± 0.0088
  (12288x4096 at lr160, indistinguishable). Nothing is slower.
- Addendum B's falsifier did not fire, and its hypothesis H-2 (a gain at lr160) is mixed.

**What ships is exactly what was timed** (§6, M1 decision). With the annotation, the emitted CUDA C for
`examples/q4k_matvec_v32.axc` at both picks equals, byte for byte, the two `.cu` files the engine timed:

| pick | file | SHA-256 |
|---|---|---|
| lr256 | `.pipeline/benchmarks/cuda/r5/variants/port_rowptr_q4_lr256.cu` | `9120bece597ea3dd59a87dd1bab0158d3b410b7e3eb5da5244921a39cbbf161a` |
| lr160 | `.pipeline/benchmarks/cuda/r5/variants/port_rowptr_q4_lr160.cu` | `53c5910e32b159c9598b54a1a32210da0bc80db528218975c2612582a274b44b` |

AT-3150, the first test, checks this. So with NVRTC 13.0.88 the cubins are R5's committed `port_rowptr` cubins
(AT-3156).

**What it buys.** About 0.27 % of a token at depth 0 (engine arithmetic), plus whatever 4096x12288 contributes.
It is small, but it is the first confirmed compiler-level gain on the Q4 small class.

---

## 1. The construct, in one paragraph

The port reads `vload4(v, 0u32, w, rbase + vi)`. Buffer indices are u32 with wrapping arithmetic (CU design
§5.1), so the CUDA emitter writes `reinterpret_cast<const uint4*>(p2_w)[(b8_rbase + b13_vi)]`.
- NVVM may not split that address into a loop-invariant `p2_w + 16·rbase` plus a per-iteration part, because the
  two differ when the u32 sum wraps.
- ptxas therefore reloads `p2_w` from constant memory in the loop, ahead of the per-lane load (R5 B.3, measured).

E1 emits `const uint4* axc_ib0 = reinterpret_cast<const uint4*>(p2_w) + (unsigned long long)b8_rbase;` once, after
`rbase`'s declaration, and reads `axc_ib0[b13_vi]`.
- This is the same address whenever `rbase + vi` does not wrap.
- When it does wrap, the result differs from the language's semantics. That is why E1 must be requested, and its
  precondition checked (§3).

---

## 2. How it is requested: a kernel annotation, `@hoist_index_base(<buffer>, <bound>)` (decision)

```
@hoist_index_base(w, mul(m, mul(9, div(k, 256))))
```

**Annotation only. No compile flag turns the rewrite on.**
- The thesis is that optimisation intent is first-class data in the source and is verified.
- A flag would make the same `.axc` mean two programs, depending on the command line.
- The annotation states both the intent (hoist reads of `w`) and the claim that licenses it (the bound).

**The claim.** Every executed rewritten read of `<buffer>` has an exact, unwrapped index sum below `<bound>`. The
sum is `base + other` computed in ℕ, in the read's index units (§2.2).

**`<bound>` grammar (structured, evaluated exactly on the host):**

```
term := INT                    (0 ≤ INT ≤ 2^32, decimal, no suffix)
      | IDENT                  (a u32 scalar parameter of the kernel)
      | add(term, term) | mul(term, term) | div(term, term)     (div = floor; a zero divisor fails at launch)
```

These are existing `AnnotationArg` forms (`Int`, `Ident`, nested `Call`), so the parser does not change. Strategy
holes (`?x`) are rejected in the annotation: no use for them yet, and keeping them out keeps the bound
hole-independent.

**For Q4 the bound is `m·9·(k/256) = m·nv`.**
- R5 B.3.0 proved that every executed weight index is at most `m·nv − 1`: the row is clamped to `m − 1`, the
  per-lane read happens only under `vi < nv`, and the straddle read uses `9·fb ≤ v0 < nv`.
- The example's comment block carries that derivation next to the annotation (§8).

**At most one annotation per buffer; several buffers may each have one.**

### 2.1 Visibility to consumers

**CUDA sidecar.**
- A kernel with at least one rewritten site gets **meta schema 1002** and a new field.
- A kernel with none keeps schema 1001, with no new field, byte-identical to today.

The new field:

```json
"index_base_hoists": [
  { "buffer_position": 0, "param": "w", "view": "vec4", "sites": 2,
    "bound": {"mul": [{"scalar": {"member_index": 0, "name": "m"}},
                      {"mul": [{"lit": 9}, {"div": [{"scalar": {"member_index": 1, "name": "k"}}, {"lit": 256}]}]}]},
    "bound_text": "mul(m, mul(9, div(k, 256)))" }
]
```

`member_index` is the scalar's push-constant member index in `binding_plan`; the runtime evaluates from it.
`name` and `bound_text` are for people.

**The schema is bumped only for kernels that use the feature.** This follows CU2's "schema 5 only for kernels that
use them" precedent, and it **fails closed**: a runtime from before E1 refuses schema 1002
(`MetaSchemaMismatch`, `module.rs:113`), so it cannot launch a rewritten kernel without the check.
- The E1 runtime accepts 1001 and 1002.
- Schema 1002 requires the field to be present and non-empty.
- Schema 1001 must not have it.

**Not in the `.cu` header.** The emitted header comment lists other annotations, but it does not list this one:
the byte-identity promise (§0) forbids it. The sidecar is where consumers look.

**SPIR-V target:** the annotation is validated (§2.3), but nothing is emitted. The Vulkan sidecar and the `.spv`
are byte-identical to those of the same source without the annotation (AT-3151).

### 2.2 The rule (closes every open question of R5 B.3.2)

HIR computes, target-independently, the set of **rewritten sites**: a list of (read, buffer, base binding, other
operand, view). HIR does this so that both targets agree on validity (§2.3). The CUDA codegen consumes the list;
the SPIR-V codegen ignores it. A read is a rewritten site iff **all** of the following hold.

1. **It is a read of a buffer named by an annotation**, and that buffer is a `readonly_buffer` parameter. Two forms
   qualify: `vload4(dst, at, B, idx)` with `B` that buffer, or the scalar read `B[idx]`. **Writes are never
   rewritten**, and buffers not named are never touched.
2. **Its index expression's top node is a u32 `add`.**
3. **Exactly one operand of that `add` is a qualifying base binding.** That operand is the *base*, and the other is
   the *other operand*.
   - **Base on the right matches too.** `vi + rbase` is rewritten exactly like `rbase + vi`, because u32 addition
     is commutative under the no-wrap claim. The emitted index is always the other operand's text.
   - **If both operands qualify, the read is not rewritten**: the whole index is loop-invariant and nothing is
     gained. If neither qualifies, it is not rewritten either.
4. **A qualifying base binding** is an immutable `let` of type `u32` declared in the kernel body. It is not a
   `let mut`, not a parameter, and not a `for` induction variable. Its declaration must lie **outside the innermost
   loop (`for` or `while`) that encloses the read**, and there must be such a loop.
   - **"Innermost" and "any enclosing loop" mean the same thing here.** If the innermost enclosing loop contains
     `x`'s declaration, every outer loop contains it too. So "some enclosing loop does not contain it" holds iff
     "the innermost one does not". The question R5 left open is closed by this equivalence.
   - Bindings are compared by HIR binding id, so shadowing is handled.
5. **The view** is `vec4` for a `vload4` read, where the index counts 16-byte vectors. It is `scalar` for `B[idx]`,
   where the index counts elements of `B`'s element type.
   - All rewritten sites of one buffer must share one view; otherwise it is an HIR error (§2.3).
   - The bound is in that view's units.

**Pairs and names.**
- A **pair** is (buffer, base binding). Since the view is unique per buffer, the view adds nothing to the key.
- Pairs are numbered `N = 0, 1, …` in the order of their first rewritten read, in a pre-order source-order walk of
  the kernel body.
- The hoisted pointer of pair N is named **`axc_ib<N>`**.

**Naming safety.**
- User identifiers are always emitted with a numbered prefix (`b<N>_`, `p<N>_`, `s<N>_`, `l<N>_`, …), so an `axc_`
  name never collides with user code.
- The **prefix `axc_ib` is reserved** for E1. A unit test asserts that no other emitter-generated name starts with
  it (AT-3152).

**What is emitted (CUDA).**
- **The pointer line.** It comes immediately after the emitted line of the base binding's declaration, with the
  same indentation. One line per pair, in N order:
  - `vec4`: `const uint4* axc_ib<N> = reinterpret_cast<const uint4*>(<param>) + (unsigned long long)<base>;`
  - `scalar`: `const <T>* axc_ib<N> = <param> + (unsigned long long)<base>;`

  Here `<param>` and `<base>` are the emitted C names (`p2_w`, `b8_rbase`) and `<T>` is the element's C type.
- **No `__restrict__`, `const`-qualified pointee.** R5 measured that `__restrict__` and alignment hints change
  nothing (B.3 table). The rule applies only to `readonly_buffer`, whose parameter is already
  `const T* __restrict__`. So the question of read-write buffers does not arise: they are never rewritten.
- **The read.** Only the address part changes: the `vload4` statement's
  `reinterpret_cast<const uint4*>(<param>)[(<idx>)]` becomes `axc_ib<N>[<other>]`, and the scalar read `<param>[(<idx>)]`
  becomes `axc_ib<N>[<other>]`. `<other>` is the emitter's existing text for the other operand as a standalone
  expression (a binary expression is parenthesised, as today): `b13_vi`, `(9u * b17_fb)`.
- **Scope.** The pointer is declared in the same block as the base binding. Every read that names the binding is
  in its scope, so it is also in the pointer's scope. That holds even when the binding is declared inside a
  branch: a read in a sibling branch cannot name it.
- **Nothing else in the file changes.** The prelude, launch bounds, `assume_aligned` lines and header are
  untouched, and a kernel without the annotation emits exactly today's text (AT-3151).

On the Q4 example this rule yields exactly one pair (`w`, `rbase`) with two sites. The `x` reads are
`x[(xi + 4u32*kk) + i]`, whose operands are an `add` and a loop variable, not a qualifying binding; `y` is written,
and is not a readonly buffer.

### 2.3 What HIR rejects (on both targets)

| condition | error |
|---|---|
| the first argument is not the name of a parameter | `HoistIndexBaseUnknownBuffer` |
| the parameter is not a `readonly_buffer` | `HoistIndexBaseNotReadonly` |
| a bound term is not of the grammar: an unknown or non-u32 identifier, a negative or > 2^32 literal, another call name, a hole reference, a wrong arity | `HoistIndexBaseBadBound` (names the term) |
| two annotations name the same buffer | `HoistIndexBaseDuplicate` |
| **no read of the buffer matches the rule** | **`HoistIndexBaseNoSite`**, so the annotation can never be silently inert |
| rewritten sites of one buffer use both views | `HoistIndexBaseMixedViews` |

All errors are reported together, following the parser-recovery convention.

---

## 3. Soundness: what is verified, what is checked at run time, what is trusted (decision)

**The transformation's behaviour.** The rewritten read addresses `base + other` computed in 64 bits. The
language's read addresses `(base + other) mod 2^32`. **They agree exactly when the u32 sum does not wrap.** So E1
is sound iff no executed rewritten read wraps.

A bound derived automatically from the kernel's guards would need interval analysis through `bool` bindings, the
row clamp and wrapping u32 arithmetic (`32·ch`, `9·fb`). That is a milestone of its own. **E1 instead takes the
host-checked-precondition route** that R5 B.3.2 allowed, plus an opt-in device-side trap.

**Verified by the compiler, at compile time:**
- the annotation's form and bound grammar (§2.3);
- that the rewrite touches only the sites of §2.2 (reads of the named readonly buffer, top-level `add`, one
  qualifying base outside the innermost loop);
- that at least one site exists, and that all sites share one view.

The emitter's site list is HIR's, and it is tested on positive and negative fixtures (AT-3152/3153).

**Checked by the runtime, on every launch** (`axc-runtime-cuda`, in `CommandStream::dispatch`, the only
`cuLaunchKernel` call site, `stream.rs:259`; `dispatch_once` and the bench paths go through it):
- For every `index_base_hoists` entry, the runtime evaluates `bound` exactly. It uses u128 arithmetic over the
  launch's push-constant scalars, which `pack_args` already decodes, with floor division.
- It **refuses the launch** with `CudaError::IndexBasePrecondition { kernel, param, bound, reason }`, before
  `cuLaunchKernel`, if a divisor is zero or if **`bound > 2^32`**.
- With `bound ≤ 2^32`, the claim implies `base + other < 2^32`, so no rewritten read wraps.
- It does not compare the bound with the binding length.
  - Wrapping is the only point where the rewrite departs from the language, and an out-of-bounds read is already
    undefined in the language (§5.3).
  - A length check would also refuse legal launches that never reach a read, such as the guard-2 path with an
    invalid K.

**Checked on request, on the device:** `axc compile --target cuda --cuda-check-index-wrap` (codegen option
`CudaCodegenOptions::check_index_wrap`, default `false`). The CUDA target cannot take `--debug` until CU5
(`cli.rs:146`), so the flag gets its own name.
- With it, every rewritten read's index becomes `axc_ib<N>[axc_ib_chk(<base>, <other>, <site>)]`.
- A prelude helper, emitted only then, evaluates `<other>` once, returns it, and on
  `(unsigned long long)base + other > 0xFFFFFFFFull` prints `axc: @hoist_index_base wrap: kernel <name> site <s>`
  and calls `__trap()`.
- The launch then fails with a driver error, the context is poisoned (CU design §7.3), and the failure is
  reported.
- This checks the property that soundness rests on (no wrap) on real executions. It does not check the author's
  bound itself.
- The option is recorded in the sidecar's `codegen_options` only when `true`, so other sidecars do not change. It
  is refused with `--target spirv`.

**Trusted:** the author's claim that every executed rewritten index sum is below `bound`. For the Q4 example it is
proved by hand (R5 B.3.0) and checked:
- on the host over the boundary region (R5's AT-3145 model, now also run against the emitter's text, AT-3154);
- on the GPU by differential bit identity against the un-annotated kernel (AT-3155) and by the wrap trap (AT-3157).

This is the same trust class as `@precondition`: a stated claim, checked where it can be.

**UB safety of forming the pointer.**
- The pointer `param + base` is formed at the base's declaration, even on paths where no read follows.
- When a read follows, `base ≤ base + other < bound ≤ 2^32`. Any read that is in bounds in the language's
  semantics implies an in-bounds base, because indices are zero-extended and never negative.
- On paths without a read, an out-of-range `getelementptr inbounds` result is poison only if used, and it is not
  used. E1 relies on NVVM's LLVM semantics here, as the prelude already does for the arithmetic right shift. The
  CU design text says so.

**The SPIR-V / Vulkan backend.** The same `.axc` compiles for both.
- On SPIR-V the annotation is validated (the §2.3 errors apply) and is otherwise **inert**: no rewrite, no
  precondition, no diagnostic, and byte-identical output (AT-3151).
- The Vulkan path keeps the language's u32 semantics everywhere, so it needs no precondition. The Vulkan runtime
  does not evaluate the bound.
- **The resulting asymmetry is intended and documented.** A launch with `bound > 2^32` is refused on CUDA and runs
  on Vulkan with defined wrapping semantics. The claim exists only to license the CUDA rewrite.

---

## 4. The byte-for-byte promise

AT-3150 is the first test. It compiles `examples/q4k_matvec_v32.axc` (annotated) with `--target cuda` at
`lr=256,tpb=1` and `lr=160,tpb=1`, and requires the `.cu` SHA-256 to equal the two values in §0.

It follows from the identity of the `.cu` files that, with NVRTC 13.0.88 for sm_121, the cubins equal R5's
committed `port_rowptr_q4_*.cubin`. AT-3156 checks that too, and repeats the load-order facts on the emitter's own
cubins.

**Unchanged with the annotation absent (AT-3151):**
- every CUDA golden under `crates/axc-codegen-cuda/tests/golden/`, with no re-blessing;
- every top-level example's CUDA output, `.cu` and sidecar, against the merge base, except `q4k_matvec_v32.axc`;
- every example's SPIR-V output and Vulkan sidecar, `q4k_matvec_v32.axc` included;
- the Q4 example with the annotation line removed, which emits text byte-identical to the committed
  `.pipeline/benchmarks/cuda/kernels/q4k_matvec_v32_lr{256_bd256,160_bd160}.cu`.

---

## 5. Scope

**In scope:**
- the annotation;
- HIR site analysis and errors;
- the CUDA emission;
- the CUDA meta schema 1002;
- the runtime precondition check;
- `--cuda-check-index-wrap`;
- **annotating `examples/q4k_matvec_v32.axc` only**;
- the R5 continuity adjustments (§5.2);
- `scripts/cuda_identity.py`;
- documentation.

**Out of scope:**
- Any other kernel, Q6 included. Its row term sits inside a shift (R5 B.4), so the rule would not match without a
  source rewrite, and that is a separate, untimed candidate.
- Automatic bound derivation.
- Read-write buffers.
- Writes.
- The SPIR-V rewrite (none).
- The MCP server (Vulkan-only).
- Timing claims.
- The engine's pin.

### 5.1 Crates touched

`axc-hir` (annotation lowering, site analysis, errors), `axc-codegen-cuda` (emission, prelude helper, meta),
`axc-runtime-cuda` (schema 1001/1002, bound evaluation, launch refusal), `axc-driver` (CLI flag, tests). The
parser, lexer, MIR, `axc-codegen` (SPIR-V) and `axc-runtime` (Vulkan) do not change; AT-3151's identity runs prove
the SPIR-V side.

### 5.2 R5 continuity

R5's "port" means the pre-E1 port, and its records must stay reproducible.
- In `r5_static.rs`, the Q4 port source becomes "the example with the `@hoist_index_base` line removed", in one
  helper, `q4_port_source()`, used by `port_artifact`, the S0.2 regeneration (AT-3125a) and `build`.
- AT-3125a, AT-3129, AT-3141 and AT-3143 then pass unchanged, and `R5-STATIC.json` regenerates byte-identically
  (AT-3159).
- `matvec_pass` keeps emitting from the example, so after a pin move its Q4 kernels **are** the rowptr form.
  That is the adoption.

### 5.3 What the engine does to adopt (its decision; the pin does not move by this milestone)

1. Move its pin to the E1 merge commit and rebuild the harness from that pin. The Q4 kernels the harness emits are
   then byte-identical to the timed `port_rowptr_q4_*.cu`, and with NVRTC 13.0.88 to the timed cubins.
2. The sidecars of the Q4 kernels have schema 1002. The harness runtime from the same pin checks
   `m·9·(k/256) ≤ 2^32` per launch. Every engine shape is far below it.
3. Re-baseline under its ruling 2 as it does for any pin move. The Q6 kernels and every other kernel are
   byte-identical to the previous pin (AT-3151).

---

## 6. M1: what is shipped, and what is recorded (decision)

**Only the confirmed form ships.**
- E1 emits exactly the `axc_ib0` form that the confirming session timed: the u32 `rbase` kept, a 64-bit pointer
  added, no `__restrict__`.
- What was confirmed is what ships, and AT-3150 makes the two identical.

**Two candidates are recorded, not built.** Both are for a later position-controlled session that the engine may
choose to run.
1. **The 64-bit-row spelling (`a4_rowptr`).** It computes `w + row·(nv·4)` in 64 bits with `__restrict__`. It
   measured about 1.1 % more than `port_rowptr`, but across sessions, not position-controlled, and on top of
   `a4`'s other edits.
   - Shipping it would need a different rule: hoist a base *expression* (`row * nv`) rather than a binding, with
     64-bit arithmetic that changes the result beyond the u32 limit.
   - That is a different construct with a different soundness story, and it is not confirmed.
2. **The `h2` scheduling effect.** `h2_q4_lr256` beat `port_rowptr` by 1.3 % on 1024x4096 and 1.6 % on 4096x12288,
   post hoc, 12 of 12 rounds. `h2_q4_lr160` was +0.95 % on 12288x4096 (exploratory), which contradicts the
   hand-off's prediction that it would stay null.
   - The effect comes from an NVRTC scheduling accident of a guard move, it costs 44 registers, and the static
     facts do not separate it from rowptr.
   - Combined with E1 (guard moved *and* row pointer), it is an untimed, source-only candidate: the guard move is a
     legal `.axc` edit.

The hand-off file of R5 (`R5-HANDOFF.md`) gets these two items as "candidates for a later position-controlled
session", together with the verifier's finding: the delivered spelling gives about 6.6 %, not R5's about 8 %, and
the static facts do not tell the spellings apart.

---

## 7. Acceptance tests

**Gates as in CLAUDE.md:**
- host-only tests run in `cargo test --workspace`;
- static tests need `AXC_ENABLE_R5_STATIC_TESTS=1` and `AXC_R5_NVRTC_LIB`;
- CUDA tests need `AXC_ENABLE_CUDA_TESTS=1`;
- differential tests also need `AXC_ENABLE_GPU_TESTS=1` and the NVIDIA ICD.

No test measures time. Memory per test ≤ 1 GiB.

**AT-3150 (host-only, `axc-driver` test `e1_cuda.rs`) `e1_byte_identity_with_the_timed_cu`.**
- The annotated example, compiled for CUDA at lr256/tpb1 and lr160/tpb1: the `.cu` SHA-256 values equal §0's.
- They also equal the committed `variants/port_rowptr_q4_*.cu` files, byte for byte.
- The sidecar is schema 1002 with one `index_base_hoists` entry: `w`, `vec4`, `sites: 2`, the bound tree above.

**AT-3151 (host-only + scripts) `e1_unchanged_without_the_annotation`.**
- **(a)** `cargo test -p axc-codegen-cuda` goldens pass untouched; `git diff` shows no golden file changed.
- **(b)** `python3 scripts/cuda_identity.py --base-axc BASE/axc --new-axc NEW/axc --examples BASE/examples
  --new-examples examples --out OUT --expect-changed e1_expected.txt` reports every top-level example identical
  (`.cu` and sidecar), except `q4k_matvec_v32.axc`, which is listed.
  - The new script mirrors `spirv_identity.py`: same hole-value rule, `--all`, `--target cuda`.
- **(c)** `scripts/spirv_identity.py` reports `N/N identical`, `q4k_matvec_v32.axc` included, `.spv` and Vulkan
  sidecar.
- **(d)** The example with the annotation line removed emits `.cu` byte-identical to the two committed
  `kernels/q4k_matvec_v32_*.cu` files.

**AT-3152 (host-only, `axc-hir` and `axc-codegen-cuda` unit tests) `e1_rule`.** Small fixture kernels.

Positive cases, with the exact emitted text asserted:
- base on the left;
- base on the right (`vi + rbase`), which gives the same text as on the left;
- a scalar read (`const float* axc_ib0 = p1_x + (unsigned long long)b3_off;`);
- two pairs (two bases, or two buffers), numbered in first-read order;
- the base declared in a branch with the read in a loop inside that branch;
- a `while` loop.

No rewrite, with the text identical to the unannotated kernel except where a site exists elsewhere:
- a `let mut` base;
- a parameter as base;
- a `for` variable as base;
- a base declared inside the innermost loop;
- both operands qualifying;
- an index whose top node is not an `add` (`rbase * 2u32`);
- an `add` whose operands are not bindings (`rbase * 2u32 + vi`: the left operand is a `mul`, and `vi` is declared
  inside the loop);
- a write `B[rbase + i] = …` (B read-write, so it is not annotatable);
- a read of an unannotated readonly buffer;
- a read outside every loop.

Plus: no emitter-generated name other than `axc_ib<N>` starts with `axc_ib`.

**AT-3153 (host-only, `axc-hir` unit tests) `e1_hir_errors`.**
- Every row of §2.3 has a fixture that yields exactly that error.
- A fixture with two errors reports both.
- `HoistIndexBaseNoSite` is reported for both `--target cuda` and the default SPIR-V compile (CLI subprocess
  test: exit code and message).

**AT-3154 (host-only, `axc-runtime-cuda` unit tests under `FAKE_DRIVER_LOCK`) `e1_runtime_precondition`.**
- **Schema:**
  - a 1001 sidecar loads;
  - a 1002 sidecar loads only with a non-empty `index_base_hoists`;
  - a 1001 sidecar carrying the field is refused;
  - a 1003 sidecar is refused.
- **Bound evaluation:**
  - u128 exactness, e.g. `mul(4294967295, 4294967295)` neither wraps nor saturates;
  - floor division;
  - a zero divisor → `IndexBasePrecondition { reason: DivByZero }`.
- **Launch refusal on the fake driver:** the Q4 sidecar with
  - `(m, k)` = the largest m with `m·9·(k/256) ≤ 2^32` → the launch reaches the fake `cuLaunchKernel`;
  - that m + 1 → refused, with zero launch calls (for k ∈ {4096, 4608, 12288, 256·2^16}, R5 AT-3145's shapes);
  - the engine's four Q4 shapes → accepted.
- **Bindings:** they are small fake allocations. The check depends on the scalars only (§3), so no 64 GiB
  allocation is needed.
- **R5's model tied to the emitter:** the AT-3145 index model runs against the annotated example's emitted `.cu`.
  The test asserts that the emitted text contains the expressions the model copies (`axc_ib0[b13_vi]`,
  `(unsigned long long)b8_rbase`, `const unsigned b8_rbase = (b6_row * b5_nv);`), and that every hoisted index is
  below `m·nv` for every enumerated row of the accepted shapes.

**AT-3155 (CUDA + GPU, `crates/axc-driver/tests/cuda_differential.rs`) `e1_q4_differential`, both picks.**
- **(a)** Annotated against un-annotated (annotation line removed) on CUDA, same test and device: y bit-identical on
  AT-3089's Q4 shapes and the engine's four Q4 shapes. Anti-vacuity: y is not all zero, and the two `.cu` texts
  differ.
- **(b)** The annotated example passes `port_case`: the f64 oracle and the CUDA-vs-Vulkan bound of CU §9. On Vulkan
  the annotation is inert.
- **(c)** AT-3090b's edge cases through the annotated kernel: M = 0 writes nothing (one block, sentinel y, as R5
  AT-3143(b), last and in its own context), and invalid K gives the NaN fill bit-identical to the un-annotated
  kernel. Both launches pass the precondition (bound 0, and `m·9·16`).

**AT-3156 (static, `r5_static.rs`) `e1_emitter_cubins_load_order`.**
- The annotated example's `.cu` at both picks, built with NVRTC 13.0.88 for sm_121: the cubin bytes equal R5's
  committed `port_rowptr_q4_lr{256,160}.cubin`.
- R5's load-order check gives `lane_first = true`, `w_reloads_in_loop = 0`, 1 lane and 1 straddle LDG, and 40
  registers.

**AT-3157 (CUDA, child process as AT-3074) `e1_wrap_trap`.**
- **Fixture:** `cu_e1_wrap.axc`.
  - It has `@hoist_index_base(w, n)`, `let base: u32 = off * 1u32;` and a loop reading `w[base + i]`.
  - It is launched with `off = 0xFFFFFFF0`, `n = 64`, so the bound check passes (64 ≤ 2^32) but the claim is false:
    `base + i` wraps.
- **Compiled with `--cuda-check-index-wrap`:** the launch fails with a driver error, stderr contains
  `axc: @hoist_index_base wrap: kernel cu_e1_wrap site 0`, and the parent sees the sentinel.
- **Text checks:** the checked build contains `axc_ib_chk`, and the unchecked build does not. The unchecked build
  is never launched.
- **The negative "wrapping shape refused"** is covered by AT-3154's m + 1 cases.

**AT-3158 (host-only, CLI subprocess tests in `crates/axc-driver/tests/e1_cuda.rs`) `e1_cli`.**
- `--cuda-check-index-wrap` with `--target cuda` exits 0, and the sidecar has `"check_index_wrap": true` in
  `codegen_options`. Without it the key is absent.
- With `--target spirv` (the default) it is refused with exit 2 and a message.
- An annotated kernel compiled for SPIR-V prints no `warning:`.

**AT-3159 (static + host) `e1_r5_continuity`.**
- `q4_port_source()` equals the example minus exactly one line, the annotation.
- R5's AT-3125a, AT-3129, AT-3141 and AT-3143 pass unchanged under their gates.
- `r5_static report` regenerates `R5-STATIC.json` and `.md` byte-identical to the committed ones.

**QA commands:** CLAUDE.md's lines, plus the two identity scripts of AT-3151 run against a worktree of the merge
base, `cargo test -p axc-runtime-cuda --lib` three times (fake-driver lock), and the AT-3157 child-process test
under `--test-threads=1`.

---

## 8. Documentation

- **`examples/q4k_matvec_v32.axc`**: the annotation, with a comment that gives R5 B.3.0's derivation of
  `m·9·(k/256)` and points to E1.
- **CU-cuda-backend.md**: a new section on `@hoist_index_base`, covering the rule, the emitted form, schema 1002,
  the precondition, the wrap trap, the UB note and the Vulkan inertness.
- **DESIGN.md**: the annotation, in the vocabulary of verified intent.
- **CHANGELOG.md**: `[Unreleased] — E1 (AT-3150..3159)`.
- **CLAUDE.md**: the feature-set line, `--cuda-check-index-wrap`, and the QA lines.
- **`R5-HANDOFF.md`**: the adoption steps (§5.3) and the two recorded candidates (§6).

---

## 9. Estimate

| part | lines |
|---|---|
| HIR: annotation lowering, bound grammar, site analysis (loop/binding depth), 6 errors | 250–350 |
| CUDA codegen: pointer emission, read rewrite, `axc_ib_chk` helper, option, meta 1002 field | 150–250 |
| runtime: schema 1001/1002, bound evaluation (u128), launch refusal, error type | 120–180 |
| driver: CLI flag, r5_static `q4_port_source()` | 50–80 |
| `scripts/cuda_identity.py` | 150–200 |
| tests AT-3150 … 3159 and fixtures | 700–900 |
| documentation | text |

Total about 1,400–1,950 lines. One pipeline cycle is likely; a second is plausible, because the HIR site analysis
is new code with a soundness role. This is more than R5 B.3.2's 150–250-line emitter-only estimate, because §3's
precondition and trap requirements were added after that estimate.

---

## 10. Risks

1. **The trusted claim.** A wrong bound on some future kernel silently changes results on CUDA where a sum wraps.
   - Mitigations: the runtime refuses any bound above 2^32; the wrap trap exists for testing; the annotation is
     rejected when nothing matches; HIR restricts the rule to readonly reads.
   - Automatic derivation would remove the trust, and is a future milestone.
2. **Register pressure on other kernels.** Only annotated kernels change, and only one is annotated here.
3. **NVRTC versions.** The performance evidence is for NVRTC 13.0.88 for sm_121. AT-3156 pins the cubin identity
   to it.
4. **The schema bump.** Consumers with a pre-E1 runtime cannot load the Q4 kernel's sidecar. That is intended:
   it fails closed.
5. **R5 tests silently changing meaning.** Handled by `q4_port_source()` and AT-3159.

---

## 11. Coder must not

- change the emitted text of any kernel without the annotation, or re-bless any golden;
- emit anything for the annotation on SPIR-V;
- add `__restrict__`, alignment hints or a 64-bit row computation to the emitted form, which would break AT-3150;
- annotate any example other than `q4k_matvec_v32.axc`;
- time anything, push, ssh, or touch `.pipeline/history/*.jsonl` or the engine repository.

---

## 12. Architect output

```json
{
  "verdict": "PROPOSED",
  "agent": "architect",
  "milestone_id": "E1-hoist-index-base",
  "summary": "Ship the confirmed row-pointer form as a kernel annotation @hoist_index_base(buffer, bound). HIR computes the rewritten sites target-independently (readonly-buffer reads whose index is a u32 add with exactly one immutable-let base declared outside the innermost enclosing loop; either side). The CUDA emitter hoists const <view>* axc_ib<N> after the base's declaration; SPIR-V is inert and byte-identical. Soundness: the author's bound is trusted; the runtime refuses any launch whose exactly evaluated bound exceeds 2^32 (schema 1002, fail-closed against old runtimes); --cuda-check-index-wrap traps on a wrap at run time. Only examples/q4k_matvec_v32.axc is annotated; its CUDA output equals the timed .cu byte for byte (AT-3150).",
  "acceptance_tests": ["AT-3150", "AT-3151", "AT-3152", "AT-3153", "AT-3154", "AT-3155", "AT-3156", "AT-3157", "AT-3158", "AT-3159"],
  "crates_touched": ["axc-hir", "axc-codegen-cuda", "axc-runtime-cuda", "axc-driver"],
  "crates_not_touched": ["axc-lexer", "axc-parser", "axc-codegen", "axc-runtime", "axc-optimize"],
  "spirv_capabilities_required": [],
  "open_questions": []
}
```
