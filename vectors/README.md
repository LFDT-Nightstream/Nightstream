# ProtogaLattice test vectors

These files are the inputs and expected outputs that the Rust implementation is checked against
(DR-002, item 5). Lean computes most expected outputs with
an executable function that a theorem proves equal to the specification. The sections below say
where an output is checked rather than proved, such as the assignments of `circuit/` and
`lane_package/`. Rust writes the proof fixtures in `ivc/` and `compressed/` after its verifier gives
each case its reason, and `ivc_check.py` and `compressed_check.py`, second verifiers in Python,
check them (DR-018, Phase 7c). The Rust code is not proved. It passes when it reproduces every
case, including the inputs it must reject.

v1 is DR-027's stacked light step on DR-030's lane cube, in one slot
(`paper/decisions/DR-027-stacked-claims.md`, "Dropping the refresh";
`paper/decisions/DR-030-hybrid-encoding.md`). An accumulator takes at most 64 light folds, and a
run of `n` steps takes `n` folds, the last in the final proof, so a run has at most 64 steps. v1
has no refresh and no boot. v1's families are `rq/`, `ccs/`, `reference_apps/`, `lane_fs/`, `lane_run/`, `golden/poseidon2/`
(the circuit and the setup), `lane_golden/poseidon2/`, `circuit/`, `lane_package/`, `ivc/`,
`compressed/`, `starstream/` and `params/`.
DR-035's compact v2 adds `lane_package_v2/` and `lane_fs/compact_v2.json`
([their section](#lane_package_v2-and-lane_fscompact_v2json-the-compact-f-dr-035)).

DR-027's unit F4 deleted, with their exporters and checkers, the families of DR-015's step, of
DR-020's refresh and of the two-slot IVC's two step circuits: `fs/`, `run/`, `refresh/`,
`package/`, and `golden/poseidon2/`'s `run.json` and `decide_reject.json`. DR-030's unit H6e
deleted, with their exporters and checkers, the families of DR-027's stacked step on DR-015's
square layout, which v1 was until then: `stack_fs/`, `stack_run/`, `stack_golden/poseidon2/` and
`stack_package/`. DR-037 deleted, with its exporter and checker, DR-029's memory block of a
segment, `memory_package/`. DR-038 replaced DR-037's whole-run memory check in Rust, so its blocks'
vectors `memory_run/`, the hashes `memory_package/blocks.json` and their checkers were deleted too.
All of them are in the repository's history. The exporter `pgl-memory-run` stays in `formal/`.

`rq/` covers the ring `R_q = F_q[X]/(X^64 + 1)` at v1's modulus, the prime
`q = 2^64 − 59 = 18446744073709551557` (DR-022). It has ring arithmetic, norms, the byte codec,
challenges from field elements, Ajtai commitments, and ring dot products with the order in which
the Toom-8 × Toom-4 kernel accumulates them.

`lane_fs/`, `lane_run/` and `lane_golden/poseidon2/` cover v1's step: one sum-check for Π_NC,
Π_CCS on an application CCS over `F_q` and the accumulator's equation, as in DR-015; then each
instance sends the `s + 2` values of its readings, 6 at v1 and 5 on these files' applications, and,
after `λ⃗`, one stacked claim; then DR-001's fold at degree 1 on 2 rows with `t = 1` (DR-027). A
witness's lanes are the coefficients of its ring elements, and the CCS's rows are the lanes, so the
sum-check runs on `{0,1}^{6+ℓ₁}` for `2^{ℓ₁}` elements (DR-030). `lane_fs/` has the step's tags,
its transcript, and proofs the verifier must accept and must reject; `lane_run/` has honest runs
and accumulators the final check must reject; `lane_golden/poseidon2/` has the golden run.
[`lane_fs/`, `lane_run/` and `lane_golden/poseidon2/`](#lane_fs-lane_run-and-lane_goldenposeidon2-v1s-step-on-the-lane-cube-dr-027-dr-030)
describes them, after [the step's conventions](#the-steps-conventions-dr-007-dr-008-and-dr-015),
the duplex, the samplers, the applications and the statement, which DR-027 and DR-030 keep from
DR-015's step.

`golden/poseidon2/` is DR-009's golden circuit and setup: DR-008's Poseidon2 permutation from an
input state to an output state written as a CCS over `F_q` (DR-014), at v1's own parameters
(`κ = 17`, `m = 256`), with DR-011's commitment key from a seed and its public-parameter digest.
[`golden/poseidon2/`](#goldenposeidon2-the-golden-circuit-and-setup-dr-009-dr-011-and-dr-014)
describes it. `lane_golden/poseidon2/` is v1's golden run: three steps of that permutation on that
circuit and key, folded by v1's step.

`circuit/` covers DR-018's recursion circuit, gadget by gadget: its rows over `F_q`, the honest
prover's assignment and the outputs, with the values Lean's executable functions give. Its check
and fold are DR-027's stacked step's.
[`circuit/`](#circuit-dr-018s-gadgets) describes them.

`lane_package/` is v1's one step circuit as Rust loads it, with no application: `F'` on the lane
cube in one slot, with its CCS, its prover's recipes and its input layout, the reference
application's block and its assembly at the golden base step, with the decider key's seed and
`pp`, `u_⊥`'s digest and the base step's state hashes.
[`lane_package/`](#lane_package-f-on-the-lane-cube-at-v1-dr-030) describes it.

`ivc/` is an IVC run over `F'` on the lane cube in one slot at v1 with the reference block
attached (DR-030), from Rust rather than Lean: a run of 64 steps, the most a run takes, its final
proof, and cases that change the proof or the statement, each with the reason the IVC verifier
gives. [`ivc/`](#ivc-an-ivc-run-in-one-slot-on-the-lane-cube-dr-018-phase-7-dr-027-dr-030)
describes it.

`compressed/` is that run compressed alone under v1's key (DR-028, amended by DR-033's item 6),
from Rust: with no last fold, the run's `U_n` and last fresh instance, a fresh sum-check on that
instance and one Akita-backed argument in place of the last fold and the witness, 118,123 bytes,
and cases that change the proof or the statement, each with the reason the compressed final verifier gives.
Lean emits `akita_root_descriptors.bin` by concatenating the six key30 Akita instance descriptors
in ascending witness and inverse dimension. Rust checks every byte with the pinned Akita encoder
in the [compressed verifier tests](../crates/protogalattice/src/tests/compress_final.rs).
[`compressed/`](#compressed-the-compressed-final-proof-of-an-ivc-run-on-the-lane-cube-dr-028-unit-c8-dr-030)
describes it.

v1 has no boot (DR-002, chosen by the user on 2026-10-21) and no refresh. DR-020's refresh, which
started an accumulator again at depth 0 after 64 light folds, superseded DR-004's boot, whose
vectors were removed on 2026-10-24 and 2026-11-10. On 2026-11-17 DR-027 dropped the refresh from
v1, so the cap of 64 folds is a cap of 64 steps on a run.

## Compressed lifecycle profile gates

[compressed_lifecycle_gate/gates.json](compressed_lifecycle_gate/gates.json) uses schema `pgl-vectors/compressed_lifecycle_gate/v1`.
[The compiled emitter](../formal/scripts/compressed_lifecycle_gate_vectors.lean) runs the proved front-door envelope dispatch, profile-gate matrix, and statement-gate functions across 133 cases covering kinds 15, retired 16, and 17, default v1 versus opt-in key28 entry points, same-block wrong-rank mismatches isolating rank enforcement from block-count checks, zero-step runs, step-cap exceedance, and version mismatches.
[The checker](compressed_lifecycle_gate_check.py) independently recomputes every verdict and checks the manifest pin; [the Rust test](../crates/protogalattice/src/tests/compressed_lifecycle_gate_vectors.rs) replays all 133 cases against `protogalattice::verify_lane_ivc_compressed` and `protogalattice::verify_lane_ivc_compressed_key28` (substituting genuine endpoints for committed kind-15 proofs and decodable zero bodies for assembled proofs while preserving the modeled front-door gate).

## Lane IVC lifecycle boundaries

[lane_ivc_lifecycle/lifecycle.json](lane_ivc_lifecycle/lifecycle.json) uses schema `pgl-vectors/lane_ivc_lifecycle/v1`.
[The compiled emitter](../formal/scripts/lane_ivc_lifecycle_vectors.lean) runs `LaneIVC.stateHashOfDigest`, `chainF` over the 64-step sequence of `ivc/ivc_v1.json`, and the proved lifecycle boundary rules, sweeping state hashes across `n ∈ {0, 1, 2, 63, 64, 65}` (both v1 and key28 tags, plus single-word sensitivity) and checking boundary decisions at `n ∈ {0, 1, 64, 65}` (binding `U_64` via `more_steps_rehashed` when `ivc/final_v1.bin` is absent).
[The checker](lane_ivc_lifecycle_check.py) independently recomputes every hash, cross-checks `ivc/ivc_v1.json`, and verifies the manifest pin; [the Rust test](../crates/protogalattice/src/tests/lane_ivc_lifecycle_vectors.rs) replays the state-hash and lifecycle accept/reject cases against production Rust.

## General IVC compiler and circuit encoding

[ivc_compiler/compiler.json](ivc_compiler/compiler.json) uses schema `pgl-vectors/ivc_compiler/v1`.
[The compiled emitter](../formal/scripts/ivc_compiler_vectors.lean) runs the proved straight-line compiler across four programs, eight positive executions, 54 witness mutations, and 11 malformed source and CCS encodings.
[The checker](ivc_compiler_check.py) independently decodes the source words, compiles the rows and setup words, verifies every positive and negative witness, and checks the manifest pin; [the Rust test](../crates/protogalattice/src/tests/ivc_compiler_vectors.rs) verifies `Ccs::unpadded`, `Ccs::words`, witness satisfaction, and `LaneAssembly::new` placement and error rejections.

## Built-in reference applications

[reference_apps/apps.json](reference_apps/apps.json) uses schema `pgl-vectors/reference_apps/v1`.
[The compiled emitter](../formal/scripts/reference_apps_vectors.lean) runs the blocks whose rows [ExecReferenceApps](../formal/tests/Exec/ExecReferenceApps.lean) gives the meaning of, and emits each block's setup words from `ccsWords` at the padded size of `StepBuilder`.

| Application | Lean block | Rows | Columns | Padded size | Private inputs |
|---|---|---|---|---|---|
| counter | `counterBlock` | 4 | 9 | 16 | 0 |
| inverse | `inverseBlock` | 7 | 13 | 16 | 2 |
| chain | the block of `chainApp` | 154 | 159 | 256 | 0 |

Each application stores three chained steps. A step holds its `inputs`, its `private_inputs`, its `outputs` and the full `assignment`, which starts with the constant 1.
Each rejection records its `assignment` and every row residual. A rejection with a `column` is the first step's assignment with that column incremented modulo q. The counter and the inverse application have one for each used column, and the chain has one for columns 0, 1, 4 to 9 and 158.
The inverse application's other rejections fill the assignment from the private inputs (0, 0), (0, 1) and (2, 3), whose product is not 1.
[The checker](reference_apps_check.py) rebuilds each CCS from the rows that `StepBuilder` writes, refills each assignment from its inputs with the Poseidon2 of `poseidon2_params.py`, and verifies the SHA-256 pin.
[The Rust tests](../crates/protogalattice/src/tests/reference_apps_vectors.rs) compare the shipped circuits' words and executed assignments with Lean's, and check that the inverse application's circuit refuses the rejected private inputs.

## Wire envelope framing

[wire_envelope/envelopes.json](wire_envelope/envelopes.json) uses schema `pgl-vectors/wire_envelope/v1`.
[The compiled emitter](../formal/scripts/wire_envelope_vectors.lean) exercises envelope framing through the proved commitment (kind 3) and lane-bundle (kind 13) codecs across four commitments (v1 and key28 ranks), two lane bundles (versions 1 and 2), and 40 malformed inputs covering bad magic, retired kinds (including kind 16), kind swaps, bad versions, truncation, trailing bytes, and non-canonical words (generic `decodeEnvelope` is guarded in [ExecWireEnvelope](../formal/tests/Exec/ExecWireEnvelope.lean)).
[The checker](wire_envelope_check.py) independently encodes and decodes every case and checks the manifest pin; [the Rust test](../crates/protogalattice/src/tests/wire_envelope_vectors.rs) asserts byte-exact round-tripping and exact `FormatError` variants on every rejection.

## SHAKE128 and SHAKE256 XOFs

[shake/shake.json](shake/shake.json) uses schema `pgl-vectors/shake/v1` with header fields `schema`, `theorems`, `count`, and `prefix_pairs`.
[The compiled emitter](../formal/scripts/shake_vectors.lean) calls `shake128` and `shake256` directly across 54 SHAKE128 cases, 58 SHAKE256 cases, and 18 prefix pairs (each naming two cases of the same rate and input).
Each case records `{rate, input_hex, out_len, output_hex}` where `rate` is the sponge rate in bytes (168 or 136).
[The checker](shake_check.py) replays every output against Python `hashlib` and checks the manifest pin; [the Rust test](../crates/pgl-hash/tests/shake.rs) checks every SHAKE128 case across 1-, 2-, and 8-way batches in bytes and words and every SHAKE256 case in bytes.

## LogUp lookup tables and batched inverses

[logup_lookup/lookup.json](logup_lookup/lookup.json) uses schema `pgl-vectors/logup_lookup/v1`.
[The compiled emitter](../formal/scripts/logup_lookup_vectors.lean) calls `lookupCode`, `tableInverses`, `combineInverses`, and `inverseAt` directly across 40 code mappings (including v1 and key28 bounds), three four-copy inverse tables (bounds 3, 16, and 128), and 36 singular-challenge refusals.
[The checker](logup_lookup_check.py) independently recomputes every code, inverse, linear combination, and refusal, verifies every emitted code is below 65,535, and checks the manifest pin; [the Rust test](../crates/protogalattice/src/tests/compress_argument/lookup_vectors.rs) replays all cases against the production lookup table and batched-inverse implementation.

## Sparse CCS applications

[ccs/ccs.json](ccs/ccs.json) uses schema `pgl-vectors/ccs/v1`.
[The compiled emitter](../formal/scripts/ccs_vectors.lean) runs the functions exercised by [ExecCCS](../formal/tests/Exec/ExecCCS.lean) and emits the exact setup words from `ccsWords`.

| Case | Rows × columns | State width | Row polynomial |
|---|---|---|---|
| bits | 2 × 2 | 0 | R1CS bit check |
| cubic | 4 × 4 | 1 | A³ − B with unsorted, repeated cells |
| nightstream | 8 × 8 | 2 | A·B − C + S⁷ |
| mixed | 4 × 8 | 1 | 2A²B − 3AB + 5C − D |

Each case stores the satisfied `z`, its ternary `encoded` witness with one ring element per column, the round-trip result, and one rejected assignment per column with that value incremented modulo q.
Each rejection records every row residual. Width zero has no public columns.
At the extension point `u` in low-bit-first row order, `pub_val` holds one pair per matrix. Removing columns 1 through 2w gives `priv_ccs`.
The `ccs_words` list retains cell order, duplicates and the original dimensions, with a trailing width only for positive widths.
[The checker](ccs_check.py) replays the arithmetic using `common_check.py` and verifies the SHA-256 pin.
[The Rust tests](../crates/protogalattice/src/tests/ccs_vectors.rs) use the unpadded constructor for these words and pad the degree-seven summary to the lane count of each profile for the parameter comparison.

## Compression claims and weights

[The emitter](../formal/scripts/compress_claims_vectors.lean) writes [claims.json](compress_claims/claims.json) with schema `pgl-vectors/compress_claims/v1` and fully qualified theorem names (including contextual soundness theorems whose interactive hypotheses are not discharged on the synthetic fixture).
[Python](compress_claims_check.py) reconstructs the fixture and checks the manifest pin. [Rust](../crates/protogalattice/src/tests/compress_argument/claims_vectors.rs) replays the verifier claim/row/weight checks and `cfg(test)` weight-table wrappers (`weights::table`, `weights::key_part`, `claim::claims`).
Field words are decimal strings, extension elements are pairs `[re, im]` with u² = 2, and ring coefficients start at degree zero.
The 256-row circuit packs six columns into four blocks with 41 radix-3 digits per column at κ = 17 or 23 radix-7 digits at κ = 16.

- `row_point_cases` checks every scaled equality weight for four and five variables. The singular cases have ω, ω² or ω⁴ equal to −1.
- `claim_check_cases` and `fresh_check_cases` compare the carried and zero-constant claims and all five named families.
  Each mutation starts from the honest case. Running mutations add one to Eval_K[0], Eval_A[1][47], e or u, or replace Eval_K with X₀.
  Fresh mutations add one to the value, Eval_K[0], Eval_A[2][0] or the first public input.
- `key_weight_cases` uses a two-step run and a one-step run sharing the circuit. The three claims start at offsets 0, 256 and 512, with counts at 1,024.
  Compare the explicit key fold, claimed sum, all 2,048 weights and the key, matrix and closed contributions at ρ.
  Both the batch and three distinct block points with lengths 4, 3 and 2 pin the block weights, key weight and individual Eval_K terms.

## Compression sum-check refinements

[The emitter](../formal/scripts/sumcheck_refinement_vectors.lean) writes [vectors.json](sumcheck_refinement/vectors.json) with schema `pgl-vectors/sumcheck_refinement/v1`, a list of fully qualified theorem names and the six objects below.
[The STATUS targets](../formal/tests/Exec/ExecSumcheckRefinement.lean) cover four separate substitutions on honest, regular kind-15 inputs.
The kind-17 file equality requires the dimension bound and column embedding on each group’s Boolean cube.
[The Rust test](../crates/protogalattice/src/tests/sumcheck_refinement_vectors.rs) replays `separable_key_product`, `structured_main`, `structured_tiles` and `direct_fresh_phase` through the production fast paths, replays `structured_deferred` through Rust’s fallback path (plus production 65,536-cell `block_vars = 16` deferred fast-path comparisons against independent generic `prove`), and compares `multi_slice_deferred` against dense Rust rounds.

Base words are canonical unsigned JSON integers below q. Extension elements are pairs `[re, im]` with u² = 2.
Each case has `n` rounds, a fixed tape of `challenges`, an initial `claim` and a `final_value` equal to the last polynomial evaluated at the last challenge.
Bind low bits first and read coefficients in ascending powers.
For the first five cases the third Rust return value is `witness_value`, the multilinear opening of the first column.

| Object and target | Inputs and comparison |
|---|---|
| `separable_key_product` · `SeparableKeyProductRefinement` | For `l = 6`, `b = 2`, the 256 pairs in `values` are block-major. Compare the 64 weighted `lanes` from four `blocks`, then supply those inputs and the 64-entry `form` to the key product prover. Compare eight triples in `rounds`. |
| `structured_main` · `StructuredTrackerRefinement` | The 1,024-cell slice at 0 spans two 512-cell blocks. The 512-cell slice at 1,024 spans one block. The last 512 cells contribute W·G. Require nine block variables and compare eleven quadruples. |
| `structured_tiles` · `StructuredTrackerRefinement` | Two 1,024-cell lookup slices at 0 and 1,024. Require ten block variables and compare eleven quadruples. Round zero has nine local pair bits, giving 256 low and two high equality weights. |
| `structured_deferred` · `StructuredDeferredRefinement` | At `n = 13` and `block_vars = 7` (128-cell chunks), three lookup slices cover binned dispatch (`vars = 12`, `split = 6 = block_vars - 1`, chunks 24..31 deferred), direct dispatch (`vars = 11`, `split = 5`, chunks 8..15 deferred), and an all-deferred slice (`vars = 10`, all 8 chunks deferred), plus 8 outside chunks (chunks 60..63 deferred). Compare thirteen quadruples and cross-check `trackerBindDeferredDispatch` on slice 0. |
| `multi_slice_deferred` · `MultiSliceMainSubstitution` | A lookup slice and a fresh slice each skip chunks 2 and 3 of four 16-cell chunks. Lean compares `MainRounds.onlineAll` at split 1 with `MainRounds.dense` and `TExpr.prover`. Compare eight quadruples against dense Rust rounds. |
| `direct_fresh_phase` · `DirectFreshPhaseRefinement` | Two 16-row instances use `lane = [true, false]`, four `alpha` coordinates and scalar `gamma` and `beta`. Check the zero claim, four nine-entry `full_rounds`, four seven-entry `quotient_tails` and two five-entry `final_values`. |

The two non-deferred structured cases supply 2,048 base cells in `witness`, one chunk of 2,048 extension pairs in `weights` and ten β coordinates.
The `structured_deferred` case supplies 8,192 base cells, 8,192 extension weights, twelve β coordinates, per-slice `split` and `deferred_chunks`, and `outside_deferred_chunks`.
The emitter supplies G directly and takes the remaining columns from `mainTables`.
The `multi_slice_deferred` case supplies 256 cells, 256 weights and six β coordinates.
Each slice gives its offset, variable count, lookup flag, ξ and λ.
Each lookup slice uses the first `vars` coordinates of β and the two seven-entry dictionaries.
The four base challenges τ avoid [−3, 3]. For a lookup cell w, `codes` indexes the dictionaries by w + 3.
The code array ends at the last lookup cell. The dictionary entries are A = Σ ψₖ/(τₖ − w) and B = Σ ψₖτₖ/(τₖ − w) in `inverse` and `scaled`.
The summand is W·G + ξ·eq(β, y)·(B − W·A) + λ·A on a lookup slice and W·G elsewhere.
`multi_slice_deferred` records the first skipped chunk and count per slice, with `block_vars` describing Lean’s window width.
[sumcheck_refinement_vectors.rs](../crates/protogalattice/src/tests/sumcheck_refinement_vectors.rs), [structured.rs](../crates/protogalattice/src/compress/sumcheck/structured.rs), and [weights.rs](../crates/protogalattice/src/tests/compress_argument/weights.rs) check the 65,536-cell deferred fast path and production tail restoration against independent generic `prove`.

For the direct batch, `matrices[instance][matrix]` lists sparse triples `[row, col, val]` for four 16-by-16 matrices.
The assignments have constant 1 and state width 1. Use 16 layout elements, 41 digits and head 3, with all 13 private spans set to lane for instance 0 and field for instance 1.
The row equation is M₀z·M₁z + (M₃z)⁷ − M₂z = 0.
The six base columns in `T` are mask, lane, M₀z through M₃z for instance 0 and zero mask, M₀z through M₃z, zero padding for instance 1.
The terminal readings contain the lane opening (zero when absent) followed by the four matrix openings.
The quotient tails omit coefficient zero.

[The independent checker](sumcheck_refinement_check.py) checks the manifest pin, schema, theorem list, input conventions, round sums and challenge updates.
It recomputes the dense polynomial at degree plus one points in every round, restores the quotient messages and checks the final multilinear evaluations.
Run from the repository root.

```sh
(cd formal && lake exe pgl-sumcheck-refinement-vectors)
python3 vectors/manifest.py --write
python3 -B vectors/manifest.py
python3 -B vectors/sumcheck_refinement_check.py
python3 formal/scripts/doc_names.py
```

## Prover kernels

[The emitter](../formal/scripts/kernel_vectors.lean) writes `kernels.json` from the same Lean functions used in [the file substitutions](../formal/tests/Exec/ExecSumcheckFiles.lean) and [round comparisons](../formal/tests/Exec/ExecSumcheckOptimizations.lean).
Field elements are canonical decimal strings. Extension elements are pairs in real, imaginary order.

| Case | What Rust compares | Independent check |
|---|---|---|
| `folding` | Replay and terminal values of lane, merged and range messages, including a change from four to eight words | Recover each omitted linear coefficient and check every round polynomial by dense folding |
| `fresh` | Kind-15 fresh rounds at the initial accumulator with ordinary and signed digits | Decode the ternary witness and evaluate the full gate at nine points per round |
| `key` | Key product triples, all eight challenges and opening across three weighted blocks and one padding block | Fold both columns and recompute the product claim |
| `scalar` | Kind-17 scalar pairs, duplex challenges and opening for three chunk sizes | Reconstruct triples, absorb them and evaluate the folded columns |
| `direct_batch` | Three assignments through all three rounds of `DirectFresh::batched_sumcheck`, the seven transmitted coefficients, all challenges and fifteen terminal readings | Evaluate dense folds at nine points, reconstruct the full message from each tail and replay the duplex |
| `direct` | Eight gate samples, the seven transmitted coefficients and all nine first-round coefficients restored by `factored::unpack` | Rebuild the quotient from its tail and claim, then check it at eight nodes and the full message at nine |
| `tail` | Sixteen rounds and the four restored columns at a nonzero offset | Fold both chunks explicitly |
| `scaled` | Two samples per round across the split, then all six messages from the structured and generic provers and acceptance by the round verifier | Rebuild the lookup dictionary, fold the dense columns and check the running claim |

Run from the repository root. Review fixture changes before updating the manifest.

```sh
(cd formal && lake build --wfail +tests.Exec.ExecSumcheckFiles +tests.Exec.ExecFoldingExamples && lake env lean --run scripts/kernel_vectors.lean)
python3 vectors/kernels_check.py
git diff -- vectors/kernels.json
python3 vectors/manifest.py --write
cargo test --locked -p protogalattice --lib lean_
```

The 64-cell `scaled` case runs the Rust fast path. Lean defers its last 16 zeros.
The separate `tail` case checks Rust's larger deferred chunks.
The scalar and batched DirectFresh cases draw their challenges from a duplex initialized with a test tag. The other cases supply their points directly.
These comparisons exercise production arithmetic on fixed inputs. They do not establish
that Rust always selects the right rows, builds a valid layout or schedules the right kernel.

## Regenerate the files

Run from `formal/`. v1's families:

```bash
lake exe pgl-vectors
```

```bash
lake exe pgl-toom8x4-vectors
```

```bash
lake exe pgl-ccs-vectors
python3 ../vectors/ccs_check.py
```

```bash
lake exe pgl-shake-vectors
python3 ../vectors/shake_check.py
```

```bash
lake exe pgl-logup-lookup-vectors
python3 ../vectors/logup_lookup_check.py
```

```bash
lake exe pgl-wire-envelope-vectors
python3 ../vectors/wire_envelope_check.py
```

```bash
lake exe pgl-reference-apps-vectors
python3 ../vectors/reference_apps_check.py
```

```bash
lake exe pgl-ivc-compiler-vectors
python3 ../vectors/ivc_compiler_check.py
```

```bash
lake exe pgl-lane-ivc-lifecycle-vectors
python3 ../vectors/lane_ivc_lifecycle_check.py
```

```bash
lake exe pgl-compressed-lifecycle-gate-vectors
python3 ../vectors/compressed_lifecycle_gate_check.py
```

```bash
lake exe pgl-lane-fs-vectors
```

```bash
lake exe pgl-lane-run-vectors
```

```bash
lake exe pgl-lane-golden
```

```bash
lake build --wfail +tests.Exec.ExecJointLive +VCVio.Algorithms.Sha2
python3 -B ../vectors/starstream_check.py --emit
```

```bash
lake env lean --run scripts/params_vectors.lean
```

```bash
lake exe pgl-circuit-vectors
```

```bash
lake exe pgl-compress-claims-vectors
python3 ../vectors/manifest.py --write
python3 -B ../vectors/compress_claims_check.py
```

```bash
lake exe pgl-compression-binding-vectors
python3 ../vectors/compression_v2_binding_check.py
```

```bash
lake exe pgl-lane-package
```

```bash
python3 ../vectors/lane_package_check.py --pack
```

`golden/poseidon2/`'s `circuit.json` and `setup.json` come from the emitter that
[`golden/poseidon2/`](#goldenposeidon2-the-golden-circuit-and-setup-dr-009-dr-011-and-dr-014)
names.

`ivc/` comes from Rust, after the lane package, from the repository root:

```bash
cargo run --release -p protogalattice --example ivc_vectors
```

```bash
python3 vectors/ivc_check.py
```

`compressed/` comes from Rust too, after `ivc/`, and needs 43.4 GB (measured 2026-11-23):

```bash
cargo run --release -p protogalattice --example compressed_vectors
```

```bash
python3 vectors/compressed_check.py
```

```bash
python3 ../vectors/manifest.py
```

The last command checks that the regenerated files are the committed ones, as CI does. Run
`python3 ../vectors/manifest.py --write` only when you intend to change the vectors, and review the
diff of `MANIFEST.sha256` before you commit it.

`pgl-vectors` writes `../vectors/rq/*.json`, into the directory given as its one argument if there
is one. Two runs write the same bytes. `python3 vectors/rq_check.py` checks `rq/` against a second
implementation of the ring, the codecs, the challenges, the Ajtai commitments and the dot products.
`pgl-toom8x4-vectors` writes `../vectors/rq/toom8x4.json`, into the directory given as its one
argument if there is one, in about 4 seconds (measured 2026-12-22, one run), and two runs write
the same bytes. The lane
families' emitters and checkers, and their times, are in
[their section](#lane_fs-lane_run-and-lane_goldenposeidon2-v1s-step-on-the-lane-cube-dr-027-dr-030).
`python3 vectors/golden_check.py` checks the golden circuit and the setup in about 7 seconds
(measured 2026-11-22, one run, beside a Lean build). `scripts/params_vectors.lean`
writes `../vectors/params/v1.json`, v1's numbers, which `paper/checks/v1_security.py` compares
with its own derivation ([`params/`](#params-v1s-numbers)). `pgl-circuit-vectors` writes
`../vectors/circuit/*.json`, compiled, in about 54 seconds at a peak resident set of 2.5 GB, and
`python3 vectors/circuit_check.py` checks them in about 8 seconds (measured 2026-11-18, one run
each at a load average of about 3). `pgl-lane-package` writes `F'`'s package as binary files with
`fprime_v1.json` into `../vectors/lane_package/`, and `lane_package_check.py` checks it
([`lane_package/`](#lane_package-f-on-the-lane-cube-at-v1-dr-030)). `pgl-lane-package --compact`
writes the compact package with `fprime_v2.json` into `../vectors/lane_package_v2/`, and
`lane_package_check.py --compact` checks it
([`lane_package_v2/`](#lane_package_v2-and-lane_fscompact_v2json-the-compact-f-dr-035)). `examples/ivc_vectors.rs`
proves 64 steps on `F'` on the lane cube in one slot and writes `../vectors/ivc/` after
`lane_ivc::verify_lane_ivc` has given every case its reason, and `python3 vectors/ivc_check.py`
checks every case against a second implementation of the IVC verifier. Two runs of the emitter
write the same bytes. The emitter took 19.2 seconds at a peak footprint of 2.42 GB, and
`ivc_check.py` 76 seconds, 145 with `--self-test` (measured 2026-11-22, one run each, release).
A Rust test of 64 honest steps of the reference application at v1, with the final proof's
verification, is `crates/protogalattice/src/tests/lane_ivc.rs`'s ignored test of the cap at v1.

## Conventions

Every file is one JSON object with these header fields, then `cases`:

| Field | Value |
|---|---|
| `schema` | `pgl-vectors/rq/<file>/v1` |
| `q` | the modulus, a decimal string |
| `N` | `64`, the number of coefficients |
| `theorems` | the Lean theorems that back the file, by full name |
| `count` | the number of cases |
| `cases` | one object per line, keys in alphabetical order |

Values inside a case use these encodings:

* A ring element is an array of 64 decimal strings. Entry `i` is the coefficient of `X^i`, its
  canonical residue in `[0, q)`.
* A centred coefficient is a JSON integer in `(−q/2, q/2]`. It is Mathlib's `ZMod.valMinAbs`:
  `a` if `a ≤ (q − 1)/2`, else `a − q`.
* Bytes are a lowercase hexadecimal string, two digits per byte.
* Norms are decimal strings, because an `ℓ1` norm can exceed `2^64`.
* `label` names the case. Labels are unique within a file and carry no meaning.

The Lean theorems below live in `formal/ProtogaLattice/`, and `formal/tests/Exec/ExecRq.lean`
states the corresponding target. `tests/Exec/ExecRq.lean` also fails to build if a file names a
theorem that does not exist. `formal/scripts/doc_names.py` checks the theorems of `toom8x4.json`,
which its own emitter names.

## Files

### `rq/ring.json`, 200 cases

Every ordered pair of ten fixed elements, then 100 pairs of uniform elements.

| Key | Value |
|---|---|
| `a`, `b` | the inputs |
| `add`, `sub`, `mul` | `a + b`, `a − b`, `a · b` in `R_q` |
| `neg_a` | `−a` |

`mul` is the product modulo `X^64 + 1`, so `X^64 = −1`. With `c_t = ∑_{i+j=t} a_i b_j` for
`t < 128`, the plain product, coefficient `k < 64` of `a · b` is `c_k − c_{k+64} mod q`.
Theorems: `RqC.toRq_add`, `RqC.toRq_sub`, `RqC.toRq_neg`, `RqC.toRq_mul` and `RqC.zcoeff_mul`.
Target: `RqCRing`.

### `rq/norms.json`, 153 cases

The fixed elements, 40 uniform elements, and 20 elements with centred coefficients bounded by each
of 1, the challenges' 2, `T = 128`, v1's `γ = 8192` and `2^62`.

| Key | Value |
|---|---|
| `x` | the input |
| `centred` | the centred coefficients of `x` |
| `inf_norm` | `max_i abs(centred_i)` |
| `one_norm` | `∑_i abs(centred_i)`, below `2^69` |
| `is_challenge` | whether every centred coefficient lies in `[−2, 2]` |

Theorems: `RqC.infNorm_eq_negaInfNorm`, `RqC.oneNorm_eq_negaOneNorm`, `centre_eq_valMinAbs`,
`RqC.isChallenge_iff_mem` and `mem_v1ChallengeSet`. Targets: `RqCNorms` and `V1ChallengesC`.

### `rq/encode.json`, 63 cases

The fixed elements and 50 uniform elements.

| Key | Value |
|---|---|
| `x` | the element |
| `bytes` | its encoding, 512 bytes |

The encoding is 64 little-endian 8-byte words, word `i` holding the canonical coefficient of
`X^i`. Decoding `bytes` gives `x` back. Theorems: `RqC.getElem?_encode`, `RqC.length_encode` and
`RqC.decode_eq_some_iff`. Target: `RqCCodec`.

### `rq/encode_vec.json`, 21 cases

The empty vector and five uniform vectors of each length 1 to 4.

| Key | Value |
|---|---|
| `m` | the vector length |
| `v` | `m` ring elements |
| `bytes` | the concatenation of their encodings, `512 m` bytes |

Theorems: `RqC.encodeVec_eq_flatten`, `RqC.length_encodeVec` and `RqC.decodeVec_eq_some_iff`.
Target: `RqCCodec`.

### `rq/decode_reject.json`, 57 cases

Inputs the decoders must reject.

| Key | Value |
|---|---|
| `target` | `"ring"` for one ring element, `"vec"` for a vector |
| `m` | the vector length for `"vec"`, else `null` |
| `bytes` | the input |

A ring element decodes only from exactly 512 bytes whose 64 words are all below `q`. The cases
are wrong lengths, and valid encodings with one word replaced by a value from `q` to `2^64 − 1`.
The `"vec"` cases do the same for `m = 2`. Theorems: `RqC.decode_isSome_iff`,
`RqC.decode_eq_some_iff` and `RqC.decodeVec_eq_some_iff`. Target: `RqCCodec`.

### `rq/challenge.json`, 162 cases

DR-023's challenges of `C = [−2, 2]^64` from five field elements, the header's `elements`. The
cases are 12 draws that pin the lanes' order and the base-5 digits with their offset `2`: `0`, `1`,
`4` and `5` in lane 0, `q − 1` in lane 0 and in every lane, `1` in each other lane alone, and the
lanes of `5^64 − 1` and of `5^64`; then 150 uniform draws.

| Key | Value |
|---|---|
| `elements` | the input, 5 canonical field elements as decimal strings, lane 0 first |
| `challenge` | the challenge, a ring element |
| `centred` | its centred coefficients, each in `[−2, 2]` |
| `is_challenge` | always `true` |

The draw is the number `n = x_0 + x_1 q + x_2 q^2 + x_3 q^3 + x_4 q^4`, and coefficient `h` is
digit `h` of `n mod 5^64` in base 5, minus 2 (SuperNeo's decoder). With `q^5 = a · 5^64 + r`,
`r` challenges have `a + 1` draws and the others `a`. So the law of a challenge from uniform
elements is within `2^−173` of the uniform law on `C`, and no challenge is more than
`1 + 2^−171` times as likely as under it. The hash that produces the elements is not specified
here. That its output is uniform is DR-002's Fiat–Shamir assumption. Theorems:
`valMinAbs_challengeOfDraw`, `isChallenge_challengeOfDraw`, `toRq_challengeOfDraw_mem`,
`card_fiber_challengeOfDraw` and `mem_v1ChallengeSet`. Targets: `DrawInC` and `V1DrawLaw`.

### `rq/ajtai.json`, 20 cases

Four commitments for each shape `(kappa, m)` in `(1, 1)`, `(1, 3)`, `(2, 3)`, `(3, 2)` and
`(2, 4)`. `A` is uniform. `w` is uniform in odd cases and has centred coefficients in `[−1, 1]` in
even cases.

| Key | Value |
|---|---|
| `kappa`, `m` | the shape of `A` |
| `A` | the `kappa · m` entries of `A`, row by row; entry `i m + j` is `A[i][j]` |
| `w` | `m` ring elements |
| `commitment` | `A w`, `kappa` ring elements |

Theorems: `RqC.toRq_commit`, `RqC.commit_eq_mulVec`, `RqC.ofRowMajor_rowMajor` and
`getElem?_rowMajor`. Target: `RqCCommit`.

### `rq/toom8x4.json`, 22 dot products and 4 preparations

The top-level `prepare_cases` array is separate from the 22 entries in `cases` counted by `count`.
Each entry has a `label`, an `operand` in the ring encoding above and `raw_words`, 210 unsigned 64-bit integers written as decimal strings.
The operands are zero, the unit, all coefficients equal to `q − 1`, and a mix of small and large signed coefficients.
Compare all 210 words with `Toom8Pieces::raw_words()` after preparation, including words at or above `q`.

Dot products `∑_i a_i · b_i` of 1, 2, 3, 8 and 16 terms, each with one of the four orders in which
Rust's Toom-8 × Toom-4 sum of products (`crates/pgl-arith/src/rq/toom.rs`) accumulates the terms.
The operands are `0`, `1`, `−1`, the element with every coefficient `q − 1`, the element with every
coefficient `(q − 1)/2`, the fixed elements and uniform elements. `n` terms of `−1` squared put
`q − 1` in both words of a lane, so the lane wraps `n − 1` times, the most `n` products can.

| Key | Value |
|---|---|
| `a`, `b` | the `n` terms of each operand, in order |
| `dot` | `∑_i a_i · b_i` in `R_q` |
| `schedule` | the order of accumulation, an object with a `kind` |

| `kind` | Other keys | The order |
|---|---|---|
| `flat` | none | `Toom8Products::add` on each term in turn |
| `contiguous` | `blocks` | `Toom8Products::add_contiguous` on each consecutive block of terms, of the sizes in `blocks` |
| `pair_contiguous` | `blocks`, `mask`, `mask_dot` | `Toom8Products::add_pair_contiguous` on each consecutive block, with `a` as the key, `b` as the masked words and the `n` elements of `mask` as the mask's words; the mask's sum is `mask_dot`, `∑_i a_i · mask_i` |
| `merged` | `parts` | each consecutive part of terms, of the sizes in `parts`, summed by `Toom8Products::add` from `Toom8Products::ZERO`, then `Toom8Products::merge` of the parts in turn into `Toom8Products::ZERO` |

The sizes are positive and sum to `n`. Every order gives the same `dot`.
The `Toom8x4CrtDot` target and its companion audited lemmas cover the following results.

- `preparePieces_lt` and `preparePieces_cast` show that each prepared word of a canonical ring element fits in `u64` and is congruent modulo `q` to its `toom8x4Eval` value.
- `preparePieces_halfAccum` establishes `Toom8HalfAccum` for any schedule that consumes a permutation of the concrete products in each lane.
- `LazySched.run_eq_divMod` and `LazySched.run_eq_of_perm` account for every carry independently of product order.
  Separately from `Toom8x4CrtDot`, the audited lemma `lazyAddPairContiguous_eq` identifies the paired update with two contiguous updates.
  For at most `toom8MaxProducts` products of two `u64` words, `LazySched.u64Safe` and `LazySched.capacity_v1` bound the high counters and give the canonical residue.
- `toom8x4_prepare_crt_dot_eq_sum_mul_sched` recovers every coefficient of the ring dot product for `n ≤ toom8MaxProducts` when both halves consume the prepared products in any order.
  `RqC.zcoeff_mul` specifies the underlying ring product.

## How the inputs are made

The fixed elements are listed in `formal/ProtogaLattice/Implementation/Export/Vectors/Vectors.lean` (`fixed`). The
others come from SplitMix64, a deterministic generator for test inputs. It is not suitable for
cryptography. With all arithmetic mod `2^64`, each step is:

```
s = s + 0x9E3779B97F4A7C15
z = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9
z = (z ^ (z >> 27)) * 0x94D049BB133111EB
output z ^ (z >> 31)
```

Each file has its own seed: 1 for `ring.json`, 2 for `norms.json`, and so on up to 8 for
`ajtai.json`, in the order the files are listed above, and 9 for `toom8x4.json`. A uniform coefficient is an output mod
`q`. A coefficient bounded by `B` is `(output mod (2B + 1)) − B`. A byte is the low byte of an
output. The inputs are written out in full, so a consumer never needs to rerun the generator.

## What the emitter is trusted for

`pgl-vectors` (`formal/ProtogaLattice/Implementation/Export/Vectors/VectorsMain.lean`) is not proved. It picks the inputs
and formats the outputs. Every output is a value of a function in `formal/ProtogaLattice/Foundations/Ring/Rq/Basic.lean`
or `formal/ProtogaLattice/Implementation/Transcript/Encoding/Bytes.lean`, and the theorems named above prove those functions
equal the specification. Before it writes, the emitter checks that each encoding decodes to its
element and that the decoders reject every case of `decode_reject.json`. It writes no file if a
check fails. `Export.params_eq_v1` proves that the emitter's `q` and `N` are those of
`Params.v1`.

The unproved emitter `pgl-toom8x4-vectors` (`formal/scripts/toom8x4_vectors.lean`) computes `dot` and `mask_dot` with the product and sum of `RqC`.
For each operand, including masks, `preparePieces` splits the coefficients with `tFold` and `residueWord` at `±r`.
It reads blocks at `4 j + k`, evaluates each column at 15 points (including the reversed column for reciprocal points), and evaluates each resulting row at 7 points.
Lane `105 h + 7 i + p` holds the resulting word for half `h` and point indices `i` and `p`.
For each half, the emitter uses `halveN` and `toom8x4Eval` to compute the canonical evaluation independently.
It checks that each prepared word is below `2^64` and reduces to that evaluation modulo `q`.
It records the original words for the four preparation cases and passes the original words of each dot product to `LazySched` and `lazyAddPairContiguous`.
In `two_term_minus_one_squared`, lane 106 must use `residueWord (9 * q) = q` for both operands, so the two products give one carry and a low word of `2 q² − 2^128` even though the canonical evaluation is zero.

The emitter checks each lane's exact quotient and remainder by `2^128`, its canonical `foldWide` residue, and the maximum of `n − 1` carries for the cases of `−1` squared.
It checks that interpolation, folding and joining recover the recorded dot products.
The interpolation matrices use the emitter's own code because `lagrangeInv` is noncomputable.
The dot-product cases omit the intermediate sums and carries.
The emitter writes no file if a check fails.

`vectors/rq_check.py` independently checks the ring operations and reduction, centred norms, encodings, decoder rejection reasons, challenges and Ajtai commitments.
It also recomputes the exact preparation words and checks the dot products and their schedules.

`Foundations/Ring/Rq/Native.lean`, `Foundations/Ring/Rq/Basic.lean`, `Implementation/Transcript/Encoding/Bytes.lean` and the emitter import only
Lean's own libraries (`Init` and `Lean.Data.Json`), so the executable links no Mathlib code.
`pgl-toom8x4-vectors` imports the lane model and links Mathlib.

## The step's conventions (DR-007, DR-008 and DR-015)

v1's step is DR-027's stacked light step on DR-030's lane cube
([`lane_fs/`, `lane_run/` and `lane_golden/poseidon2/`](#lane_fs-lane_run-and-lane_goldenposeidon2-v1s-step-on-the-lane-cube-dr-027-dr-030)).
It keeps DR-015's transcript up to the sum-check's rounds
(`paper/decisions/DR-015-merged-sumcheck.md`), and these conventions are the ones the lane
families and `circuit/` share. They are written for DR-015's square layout, one witness entry a
column and a row a position, which `circuit/` keeps; the lane families' section lists what DR-030
changes. DR-007
(`paper/decisions/DR-007-fiat-shamir-transcript.md`) gives the order of operations and the proof's
bytes, and DR-008 (`paper/decisions/DR-008-recursion-transcript.md`) gives the hash: Poseidon2 over
`F_q` in a duplex sponge. A Rust verifier that reproduces the files derives every challenge as Lean
does, and the recursion circuit checks the same proofs. `E = F_q[u]/(u^2 − 2)`, a field of degree
`ν = 2` over `F_q`, since `2` is not a square modulo `q` (`q ≡ 5 (mod 8)`, `nonSquare_v1`). The
ring is v1's.

### Values, the hash and the tags

* A field element is a decimal string, its canonical residue in `[0, q)`. Ring elements are
  encoded as in `rq/`. An element `a + b u` of `E` is the pair `[a, b]` of field elements. A
  challenge of `C` is an array of 64 centred integers in `[−2, 2]`. A label is the hex of its bytes.
* Poseidon2 is DR-008's instance over `q` (DR-026), SuperNeo's: width 16, `x^7`, 8
  full and 22 partial rounds, the 4×4 block `circ(2, 3, 1, 1)` of the external layer, the
  reference's Grain round constants for `q` at `(8, 22)`, and the internal diagonal
  `[1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]` in `F_q`, as in
  `formal/ProtogaLattice/Implementation/Transcript/Hash/Poseidon2.lean` (`v1RoundConstants`, `v1Diagonal`).
  `paper/checks/poseidon2_params.py` derives the rounds and constants from the reference's rules,
  checks its derivation against five published instances and the reference's conditions on the
  diagonal, and pins the constants, the diagonal and the permutation of `(0, …, 15)` in
  `vectors/poseidon2/v1.json`.
* The duplex has a 16-element state, rate 12 and capacity 4. It starts at zero with the tag in
  elements 12 and 13, absorb position `0` and squeeze position `12`.
  * To absorb `x`, permute and reset the absorb position if it is 12, add `x` there and advance.
    After an absorb, the squeeze position is 12.
  * To squeeze, permute and reset both positions if the squeeze position is 12, then read there
    and advance.
* A request reads 5 field elements per challenge of `C` (sample kind `1`), 2 per element of `E`
  (kind `2`) and 1 per element of `F_q` (kind `3`).
  * A challenge of `C` is `rq/challenge.json`'s map on its 5 elements: challenge `i` of a request
    reads elements `5i` to `5i + 4`, lane 0 least significant.
  * An element of `E` is its two elements, the constant coordinate first.
* A tag is the first 16 bytes of SHAKE256 of DR-007's frames of the domain, the parameter words and
  the I/O pattern, read as two 8-byte little-endian words mod `q`. In the pattern an absorb's
  payload is its element count (8 bytes) and a request's is its sample kind and count (4 bytes).
* `tests/Exec/ExecPoseidon2.lean` checks the permutation against `vectors/poseidon2/v1.json`.

### The application, the words and the statement

A step case is one fold step at a small size, with `κ = 2` and `L = 64`.

* The application is a CCS over `F_q` on `M = 2^ℓz` values with the constant first, `2^ℓz` rows,
  `s = 3` matrices and a state width `w` (`app`, below). Its degree `deg` is the length of its
  longest term.
* With `w > 0` (DR-014, decision 2), columns `1` to `w` hold the input state and columns `w + 1`
  to `2w` the output state. These are the public columns. The statement's `state` holds their
  `2w` values, the input state first, and the assignment holds them too. At `w = 0` there is no
  public column, no `state`, and every rule below that mentions them changes nothing.
* The witness is DR-010's digit encoding of a solution `z`: `m = M` ring elements with
  coefficients in `[−1, 1]`. Entry `b` holds the balanced ternary digits of the centred `z_b`,
  coefficient `t` the digit of `3^t`, so `z_b = θ(w_b)` with `θ(p) = ∑_t p_t 3^t`. At v1's `q`
  41 digits suffice, so coefficients `41` to `63` are zero. Digit `0` of `c` is `c − 3y` with
  `y = ⌊(c + 1)/3⌋`, and the others are `y`'s digits (`balDigits 3 1`). Entry `0` is zero, and
  `z_0 = 1`.

The parameter words. Every tag absorbs DR-007's 12 words `q, N, κ, m, n, d, k, ν, L, B, B_C, T`,
with `d = 1`, the degree of the claim rows the fold folds, and `n = sν` the matrices' claim rows,
the witness's `ν` rows being `f_RP` outside it, as in DR-007 (DR-015 section 4, `Params.words`). At
v1 they are `q, 64, 17, 2^19, 8, 1, 1, 2, 64, 1, 2, 128`. In these files `κ = 2`, `m = 2^{ℓz}` and
`n = 6`, for three matrices, and the others are v1's, so the words do not depend on the application's degree.

The layout. The sum-check runs over `{0,1}^ℓ` with `ℓ = ℓ₀ + ℓ₁`, `ℓ₀ = 6` and `ℓ₁ = ℓz`.
Variables `0` to `5` are the bits of a coefficient index and variables `6` to `ℓ − 1`
the bits of a position, which is a witness entry and a row of the application. `bits(t)` is the six
bits of `t < 64 = 2^ℓ₀`, little-endian, and `bits₁(j)` the `ℓ₁` bits of a position `j < m`. For points of
one length, `eq(x, z) = ∏_j (x_j z_j + (1 − x_j)(1 − z_j))`. The application is square: `2^{ℓz}`
rows and `2^{ℓz}` values.

The claims at a point. A witness `w ∈ R_q^m` with slack `u ∈ R_q` has `s + 1` claims at a point
`x ∈ E^{ℓ₁}`, each a pair of ring elements, its coordinates in `E`'s basis `1, u`: coordinate
`a < 2` of claim `l ≤ s` is `X_{2l+a} = ∑_{j<m} coord_a(eq(bits₁(j), x)) · L_l(u, w)_j`, where a
scalar of `F_q` multiplies every coefficient, `L_0(u, w) = w`, and for `l ≥ 1`
`L_l(u, w)_j = ∑ v · w′_b` over the cells `(j, b, v)` of matrix `l − 1` outside the public columns
`1` to `2w`, with `w′_0 = u` and `w′_b = w_b` for `b ≥ 1`. Claim `0` is the witness's own (Π_NC's
`ŷ`) and claim `l + 1` is `M_l^priv w′` at `x` (Π_CCS's `D_l`, DR-014's private matrix, so the
claims are one relation per CCS, whatever the state). They are linear in `(u, w)`.

The statement. A step's tag has the domain `ProtogaLattice/v1/step/poseidon2`, the parameter words
and the pattern of its operations, with an absorb's element count and a request's sample kind and
count. After the tag, the duplex runs, up to the sum-check's rounds:

| Operation | Label | Content |
|---|---|---|
| absorb | `pgl/pp` | `pp`, 4 elements |
| absorb | `pgl/index` | the fold index, 1 element |
| absorb | `acc/digest` | the input accumulator's digest, 4 elements |
| absorb | `fresh/cm` | the fresh commitment, `κ` ring elements |
| absorb | `pgl/state` | only when `w > 0`: the statement's `2w` public values, the input state first |
| request | `sum/alpha` | `α`, `ℓ` elements of `E` |
| request | `sum/beta` | `β_lo`, `ℓ₀` elements of `E` |
| request | `sum/gamma` | `γ`, 1 element of `E` |
| for each round `i < ℓ`, absorb | `sum/round` | round `i`'s message: `kl = 2b = 4` elements of `E` in a coefficient round (`i < 6`), `kh = max(2b, deg + 1)` in a position round |
| then request | `sum/r` | `ρ_i`, 1 element of `E` |

`deg` is the application's degree, the length of its longest term. A round's message is its round
polynomial's coefficients other than the linear one, the constant first: `(m_0, m_2, …, m_k)`, `16 kl`
bytes in a coefficient round and `16 kh` in a position round. The verifier recovers each round's
polynomial from its message and the running claim `c_i`:
`g_i(X) = m_0 + (c_i − 2m_0 − ∑_{j≥2} m_j) X + ∑_{j≥2} m_j X^j`, with `c_{i+1} = g_i(ρ_i)` from the
step's claimed sum `c_0`. Every recovered polynomial meets its round's sum, so the sum-check's final
check is `c_ℓ = V` for the step's final value `V`, with `ρ_lo = (ρ_0, …, ρ_5)`,
`ρ_hi = (ρ_6, …, ρ_{ℓ−1})`, the application's terms `(c_j, S_j)`, and:

* `NC(y) = ∏_{a=−b+1}^{b−1} (y − a)`, `(y + 1) y (y − 1)` at `b = 2`;
* `θ(p) = ∑_t p_t 3^t ∈ F_q`, and `P_l(ρ_hi)` is DR-014's public term, which the verifier
  computes itself: the sum over `M_l`'s cells `(row, col, v)` with `1 ≤ col ≤ 2w` of
  `eq(bits₁(row), ρ_hi) · v · x_col`, where `x_col` is the statement's state at index `col − 1`. It
  is `0` when `w = 0`. The fresh claims of matrix `l` are those of `M_l` without its cells in public
  columns (DR-014, decision 3);
* `K̃(ω)(x) = ∑_{t<64} eq(bits(t), β_lo) · ((ω · a_0(x))_t + (ω · a_1(x))_t u)` for a ring element
  `ω`, where `a_c(x)` is the ring element whose coefficient `k < 64` is `coord_c(eq(bits(k), x))`,
  the coordinate of `u^c`, and the product is in `R_q`;
* `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2u)`, in `E`, with the
  input accumulator's carried point `r` and its conjugate `r̄`, `a + bu ↦ a − bu` in each
  coordinate.

The verifier gives the first of these reasons that applies, or accepts:

1. `index_at_cap`: the fold index is `L = 64` or more;
2. `length`: the proof does not have its length;
3. `non_canonical`: a word of the proof is not below `q`;
4. `final_check`: the step's checks fail.

Each sum over `t < 64` is an inner product `⟨c, a⟩` of a coefficient vector `c` with a ring
element `a`. DR-003 writes it as a constant term through the twist for `X^64 + 1`:
`tw(c)_0 = c_0` and `tw(c)_i = −c_{64−i}` for `0 < i < 64`, so `ct(tw(c) · a) = ⟨c, a⟩`, with
`ct` the constant coefficient of the product modulo `X^64 + 1` (`negaTwistCoeff`). Since
`N = 2^ℓ₀`, every `t < 64` is a coefficient and no slot is empty.

### The applications

The step and run files prove four applications, which `formal/ProtogaLattice/Implementation/Export/Vectors/Common.lean`
defines, here at their square sizes; the lane families take `boolCCS` and `quintCCS` at 7 values:

* `boolCCS 1` (`m = 2`): `A = B = C = I`, so row `i` is `z_i^2 − z_i` and every value is a bit.
* `cubeCCS` (`m = 4`), on `z = (1, a, a^2, a^3)` for a uniform `a`: row 1 is `z_1 z_1 − z_2`, row 2
  `z_1 z_2 − z_3`, row 3 `z_0 z_3 − z_3` (it reads the constant column), and row 0 is empty. Its
  values are full-size field elements, so the witness uses the high digits of the encoding.
* `stateCCS` (`m = 4`), of state width `w = 1`, on `z = (1, x, y, t)` for a uniform `x`: the
  input state `x` (column 1), the output state `y` (column 2) and one private value `t` (column 3).
  Row 0 is `z_1 z_1 − z_3`, so `t = x^2`; row 1 is `z_3 (z_1 + z_3) − (z_2 − z_1)`, so
  `y = f(x) = x^4 + x^3 + x`; rows 2 and 3 are empty. Its cells `(row, col, val)`, by row and
  then by column, are: in matrix 0, `(0, 1, 1)` and `(1, 3, 1)`; in matrix 1, `(0, 1, 1)`,
  `(1, 1, 1)` and `(1, 3, 1)`; in matrix 2, `(0, 3, 1)`, `(1, 1, −1)` and `(1, 2, 1)`. The order
  matters, since `pgl/pp` hashes the cells in order. Each matrix has a cell in a public column and
  one in column 3. The statement's `state` is `(x, f(x))`.
* `quintCCS 1` (`m = 2`): matrix `0` the identity, matrices `1` and `2` empty, and the terms
  `(1, [0, 0, 0, 0, 0])` and `(−1, [0])`, so row `i` is `z_i^5 − z_i` and every value is a bit.
  Its degree is 5, so its position rounds send `kh = 6` elements of `E` where its coefficient
  rounds send 4.

A step's inputs come from the SplitMix64 generator above (`Fs.inputs`). Each step's seed gives, in
order, the solution (for `boolCCS 1` and `quintCCS 1` a bit per value after the constant, from a
uniform ring element's first coefficient each; for `cubeCCS` one uniform ring element whose first
coefficient is `a`; for `stateCCS` one whose first coefficient is `x`), `fresh` (`κ` ring
elements), one ring element whose first 4 coefficients are `pp`, and 3 ring elements (`foldT`),
which `F` comes from when the step sends one. The inputs are written out in full. `common_check.py` holds the checkers' second
implementation of these conventions: the framing of tags, the samplers, `E`, `eq`, DR-003's twist,
the ring on `X^64 + 1`, the encoding, the claims at a point and the applications.

## Bounded-nonce sampler for v2

[`sampler_v2/sampler.json`](sampler_v2/sampler.json) uses schema `pgl-vectors/sampler_v2/sampler/v1`.
Regenerate and verify it from `formal/` with

```bash
lake exe pgl-sampler-v2-vectors
python3 -B ../vectors/sampler_v2_check.py
```

[DR-047](../paper/decisions/DR-047-bounded-nonce-sampler.md) defines the tag framing, nonce range and Q15 acceptance rule.
The two tag words, five seed words and five squeezed words are unsigned JSON integers below the field modulus.
Read them losslessly as 64-bit integers.
The seed bytes concatenate the words as eight-byte little-endian values.
The cosine table and the centred coefficients are signed integers.
The threshold keys are the decimal strings 26 and 27.

Each of four seeds uses the first passing 8-bit nonce at `T = 27`.
For each root the file gives the real and imaginary sums, their squared magnitude and 25 slack digits in increasing powers of three.
The 27 rows per root check the square of the real sum, the slack equation and each digit in order.
The Lean emitter evaluates the generated rows on the circuit's witness.
The Python checker recomputes the tag, sponge output, decoder, spectral sums and all row residuals.

The four negative cases isolate a failed root, an out-of-range nonce, a single changed seed bit and a changed ternary digit.
Root, digit and row indices start at zero.
Nonce 256 passes the spectral rows and fails only the 8-bit recomposition row at index 8.
The forged digit remains ternary, so only the slack equation at row 190 fails.

## Rank-16 balanced radix-7 vectors

`params/v2_key28.json` records the 12 parameter words, whole-witness bounds for the radix-7
and ternary profiles, sizes and exact interactive error ([DR-048](../paper/decisions/DR-048-key28-radix7.md)).
The step calculation uses uniform
draws from the full box before the nonce acceptance test. A separate proof in
`Proofs/IVC/Scheme/Key28Extraction.lean` bounds the interactive error for uniform draws
from the accepted grid. `paper/checks/v2_security.py` checks both whole-witness bounds
against the supplied ceiling and certifies their lattice security with `paper/checks/msis_cost.py`
(151.31 bits ADPS16 quantum for radix-7, 172.25 bits for ternary). The 5,824 proof bytes exclude
the four nonce words carried separately by the circuit.

`lane_fs_key28/radix7_step.json` gives 23 signed digits per field element, least significant
first, and the degree-seven polynomial values.
Schema `pgl-vectors/lane_fs_key28/radix7_step/v2` includes an honest step with four ring elements,
16 commitment rows and an empty constraint list with the degree-seven CCS terms.
The step starts at the zero accumulator with zero witness and public state.
Append the four nonces to the 472 proof words and encode each word in eight little-endian bytes.
The full profile uses 728 proof words before the same four nonces.
After squeezing the seeds for σ, δ and αF, absorb the corresponding nonce into
the main sponge before continuing. The δ nonce precedes F. The c nonce affects only
the last draw. The checker perturbs each nonce and compares every seed on this step.
Each rejection replaces the indicated fields of the honest step.
Two cases isolate nonce range and Q15 eligibility, two change the rank or profile,
and two claim a value of +4 or −4 with matching constant terms but a failing fresh sum.

The top-level `theorems` array names the supporting Lean declarations for `formal/scripts/doc_names.py`.
The following sections use JSON integers for field residues except where noted.

* `prover_step` is fold 1 of a two-fold run with `log_m = 2` and `state_width = 4`.
  The 32-byte `seed` is lowercase hex.
  The `ccs` object contains `rows`, `cols`, state width `w`, four `matrices` of cells (`row`, `col`, `val`) and three `terms` (`coeff`, `mats`).
  Cell values and term coefficients are decimal strings.
  Use radix 7 and 23 digits per field column, with field columns from 1 through `head − 1` and the listed `spans` from `head` onward.
  Start at the zero accumulator and prove `initial_z`, then `z`, in the same run.
  Compare the first proof with `initial_proof_words` followed by `initial_nonces` and the second with `proof_words` followed by `nonces`, using the little-endian encoding above.
  The second fold records `acc`, `acc_witness`, `fresh_witness`, the `statement` (`pp`, `index`, `state`, `fresh`) and `expected_next_acc`.
  Both accumulators use `laneAccElems` order and each witness and commitment lists the 64 coefficients of each ring element in turn.
  `first_round` gives the nine pairs `[re, im]` of the first sum-check polynomial at 0 through 8.
  The proof carries its coefficients of degrees 0 and 2 through 8, as in `laneFsProof_msgs`.
  The checker evaluates every round of both proofs directly from the multilinear tables.
* `encode_lane_edge_cases` covers widths 1, 22 and 23.
  Each signed decimal string `input` reduces to `value` modulo `q`.
  `digits` gives the signed coefficients of `encodeLaneCBase` at `width`, least significant first.
  `low_digits` takes the same number of coefficients from the 23-digit encoding for comparison with the Rust digit loop.
  When the absolute centred value exceeds `(7^width − 1)/2`, `outside` is 1 and the narrow Lean encoding puts the excess in the first coefficient.
  Otherwise `outside` is 0 and the lists agree.
  At width 23 even the inputs just beyond the span limit reduce to field elements that fit.
* `lane_key_codec_cases` contains `version`, `protocol`, lowercase `hex` and the fields read by `LaneKey.decode` in `decoded`.
  Versions 1 and 3 use the full protocol and versions 2 and 4 use compact.
  The four envelopes share the parity step's public cells, terms and digest as codec inputs.
  Versions 1 and 2 default to an operator bound of 128 while versions 3 and 4 carry 27 in eight little-endian bytes.
* `lane_key_reject_cases` pairs each mutation name with its full payload in lowercase `hex`.
  `LaneKey.decode` rejects each payload under both protocols.
  The checker reconstructs the twelve mutations from the version 3 and 4 envelopes.

`lane_package_key28/fprime_key28.json` describes the five binary files in the
[`lane_package/` format](#lane_package-f-on-the-lane-cube-at-v1-dr-030). The last four of
the 3,701 inputs are the nonces for σ, δ, αF and c. Each is the first admissible byte for
its own transcript request. The golden assignment uses `chainApp` with field spans.
The checker replays the witness program and the four requests, checks every row, and
recomputes the public parameter digest for both the reference and mixed layouts.
The circuit occupies 94,420 rows and 97,918 columns. With the eight link rows, constant,
public columns and block, the assembly uses 94,582 rows and 98,077 columns on a
2^24 by 2^17 domain.

To regenerate and check these suites, run the following from `formal/`.

```sh
LEAN_NUM_THREADS=4 lake build --wfail ProtogaLatticeTests pgl-lane-fs-key28-vectors pgl-lane-package-key28-vectors ProtogaLattice.Implementation.Export.Parameters.V2Key28Vectors
lake env lean --run scripts/params_v2_vectors.lean
lake exe pgl-lane-fs-key28-vectors
lake exe pgl-lane-package-key28-vectors
python3 -B ../vectors/lane_package_key28_check.py --pack
python3 -B ../vectors/lane_fs_key28_check.py
python3 -B ../paper/checks/v2_security.py
python3 -B ../vectors/manifest.py
```

## `params/`: v1's numbers

`params/v1.json` holds the numbers of `Params.v1` that the decision records and
`paper/checks/v1_security.py` use, computed by the Lean definitions the targets pin
(`formal/ProtogaLattice/Implementation/Export/Parameters/Vectors.lean`, written by
`lake env lean --run scripts/params_vectors.lean`). Integers are decimal strings and rationals
`num/den` strings. The schema is `pgl-vectors/params/v1/v4` since DR-030's unit H6e, which put the
numbers of the step on the lane cube here, at `κ = 17` and `m = 2^21`, and DR-033's item 5 moved
them to `m = 2^19`.

| Key | Value |
|---|---|
| `words` | DR-007's parameter words `q, N, κ, m, n, d, k, ν, L, B, B_C, T` (`Params.words`, `V1Words`) |
| `msis` | `fold` and `chain`: the MSIS instances `kappa`, `m`, `N`, `q`, `beta` of the fold's extraction and of a run's (`V1MSIS`); every node of a run's extraction is within `chain` (`V1LaneFoldChain`) |
| `knowledge_errors` | AFK22's `Er(k; N)` of v1's step on the lane cube (`step`), and the size of its tree (`step_tree_size`) (`V1LaneKnowledgeErrors`) |
| `binding` | the binding route's `error` `ε_bind`, its `threshold` and the search's `cap` at 236 units (`V1LaneBindArithmetic`) |
| `sizes` | the step's proof in bytes (`proof_bytes`) and the accumulator in elements of `F_q` (`acc_elems`) (`V1LaneSizes`) |

At v1 the file holds 236 units over `E`, the lane front end's 233 and 3 for `λ⃗`, and 4 over `C` in
the knowledge error, `ε_bind = 236/q² + 23/5^64`, a proof of 5,952 bytes and an accumulator of
1,978 elements (Lean `V1LaneKnowledgeErrors`, `V1LaneBindArithmetic`, `V1LaneSizes`).
`paper/checks/v1_security.py` derives the step on the lane cube at `κ = 17` and `2^19` and asserts
that its numbers equal this file's.

## `golden/poseidon2/`: the golden circuit and setup (DR-009, DR-011 and DR-014)

The circuit and the setup of a run at v1's own parameters, on a real circuit, for the Rust
implementation to reproduce byte for byte (DR-009, items 4 to 6; DR-014, decision 9): the circuit,
DR-011's key and `pgl/pp`, which `lane_golden/poseidon2/`'s run folds by v1's step
([`lane_golden/poseidon2/`](#lane_goldenposeidon2-the-golden-run)). Each step is DR-008's Poseidon2 permutation, the hash a recursion
circuit checks, from an input state of 16 elements to its output state, and step `k`'s input state
is step `k − 1`'s output state. It has no feed-forward, so the run is a chain of permutations, not a
hash chain. Every file follows `lane_run/`'s conventions, with `schema`
`pgl-vectors/golden/poseidon2/<file>/v2`, `v1` for `circuit.json`.

### The parameters and the circuit

The sizes are v1's (`q`, `N = 64`, `κ = 17`, `b = 2`, `T = 128`, `L = 64`, DR-008's transcript),
with the circuit's own:

* The CCS has state width `w = 16` (DR-014, decision 2), so its public columns are `1` to `32`.
* The assignment `z` has `M = 256` columns. Column `0` is the constant `1`, columns `1` to `16`
  hold the input state, columns `17` to `32` the output state, and columns `33` to `182` the 150
  S-box outputs, in round order and lane order within a full round. The rest are `0`.
* The CCS has 256 rows, `s = 2` matrices and the terms `(1, [1])` and `(−1, [0, 0, 0, 0, 0, 0, 0])`, so row
  `r` reads `(M₁ z)_r − (M₀ z)_r^7`. Each S-box is one row of degree 7 (DR-019, DR-026).
  * Row `j < 150` is `z_{33+j} − L_j(z)^7`: matrix `0` holds `L_j`, S-box `j`'s input as a linear
    form, with the round constant on column `0`, and matrix `1` holds column `33 + j`.
  * Row `150 + i`, for `i < 16`, is `z_{17+i} − O_i(z)`: matrix `0` has no cell there, so its
    value is `0^7 = 0`, and matrix `1` holds the cell `1` at column `17 + i` and the negated
    coefficients of output `i`'s linear form `O_i`.
  * The other 90 rows are empty: 166 rows and 183 columns are in use.
* On the lane cube `m = 256` ring elements, each column a field value on 41 lanes in column order,
  on 164 of them (DR-033, item 4),
  and the 256 rows are padded to the `2^14` lanes, so `ℓ₁ = 8` and `ℓ = 14`, with `s = 2`
  matrices of degree `7`: every round sends `k = max(2b, 7 + 1) = 8` elements of `E`. The step's
  other sizes are in [`lane_golden/poseidon2/`](#lane_goldenposeidon2-the-golden-run)'s section.
* The parameter words `q, N, κ, m, n, d, k, ν, L, B, B_C, T` are `Params.words` of `Params.v1` with
  `m = 256` and `sν = 4` claim rows of the CCS: `q, 64, 17, 256, 4, 1, 1, 2, 64, 1, 2, 128`. They
  enter both tags and `pgl/pp`'s tag.
* The step absorbs `pgl/state`, its 32 public values, after `fresh/cm`, and the final check adds
  `P_l(ρ)`, the sum over `M_l`'s cells in public columns of `eq(bits(row), ρ) · v · x_col` at the
  whole point, the rows being the lanes, to each fresh value of a matrix. The claims of the fold
  and of the final check leave those cells out (DR-014, decision 3).

Lean proves, for every Poseidon2 instance with `α > 0` and a state of width `w`
(`tests/Exec/ExecGolden.lean`, `Poseidon2CCS`), that the circuit holds exactly when every S-box
column is the `α`-th power of its input form and every output column is its output form; and, for
`4 ∣ w`, that an assignment with `z_0 = 1` that satisfies it has output state (`outOf`, columns
`w + 1` to `2w`) equal to the permutation of its input state (`inOf`, columns `1` to `w`), and that
the honest assignment of any input state satisfies it, holds that state and outputs its
permutation. `Poseidon2CircuitV1` discharges the sizes for this circuit and proves its 150 S-boxes,
that its cells lie on its first 166 rows, and that the honest assignment has 183 columns.
`Poseidon2PositionRounds` proves that the circuit's degree `7` makes the position rounds send
`kh = 8` elements of `E` at `b = 2`.

### `golden/poseidon2/circuit.json`, 1 case

| Key | Value |
|---|---|
| `width`, `alpha`, `full_rounds`, `partial_rounds` | `16`, `7`, `8`, `22` |
| `inputs_from`, `outputs_from`, `sboxes_from`, `sboxes` | `1`, `17`, `33`, `150`: the columns' layout |
| `app` | the CCS at its own sizes, 256 rows and columns, as in `lane_fs/`'s `app`, with `w`, its state width, `16` (an application of state width `0` has no `w`) |
| `outputs` | the 16 output forms: output `k` is `∑ v z_c` over its pairs `[c, v]` |
| `ccs_words` | the length of the CCS's encoding in the public-parameter digest |
| `example_inputs`, `example_outputs` | the run's start `z0`, its first step's `inputs`, and its permutation |

Theorems: `satC_circuit_iff`, `circuit_sound`, `circuit_complete`, `traceRun_fst`,
`sboxCount_v1`, `row_lt_of_mem_circuit` and `length_honestList`.

### `golden/poseidon2/setup.json`, 7 cases

DR-011's setup, for the seed `00 01 … 1f`. Each case is one key element `(i, j)` with the shared
fields.

| Key | Value |
|---|---|
| `setup_id`, `seed`, `kappa`, `m` | `ProtogaLattice/v1/ajtai/shake128-reject64`, the seed in hex, `17`, `256` |
| `i`, `j`, `element` | the key element `A_{i,j}` |
| `pp_params`, `pp_layout`, `pp_tag`, `pp` | the digest's parameter words, the layout's words, its tag, and the digest |

Key element `(i, j)` is SHAKE128 of the setup id's ASCII bytes, the seed, `i` as 4 bytes and `j`
as 8 bytes, little-endian. Its first 672 output bytes, four blocks of SHAKE128's 168-byte rate,
are 84 little-endian 8-byte words, and coefficient `t` is the `t`-th word below `q`, or `0` when
fewer are. A word is rejected with probability `59/2^64`, and no sample element rejects one. The
64 coefficients need one word more than three blocks hold, so the fourth block is always read.
The digest is DR-008's sponge hash with
the domain `ProtogaLattice/v1/pp/poseidon2`. It absorbs `pp/setup` (the seed as 8 four-byte
little-endian words, then `κ` and `m`), `pp/ccs` and `pp/layout`, then squeezes `pp/digest` (4
elements of `F_q`). `pp/ccs` is `n`, `M`, `s`, the number of terms, each term's coefficient,
`|S_j|` and `S_j`, then each matrix's number of cells and each cell's row, column and value, then
the state width `w` when it is not `0` (DR-014, decision 5). `pp/layout` is the layout's words
(`spanWords`, DR-030's unit H7b2): the span layout's head, then `0` for each lane span and `1` for
each field span. The golden run's layout puts every column on 41 lanes in column order, the head
`256` and no span, so `pp_layout` is `[256]`.

`pp_params` are the parameter words above. Theorems: `coeff_keyElement`, `count_reject` and
`ppDigest_binds`.

### Inputs and trust

The emitter is `formal/ProtogaLattice/Implementation/Export/Vectors/GoldenVectors.lean`, run compiled with the lane golden
run by `formal/ProtogaLattice/Implementation/Export/Vectors/LaneGoldenVectorsMain.lean` (`lake exe pgl-lane-golden`). The start `z0` is 16 SplitMix64 words, seed 40, reduced modulo
`q`. `pgl/pp` and the key are the decider key's (`DeciderKey.pp`, `.key`). The emitter is not
proved. Every output is a value of `keyElement`, `ppDigest`, `Poseidon2.circuit` or
`Poseidon2.symRun`. It writes no file if a check of the run fails.

`vectors/golden_check.py` checks the files with second implementations: SHAKE128 from Python's
`hashlib` for the sample key elements, and Poseidon2 from `paper/checks/poseidon2_params.py` for the
outputs and the digest, at each step of the golden run in `lane_golden/poseidon2/run.json`, whose
application is the circuit with its rows padded and whose first input state must be the example's.
It checks the setup under the parameter words above. CI runs it after regenerating the files.

## `lane_fs/`, `lane_run/` and `lane_golden/poseidon2/`: v1's step on the lane cube (DR-027, DR-030)

DR-030 (`paper/decisions/DR-030-hybrid-encoding.md`, unit H3) keeps DR-027's step
(`paper/decisions/DR-027-stacked-claims.md`), its transcript, its proof's encoding and its fold,
and changes what a witness is. DR-027 keeps DR-015's sum-check and replaces the claims after it:
each instance sends the `s + 2` values of one shared family of readings, the verifier draws `λ⃗`,
and each instance sends one stacked claim, which DR-001's fold makes exact on 2 rows. A witness
has `m = 2^{ℓ₁}` ring elements, and its `64 m` coefficients are lanes. A layout gives each column
`c` of the CCS a width and one lane `[k, t]`, coefficient `t` of element `k`, for each digit, and
the column's value is `z_c = ∑_i 3^i cf(w_k)_t` over its digits `i`, with `z_0 = 1`. The CCS has
one row a lane, `2^{6+ℓ₁}` rows, so these files' applications have their rows padded with empty
ones. These files fix the step's transcript, proof bytes, verifier and output, and the final
check, for a Rust implementation, on [the step's conventions](#the-steps-conventions-dr-007-dr-008-and-dr-015)
with the changes below. DR-030's unit H6e deleted `stack_fs/`, `stack_run/` and
`stack_golden/poseidon2/`, the same step on DR-015's square layout.

### Conventions

The header fields are `schema` (`pgl-vectors/lane_fs/<file>/v1`, `pgl-vectors/lane_run/<file>/v1`
or `pgl-vectors/lane_golden/poseidon2/<file>/v1`), `q`, `N` (`64`), `nonresidue` (`2`), `hash`
(`Poseidon2`), in `lane_fs/` also `width` (`16`) and `rate` (`12`), `theorems` and `count`, then
`cases`, one object per line with keys in alphabetical order. DR-027 keeps the parameter words, so
`n = sν = 6` fixes `s = 3` on `lane_fs/`'s and `lane_run/`'s applications. Their sizes are
`ℓ₀ = 6`, `ℓ₁`, `ℓz`, `κ = 2`, `b = 2`, `L = 64`, and, from `s`, `J = s + 2 = 5` readings,
`ℓ₂ = ⌈log₂ J⌉ = 3` and `t = ⌈log₂ ν⌉ = 1`. At v1, `s = 4`, so `J = 6`, with `κ = 17` and
`ℓ₁ = 21`.

What changes from the conventions' square layout:

* The sum-check runs on `{0,1}^{6+ℓ₁}`, the 6 coefficient variables first, and every round sends
  `k = max(2b, deg + 1)` elements of `E`, the coefficient rounds' `kl` and the position rounds'
  `kh` both `k`.
* The statement's public state `x` is not read from the witness. The decoding with the public
  columns set to `x` must satisfy the CCS.
* The claims at a point `r' ∈ E^{6+ℓ₁}`: the witness claim, claim `0`, is
  `∑_j coord_a(eq(bits₁(j), r'_hi)) w_j`, at `r'`'s last `ℓ₁` coordinates. Matrix claim `l + 1`
  is `∑_y coord_a(eq(bits(y), r')) ρ_l(u, w, y)` over the lane cube's rows `y`, with
  `ρ_l(u, w, y) = M_l^priv(y, 0) u + ∑_{c ≠ 0} M_l^priv(y, c) v_c` and the column value
  `v_c = ∑_i 3^i X^{−t_i} w_{k_i} = ∑_i 3^i tw(e_{t_i}) w_{k_i}` over its digits' lanes
  `(k_i, t_i)`, `tw` DR-003's twist of `X^64 + 1`, whose constant term is `z_c`.
* The carried point is the whole `r ∈ E^{6+ℓ₁}`, and `P_l` is read at the whole point.

The accumulator is `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`, the keys `cm`, `r`, `lam`, `mu0`, `K`, `Y`,
`beta`, `e`, `u`: `cm`, `κ` ring elements; the carried point `r ∈ E^{6+ℓ₁}`; the generators
`λ⃗ ∈ E^{ℓ₂}`, `μ_0 ∈ E`, the witness claim's weight, and `K`, `s` vectors of 64 elements of `E`,
the matrix claims'; the claim `Ŷ`, 2 ring elements, its coordinates in `E`'s basis `1, u`; `β`,
`t = 1` ring element; `e` and `u`. The starting accumulator is all zero.

The multipliers. Reading `k < J` has vectors `C_{k,l} ∈ E^N` on claim `l ≤ s`: `C_{0,0} = ê(r_lo)`,
with `r_lo` the carried point's first 6 coordinates; `C_{k,k} = e_0`, the constant term's reading,
for `k = 1, …, s`; `C_{s+1,0} = μ_0 ê(r_lo)` and `C_{s+1,l} = K_{l−1}` for `l ≥ 1`; the others are
`0`. `ê(x)_t = eq(bits(t), x)`. The multipliers are `G_l = ∑_k eq(λ⃗, bits₃(k)) C_{k,l}`, with
`bits₃(k)` the 3 bits of `k`, little-endian. A vector `C ∈ E^N` acts on `R_q ⊗ E` as
`g_0 + g_1 u` with `g_c = tw(coord_c ∘ C)`, the conventions' twist, so
`G_C · (y_0 + y_1 u) = (g_0 y_0 + 2 g_1 y_1) + (g_0 y_1 + g_1 y_0) u` and the constant term of
`G_C · y` is `∑_t C_t (y_{0,t} + y_{1,t} u)`. The reading `k` of claims `X` is
`v_k = ∑_l ∑_t C_{k,l,t} (X_{2l,t} + X_{2l+1,t} u)`, and the stacked claim is `Ŷ = ∑_l G_l · X_l`.

The relation. With a witness `w` and bound `B`, an accumulator holds when `A w = cm`, every
centred coefficient of `w` is at most `B`, and `∑_a pow_a(β) row_a = e`, where
`row_a = coord_a(∑_l G_l · X_l(u, w)) − Ŷ_a`, the claims `X_l(u, w)` are the lane cube's claims at
the carried point `r`, `G` is the accumulator's and `pow_a(β)` is `1` for `a = 0` and `β_0` for
`a = 1`. As one linear equation `∑_i ω_i X_i = c_0`:
`ω_{2l} = g_{l,0} + β_0 g_{l,1}`, `ω_{2l+1} = 2 g_{l,1} + β_0 g_{l,0}` and
`c_0 = e + Ŷ_0 + β_0 Ŷ_1`, with `g_{l,c}` the coordinates of `G_l`'s action.

The digest. `acc/digest` is DR-008's sponge hash, under the accumulator's tag, of `cm`, `r`, `λ⃗`,
`μ_0`, `K` (vector by vector), `Ŷ`, `β`, `e` and `u` in that order, a ring element as its 64
coefficients and an element of `E` as its two coordinates, the constant first:
`(κ + 2 + t + 2) · 64 + 2(6 + ℓ₁) + 2(ℓ₂ + 1) + 2 · 64 · s` elements, 1,978 at v1 (computed). It
squeezes 4 elements. The accumulator's tag has the domain `ProtogaLattice/v1/acc/poseidon2`, the
parameter words and the pattern: absorb `acc/instance` of that many elements, then request
`acc/digest`, 4 elements of `F_q` (kind `3`).

The step. After the conventions' statement absorbs (`pgl/pp`, `pgl/index`, `acc/digest`,
`fresh/cm`, and `pgl/state` when `w > 0`), `α`, `β_lo`, `γ` and the rounds, the duplex runs:

| Operation | Label | Content |
|---|---|---|
| absorb | `sum/values` | `v_1`, then `v_0`: `2J` elements of `E` |
| request | `sum/lambda` | `λ⃗`, `ℓ₂` elements of `E` |
| absorb | `sum/claims` | `Ŷ_1`, then `Ŷ_0`: 4 ring elements |
| request | `fold/sigma` | `σ`, 1 challenge of `C` |
| request | `fold/delta` | `δ`, 1 challenge of `C` |
| absorb | `fold/F` | `F_1`, `t = 1` ring element |
| request | `fold/alpha` | `α_F`, 1 challenge of `C` |
| request | `fold/c` | `c`, 1 challenge of `C` |

The pattern has 65 operations at v1, with `w = 0` (computed: 4 absorbs, 3 requests, 25 rounds of
2 operations, then these 8). The proof is the absorbed payloads after the statement: the rounds,
`v_1`, `v_0` (`16 J` bytes each), `Ŷ_1`, `Ŷ_0` and `F` (512 bytes per ring element),
`16 (6 + ℓ₁) k + 32 J + 5 · 512` bytes: 5,952 at v1 (computed), and here 3,168 on `bits`, 3,232
on `cube` and `state` and 3,392 on `deg5` (read).

The verifier gives the conventions' first applicable reason (`index_at_cap`, `length`,
`non_canonical`, `final_check`), or accepts. `final_check` is three checks, all of which must hold:

1. the final check on the values: the running claim, from `c_0 = γ² v_acc` with
   `v_acc = ct(ê(β_lo) · c_0)` and the input accumulator's `c_0`, through the recovered round
   polynomials, ends at
   `V = eq(α, ρ) · (NC(v_{1,0}) + γ · ∑_j c_j ∏_{l ∈ S_j} (v_{1,l+1} + P_l(ρ))) + γ² v_{0,s+1}`,
   with the conventions' `NC` and DR-014's public term at the whole point `ρ`, the rows being the
   lanes, matrix `l` reading value `l + 1`;
2. the fresh claim's check of `λ⃗`: `ct(Ŷ_1) = ∑_k eq(λ⃗, bits₃(k)) v_{1,k}`, with
   `ct(Ŷ) = ct(Ŷ_0) + ct(Ŷ_1) u`;
3. the accumulator's: `ct(Ŷ_0) = ∑_k eq(λ⃗, bits₃(k)) v_{0,k}`.

Apart from the transcript and the output, the verifier reads `Ŷ` only through its constant terms,
`F` not at all, and the values `v_{0,0}, …, v_{0,s}` and `v_{1,s+1}` only in checks 2 and 3. The
honest prover sends the readings of the exact claims of `(1, w_1)` and `(u, w_0)` at `ρ`, with `C`
at the output's generators, their stacks under the output's `G`, and `F = 0`.

The output. `(cm + c · fresh, ρ, λ⃗, μ_0', K', Ŷ_0 + c · Ŷ_1, σ + α_F δ, α_F F_1, u + c)` at fold
index `index + 1`: DR-001's fold at `d = 1` and `t = 1` on `(cm, Ŷ_0, σ, 0, u)` and
`(fresh, Ŷ_1)`, with the carried point `ρ` whole, `λ⃗`, and the input equation's weights at
`(β_lo, ρ)`: `μ_0' = ∑_a K̃(ω_a)(ρ_lo) · ẽ_a(r_hi; ρ_hi)` and
`K'_{l,t} = ∑_a ẽ_a(r; ρ) · ct(ê(β_lo) · ω_{2(l+1)+a} · X^t)`, where `K̃(ω)` is the conventions'
and `ẽ_a` is at the input's carried point, its last `ℓ₁` coordinates for `μ_0'` and the whole of
it for `K'`. These are the readings' generators, so the output's `G` is the one the claims were
stacked with.

| Key | Value |
|---|---|
| `ell0`, `ell1`, `ellz`, `s`, `deg`, `m`, `b`, `k`, `reads`, `ell2`, `t`, `kappa`, `L` | the sizes: `ℓ₀ = 6`, `ℓ₁`, `ℓz`, `s`, the application's degree, `m = 2^{ℓ₁}`, `b = 2`, the rounds' message length, `J`, `ℓ₂`, `t = 1`, `κ`, `L = 64` |
| `params` | the parameter words, decimal strings |
| `app`, `app_name` | the application, as in the conventions (`rows`, `cols`, `matrices`, `terms` and `w` when it is not `0`), its rows the lane cube's, and its name |
| `layout` | for each column, its digits' lanes `[k, t]` |
| `step_tag`, `acc_tag` | the step's tag and the accumulator's |
| `acc_digest` | the input accumulator's digest, 4 elements |
| `statement` | `pp` (4 elements), `index`, `acc` (`cm`, `r`, `lam`, `mu0`, `K`, `Y`, `beta`, `e`, `u`), `fresh`, and `state`, the `2w` public values, when `w > 0` |
| `proof`, `proof_len` | the proof's bytes and their number |
| `z`, `w`, `acc_w` | the solution, the fresh witness and the input accumulator's witness, in `step.json` only |
| `challenges` | `alpha`, `beta_lo`, `gamma`, `r` (the `ρ_i`) and `lam` in `E`, and `sigma`, `delta`, `alpha_fold` and `c` in `C`, in `step.json` only |
| `accept` | the verifier's decision |
| `output`, `output_index` | the output accumulator, in generator form, and `index + 1`, in `step.json` only |

The applications are `bits` and `deg5` (`boolCCS 7` and `quintCCS 7`, 127 bits each on its own
lane of 2 elements) and `cube` and `state` (`cubeCCS` and `stateCCS`, each field value in 41 lanes
in column order, on 2 elements of 4, the second across both).

### `lane_fs/tags.json`, 8 cases

Each case is a tag: `label`, `domain`, `params`, `pattern` (the pattern's operations: `kind`,
`label`, `count`, and for a request `sample`), `input` (the bytes hashed, in hex) and `tag`.
`v1_lane_step` and `v1_lane_acc` are the step's and the digest's tags at v1 (`ℓ₀ = 6`, `ℓ₁ = 21`,
rounds of 8 elements of `E`, `s = 4`, `ℓ₂ = 3`, `t = 1`, `κ = 17`, `w = 0`), with
`Params.v1.words`. `vectors_bits`, `vectors_cube`, `vectors_state` and `vectors_deg5` are the
step's tags at the sizes of `step.json`'s applications, and `vectors_acc_bits` and
`vectors_acc_cube` the digest's on `bits` and `cube`. Theorems: `frames_injective`,
`laneHash_oracle` and `v1_words`.

### `lane_fs/transcript.json`, 4 cases

The key `type` says what a case checks: `duplex` (`tag`, `ops`, `outputs`), a run of operations,
an absorb with its `elements` and a request with its `sample` and `count`, and each request's
elements; or `hash` (`tag`, `input`, `n`, `output`), the sponge as a hash that absorbs `input` and
squeezes `n`. Each case has `step`, the `step.json` case it is from. `step_cube_folded` and
`step_state` are the whole transcripts of `cube_folded` and `state` under the step's tag.
`digest_cube_folded` and `digest_zero_bits` are the digests of `cube_folded`'s input accumulator
and of the starting accumulator on `bits`. Theorems: `laneHash_oracle`, `laneChallenges_order`,
`laneChallenges_eq_laneChallengesS`, `toRq_sampleChallenge_mem` and `sampleE_wordBytes`.

### `lane_fs/step.json`, 10 cases

Honest steps on the four applications, and two changed proofs. Every case has `accept` true.

| `label` | Step |
|---|---|
| `bits`, `cube`, `state`, `deg5` | from the starting accumulator at fold index `0` |
| `bits_index_63` | `bits`' inputs at fold index `63`, the last fold DR-002's cap allows |
| `cube_folded`, `state_folded`, `deg5_folded` | at fold index `1`, from the output of an honest step on the same application, so that the input accumulator has a carried point, generators, a claim, `β` and `u` from a fold; `acc_w` is that step's `w_0 + c w_1` |
| `F_changed` | `cube_folded`'s proof with the first byte of `F` plus one |
| `Y_coefficient_changed` | `cube_folded`'s proof with a non-constant coefficient of `Ŷ_1` changed |

`F_changed` and `Y_coefficient_changed` are accepted with another output than `cube_folded`'s,
since the verifier reads neither `F` nor a non-constant coefficient of `Ŷ`; their outputs fail the
equation at `acc_w + c w`, which the next step or the final check rejects. Theorems:
`laneFsVerify_eq_some_iff`, `toLaneAcc_laneOut`, `laneFsVerify_fsProve`, `laneFsVerify_honest`,
`laneFsProof_spec`, `toLaneC_laneHonestClaimsC`, `decodeStackProof_eq_some_iff`, `laneHolds_iff`,
`laneFinalVC_eq`, `readCfC_eq`, `stackClaimC_eq`, `laneCfOf_wtC`, `toSpec_laneHonestC`,
`decodeLaneC_encodeLaneC` and `infNorm_encodeLaneC_le`.

### `lane_fs/step_reject.json`, 23 cases

Changes to an honest step at fold index `1` whose input was folded: twenty-one on `cube` and,
first in the file, two on `state`. Every case has `accept` false, `reason`, and `only_check`, which
says whether the reason's check is the only one that fails, so that a verifier without it accepts
the case: with the cap lifted, on the proof's first `proof_len` bytes, on its words reduced modulo
`q`, or, for the final check, always. When the proof decodes a case also has `final_check`,
`final_check_without_e` (with `e` taken as `0` in `c_0`), `claim_check_fresh` and
`claim_check_acc`, the three checks above; on `state` also `final_check_without_public`.

| `label` | Change | Checks that fail (read) |
|---|---|---|
| `state_changed` | on `state`: the honest proof for an output state `f(x) + 1` | all three |
| `public_in_claims` | on `state`: values and claims of the whole `M_l`, public cells included | the final check, which passes without `P_l(ρ)` |
| `lo_round_byte`, `hi_round_byte` | a byte of a coefficient round or of a position round plus one | all three |
| `fresh_value_byte` | the first byte of `v_{1,0}` plus one | all three |
| `acc_value_unread` | the first byte of `v_{0,0}` plus one, which check 1 does not read | both checks of `λ⃗` |
| `acc_value_read` | the first byte of `v_{0,s+1}` plus one | all three |
| `fresh_value_consistent` | `v_{1,0} + 1`, with `ct(Ŷ_1)` moved to match at the `λ⃗` that follows and the claims otherwise honest | the final check alone |
| `fresh_claim_constant`, `fresh_claim_u_constant` | the constant coefficient of `Ŷ_1`'s first or second coordinate plus one | the fresh claim's check alone |
| `acc_claim_constant` | the constant coefficient of `Ŷ_0`'s first coordinate plus one | the accumulator's check alone |
| `extra_byte`, `missing_byte` | a zero byte appended, the last byte removed | `length` |
| `lo_word_q`, `hi_word_q`, `values_word_q`, `claims_word_q`, `F_word_q` | a word of the coefficient rounds, the position rounds, the values, the claims or `F` made `q` or more | `non_canonical` |
| `index_64` | the honest proof for a statement at fold index `64` | `index_at_cap` |
| `acc_u_changed`, `acc_mu0_changed`, `acc_K_changed` | the honest proof for a statement whose accumulator has `u`, `μ_0` or `K` changed | all three |
| `e_nonzero` | the honest prover on the output of a step that sent `F ≠ 0` | the final check, which passes without `e` |

Every reason is the only failing check in some case. Theorems: `laneFsVerify_eq_some_iff`,
`laneFsVerify_eq_none_of_length`, `laneFsCheck_eq_error_iff`, `decodeStackProof_eq_some_iff`,
`laneHolds_iff` and `lane_step_tree_extract`.

### `lane_run/`: honest runs and the final check

DR-002 (`paper/decisions/DR-002-v1-scope.md`) runs at most `L = 64` folds per accumulator, from
the starting accumulator, and then checks the last accumulator against its witness. `lane_run/`
fixes both ends: honest runs, each step a case of `lane_fs/`'s kind whose input accumulator is the
previous step's output, and the final check of the last accumulator at its carried point, with
accumulators it must reject. The run on `state` adds DR-014's public state
(`paper/decisions/DR-014-public-state-linked-runs.md`, decision 6). The final check of an
accumulator with witness `w` and bound `B` accepts iff all three hold:

1. the opening: `A w = cm`, with `A` the run's key (`κ` rows of `m` ring elements);
2. the equation: `∑_a pow_a(β) row_a = e` over the two stacked rows at the carried point;
3. the norm: every coefficient of every `w_j`, centred, has absolute value at most `B`.

The starting accumulator is all zero, with witness `0`; it passes the final check at bound `0`. A
step updates the accumulator as the verifier outputs it, and the witness to `w + c · w′` for the
fresh witness `w′` and the step's `c`. On an application of state width `w > 0`, a run starts
from a state `z0 ∈ F_q^w`, and step `k`, from `0`, proves the application at the public state
`(s_k, s_{k+1})`, with `s_0 = z0`.

`lane_run/run.json` has 3 runs, each from the starting accumulator at fold index `0` with its key
and `pgl/pp` from SplitMix64: `bits_three_steps`, `state_three_steps`, on a state of width `1`,
and `cube_two_steps`. Every case has `accept` true. A case has the sizes, `params`, `app`,
`app_name` and `layout` as in `lane_fs/`, `key` and `pp`, `steps`, `final_acc` and `final_w`, the
last state, and `bound`, `128 k` after `k` steps (`laneHonestRun_decide`, each step adding at most
`T (b − 1) = 128`), and `accept`. Theorems: `laneHonestRun_decide`, `laneHonestStep_complete`,
`freshRelLane_of_honest`, `laneDecide_iff`, `toRq_laneRowsC`, `laneFsVerify_eq_some_iff`,
`toLaneAcc_laneOut_honest`, `lane_step_complete` and `v1_words`. A step has `index`, `acc`, `acc_digest`, `fresh_cm`, `proof`,
`proof_len` and `challenges` as in `lane_fs/`, the solution `fresh_z` and its encoding `fresh_w`,
the proof's `fresh_values` (`v_1`), `acc_values` (`v_0`), `fresh_claim` (`Ŷ_1`), `acc_claim`
(`Ŷ_0`) and `F` decoded, the next state `next_acc`, `next_w` and `next_index`, and on a state
`inputs` and `outputs`. Step `k`'s `inputs` are step `k − 1`'s `outputs`, its `outputs` are
`f(inputs)` with `f(x) = x^4 + x^3 + x`, and its `fresh_z` is the honest assignment
`(1, x, f(x), x^2)` of its input state `x`.

`lane_run/decide_reject.json` has 11 cases, the last state of `bits_three_steps` (named by `run`)
with one change. Each case gives the sizes, `app`, `layout`, `key`, `acc`, `w` and `bound`, has
`accept` false, and records each clause of the final check, `opening`, `equation` and `norm`.
Every clause is the only one that fails in some case.

| `label` | Change | Clauses that fail (read) |
|---|---|---|
| `w_coefficient` | a coefficient of `w` plus one | the opening and the equation |
| `e_changed`, `u_changed` | `e + 1`, `u + 1` | the equation |
| `r_changed` | the carried point changed | the equation |
| `Y_changed`, `Y_u_changed` | `Ŷ_0` or `Ŷ_1` changed | the equation |
| `lam_changed`, `mu0_changed`, `K_changed` | `λ⃗`, `μ_0` or `K` changed | the equation |
| `cm_changed` | `cm_0 + 1` | the opening |
| `bound_below_norm` | the bound one below the witness's norm | the norm |

The generators enter the equation only through `G`. Theorems: `laneDecide_iff` and
`laneInitAcc_valid`.

### `lane_golden/poseidon2/`: the golden run

`lane_golden/poseidon2/run.json` has one run, `poseidon2_three_steps`: three Poseidon2 steps on
`golden/poseidon2/`'s circuit, its 256 rows padded to the `2^14` lanes of 256 ring elements, each
of its 255 field values in 41 lanes in column order on 164 of them, so `m = 256` and 14 rounds of 8 elements of
`E`, with the golden decider key's seed and `pgl/pp`, from the circuit's example `z0`. Its proofs
have `14 · 8 · 16 + 2 · 4 · 16 + 2 · 2 · 512 + 512 = 4480` bytes. A case has `lane_run/`'s keys,
with `seed` in place of `key`. `decide_reject.json` has `lane_run/`'s 11 changes on its last state.

### Inputs and trust

The emitters are `formal/ProtogaLattice/Implementation/Export/Vectors/LaneFsVectors.lean`, `LaneRunVectors.lean` and
`LaneGoldenVectors.lean`, run compiled (`lake exe pgl-lane-fs-vectors`, `pgl-lane-run-vectors`,
`pgl-lane-golden`). They are not proved. Every output is a value of the step's executable
functions (`Duplex.tag`, `Duplex.step`, `Duplex.hash`, the lane prover, `laneChallenges`,
`laneFsCheck`, `laneDecide`), which the files' theorems tie to DR-030's specification. Before they
write, they check that each duplex case agrees with `Duplex.oracle` and gives the step's
challenges; that every assignment satisfies its application, with the output state its step gives;
that every fresh witness decodes to its assignment and has coefficients in `{−1, 0, 1}`; that every
case of `step.json` is accepted and every case of `step_reject.json` rejected for the reason it
was built for, passing and failing the checks it was built to; that every run's steps are accepted
and its final check accepts; and that the final check rejects every case of `decide_reject.json` on
the clauses the change was built to fail. They write no file if a check fails. Two runs write the
same bytes. `pgl-lane-fs-vectors` took 82 seconds, `pgl-lane-run-vectors` 24 seconds and
`pgl-lane-golden` 738 seconds, at a peak resident set of 72 MB for the first two (measured
2026-11-22, one run each).

`vectors/lane_fs_check.py`, `vectors/lane_run_check.py` and `vectors/lane_golden_check.py` check
the three families with a second implementation, written from DR-030 and this file (unit H5). They
import `common_check.py`. `lane_fs_check.py` holds the model that the other two import. It reads
the layout into lanes, checks that it is the one above, and checks that each fresh witness is its
encoding of the assignment. It computes the claims on the lane cube from each column's ring value
`∑_i 3^i tw(e_{t_i}) w_{k_i}`. It rebuilds every tag, transcript, challenge and digest. It rebuilds
the readings with `e_0` on the matrix claims, the multipliers and their action through the twist,
the accumulator's equation, the three checks, and the output with `μ_0'` and `K'`. It reads `K'_t`
as `tw(tw(ê_b(β_lo)) ω)_t` in each coordinate `b` (`kCoeffLC_eq_twRead`). On every accepted step it
checks the values, the claims and `F` against the honest prover's. On every run and rejection it
recomputes the final check. It also checks the sizes at v1, `2^19` and `κ = 17`, which are 25
rounds of 8 elements of `E`, a proof of 5,952 bytes and an accumulator of 1,978 field elements.
The three took 8, 7 and 13 seconds (measured 2026-11-22, one run each).

Each takes `--mutate NAME`, which plants one mistake in the model, and `--self-test`, which runs
all four and passes only when every one makes the check fail. `theta` reads the matrix claims
through `(3^t)_t` in place of `e_0`. `lane` puts every digit on the next lane. `twist` makes the
twist the identity in the lane readings, in the multipliers' action and in `K'`. `deg4` reads the
coefficient rounds as messages of `2b = 4` elements. Every run in `lane_run/` has degree 2, so its
rounds already have `2b = 4` elements, and there only the sizes at `2^19` catch `deg4`. The three
self-tests took 12, 9 and 28 seconds (measured 2026-11-22, one run each). CI runs the three
checkers on the committed files.

## `circuit/`: DR-018's gadgets

The files fix the recursion circuit's gadgets row for row (DR-018,
`paper/decisions/DR-018-recursive-verifier.md`, Phase 3). A gadget is a program of rows
`a · b + s^7 = c` (DR-032, `paper/decisions/DR-032-superneo-gate.md`, SuperNeo's gate) over linear forms in the columns
of one assignment. Each case puts its inputs in columns `1, 2, …`,
with column `0` holding `1`, and runs one gadget from the next free column. A Rust synthesis that
reproduces these files writes the same rows, and its prover the same assignment. DR-030's unit H6e
deleted `check.json` and `fold.json`, the stacked step's check and fold on the square layout.

### Conventions

The header fields are `schema` (`pgl-vectors/circuit/<file>/v2`), `q`, `N` (`64`), `nonresidue` (`2`), `theorems`
and `count`, then `cases`, one object per line with keys in alphabetical order.

* A field element is a decimal string, its canonical residue in `[0, q)`. Elements of `E` and ring
  elements take one column per coordinate, the constant coordinate first, as in `lane_fs/`.
* A form is `[c, [[i, a_i], …]]`, the value `c + Σ a_i z_i`. It is one row of one of the CCS's four
  matrices, with at most one entry per column and no zero entry.
* A row is `[a, b, c, s]`, four forms. It holds on `z` when `a(z) · b(z) + s(z)^7 = c(z)`
  mod `q`. Every gadget but the permutation's S-box leaves `s` at the zero form.

A case has these fields:

| Field | Value |
|---|---|
| `name` | the gadget and its inputs, unique in the file |
| `start` | the first column after the inputs |
| `rows` | the gadget's rows |
| `z` | the assignment after the honest prover fills the gadget's columns |
| `out` | the gadget's outputs, as forms |
| `expect` | the outputs' values, from Lean's executable functions |
| `holds` | whether every row holds on `z` |
| `failing` | the rows that fail on `z`, by index |

### `circuit/field.json`, 9 cases

| Case | Gadget | Rows | Columns |
|---|---|---|---|
| `bit` | a bit, on `1` | 1 | 0 |
| `is_zero_0`, `is_zero_1` | the zero test, on `0` and on a uniform element | 2 | 2 |
| `select` | `y + b (x − y)`, with `b = 1` | 1 | 1 |
| `canonical` | the canonical 64-bit decomposition of a uniform element | 67 | 66 |
| `draw` | the challenge of `C` from five uniform elements (DR-023), each coefficient in a column of its own | 850 | 838 |
| `cond_eq_off`, `cond_eq_on`, `cond_eq_fail` | `b (x − y) = 0`, with `b = 0, x ≠ y`, then `b = 1, x = y`, then `b = 1, x ≠ y` | 1 | 0 |

`cond_eq_fail`'s one row fails.

The canonical test. It writes the 64 bits `b_i` of `x` in columns `n` to `n + 63`, a product `p` in
`n + 64` and a hint in `n + 65`. 64 rows ask for bits and one recomposes `x = ∑_i 2^i b_i`. Since
`q = 64 (2^58 − 1) + 5`, a 64-bit number is at least `q` exactly when its top 58 bits are all ones
and its low six bits spell at least `5`. Two rows reject that: `(b₀ + b₁) · b₂ = p` and
`hint · d = b₃ + b₄ + b₅ + p`, with `d` the top 58 bits minus `2^58 − 1`. When `d = 0` the
second row forces `b₃ = b₄ = b₅ = 0` and `b₂ (b₀ + b₁) = 0`, so the low six bits spell at most
`4`. When `d ≠ 0` the honest hint is `(b₃ + b₄ + b₅ + p)/d`.

The sampler. `draw` runs the canonical test on each of the five elements, 335 rows over 330
columns, then SuperNeo's wide reduction on their 320 bits, 515 rows over 508 columns. Each
coefficient `c_h = D_h − 2` has a column, `w_h = c_h³ − c_h` another and `s_h = c_h²` a third,
and the rows `c · c = s`, `c · (s − 1) = w` and `w · (s − 4) = 0` hold exactly when
`c ∈ [−2, 2]`. The quotient `⌊n / 5^64⌋` is 109 base-3 digits `t`, each with `u = t (t − 1)` and
the rows `t · (t − 1) = u` and `u · (t − 2) = 0`, since `5^64 · 3^109 > q^5`. For each of
SuperNeo's seven moduli near `2^50`, one row checks `n = 5^64 ⌊n / 5^64⌋ + ∑_h 5^h D_h` modulo
it, with seven base-3 digits of its check quotient, each with its `u` and two rows. The moduli's
product exceeds both sides, so the rows give the integer identity.

### `circuit/ext.json`, 3 cases

`e_mul` is a product in `E` (3 rows, one for each of Karatsuba's 3 products).
`sponge_hash` absorbs 1000, 1001 and 1002 under the tag `(11, 12)` and squeezes 2, through one
permutation (150 rows, one per S-box `x^7`). `horner` evaluates a polynomial of 5 coefficients in `E` at a point (12
rows).

### `circuit/sumcheck.json`, 3 cases

`round_chain` runs 2 rounds of 4-element messages from a claim (24 rows), `eq` is `eq(α, β)` over 3
coordinates (15 rows), and `eq_table` is the table of `eq(t, ·)` over 6 coordinates (189 rows).

### `circuit/ring.json`, 1 case

`ring_mul` is a product of two uniform ring elements by evaluation at 127 points, one row at
each (127 rows).

### Inputs and trust

The emitter is `formal/ProtogaLattice/Implementation/Export/Circuits/CircuitVectors.lean`, run compiled by
`formal/ProtogaLattice/Implementation/Export/Circuits/CircuitVectorsMain.lean` (`lake exe pgl-circuit-vectors`), in about
54 seconds at a peak resident set of 2.5 GB (measured 2026-11-18). Uniform inputs come from the
SplitMix64 generator above, seeds 1 to 8.

The emitter is not proved. Its assignment comes from `fillArr`, which writes each witness batch of
a gadget into an array in turn, and is not proved equal to the circuit's own `fill`. The field
gadgets' expected values are computed from the input's value. The others are values of `Fq2.mul`,
`Duplex.hash`, `UPoly.eval`, `roundClaim`, `eqVal`, `eqVec` and `RqC`'s product. Before it writes, it checks the following, and it writes no file if a
check fails:
* every row holds on the assignment, except in a case built to fail, where exactly the rows of its
  change fail;
* every output's value is its expected value.

`vectors/circuit_check.py` checks the files with a second implementation. It checks every row on
`z` against `holds` and `failing`, and every output against `expect`. On `canonical`'s rows it
checks the test at `q`'s boundary: the honest decomposition of every `x < 59` and every
`x ≥ q − 64` holds, and the bits of `x + q`, below `2^64` for `x < 59`, fail a row whatever the
hint. It recomputes the expected
values from the inputs in `z` with `common_check.py`'s arithmetic in `E` and `R_q` and
`paper/checks/poseidon2_params.py`'s duplex. CI runs it after regenerating the files.

## `lane_package/`: `F'` on the lane cube at v1 (DR-030)

v1 is DR-027's stacked light step on DR-030's lane cube in one slot (unit H4), at most 64 folds
per accumulator and so at most 64 steps per run, so it has one step circuit, `F'` on the lane
cube (`Implementation.FPrime.CCS`), at `κ = 17` on `2^19` ring elements of 64 coefficients and the
state width `4`. These files fix it with no application. An application is a block of rows
`a · b + s^7 = c` in `StepBuilder`'s layout on a state of 4: Rust appends its rows after
`F'`'s, puts its local columns `1` to `8` on `F'`'s input columns of `z_i` and `z_{i+1}`, and its
own columns after `F'`'s (`assemble`). Rust loads these files to prove `F'` without building it, so
nothing about `F'`'s rows or its prover is reimplemented outside Lean, and its IVC runs on them
alone. The reference application, a Poseidon2 hash chain (`z_{i+1}` is the first 4 elements of
Poseidon2 on `z_i` followed by 12 zeros), and its assembly at the golden base step are the vectors
Rust's assembler must reproduce.

| File | Content |
|---|---|
| `fprime_v1.json` | `F'`'s sizes, input layout with the accumulator's and the proof's parts, interface (the CCS columns of `z_i` and `z_{i+1}`, and the block's first column and row), word counts, the span layout of the reference block (`lanes`: its rule, `digits`, `head`, `spans` as runs, the `elements` it takes and its `words` in `pp`), the reference block's rule and sizes, the golden base step: its assembly's word count and sizes, the decider key's `seed`, its `pp` and the `key` (`pp`'s 4 elements), `z0`, `z1`, `u0` (`u_⊥`'s digest), the public states `h_in` and `x`; a mixed layout of the reference block (`mixed`: as `lanes`, with each own column's element, first coefficient and width, `own_columns`, and its `pp`), and the theorems the package rests on |
| `ccs.bin.xz` | `ccsWords` of `F'`'s CCS with no application: the link rows and its rows |
| `witness.bin.xz` | the prover's batches in order, each an expression per column or Poseidon2's trace |
| `app.bin.xz` | `ccsWords` of the reference block's CCS, square at 256 with state width `4` |
| `assignment.bin.xz` | the golden base step's assembled assignment: `F'`'s columns, then the block's own |
| `region.bin.xz` | the reference block's cells in Lean's golden assembly, in each matrix from the block's first row on |

The binary files are 8-byte little-endian words, compressed with xz.
`vectors/lane_package_check.py`'s docstring gives each encoding word by word. Read from
`fprime_v1.json`:

* The CCS has `2^25` rows, the lane cube's, and `2^17` columns. It is not square.
* `ring_elements` is `2^19` and `kappa` is 17. `lanes` states the layout, DR-033's span layout
  (`spanLayoutC`, DR-030's unit H7b2, DR-033's item 4), the lanes in column order, lane `l`
  coefficient `l mod 64` of ring element `l / 64`. Column `c` in `1..head`, `head = 97,635` the
  block's first column, lies on lanes `41 (c - 1)` to `41 c - 1`, its 41 balanced ternary digits.
  Own column `j` of the block takes span `j` on the next lanes, 41 for a field span and one for a
  lane span (`spanPlace`). Every later column has no lane. The reference block's 150 own columns
  are all field spans, 62,643 elements. The package holds no witness's lanes.
* `mixed` is the reference block with own column `j` on a field span when 10 divides `j` and
  on a lane span otherwise: 15 field values and 135 lanes, 62,559 elements in all, with each own
  column's first lane and width. Its honest values do not fit their lanes, so it is a vector of the layout and of
  `pp` alone, which Rust matches cell for cell (`tests::lane_ivc::ivc_lane_mixed_layout_is_leans`).
* `pp` is DR-011's digest of the seed, `κ = 17`, the key's `2^19` ring elements, the assembled
  CCS and the layout's words, 151 of them (`pp_laneFprimeIVC`, `ppDigestS_pp`), and the mixed layout's
  `pp` the same with its words. The key's width is the ring elements, not the CCS's columns.

**The golden base step is the honest prover's step `0`** (`LaneIVC.proveStep`): the key `pp`'s 4
elements, `i = 0`, `z_i = z_0`, the running instance `u_⊥ = laneInitAcc` (every entry `0`), the
zero fresh instance and the zero proof, which the base case does not read (`transition_base`). Its
output is `z_1`, `U_1 = u_⊥` and `x`. The public states are DR-018's state hash in one slot
(`LaneIVC.stateHash`): `h_in = H(pp, 0, z_0, z_0, digest(u_⊥))` and
`x = H(pp, 1, z_0, z_1, digest(u_⊥))`, DR-008's sponge under `ProtogaLattice/v1/ivc/poseidon2`,
absorbing 17 elements and squeezing 4, with `digest(u_⊥)` DR-030's accumulator digest, which `u0`
holds.

| | `F'` on the lane cube |
|---|---|
| input columns, from column 9 (read) | 3,843 |
| own columns (computed) | 93,783 |
| rows (read) | 93,854 |
| the block's first column and row (read) | 97,635 and 93,862 |
| CCS words (read) | 13,449,274 |
| witness words (read) | 5,346,851 |
| the golden assembly's rows, columns and CCS words (read) | 94,016, 97,785 and 13,458,751 |

The accumulator takes 1,978 columns from column 25, in its digest's order. They are `cm` (1,088),
`r` (50), `lam` (6), `mu0` (2), `K` (512), `Y` (128), `beta` (64), and `e` and `u` (64 each).
Then come `fresh_cm` (1,088), `fresh_x` (8) and the `proof` (744) from column 3,099. Its parts are
`lo` (96), `hi` (304), `v1` and `v0` (12 each), `Y1` and `Y0` (128 each) and `F` (64). Every round
has 8 elements of `E`. These widths are read from the file and equal DR-030's sizes.

### Inputs and trust

The emitter is `formal/ProtogaLattice/Implementation/Export/Circuits/LanePackageVectors.lean`, run as
`lake exe pgl-lane-package`. `ccs.bin` holds `F'` alone (`xc_alone_v1`). `pp` is the assembled decider
key's (`xc_eq`, `pp_laneFprimeIVC`). `F'` holds `h_in` and `x` on its public columns for every
block that fits and fits its spans (`laneFprime_v1_encodes`), and the span layout encodes the
prover's assignment of every step on such a block (`spanLayout_laneEncodes`). The mixed `pp` is
computed on the same assembled CCS with the mixed layout's words. Rust's assembly on cells is the CCS of v1's IVC on the
lane cube (`v1_laneAssembleCells`), and that IVC is knowledge sound and complete
(`v1Lane_knowledgeSound`, `v1Lane_complete`). The assignment comes from `fillArr`. The emitter
checks every used row before it writes.

`lane_package_check.py` holds a second implementation of the assembly, the recipes and the row
check (`package_common_check.py`'s readers), with Poseidon2's trace from
`paper/checks/poseidon2_params.py`, and checks the layout against DR-030's sizes, the region cell
for cell, every row, `z_1` against the reference rule, the key against `pp`, and `u_⊥`, the fresh
instance and the proof as zeros. With `lane_fs_check.py`'s sizes, accumulator and digest, it
recomputes `u_⊥`'s digest and both state hashes, and the span layout's places, elements and
words, the reference's and the mixed one's, with a second implementation of the closed form in
`common_check.py`. It imports `common_check.py`,
`package_common_check.py` and `lane_fs_check.py`. It evaluates the 94,016 used rows alone, since
no cell lies past them. It also recomputes `pp` over the assembly's 13,458,751 words, with a faster
Poseidon2 that `package_common_check.py` checks against `paper/checks/poseidon2_params.py`'s,
once for both layouts, which share the sponge over the assembly's words. The check took 165
seconds at a peak of 0.64 GB. With `--pack` it took 243 seconds at 1.18 GB. In a separate run on
the uncompressed files, `pp` took 153 seconds of 162 (measured 2026-11-22, one run each under
`/usr/bin/time -l`, at load averages of 1 to 3). After H7b2's units U1 and U2, `--pack` with one
file to compress again took 168 seconds at a peak footprint of 0.73 GB (measured 2026-11-22, one
run, at a load average of 2 to 4). At DR-033's `2^19`, `--pack` took 183 seconds (measured
2026-11-23, one run, beside a Lean emitter). CI runs it with `--pack` after the emitter.

## `lane_package_v2/` and `lane_fs/compact_v2.json`: the compact `F'` (DR-035)

Compact v2 is `F'` on the lane cube with DR-035's compact accumulator
(`Exec.Circuit.CompactLane.slotFC`), at v1's field, ring, `κ = 17`, `2^19` ring elements and state
width `4`. The running instance replaces `Y` and `e` with the one ring element
`c0 = e + Y_0 + β_0 Y_1`, so its encoding has 128 fewer words. The circuit takes DR-023's
challenge digits by seventh-power rows, and its private three-column batches are in DR-035's
Karatsuba basis. `lane_package/` is unchanged and stays v1's package. `lane_package_v2/` has the
same files, encodings and reference application as `lane_package/`, with `fprime_v2.json` in
place of `fprime_v1.json`.

| File | Content |
|---|---|
| `lane_package_v2/fprime_v2.json` | `schema` `pgl-vectors/lane_package_v2/fprime_v2/v2` and the fields of `fprime_v1.json`: the sizes, input layout, interface, word counts, the span layout of the reference block (`lanes`), the reference block, the golden base step, the mixed layout (`mixed`) and the theorems the package rests on |
| `lane_package_v2/ccs.bin.xz` | `ccsWords` of the compact `F'`'s CCS with no application: the link rows and its rows |
| `lane_package_v2/witness.bin.xz` | the prover's batches in order, in the Karatsuba basis |
| `lane_package_v2/app.bin.xz` | `ccsWords` of the reference block's CCS, the same words as `lane_package/app.bin.xz` |
| `lane_package_v2/assignment.bin.xz` | the golden base step's assembled assignment: `F'`'s columns, then the block's own |
| `lane_package_v2/region.bin.xz` | the reference block's cells in Lean's golden assembly, in each matrix from the block's first row on |
| `lane_fs/compact_v2.json` | `schema` `pgl-vectors/lane_fs/compact/v2`, `fixture` `cube`, the compact accumulator digest's `tag`, and two `steps` from the zero accumulator on the cube application of [`lane_fs/step.json`](#lane_fsstepjson-10-cases): each fold's `proof` in hex, the compact digests of its input and output accumulators (`input_digest`, `output_digest`, 4 elements each) and the output's `c0` |

Read from `fprime_v2.json`:

* The layout differs from v1's in `acc` alone: `cm` (1,088), `r` (50), `lam` (6), `mu0` (2), `K`
  (512), `beta` (64), `c0` (64) and `u` (64), 1,850 columns from column 25. `fresh_cm`,
  `fresh_x` and the `proof` keep v1's widths and parts.
* `lanes` and `mixed` use `lane_package/`'s rule with `head = 91,772`, the block's first column.
  The reference block's 150 field spans take 58,887 elements and the mixed layout 58,803.
* The golden base step is `lane_package/`'s with the compact digests. `u0` is the digest of the
  compact zero accumulator, DR-008's sponge under `ProtogaLattice/v2/acc-c0/poseidon2` absorbing
  its 1,850 elements. The public states `h_in` and `x` are the state hash under
  `ProtogaLattice/v2/state-c0/poseidon2` (`CompactLane.compactStateHash`).
* `pp` is computed as `lane_package/`'s, over the compact assembly and its layout's words.

| | compact `F'` |
|---|---|
| input columns, from column 9 (read) | 3,715 |
| own columns (computed) | 88,048 |
| rows (read) | 88,119 |
| the block's first column and row (read) | 91,772 and 88,127 |
| CCS words (read) | 11,697,808 |
| witness words (read) | 4,508,116 |
| the golden assembly's rows, columns and CCS words (read) | 88,281, 91,922 and 11,707,285 |

### Inputs and trust

The emitter is `formal/ProtogaLattice/Implementation/Export/Circuits/LanePackageVectors.lean`, run
as `lake exe pgl-lane-package --compact`, which writes `fprime_v2.json` and the uncompressed
binary files into `../vectors/lane_package_v2/`. `python3 vectors/lane_package_check.py --compact
--pack` compresses them and then checks the package. Without `--pack` it checks the committed
files. `ccs.bin` holds the compact `F'` alone (`compactAlone_eq`, `CompactLane.packageAssembly`),
and `pp` is the assembled decider key's (`CompactLane.packagePp`). The compact circuit is sound
and complete for every block that fits and fits its spans (`CompactLane.sound`,
`CompactLane.complete`), and the compact state hash binds its inputs
(`CompactLane.compactStateHash_binds`). The emitter checks every used row before it writes.

`lane_package_check.py --compact` runs `lane_package/`'s checks on the compact package: the
layout with the compact `acc` parts, the region cell for cell, every used row, `z_1`, the key
against `pp`, the zero accumulator, fresh instance and proof, the compact accumulator digest and
both state hashes under the v2 domains, and the span layouts' places, elements and words.

`lake exe pgl-lane-fs-vectors` writes `lane_fs/compact_v2.json` with `lane_fs/`'s other files
(`Export.LaneFs.compactStepVector`). Each step folds with the full step's challenge schedule and
the compact digest in place of the accumulator digest (`CompactLane.fsCheck_lift_project`).
`python3 vectors/lane_fs_check.py` recomputes the tag, both digests and `c0` of each fold with
its own implementation of the step.

## `ivc/`: an IVC run in one slot on the lane cube (DR-018, Phase 7; DR-027; DR-030)

Rust proves IVC runs over `F'` on the lane cube in one slot with an application attached
(`crates/protogalattice/src/lifecycle/`, Lean's `LaneIVC`), here `lane_package/`'s reference
block, and Lean cannot at the circuit's size (DR-018, 6a), so these files come from Rust and are
checked by a second implementation of the IVC verifier, `vectors/ivc_check.py`. DR-027's unit F1
rewrote both for one slot and 64 steps, and DR-030's unit H6d moved them from the stacked `F'` to
the lane cube. Before F1, `ivc/` held a run of 66 steps over the two-slot IVC's two step circuits,
in which slot 0 refreshed at step 65.

| File | Content |
|---|---|
| `ivc_v1.json` | `schema` `pgl-vectors/ivc/v6`, `q`, the package it runs over (`lane_package/fprime_v1.json`), the seed, `pp`, the application, the states `z0` to `z64`, the step count 64, the final proof's file, length (`final_bytes`), SHA-256 (`final_sha256`) and byte offsets, the ring elements the assignment reaches (`elements`, 62,643), and 27 cases |

The run takes 64 steps, the most a run takes: an accumulator takes at most 64 folds, and a run of
`n` steps takes `n`, the last in the final proof. Step 0 folds nothing, step `i ≥ 1` folds step
`i − 1`'s instance at fold index `i − 1`, and the final proof's fold is the 64th, at fold index 63.
Rust's prover refuses a 65th step. The final proof is not in the repository. It is `PGL`, kind 14,
version 1, then `U_n`, the lane accumulator in generator form in its digest's order
(`cm ‖ r ‖ λ⃗ ‖ μ_0 ‖ K ‖ Ŷ ‖ β ‖ e ‖ u`), the last fresh instance's input state, the last fold's
bundle (its output state, the fresh commitment and the proof on the lane cube) and the witness of
the fold's output, up to the ring elements the assignment's columns reach on v1's reference
layout, where column `c > 0` before the block's end is on lanes `41 (c - 1)` to `41 c - 1`. With the reference block at `2^19` that is 32,103,765 bytes:
15,824 of `U_n`'s 1,978 words, 8,704 of the fresh commitment, 5,952 of the proof and 32,073,216 of
the witness's 62,643 ring elements (computed from the package's sizes, and measured).
`pp` absorbs the reference layout's 151 words since DR-030's unit H7b2, so every byte after the
statement's `pgl/pp` changed then. To get the
proof, run `cargo run --release -p protogalattice --example ivc_vectors` from the repository root.
It writes the proof to `ivc/final_v1.bin`, which git ignores, and rewrites `ivc_v1.json` with the
same bytes, since the prover is deterministic. `ivc_check.py` requires the file's length and
SHA-256 to be the ones `ivc_v1.json` records before it verifies anything, so the manifest's pin on
`ivc_v1.json` pins the proof too.

A case gives the step count `n`, `z0` and `zn` as indices into `states`, the final proof or an
edit of it, and the reason. An edit is `honest`, `absent` (no proof), or a list of changes applied
in order: `cut` (the last byte removed), `append` (zero bytes added), `add_one` (the 8-byte
little-endian word at a byte offset plus one modulo `q`), `set_q` (that word set to `q`), `set`
(the words from a byte offset set to the given ones) and `set_byte` (one byte set). The reasons
follow `LaneIVC.verify`'s order, with the byte decoding before the output hash: `steps`,
`encoding`, `output_hash`, `step/<the lane step verifier's reason>`, `final_check`, or `accept`.
There is no `slot` and no `refresh` reason: the running instance is the accumulator itself, and v1
has no refresh. The cap needs no reason of its own. A final proof for `n` steps folds at fold index
`n − 1`, so above 64 steps the step verifier rejects it with `index_at_cap`. The final check is
`laneDecide` at the bound `n · T · (b − 1) = 128 n`. The step's reasons are spelled as in
`lane_fs/step_reject.json`.

| Reason | Cases |
|---|---|
| `accept` | 2: the run of 64 steps, and no steps and no proof |
| `steps` | 3: no steps with another final state, a proof of no steps, and 64 steps with no proof |
| `encoding` | 8: the proof cut by a byte, one witness entry more, kind 9 (the stacked final proof's) in the header, and a word set to `q` in `U_n`, the input state, the output state, the fresh commitment and the witness |
| `output_hash` | 6: another final state, 63 and 65 steps, another start, and a word of `U_n` or of the output state plus one |
| `step/index_at_cap` | 1: the proof read as 65 steps with its output state rehashed for 65, so the fold is at index 64 |
| `step/final_check` | 3: a word of the input state, the fresh commitment or the proof plus one |
| `step/non_canonical` | 1: a word of the proof set to `q` |
| `final_check` | 3: a word of `F`, the witness's first word or its last plus one |

The emitter took 19.2 seconds at a peak footprint of 2.42 GB, and `ivc_check.py` 76 seconds
(measured 2026-11-22, one run each under `/usr/bin/time -l`, release, at load averages of 4 to 6).
After DR-030's unit H7b2 moved `pp`, they took 56 seconds at 2.36 GB, beside a Lean emitter and a
fuzz build, and 65 seconds (measured 2026-11-22, one run each, at load averages of 2 to 3).

### Inputs and trust

The emitter computes the run with Rust's `lane_ivc::LaneIvc` and the reasons with
`lane_ivc::verify_lane_ivc`, and it writes nothing unless every case gives the reason the case
states. Lean proves that the executable verifier accepts exactly what the scheme accepts with
`finalCheck` over the step on the lane cube (`verifyAccepts`), that every honest run of at most 64
steps is accepted (`v1Lane_complete`), and that the IVC is knowledge sound at v1
(`v1Lane_knowledgeSound`). That Rust's code computes Lean's verifier is tested, not proved.
`ivc_check.py` reads only the records: it decodes the final proof, recomputes the state hash and
the accumulator digest, runs `lane_fs_check.py`'s step verifier on the last fold, and recomputes
`laneDecide` in pure Python, with DR-011's key from the seed, the opening, the two stacked rows at
the whole carried point and the norm, on `F'` with `app.bin` attached at the package's interface.
On v1's layout a column's ring value is `P · w_c` with `P = Σ_i 3^i X^{−i}`, so each matrix claim
is one sum over the witness's entries and one ring product, which the script checks against
`lane_run_check.py`'s clauses on small random instances first. With `--mutate NAME` or
`--self-test` it runs under `lane_fs_check.py`'s planted mutations, each of which must make it
fail. `pp` is the golden assembly's, which Rust recomputes from its own assembly.

## `compressed/`: the compressed final proof of an IVC run on the lane cube (DR-028, unit C8; DR-030)

Rust compresses a run before its last fold (`crates/protogalattice/src/lifecycle/compressed/`,
Lean's `CompressSetup.game` in `Implementation/IVC/Verifier/Final.lean`). It keeps the run's `U_n` and its last
fresh instance, runs a fresh sum-check on that instance after `W`'s commitment, and proves one
argument for the run's running claim, with its table, and its fresh claim, without one, whose
last step is an Akita opening (DR-033, item 6). Lean runs no Akita, so these files come from
Rust, and `vectors/compressed_check.py`, a second implementation, checks every check that needs
no transcript. DR-030's unit H6d moved them from the stacked IVC to the lane IVC.

| File | Content |
|---|---|
| `compressed_v1.json` | `schema` `pgl-vectors/compressed/v3`, `q`, the package it runs over (`lane_package/fprime_v1.json`), the seed, `pp`, the SHA-256 of v1's pinned verification key (`verification_key_sha256`), the application, the states `z0` to `z64`, the step count 64, the proof's file, length (`final_bytes`), SHA-256 (`final_sha256`) and byte offsets, and 51 cases |
| `final_v1.bin` | the compressed final proof, raw, 118,123 bytes |
| `terminal_v1.json` | Native level-four and level-five signed folds and cubic inputs, level-six opening, signed fold, T read, ring-switch exit, cubic input and level-seven entrance, with offsets into `final_v1.bin` |
| `kind15_native_v1.json` | What Akita d50f700 observes while it verifies `final_v1.bin`, from the root through the fourth signed response: work nonces and their wire bytes, remaining proof lengths, challenges, claims, terminal weights, and SHA3-256 digests of sponge states, round messages, challenge lists, commitments and fold supports |

The run is `ivc/`'s, the reference block on `F'` on the lane cube for 64 steps from the golden
`z0`, compressed alone before its last fold under v1's key of `2^19` blocks and κ = 17 rows. The
proof is `PGL`, kind 15, version 1, then the run's part, its fresh sum-check, then the argument.
The checked-in 64-step run selects row (27,28). Row (30,30) uses an extension-opening
sumcheck at its second recursive fold. `akita_extension_segment.bin` contains an 808-byte
synthetic segment for this row, with its length as a little-endian 64-bit word followed
by the segment and 53 extension elements from Akita's transcript. The fixture uses a
packed witness `(734 + 109z)(1 + b₀)` with `z² = 2` and a nonconstant quadratic first round. There is no checked-in
end-to-end recording for row (30,30).

Regenerate the segment from the repository root with
`cargo run --locked --release -p pgl-testvec --example akita_extension --features akita-vectors`.
From `formal/`, run `lake exe pgl-kind15-profiles` to compare every
round challenge, the transformed point, the reduced target and its weight, and the next
transcript draw. The checker also rejects a changed parent opening, changed final value,
and truncated segment.

Regenerate `terminal_v1.json` and `kind15_native_v1.json` with `python3 vectors/akita_terminal_emit.py` from the repository root. Add `--check` to compare both captures with the committed files. From `formal/`, run `lake exe pgl-akita-terminal-vector` to compare the parsed T fields and ring-switch exit with the native trace, derive the raw relation and trace target from the preceding fold, then replay the physical L2 range check, last cubic and terminal suffix. The linked verifier starts at the supplied fourth-level signed fold and cubic result and rejects a change to that predecessor witness. The check compares the structured matrix, setup matrix, trace and physical contributions separately against native Akita. It derives the matrix from the fixed setup pages for the full replay and rejects changing its value by one. It compares the predecessor point, opening, cursor, and remaining bytes, then checks both digests, the norm and the proof’s end.

From `formal/`, run `lake exe pgl-kind15-vector` to replay the recorded opening from its root through terminal verification on row (27,28). The checker reads every expected native value from `kind15_native_v1.json`. It adds the native relation, packing and compression weights, and the native relation and opening claims, where Akita uses those sums without naming them. The checker derives the third and fourth cubic outputs from the fixed setup and challenges. It replaces the final witness bytes of each middle cubic in turn and checks that the corresponding fold rejects them.

The offsets in `compressed_v1.json` give these sizes for the 64-step proof.

| Part | Bytes |
|---|---|
| the header | 5 |
| the run: `U_n`, the last fresh instance's commitment and its input state | 24,560 |
| the fresh sum-check: 25 rounds of 9 elements | 3,600 |
| the named values: the running claim's and the fresh claim's `Eval_K` and 4 `Eval_A`, 64 elements of `E` each | 10,240 |
| the commitments to `W` and `V`: each its length, then Akita's 471 bytes | 958 |
| the sum-check: its count, then 27 rounds of 4 elements | 1,736 |
| the values of `W`, of `V`'s 4 columns and of the key's part | 96 |
| the key sum-check: its count, then 25 rounds of 3 elements | 1,208 |
| the key's value | 16 |
| Akita's opening: its length, then 75,696 bytes | 75,704 |

The running claim's named values are at `U_n`'s whole point `r = r_lo ‖ r_hi`, and the fresh
claim's at the fresh sum-check's end point: `Eval_K` is `conjugate(eq(r_lo, ·))` times the witness
claim at `r_hi` in `E^64`, and each `Eval_A` the matrix claim of `(0, w)`
(`Implementation/Folding/Lane/Computation/Compress.lean`). The last fresh instance's output state is not in the bytes, since
the verifier computes it. The proof is in the repository, unlike `ivc/`'s.
`compressed_check.py` requires the file's length and SHA-256 to be the ones `compressed_v1.json`
records before it checks anything, so the manifest's pin on `compressed_v1.json` pins the proof
too. To write both files again, run
`cargo run --release -p protogalattice --example compressed_vectors` from the repository root. The
prover is deterministic, so it writes the same bytes. It commits v1's key polynomial of `2^30`
cells, `17 · 2^25` of them the key's. At DR-033's `2^19` the run took 18.4 seconds at a peak
footprint of 11.8 GB and a maximum resident set of 11.8 GB (measured 2026-11-23, one run under
`/usr/bin/time -l`, at a load average of 4 to 7). At `2^21` it took 45.8 seconds at a peak footprint of 39.0 GB
and a maximum resident set of 30.8 GB (measured 2026-11-22, one run under `/usr/bin/time -l`, at
a load average of 4 to 6), so CI checks the committed files and does not write them again. After
DR-033's item 6 the run took 56.2 seconds at a peak footprint of 43.4 GB and a maximum resident set
of 32.1 GB, beside a 22 GB virtual machine, at a load average of 16 to 21, and
`compressed_check.py` 92 seconds (measured 2026-11-23, one run each). After
DR-030's unit H7b2 moved `pp`, the run took 132.8 seconds at a peak footprint of 36.8 GB and a
maximum resident set of 32.0 GB, beside a 23 GB virtual machine, and `compressed_check.py` 65
seconds (measured 2026-11-22, one run each, at a load average of 3 to 5). Akita's opening is 35
bytes longer than before, on another `pp`'s transcript.
`compressed_check.py` took 71 seconds (measured 2026-11-22, one run).

A case gives the step count `n`, `z0` and `zn` as indices into `states`, a list of edits of the
proof applied in order, whether its reason may come from Akita (`akita`), the reason, and for the
argument's reasons Rust's message (`detail`). The edits are `ivc/`'s, and `flip` (one byte's
lowest bit), `insert` and `remove` (that many zero bytes at an offset). The reasons follow
`verify_lane_ivc_compressed`'s order: `run/0/steps`, the decoding as `encoding/<reason>`, then
the argument's `argument/<reason>`, or `accept`. Every change past the decoding is the
argument's, since the verifier computes the last fresh instance's output state and takes
`U_1 = u_⊥` rather than check them.

| Reason | Cases |
|---|---|
| `accept` | 1: the run of 64 steps |
| `run/0/steps` | 2: no steps, and 65 steps |
| `encoding/length` | 7: the proof cut by a byte, one byte more, a count of 2^40 for a commitment's length, the sum-check's rounds or the key sum-check's, and the opening's length one more or one less |
| `encoding/header` | 2: kind 10, the stacked runs' compressed proof that no decoder reads now, and kind 14 |
| `encoding/version` | 1: version 2 |
| `encoding/non_canonical` | 16: a word set to `q` in `U_n`, the last fresh instance's commitment, its input state, the fresh sum-check, the named values, a commitment's length, the round count, a round, `W`'s value, `V`'s values, the key's part, a key round, the key's value or the opening's length, and two that Akita's decoder refuses, a commitment one byte longer and a commitment with a byte flipped |
| `argument/rejected` | 22: another final state, 63 steps, another start, a word of `U_n`, of the fresh commitment, of the input state, of the fresh sum-check's first or last round, of the running claim's or the fresh claim's first named value, the last named word, a round's word, `W`'s value, `V`'s value, the key's part, a key round's word or the key's value plus one, one round fewer, one key round more, and three that Akita's verifier refuses, a byte of the opening flipped, its last byte flipped, and one byte more |

### Inputs and trust

The emitter, `examples/compressed_vectors.rs`, proves the run with `lane_ivc::LaneIvc`,
compresses it with `compress_lane_ivc`, and gives each case its reason with
`verify_lane_ivc_compressed`. It writes nothing unless every case gives the reason it states.
Lean proves the compressed final verifier's game sound with ideal openings (`LaneFinalSound`), with
Akita's under `AkitaKnowledge` (`LaneFinalRealSound`), and complete (`LaneFinalComplete`), and at
v1 each run's knowledge for up to 64 runs (`V1LaneFinalKnowledge`). Those are up to 128 claims,
since a run of two steps or more has two, its running claim and its fresh claim. That Rust's code
computes Lean's game is tested, not proved. Rust's test
`tests::compress_final::the_compressed_vectors_have_their_reasons`, in `cargo test`, runs the
verifier on every case of the committed files and requires the reason and the message that the
case records. `compressed_check.py` reads only the records. It decodes the framing strictly, in
Rust's order of reads, then runs the checks that need no transcript in the verifier's order: the
steps, the decoding, the two sum-checks' round counts against DR-028's layout for one run of
`2^19` blocks, with a running claim at the bound `128 (n − 1)` after two steps or more and a fresh
claim without a table, the fresh sum-check's first round, whose `g(0) + g(1)` must be its claimed
sum 0, and `ClaimCheck` of the running claim's named values against `U_n`: `u · μ_m(0)` added to
each `Eval_A`, with `μ_m(0) = Σ_y eq(r, y) M_m(y, 0)` over the lane cube's rows, and the stacked
equation under the multiplier `g = eq(λ⃗, bits(0)) + eq(λ⃗, bits(s + 1)) μ_0` on `Eval_K` and
`U_n`'s `G_{m+1}` on each `Eval_A`. It runs no step verifier and checks no output hash, since the
proof has no last fold and the verifier computes the last fresh instance's output state. It requires
the honest proof's round counts and lengths to be the layout's, 27 and 25, and the verification
key's SHA-256 to be that of `crates/protogalattice/artifacts/key30.vk`. Akita's bytes are opaque
to it. When every check above passes, a case's reason must be `accept` or the argument's, or
`encoding/non_canonical` for a case marked `akita` whose edits touch a commitment. So it checks
the reasons of 30 of the 51 cases. The other 21, such as `other_final_state`, pass every check
here, and their reasons come from the transcript's checks, the argument and Akita, which only
Rust's test checks.

## Compression key binding and fresh-only wire kinds

`compression_v2_binding/binding.json` uses schema `pgl-vectors/compression_v2_binding/binding/v1`.
The envelope and transcript tests use opaque commitment bytes and two synthetic run word lists.
The separate kind-15 file tests the byte format. Its opening is synthetic.

* `vk_cases` gives one VK1 key and all six VK2 combinations of κ in {15, 16, 17} and mode 0 (recursive) or 1 (direct).
  The version selects the byte encoder explicitly, including a VK2 codec case for recursive κ = 17 where Rust's automatic selection uses VK1.
  The tag covers the complete fresh-only operation pattern, including the rounds after the witness commitment.
  The four decimal words in each squeeze come from a copy of the state immediately after key absorption.
* `wire_kind_cases` checks kind-17 fresh-only starts for VK1 and VK2 (Rust retired kind 16 in production and rejects it at every decoder; `FreshOnlyWireKindSeparation` remains a Lean-only theorem).
* `reject_cases` isolates a mismatched run rank in a batch and in one step, a recursive key compared with a direct key at κ = 16, and a VK2 rank swap with unchanged payloads and mode.
* `key28_kind15_file` contains `encoded_hex` for a full version-1 file with one-step and two-step runs, 26 main rounds and 24 key rounds.
  Both commitment slots contain the commitment from the recursive VK2 in `crates/protogalattice/artifacts/key28.vk`.
  The Lean emitter checks the round trip with `Key28File.read` and rejects the five mutations in `reject_cases`.
  The Python checker reconstructs the entire file and each mutation from the field layout and the checked-in key.
* `compression_v2_binding/kind15_key28_real.bin` and `kind15_key28_real.json` (schema `pgl-vectors/compression_v2_binding/kind15_key28_real/v1`) record a real 116,532-byte 2-step Rust `key28` kind-15 compressed proof generated on Lean's `lane_package_key28/` `F'` package and `chain` application under stock row `(26, 27)`.
  Rust’s `key28_real_kind15_fixture_verifies_and_rejects_mutations` checks opt-in acceptance, mutation rejection and default v1 refusal, while `vectors/compression_v2_binding_check.py` checks file structure, hashes and stock rows.
  In CI, Lean’s `pgl-kind15-key28-vector` runs `Key28File.replayRead` and `Key28Checks.passingExec`, checks all three opening requests and rejects hash-consistent mutations.

`CompressionKeyV2Binding` covers u64 counts and full-state separation with fixed payloads.
`CompressionKappaCheck` covers every run list.
`FreshOnlyWireKindSeparation` is Lean-only (kind 16 is retired in Rust).
The distinct four-word outputs are observations for these inputs.
The Python checker uses `common_check.py` for DR-008 framing and the duplex, whose parameters are checked against `poseidon2/v1.json`.

## Joint application and memory boundaries (DR-038)

`joint_memory.json` holds 65 four-word digests, starting with ROM [1, 0], RAM
[10, 20] and application state [0, 0]. Each step uses a ROM lookup to select a RAM
counter, increments it, skips a padding slot and reads both counters. The application
toggles its selector and adds their sum to its total. Lean uses `accessAll` and
`Exec.Memory.Joint.boundary`. The Python check derives both counters and the total
from the step number, then recomputes the digests. `joint_committed.json`
records the same run with DR-040's inner RAM commitment at each boundary.
Run from the repository root.

```sh
(cd formal && lake env lean --run scripts/joint_memory_vectors.lean)
python3 -B vectors/joint_memory_check.py
python3 vectors/manifest.py
cargo test --locked --release -p protogalattice --lib tests::lane_ivc::ivc_joint_memory -- --ignored
```

The release test compresses and verifies each nonempty prefix of one running prover.
It also checks stale RAM, altered statements and the 65th step.

To check Rust witnesses against the compiled Lean circuit, run this pipeline from
the repository root after the Lean build. The checker translates the public
counter fixture into Lean column order, checks both endpoints at every step and
evaluates every compiled row. It also changes each digest and one routing word
in separate trials. The same counter runs again with six extra zero ROM words
so the network actually omits switches. For that geometry, Lean computes both
counter values and the running total from the step number and checks all 65
boundaries and all 64 witnesses independently.

```sh
set -o pipefail
cargo test --locked -p protogalattice --lib tests::lane_ivc::ivc_joint_memory::public_counter_witnesses -- --ignored --exact --nocapture |
  (cd formal && lake env lean --run scripts/check_joint_witness.lean)
```

## Starstream create golden transcript (DR-038)

[`starstream/create.bin`](starstream/create.bin) is the public transaction from
the [Automatic benchmark](../crates/pgl-starstream/live/README.md) at Starstream
`dd77197`. The coordinator, UTXO and interleaving each take one step.
Each starts with the zero accumulator. Repeated benchmark calls produce
independent proofs of this transaction. The Python
checker matches both the transaction and its submitted proof against the byte
counts and SHA-256 digests in `compare.py`. It extracts the 75,437-byte kind-17
joint proof from the ledger envelope.

[`registration.json`](starstream/registration.json) supplies the registered
public parameter words and initial and final state digests for each lane from
the Rust verifier. For `--emit`, Python passes the decoded schedule fields
from the pinned transaction to Lean. Lean derives the zero-argument `create`
identity from the contract digest, hashes `amount` and `spend`, and checks the
three method hashes, profiles, shape, counts and file prefix with
[ExecJointLive.admits](../formal/tests/Exec/ExecJointLive.lean).
This exercises the decoded fixture, leaving general CBOR decoding and the
Rust mapping outside the proof. Lean reads the joint proof, checks that its canonical
encoding reproduces every byte, reconstructs the three public statements and
replays 41 fresh and 22 main rounds. It also exercises 13 changes to the proof
or statements. [`golden.json`](starstream/golden.json) records the counts,
statements, verifier key, witness dimension and opening session computed by
Lean. Python recomputes the lane boundary hashes and checks the transcript
against the Rust capture's SHA-256 over sorted, compact JSON.

Rust generates the proof and verifies the exported transaction in a fresh
ledger process. Lean checks framing and transcript replay. This fixture leaves
the terminal matrix equations and Akita opening to the Rust verifier. The
three-step Poseidon2 golden run still exercises folds beyond the first step.

Run from the repository root after building Lean. Omit `--emit` to check only
the committed files.

```sh
python3 -B vectors/starstream_check.py --emit
python3 vectors/manifest.py
```

## Three Starstream change spends (DR-039)

[The live emitter and verifier](../crates/pgl-starstream/live/README.md#prove-three-spends-of-change)
use Starstream `dd77197`. The [change directory](starstream/change/) contains
the following public data.

| File | Meaning |
| --- | --- |
| `tx0.bin` | Trusted starting issuance of 100, outside the proof |
| `tx1.bin` through `tx3.bin` | Canonical CBOR. Each consumes output 0 of its predecessor. Output 0 carries 90, 80 and 70 in sequence. Output 1 pays 10 each time. |
| [coin.wasm](starstream/change/coin.wasm) | Registered program authenticated against the issuance |
| `joint.bin` | One 234,176-byte kind-15 proof for the three spends |
| [openings.cbor](starstream/change/openings.cbor) | 15,118 bytes of public step counts, terminal application states and terminal RAM, ordered by transaction then lane |
| [layouts.cbor](starstream/change/layouts.cbor) | WASM and interleaving slot counts, application widths and ROM images for independent replay |
| `frames.json` | For each lane and spend, initial root, terminal root and updated history |
| `pp.json` | Registered parameter digests from the Rust verifier, in lane order |
| `histories.json` | Lean's twelve history updates and four opening-session words |

Lane order is coordinator, loaded Coin, payment Coin, interleaving. The
[Python checker](change_check.py) and [Lean replay](../formal/scripts/change_histories.lean)
each read the four raw transactions and the Coin program. They hash each
parent, resolve the outpoint, check the encoded storage and module snapshots,
and recompute terminal roots from the layouts and public openings. The Lean
decoder accepts the specific Coin fixture format. Given successful replay,
distinct IDs, issuance of 100 and payments of 10,
[ExecChange.v1CoinPayments](../formal/tests/Exec/ExecChange.lean) proves
distinct spent outpoints and remaining balances of 90, 80 and 70.
Lean checks all twelve history updates using the recorded start roots. It re-encodes the joint proof and
replays the transcript with the registered parameters and pinned key.
Both checker modes pin the complete proof against the manifest and compare
the replay with the four Rust session words. Only `--emit` writes the replay. Rust checks the
terminal equations and Akita opening. See the [trust boundary](../TRUST.md#starstream-change-dr-039).

From the repository root, regenerate and check the Lean vector with

```sh
(cd formal && lake build --wfail +tests.Exec.ExecChange +VCVio.Algorithms.Sha2 +ProtogaLattice.Implementation.Compression.Transcript.Replay +ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes)
python3 -B vectors/change_check.py --emit
python3 -B vectors/change_check.py
python3 -B vectors/test_change_check.py
python3 -B vectors/manifest.py
```
