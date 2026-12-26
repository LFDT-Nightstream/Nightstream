# DR-014: Public state, linked runs and a run verifier

Status: **Accepted** by the user, 2026-10-27, as proposed the same day after an independent review (see Verification). The scope is the user's choice of 2026-10-26: an MVP that a Starstream-like caller can use as it uses SuperNeo, without recursion and without lifting the 64-fold cap ("we dont need over 64 step limit"). Amends DR-002 (scope), DR-007 and DR-008 (the statement), DR-009 (the golden vector), DR-010 (public inputs) and DR-011 (what `pgl/pp` binds). **Amended by DR-015**, 2026-10-28: Π_CCS and its public term run inside DR-015's merged sum-check; the final check (decision 7, item 4) checks the relaxed equation at the accumulator's carried point `r`, over the private CCS's claim rows; and a package's proofs are DR-015's, 8,240 bytes at v1. **Amended by DR-018**, 2026-11-06 (Phase 8): the run package and the run verifier (decisions 6 to 8's package, `verifyRun` and Rust's `verify_run`) are deleted, with their proofs, targets and vectors. DR-018's IVC proves a run with one final proof instead. The public state, the decider key, the bundle and its layout, the step verifier and the final check stay. **Amended by DR-018**, 2026-11-09 (Phase 9). The step builder accepts a public column that no cell reads (decision 2), since `F'`'s state hash binds the IVC's state whatever the application reads. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: a ring element has 64 coefficients, so the package's commitment and final witness were `κ · 64` and `m · 64` words. A proof at v1 is 11,584 bytes (Lean `V1ProofLen`), and the final check's bound is `n · T · (b − 1) = 128 n` (`V1RunDecide`). A 64-step package at `w = 0` would be 4,296,298,504 bytes, 4,294,967,296 of them the final witness (computed then by `recursion_costs.py`, at commit `0addc0c`). The golden circuit's S-box is `x^3`, so it has 186 rows and 203 columns in use at `m = 256` and a proof of 8,576 bytes (`vectors/README.md`). **Amended by DR-025**, 2026-11-14: Poseidon2 has 43 partial rounds, so the golden circuit has 187 rows and 204 columns in use, and its proof stays 8,576 bytes (Lean `Poseidon2CircuitV1`). **Amended by DR-026**, 2026-11-14: a proof at v1 is 15,488 bytes (Lean `V1ProofLen`). The golden circuit's S-box is `x^7`, so it has 166 rows and 183 columns in use at `m = 256` and a proof of 9,088 bytes (Lean `Poseidon2CircuitV1`; `vectors/README.md`). **Amended** 2026-11-15: DR-018's Phase 8 deleted the run package, and `recursion_costs.py` no longer prices it. Each package size in this record was computed at its date.

The record marks where its claims come from. "Read" means a cited source or the code says it. "Computed" means a script prints it. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

- **A verified run says nothing about what was computed.** The step's statement is `pp`, the fold index, the accumulator and the fresh commitment (DR-008; Lean `Statement`, `Exec/FiatShamir/Step.lean`). Every column of the CCS except the constant is witness (DR-010, item 1). So an accepted run proves that some witnesses satisfy the CCS, with no input or output a verifier can name (read).
- **Nothing links one step to the next.** A caller cannot state "step k started where step k − 1 ended" (read).
- **No one function verifies a run.** `verify` replays one bundle and never checks the accumulator; only the final check does, and it needs the witness and the prover build (read, `crates/protogalattice/src/step/mod.rs`, `decide.rs`). The vector `F_changed` is accepted by `verify` with a different output (read).
- **SuperNeo has all three.** Its step maps an input state of four words to an output state. Its expected state is the iteration count, the start `z0` and the current state, hashed into the circuit's public input at every step. `verify(expected_state, proof)` checks a run against that state: the iteration must match, and a run of zero iterations is accepted only when its endpoints are equal (read, `SuperNeo/crates/nightstream/src/lifecycle/step_inputs.rs`, `verify.rs`). It also lacks zero knowledge, a succinct final proof and a proof wire format, so this record does not add them.

## What others do

- **CCS and HyperNova** split the CCS vector as `z = (w, 1, x)`, with `x` public (read).
- **Nova** folds the public input into the relaxed instance, so the accumulator carries it (read). That needs the folded relation to read `x`, which v1's fold does not (DR-010, item 4).
- **SuperNeo** keeps its state outside the folded relation: the state hash is a public input of each step's circuit, checked by the in-circuit verifier of the next step (read, `lifecycle/step_inputs.rs`).

## Decision

### 1. Scope

v1 stays a folding library: the fold of DR-001, `k = 1`, at most 64 folds, no boot, no recursion circuit (DR-002). It adds a public state to every step, runs whose steps are linked by that state, a run verifier, a run package, and in Rust a step builder.

### 2. The public state

- A CCS declares a **state width** `w ≥ 0`, with `2w < M`. Columns `1..w` are the input state and columns `w+1..2w` the output state. `P = {1, …, 2w}` are the **public columns**. Column 0 stays the constant (DR-010). Without `2w < M`, a state coordinate at a column of index `M` or more has no cell, so any value of it would be accepted.
- A public column that no cell reads leaves its coordinate free. That is the application's statement, not a protocol fault, but the step builder rejects it, since an unread output coordinate is a circuit bug.
  - Amended by DR-018, 2026-11-09. The step builder no longer rejects such a column, so an application may ignore an input value. The rule came with this record's linked runs, whose run verifier DR-018's Phase 8a deleted. In DR-018's IVC, `F'`'s state hash binds `z_i` whatever the application's rows read. An output column is always read, by the row that defines it. SuperNeo's builder has no such rule (DR-018, Phase 9).
- A step's public values are `x = (s_in, s_out) ∈ F_q^{2w}`.
- A step proves that some `z` with `z_0 = 1` and `z_P = x` satisfies the CCS.
- `w = 0` is v1 as before, byte for byte (see item 4).

### 3. Π_CCS with a public state

- **Sum-check.** Unchanged: it runs on the full `z`, which the prover knows, public columns included.
- **Claims.** The prover's claims are `D_l = Σ_row eq(u, row) (M_l^priv w′)_row`, where `M_l^priv` is `M_l` without the cells in `P`.
- **Final check.** The verifier checks `eq(u, τ) Σ_j c_j ∏_{l ∈ S_j} (θ(D_l) + P_l(u)) = c`, where `P_l(u) = Σ_{(row, col, v) ∈ M_l, col ∈ P} eq(u, row) · v · x_col`, which it computes itself, one evaluation of `eq` per public cell.
- **The fold's rows and the final check use `M^priv`.** The accumulator's relation is then one fixed relation per CCS, independent of `x` (inferred: `HAccRel` is indexed by the rows, `Foundations/Commitments/Homog.lean`). The public values are checked in each step's Π_CCS and nowhere else.
- **The cells, not the witness, are removed.** If the claim rows read the public columns, a prover could put values at the public slots of its witness that cancel `x`, and prove for another `x` (inferred).
- **Honest witness.** It encodes the whole `z`, the digits of `x` included, as now (`encodeC`). No row reads those slots, and Π_NC range-checks them like every other digit.
- **Why it is sound.** Π_CCS's polynomial reads only the CCS's terms (read, `Spec/CCS/Linearization/Linearize.lean`). Let `C_x` be the CCS whose column 0 absorbs the public columns' contribution, `M_l^x[row, 0] = M_l[row, 0] + Σ_{col ∈ P} M_l[row, col] x_col`, with the public cells removed. Then for `z_0 = 1`, `MLE[M_l^x z](u) = MLE[M_l^priv z](u) + P_l(u)`, and `C_x` is satisfied by `z` exactly when the CCS is satisfied by `z` with `z_P` replaced by `x` (`CCSPublicBridge`). Π_CCS on `C_x` with claims `θ(D_l) + P_l(u)` was the existing reduction, whose soundness Lean proved for any CCS, and the claim rows on `M^priv` are rows of another fixed CCS, read through θ's linearity (`claimValCoeff`) (inferred, from those statements). Since DR-015 Lean proves the merged front end sound with the public term directly (`MergedFrontEndTree`), and the standalone Π_CCS proofs were deleted with DR-010's step on 2026-10-28.
- **Since DR-015.** Π_CCS runs inside the merged sum-check, so its claims are at that sum-check's point `r'_hi`, and the CCS term of the final check is `Σ_j c_j ∏_{l ∈ S_j} (θ(D'_{1,l}) + P_l(r'_hi))` (DR-015, section 2, item 5). The rest of this item holds as written, with `u` read as `r'_hi`.

### 4. The transcript

- After `fresh/cm`, the statement absorbs **`pgl/state`**: the `2w` elements of `x`, `s_in` then `s_out`, each canonical in `[0, q)`.
- It is absorbed only when `w > 0`, so a CCS with `w = 0` keeps DR-008's I/O pattern, tag and every byte of the existing vectors. When `w > 0` the pattern has the extra absorb, so the tag binds `w`.
- `x` must come before the step's first challenge, `ccs/tau` when this record was written and `sum/alpha` since DR-015. `P_l(u)` is affine in `x`, so a prover that chose `x` after seeing `u` could solve the final check (inferred).

### 5. The setup

`pgl/pp` (DR-011) binds `w`: when `w > 0`, the CCS's words (`ccsWords`) end with one more word, `w`, after the matrices; when `w = 0` they are unchanged. Otherwise two CCSs that differ only in their public columns would share `pgl/pp` (inferred).

The word goes last because the decoder accepts a word list only when nothing is left over after the matrices (read, `decodeCCS`, `Implementation/Transcript/FiatShamir/Seeded.lean`). So one trailing word `w > 0`, or none, decodes uniquely. Inserted after the sizes it would collide: a CCS with `w = 2` and one term, and a CCS with `w = 0` and one more term, can have the same words (inferred, found in review). Lean extends `ccsWords_injective`, `ppInput_injective` and `PPBindsSetup` to the pair of the CCS and `w`.

### 6. A linked run

- A run starts from `z0 ∈ F_q^w` and the all-zero accumulator at index 0 (`initAcc`).
- Step `k ≥ 1` has input state `s_{k−1}`, with `s_0 = z0`, and output state `s_k`. Its bundle carries `s_k`, its fresh commitment and its proof.
- The honest prover reads `s_k` from its own assignment, columns `w+1..2w`.

### 7. The run verifier

`verifyRun(dk, z0, n, s, package)` takes a decider key, the run's start, the number of steps `n` and the final state `s` the caller expects, and a run package. It accepts exactly when:

1. the package decodes exactly, with `n` bundles, `n ≤ 64`, and `z0` and `s` have `w` words each;
2. for each `k` from 1 to `n`, the step verifier (`fsVerify`) accepts bundle `k` against the accumulator it computed for step `k − 1`, with the statement built from `x = (s_{k−1}, s_k)`, where `s_{k−1}` comes from the previous bundle, or is `z0` for `k = 1`, never from bundle `k`;
3. `s_n = s`;
4. the final check (`stepDecide`, on `M^priv`) accepts the last accumulator with the package's witness, at the bound `n · T · (b − 1) = 336 n`, derived from `n` and never supplied by the caller. Since DR-015 it checks `A w = cm`, the bound and the relaxed equation at the accumulator's carried point `r`, over the private CCS's claim rows (`StepDecideIff`).

The caller names `n`, as SuperNeo's caller names the iteration. Without it, a prover could show a run of another length that reaches the same `s`, for example the empty run when `s = z0` (found in review). For `n = 0` the package holds no bundle and the zero witness, and `verifyRun` accepts exactly when `s = z0`.

`n ≤ 64` is checked before any work, and also follows from item 2, since the step verifier rejects index 64. If a state in the package is changed after proving, the first step whose statement changed fails. With overwhelming probability it fails at the step's final check, Π_CCS's then and the merged sum-check's since DR-015, the first check that can fail, since the round checks pass by construction (inferred). Each link-reject vector records its reason. Reject reasons: the package's encoding, the step and its `fsCheck` reason, the final state, or the final check.

**The decider key** holds the whole CCS, `w`, the profile and the key's seed. The final check needs them, not only the verifier key. `verifyRun` derives everything from it: `pgl/pp` (DR-011), the step tags, the verifier key and the public cells that `P_l(u)` reads. A separate key with the right `pgl/pp` but other public cells would make the step verifier check a different CCS, whose private cells the final check shares, so it would accept with the output state unconstrained (found in review). Deriving the public cells from the decider key's CCS rules that out.

### 8. The run package

- Its body is `n` as one word, then for each step `s_k` (`w` words), the fresh commitment (`κ · 42` words) and the proof (`proofLen` bytes, DR-008), then the final witness (`m · 42` words). A word is 8 bytes little-endian, canonical. Lean defines the encoding; `z0` and `s` are the verifier's inputs, not package fields.
- The decoder compares the package's length with `8 + n · bundle + witness` in unbounded arithmetic, so a large `n` fails the test and never wraps (`decodeRunPackage`). A Rust decoder must keep that: check `n ≤ L` first, or multiply with overflow checks (inferred).
- The framing around it (a header, a version) is for the wire-format record that HANDOFF lists as open.
- **Privacy.** The witness is a combination of every step's witness, so the package reveals the private inputs. v1 is not zero-knowledge (DR-002), and SuperNeo's envelope also carries its witnesses (read).

### 9. The golden vector

DR-009's Poseidon2 circuit becomes a permutation-chain step with `w = 16`: columns 1 to 16 are the permutation's input, 17 to 32 its output, and from 33 the S-box outputs. Step `k`'s input is step `k − 1`'s output. It has no feed-forward, so it is a chain of permutations, not a hash chain, which is enough for a test vector.

- **Output rows.** 16 rows follow the 150 S-box rows. Row `150 + i` has no cell in matrix 0 and, in matrix 1, the cell `1` at output column `17 + i` and the negated coefficients of the permutation's output form `L_i`. With the circuit's terms, `(1, [1])` and `(−1, [0, …, 0])` of degree 7, the row reads `(M₁ z) − (M₀ z)^7 = z_{17+i} − L_i(z)`, since `0^7 = 0` (read, `Implementation/CCS/Computation/Poseidon2.lean`).
- **Offsets.** The S-box columns and the first free column move from `1 + 16` to `1 + 32`.
- **Sizes.** 166 rows and 183 columns fit 256, so `ℓn = ℓz = 8` and `m = 512` stay, and the proof stays 9760 bytes (inferred and rechecked in review; the emitter prints them). DR-010's one-element layout later made them `m = 256` and 9264 bytes, v1's ring Φ_43 made the proof 7632 bytes, and DR-015's step 6448 bytes (Lean's emitter).

### 10. Rust

After Lean and the vectors, as AGENTS.md requires:

- the public state in the verifier and the prover;
- a run object with `start(z0)`, `extend(private inputs)` and `finish()`, which returns the package;
- `verify_run` in the verifier-only build, with the decider key;
- a step builder modelled on SuperNeo's `ApplicationBuilder` (affine and product constraints, an input and output state, an `execute` that computes the assignment);
- the Poseidon2 circuit of item 9 built through it, replacing the `todo!()` in `circuits::poseidon2`.

## Security

The knowledge error is unchanged. Π_CCS keeps its `ℓn` rounds and its degree, which comes from the terms only; Π_NC keeps its `ℓz` rounds; the fold keeps its `2 + 2s` rows and its degree. So `V1KnowledgeErrors`, the binding threshold below `3/2^121` and the 120-bit target of DR-012 hold as before (inferred, from the inputs of those counts; Lean re-proves the targets on the new verifier). DR-013's assumption is stated for the actual verifier, which now absorbs the state. Since DR-015 the public term enters the merged sum-check's final check, and Lean proves `V1KnowledgeErrors` (`2^−120.74`), `V1StepTreeSS` and `V1BindKnowledge` (threshold about `2^−119.86`) on that step with the public state.

## Alternatives not taken

| Option | Why not |
|---|---|
| Fold `x` into the accumulator, as Nova does | It changes the fold's rows and the accumulator's layout; v1 has no recursion that would read it. |
| One public input, a hash of the state | It adds a Poseidon2 hash to every step's circuit to save the verifier a few hundred cell evaluations at `w = 16`. |
| Zero the public slots of the witness | It changes the encoding and the prover, and soundness comes from removing the cells, not the slots. |
| Keep the old verifier next to a public one | `w = 0` is the old verifier, so a second one would be a parallel copy. |

## What Lean proves before Rust uses it

1. The bridge: for `z_0 = 1`, `MLE[M^x z](u) = MLE[M^priv z](u) + P(u)`, and `C_x` holds for `z` exactly when the CCS holds for `z` with `z_P = x`.
2. Π_CCS with a public state, then Π_NC: complete, and sound on grids, on trees and by counting, into the relation "the commitment opens to a witness of norm at most `b − 1` whose decoding, with `z_P = x`, satisfies the CCS". At `w = 0` it is DR-010's front end.
3. One step with a public state, complete and sound, and the targets `V1StepTreeSS` and `V1BindKnowledge` on it.
4. The executable step: `fsVerify` with the state accepts exactly the proofs the spec accepts; the honest prover is accepted; the reject reasons; `pgl/pp` binds the CCS together with `w`.
5. The run: `verifyRun` accepts every honest linked run of at most 64 steps with its own `n` and final state, and it accepts exactly when items 1 to 4 of decision 7 hold.
6. The golden circuit of item 9 is sound and complete for the permutation.

Not proved, as before: Fiat–Shamir for the non-interactive step (DR-013); anything probabilistic about runs of several folds; and, new, a run-level extraction that carries the states, since the deterministic chain (`V1FoldChain`) has no CCS instance. Since DR-018 (2026-11-06) `V1Knowledge` extracts from an IVC adversary the application's witnesses of a run from `z_0` to `z_n`, a collision of the state hash or a Module-SIS solution, with at most an `n ε` share of its tapes and coins accepted without one, under DR-018's Assumption 1, a named hypothesis.

## Consequences

- DR-010's "Public inputs stay out of scope" and its Open item are replaced by this record.
- DR-008's statement table gains `pgl/state`, absorbed when `w > 0`.
- The vectors with `w = 0` keep their bytes. New cases: a linked run in `vectors/run/`, a public step and its reject cases (`x` changed, a public value moved into the witness) in `vectors/fs/`, link rejects for `verifyRun`, and the golden hash chain.
- The Python checkers add `P_l(u)`, remove the public cells from the claim rows and the final check, and check the links.

## Verification

- **Review, 2026-10-27.** An independent review tried to break the draft. It found the core change sound against the Lean definitions: the bridge through `C_x`, removing the public cells rather than zeroing slots, the fold that never sees `x`, and `x` absorbed before `ccs/tau`. It found four gaps, all fixed above: `verifyRun` did not bind the number of steps; the public cells were not tied to `pgl/pp`; `w` placed after the sizes would make `ccsWords` collide; and `2w < M` was missing.
- **Lean, items 1 to 5, 2026-10-27.** All proved, with the axioms `propext`, `Classical.choice` and `Quot.sound` only and no named assumption (`formal/STATUS.md`):
  - item 1, `CCSPublicBridge`;
  - items 2 and 3, `MergedFrontEndComplete`, `MergedFrontEndTree`, `CCSHonestWitness`, `V1StepTreeSS` and `V1BindKnowledge`, quantified over the public columns and values, re-proved on DR-015's step on 2026-10-28;
  - item 4, `PublicStateIsSpec`, `MergedHonestProver`, `FSVerifyAccepts`, `FSRejectReason`, `FSCompleteHonest` and `PPBindsSetup`;
  - item 5, `VerifyRunComplete` (and `V1VerifyRunComplete` at `T = 336`, `L = 64`), `VerifyRunAccepts`, `VerifyRunRejectReason`, `VerifyRunEmpty` and `RunPackageRoundTrip`. The decider key carries `2w < M` as a proof field, `DeciderKey.two_w_lt`, so a key without a column for every state coordinate cannot be built.
- **`w = 0` is byte for byte the old step (measured).** After the executable layer took the state, every emitter rewrote its files and all 21 match `vectors/MANIFEST.sha256` as committed before this record.
- **Lean, item 6, 2026-10-27.** Proved with the same axioms: `Poseidon2CCS` and `Poseidon2CircuitV1`, restated on the chain circuit through `inOf` and `outOf` (soundness needs `4 ∣ w`, not `2w < M`: an output column past `M` reads 0 in its row, which then forces that output to 0), and `Poseidon2ChainRun`, the run verifier on the honest package of a chain of up to 64 steps.
- **The golden vector, 2026-10-27 (measured).** `pgl-golden` writes the linked run of 3 steps, its 279,368-byte package (167,288 bytes after DR-010's one-element layout, 138,536 bytes on Φ_43 at κ = 29, 134,984 bytes on DR-015's step) and `verifyRun`'s verdict, and `run_reject.json`'s seven package edits, each with its reason. `vectors/golden_check.py` checks the chain against Python's own permutation, decodes the package, and mirrors the run verifier. Eight planted mistakes each make it fail: a state word, `z0`, a public cell's value, the `pgl/state` absorb removed or left out of the pattern, `P_l(u)` dropped, the public cells kept in the claim rows, and `w` left out of the CCS's words. Every other vector family keeps its bytes.
- **The small vectors, 2026-10-27 (measured).** On `stateCCS`, an R1CS of state width 1 whose every matrix has a public and a private cell: `fs/` gains an honest step with a state, `state_changed` and `public_in_claims` (the claims of the whole matrices, which a verifier without `P_l(u)` accepts); `run/` gains a linked run of 3 steps with its package, the empty run, and `run_reject.json`'s nine cases, every reason among them. Every existing case keeps its line byte for byte. Six planted mistakes in the checkers (a state word, `P_l(u)` dropped for one matrix, `pgl/state` after `ccs/tau`, the public cells kept in one matrix's claim rows, no final-state check, no length check) each make `fs_check.py` or `run_check.py` fail.
- **Rust, item 10, 2026-10-27 (measured).** `crates/` has the public state in the step's prover and verifier, the run object (`Run::start`, `extend`, `finish`), `verify_run` with the decider key in the verifier-only build (both wasm targets), and the step builder (`StepBuilder` with the row kinds `R1cs` and `Pow7`), through which `circuits::poseidon2::circuit()` matches Lean's golden circuit cell for cell. Rust reproduces every vector family byte for byte, the golden package included, and gives every case of both `run_reject.json` files its reason. 55 tests pass. One test runs a caller's whole path: a step built with the builder, a run of three steps, and its package accepted by `verify_run`. `verify_run` takes 66 ms on the golden package (release build, one core of an Apple M5 Pro, median of 9 runs), and 38.8 ms on its 167,288-byte package after DR-010's one-element layout (56 tests pass). On Φ_43 at κ = 29 it takes 37.2 ms on the 138,536-byte package, against 44.9 ms for the earlier ring's package measured alternately on the same loaded machine (`crates/DESIGN-HISTORY.md`). On DR-015's step it takes 19.8 ms on the 134,984-byte package, against 25.8 ms for DR-010's step on its 138,536-byte package, measured alternately (release build, one core, medians of 7 processes of 9 calls, 2026-10-28; `crates/DESIGN-HISTORY.md`); 54 tests pass and 6 are ignored.
- **At v1's full size (computed and inferred).** A package of 64 steps at `w = 0` is 2,819,723,272 bytes on DR-015's step (2,820,116,488 at DR-010's; 2.626 GiB either way, computed then by `recursion_costs.py`, which priced the run package until 2026-11-15), almost all of it the final witness, `2^23 · 42 · 8 = 2,818,572,288` bytes (3.375 GiB at the earlier ring, 6.75 GiB before DR-010's one-element layout). Everything in `verify_run` but the step verifiers grows with `m` and the circuit's rows, 32,768 times the golden vector's. On DR-015's step the final check is 87% of the 19.8 ms on golden (measured, `sample` profile), so about 9 minutes on one core (inferred from the golden timing). At DR-010's step the opening and the rows took 33.3 of 37.2 ms, about 18 minutes (about 19 at the earlier ring, 33 before the layout). This belongs with HANDOFF's open item on full-size proving.

## Open

- **Several fresh instances.** With `x` a parameter of the verifier, `k > 1` would force every fresh instance of a fold to share one `x` (read, `StepAcceptsFor`, `Spec/Folding/V1/Step.lean`). v1 has `k = 1`.
- **The wire framing** of the package, the verifier key and the decider key, with the wire-format record. Since DR-018's Phase 8a (2026-11-06) the run package is deleted. Kind 5, which DR-017 proposed for it, is the IVC's final proof, with the 5-byte header (DR-017, Status; `SPEC.md`, section 4.6). The framing of the verifier key and the decider key stays open, since DR-017 is proposed and not accepted.
- **A light step verifier.** One step's verifier needs the public cells and `pgl/pp`. Without the whole CCS it cannot check that they belong together, so it must trust its key, as the verifier key's `pgl/pp` is trusted today. Hashing the private cells and the public cells as two parts of `pgl/pp` would let a light client check its public cells; it changes `pgl/pp` for `w > 0` only (inferred, found in review).
