# DR-018: A recursive verifier, HyperNova style, proved in Lean first

Status: **Accepted** by the owner, 2026-11-01, as proposed the same day ("Accept and start"), with the three choices under "What the owner decided". The owner asked for recursion before the audit, so that one audit covers it: "we need to add it now. audit requires it. we dont want to have to pay again for another audit." It reverses DR-002's "no recursion circuit" and the scope DR-014 took on 2026-10-26; Phase 8 amends both. Phase 0 kept R1CS the same day (item 4). Phase 1 stated the construction and every target in Lean on 2026-11-02 ("Phase 1: the Lean statements"), and amends items 2 and 5. Reviewed adversarially the same day by two models, which proved four errors in the first statements and argued a fifth; all five are applied ("Phase 1: the Lean statements", "The review"). Phase 2 ported the circuit framework to R1CS rows and re-proved Poseidon2's permutation in it the same day ("Phase 2: the circuit framework"). Phase 3 runs in five units; 3a, composition and the first gadgets, 3b, the sampler of `C`, 3c, arithmetic in `E` and the sponge, 3d-i, the sum-check over `E`, 3d-ii, products in the ring, 3e-i, the merged verifier's check, 3e-ii, the fold, and 3e-iii, the gadgets' vectors, landed the same day ("Phase 3: the gadgets"). Phase 4 runs in six units; 4a, the transcript, 4b, the verifier, and 4c-i, the shared digest and the cap, landed the same day, 4c-ii, `F'` as one circuit, 4c-iii, its CCS and layout, and 4d, v1's instance, on 2026-11-03, which completes the phase ("Phase 4: the verifier circuit"). Phase 5 runs in two units, 5a, knowledge soundness, and 5b, completeness, both on 2026-11-03, which completes the phase ("Phase 5: the IVC theorems"). Phase 6 runs in two units; 6a, the witness as data, on 2026-11-04, and 6b, the package, on 2026-11-05, which completes the phase. 6a moves IVC runs to Phase 7, since Lean's prover cannot compute them at `2^19` ("Phase 6: the package"). Phase 7 runs in five units; 7a, the loader, and 7b, the IVC prover and verifier, on 2026-11-05, and 7c, the IVC vectors and a Python IVC verifier, and 7d, fuzzing, on 2026-11-06 ("Phase 7: the Rust driver"). Deleting `verify_run` and the run package moves from 7d to Phase 8, since it amends the same documents. Phase 8 runs in three units; 8a, the deletion, and 8b, the amendments, on 2026-11-06 ("Phase 8: the deletion and the amendments"). Phase 9 runs in five units, 9a to 9e, all on 2026-11-08. Lean emits `F'` without an application, and Rust attaches the application a user builds ("Phase 9: the generic `F'`"). **Amended by DR-020**, 2026-11-10, on the owner's new instruction ("we need the refresh so we dont have a 64 fold cap limit"), which reverses item 6 and the owner's decision 2: the IVC's state has two slots, one for each of two step circuits that Lean emits, `F'` and the refresh circuit, and the cap of 64 folds bounds a slot's depth, after which DR-020's refresh fold starts the slot again at depth 0. A run has no cap. Lean proves the IVC complete for every run length and knowledge sound under (A1), with one `ε` for the fold verifier over both folds and Module-SIS solutions at 145,880,448 (`V1Complete`, `V1Knowledge`). The final proof carries both slots' witnesses (DR-017, as DR-020 amends it). Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: v1's field is `q = 2^64 − 59` and its ring `F_q[X]/(X^64 + 1)`, with κ = 18 and `T = 128`, and `F'`'s gadgets follow. The sampler of `C = [−2, 2]^64` reads each coefficient mod 5, in 79 rows (Lean `chalFC_sized`). The canonical decomposition is for `q`, ring products are in `F_q[X]/(X^64 + 1)`, and Poseidon2's S-box `x^3` is one row. An accumulator that has taken `k` light folds is extracted at `foldOut + (64 − k) · 128` with `foldOut = 8192`, and a slot at depth `d` at `32,767 + (64 − d) · 128`. Module-SIS solutions are at 41,942,016 (`V1BoundedChain`), and the final check after `k` folds is at `k · 128 ≤ 8192` (`V1RunDecide`). Witness and final proof cost 512 bytes per position, and the final proof is 443,995,541 bytes after 66 steps at `2^20` (`vectors/ivc/ivc_v1.json`). `F'` at `2^20` has 148,409 columns and 149,201 rows (Lean `fprimeOn_v1_sized`). **Amended by DR-023**, 2026-11-14: the sampler of `C` is SuperNeo's wide reduction on 5 squeezed elements, 628 rows over 616 columns (Lean `drawFC_sized`), sound and complete for `challengeOfDraw` (`drawFC_sound`, `wide_complete`). Its witness program uses a new expression, `Expr.ofLimbs` (tag 8). `F'` at `2^20` has 128,017 columns and 128,089 rows, and the refresh circuit 588,044 and 589,443 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). The final proof is 384,135,573 bytes after 66 steps at `2^20` (`vectors/ivc/ivc_v1.json`). **Amended by DR-024 and DR-025**, 2026-11-14: a refresh has 14 children, so a slot at depth `d` is extracted at `16,383 + (64 − d) · 128` and Module-SIS solutions are at 25,164,800 (Lean `V1BoundedChain`), and Poseidon2 has 43 partial rounds, one row more per permutation. `F'` at `2^20` has 128,594 columns and 128,666 rows, and the refresh circuit 559,103 and 560,490 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). The final proof is 368,762,261 bytes after 66 steps at `2^20` (measured, `vectors/ivc/ivc_v1.json`). **Amended by DR-026**, 2026-11-14: `F'`'s rows and every block's are `a · b · b + s^7 = c`, with 4 matrices and degree 7, and Poseidon2 is `x^7` with 8 + 22 rounds, 150 rows per permutation. The light verifier in `F'` makes 278 Poseidon2 calls at `2^20`. `F'` at `2^20` has 135,291 columns and 135,363 rows, and the refresh circuit 553,586 and 554,973 (Lean `fprimeOn_v1_sized`, `refreshOn_v1_sized`). A block's first row and own column are 135,371 and 140,619 in `F'` and 554,981 and 583,362 in the refresh circuit, and a block fits with at most 465,214 own columns and 493,595 rows (Lean `v1Fits_iff_20`). v1's largest size is `2^22`. Lean covers `ℓ₁` from 20 to 22 for `F'` and the IVC and from 18 to 22 for the refresh circuit (Lean `FPrimeV1`, `RefreshCircuitV1`, `V1Knowledge`). The final proof is 370,891,925 bytes after 66 steps at `2^20` (measured, `vectors/ivc/ivc_v1.json`). **Amended by DR-027**, 2026-11-18: v1's fold verifier is DR-027's stacked step, and the owner dropped DR-020's refresh from v1 on 2026-11-17 (DR-027, "Dropping the refresh"). The IVC has one slot and one step circuit, `F'`, and item 6's cap is back: an accumulator takes at most 64 folds, and a run of `n` steps takes `n` (item 1), so a run has at most 64 steps. `F'`'s guard does what Phase 4c's cap did: for `i ≠ 0` it checks the fold index `i − 1` below `L = 64 = 2^6`, in 10 rows (Lean `stackGuardFC`, `StackFPrimeCircuit`; DR-027, section 9). `F'` runs the stacked verifier, which rebuilds `G` from its generators and checks `λ⃗`. From `2^20` to `2^22` `F'` has `94,148 + 434(ℓ₁ − 20)` rows and `94,077 + 434(ℓ₁ − 20)` own columns, 94,148 and 94,077 at `2^20` against 135,363 and 135,291 (Lean `StackFPrimeV1`), and at `2^20` a block fits with at most 951,053 own columns and 954,420 rows, against 465,214 and 493,595 (Lean `v1StackFits_room`). Lean proves the IVC complete for every valid run of at most 64 steps (`V1StackComplete`) and knowledge sound under (A1) at the stacked light chain's bounds, `foldOut + (64 − k) · 128` after `k` folds with `foldOut = 8192`, with Module-SIS solutions at 16,777,216 (`V1StackKnowledge`, `V1StackFoldChain`). `V1StackKnowledge` takes `V1Knowledge`'s place, and `V1StackComplete` `V1Complete`'s. The final proof carries `U_n` and one witness, wire kind 9 (DR-017, as DR-027 amends it). **Amended by DR-028**, 2026-11-19: a final proof can also be compressed, and the compressed final verifier runs each run's last fold as `verify` does and then one Akita argument over the folds' outputs in place of every run's final check, for several runs at once (`SPEC.md` Algorithm 6; Lean `StackFinalSound`, `StackFinalRealSound` and `StackFinalComplete`).

The record marks where its claims come from. "Read" means a cited source or the code says it. "Computed" means a script in `paper/checks/` asserts it. "Inferred" means this record derives it and nothing checks it. "Guess" means an estimate with no derivation.

## Problem

v1's run verifier replays every step natively, and a run package carries every step's proof (DR-014, `verifyRun` in `formal/ProtogaLattice/Exec/Run/Verify.lean:221`). HyperNova-style recursion moves that check into the steps. Each step's circuit runs the application's step `F` and also the verifier of the previous step's fold. The last step's proof then covers the whole run, and anyone who holds it can add a step without the history.

What v1 already has for this (read):

- **A circuit-friendly transcript.** DR-008 chose Poseidon2 over `F_q` so that a recursive circuit checks the same proofs.
- **Poseidon2's permutation as a CCS.** `Poseidon2CCS` (`formal/tests/Exec/ExecGolden.lean:46`) proves that its rows hold exactly when the output is the permutation of the input.
- **A cost estimate.** One fold inside a circuit takes 518 Poseidon2 permutations, 310,800 R1CS constraints, plus 8,653 constraints for 65 ring products and 834 products in `E` (computed, `paper/recursion-costs.md`, `recursion_costs.py`).
- **Extraction over 64 folds.** `MergedChainExtraction` and `V1FoldChain` extract backwards over a run with every bound at most 115,605,504 ≈ 2^26.78, inside DR-012's MSIS target. This is the paper's Corollary 1 done in full.

What v1 does not have (read):

- **No proof that a CCS encodes the verifier.** Only the permutation is proved. The sponge, its tags, the challenge samplers, `E` and ring arithmetic, the sum-check's final value, the fold and the digests have no circuit and no proof.
- **No IVC theorem.** The run's extraction does not link the states. Each node of the extraction tree carries its own `x` (`formal/ProtogaLattice/Protocols/Merged/Chain.lean:54`; DR-014; TRUST.md, section 4).
- **No proved Fiat–Shamir step.** DR-013 names it as an assumption, and Lean has no statement of it.

The paper states no IVC theorem. It mentions IVC only in its introduction, and it sketches Corollary 1 (read, `docs/ProtogaLattice-...md`, lines 42 and 366–380).

## What SuperNeo built

SuperNeo (Apache-2.0) has a HyperNova-style recursive verifier over Goldilocks, with Lean proofs. Paths are in `/Volumes/WD_BLACK/develop/nightstream-fprime-9e59fd5` (local, read).

- **Lean defines the step circuit and exports it.** `formal/nightstream-fprime` builds the augmented circuit from proved gadgets and emits it as a 50 MB JSON package. Rust loads the package, splices in the application and proves it (`FPRIME_LEAN_ARCHITECTURE_SPEC.md:190-211`).
- **Every gadget is proved in both directions.** The DSL `Circuit/Basic.lean:391` (`FormalCircuit`) bundles soundness (rows imply the spec) and completeness (the spec gives rows). The gadgets cover Poseidon2, the duplex sponge, a sum-check chain over the quadratic extension, `eq`, polynomial evaluation, 64-bit decomposition and its challenge sampler.
- **The step circuit is proved to encode its native verifier.** `selectedRowsAndPublic_imply_step` (`Export/Stage1/ActualPiDECOutput.lean:166`) gives HyperNova's augmented transition, instantiated with the native verifier.
- **IVC soundness follows HyperNova Appendix H.3, Lemma 18.** `history_failure_le` (`Export/Stage1/HyperNovaVisitedSecurity.lean:388`) bounds the chance of acceptance without a valid history by a sum over the steps. The fold's knowledge soundness is a premise (`Assumption1`), and hash collisions are named events. No axiom beyond the standard three, per its axiom audit.
- **Its own limit.** The bound "is useful only for a depth of one or two folds, and it gives no concrete security for long chains" (`formal/nightstream-fprime/SECURITY_MODEL.md:407-417`).
- **Its size.** The verifier is 998,647 of 1,004,131 rows for its reference application. Poseidon2 is about 84% of them, mostly hashing a 27,819-word state (SPEC.md:117 and the package manifest).
- **Toolchain at the time of the comparison.** Both projects used Lean v4.35.0 and Mathlib `56a005855e` (`lean-toolchain`, `lake-manifest.json`).

Its transcript does not absorb the circuit's structure or the running instance before the first challenge. Its security notes record that as a gap (`formal/nightstream-fprime/SECURITY_MODEL.md:335-350`, read).

## Decision

This record's Lemma 17 names the local reverse-extraction result, formalized as `IVCLemma17`. It adapts HyperNova Appendix H.3, Lemma 18 (knowledge soundness). The paper's Lemma 17 proves completeness.

### 1. The construction

v1 takes HyperNova's Construction 2 (`docs/HyperNova.pdf.md:524-582`, read) over its own step, for at most 64 steps. Amended by DR-020, 2026-11-10: over two step circuits on two slots, for any number of steps. Amended by DR-027, 2026-11-18: over DR-027's stacked step in one slot, for at most 64 steps.

- **The IVC state** after step `i` is `(pp, i, z_0, z_i, U_i)`, where `U_i` is the running accumulator, HyperNova's name for it. Its hash is `h_i = H(pp, i, z_0, z_i, acc/digest(U_i))`, 4 field elements.
- **The augmented circuit `F'`** takes `z_i`, `U_i`, the previous fresh instance `u_i`, the fold proof `π_i` and the application's private input `ω_i` as advice. It checks one of two cases:
  - **The base case,** `i = 0`: `z_i = z_0`, and `U_1` is the empty accumulator.
  - **A later step:** `u_i`'s output state equals `h_i`, and v1's step verifier accepts `π_i`, folding `u_i` into `U_i` to give `U_{i+1}`.
- In both cases `F'` checks that `ω_i` is valid at `z_i` and `z_{i+1} = F(z_i, ω_i)`, and outputs `h_{i+1}`. (Validity since Phase 9a, 2026-11-08. At v1 every witness is valid. Since 9b the application's block of rows checks both, and a witness is valid when the block's rows hold.)
- **The fresh instance** is v1's `(cm, x)` with DR-014's state width `w = 4`. Its state is `s_in = h_i` and `s_out = h_{i+1}`.
- **The final proof** is `(n, z_0, z_n, U_n, u_n, π_n)` and the witness of `U_{n+1}`. The verifier checks that `u_n`'s output state is `h_n`. It runs v1's native step verifier on `(U_n, u_n, π_n)` to get `U_{n+1}`, then runs v1's final check (`stepDecide`, `formal/ProtogaLattice/Exec/Run/Decide.lean:55`) on `U_{n+1}` and its witness. The base step folds nothing, steps 1 to `n − 1` each fold once inside the circuit, and the final proof folds once more. So a run of `n` steps takes `n` folds, and `n ≤ 64`. Since DR-020 the folds go into two slots, each refreshed at depth 64, so `n` has no cap. Since DR-027 (2026-11-18) they go into one slot with no refresh, so `n ≤ 64` again, and the native step verifier and final check are the stacked ones (`StackFSVerifyAccepts`, `StackDecideIff`).
- **The final proof replaces DR-014's run package and `verify_run`.** The per-step bundles go. The native step verifier and the final check stay, since the final proof uses both and the circuit encodes the first.

### 2. The statement stays bound before the first challenge

Fiat–Shamir with the hash inside the circuit has known breaks. Khovratovich, Rothblum and Soukhanov forge proofs when the circuit can compute the hash and the prover fixes a transcript before the statement is bound (ePrint 2025/118, read). Fenzi extends the attack to any protocol that lets a prover prepare an accepting transcript first. His proved defence is to hash the statement's constraint system, not the program that generates it (ePrint 2026/1838, Theorem 5.5, read).

v1's transcript already absorbs `pgl/pp`, `pgl/index`, `acc/digest`, `fresh/cm` and `pgl/state` before its first challenge (`formal/ProtogaLattice/Exec/FiatShamir/Step.lean:47-67`, read). `F'` keeps this order. `pp`'s digest covers `F'` (Phase 1, read): `ppDigest` hashes `ccsWords`, which lists every field of the CCS, its shape, its terms, every cell of every matrix and its state width (`formal/ProtogaLattice/Foundations/Ring/Rq/Setup.lean:81-86`). The encoding is injective (`ccsWords_injective`), and two setups with one digest are the same seed, `κ`, `m` and CCS, or the sponge collides (`ppDigest_binds`, `formal/ProtogaLattice/Implementation/Transcript/FiatShamir/Seeded.lean:272`, the target `PPBindsSetup`). That needs every word below `q`. `F'`'s are: its rows and columns are at most `2^23`, and its cell counts and values lie below `q` (inferred).

- **`pp` cannot be a constant of `F'`.** `pp` hashes `F'`, so `F'` cannot contain `pp`. `pp` is `F'`'s advice, in `h_i` and in the statement its fold verifier absorbs, as Construction 2's `vk` is. The final verifier checks `h_n` with the `pp` it holds. The reverse extraction then finds the advice equal to `pp` or a collision of the state hash (Phase 1, `Input.key`).
- **Step `i + 1` recomputes the challenges of fold `i` only.** Fold `i`'s commitments were fixed before those challenges existed, and step `i + 1`'s own trace is committed before any of its own challenges exist. The basic self-reference of the attack does not carry over. No proof covers this, so it is an argument, not a result (inferred).

### 3. Lean defines the circuit and proves it

- **Port SuperNeo's `FormalCircuit` DSL** (`Circuit/*`, 1,499 lines) into `formal/ProtogaLattice/Implementation/Circuits/`, with R1CS rows in place of its constraints of any degree. Prove a bridge from its rows to v1's `CCS` rows (Phase 2, done).
- **Prove each gadget sound and complete against v1's executable spec.** Port the gadgets that fit: Poseidon2 and the duplex sponge with v1's round constants and tags, the sum-check chain, `eq`, Horner evaluation and 64-bit decomposition. Write the rest: products in `F_q[X]/(Φ_43)`, the sampler of `C = [−4, 4]^42` (each coefficient from a field element mod 9), the merged sum-check's final value, the fold, and the accumulator digest.
- **Prove the verifier circuit.** Its rows hold exactly when `fsVerify` accepts and the output is `stepOut` (`Exec/FiatShamir/Step.lean:271`, `Implementation/Folding/Merged/Computation/Verifier.lean`).
- **Prove `F'`.** Its rows hold exactly when HyperNova's augmented transition holds, with v1's verifier as the fold verifier. Port SuperNeo's `Spec/HyperNova/Construction2/Paper.lean`, which is generic in the key, state, instances, proof and hash.
- **Lean generates the recursive circuit; Rust loads it** (the owner, 2026-11-03: "Lean will prove the circuits so we eventually want to generate the recursive circuits (not the custom from the frontend) from Lean so we dont need to reimplemnt this in Rust"). This replaces the earlier plan, in which Rust rebuilt `F'` from a verifier over two backends and matched Lean's digest; that would have kept two implementations of one circuit. As in SuperNeo (`FPRIME_LEAN_ARCHITECTURE_SPEC.md`, section 9), Lean emits one package with everything Rust's prover needs:
  - the fixed parameters and schema;
  - the public-input and witness layouts;
  - the sparse matrices of `F'`'s recursive part;
  - the interface where the frontend's application circuit attaches;
  - a canonical witness-generation program.

  Rust loads the package, runs the witness program on each step's inputs, appends the application's rows, and proves. (Phases 6b to 7e built the package with an application inside it; Phase 9 builds it as this item says.) It does not rebuild any recursive gadget. The witness program is not trusted for soundness: `F'`'s rows check every value it writes, so a wrong witness only makes the honest prover fail. The verifier binds the package's identity through `pp`'s digest, which already covers the whole CCS (`ppDigest`, Phase 1).

### 4. The constraint system stays R1CS

Phase 0 priced both shapes on 2026-11-01, before any circuit was written (`paper/recursion-costs.md`, "DR-018's augmented circuit"). v1's CCS is square, so a step's size is set by its columns, and `F` gets what `F'` leaves.

- **R1CS, v1's shape** (`s = 3`, sum-check degree 4). Each Poseidon2 S-box takes 4 rows. `F'` takes 333,478 rows and 337,512 columns at `2^19`, and leaves 186,776 columns for `F`. At `2^23` it leaves 8,048,432 (computed). Every proved parameter stays: `V1BindShape` (`s ≤ 3`, `ℓ₁ ≤ 23`, `formal/tests/V1/Binding.lean:280`), the claim layout `t = 3`, and the error budget, `2^−120.94` at `2^19` (computed). The proof is 7,984 bytes at `2^19`.
- **A degree-7 term** (`s = 4`). Each S-box takes 1 row. `F'` fits at `2^17` but leaves only 15,884 columns. Room like R1CS's at `2^19` takes `2^18`, with 146,432 columns (computed). So for a useful `F` it halves the step, not quarters it. `F'` shrinks by a factor of 2.9, not 4, since the challenges of `C`, the products and the advice do not shrink with the S-boxes. It pays with a proof 35% larger (10,752 bytes against 7,984), a step error of `2^−120.35`, and new proofs of `V1BindShape` and the claim layout at `s = 4`.
- **The prover is linear in the step** (measured). On the memory example's R1CS chain (`crates/protogalattice/examples/memory/`), on all cores of an Apple M5 Pro and on main after the prover changes of 2026-11-02, a step takes 5.46 s at `2^19` and 22.01 s at `2^21`, 4.0 times as long, and the final check 2.21 s and 8.94 s (measured by the prover session). So a run of 64 steps at `2^19` takes about 6 minutes (inferred, 64 · 5.46 s = 349 s). On one core, before those changes, a step took 25.7, 104.2 and 420.6 s at `2^17`, `2^19` and `2^21`, and a two-step run peaked at 131, 508 and 1,744 MiB (measured in Phase 0). No single-core time has been measured since. The decision below compares the two shapes by the factor between them, which these times leave as it was. `F'`'s rows are denser than the chain's, since Poseidon2's linear layers put up to 16 cells in a row, and `crates/DESIGN-HISTORY.md` measured 27% more time at 64 cells per row (read). Phase 7 measures `F'` itself.

**Decision: R1CS.** The degree-7 shape would save a factor of 2 in memory and time (inferred from the linear prover), and spend it on re-proving what Lean has already proved, plus a larger proof and a thinner security margin. Nothing at `2^19` is a problem it alone solves: the run peaks at 508 MiB against the CPU prover's default budget of 8 GiB (`crates/DESIGN.md`, read), and halving 5.46 s a step crosses no limit v1 has.

**Superseded 2026-11-10 by DR-019.** A step no slower than SuperNeo's 1.70 s is a limit that halving the hash's rows crosses. DR-019 moves `F'` and applications to the row `a·b·b = c`, which keeps three matrices and every proved parameter. R1CS stays the row in the code until DR-019's unit 4 lands.

**Unit 4 landed on 2026-11-10.** `F'`'s CCS and every application's block have the row `a·b·b = c` and the terms `(1, [0, 1, 1])` and `(−1, [2])`. `F'` takes 189,984 rows and 193,512 columns before a block at `2^19` (Lean, `FPrimeV1`). Where this record says R1CS of `F'`, of a block or of `StepBuilder`, below and above, it describes the code before that day.

### 5. The security statement

**What Lean proves** (each stated in Phase 1, `formal/ProtogaLattice/Exec/IVC/Targets.lean`):

- `F'`'s rows hold exactly when the augmented transition holds (`FPrimeSound`, `FPrimeComplete`), for assignments with `1` in column `0`. `decodeC` puts `1` there whatever the witness holds (`formal/ProtogaLattice/Implementation/CCS/Computation/Field.lean:266`), so the soundness direction covers every extracted fresh witness.
- IVC completeness: the honest prover's final proof is accepted for every run of at most `L = 64` steps whose witnesses are valid along it (`V1IVCComplete`). Amended by DR-020, 2026-11-10: for every run of fewer than `q` steps, light folds below depth 64 and a refresh at 64. Amended by DR-027, 2026-11-18: for every valid run of at most 64 stacked steps in one slot (`V1StackComplete`).
- IVC knowledge soundness in Lemma 17's shape (`IVCLemma17`, with `V1CircuitSound`, `V1FinalCheckRelaxes` and `V1StateHashBinds` at v1). For every admitted adversary whose claims take at most `n` steps, `n` stages of efficient extractors leave at most an `n ε` share of its tapes and coins with an accepted claim and no valid extraction:

  `#{accepted ∧ the extraction returns no ω_0 … ω_{n−1} valid along the run with F^n(z_0) = z_n, no collision of the state hash and no Module-SIS solution} ≤ n ε · #tapes`

  `ε` is (A1)'s error for every admitted fold adversary, a uniform bound in place of HyperNova's per-stage `negl(λ)`. An accumulator that has taken `k` folds is extracted at `foldOut + (L − k) T (b − 1)`, since each fold extracted backwards adds `T (b − 1)`: `43008 = 2 · foldOut` at `k = 0`. Fresh witnesses are extracted at `b − 1 = 1` and Module-SIS solutions at `chainMSIS = 115,605,504`, `MergedChainExtraction`'s bounds. Amended by DR-020, 2026-11-10: a slot at depth `d` is extracted at `32,767 + (64 − d) · 336`, and Module-SIS solutions at `v1ChainMSIS` = 145,880,448 (`V1BoundedChain`, `V1Knowledge`). Amended by DR-027, 2026-11-18: one slot, an accumulator after `k` folds extracted at `8192 + (64 − k) · 128`, and Module-SIS solutions at 16,777,216 (`V1StackKnowledge`, `V1StackFoldChain`).
- Non-vacuity: one honest step with a witness valid at `z_0` is accepted and starts the reverse extraction, and the final check after `k ≤ 64` folds, at `k · 336`, implies the running relation at `21504 + (64 − k) · 336` (`V1IVCNonVacuous`).

**The assumptions:**

- **(A1)** v1's step, made non-interactive with Poseidon2, is knowledge sound, even against a prover whose circuit computes Poseidon2 and the commitment. This extends DR-013's assumption. It is the only hypothesis (`Assumption1`), over a uniform tape and extractor coins of finite types, with admission and efficiency as abstract predicates and Lemma 17's composition premise (`Closed`), as SuperNeo states it. Without efficiency it says nothing: an unbounded extractor can always output some short kernel vector, which is a valid break. Lean fixes the setup and `F`, as SuperNeo does; a prover that chooses `F` after `pp` is part of (A1)'s informal content.
- **(A2)** The state hash is collision resistant. In Lean a collision is an output of the extraction, not a hypothesis, as every extraction theorem here ends in an explicit alternative (`TRUST.md`, section 4). `V1StateHashBinds` turns it into a collision of DR-008's sponge on two different lists, or of the accumulator digest. That needs the iteration below `q`, which `FPrimeSound` asks of `F'`'s layout: the hash reads `i` as a field element, so `i` and `i + q` would hash alike.
- **(A3)** MSIS holds at the extracted bound, DR-012's assumption. In Lean it is the other output of the extraction, a Module-SIS solution at `chainMSIS`.
- **(A4)** The extractor runs in expected polynomial time. Lean has no model of running time, so this one is stated outside Lean.

**The limits we publish with it:**

- Lemma 17's rewinding gives no concrete security at 64 steps. SuperNeo's figures make its bound vacuous after one or two folds (read). The concrete claim at 64 steps rests on (A1) as a heuristic, as it does for Nova, HyperNova and SuperNeo.
- No paper proves IVC soundness for lattice folding with the hash inside the circuit. LatticeFold, Neo, SuperNeo and Cyclo claim IVC from generic compilers (read). Deo and Tremblay Thibault argue polynomial depth in the random-oracle model, for another construction, and their argument leaves the in-circuit hash out (ePrint 2026/1127, section 4, read).
- A proof in an idealized model, such as the osROM of ePrint 2025/1663, would give an additive bound over the steps. No such model exists for lattice folding, so that is research, not pre-audit work.

### 6. The cap stays at 64 folds

Recursion does not lift it. A run of `n` steps takes `n` folds (item 1), so a run is at most 64 steps. Lifting the cap needs DR-004's boot, whose sub-digit range proofs miss DR-012's 120-bit target (DR-004, read). The owner chose 64 on 2026-10-26 ("we dont need over 64 step limit").

**Reversed by DR-020**, 2026-11-10, on the owner's new instruction: "we need the refresh so we dont have a 64 fold cap limit". SuperNeo's refresh fold lifts the cap without DR-004's boot and meets the 120-bit target. The cap of 64 folds now bounds a slot's depth, and a run has no cap.

**Restored by DR-027**, 2026-11-18, on the owner's instruction of 2026-11-17: "no, 65 steps is enough, drop the refresh". v1 has one slot and no refresh, so a run is at most 64 steps, not 65, since the final proof makes a run's last fold. `F'`'s guard checks the fold index against `L = 64` (Lean `stackGuardFC`).

### 7. What we copy from SuperNeo

Each copied file gets a `NOTICE` entry and a header naming its source.

- **Lean, adopt:** `Spec/HyperNova/Construction2/Paper.lean`, `Spec/HyperNova/NonInteractiveMultiFold.lean`, `Spec/KnowledgeContract.lean`.
- **Lean, adapt:** `Circuit/*`; the Poseidon2, duplex and permutation gadgets (round constants and tags swapped); `Gadgets/SumCheck/FixedChain.lean`; `Gadgets/Multilinear/PointEquality.lean`; `Gadgets/Polynomial/Horner.lean`; `Gadgets/Range/CanonicalU64.lean`; the stages of Lemma 17's reverse extraction in `Export/Stage1/HyperNovaVisitedSecurity.lean`, made generic over the fold. Its proof over probability distributions is not copied, since Phase 5a proves Lemma 17 as a count.
- **Rust, adapt:** SuperNeo's package loader and witness-program interpreter; the driver skeleton in `crates/nightstream/src/lifecycle/{base,extend,step_inputs,complete,verify}.rs`; the mutation sweep in `tests/lifecycle_native/terminal_sweep.rs`. Its Rust circuit synthesis (`crates/neo-spartan/src/circuit/*`) is not adapted, since Rust no longer builds `F'`.
- **Not copied:** Π_DEC, the 16-claim running state, the trit encoding, the `Φ_81` ring rows, the wide sampler, and SuperNeo's layout and export layers (178,759 of its 280,710 Lean lines, read). None of these exist in v1.

## The plan

Lean comes first. Each phase is one pull request, stacked on the previous one, and ends in a check that CI reruns.

| Phase | Work | The check |
|---|---|---|
| 0 | Extend `recursion_costs.py` with `F'`'s rows in both shapes, and choose the shape (item 4). | The script asserts its figures; paper CI runs it. |
| 1 | Lean statements: the IVC relation over v1's step, `F'`'s spec, and every target theorem stated as a `def`. Confirm that `pp` covers `F'`. Adversarial review of this record and of the statements' non-vacuity. | `lake build --wfail`; the review's findings applied. |
| 2 | Port the DSL, and prove the bridge to v1's CCS rows. Re-prove Poseidon2's permutation in it. | The re-proof agrees with `Poseidon2CCS`. |
| 3 | The gadgets, each sound and complete. | Each target in `formal/STATUS.md` with only the standard axioms; a vector per gadget. |
| 4 | The verifier circuit, proved equal to `fsVerify` and `stepOut`. | Theorem and non-vacuity on the golden step. |
| 5 | `F'`, IVC completeness and IVC knowledge soundness with (A1)–(A4) as hypotheses. | Theorems, non-vacuity, `status.py --check`. |
| 6 | Lean emits `F'`'s package (matrices, layouts, the application interface, the witness program) and one transition's assignment. A Python checker re-runs the witness program and checks the rows. | `manifest.py`; the checker passes on the package; the package's digest is `pp`'s. |
| 7 | Rust: load the package, run the witness program, attach the application, the IVC prover (base, extend) and verifier. Emit IVC vectors, runs and final proofs, and verify them with a Python checker, a second implementation of the IVC verifier. Fuzz the final proof's decoder and the package loader. Measure memory and time from `2^19` to `2^23`. | The package's assignment byte for byte; the Python verifier accepts every run; fuzz CI; measurements in `crates/DESIGN-HISTORY.md`. |
| 8 | Delete DR-014's run package and the run verifier in Lean, Rust, the vectors and the checkers, keeping the step verifier, the final check and the decider key (moved from Phase 7 on 2026-11-06). Amend DR-002, DR-007, DR-008, DR-013, DR-014, SPEC (with a section on the final proof), TRUST, AUDIT, README and DESIGN. Review the whole stack adversarially. | `doc_names.py`, `spec.py`; the review's findings applied. |
| 9 | The generic `F'`: Lean's IVC takes an application as rows it checks, Lean emits `F'` without an application, one package per size from `2^19` to `2^23`, and Rust attaches the application a user builds with `StepBuilder`. A Poseidon2 application stays in Lean for the golden vectors only (added 2026-11-08). | `lake build --wfail` and the targets for any application's rows; Rust's assembly of Lean's Poseidon2 application equals Lean's, byte for byte; a Rust-built application proves and verifies. |

## Phase 1: the Lean statements

Added 2026-11-02. Three modules state the construction and every target. None proves anything yet; each target is a `def … : Prop` that a later phase proves, and `tests/` states it as a target then.

- **`formal/ProtogaLattice/Spec/IVC/Scheme/Construction2.lean` and `formal/ProtogaLattice/Spec/FPrime/Transition.lean`.** HyperNova's Construction 2 for one function, adapted from SuperNeo's `Spec/HyperNova/Construction2/Paper.lean`, which has `ℓ` functions and a program counter.
  - The scheme module also holds DR-018's final verifier (`Scheme.Accepts`), `Assumption1`, and Lemma 17's reverse extraction by stages (`Pending`, `Stage`, `Chain`, after SuperNeo's `HyperNovaVisitedSecurity.lean`).
  - It holds the statement `Scheme.KnowledgeSound`.
- **`formal/ProtogaLattice/Exec/IVC/V1.lean`.** The scheme over v1's step. NIFS.V is `fsVerify` on `(pp, k, U, cm, x)` after `k` folds, so the cap and DR-008's statement binding apply inside `F'` as they do natively.
  - It defines the state hash, the relations at the extraction's bounds, the executable final verifier `verify`, and the honest prover `prove`, built from `honestStep`.
  - `F'` is a CCS with a layout, an abstract reading of its assignment. Phase 4 supplies both. The key, `pp`'s 4 field elements, and the application's witness are field elements of fixed width, so one assignment can hold every input of the transition.
- **`formal/ProtogaLattice/Exec/IVC/Targets.lean`.** The targets.

| Target | What it says | Phase |
|---|---|---|
| `IVCLemma17` | Lemma 17's statement for every scheme, from `Assumption1`, `CircuitSound`, a final check that implies the running relation, and `Closed` | 5 |
| `V1CircuitSound` | `F'`'s soundness for its layout gives `CircuitSound` | 5 |
| `V1FinalCheckRelaxes` | The final check after `k ≤ L` folds implies the running relation at `γ k ≥ k T (b − 1)` | 5 |
| `V1StateHashBinds` | A collision of the state hash is a collision of DR-008's sponge or of the accumulator digest | 5 |
| `V1VerifyAccepts` | The executable final verifier is the scheme's `Accepts` | 5 |
| `V1IVCComplete` | The honest prover is accepted for every valid run of at most `L` steps (validity since 9a) | 5 |
| `V1IVCNonVacuous` | One honest step with a valid witness is accepted and starts the extraction | 5 |
| `V1FPrimeEncodes` | What Phase 4's `F'` must satisfy: state width 4, `FPrimeSound` and `FPrimeComplete` | 4 |

What stating them found (read, in the Lean above):

- **`pp` is `F'`'s advice, not the scheme's key.** A transition that hashed the scheme's own key could not be met by any circuit, since `F'` cannot hold `pp`. `F'`'s input carries a key, its hash and its fold verifier use it, and only the hash ties it to `pp` (item 2).
- **The iteration must stay below `q`.** The state hash reads `i` as a field element. Two preimages with iterations `i` and `i + q` would hash alike without any collision of Poseidon2, so `FPrimeSound` asks the layout to read `i + 1 < q`, and `V1StateHashBinds` needs both iterations below `q`.
- **Column 0 is not a gap.** Nothing in the step's relation fixes the constant column, but `decodeC` reads column `0` as `1` whatever the witness holds. So every extracted assignment has `z_0 = 1`, and `F'`'s soundness needs no row for it.
- **(A1) needs its efficiency predicate.** With every extractor allowed, (A1) would hold trivially, so the statement keeps admission and efficiency abstract, with Lemma 17's composition premise, as SuperNeo does (item 5).
- **The bound is `n ε`, with `ε` uniform.** SuperNeo bounds the failures by a sum of per-stage errors that refer to the stages its proof builds. A uniform `ε` keeps the stages out of the statement.

### The review

Two reviewers on different models, Claude and Codex, attacked the first statements independently, with Lean files that compile against them. Both proved findings 1 to 4 (a Lean proof with only the standard axioms each); the first also argued finding 5. Each is applied, and each attack file fails against the result.

1. **`FPrimeComplete` could not hold.** The key was a byte list and the application's witness any type. Every byte list gives a valid base transition, and no finite assignment can hold every byte list, so completeness was false and `V1IVCComplete` held vacuously. Fixed: the key is `Fin 4 → Fin q` and the witness `Fin ww → Fin q`.
2. **`V1StateHashBinds` was true without its hypotheses.** Its sponge collision ranged over any two lists, which a compressing sponge always has, and byte-list keys `[1]` and `[1, 0]` hashed alike with one sponge input. Fixed: it concludes a collision on the two inputs' own elements (`stateElems`), with the fixed-width key.
3. **The final check's premise was false at v1.** The final check's bound `n T (b − 1)` grows without limit in `n`, against one running bound, so v1's knowledge statement held vacuously. Fixed: v1's final check caps `n` at `L`, which `fsCheck` already enforces. `V1FinalCheckRelaxes` now has a six-line proof (checked, not committed: Phase 5 proves the targets).
4. **Empty coins made the bounds `0 ≤ 0`.** An extractor with coins of an empty type has no failures, so `Assumption1` and the conclusion held for every `ε`. Fixed: tapes and coins are nonempty.
5. **(A1) with one running bound on both sides was false for v1 (argued, not compiled).** One backward fold gives `W_0 = W(c) − c W_1`, so the extracted witness's bound exceeds the folded one's by `T (b − 1)`. Fixed: the running relation is indexed by the folds taken, at `foldOut + (L − k) T (b − 1)`.

Checked by the reviewers and found right: the honest prover's fold indices, base case, hash preimages and halves of the public state; `VerifyAccepts`; `V1CircuitSound` from `FPrimeSound`; and `IVCLemma17`'s invariants, which make it provable as stated, with at most `ε` more failures per stage.

## Phase 2: the circuit framework

Added 2026-11-02. Three modules in `formal/ProtogaLattice/Implementation/Circuits/` build circuits with proved meanings, compile them to v1's CCS, and re-prove Poseidon2's permutation as one.

- **`Basic.lean`**, adapted from SuperNeo's `Circuit/Basic.lean`. A constraint is an R1CS row `a · b = c` over linear forms. SuperNeo's are polynomials of any degree, which its 178,759-line layout and export layer lowers; v1's `F'` is R1CS (item 4), so the rows are already its rows.
  - A program threads the next free column, allocates columns for the prover's values and adds rows.
  - A subcircuit carried its own soundness until 3e-iii, which removed it: `andThen` now runs its two circuits' steps in turn, so a prover fills the columns batch by batch.
  - A `FormalCircuit` bundles a program with its meaning, its soundness and its completeness. Completeness here is the prover's own assignment, so later phases can also compute honest witnesses from it.
- **`R1CS.lean`**, the bridge. A program's rows compile to a CCS with three matrices and v1's R1CS terms, through the same sorted form (`Poseidon2.Form`) that Rust's builder writes and the pp digest hashes. `z` satisfies the compiled CCS exactly when every row holds at `z`, given `1` in column `0` (`CircuitR1CSBridge`).
- **`Poseidon2.lean`**, the permutation as a formal circuit. Each S-box takes 4 rows, `x²`, `x⁴`, `x⁶`, `x⁷`. The rounds and the run on values are `Implementation.CCS.Computation.Poseidon2`'s, reused over linear forms, so the existing proofs about them carry over.

| Target | What it says |
|---|---|
| `CircuitR1CSBridge` | A program's rows hold exactly when the compiled CCS holds |
| `Poseidon2Circuit` | The permutation's rows imply `permute`; the prover's assignment makes them hold and touches only its own columns |
| `Poseidon2R1CSStep` | The permutation as a step on a state, sound and complete |
| `Poseidon2Agrees` | The R1CS step and the existing degree-7 step (`Poseidon2CCS`) accept the same input and output states, exactly `(x, permute x)`: Phase 2's check |
| `Poseidon2R1CSv1` | At v1, 150 S-boxes, `4 · 150 = 600` rows for the permutation and `16` for the outputs, over 633 columns |

All five hold with only the standard axioms (`formal/STATUS.md`). The 600 rows per permutation are Phase 0's count (`recursion_costs.py`, its constant `PER_PERM` of 600), now proved of a circuit rather than estimated.

DR-019's unit 1 deleted `Poseidon2R1CSStep`, `Poseidon2Agrees` and `Poseidon2R1CSv1` on 2026-11-10, with the R1CS step that only they read. `CircuitR1CSBridge` and `Poseidon2Circuit` stay, and `FPrimeV1` states the 600 columns and 604 rows of the reference hash chain.

DR-019's unit 4 changed the row to `a·b·b = c` on 2026-11-10. `R1CS.lean` is `Bridge.lean`, `CircuitR1CSBridge` is `CircuitBridge` and states the terms, an S-box takes 2 rows and 2 columns (`Poseidon2Circuit`), and `FPrimeV1` states 300 columns and 304 rows for the reference hash chain.

Not ported yet: SuperNeo's straight-line and sequencing support (`Circuit/StraightLine.lean`, `Sequence.lean`), which composes completeness across many gadgets. Poseidon2 needs none, since one witness batch fills every S-box. Phase 3 ports it when gadgets compose.

## Phase 3: the gadgets

Phase 3 is the largest phase, so it lands in five units, each a pull request whose targets Lean proves; 3d lands as two and 3e as three. The gadgets' vectors land with the last unit, from one exporter.

| Unit | Gadgets | State |
|---|---|---|
| 3a | Composition (locality, `FormalCircuit.andThen`, a completeness precondition); a bit, an equality, a zero test, a selection; the canonical 64-bit decomposition | Done, 2026-11-02 |
| 3b | The residue mod 9 and the sampler of `C`'s coefficients (78 rows each); conditional equality for the base case | Done, 2026-11-02 |
| 3c | Arithmetic in `E`; the duplex sponge over the permutation, with DR-008's tags and layout; the accumulator digest and the state hash | Done, 2026-11-02 |
| 3d-i | One notion of locality for every gadget; Horner evaluation, the sum-check chain and `eq` over `E` | Done, 2026-11-02 |
| 3d-ii | Products in `F_q[X]/(Φ_43)`, by evaluation at `2N − 1` points | Done, 2026-11-02 |
| 3e-i | The merged verifier's check: the final value and the round chain from `γ² v_acc` | Done, 2026-11-02 |
| 3e-ii | The fold; the check's completeness | Done, 2026-11-02 |
| 3e-iii | One vector per gadget, from one exporter | Done, 2026-11-02 |

**3a.** `formal/ProtogaLattice/Exec/Circuit/{Basic,Field,Canonical}.lean`.
- **Composition.** A formal circuit now also proves locality: its rows read only the columns below its end. With it, `andThen` runs two circuits in sequence and keeps the first's rows holding while the second fills its columns. Completeness takes a precondition, so an assertion such as a bit check is complete only on bits. SuperNeo's sequencing layer does this with a prefix structure; one locality field is enough here.
- **The field gadgets** (`Field.lean`): a bit (1 row), an equality (1 row), a zero test from the hint `x^(q−2)` (2 rows), and a selection `y + b (x − y)` (1 row).
- **The canonical decomposition** (`Canonical.lean`, after SuperNeo's `CanonicalU64.lean`): 64 bits, an inverse hint and a flag, in 67 rows over 66 columns. The bits spell a number below `q`, and that number is the element's canonical value. That is what the sampler of `C` reads mod 9.
- **Targets** (`tests/Exec/ExecGadgets.lean`): `BitGadget`, `IsZeroGadget`, `SelectGadget`, `Canonical64` and `AndThenSequence`, all with only the standard axioms.

**3b.** `formal/ProtogaLattice/Implementation/Circuits/Gadgets/Sampler.lean` and `Field.lean`.
- **The residue mod 9.** From the decomposition's 64 bits, `S = Σ (2^i mod 9) b_i` is at most 285 and congruent to the bits' number mod 9. It splits as `9k + r` with `k` in 5 bits and `r` in 4, and the row `r₃ (r₀ + r₁ + r₂) = 0` keeps `r ≤ 8`, so `r = S mod 9`. That is 11 rows over 9 columns.
- **The sampler** (`coeffCircuit`) is the decomposition, then the residue, joined by `andThen`. Its rows give exactly `(val(x) mod 9) − 4`, the coefficient `challengeOfWords` reads from a squeezed element, in 78 rows over 75 columns. That is Phase 0's `C_COEFF`, now proved of a circuit. A challenge of `C` takes 42 of them.
- **Conditional equality** (`condEqCircuit`): `b · (x − y) = 0`, so `b = 0` or `x = y`, for the base case's check of `u_i`'s output state.
- **Targets:** `CoeffSampler` and `CondEqGadget`, both with only the standard axioms. Every row about a few bit columns is turned into an equation of natural numbers: it holds in `ZMod q`, and both sides are far below `q`.

**3c.** `formal/ProtogaLattice/Exec/Circuit/{Ext,Sponge}.lean`.
- **Products in `E`** (`eMul`): Karatsuba's 3 rows, equal to `Fq2.mul`. That is Phase 0's `E_MUL`.
- **The duplex sponge.** Its absorb and squeeze positions do not depend on the data, so the circuit runs `RoK.Duplex.addAt` and `RoK.Duplex.readAt` on linear forms. Where `absorbOne` and `squeezeOne` call the permutation, it calls Poseidon2's formal circuit, chained by `andThen`. The hash it gives, absorb then squeeze, equals `Duplex.hash Duplex.v1` under any tag (`SpongeHash`). The accumulator digest and the state hash are this hash; the transcript's interleaved absorbs and squeezes compose from the same two pieces in Phase 4.
- **The permutation's inputs** are now any forms whose values depend only on earlier columns, not only forms that name earlier columns. Inside the sponge each permutation's inputs are the previous one's outputs, and those depend only on its own columns (`permAt_local`). No statement of an earlier target changes.
- **Targets:** `EMulGadget` and `SpongeHash`, both with only the standard axioms. The sponge's row count, 600 per permutation call (151 calls for the accumulator digest), is checked by 3e's vectors rather than by a theorem.

**3d-i.** `formal/ProtogaLattice/Implementation/Circuits/Gadgets/SumCheck.lean`, and every earlier gadget.
- **One notion of locality.** Every gadget now takes inputs whose values depend only on earlier columns (`Lin.DependsBelow`), as the permutation did in 3c. The sponge's outputs are such forms, but no check on the columns a form names can see it, so the sampler and the products in `E` could not have read a squeezed element. The old check on named columns is gone. Each earlier target now assumes less of its inputs and so states more.
- **Horner's rule** (`hornerFC`): `UPoly.eval` over `E`, from the top coefficient down, as its `foldr` does. `k` coefficients take `k − 1` products, `3 (k − 1)` rows.
- **The round chain** (`chainFC`). Each round's polynomial is recovered from its message and the claim, as `roundPoly` does. Its linear coefficient, `c − 2c₀ − Σ_{j ≥ 2} c_j`, is a form and takes no row. Horner's rule then evaluates it at the round's challenge. The result is `roundClaim`'s last claim, which the merged verifier compares with the final value, in 3 rows per element of the messages.
- **`eq`** (`eqFC`). Each factor `α_j ρ_j + (1 − α_j)(1 − ρ_j)` is `2 α_j ρ_j − α_j − ρ_j + 1`, from one product, and `ℓ − 1` more multiply the factors. That is `2ℓ − 1` products, `3 (2ℓ − 1)` rows, and the result is `eqVal`.
- **Against Phase 0's count.** v1 runs 29 rounds of 4 elements of `E` (`ELL`, `KR`). The chain takes 116 products and `eq` over 29 coordinates 57 more, 173 in all, 519 rows. `recursion_costs.py` counts 6 per round, 174 (computed).
- **Targets:** `HornerGadget`, `RoundChain` and `EqGadget`, all with only the standard axioms.

**3d-ii.** `formal/ProtogaLattice/Implementation/Circuits/Gadgets/RingMul.lean`.
- **The product** (`ringMul`). The prover writes the 83 coefficients of the unreduced product of two ring elements, `4m − 1` for `m = 21`. One row checks `x(t) · y(t) = p(t)` at each point `t = 0, 1, …, 82`, so 83 rows over 83 columns, Phase 0's `2N − 1`. The result is the reduction `p_i + p_{2m+1+i} − p_{2m}`. It is linear and takes no row, the same formula as `RqC.mul`'s `cycCoeff − topCoeff`.
- **Why the rows suffice.** Over the field `ZMod q`, `x y − p` has degree at most 82 and vanishes at 83 distinct points, so it is zero (`polyOf_mul_eq`, by Mathlib's `eq_of_natDegree_lt_card_of_eval_eq`). That needs `q ≥ 83`. In `PhiQ`, `θ^{43} = 1` and `θ^{42} = −Σ_{i<42} θ^i` turn `p` into the reduction (`aeval_polyOf_reduce`). So the result is `RqC`'s own product of the factors' values (`ringMul_sound`, through `toRq` and `toRq_injective`).
- **Targets:** `RingMulGadget`, generic in `m` and the prime, with v1's instance: 83 rows, and `83 ≤ q`. It uses only the standard axioms.

**3e-i.** `formal/ProtogaLattice/Exec/Circuit/{Claims,Final}.lean`.
- **The check** (`mergedCheckFC`). It computes the `eq` tables over `r'_lo` and `β_lo`, the `pow(β)` table and `γ²` once. Then it computes `v_acc`, runs the round chain of 3d-i from `γ² v_acc`, builds the final value, and asserts the last claim equal to it in two rows (enabled by a bit since 4b). Its rows imply the executable check `mergedHolds` on the inputs' values (`mergedCheckFC_sound`), and `mergedHolds_iff` turns that into the spec verifier's `mergedAccepts`.
- **The pieces.** Each one is proved equal to the executable verifier's own definition:
  - the `eq` table (`eqVecFC`, `eqVec`): `2^n − 1` products;
  - the claims `ct(ê(x) · y)` (`ctFC`, `derivedClaim`): `2μ` products each;
  - `NC` (`ncFC`, `ncTheta`);
  - the CCS's combination (`termsFC`, `combineC`);
  - the claims' values (`claimValL`, `claimValC`), which are linear;
  - the public values (`pubValFC`, `pubValC`);
  - `K̃_i` (`kTildeFC`, `kTildeC`): two products in `R_q`;
  - `ẽ_a` (`eTildeFC`, `eTildeC`): two `eq`s and constant factors;
  - `v_acc` (`vAccFC`, `vAccC`).
- **Two counts against Phase 0.** The `pow(β)` table skips products by 1, so `t` bits take `2^t − t − 1` ring products, 4 at `t = 3` as `recursion_costs.py` counts. Each claim of `Y'_0` is computed once for both of its terms, 4 claims where the native sum evaluates 8.
- **Combinators.** `listFC` runs one circuit per index. `andThen_value`, `andThen_prop` and `andThen_assume` carry a stage's value or locality to the next. Each stage's result enters the proof as a variable, so the goals stay small.
- **Targets:** `EqTableGadget` and `MergedCheck`, both with only the standard axioms. The check's completeness, that the honest prover's values satisfy the final assertion, moves to 3e-ii with the fold.

**3e-ii.** `formal/ProtogaLattice/Exec/Circuit/Fold.lean` and `Final.lean`.
- **The fold** (`foldFC`). This is DR-001's fold at `d = 1`, the verifier's output instance. Its values are `stepOut`'s `pointInst (execVerifier 1 (pointFoldInput …) δ α F 0 c) r'_hi`, field by field (`foldFC_sound`):
  - `cm + c cm'` and `Y₀ + c Y₁`, one ring product per entry;
  - `β_l = σ^{2^l} + α δ^{2^l}`, by two squaring chains and `t` products;
  - `e = Σ_i F_i α^{i+1}`, by a running product of `α` and `t` products;
  - `u + c`.
  That is 49 ring products at v1 (`κ = 29`, `n = 8`, `t = 3`). Phase 0 counts 47 of them as the fold and `σ`'s 2 squarings under the step (`recursion_costs.py`'s `step_other`). Its result depends only on its own columns and earlier ones, as the state hash will need.
- **The check's completeness** (`mergedCheckFC_complete`). The check is now its two values, the last claim and the final value (`mergedValuesFC`), followed by their equality. The values have no precondition. Their soundness at the prover's filled assignment, together with the inputs being unchanged by the fill, gives the equality's precondition from the executable check accepting. So when `mergedHolds` accepts the inputs' values, the prover's assignment satisfies every row.
- **Targets:** `MergedCheck` now states both directions. `FoldStep` covers the fold's soundness, completeness and locality. Both use only the standard axioms.

**3e-iii.** `formal/ProtogaLattice/Implementation/Export/Circuits/CircuitVectors.lean`, `vectors/circuit/` and `vectors/circuit_check.py`.
- **The vectors.** One exporter writes 19 cases in 6 files, at least one per gadget (`vectors/README.md`, "`circuit/`"). Each case has the gadget's rows, the honest prover's assignment and the outputs, with the values Lean's executable functions give. The check and the fold run on a folded honest step on `stateCCS`. A copy of the check with `γ` changed fails exactly its last two rows, the equality. `circuit_check.py` checks every row on the assignment and recomputes every gadget's values on its own, except the check's and the fold's, which `fs_check.py` already checks as the verifier's.
- **The assignment is checked, not proved.** The exporter fills each witness batch into an array in turn, and that filling is not proved equal to `fill`. A wrong filling shows up as a failing row, which the exporter and the checker both test.
- **Flat steps.** `andThen` now runs its two circuits' steps in turn, and subcircuits are gone. A subcircuit's values were nested closures, which a prover could not fill one batch at a time. Every statement and proof built unchanged.
- **Two costs no theorem could see.** Row counts and values do not depend on how a form is written, or on how often a program runs.
  - Poseidon2's partial rounds sum all 16 forms, and `Lin.+` appends terms. So the forms grew about 16× per round, and the first run peaked at 57 GB before it was killed (measured). Each round's forms are now compacted to one term per column (`Lin.compact`).
  - `andThenMain` and `mapOut` ran their inner program once per field they read. So a chain of `k` circuits ran about `3^k` programs, and the next run used 367 CPU minutes without output (measured). Each now binds its inner run once.
  - With both fixed, the exporter takes 18 s and 388 MB (measured).
- **The circuit's density, against Phase 0.** On `stateCCS` the check is 4729 rows over 4727 columns, and its forms have 532,110 matrix entries, 112.5 per row (measured). A ring product's 83 rows average 165 entries, because each row evaluates both factors and the unreduced product at its point, 42, 42 and 83 coefficients. Phase 0 measured its R1CS chain with fewer entries per row, so `F'`'s proving time stays open until Phase 7 measures it (Open).
- **Size.** The files are written as R1CS matrix rows, one entry per column and none zero, and the changed check names the honest check's rows instead of repeating them. That takes them from 49 MB to 23.8 MB, 6.9 MB compressed (measured).
- **Targets:** none new. `tests/Exec/ExecGadgets.lean` checks that every theorem a file names exists, and CI regenerates the files, checks the manifest and runs the checker.

## Phase 4: the verifier circuit

Phase 4 builds `F'` from Phase 3's gadgets in six units, each a pull request whose targets Lean proves.

| Unit | Work | State |
|---|---|---|
| 4a | The transcript: the statement's absorbs, the accumulator digest, each round's message and challenge, the claims and `F`, and the samplers of `E` and `C`, equal to `challenges` on v1's hash | Done, 2026-11-02 |
| 4b | The verifier: the transcript, the merged check and the fold, equal to `fsVerify` and `stepOut`, with a bit that turns the check off for the base case | Done, 2026-11-02 |
| 4c-i | The accumulator digest out of the transcript, so `F'` hashes `U_i` once; the cap `i ≤ L` | Done, 2026-11-02 |
| 4c-ii | `F'` as one formal circuit: the zero test of `i`, the cap, the verifier enabled by `i ≠ 0`, the selection of `U_{i+1}`, the base case, the application and the two state hashes; its rows hold exactly when the augmented transition does | Done, 2026-11-03 |
| 4c-iii | The layout, the compiled CCS at `2^ℓ₁` with its own shape, and `V1FPrimeEncodes` | Done, 2026-11-03 |
| 4d | v1's instance: Poseidon2 as `F` at v1's parameters, its sizes against Phase 0, and non-vacuity on the golden step | Done, 2026-11-03 |

**4a.** `formal/ProtogaLattice/Exec/Circuit/Transcript.lean`.
- **Bytes become elements.** Every payload the step absorbs is a list of field elements as 8-byte words: `pp`'s 4, the fold index, the digest's 4, the commitment's coefficients, the state, each round's coordinates in `E`, the claims and `F`. For `q ≤ 2^64`, `elemsOfBytes` of such a payload is the list itself. So the circuit absorbs the elements, and the transcript's bytes never appear in it.
- **The operations are fixed.** Which operations run, and how many elements each reads, depends only on the dimensions, not on the data. The circuit runs the same list of sponge operations as `challengesS`, on forms, with 3c's absorb and squeeze.
- **The samplers.** An element of `E` is two squeezed elements and takes no row (`sampleE_wordBytes`). A challenge of `C` is 42 squeezed elements, each through 3b's sampler, 78 rows each (`sampleChallenge_elems`).
- **At v1's modulus and `μ = 21`.** A request for `C` reads 42 elements, whatever `μ` is, and the sampler's canonical decomposition is Goldilocks's.
- **Proved in two layers.** `challenges_eq_ops` is native: `challenges` on `v1Hash` is read off the requests of one list of sponge operations on values, `stepOps`. `transcriptFC_sound` then needs only that the circuit runs the same list on forms (`opsFC_sound`) and that each payload's forms evaluate to its elements.
- **Against Phase 0.** `recursion_costs.py` prices the same operations in the same order. At `2^19` the transcript makes 212 permutation calls and the input accumulator's digest 151, 600 rows each, and the four challenges of `C` take `4 · 42 · 78 = 13,104` rows. That is 230,904 rows, 69% of `F'`'s 333,478 (computed from the model, not yet counted on the circuit).
- **Target:** `TranscriptChallenges` (`formal/tests/Exec/ExecVerifier.lean`): the rows give the challenges, the prover's assignment satisfies them from any start, and the challenges depend only on the circuit's columns and earlier ones. It uses only the standard axioms.

**4b.** `formal/ProtogaLattice/Exec/Circuit/Verifier.lean` and `Final.lean`.
- **The verifier** (`verifierFC`). It runs the transcript, then the merged check, then the fold. Its result is the folded instance.
- **What its rows mean** (`verifierFC_sound`). With the enable bit `e ≠ 0` and the fold index below the cap `L`, the rows give `fsVerify`'s acceptance of the proof's encoding, on DR-008's hashes of the statement. The output is the circuit's result as `stepOut`, with the next fold index. The proof's encoding decodes back to the proof (`decodeProof_encodeProof`), and `fsVerify_eq_some_iff_holds` leaves the merged check and `stepOut`.
- **When the prover succeeds** (`verifierFC_complete`). If `e = 0`, or `fsVerify` accepts, the prover's assignment satisfies every row. The transcript's fill changes no input, so the challenges on its assignment are those of the inputs.
- **The enable bit.** In `F'`'s base case the inputs are `u_⊥` and the zero proof, and the check would fail. The transcript, the merged values and the fold compute functions and are complete on any input. So only the check's last two rows change, from `claim − final = 0` to `e · (claim − final) = 0` per coordinate of `E`, 3b's conditional equality. `mergedCheckFC` now takes `e`. `MergedCheck` states the gated meaning, and the vectors pass `e = 1`.
- **The cap is `F'`'s.** `fsVerify` rejects a fold index of `L` or more, and `FPrimeSound` needs the iteration `i` to satisfy `i + 1 < q`. One range check `i ≤ L` in `F'` gives both, since `k = i − 1` when `i ≥ 1`. So the verifier's soundness takes `k < L` as a hypothesis, and 4c checks it.
- **Target:** `VerifierCircuit`, with only the standard axioms. The result depends only on the circuit's columns and earlier ones (`AccDepends`), as the state hash of `U_{i+1}` needs.

**4c-i.** `formal/ProtogaLattice/Exec/Circuit/{Transcript,Verifier,Range}.lean`.
- **One digest of `U_i`.** `F'` needs `digest(U_i)` in the transcript and in `h_i = H(pp, i, z_0, z_i, digest(U_i))`. Phase 0 prices two digests in all, `U_i`'s and `U_{i+1}`'s. With the digest inside the transcript, `F'` would hash `U_i` twice, 151 more permutation calls, about 90,600 rows (computed). So the digest is its own circuit (`accDigestFC`, equal to `accDigest`), and the transcript and the verifier take its forms with the hypothesis that they hold it.
- **The cap** (`capCircuit`). `x ≤ L` is `x < 2^k` and `L − x < 2^k`, each from `k` bits (`rangeCircuit`), for `L < 2^k` and `2^(k+1) < q`: past `L`, `L − x` wraps to at least `q − 2^k`. That is `2 (k + 1)` rows, 16 at v1 (`L = 64`, `k = 7`).
- **Targets:** `TranscriptChallenges` and `VerifierCircuit` now take the digest's forms, and the first also states `accDigestFC`'s meaning. `CapCheck` covers the cap. All use only the standard axioms.

**4c-ii.** `formal/ProtogaLattice/Exec/Circuit/FPrime.lean`.
- **`F'` in 13 stages** (`fprimeFC`). The zero test of `i`, the cap `i ≤ L`, `U_i`'s digest, the verifier at fold index `i − 1` enabled by `e = 1 − [i = 0]`, then `U_{i+1}` and `h_i`. Then `z_i = z_0` when `i = 0`, `u_i`'s output state equal to `h_i` when `i ≠ 0`, the application, `U_{i+1}`'s digest and `x`. Last, the public states equal `h_i` and `x`. The application is any `AppCircuit`, a formal circuit whose rows give `F`.
- **`U_{i+1}` is a scaling.** `u_⊥` is all zeros, so choosing between it and the verifier's output `V` is `e · V`, one row per coordinate (`accScaleFC`). `accScale_one` and `accScale_zero` give the two cases.
- **What its rows mean** (`fprimeFC_sound`). Construction 2's `Transition` holds on the inputs' and the outputs' values, with `h_i` as the public input state, `x` as the public output state, and `i + 1 < q`.
- **When the prover succeeds** (`fprimeFC_complete`). If the inputs' values take the transition to some output with those public states, the prover's assignment satisfies every row and changes only its own columns. Each stage's fill keeps every earlier column, so each stage reads the inputs' values (`andThen_pre_of`).
- **One `NeZero` for the modulus** (`Params.neZero_v1Modulus`). Found through `Fact`, the instance was a compound proof. A definition's body abstracts such a proof into an auxiliary lemma, while a statement keeps it whole, and matching the two unfolded whole circuits until Lean timed out (measured). A named instance stays atomic. It changes the fingerprints of 13 targets, four of them pinned in `SPEC.md`, but not what they state, since `NeZero` is a `Prop`.
- **Target:** `FPrimeCircuit`: soundness, completeness, and outputs that depend only on the circuit's columns and earlier ones. It uses only the standard axioms.

**4c-iii.** `formal/ProtogaLattice/Exec/Circuit/FPrimeCCS.lean` and `R1CS.lean`.
- **`F'` verifies folds of its own CCS.** So the circuit needs its CCS before the CCS exists. The verifier reads the CCS through its terms, its width and the cells of its public columns, which the merged check sums into `P_l(r)` (`pubValC`, read). A CCS with no matrices would not do, since its `P_l` is `0`.
- **The public columns appear only in link rows** (`linkedCCS`). The CCS's first `2w = 8` rows tie public column `1 + j` to column `9 + j`. Every other row is `F'`'s, with its columns moved up by `9` (`Row.shift`), so it has no cell on columns `1` to `8`. Whatever `F'`'s rows are, the public cells are the link rows'. So `F'` is built against the link rows alone, the shape, and compiled after them. `fsVerify` is the same on the two (`fsVerify_linkedCCS`), and so is the augmented transition (`V1IVC.transition_linkedCCS`).
- **The layout** (`fprimeLayout`). `F'`'s inputs take its first columns: `h_i` and `x`, then the key, `i`, `z_0`, `z_i`, `U_i`, `u_i`, `ω_i` and the proof (`inSlot`). `read` evaluates the input forms and `F'`'s outputs at the CCS's columns from `9` on. `write` puts the input's coordinates there, with `h_i` and `x`, and runs `F'`'s prover. Each value's columns come from a slot, which reads the value back from its coordinates (`Slot.eval_forms`). Vectors, pairs and records of slots are slots.
- **What it proves.** `fprime_sound` gives `FPrimeSound`, from 4c-ii's soundness and the link rows. `fprime_complete` gives `FPrimeComplete`. An input of the transition has `i ≤ L < q`, so it reads back; 4c-ii's completeness fills the rest; and the outputs read back as the transition's, which fixes them (`Scheme.transition_unique`). Together they give `V1FPrimeEncodes` (`fprime_encodes`).
- **Sizes are hypotheses.** The theorems assume that the link rows and `F'`'s rows fit in `2^ℓ₁` rows, and `9` columns plus `F'`'s in `2^ℓ₁` columns. 4d computes both at v1.
- **Targets:** `LinkedCCS` and `FPrimeEncodes`, with only the standard axioms.

**4d.** `formal/ProtogaLattice/Exec/Circuit/Size.lean` and `FPrimeV1.lean`.
- **v1's instance** (`v1Base seed`). DR-008's sponge, v1's parameter words at `m = 2^19`, `κ = 29`, `ℓ₀ = 6`, `ℓ₁ = 19`, `t = 3`, `b = 2`, `L = 64` and `T = 336`, with Poseidon2 on a state of 16 as `F` (`posApp`), as in the golden run. The cap's `k` is 7. The shape's seed is fixed, so `F'` and its CCS are the same for every seed of the decider key (`fprimeOn_v1_seed`, by `rfl`).
- **Every gadget's size** (`Size.lean`). `Sized c w k` says `c` takes `w` columns and `k` rows from any start, and sizes add through `andThen`. No gadget's size depends on its inputs' values. One permutation call is 600 columns and rows, and the sponge's sizes follow `RoK.Duplex.calls`. The transcript's calls depend only on its payloads' lengths (`callsFrom_stepOps`). `F'`'s size is a formula in its dimensions (`fprimeCols`, `fprimeRows`, `fprimeFC_sized`).
- **`F'` at v1** (`fprimeOn_v1_sized`). 337,948 columns and 338,484 rows. Its inputs take 4,071 columns, so with the constant, the 8 public columns and the 8 link rows its CCS uses 342,028 of `2^19 = 524,288` columns and 338,492 rows (`fprimeOn_v1_fits`). The kernel evaluates the formula (`decide +kernel`, no extra axiom). It cannot count the whole circuit in one step: the verifier alone stops with "deep recursion" (measured). The public values' 8 cells come from a lemma on the link rows (`pubCells_linkedCCS`), since `Form` is a dense vector of `2^19` coefficients.
- **Against Phase 0.** The model gives `F'` without `F` 333,478 rows and 337,512 columns, its advice included (`recursion_costs.py`). Without `F`'s 600, Lean's `F'` has 337,884 rows, 1.3% more, and 341,419 columns with its inputs, 1.2% more (computed). The model leaves out the cap, the application, the public states' equalities and the enabled check's two rows. It counts 54 rows per public cell where Lean takes 57, and 252 per claim `ct` where Lean takes 126. Lean's fold also squares `σ`, 2 more products in `R_q`, and its `K̃` takes two products per row.
- **`V1FPrimeEncodes` at v1** (`fprime_v1_encodes`), with no hypothesis left, for every seed.
- **Non-vacuity on the golden step** (`fprime_v1_base`). The golden run's first step from any `z_0` takes the augmented transition, and `F'`'s prover's assignment of it satisfies `F'`'s CCS.
- **Targets:** `FPrimeSized` and `FPrimeV1`, with only the standard axioms.

## Phase 5: the IVC theorems

Phase 5 proves the IVC's targets in two units, each a pull request.

| Unit | Work | State |
|---|---|---|
| 5a | Knowledge soundness: Lemma 17 for every scheme, its premises over v1's step, and the statement at v1 from (A1) and `Closed` | Done, 2026-11-03 |
| 5b | Completeness: the final verifier, IVC completeness for at most `L` steps, and non-vacuity | Done, 2026-11-03 |

**5a.** `formal/ProtogaLattice/Proofs/IVC/Scheme/Lemma17.lean` and `Exec/IVC/Knowledge.lean`.
- **Lemma 17 is a count** (`Scheme.knowledgeSound`). SuperNeo proves it over probability distributions, with a hash collision as an event and its stages tied to its application (`HyperNovaVisitedSecurity.lean`, read). Here the tapes are uniform over finite types and a collision is an output. So the proof is written against Construction 2's own stages, in 229 lines, instead of ported.
- **The invariant** (`Pending.Good k`). With `k` stages left, a finished extraction is valid. A pending fold of `u_i` into `U_i` has `1 ≤ i ≤ k`, is accepted after `i − 1` folds, has `u_i` carrying `hash(vk, i, z_0, z_i, U_i)`, and has witnesses that take `z_i` to `z_n`. An accepted claim of at most `n` steps starts with it (`good_start`). A stage keeps it on every tape where the extractor returns both witnesses or a break (`good_advance`). The fresh witness reads as `F'` at the step before, and `F'`'s output preimage is the pending one or another with the same hash, a collision.
- **Each stage adds at most `ε`** (`card_bad_next`). A tape that fails the invariant after a stage failed it before, on every coin, or is one of the extractor's failures. So after `n` stages at most an `n ε` share fails, and with no stage left the invariant says the extraction is finished and valid (`chain_exists`).
- **The premises over v1's step.** `circuitSound` gives `CircuitSound` from `FPrimeSound`, since `decodeC` puts `1` in column `0` and a fresh instance's output state is the second half of its public values. `finalCheck_relaxes` gives the running relation from the final check, since `stepDecide` only weakens as its bound grows. `stateHash_binds` turns a collision of the state hash into one of the sponge or of the accumulator digest. The sponge squeezes exactly `w` elements (`length_hash`), and the digest is `bytesOfElems` of 4 elements, which writing its elements back recovers for every `q` (`bytesOfElems_elemsOfBytes_bytesOfElems`).
- **At v1** (`v1_knowledgeSound`). With `F'` and its layout, `γ k = foldOut + (64 − k) · 336`, `βf = 1` and `β = chainMSIS`, the final check after `k ≤ 64` folds is at `k · 336 ≤ 21504`, within `γ k`. So Lemma 17's conclusion follows from (A1) and `Closed` alone, for every seed.
- **(A1) is a named assumption.** `status.py` reports `Assumption1` as `A1` in `formal/STATUS.md`, beside `MSISHardFor`. Two targets take it, `IVCLemma17` and `V1Knowledge`.
- **Targets:** `IVCLemma17`, `V1CircuitSound`, `V1FinalCheckRelaxes`, `V1StateHashBinds` and `V1Knowledge` (`formal/tests/Exec/ExecIVC.lean`), with only the standard axioms.

**5b.** `formal/ProtogaLattice/Exec/IVC/Complete.lean`.
- **The final verifier is `Accepts`** (`verifyAccepts`). The scheme's NIFS.V hashes the key's elements as bytes, while `verify` hashes `pp`. `pp` is `bytesOfElems` of 4 sponge elements, so the two are the same bytes for every `q` (`bytesOfElems_ppElems`). `fsCheck` rejects a fold index of `L` or more, so an accepted fold after `n` steps has `n ≤ L`, the final check's cap.
- **The honest prover stays honest** (`Honest`). After step `i ≥ 1`, `U_i` has taken `i − 1` folds and is in the running relation at `(i − 1) T (b − 1)`. `u_i`'s witness has digits in `{−1, 0, 1}` and decodes to an assignment that satisfies `F'`, and its output state is `h_i`.
- **Each step takes the augmented transition** (`proveStep_honest`). NIFS.V accepts the honest fold of `u_i` into `U_i`, by `honestStep_complete` (`fold_honest`). So `F'`'s completeness writes `u_{i+1}`'s assignment, which carries `h_{i+1}`. Step `0` takes the base case, with `U_1 = u_⊥` (`proveStep_zero_honest`).
- **Completeness** (`complete`). After `n ≤ L` steps the final fold is accepted, and its result is in the running relation at `n T (b − 1)`. That is within the final check's bound `n · T (b − 1)` for any challenge set whose `T` is at most the scheme's.
- **Non-vacuity** (`nonVacuous`). One honest step is accepted and starts the reverse extraction at the fold of `u_1` into `U_1` (`Pending.start_fold`).
- **At v1** (`v1_complete`). With `F'`, its layout and v1's challenge set (`T = 336`), every run of at most 64 steps is accepted, and one step is non-vacuous at `v1Gamma`, for every seed.
- **Targets:** `V1VerifyAccepts`, `V1IVCComplete`, `V1IVCNonVacuous` and `V1Complete`, with only the standard axioms. Every target Phase 1 stated is now proved.

## Phase 6: the package

Added 2026-11-04. Phase 6 makes `F'` something Rust can load: its CCS, its input layout and its prover, all from Lean. It runs in two units, each a pull request.

| Unit | Work | State |
|---|---|---|
| 6a | The witness as data: every allocation of every circuit holds a recipe, an expression per column or Poseidon2's trace | Done, 2026-11-04 |
| 6b | The package: `F'`'s CCS, its layout and its recipes, emitted at v1 with one transition's assignment, and a Python checker that re-runs the recipes and checks the rows | Done, 2026-11-05 |

**The plan changes: IVC runs come from Rust, not Lean.** `pgl-golden` takes 57 s at `m = 256` (measured), for three honest steps, the final check and the reject variants. An honest step is linear in `m`, so at `F'`'s `2^19` it would take an hour or more, and a run of 64 steps days (inferred, not measured on `F'`). Goldilocks values exceed `2^63`, so Lean's arithmetic on them is boxed. So Phase 6 emits the package and one transition's assignment, which costs one fill, and Phase 7's vectors of runs and final proofs come from Rust, checked by a Python IVC verifier. Lean's `verify` and `prove` stay the specification, and Phase 5's theorems are about them.

**What SuperNeo does (read).** It emits one package per application, a JSON file of nested arrays of naturals, 50 MB at its size, which Rust loads in about 1 s. Its witness program is a list of events built from expressions over `+`, `·` and constants, plus hints for bits, inverses and division by a constant. Both of its interpreters re-check every row after filling. Its path for applications that Rust builds itself lies outside its proofs (`crates/nightstream/artifacts/README.md`).

**6a.** `formal/ProtogaLattice/Implementation/Circuits/Rows/Basic.lean`, every gadget, and `Implementation/Transcript/Hash/Poseidon2Rounds.lean`.
- **The prover's values were Lean functions.** `Op.witness` held `Env q → ℕ → Fin q`, which no file can hold. Now it holds a `Recipe`: an `Expr` per column, or Poseidon2's S-box trace on its input forms (`Recipe.perm`).
- **Eight expression forms cover every gadget.** A constant, a form, `+`, `−`, `·`, a power, a finite sum, and `Fin.ofNat` of a value's natural number after divisions and remainders by constants. The last gives the bits of `canonical` and `range` and the sampler's `S / 9` and `S mod 9`. A power gives the inverse `x^(q−2)`.
- **Every value reads only the assignment before its batch.** So a recipe is a function of that assignment (`Recipe.values`), and `fill` keeps its meaning. Poseidon2's S-box inputs read columns of their own batch, so the permutation is one primitive, `traceRun` on its input values, which Rust and Python already implement.
- **Each gadget proves once that its recipe gives its old values** (`eMulExprs_eval`, `ringMulExprs_eval`, `canonExprs_eval`, `residueExprs_eval`, and by `rfl` for the product, `select` and `range`). No proof about a gadget's meaning changes.
- **Poseidon2's rounds moved to a light module.** `traceRun` and its round functions lived beside the field circuit, which imports the run verifier. They moved to `Implementation/Transcript/Hash/Poseidon2Rounds.lean` with their names and bodies, and no target's fingerprint changed (`status.py --check`, measured).
- **What changes.** The fingerprints of the 27 targets that reach `Op`, with the same axioms; no pin in `SPEC.md` moves. The circuit vectors regenerate byte for byte, so on every vector the recipes give the values the functions gave.

**6b.** `formal/ProtogaLattice/Implementation/Circuits/Rows/Cells.lean`, `Exec/Circuit/Package.lean`, `Implementation/Transcript/Hash/Poseidon2Fast.lean`, `Implementation/Export/Vectors/Fill.lean`, `Export/PackageVectors.lean`, `tests/Exec/ExecPackage.lean`, `vectors/package/` and `vectors/package_check.py`.
- **`compile` is out of reach at `2^19`, so the package reads each cell off its form's own terms.** `compile` builds every form of every row as a dense vector over all `2^19` columns. `compileCells` reads the cells off each form's terms, and `compile_eq` proves the two give the same CCS for every modulus, size and state width (target `CompileCells`). So `F'`'s CCS is `compileCells` of its rows (`fprimeCCS_eq`), its `pp` is `ppDigest` of that CCS (`pp_fprimeIVC`), and the shape `F'` is built against has `compileCells`'s CCS of the link rows (`fprimeShape_eq`, target `ShapeCells`).
- **The emitter computes with `F'`'s own objects, proved.** Its shape is `F'`'s at v1 (`lightShape_eq`), and the IVC whose `pp` it writes is `fprimeIVC` at v1 (`xc_eq`). The assignment comes from `fillArr`, which is glue. Lean checks every row on it before it writes, and `package_check.py` checks it again.
- **The package at v1 (measured).** `F'` has 342,338 operations, 338,484 rows, 342,019 circuit columns, 3,854 witness batches and 7,769,562 cells, 2,805,544, 4,120,600 and 843,418 in its three matrices. `ccs.bin.xz` holds `ccsWords`, the 23,308,701 words `pp` hashes (4.8 MB). `witness.bin.xz` holds the recipes in 3,863,321 words (0.24 MB). `assignment.bin.xz` holds the golden run's first step in 342,028 words (1.8 MB). `fprime_v1.json` holds the sizes, the input layout, the seed, `z0`, `pp`, its key, the public states and the theorems it rests on. The words are 8-byte little-endian, compressed with xz at preset 9e, 6.9 MB in all.
- **The checker re-runs the recipes and checks the rows, but does not recompute `pp`.** It runs every recipe from the assignment's input columns, with Poseidon2's trace from `poseidon2_params.py`, and compares the result with the assignment. It checks every row of the CCS, the public columns and the key. `pp` hashes 23.3 million words, about 1.9 million permutations at rate 12, so Phase 7's Rust loader recomputes it against the metadata's value.
- **CI regenerates the package.** `lake exe pgl-package` takes 52 s (measured), then `package_check.py --pack` compresses and checks the files in 7 s. `--pack` keeps a compressed file whose content is unchanged, so the manifest's hashes move only with the content, whatever xz version runs.
- **Poseidon2 on machine words, proved equal (`@[csimp]`, target `PermuteFast`).** Goldilocks values above `2^63` are big integers in Lean, so the hash spent 79% of its time in `Fin.add`, `Fin.mul` and GMP (profiled). `Implementation/Transcript/Hash/Poseidon2Fast.lean` computes the permutation on `UInt64`. It reduces products as Plonky3 does, and runs the rounds on 16 words held in one structure, whose fields Lean stores unboxed. Each step is proved equal to `Poseidon2`'s through the word map, and v1's round constants are converted once, chosen by core's `withPtrEqDecEq`. `permute_eq_permuteFast` makes compiled code use it, and no theorem's statement changes. `pp` took 15 s (measured), against about 11 minutes with `Fin` arithmetic (inferred from 120,000 words).
- **Profiling found four compiler behaviours that cost hours, each fixed in the glue.** The tools are leanprof 0.1.0 and samply 0.13.1, and `sample` on a live process.
  - A function `Fin n → Fin G` used as data recomputes its values at each argument. The first run took 8.5 hours because the key and the state hashes did. They are now lists read through `ofList`.
  - The compiler specializes a loop on its closure and copies the definitions of the closure's free variables into it. The input stage recomputed `pp` at each of its 4,071 columns. `inputColumns` and `ofList` are `@[noinline]`, and the input stage takes 6 ms.
  - `Recipe.values` computes a Poseidon2 batch's whole trace for each column it is asked for, so `fillArr` took 498 s. `batchValues` computes each batch's values once, and the fill takes 1 s.
  - Closed terms are computed before `main`, on the main thread's 8 MiB stack, and building the link rows' CCS through `compile` recurses past it. The emitter's constants never build it, so the emitter runs on the default stack.
- **The emitter takes 52 s (measured), against 613 s before the fill's fix and 8.5 hours on its first run.** `F'`'s operations take 24 s, the rows and cells 6 s, `pp` 15 s, the inputs and the fill 1 s, and the row check 2 s. Its peak memory is 2.4 GB.

## Phase 7: the Rust driver

Added 2026-11-05. Phase 7 proves and verifies `F'` in Rust from Lean's package. Rust builds no part
of the circuit: it reads the CCS, runs the witness program and proves. It runs in five units, each
a pull request.

| Unit | Work | State |
|---|---|---|
| 7a | The loader: `F'`'s CCS from Lean's words and `pp` from it, the witness program run in Rust, the golden step's assignment word for word, every row checked | Done, 2026-11-05 |
| 7b | The IVC prover and verifier at v1: the base case, a step, the final proof and its encoding, with each step's inputs placed in `F'`'s input slot as `inputVals` places them | Done, 2026-11-05 |
| 7c | IVC vectors, honest and rejected runs with their final proofs, and a Python IVC verifier | Done, 2026-11-06 |
| 7d | Fuzz the loader and the final proof's decoder | Done, 2026-11-06 |
| 7e | `F'`'s time and memory from `2^19` to `2^23`, in `crates/DESIGN-HISTORY.md` | Done, 2026-11-06 |

**7a.** `crates/protogalattice/src/package.rs`, `Ccs::from_bytes` in `ccs.rs`, `src/tests/package.rs`
and `pgl-testvec`.
- **`Ccs::from_bytes` reads `ccsWords` back.** It is the inverse of `Ccs::words`: every word
  canonical, `n = M`, a state width only when it is positive, nothing after it. So the words it
  gives back are the file's, and `PpDigest::derive` hashes what Lean hashed. It is outside the
  `prover` feature, because the IVC verifier needs `F'`'s CCS too.
- **Rust's `pp` is Lean's (measured).** `PpDigest::derive` on the loaded CCS, at `Profile::V1` with
  the metadata's seed, gives the metadata's `pp`, and its four words are the key. This is the check
  6b's Python checker left to Phase 7, on `F'`'s 23.3 million words.
- **The witness program runs in Rust, from the input columns (measured).** `Package::from_bytes`
  parses the 3,854 batches once and checks what running relies on: each batch starts where the last
  ended, after the 4,071 input columns; every column a value reads lies before its batch; a trace
  has 16 forms and 600 columns; and an expression nests at most 32 deep (v1's reach 5). So running
  cannot fail. `Package::assignment` runs the 3,331 batches of expressions and the 523 Poseidon2
  traces, the traces through `poseidon2::permute_with` in `pgl-hash` with a recording S-box, and gives
  `assignment.bin`'s 342,028 words exactly. A wrong `h_in` makes a row fail.
- **The program stays untrusted.** It is not proved, and it need not be: `F'`'s rows check every
  value it gives. `Package::assignment` checks every row of the CCS, 7.8 million cells, before it
  returns, as SuperNeo's interpreters do. A row without cells holds, so the check evaluates only
  the rows with cells and its memory follows the cells, not the CCS's size: 64 empty matrices at
  `2^30` rows, which a value per row would hold in 512 GiB, load and pass (found by the PR's
  independent check, which built a 568-byte CCS that took 541 MB).
- **The product never decompresses.** The loader takes the words as 8-byte little-endian bytes.
  The tests decompress with `lzma-rs` 0.3.0 (pure Rust, MIT, with `byteorder`, `crc` and
  `crc-catalog`), a test-only dependency of `pgl-testvec` allowed in `deny.toml`, as its JSON reader
  and SHA-256 already are. How a package reaches a Rust user outside the tests is 7b's question, since the
  application decides the package.
- **The test takes 16 s in a debug build (measured).** It took 120 s with the hash and the field
  unoptimized, so the dev profile builds `pgl-hash` and `pgl-arith` at `opt-level = 3`, with overflow
  checks and debug assertions still on. In release it takes 4 s.

**7b.** `crates/protogalattice/src/ivc/` and `src/tests/ivc.rs`.
- **The input slot, in Lean's order.** Step `i` fills `F'`'s 4,071 input columns as `inputVals`
  does: `h_in` and `x` (4 each), the key (`pp`'s words), `i`, `z0` and `zi` (16 each), the running
  accumulator `U_i` (1,802 words, `accBytes`'s order), the fresh instance's commitment (1,218) and
  public state (8), the application's witness (none at v1) and the fold's proof (998 words,
  `encodeProof`'s). Every width comes from the setup, and `Ivc::start` checks that they add up to
  the package's input slot.
- **`stateHash` in Rust.** One sponge pass under the tag of `"ProtogaLattice/v1/ivc/poseidon2"`, the
  step's parameter words and the pattern `absorb ivc/state, squeeze ivc/digest 4`, over
  `key ‖ i ‖ z0 ‖ zi ‖ digest(U)` (`ivc::state_hash`).
- **The base step from scratch is Lean's (measured).** From the seed and `z0` alone, Rust's
  `ivc::state_hash` gives the metadata's `h_in` and `x`, and the base step's assignment is
  `assignment.bin`, all 342,028 words. A next state other than `posF z0` fails a row.
- **The prover is the step prover on `F'`.** Step 0 has no fold, so `U_1` is the zero accumulator
  and the fresh instance and the proof are zeros: `F'` turns its verifier off at `i = 0` itself.
  From step 1 on, the fold of `u_i` into `U_i` is `prove` on the previous `F'` assignment, and the
  witness program gives the next one. `Ivc::step` and `Ivc::finish` consume the run, so a failed
  step leaves nothing half advanced. The application's function runs outside the circuit too, for
  `z_{i+1}` in the output hash: at v1 the caller passes Poseidon2's permutation of `z_i`.
- **The final proof and `ivc::verify_ivc`, as `V1IVC.verify`.** The proof is `U_n`, the last fresh
  instance's input state, its bundle and `U_{n+1}`'s witness, in a new wire kind (`FinalProof`,
  kind 5); `n` is the verifier's, and `U_n`'s fold index is `n − 1`. The verifier checks, in
  Lean's order, the step count, the output hash, the step verifier, and the final check at
  `n · T · (b − 1)`, and builds without `prover`.
- **The two states must have one width (found by the independent review).** Lean's types give
  `z0` and `zn` the application's width, but Rust takes slices, and the state hash's absorb counts
  only their sum. So an honest one-step proof for `(z0, z1)` also verified for the same 32 elements
  split as 15 and 17, 0 and 32, or 24 and 8 (measured by the reviewer). The verifier now rejects
  two widths first (`IvcReject::StateWidth`). With one width the tag binds it, so a proof made for
  16 elements verifies at no other width unless DR-008's sponge collides across tags. Checking the
  width itself would need the application's width in the verifier, which `DeciderKey` does not
  hold. At `n = 0` with no proof, equal states of any one width are still accepted.
- **Two honest steps verify, and each rejection fires (measured, release).** One and two steps from
  Lean's `z0` verify through the proof's bytes. No steps with another state, a proof with `n = 0`,
  none with `n ≥ 1`, `n` above 64, a cut proof, another final state, step count or start, a changed
  witness coefficient, and a one-step proof given as two each give their reason. The run takes
  35 s on all cores of the Mac mini, with a peak of 1.9 GB, so it is ignored in the debug suite and
  runs in release in its own CI step.
- **Open: an application of the frontend's.** At v1 the application is inside the package
  (`posApp`), so Lean emits `F'` with it. A frontend's own application needs its rows placed in
  `F'` as `fprimeCCS` places an application's, either by Lean emitting a package per application,
  as SuperNeo does, or by Rust attaching the application's rows to Lean's verifier rows. The
  second keeps Lean's part fixed but makes Rust assemble `F'`. It is the owner's call before
  Phase 8. (Phase 9 settled it on 2026-11-08. Rust attaches the application's rows to Lean's
  `F'`.)

**7c.** `crates/protogalattice/examples/ivc_vectors.rs`, `vectors/ivc/` and `vectors/ivc_check.py`.
- **The vectors are one two-step run and 18 cases (measured).** Rust proves two steps over `F'`
  from the package's `z0` in 13.6 s in release, and the final proof is 176,192,981 bytes, almost
  all of it `U_{n+1}`'s witness, which v1 reveals (DR-002); xz makes it 12.7 MB. The prover is
  deterministic: three runs gave the same bytes, so CI regenerates the vectors on every push and
  requires them unchanged. The cases are edits to the proof or to `(n, z0, zn)`, not more files:
  each of the verifier's reasons, from every part of the proof. (Note of 2026-11-09. The
  repository no longer holds the proof. `ivc_v1.json` records its length and SHA-256, and the
  example writes the proof to an ignored path, in Phase 9's paragraph "The IVC vectors keep a
  digest of the final proof".)
- **The emitter checks before it writes.** Every case must give its stated reason under
  `ivc::verify_ivc`, or nothing is written. The order is `V1IVC.verify`'s, with the byte decoding
  before the output hash (SPEC, Algorithm 5, since Phase 8).
- **A second IVC verifier, in pure Python (measured).** `ivc_check.py` decodes the proof,
  recomputes the state hash, runs `fs_check.py`'s step verifier on the last fold, and recomputes the
  final check at `2^19`: DR-011's key from the seed, streamed, the opening, the claim rows over
  `F'`'s 7.8 million cells and the norm. Each ring product is one big-integer product of packed
  coefficients, so the check takes about 2 minutes and 0.9 GB, against about 20 minutes estimated
  with the ring code `run_check.py` uses. A self-test compares the packed path with that code on
  small instances. Its state hash also gives the package's `h_in` and `x`, Lean's values.
- **The one-step run stays a Rust test.** The vectors' run takes two steps, so `tests::ivc::ivc_one_step`
  (ignored, run in release by CI) covers one step, a one-step proof given as two, and no steps.

**7d.** `fuzz/fuzz_targets/package.rs`, `fuzz/fuzz_targets/final_proof.rs` and `fuzz/src/lib.rs`.
- **Two targets on the new bytes (measured).** `package` loads arbitrary bytes as a package,
  requires the CCS to re-encode to its bytes and runs the witness program; the final-proof target decodes a
  final proof under the fixture key, requires the round trip and runs `ivc::verify_ivc`. Seeds
  cover every expression tag, a Poseidon2 trace and a final proof that decodes. Under CI's limits
  (1 GiB per allocation, 2 GiB resident) each ran 60 s clean: 6.5 million and 150,000 runs.
- **The loader builds without `prover`.** It holds no secret type, and the fuzz crate builds the
  verifier only. `Ccs::to_bytes` gives back the bytes `Ccs::from_bytes` accepted. The other way
  holds only for a CCS whose assignment length is its square size, since `ccsWords` does not hold
  that length (found by the review of 7d; Lean's `F'` is such a CCS). Since 2026-11-09 an
  assembly's CCS is not one. `Assembly::to_ccs` declares the columns the assembly fills, so it
  reads back with the same cells and the square size as its length.
- **The deletion moves to Phase 8.** Removing the run package and `verify_run` reaches Lean
  (`Exec/Run/VerifySpec.lean`, part of `Exec/Run/Verify.lean`, two test modules, the run and
  golden emitters), two vector files, two Python checkers, Rust's `Run`, the conformance driver,
  the fuzz fixture and nearly every document Phase 8 amends, and SPEC's only layout of the bundle's
  bytes, which the final proof embeds. Doing it with Phase 8 edits each document once.

**7e.** `crates/protogalattice/examples/memory/` and `crates/DESIGN-HISTORY.md` (open question 6).
- **`F'` at `2^19` (measured, five runs of three steps).** A step that folds takes 7.4 s on the Mac
  mini's 18 cores, the final fold 7.7 s, and the run peaks at 1,267 MiB. `ivc::verify_ivc` takes
  2.5 s and peaks at 662 MiB. A step is bound by multiplication in `E`, the ring's spectral transform
  and the key's derivation (a samply profile). So a run of 64 steps takes about 8 minutes
  (inferred).
- **Lean emits the larger sizes.** v1's `F'` is fixed at `2^19` by its types (`V1IVC` at
  `ℓ₁ = 19`), so the emitter in `PackageVectors.lean` now takes `ℓ₁` and the application circuit, and
  `lake exe pgl-package <ℓ₁> <k> <dir>` writes `F'` at `2^ℓ₁` with Poseidon2 applied `k` times
  (`AppCircuit.iter`), raw and outside `vectors/`. v1's package stays byte for byte, and
  `base_v1` ties the emitter's IVC to `v1Base`. The same theorems hold at every size
  (`lightShape_eq`, `xc_eq`), and the emitter checks that `F'` fits `2^ℓ₁` and every row before
  it writes. Rust gained no second circuit: `memory --package <dir>` loads the package as it
  loads v1's.
- **`F'` from `2^20` to `2^23` (measured, three runs of three steps at each size).** With the
  application filling about 90% of the rows, a step that folds takes 15.6, 31.1, 60.5 and
  116.4 s, about 14 µs per element, and the run peaks at 1,808, 3,398, 6,621 and 11,825 MiB
  after the memory fix below. `ivc::verify_ivc` takes 4.8, 9.6, 19.3 and 38.0 s. The final proof is 336 bytes per element,
  2.6 GiB at `2^23`. `F'`'s own rows are about 340,000 at every size, 36% of the rows used at
  `2^20` and 4.5% at `2^23` (computed). The limiters are those at `2^19` (a samply profile at
  `2^21`). The packages keep κ = 29, which DR-012 sized for key widths up to `2^23`.
- **Under 16 GiB at `2^23`.** The owner: "fix the memory so 2^23 fits under 16 GiB". The run
  had peaked at 16,540 MiB. Five changes in the Rust, none to a proof's bytes or to a public
  signature, bring it to 11,825 MiB, 1,478 bytes per element, and lower every smaller size by a
  fifth to a third (`crates/DESIGN-HISTORY.md`, open question 6). The CCS is parsed to its exact size,
  the pp digest absorbs its words as they come, the row check walks Lean's row-ordered cells in
  place, and `Ivc::finish` and `FinalProof::to_bytes` hold the witness once. The package and the
  setup still each hold the CCS, 2.0 GiB at `2^23`, which sharing would save at the cost of
  `Package`'s API.

## Phase 8: the deletion and the amendments

| Unit | Scope | Status |
|---|---|---|
| 8a | Delete the run package and the run verifier in Lean, Rust, the vectors and the checkers; SPEC's final proof, state hash and IVC verifier; the documents that described the deleted API | Done, 2026-11-06 |
| 8b | Amend DR-002, DR-007, DR-008, DR-013 and DR-014 for the IVC; make AUDIT, TRUST and the READMEs true about it | Done, 2026-11-06 |
| 8c | Review the whole stack adversarially | Done, 2026-11-06 |

**8a.** The owner: "yes you can delete the deprecated code and cojntinue".
- **What goes.** Lean's `RunPackage` with its codec, `runSteps`, `honestPackage`, `RunReject`,
  `verifyRun`, `Linked` and every proof about them (`Exec/Run/VerifySpec.lean`); the vector files
  `run_reject.json` of the run and golden families, and the package fields of `run.json`; the
  Python run verifier; Rust's `Run`, `RunReject`, `verify_run` and the package codec, the
  conformance test and the fuzz target of `verify_run`.
- **What stays.** The decider key with its `pp`, key and hashes, which the IVC's verifier takes;
  the bundle and its layout, which the final proof embeds; the step prover and its state, the step
  verifier and the final check, with `run.json`'s honest steps and `decide_reject.json`.
- **Lean (measured).** Seven targets went with `verifyRun`, and `Poseidon2ChainRun` became
  `Poseidon2PositionRounds`, which keeps its first part: the golden circuit's position rounds send
  8 elements of `E`, which SPEC and DR-008 cite. The bundle codec's two theorems were in the deleted
  file, so they moved to `Exec/Run/Verify.lean` beside the codec, under a new target,
  `BundleEncoding`. STATUS lists 373 targets, against 379. `run.json` loses the package, `n`, `z0`
  and the final state, which the steps' own `inputs` and `outputs` give, and the empty run. Every
  other vector regenerates byte for byte, and every checker passes.
- **Rust's callers move to the IVC or to the step.** The crate's example and `tests/usage.rs`, the
  design's Usage section compiled, are the IVC over Lean's package. The conformance driver runs
  `prove` on each step of `run.json` and checks that a seeded run's decider key derives the
  setup's verifier key. The builder's test proves its R1CS steps with `prove` and checks each with
  the step verifier and the last accumulator with the final check. The memory example proves `n`
  steps of the IVC over `F'` and verifies a saved final proof, so it is 7e's harness. A frontend's
  own relation has no recursive path until 7b's open question is settled.
- **SPEC gains the IVC.** Section 4.6 is the final proof's bytes, a Rust wire format (kind 5)
  since Lean's `verify` takes the parts; section 5.6 the state hash; Algorithm 5 the IVC verifier.
  Rust's verifier first rejects states of two widths, which Lean's types rule out (7b, found by
  the review of PR 51). It had also rejected `n > L` before decoding, a cap Lean's `verify` does
  not have, so a second implementation that follows Lean gave another reason for `above_cap`
  (found by the review of PR 52). The cap is gone: above `L` steps the output hash rejects, or,
  once a case sets the output state to the hash at 65 steps, the step verifier's `index_at_cap`.
  The IVC vectors now spell the step's reasons as the step's vectors do (`length`,
  `non_canonical`), and `ivc_check.py` verifies the run itself and requires every reason to be
  some case's, rather than trusting the case list.
- **Old records keep their citations.** The decision records are dated, so they still name what
  they decided. `doc_names.py` accepts a deleted name only there, from a list that fails when no
  record cites a name in it any more.

**8b.** DR-002, DR-007, DR-008, DR-013, DR-014, `AUDIT.md`, `TRUST.md`, `README.md` and
`formal/README.md`.
- **The records keep their history.** Each amended record gains a dated sentence on its Status
  line, and a dated note where a current-state section would mislead. No decided text goes.
  - DR-002 now has a recursion circuit in scope, and (A1) among its assumptions.
  - DR-007's `pgl/pp` binds `F'`, and its step's public state is the IVC state's hash.
  - DR-008 gains the state hash's domain, and its two Open items on the circuit are resolved.
  - DR-013's assumption is what (A1) extends, though Lean does not derive (A1) from its
    transfer, and the state hash's tag is a fourth root for its permutation step.
  - DR-014's Open item on the framing now names the final proof, kind 5, and its list of what
    Lean does not prove points to `V1Knowledge`.
- **The audit documents name (A1).** AUDIT and TRUST list `Assumption1` and the two targets that
  take it, and state `V1Knowledge`'s claim with its limits. AUDIT's owner decision 4 records the
  owner's acceptance of item 5. TRUST's checker list and the READMEs' commands follow the
  workflows and add the circuit, package and IVC checkers.
- **AUDIT's counts, recounted (measured with `wc -l`).** At `4f7eaf0` the Rust in `crates/` is
  9,654 lines in 69 files. The old figure, 8,342 lines in 60 files, held at `4ffa279`, not at
  AUDIT's Rust baseline `9b3b4cd`, which has 7,949 in 58.
- **README's checkers, timed.** The nine take 166 s on an Apple M5 Pro, 133 s of it in
  `ivc_check.py` (measured 2026-11-06).

**8c.** The review of everything stacked on main after PR 50 (7b to 8b), by a model that tried to
break it and proved each finding with a run. A second reviewer, on another model family, could not
finish (its session needed the owner's re-authentication); its runs before it stopped agreed.
- **No bug in the IVC (measured by the reviewer).** The tests, the release IVC test, both wasm
  builds and clippy pass. The vectors regenerate byte for byte and `ivc_check.py` gives all 19
  reasons. A run of 64 steps proves in 508 s and verifies in 2.49 s. Fuzzing the targets in
  `final_proof.rs` and `package.rs` for 60 s each found nothing.
- **8a had deleted four proofs of code that stays.** `fsCheck_eq_ok_snd`, `honestRun_cons`,
  `length_honestRun` and `length_flatMap_encodeBundle` were in `VerifySpec.lean` but are about
  `fsCheck`, `honestRun` and the bundle codec. They are back beside them, in `RunSpec.lean` and
  `Verify.lean`, with their `#audit_axioms` lines.
- **Three documents were wrong.** SPEC's conformance section held a placeholder where 8a meant to
  put the checkers' results, which no gate catches, and said every vector file lists its
  theorems, which `params/v1.json` and `ivc/ivc_v1.json` do not. `wire.rs` still said the run
  package used `Reader::raw`. All three are fixed.
- **Earlier reviews.** Each PR's own review found a bug or a gap first: the states' widths (7b),
  the cap's order and the Python verifier's trust in its case list (7c), and two over-claims and
  the nightly fuzz budget (7d), all fixed before this review.

## Phase 9: the generic `F'`

Added 2026-11-08. The owner: "users that create a circuit shouldnt have to run or do anything with Lean. Lean should ONLY generate the generic recursive verifier circuit. look at what Nightstream did", and then "mostly agree but w still nee the poeisdon2 test circuit or something like that in Lean so we are able to generte golden vectors".

**What Phases 6b to 7e built instead (read).** Lean's `F'` contains its application: `fprimeFC` runs the application circuit as one of its 13 stages (`Exec/Circuit/FPrime.lean`), the package at v1 holds Poseidon2's rows, and 7e's packages hold Poseidon2 applied `k` times. A user with another circuit would have had to write it in Lean and run Lean's emitter.

**What SuperNeo does (read, at `9e59fd5`).** Lean, run only by its maintainers, emits a package for one reference application and a manifest of `F'` with one replaceable application slot (`formal/nightstream-fprime/NightstreamFPrime/Export/SharedVerifier.lean`). A user builds a step of a 4-word state as R1CS rows with Rust's `ApplicationBuilder`, and Rust's assembler removes the reference application and splices the user's rows and columns in, into one CCS (`crates/nightstream/src/assembly/`). The application's `z_i` and `z_{i+1}` are columns `F'` already has, the inputs of its two state hashes. Every circuit is padded to `2^28`. Its Lean theorems hold for applications written in Lean only, and nothing proves the Rust assembler or a Rust application (`formal/nightstream-fprime/SECURITY_MODEL.md`: "No theorem covers arbitrary Rust execution").

**The decision.**
1. **Lean emits `F'` without an application.** `z_{i+1}` becomes input columns, which the application's rows must fill, and the application's private columns and rows come after `F'`'s.
2. **The IVC takes an application as rows it checks.** Construction 2's `step` stays a function, and the scheme gains `valid z ω`, which `Transition`, the honest runs and the extracted history all require. An application is a block of R1CS rows over the constant, `z_i`, `z_{i+1}` and its own private columns: its witness is `z_{i+1}` with those columns, `step` reads `z_{i+1}` from it, and `valid` holds when its rows do. `F'`'s theorems hold for every such block, so a block Rust builds is covered without Lean ever seeing it, which SuperNeo's proofs do not reach.
3. **The state is 4 field elements**, one Poseidon2 digest, as SuperNeo's is. An application with a larger state commits to it in its own rows.
4. **One package per size.** A step costs about 14 µs per element of `m` (Phase 7e), so padding every application to `2^23` would make one of `2^19` about 16 times slower. Lean emits `F'` at each `ℓ₁` from 19 to 23 and Rust takes the smallest that fits the application.
   Since the second follow-up of 2026-11-09 under 9d the reason is no longer the step's time. The prover passes over the padding, and the reference application's step takes 2.44 s in the package of `2^20` against 2.37 to 2.43 s for as many columns at `2^19` (measured). A larger package still costs 336 bytes of witness and of final proof per position, and the verifier reads them. `2^21` to `2^23` were not measured again.
   Since DR-019's unit 6, 2026-11-10, Lean emits `F'` at each `ℓ₁` from 18 to 23, and v1's package is the one at `2^18`. `F'` on the row `a·b·b = c` leaves 69,652 columns there (`FPrimeV1`).
5. **Rust assembles.** Rust appends a `StepBuilder` circuit's rows and columns to `F'`'s, wires its state columns to `z_i` and `z_{i+1}`, and computes `pp` over the result, as it already does for any CCS. Lean defines the same assembly, and a vector checks that Rust's equals Lean's.
   Since DR-019's unit 4, 2026-11-10, the `StepBuilder` circuit's row kind is `Cubic`, the row `a·b·b = c`, and decision 2's block is a block of those rows. Since 2026-11-15 the kind is named `Row`, as Lean's `Row` is, for the row `a·b·b + s^7 = c` (DR-026). A general product takes 2 rows and 2 columns through the builder, and a square or a product `a·b·b` takes 1.
6. **Lean keeps a Poseidon2 application for the golden vectors only**: a hash chain on the 4-element state, assembled by Lean at `2^19`, and at `2^18` since DR-019's unit 6. Nothing in Rust's prover path loads it.

| Unit | Work | State |
|---|---|---|
| 9a | Lean: the IVC with `valid`, in Construction 2, Lemma 17, v1's scheme and its targets | Done, 2026-11-08 |
| 9b | Lean: `F'` without an application, an application as a block of rows in `StepBuilder`'s layout, the assembly, and `F'`'s soundness and completeness for every block; a Lean application circuit as a block; the Poseidon2 hash chain at `2^19` with v1's targets on it; the emitter's generic `F'` per size and the golden assembly, and the Python checker; 7e's applications in Lean removed | Done, 2026-11-08 |
| 9c | Rust: the package's application interface, the assembler, the IVC over a `StepBuilder` application, the golden assembly byte for byte, the IVC vectors and the Python IVC verifier | Done, 2026-11-08 |
| 9d | Measure `2^19` to `2^23` with an application built in Rust | Done, 2026-11-08 |
| 9e | SPEC, DESIGN, AUDIT, TRUST and the READMEs; an adversarial review | Done, 2026-11-08 |

9b changes the package that Rust loads, so 9b and 9c land as one pull request: Rust's tests fail between them (re-cut 2026-11-08, before 9b started).

**9a.** `formal/ProtogaLattice/Spec/IVC/Scheme/Construction2.lean`, `Lemma17.lean`, `Spec/IVC/` and `Exec/Circuit/FPrime*.lean`.
- **The scheme has `valid`.** `Scheme` gains `valid z ω` beside `step`, and `Transition` requires `valid z_i ω_i` before `z_{i+1} = step(z_i, ω_i)`. `Scheme.ValidRun z ws` holds when each witness is valid at the state before it, the state advancing by `step`. `Complete` quantifies over valid runs only, and an extracted history must be one (`Extraction.Valid`). `transition_unique` holds as before, since `step` is still a function.
- **Lemma 17 proves the history valid.** `Pending.Good` carries `ValidRun z_i ws` for the witnesses extracted so far. Each fold reads `F'`'s transition at the step before, whose `valid z_{i−1} ω_{i−1}` extends it (`good_advance`). The proof grows from 229 to 236 lines.
- **v1's scheme passes `V1IVC.valid` on.** `v1Base` and `lightShape` set it to `True`, so every run at v1 is valid. The honest steps take a valid witness (`proveStep_honest`, `proveStep_zero_honest`), and `NonVacuous` takes an `ω` valid at `z_0`.
- **`F'`'s rows check `F`, not `valid`.** `fprimeFC_sound` takes `ω_i` valid at `z_i` as a hypothesis, and `fprime_sound` and `fprime_encodes` take every witness valid, which v1 gives. `fprimeFill_spec` reads validity off the transition it is given. So `FPrimeCircuit` and `FPrimeEncodes` gain that hypothesis. 9b removes the application stage and gives `valid` its content.
- **The gates (measured).** The build passes, and its `#audit_axioms` output is the same 2,849 lines as before. 14 targets' fingerprints change, 7 of them pinned in `SPEC.md`. No target's axioms change, and only `IVCLemma17` and `V1Knowledge` take (A1). Every emitter rewrites `vectors/` unchanged, and `package_check.py` and `manifest.py` pass.

**9b.** `formal/ProtogaLattice/Implementation/Circuits/Assembly/Block.lean` (new), `FPrime*.lean`, `Size.lean`, `Package.lean`, `Spec/IVC/`, `Export/PackageVectors*.lean`, and `vectors/package_check.py`.
- **An application is a block of rows.** `Block q zw` is a count `k` and R1CS rows in `StepBuilder`'s layout: local column 0 holds 1, columns 1 to `zw` hold `z_i`, `zw + 1` to `2zw` hold `z_{i+1}`, and the block's own `k` columns follow. Its witness is `z_{i+1}` and then its own columns. `Block.step` reads `z_{i+1}` off it, and `Block.valid z ω` holds when every row holds at `(1, z, ω)`, which is 0 past the block's columns. `V1IVC` replaces its fields `ww`, `F` and `valid` with `app : Block q zw`, and `ww = zw + k`, `F` and `valid` become definitions of the block.
- **`F'` runs no application.** `fprimeFC` has 12 stages, and `z_{i+1}` is an input of `zw` columns right after `z_i` in `inSlot`. `fprimeFC_sound` gives the transition for every witness valid at `z_i` whose step is that input. `F'`'s input and output forms are typed by their dimensions (`FPrimeIn`, `FPrimeOut`; `FInput X` abbreviates), so `F'` is one circuit for every block with the same dimensions, by `rfl` (`fpOps_app`). Typed by the whole IVC, that `rfl` made the elaborator evaluate `F'`'s program, and it timed out.
- **The assembly.** `assemble fRows zc ac B` is `F'`'s rows, then the block's rows placed by `blockColumn`: local column 0 becomes the constant, local `c` from 1 to `2zw` goes to circuit column `zc + c − 1`, and the block's own column `j` to `ac + j`, with `zc` the first column of `z_i` (`ziColumn`) and `ac` the first past `F'`'s (`fprimeEnd`). A term on a column past the block's is dropped, as the local assignment reads 0 there. The assembled CCS is `linkedCCS` of it, so the verifier still reads the link rows alone, and `fprimeCCS_eq` gives it as `compileCells`. At v1 in CCS columns, `z_i` is 26 to 29, `z_{i+1}` is 30 to 33, the block's own columns start at 339,008 and its rows at 335,480. The map is increasing, so a row's cells keep their order.
- **The theorems hold for every block.** `fprime_sound`, `fprime_complete` and `fprime_encodes` need the fit only: `8 +` `F'`'s rows `+` the block's rows `≤ 2^ℓ₁`, and `9 +` `F'`'s columns `+ k ≤ 2^ℓ₁`. 9a's hypothesis that every witness is valid is gone. Completeness writes the block's own columns from the witness. `IVCLemma17` and `V1Knowledge` remain the only targets that take (A1).
- **A Lean circuit as a block.** `AppCircuit q zw F` is a formal circuit of `F` on forms of the state, with its column count `k` and soundness. `AppCircuit.block` puts its rows from local column `1 + 2zw` and asserts each coordinate of `z_{i+1}` equal to its result, with the row `0 · 0 = z_{i+1,j} − F_j` that `StepBuilder`'s `finish` writes. Its rows give `z_{i+1} = F z_i` (`block_sound`), and its own fill is a valid witness (`block_complete`); the target is `AppBlock`. The column count is a field, so a concrete block's `k` reduces to a numeral; computed from the circuit, it made the elaborator run Poseidon2's program.
- **The reference application.** `chainF z` is the first 4 elements of DR-008's Poseidon2 on `z` followed by 12 zeros, and `chainApp` is one call of `permCircuit`: 600 columns and rows, so the block has 600 columns of its own and 604 rows. It replaces `posF` and `posApp`. `v1Base` has `zw = 4` and this block. `F'` at v1 takes 334,948 columns and 335,472 rows, its inputs 4,051, and the assembly 339,608 columns and 336,084 rows of 524,288 (`fprimeOn_v1_sized`, `fprimeOn_v1_fits`). The state hash absorbs `9 + 2·4 = 17` elements, and `V1StateHashBinds`, stated for every IVC, holds unchanged. `V1Complete` adds that every `z_0` has a valid witness, the block's own fill. The golden step's transition goes through the generic `transition_base`: checked on the concrete block, the kernel unfolded its rows.
- **The package.** `vectors/package/` holds `ccs.bin.xz` (`F'` with no application: 23,135,838 words, 4,375,172 bytes), `witness.bin.xz` (3,860,485 words, 242,124 bytes), `app.bin.xz` (the reference block at 1,024 with state width 4: 30,738 words, 15,460 bytes), `assignment.bin.xz` (the golden step's assembled assignment: 339,608 words, 1,781,128 bytes) and `fprime_v1.json`. The metadata's `interface` names `zi_column` 26, `z_next_column` 30, `first_column` 339,008 and `first_row` 335,480, which are `F'`'s own column and row counts with the constant, the public columns and the link rows. Its `golden` gives the assembly's `pp` (`57055c35…`), its 23,166,561 words, `z0`, `z1`, the key and the public states. `lake exe pgl-package <ℓ₁> <dir>` writes the generic `F'` at `2^ℓ₁` raw, after assembling the reference block at that size and checking every row on the golden step. `AppCircuit.iter`, `iterApp`, `sizedKind`, `posIter` and the `k` argument are gone.
- **The gates (measured).** The build passes with `--wfail`. Its `#audit_axioms` output has 2,873 lines against 2,849: the 26 new theorems' lines, without those of the 2 deleted ones, and no other line changes. STATUS lists 374 targets, `AppBlock` new; 13 fingerprints change, 6 of them pinned in `SPEC.md`, and no target's axioms change. Only `IVCLemma17` and `V1Knowledge` take (A1). Every other emitter rewrites `vectors/` unchanged; `pgl-package` takes 54 s at `2^19`, with a maximum resident set size of 2.38 GB (the second part's measurement), and rewrites the package byte for byte; `package_check.py` passes in 8 s, and `manifest.py` matches 33 files. At `2^20` the generic `F'` emits in 54 s and 2.6 GB: 336,128 rows and 339,665 columns, 216,308,437 bytes raw. Rust's tests and `ivc_check.py` read the Phase 7 package and fail until 9c.

**9b, second part (2026-11-08).** An independent review of 9b found four gaps. The v1 targets covered the reference block only, nothing tied Rust's assembler or a block's cells to Lean's assembly, `package_check.py` did not pin where the block's rows go, and two numbers were stale. `formal/ProtogaLattice/Implementation/Circuits/Assembly/Assembly.lean` (new), `FPrimeV1.lean`, `Package.lean`, `Spec/IVC/`, `Export/PackageVectors.lean`, the targets, and `vectors/package_check.py`.
- **The v1 targets hold for every block that fits.** `v1Base`, `v1IVC` and `v1Layout` take the block. `V1Fits B` holds when the block's rows after the link rows and `F'`'s, and its own columns after the constant, the public columns and `F'`'s, end within `2^19`. Those counts are computed from `F'` and are 335,480 and 339,008 for every seed and block (`v1_firstRow`, `v1_firstColumn`), and `V1Fits` is the fit `F'`'s theorems take (`v1Fits_iff`). `V1Knowledge`, the completeness and non-vacuity of `V1Complete`, and the `V1FPrimeEncodes` of `FPrimeV1` hold for every block that fits. Each of the three targets also states that the reference block fits, so each implies its text before. Non-vacuity needs a valid witness, so `V1Complete` keeps that every `z_0` has one for the reference block, and `FPrimeV1` keeps the golden step. Defined as constants, the two counts made the kernel run `F'`'s program to unfold them, so `V1Fits` holds them in its body.
- **Rust's assembly is Lean's.** A `CellBlock` is a block as Rust's assembler takes it, its own column count `k`, its used rows and each matrix's cells `(row, column, value)`. `CellBlock.WellFormed` is what the assembler checks. In each matrix every cell comes before the next, by row and then by column, and every cell has a nonzero value, a column below `9 + k` and a row below the used rows. `Block.ofCells` is the block of rows the cells define, and a witness is valid for it exactly when the cells hold at `(1, z_i, ω)` (`Block.valid_ofCells`). `assembleCells` appends each matrix's block cells to `F'` alone's in order, cell `(r, c, v)` on row `first_row + r` and column `cellColumn c`. For cells that meet the invariants and fit, that is `linkedCCS` of `assemble` with the block they define (`assembleCells_linkedCCS`), so it is `fprimeCCS` (`assembleCells_fprimeCCS`). The target is `V1Assembly`. At v1, Rust's assembly of `F'` alone and a block's cells that meet the invariants and fit is the decider key's CCS of `v1IVC seed (Block.ofCells C)`, that block fits, so `V1Knowledge` and `V1Complete` hold for it, and its validity is the cells holding. `ccs.bin` holds `F'` alone (`xc_alone_v1`). `v1Alone` is `noncomputable`, since the executables computed it with `compile`'s dense forms when they started and overflowed the stack (measured). The module is 423 lines of list lemmas (measured, `wc -l`). `V1Assembly` leaves out knowledge soundness itself, which follows from `V1Knowledge` at the block it gives, so `IVCLemma17` and `V1Knowledge` stay the only targets that take (A1).
- **The checker pins the block's rows.** `region.bin.xz` holds the block's region of Lean's golden assembly, each matrix's cells from row 335,480 on, read off the CCS that `xc_eq` proves is `fprimeCCS`, 10,241 cells in 30,726 words and 15,360 bytes. `fprime_v1.json`'s `files` lists it, and its `theorems` add `xc_alone`, `assembleCells_fprimeCCS`, `xc_alone_v1`, `v1Assembly_target` and `v1Knowledge`, since a user never runs Lean and the package is where they find what it rests on. No other field or file changes. `package_check.py` compares its own assembly's region with it cell for cell. The review's mutations of the checker that put the block's rows one row down or in reverse order pass the old checker and fail the new one at cell 0 of matrix 0, and the one that moves its own columns one column right fails both (measured).
- **The gates (measured).** The build passes with `--wfail`. Its `#audit_axioms` output has 2,896 lines against 2,873, the 23 new theorems' lines, and no other line changes. STATUS lists 375 targets, `V1Assembly` new. 3 fingerprints change, `V1Knowledge`, `V1Complete` and `FPrimeV1`, the first 2 pinned in `SPEC.md`, and no target's axioms change. Every other emitter rewrites `vectors/` unchanged. `pgl-package` rewrites the package byte for byte in two runs at `2^19`, of 54.6 s and 55.8 s, with a maximum resident set size of 2,380,054,528 and 2,380,185,600 bytes (`/usr/bin/time -l` on the compiled `.lake/build/bin/pgl-package`, and 2,380,070,912 bytes through `lake exe`). The first part's 2,886,057,984 bytes, measured through `lake exe`, were Lake's own build step and not the emitter's: `lake build pgl-package` with nothing to compile peaks at 2,887,270,400 bytes in 3.6 s, and the compiled emitter after it at 2,380,152,832 to 2,380,300,288 bytes in three runs of 54.5 to 55.0 s (`/usr/bin/time -l`, measured 2026-11-08). `package_check.py --pack` passes in 9 s, and `manifest.py` matches 34 files.

**9c.** `crates/protogalattice/src/assembly.rs` and `src/circuits/chain.rs` (new), `src/ivc/`, `src/package.rs`, `src/setup.rs`, `src/builder.rs`, `examples/ivc_vectors.rs`, `vectors/ivc/`, `vectors/ivc_check.py` and `fuzz/`. 9b's second part and 9c ran on branches from one commit, and `169e9a9` stacks them.
- **Rust attaches an application to Lean's `F'` (`a61df81`).** `Assembly::new` takes Lean's package and a `StepBuilder<R1cs>` circuit and attaches the circuit as Lean's `assemble` does. `F'`'s cells come first, then the block's from `F'`'s first free row, with the block's state on `F'`'s input columns of `z_i` and `z_{i+1}` and its own columns after `F'`'s. Rust derives where the block goes from the package. The state width is `F'`'s `w`, `z_i` follows the input slot's head, the first row is one past the last row of `F'`'s CCS that has a cell, and the first column follows the circuit's columns. The assembler checks every invariant `StepBuilder` keeps at its boundary, since Lean's theorem on cells assumes them. In each matrix the cells are in row order, the columns strictly increase within a row, no value is zero, every column is below `9 + k` and every row is below the block's used rows. It also rejects a `Pow7` block, another state width, a block that does not fit `2^ℓ₁` and a package whose input slot cannot take the state (`assembly::AssemblyError`). `builder::StepCircuit` now records its used columns, so the reference block's `k` is Lean's 600, not the padded 1,015. The package records its used rows and rejects a cell that reads past its own columns.
- **The reference application in Rust (`a61df81`, `e5a356e`).** `circuits::chain` builds the reference chain with `StepBuilder<R1cs>`, as a user builds an application. Its CCS is `app.bin` byte for byte, and assembled with `F'` it gives Lean's interface, the assembly's 23,166,561 words and the golden `pp`. The assembly has 7,722,182 cells, 7,711,941 of `F'`'s and 10,241 of the block's (counted from `ccs.bin.xz` and `app.bin.xz`).
- **The IVC runs an application built in Rust (`6e7411d`).** `Ivc::start` takes an assembly, and `Ivc::step` takes the step's private inputs instead of the next state. A step runs the block's `execute` on `z_i`, which gives `z_{i+1}` and the block's own columns. It writes `z_{i+1}` into `F'`'s new input columns for it and runs Lean's witness program for `F'`'s columns. The slot holds `z_0`, `z_i` and `z_{i+1}`, so `Ivc::start` checks that it is `3 zw` wide beside the fixed fields. A step that fails leaves the run as it was, since `execute` runs before any proving and the fold reads the last assignment without consuming it. The exception is `IvcError::Package`, a package whose witness program its own rows reject. `z_{i+1}` is declassified under a new reason, `Reason::NextState`, which `crates/protogalattice/tests/ct_boundary.rs` reviews, and the block's own columns stay secret up to the step prover.
- **The IVC vectors over the assembled `F'` (`b766997`).** `crates/protogalattice/examples/ivc_vectors.rs` proves two steps of the reference application from the golden `z0`. The run's `pp` is the golden assembly's, its second state is the golden `z1`, and two runs give the same bytes. The schema becomes `pgl-vectors/ivc/v2`, with states of 4 elements. `vectors/ivc_check.py` assembles `F'` and `app.bin` itself at the package's interface and runs its final check over the assembled cells.
- **The assembler, fuzzed (`3e2f41f`).** The verifier parses Lean's package to build its key, so the `assembly` target loads arbitrary bytes as a package and attaches a small block of the package's state width. It checks that the assembled CCS has `F'`'s words and three per block cell, and that it reads back from them. A run of 60 s took 6.6 million inputs with no failure.
- **The fix round.** It closed two gaps, each with a test.
  - A run takes at most `L` steps (`1b1502e`). A run of `n` steps folds `n` times, the last in `Ivc::finish`, so the cap of `L` folds allows `L` steps. `Ivc::step` took step `L + 1`, which folded `w_L` and left `Ivc::finish` no fold, so the run could never give a proof. It now refuses that step first, with `IvcError::Full`, before the application runs, and the run stays as it was. `tests::ivc::a_run_takes_at_most_l_steps` checks it at `L = 2` on a small `F'` at `2^11` and `κ = 2`, in the debug suite.
  - A setup must be the assembly's (`5d7be43`). `F'` alone is a complete v1 CCS in which `z_{i+1}` is free. `Package::ccs` was public, and the review ran a counter's step under a setup on `F'` alone and had `ivc::verify_ivc` accept its proof under a key on `F'` alone. `Ivc::start` now refuses a setup whose CCS is not the assembly's, with `IvcError::ForeignSetup`, before anything else. It compares the setup's summary, private cells and assignment length with `F'`'s cells and the block's placed ones as they come (`Setup::is_setup_of`, `ccs::splits_into`), so the run builds no third copy of the CCS, 2 GiB at `2^23`. `Package::ccs` is now `pub(crate)`, so an application's only public CCS is `Assembly::to_ccs`.
- **The IVC verifier's key (`d6e7a7c`, after 9d).** On 2026-11-08 the owner asked "shouldnt the verifier recompute the key form the circuit itself? trusting thta the prover gives u the correct one seems like the wrong approach", and then said "yes" to making the wrong key impossible to compile. The verifier already recomputed the key, since the prover sends only `n`, `z0`, `zn` and the proof. The gap was in the verifier's own code. `ivc::verify_ivc` took any `DeciderKey`, and a key built from `F'` alone accepts state chains that follow no application. Now `ivc::IvcKey` wraps the decider key, and only `IvcKey::new(assembly, profile, seed)` builds one, so the key's CCS is always an assembly's. `ivc::verify_ivc` and `FinalProof::from_bytes` take an `ivc::IvcKey`, and two compile-fail examples on it pass a `DeciderKey` in each place. `DeciderKey::new` stays for applications that fold without recursion. `IvcKey::new` takes the assembly by value, so a verifier that builds its key before it reads the proof never holds the assembly and the proof together. The IVC vectors regenerate unchanged, and the memory example's three-step proof digest is still `7fc99d62…1ad3`.
- **The gates (measured).** At `169e9a9` Lean builds with `--wfail`, every check script passes, `pgl-package` rewrites only `fprime_v1.json`'s theorems, `package_check.py` and `ivc_check.py` pass, and `cargo test` gives 82 passed and 8 ignored.

**9d.** `crates/protogalattice/examples/memory/` and `crates/DESIGN-HISTORY.md` (open question 6). A user picks the size their application needs, so 9d measures what each size costs with an application that fills it.
- **An application that fills each size, built in Rust.** `memory --chain <k>` makes each step `k` links of the reference chain, built with `StepBuilder<R1cs>` and attached by `Assembly::new`, as a user's application is. One link is `circuits::chain`, which the library keeps for the golden vectors, and with one link the example's three-step proof at `2^19` is `169e9a9`'s byte for byte (measured, three runs of each binary, alternating). The largest `k` that fits after `F'` is 308, 1,181, 2,928, 6,422 and 13,411 at `2^19` to `2^23`. The application's own columns bind, and one more link fails `Assembly::new` with `AssemblyError::Columns` at every size (measured). `measure.py` and `profile.py` pass `--chain` on, `measure.py` records each run's CPU time, and the example reports the application's cells. The library is unchanged.
- **The numbers (measured 2026-11-08 at `04a1b04` on the Mac mini, an Apple M5 Pro with 18 cores, three runs of three steps at each size with one digest each, then three runs of `ivc::verify_ivc` on a saved proof).** From `2^19` to `2^23` a step that folds takes 8.4, 16.8, 32.9, 62.9 and 124.0 s, each within 3% of its median, and the run peaks at 1,214, 2,197, 4,148, 7,343 and 14,640 MiB. `ivc::verify_ivc` takes 2.7, 5.3, 10.3, 19.7 and 38.2 s, and the verify process peaks at 777, 1,470, 2,866, 5,429 and 10,419 MiB. With the reference application at `2^23` a step takes 74.0 s and the run peaks at 9,826 MiB. So the owner's limit holds for an application that fills `2^23`, by 1,744 MiB. Lean's emitter writes each size's package in 53 to 56 s and 2.4 to 2.6 GB.
- **What a step costs.** About 8.5 µs per element of `m`, on about 12 cores, and 0.35 µs per cell, mostly in `ccs::claims` on the main thread (a samply profile at `2^21`). A full application's cells are 40% of a step at `2^23`, and the two terms, fitted on `2^23`'s two applications, give every other size within 5% (inferred). Decision 4's reason holds. With the reference application a step takes 74.0 s at `2^23` against 7.1 s at `2^19`, 10.5 times. The setup and the decider key hash three words per cell into the pp digest on one core, 0.40 to 0.43 µs per cell, 62 s for a full `2^23`.
- **Against 7e.** A step is 4 to 7% slower than 7e's, and 9d's applications have 8 to 12% more cells, which account for most of it (inferred from the setups' times). Run the same day and alternating, 7e's binary folds its v1 package in 7.8 s (7.5 to 8.6) and 9d's binary today's v1 package in 8.1 s (7.9 to 9.7), so the code did not get slower. The run's peak at `2^23` is 2,815 MiB higher. About 550 MiB of it is the extra cells. The rest is where the allocator puts two of the run's 2.6 GiB vectors. 7e freed its 3.1 GB CCS file's bytes, and those vectors took that block (inferred from 7e's footprints), while 9d's file is 186 MB. A run with a 3.1 GB block freed first peaks 2,421 MiB lower (measured, one run each).
- **The wasm32 verifier.** Counting the heap as a wasm32 build allocates it at `2^22`, the example's order, which reads the proof first and keeps the assembly, peaks at 6,147 MiB. A verifier that builds the assembled CCS, drops the assembly and only then reads the proof peaks at 3,956 MiB, 140 MiB under 4 GiB before the allocator's own overhead (measured with 7e's probe, adapted to Phase 9's API).
- **A note of 2026-11-08, after these measurements.** The key type of 9c's last bullet came after 9d (`d6e7a7c`). `IvcKey::new` takes the assembly by value and drops it, so a verifier that builds its key before it reads the proof is in the second order above, as the memory example now is (inferred; the wasm32 count was not run again). At v1 with the reference application, the example's verify path then peaks at 712.0 MiB against 727.1 MiB, and the footprint of `ivc::verify_ivc` itself at 482.6 MiB against 726.5 MiB (measured with `measure.py --verify`, three runs of each binary, on v1's pinned package). On the raw `pgl-package 19` package the maximum resident set size is 532.7 MiB at `d6e7a7c` against 688.8 MiB at `7bd7264` (`/usr/bin/time -l`, three runs each, on a proof that `d6e7a7c`'s memory example wrote, measured by the review of Phase 9). The verify peaks above, at `2^20` to `2^23`, were not measured again.
- **A follow-up of 2026-11-09, every core in a step (`ca3e60a` against `591293f`).** After a benchmark against SuperNeo the owner said "yes" to spreading the serial part of a step over the cores and to link-time optimization. `ccs::claims`, the sum-check's position tables and `StepKernels::next_witness` now run on every core, the release profile turns on fat LTO, and `Ivc::finish` moves the run's witness into the final proof instead of copying it. No proof's bytes change. A step that folds takes 3.77 s against 7.74 s at `2^19` with 5 links (three runs of 64 steps each), 15.4 s against 30.4 s at a filled `2^21`, and 57.7 s against 120.5 s at a filled `2^23`, on 16.7 to 16.9 cores where it was 8.4 to 9.4. `ivc::verify_ivc` takes 1.57 s against 2.22 s on a proof of 64 steps at `2^19`, and 6.45 s against 9.54 s at a filled `2^21`. The filled run at `2^23` peaks at 13,409 MiB against 14,640 MiB, so the owner's limit holds by 2,975 MiB. Before the witness moved, the parallel prover's run peaked at 16,097 MiB. Its live heap was the serial prover's (`vmmap`, 485,159 allocations in 9.2 GiB in both). The difference was freed blocks that macOS took back from the slower run before its peak and not from the faster one. A step is now bound by the commitment and the sum-check's round evaluations, 89% of its wall time, on 17 of the 18 cores (a samply profile at v1). `crates/DESIGN-HISTORY.md`'s open question 6 has the table, each change's effect and what is left open (measured on the Mac mini, the binaries in turns).
- **A second follow-up of 2026-11-09, the witness's public padding (`d334d85` against `baf59f8`).** The owner chose it from an estimate of the routes to SuperNeo's 1.70 s ("lets go with your recommendation"). With 5 links the assembly fills 342,008 of `2^19` columns, and every witness is zero after them. `Assembly::to_ccs` now declares those columns as the assignment's length, the step prover pads the rest itself, and its commitment, its sum-check and its next witness stop at the live positions. The IVC verifier's opening passes over the entries that are zero, by value, since it does not trust the witness. No proof's bytes change, and no declassification was added. A step that folds takes 2.37 s against 3.45 s at `2^19` with 5 links (three runs of 64 steps each), and the same time at a filled `2^19`, 3.73 s against 3.71 s. `ivc::verify_ivc` takes 1.02 s against 1.51 s on a proof of 64 steps. With the reference application in the package of `2^20` a step takes 2.44 s against 7.09 s, so a step's time now follows the columns an assembly fills and not the package's size. A step is bound by the commitment and the round evaluations on the live positions, 85% of its wall time on 17 cores (a samply profile at v1). `crates/DESIGN-HISTORY.md`'s open question 6 has the table, the premise's test, each change's effect and the arguments (measured on the Mac mini, the binaries in turns).
- **A note of 2026-11-10, DR-019's unit 3.** The sizes in this record are those of its dates. Since DR-019's unit 3 a product in `F'` is two squares and each coefficient of a sampled challenge is a column. `F'` takes `344846 + 710 (ℓ₁ − 19)` columns and `345370 + 710 (ℓ₁ − 19)` rows, a block's first row is `345378 + 710 (ℓ₁ − 19)` and its first own column `348906 + 720 (ℓ₁ − 19)` (`fprimeOn_v1_sized`, `v1_firstRow`, `v1_firstColumn`). The sampler takes 79 rows, a product in `E` 6 and a product in `R_q` 166. At `2^19` the reference assembly uses 345,982 rows and 349,506 columns. DR-019 has the counts and the reasons.
- **A note of 2026-11-10, DR-019's units 4 to 6 (`1349743`).** `F'` and every block have the row `a·b·b = c`, and v1's package is `F'` at `2^18`, where a block's first row is 188,974 and its first own column 192,492 (`FPrimeV1`). `V1Knowledge`, `V1Complete`, `V1Assembly` and `FPrimeV1` hold at every `ℓ₁` from 18 to 23. With 5 links a step that folds takes 1.435 s at `2^18` (1.423 to 1.566, five runs of 64 steps) and 1.455 s at `2^19` (1.448 to 1.465), against 2.37 s above and SuperNeo's 1.70 s. With 100 links it takes 1.680 s and with 232, the most that fit `2^18`, 1.992 s (six runs of 9 steps each). A link adds 2.5 ms, so a step crosses 1.70 s at about 110 links (inferred). `ivc::verify_ivc` takes 0.588 s on a proof of 64 steps at `2^18`, the final proof is 88,112,517 bytes, and the proving process of a 64-step run peaks at 692 MiB (all measured on the Mac mini). A step is still bound by the commitment and the coefficient rounds on the live positions, 80% of its wall time, and a folding step keeps 16.3 cores busy. `crates/DESIGN-HISTORY.md`, open question 6, has the tables, the method and what limits a step.

**9e.** `SPEC.md`, `crates/DESIGN.md`, `AUDIT.md`, `TRUST.md`, `README.md`, `formal/README.md`, `vectors/README.md`, this record, and seven comments in `crates/protogalattice/src/` that still named the run verifier.
- **What the documents say.** Lean emits only the generic `F'`, one package per size from `2^19` to `2^23`. A user builds an application with `StepBuilder<R1cs>`, and `Assembly::new` attaches it in Rust. At v1, Lean proves that the assembly on cells that Rust performs is, for every block that meets `StepBuilder`'s invariants and fits, the decider key's CCS of an IVC that Lean proves knowledge sound (`V1Assembly`, `V1Knowledge`), and that `ccs.bin` holds `F'` alone (`xc_alone_v1`). At `d6e7a7c` these v1 targets hold at `2^19` only, and another Phase 9 unit, in progress, states them at every size to `2^23`. Rust's assembler itself is tested, not proved. The verifier's key is an `ivc::IvcKey`, which only an assembly builds. At `d6e7a7c` `IvcKey::new` does not check the profile against the one `F'` was emitted for, and accepts `L = 65` or `κ = 2` (found by the review of Phase 9). Another Phase 9 unit, in progress, makes the IVC path refuse any other profile. (Note of 2026-11-08. Both units landed after this paragraph. The targets hold at every size, in the paragraph "9b at every size" below, and the IVC takes its profile from the package, in "The profile" below.)
- **The interface at every size (measured 2026-11-08).** Rust derives the block's first row as one past the last row of `F'`'s CCS that has a cell, and Lean's metadata gives it as `4 + 4 + |fRows|`, the link rows and `F'`'s rows. At `2^19`, `tests::package::fprime_v1` and `tests::assembly::golden_assembly` check that the two agree and that Rust's interface and `pp` are the metadata's. At `2^20` to `2^23`, the compiled `pgl-package <ℓ₁> <dir>` of `d6e7a7c` wrote each package and printed the reference assembly's `pp`, in 55.8 to 56.7 s each. A test that was not committed then attached `circuits::chain` to each package in Rust. At every size Rust's interface was the metadata's, its first row was `4 + 4 + |fRows|` (336,136, 336,792, 337,448 and 338,104), and its `pp` was Lean's.
- **The IVC vectors' size (measured 2026-11-08).** `vectors/ivc/final_v1.bin.xz` is 12,714,976 bytes, almost all of it `U_{n+1}`'s witness. That witness's centred coefficients lie in `[−147, 152]`. Written as 2-byte signed values before xz at preset 9e, the file would be 12,361,388 bytes, 2.8% smaller (a script on the committed file).
- **The counts (measured).** At `d6e7a7c` the Rust in `crates/` is 10,558 lines in 72 files, counted as `wc -l` counts. With this unit's comments, which change no line count, `cargo test` gives 85 passed, 0 failed and 8 ignored. Two of the passes are the compile-fail examples on `ivc::IvcKey`.

**9b at every size (2026-11-08).** An independent review found that v1's targets covered `2^19` alone. `v1IVC`'s type fixed `ℓ₁ = 19`, and `V1Assembly` required `335480 + used ≤ 2^19`. So a block too large for `2^19`, such as the review's 188,809 rows, went to a package at `2^20` to `2^23` that `Assembly::new` and `IvcKey::new` accept and no theorem covered. `formal/ProtogaLattice/Exec/Circuit/FPrimeV1.lean`, `Package.lean`, `Exec/IVC/Knowledge.lean`, `Complete.lean`, `Export/PackageVectors.lean` and the targets.
- **v1 at every size.** `v1Base`, `v1IVC`, `v1Layout`, `v1Relations`, `V1Fits` and `v1Alone` take the size through `4 + 4 < 2^ℓ₁`. The emitter's `base` was `v1Base` at every size, so it is gone with `base_v1`, and `fprimeRowsOf_base` is now `fprimeRowsOf_v1Base`. `V1Knowledge`, `V1Complete`, `V1Assembly` and the part of `FPrimeV1` for every block hold at every `ℓ₁` from 19 to 23, and each states that the reference block fits at that size. `FPrimeV1`'s golden step stays at `2^19`. At `ℓ₁ = 19` each target implies its text at `d6e7a7c`, which a scratch file checks with `d6e7a7c`'s definitions copied and each shown equal to the new one at 19.
- **The interface at each size, proved.** `F'` takes `334948 + 656 (ℓ₁ − 19)` columns and `335472 + 656 (ℓ₁ − 19)` rows, and its inputs `4051 + 10 (ℓ₁ − 19)` (`fprimeOn_v1_sized`, `inSlot_width_v1`). So a block's first row is `335480 + 656 (ℓ₁ − 19)` and its first own column `339008 + 666 (ℓ₁ − 19)` (`v1_firstRow`, `v1_firstColumn`), and `zi_column` is 26 at every size. These are the `first_row` and `first_column` of each size's `fprime.json`, 335,480 to 338,104 and 339,008 to 341,672. Each size is `fprimeFC_sized`'s formula, which the kernel evaluates at that `ℓ₁` in about 0.12 s per size and per count (measured). Evaluating `F'`'s rows themselves in the kernel at `2^19` ran for 167 s, peaked at 52 GB and got stuck (measured).
- **The hypotheses at each size.** `fprime_encodes` needs `ℓ₀ + ℓ₁ < 2^32`, `4 + 4 < 2^ℓ₁` and the fit, `fprimeFC_sized` needs `1 ≤ ℓ₁`, and `pubCells_linkedCCS` needs `9 ≤ 2^ℓ₁`. Each holds from 19 to 23. `v1Gamma`'s bound `foldOut + (64 − k) · 336`, the relations' `1` and `chainMSIS`, Lemma 17's premises and the completeness theorem's hypotheses read only `q`, `μ`, `M`, `b`, `L`, `T` and the challenge set, and none of these changes with the size. DR-012 sizes Module-SIS at κ = 29 and `β_∞ = chainMSIS` for key widths up to `2^23` (item 7), and the step's knowledge error for a square R1CS of `2^23` rows (item 3). So no size from 19 to 23 fails a hypothesis.
- **The packages name the theorems.** The raw packages' `theorems` add `fprimeV1`, `xc_alone_v1`, `v1Assembly_target` and `v1Knowledge`, which `fprime_v1.json` already lists, so v1's package does not change. `pgl-package <ℓ₁> <dir>` now refuses an `ℓ₁` outside 19 to 23, since no target covers it there. `V1Complete` is in neither list, as before.
- **The gates (measured).** The build passes with `--wfail`. Its `#audit_axioms` output has 2,895 lines against 2,896, since `base_v1`'s line is gone and `fprimeRowsOf_base`'s is renamed, and no other line changes. STATUS lists 375 targets. 4 fingerprints change, `V1Knowledge`, `V1Complete`, `V1Assembly` and `FPrimeV1`, and the first 3 are pinned in `SPEC.md`. No target's axioms change, and only `IVCLemma17` and `V1Knowledge` take (A1). `pgl-package` rewrites v1's package byte for byte in two runs of 56.6 s and 56.2 s, with a maximum resident set size of 2,380,054,528 and 2,380,038,144 bytes, `package_check.py --pack` passes in 9 to 11 s, and `manifest.py` matches 34 files. At `2^20` the emitter writes `ccs.bin` and `witness.bin` byte for byte as 9d's run did, in 56.4 s and 2,617,065,472 bytes, and its `fprime.json` differs only in the four names. A second run at `2^20` took 69.5 s while `doc_names.py` ran a Lean process beside it.

**The review of Phase 9 (2026-11-08).** Two reviewers had the same brief, the commits after `da10e62` up to `d6e7a7c` with their claims, and each finding needed a run. Codex found nothing it could reproduce, but its sandbox refused a scratch directory, so it compiled no probe. It ran the release tests, the builder and secret-boundary tests, both Python checkers and one mutation of the block's rows, which `package_check.py` rejected. A fresh Claude reviewer found four things, none of which lets a prover make an honest verifier accept a false claim at `2^19`.
- v1's targets covered `2^19` alone, while the packages at `2^20` to `2^23` have keys that no theorem covered. "9b at every size" closes it.
- AUDIT's and DESIGN's 689 MiB verify peak predated `d6e7a7c`. 9e labels the figures by commit.
- The profile was not checked against `F'`. A setup under `L = 10` or `L = 65` passed `Ivc::start` and failed step 0 as a broken package, and `IvcKey::new` built keys under `L = 65` and `κ = 2`. "The profile" closes it.
- One commit message gave 33 manifest files where its tree has 34, since it was written before `region.bin.xz` and then rebased, and the unit table said 9c was to do. The table is fixed, and the message is left as written.

**The profile (2026-11-08).** Lean emits `F'` for v1's profile alone (κ = 29, b = 2, L = 64), and its theorems cover only that profile. The profile is now the package's. `Package::from_bytes` gives v1's and `Package::profile` returns it. `IvcKey::new(assembly, seed)` takes no profile and returns no error. `Ivc::start` refuses a setup under any other profile with `IvcError::Profile`, before it compares the CCS, so `IvcError::Package` means a row of the package's own program failed.
- The crate's unit tests set another profile on their small fixtures through a `cfg(test)` setter, which no other build has. The fixture of the fuzz target `final_proof.rs` moved to v1's profile, since a cargo feature would reach every crate in the graph once one turned it on.
- Tests cover setups under `L = 10`, `L = 65`, `κ = 3` and `b = 1` on the small fixture, and `L = 10`, `L = 65` and `κ = 2` on Lean's package. Each fails with the check removed. A compile-fail example shows that `IvcKey::new` takes no profile.
- `cargo test` gives 88 passed and 9 ignored, `vectors/ivc/` regenerates byte for byte, and the memory example's digest is unchanged (measured).
- `Setup::new` still takes a profile, since it serves applications that fold without recursion, and `Ivc::start` refuses a wrong one.

**An application may ignore a state value (2026-11-09).** `StepBuilder::finish` refused a circuit in which no cell reads some input state column (`BuildError::UnreadState`, DR-014 decision 2). So an application that ignores one of its 4 input values on purpose had to add a read it does not need. The rule came with DR-014's linked runs, whose run verifier Phase 8a deleted. In this IVC `F'`'s state hash binds `z_i` whatever the block reads, and DR-014 calls an unread column "the application's statement, not a protocol fault". SuperNeo's `ApplicationBuilder::finish` has no such check (read at `c2481d319`, SuperNeo's `main`). Its errors are the sizes, a variable's scope, the witness's length and an unsatisfied row. It ships an optional report of where each column occurs instead, which "does not infer whether those occurrences are sufficient". The owner asked what SuperNeo does and said "yes" to doing the same.
- `BuildError::UnreadState` and its check are gone. The two tests that asserted it are replaced by `tests::ivc::an_application_may_ignore_a_state_value`. Its application reads `z_3` only in an assertion whose read cancels, so no cell reads `z_3`'s column. It attaches to the small `F'` at `2^11`, one step verifies, and the proof is refused with `IvcReject::OutputHash` from a `z_0` that differs only in `z_3`. Under the old rule the test fails at `finish` (measured).
- Nothing else relied on the rule. `Assembly::new` checks the cells' order, values, columns and rows, never which columns they read. Lean's `Block` and `V1Assembly` never required a read, and no Lean file changes. DR-014 has a dated amendment, and AUDIT's owner decision on the rule is gone.

**The IVC vectors keep a digest of the final proof (2026-11-09).** `vectors/ivc/final_v1.bin.xz` was 12,714,976 bytes, nearly all of it `U_{n+1}`'s witness, and a narrower encoding would save only 2.8% (9e). CI's Rust job already regenerated the vectors and required them unchanged. SuperNeo commits no proof files. It pins a large output by a digest, such as its fixture `nebula-memory-v1-digest.json`, which holds a row count and a digest (read at `c2481d319`). The owner asked what SuperNeo does and said "yes" to doing the same.
- `crates/protogalattice/examples/ivc_vectors.rs` writes the raw proof to `vectors/ivc/final_v1.bin`, which git ignores. `ivc_v1.json` records the proof's length and SHA-256 (`final_bytes`, `final_sha256`) beside the cases and offsets, and its schema becomes `pgl-vectors/ivc/v3`.
- `vectors/ivc_check.py` requires the file's length and SHA-256 to be the recorded ones before it verifies anything, and exits 1 with the cargo command when the file is missing. It still verifies the run and every case on its own. `--pack` is gone, and CI runs `python3 vectors/ivc_check.py`.
- `vectors/ivc/final_v1.bin.xz` is deleted, so the repository's tree loses 12,714,976 bytes, and the manifest lists 33 files. The proof the example writes is the deleted file's content byte for byte, and two runs give the same `ivc_v1.json` and the same proof (measured).
- An outside implementer gets the proof with one command, `cargo run --release -p protogalattice --example ivc_vectors` (`vectors/README.md`).

## Cost

- **A step's witness:** at least `2^19` ring elements, 176,160,768 bytes (168 MiB) (computed, item 4).
- **A step's proving time:** 5.46 s at `2^19` on all cores of an Apple M5 Pro, on an R1CS chain (measured, item 4).
- **The final proof:** one bundle, `U_n`, the state and the witness of `U_{n+1}`. It no longer grows with the number of steps, except through the witness's width.
- **Lean:** 20,000 to 40,000 new lines, about half of them ported (guess). SuperNeo needed 280,710 lines, but 178,759 of them lower SuperNeo's circuit to a physical layout and export it (read).
- **Audit scope:** grows by the DSL, the gadgets, the two circuit theorems, the IVC theorems, Lean's package exporter, and the Rust driver, loader and witness interpreter. Rust has no circuit synthesis to audit. (Phase 9 adds Rust's assembler, which attaches an application to `F'`, 2026-11-08.)

## What the owner decided

1. Accept the security statement in item 5, including its limits: the proof gives no concrete figure at 64 steps, and the claim there rests on (A1).
2. Keep the cap at 64 folds, so at most 64 recursive steps (item 6). Reversed by the owner on 2026-11-10 (DR-020). The cap bounds a slot's depth, and a run has no cap. Restored by the owner on 2026-11-17 (DR-027): v1 drops the refresh, so a run has at most 64 steps.
3. Replace DR-014's run package and `verify_run` with the final proof (item 1).
4. Applications never go through Lean: Lean emits only the generic `F'`, a Poseidon2 application stays in Lean for the golden vectors, and the state is 4 field elements (Phase 9, 2026-11-08).
5. The IVC verifier builds its key from the assembly it makes itself, never from the prover, and a key on any other CCS does not compile (Phase 9c, 2026-11-08, after the owner asked "shouldnt the verifier recompute the key form the circuit itself?" and said "yes" to making the wrong key impossible to compile).

The shape of the constraint system is not the owner's call: Phase 0's measurement decides it (item 4).

## Open

- **`F'` at full size.** Phase 9d measured `F'` from `2^19` to `2^23` with an application that fills each size (`crates/DESIGN-HISTORY.md`, open question 6). Since the follow-up of 2026-11-09 a run at `2^23` peaks at 13,409 MiB, under the owner's 16 GiB, and a step takes 57.7 s on the Mac mini, against 14,640 MiB and 124.0 s in 9d. About 3.0 GiB of the peak is blocks the steps freed and the allocator still holds (inferred from a `vmmap` taken before the witness moved).
- **The setup's pp digest runs on one core.** The setup and the decider key hash three words per cell into the pp digest on one core, 0.40 to 0.43 µs per cell, 62 s at a full `2^23` (Phase 9d). In 9d this item also said that `ccs::claims` ran on one core. A step cost about 8.5 µs per element of `m`, on about 12 cores, and 0.35 µs per cell, mostly in `ccs::claims` on the main thread, so a run whose application filled its size kept 7.6 of the Mac mini's 18 cores busy.

  **Phase 9 follow-up, 2026-11-09.** `ccs::claims` now splits each claim's sum over the threads, and the sum-check's position tables and `StepKernels::next_witness` run on every core too (`591293f`, the follow-up under 9d). A filled run keeps 16.7 to 16.9 cores busy. At `2^23` a step takes 55.3 s with the reference application and 57.7 s with the filled one, so the application's 144 million cells cost about 2.4 s, about 0.02 µs each, where they cost 50.1 s (measured, one run of the reference). What bounds a step now is the work in the commitment and the sum-check's round evaluations, not a serial region.

  **Second follow-up, 2026-11-09.** That work now runs over the columns an assembly fills and not over `m` (the second follow-up under 9d). The figures here are for applications that fill their size, which it leaves as they were (measured at `2^19` only).
- **One kernel's time moves with the build.** At v1 `591293f`'s binary folds a step 3 to 7% slower than `631fc36`'s, which differs only in `Ivc::finish`. The hot kernels' machine code is the same in both, at other addresses, and a profile puts the difference in the sum-check's round evaluations. Aligning loops or functions to 64 bytes did not remove it, and the cause is not found (`crates/DESIGN-HISTORY.md`, open question 6).
- **`StepBuilder`'s spare capacity.** Its cell vectors keep capacity they grew into and never touch, 1,768 MiB of a live heap that peaks at 12,226 MiB in a run that fills `2^23` (Phase 9d, a counting allocator on two steps). At `2^22` the assembly's cell vectors hold 1,984 MiB of capacity for 1,053 MiB of cells (Phase 9d, the wasm32 count).
- **The application's cells are held twice.** The prover's run holds them in the application's circuit, which `execute` reads, and in the setup, 2.1 and 2.3 GiB at `2^23` (Phase 9d). The verifier holds the assembly and the assembled CCS together while `IvcKey::new` builds its key, and its footprint at v1 peaks there, at 711.4 MiB (`d6e7a7c`). An `Assembly::into_ccs(self)` that built the CCS from the assembly's own cells, instead of copying them, would hold one copy there (inferred, not built).
- v1 is not zero-knowledge, and the final proof still carries `U_{n+1}`'s witness in the clear (DR-002), from DR-020 both slots' witnesses, and since DR-027 one again. Recursion does not change that.

## Sources

- HyperNova, Section 6.3, Construction 2, and Appendix H.3, Lemmas 17 (completeness) and 18 (knowledge soundness). [IACR ePrint 2023/573](https://eprint.iacr.org/2023/573)
- Khovratovich, Rothblum and Soukhanov, ePrint 2025/118. Fenzi, ePrint 2026/1838. Deo and Tremblay Thibault, ePrint 2026/1127. The osROM, ePrint 2025/1663. BCLMS, ePrint 2020/1618, for constant-depth PCD.
- SuperNeo at `9e59fd5` (local clone), the files named above.

## Recursive extractor machine costs

For the single-function v1 claim, use the fixed-depth recursion in [HyperNova, Appendix H.3](https://eprint.iacr.org/2023/573). Each new fold adversary runs on its parent’s random tape together with the private bit string supplied to its parent extractor. The v1 model frames the fresh bits before the original tape bytes. It charges finite control and expected machine transitions at each stage, and lets the child budget depend on the parent and extractor budgets. The clear-history theorem retains the resulting machine certificates along the chain. Its fold-knowledge hypothesis at fixed setup and the pre-setup adaptive game have separate quantifiers.

The earlier typed-coin model allowed an arbitrary cost-free relabeling before the child replayed a tape. `Security.recursive_closure_fixed_wire` proves that such relabelings can require more finite programs than the stage budget allows. `PhysicalRecursiveStage.recursive_closure` now uses physical bits. `Security.recursive_fold_projection` supplies the first operation on a framed stage. On the same child input, `Security.recursive_extractor_replay` computes the selected extractor’s encoded answer with no fresh randomness. The adapter adds 33 units of finite control and at most `2X + 4` expected steps at input length bound `X`. `PhysicalRecursiveStage.finished_successor` replays the parent when every parent record is finished. `Security.recursive_successor_inputs` computes both the parent record and the extractor answer from one child tape and returns them as a framed pair. The time bound sums the cost of each run and the scans of the input and outputs. The pending-fold update takes this pair.

When restricting the attacker to tapes accepted for one application, its running time can be concentrated on those tapes. `Security.recursive_application_tapes` uses the original bit strings and bounds the conditional mean by the full mean budget times a factor covering the inverse probability of acceptance for that application at the fixed seed and depth. This factor can be large for a rare application.

`CanonicalStageWire.wire` fixes the v1 stage record encoding for all counters and histories. It reuses the clear-proof, accumulator and ring-vector codecs. `Security.recursive_hash_input_comparison` compares the two full hash inputs on their encoded bits. `Security.recursive_record_bytes` specifies the executable reader on bit strings. It returns the updated record for every canonical record–answer pair and rejects malformed input. `Security.recursive_update_time` separately certifies a machine that computes the update in pointwise affine time on the canonical pairs. At each fixed application and seed, it charges the lookup table for the bounded state, proof and opening fields to finite control. It processes the original claim, arbitrary parent counter and history outside the table. `Security.canonical_recursive_closure` composes this update with the fold projection and child-tape replay. The certificate depends on fixed setup and gives neither a uniform table-generation budget nor a witness extractor fixed before setup.

`formal/ProtogaLattice/Claims/IVC/RecursiveUpdate.lean` replaces that fixed-setup lookup table with table-free polynomial TM2 machines. `RecursiveUpdate.runtime` computes the full successor record on every canonical stage and opening, `RecursiveUpdate.shared_machine` and `RecursiveUpdate.seeded_machine` run across setups, `RecursiveUpdate.adaptive_runtime` handles adaptive setup requests with one polynomial bound, and `RecursiveUpdate.closure` supplies table-free fixed-setup recursive closure. `RecursiveUpdate.adaptive_expected` and `RecursiveUpdate.adaptive_child` compose with an arbitrary finite producer using a `Fintype.card` tape-count multiplier; `RecursiveUpdate.adaptive_expected_bounded` and `RecursiveUpdate.adaptive_child_bounded` remove that multiplier when the producer output length is bounded by a deterministic polynomial in the input length.
