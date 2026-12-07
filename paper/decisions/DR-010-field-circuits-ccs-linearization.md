# DR-010: F_q circuits through Cyclo's linearization (Π_CCS)

Status: **Accepted** for v1 by the user, 2026-10-21: the user chose Cyclo's approach over the 4-slot range check. The layout details below are defaults and can still change before Rust implements them. Supersedes DR-009's encoding (its decision items 1 to 3). Amends DR-002 (what an application is), DR-007 and DR-008 (the step's operations), and DR-003 (the fold's rows). **Amended by DR-012**: `N = 42` since 2026-10-27, so `θ` sums 42 coefficients. From 2026-10-22 `N` was 54, and a value had 108 digit slots before the one-element layout below. **Amended by DR-014**, 2026-10-27: a CCS may declare a public state, its columns `1..2w`, which Π_CCS's verifier checks itself and the claim rows leave out. **Amended** on 2026-10-27 by the user's choice of the one-element witness layout, deferred on 2026-10-23: each value is one ring element of balanced-ternary digits, read with θ_3 (item 2, and The paper below). **Amended by DR-015**, 2026-10-28: items 3 to 5 are replaced. Π_CCS runs inside DR-015's one sum-check with Π_NC and the accumulator's claims, its claims are at that sum-check's point, and the fold runs at degree 1 on the claim rows at a point, which the accumulator carries. The CCS has as many rows as columns. The Open item on batching Π_CCS and Π_NC closes. Items 1 and 2 stand. Not confirmed with the paper's authors. **Amended by DR-022**, 2026-11-13: a ring element has 64 coefficients, so a value's 41 balanced-ternary digits fill 41 of them and the other 23 are zero. At v1 the proof is 11,584 bytes per fold, 1,856 of them rounds (Lean `V1Sizes`), and a step hashes with 593 permutations (`poseidon2_params.py`). **Amended by DR-023**, 2026-11-14: a challenge of `C` squeezes 5 elements instead of 64 (DR-008), so a step hashes with 573 permutations (computed, `poseidon2_params.py`). **Amended by DR-026**, 2026-11-14: v1's CCS has 4 matrices and degree 7, at up to `2^22` rows. At v1 the proof is 15,488 bytes per fold, 3,200 of them rounds (Lean `V1Sizes`), and a step hashes with 651 permutations (computed, `poseidon2_params.py`).

**Amended by DR-030**, 2026-11-21, the owner's acceptance of that day ("yes accept DR-030, start H2 through H7"). Its item 2 is replaced by DR-030's hybrid layout. A column of −1, 0 or 1 takes one coefficient of a ring element, 64 to an element, a column of at most 36 balanced-ternary digits as many coefficients, and a field value one ring element as here. The decoding is z = G·cf(w), and every claim is read through ct, θ's reading being one case of it. Lean, the vectors and Rust follow as DR-030's units H2 to H6 land.

The record marks where its claims come from. "Read" means a cited paper says it. "Computed" means `paper/checks/field_embedding.py` prints it. "Inferred" means this record derives it. "Lean" means a Lean target proves it.

## Problem

v1 folds polynomial constraints over R_q. An application written over F_q, such as Poseidon2, has to be turned into such constraints, and the paper's suggestion is not sound: R_q contains a cube root of ω = 2³² − 1 while F_q does not (DR-009, finding 1). The ring's extra elements only matter when the ring multiplies witness values, so the fix is to never multiply them in the ring.

## What the literature does

Read in Cyclo (`docs/Cyclo-Lightweight-Lattice-based-Folding-via-Partial-Range-Checks_2026-359.md`, Sections 2.6 and 7):
- **Values as digit polynomials.** A value c of F_q is committed as the ring element p_c whose coefficients are c's base-k digits. θ_k(p) = p(k) mod q reads it back. θ_k is linear over F_q, not a ring map (Lemma 5, Remark 4), and it commutes with multilinear extensions (Lemma 6).
- **The circuit stays over F_q.** The relation is a "committed hybrid R1CS": the R1CS holds for θ_k(z), and the commitment and norm bound hold for z over R_q (Theorem 4).
- **A sum-check over F_{q^e} linearizes it** (Figure 4, Theorem 5). It runs on Σ_b eq(b, r) Q(b) = 0 with Q_i(Y) = Σ_b′ MLE[M_i](Y, b′) MLE[θ_k(z)](b′). At its point u the prover sends ring elements d_i = Σ_b′ MLE[M_i](u, b′) MLE[z](b′), and the verifier checks the sum-check's last claim on θ_k(d_i). What is left are linear claims over R_q.
- **The same as Neo.** Cyclo states it is "ultimately equivalent to Neo's". The TTRP paper's Section 6 plugs into Cyclo after this step. The ProtogaLattice paper names it at line 314 as an adaptation "at the cost of an additional reduction of knowledge".

The ring never multiplies two witness values, so its extra elements never enter (inferred). θ sends the ring's cube root of ω to an element of F_q whose cube is not ω (computed).

## Decision

1. **An application is a CCS over F_q.**
   - **Size.** It has n rows, s sparse matrices M_l ∈ F_q^{n×M} and terms (c_j, S_j), over z ∈ F_q^M. n and M are powers of two (rows and columns padded with zeros).
   - **Constant column.** Column 0 is the constant: z_0 = 1. So round constants and other constants are ordinary matrix entries.
   - **Scope change.** This replaces DR-002's "polynomial constraints over R_q with f(0) = 0" as what v1 folds. Public inputs stayed out of scope until DR-014 (2026-10-27), which adds a public state: a CCS of state width `w` has public columns `1..2w`, the prover's claims and the fold's claim rows use the matrices without the cells in those columns, and Π_CCS's verifier adds their contribution `P_l(u)` itself.
2. **The encoding.** θ(p) = Σ_{t<42} p_t 3^t, Cyclo's θ_3 for v1's N = 42. The witness has m = M ring elements, one per column, and value b ≥ 1 is z_b = θ(w_b).
   - **Honest witness.** The 42 coefficients of w_b are the balanced-ternary digits of z_b's centred representative c: c = Σ_t d_t 3^t with every d_t in {−1, 0, 1} (`Int.exists_balancedDigits`, `formal/PGLToMathlib/Data/Int/Digits.lean`). |c| ≤ (q − 1)/2 ≤ (3^41 − 1)/2, so 41 digits suffice and the last coefficient is zero. 40 do not (computed).
   - **Digits.** Every digit is −1, 0 or 1, so Π_NC at b = 2 checks them as before.
   - **Unused entry.** w_0 is not read, and is zero in an honest witness.
   - **The ring view.** In the ring, value b is w′_b = w_b, and w′_0 is the fold's homogenizing variable u, which is 1 on a fresh instance.
   - **The earlier layout.** Until 2026-10-27 a value was two ring elements of signed binary digits, z_b = θ_2(w_{2b}) + 2^54 θ_2(w_{2b+1}), with m = 2M, because base 2 needs 63 digits and a ring element then had 54 slots. The one-element layout halves the witness, takes one round off Π_NC and one degree off the fold's range rows, and changes every vector and Rust.
3. **Π_CCS**, replaced by DR-015 (2026-10-28): it runs inside DR-015's merged sum-check, on the same cube as Π_NC.
   - **Zero-check point.** Π_CCS's point is τ := α_hi, the position part of the merged sum-check's α ∈ E^ℓ, with E as in DR-003.
   - **Sum-check.** F(X_hi) = Σ_j c_j ∏_{l ∈ S_j} (M_l z_1)~(X_hi) is the γ-term of DR-015's polynomial Q. Its sum over the cube is Π_CCS's zero-check claim, since F does not depend on the coefficient variables. Each round sends its polynomial without the linear coefficient (DR-007): 4 elements of E at an R1CS, and deg + 1 in a position round when deg = max_j |S_j| is above 3.
   - **Claimed evaluations.** At the sum-check's point r' = (r'_lo, r'_hi) the prover sends, among the fresh claims Y'_1, D'_{1,l} = Σ_j eq(r'_hi, j) (M_l^priv w′_1)_j ∈ R_q ⊗ E for each l < s, as 2 ring elements in E's basis.
   - **Final check.** The merged sum-check's final value contains eq(r', α) · γ · Σ_j c_j ∏_{l ∈ S_j} (θ(D'_{1,l}) + P_l(r'_hi)), with θ applied to each coordinate and DR-014's public term P_l (DR-015, section 2, item 5).
4. **The fold**, replaced by DR-015 (2026-10-28).
   - **Instance.** The accumulator carries its point r and its claims Y at r (DR-015, section 1). A fresh instance's claims Y'_1 are those of item 3 and DR-003's ŷ'_1, at r'_hi.
   - **Rows.** For each l ≤ s and a < 2 the row coord_a(Σ_j eq(r, j) L_l(u, w)_j − Y_l), with L_0(u, w) = w, DR-003's range claim, and L_l(u, w) = M_l^priv w′ for l ≥ 1. The point r is a parameter, so the rows have degree 1. There are 2(s + 1) rows, so t = ⌈log₂ 2(s + 1)⌉, 3 at an R1CS.
   - **Prover and verifier.** DR-001's prover and verifier at degree 1, with the input (σ⃗, 0) (DR-015, section 3). The fold sends F only.
   - **Square CCS.** A position indexes both a witness entry and a matrix row, so the CCS has as many rows as columns, n = m; a CCS with n ≠ m is padded to a square with zero rows or columns (DR-015, section 2).
5. **The transcript**, replaced by DR-015, section 4 (DR-007, Step): after DR-008's statement, `sum/alpha`, `sum/beta`, `sum/gamma`, the rounds `sum/round` and `sum/r`, `sum/claims`, then the fold's `fold/sigma`, `fold/delta`, `fold/F`, `fold/alpha` and `fold/c`. The proof's bytes follow the same order.

Before DR-015 (2026-10-21 to 2026-10-28) items 3 to 5 read as follows. Π_CCS ran on each fresh witness before Π_NC, as its own sum-check of log n rounds on Σ_b eq(b, τ) F(b) = 0, with τ ∈ E^{log n} squeezed as `ccs/tau`. At its point u the prover sent D_l = Σ_row eq(u, row) (M_l w′)_row (`ccs/claims`), and the verifier checked eq(u, τ) Σ_j c_j ∏_{l ∈ S_j} θ(D_l) = c. The fresh instance's x held x_RP, u's 2 log n coordinates and the 2s ring elements of D. The fold's rows were DR-003's two range rows and, for each l < s and a < 2, coord_a(Σ_row eq(x_u, row) (M_l w′)_row) − x_{D_{l,a}}, of degree log n + 1. So the fold ran at degree max(ℓ₁ + 1, log n + 1), 24 at v1, with t = ⌈log₂(2 + 2s)⌉. The transcript ran `ccs/tau`, then `ccs/round` and `ccs/r` per round, then `ccs/claims`, before Π_NC and the fold.
6. **What Lean proves before Rust uses it.**
   - θ is F_q-linear and commutes with eq-weighted sums.
   - Π_CCS is complete, and special-sound on grids, as `NCSound` is for Π_NC. Since DR-015 Lean proves it inside the merged front end, complete and sound on trees (`MergedFrontEndComplete`, `MergedFrontEndTree`).
   - The executable claim rows compute the specified rows, homogenized. Since DR-015 they are the claim rows at a point (`toRq_pointRowsC`).
   - **One step is complete and sound.** Soundness means an accepted step on enough challenges gives a ternary witness whose decoded z satisfies the F_q CCS.
   - Every honest run passes the final check, as `honestRun_decide` does now.

## The paper

The user's condition for item 2's layout was that it match the ProtogaLattice paper, or be compatible with it where the paper says nothing. It is compatible (read):
- **The paper fixes no encoding of F_q.** Line 314 says F_q constraints need one, and that ProtogaLattice "can be adapted to support" Cyclo's, "at the cost of an additional reduction of knowledge as done in Cyclo [GLLO26, Section 2.6]". Π_CCS is that reduction (item 3).
- **Cyclo's θ_k takes any base** k (Cyclo, Section 7.1, equation (7)), and θ_3 is k = 3. The claims are read only through θ's linearity (`thetaCoeff`, `claimValCoeff`), which holds at every k (Lemma 5).
- **What the paper does fix still holds.** Fresh witnesses are ternary (Table 3, B = 1, line 745), and the range proof is Appendix C's ternary sum-check at b = 2, with every coordinate in {−1, 0, 1} (line 1028). Balanced-ternary digits are in {−1, 0, 1}.
- **Signed digits.** Cyclo's digits are in [0, k − 1] (Remark 5). v1's are signed, as the binary layout's were, which keeps the norm at 1. θ's linearity does not depend on the digits' range.
- **SuperNeo** encodes Goldilocks values the same way, as 41 balanced-ternary coordinates (`balanced_ternary_41` in `crates/nightstream/src/assembly/manifest.rs`, read at `ac8913f64`).

## Cost

At v1's ring (DR-012):

| | Before DR-010, R_q relations | DR-010, F_q R1CS, until 2026-10-28 | DR-015's step, F_q R1CS |
|---|---|---|---|
| Witness | 2²⁴ ring elements | 2²³ ring elements, 2²³ values of F_q | 2²³ ring elements, 2²³ values of F_q |
| Fold rows, t | 2²⁴ + 2, 25 | 8, 3 | 8, 3 |
| Fold degree | 25 | 24 | 1 |
| Proof per fold | 19056 bytes | 14384 bytes, 3120 of them Π_CCS | 8240 bytes |

The proof first shrank because the fold no longer has a row per constraint: F has t = 3 elements instead of 25 (computed). DR-010's step gained one sum-check of log n rounds, 1229 Poseidon2 permutations per fold in a recursive verifier (computed 2026-10-28 at DR-012's ring by `merged_costs.py`, which priced that step until 2026-11-15; DR-015, Cost). DR-015 runs Π_CCS inside one sum-check with Π_NC, 29 rounds, and folds no point, so the fold sends F only: 8240 bytes, of which 1856 are rounds (Lean `V1Sizes`), and 518 permutations per fold (`recursion_costs.py`). For Poseidon2 (167 values with the constant, 150 rows of degree 7), the witness has m = 256 ring elements and the proof 6448 bytes since DR-015, 1408 of them rounds (computed). At DR-010's step it was 7632 bytes, 2368 of them Π_CCS (computed then). DR-009's naive encoding needed 8192 elements and 8944 bytes (computed).

## Consequences

- **Rust timing.** Rust's ring, commitment and transcript code can start now. Its Π_NC can start too, since Π_NC is unchanged. Its fold rows and step waited for item 6, which Lean now proves (see Verification).
- **Vectors.** `vectors/fs/` and `vectors/run/` are regenerated with Π_CCS in the step, and the run's application is an F_q CCS (done, see Verification). They were regenerated again on DR-015's step on 2026-10-28.
- **Knowledge-soundness numbers.** The binding route's numbers (`V1BindKnowledge`) are redone for the fold's 8 rows. Since DR-015 the route's front end is the merged sum-check, Π_CCS's position rounds included (`MergedFrontEndCount`, DR-002), and its rounds are in `V1KnowledgeErrors`.
- **The golden vector (DR-009).** It uses this encoding: Poseidon2 as an F_q CCS, with m = 256 since the one-element layout (first done at m = 512 on 2026-10-22, `vectors/golden/poseidon2/`).

## Verification

`paper/checks/field_embedding.py` (in the paper CI):
- checks the encoding on 205 values, including 0, 1, −1 and both sides of q/2;
- checks that θ of the ring's cube root of ω does not cube to ω;
- builds Poseidon2's CCS and checks it against the permutation;
- prints the sizes above.

Lean proves the protocol-level part of item 6, on DR-015's step since 2026-10-28. The targets are in `formal/tests/V1/CCSStep.lean` and `formal/tests/V1/MergedFrontEnd.lean`, with every theorem's axioms audited:
- Π_CCS alone over any base field and extension was proved complete, and sound on grids with deg + 1 < |S| as `nc_sound` is for Π_NC, until 2026-10-28. DR-015's port deleted those proofs with DR-010's step. `Spec.CCS.Linearization.Linearize` keeps the CCS's polynomial, which the merged front end uses.
- `MergedFrontEndComplete`, `MergedFrontEndTree`, `MergedFrontEndFresh` (`Spec/Folding/Merged/FrontEnd.lean`). The merged front end, Π_NC, Π_CCS and the accumulator's claims in one sum-check, is complete from `CCSFreshRelCoeff` and the accumulator's relation. On a tree, fixed openings that pass with exact claims give a fresh opening of norm at most b − 1 whose decoding, with z_P = x, solves the CCS over ℤ_q, and the accumulator's equation at its point. The claims are read through θ's linearity only (`claimValCoeff`), so the ring never multiplies witness values.
- `merged_step_complete` and `merged_step_tree_extract` (`Protocols/Merged/Step.lean`) are v1's step: the merged front end, then DR-001's fold at degree 1 on the claim rows at a point. If every collision is 0, every fresh input has a witness in `CCSFreshRelCoeff` and the accumulator's opening is in its relation at its point; otherwise a collision is an MSIS solution. Before DR-015 the step theorems came from `step_complete_from` and `step_sound_to`, Corollary 1's generic forms, which stay in `Spec.Folding.V1.Step`.
- `CCSHonestWitness` (`exists_encodeCoeff`, `exists_ccsFreshCoeff`). At v1's ring, every solution z of a CCS over ℤ_q with z_0 = 1 is the decoding of a witness with coefficients in {−1, 0, 1}, the balanced-ternary digits of item 2. Committed, that witness is a fresh input of `CCSFreshRelCoeff`. So the relation the step extracts into is not vacuous.
- `NaiveEmbeddingUnsound` is ERR-PGL-018 at a toy size of v1's ring family. Over ℤ_5 the equation x² = 2 has no solution, while in ℤ_5[X]/(X² + X + 1) it has the solution 1 + 2X.

Lean also proves the executable layer, which Rust follows, equal to the spec. The targets are in `formal/tests/Exec/ExecCCS.lean`, `ExecFiatShamir.lean` and `ExecRun.lean`:
- `SatCIff`, `EncodeDecode` (`formal/ProtogaLattice/Implementation/CCS/Computation/`). The CCS over `ℤ_q` as sparse cells and the encoding `encodeC` are the spec's. The honest encoding decodes to its solution and is ternary. Π_CCS's own executable verifier went with DR-010's step; its check is now a term of the merged final check (`MergedFinalCheck`, `MergedClosedForms`).
- `toRq_pointRowsC`, `StepDecideIff`. The executable claim rows at a point are DR-015's rows, and the final check accepts exactly the accumulators in DR-015's relation. The homogenized claim rows of item 4 as it stood before DR-015 had their own agreement proofs, deleted with that step.
- `MergedHonestProver`, `FSCompleteHonest`. The executable front end and honest prover are the spec's, and the honest prover passes on every path.
- `FSVerifyAccepts`, `FSComplete`, `FSCompleteHonest`. The non-interactive step (`fsVerify`, `fsProve`) runs DR-015's transcript, accepts exactly the proofs whose merged sum-check passes at the derived challenges, outputs DR-001's fold at degree 1, and accepts the honest prover.
- `HonestStepComplete`, `HonestRunDecide`, `V1RunDecide`. The fold runs on the claim rows at the carried point, and every honest run of at most 64 folds passes the final check.

At v1's sizes Lean's `proofLen` is 8240 bytes since DR-015, the cost table's figure and the profile's `foldProofBits / 8` (`V1ProofLen` in `ExecFiatShamir.lean`); it was 14384 at DR-010's step.

The vectors are regenerated (`vectors/fs/`, `vectors/run/`), on DR-015's step since 2026-10-28. Their applications are `boolCCS 1` (bits), `cubeCCS` (`z = (1, a, a², a³)`), so the high digits of the encoding are exercised, DR-014's `stateCCS` and the degree-5 `quintCCS 1`. `vectors/fs_check.py` and `vectors/run_check.py` check them with a second implementation: the encoding, the application, the transcript, the merged sum-check's final check, the claim rows and the final check. `vectors/golden_check.py` checks the golden run the same way. Reading θ in base 2, taking m = 2M, or expecting Cyclo's unsigned base-3 digits in {0, 1, 2} makes all three checkers fail on the vectors (checked by mutation, 2026-10-27).

## Open

- **Batching Π_CCS and Π_NC.** Closed by DR-015 (accepted 2026-10-28): one sum-check on Π_NC's cube of coefficient and position variables runs both, with the accumulator's claims, as SuperNeo does. The one hypercube needs as many CCS rows as witness entries, so a CCS is padded to a square.
- **Cyclo's knowledge error.** It is printed as log(ℓ) + 1/|C| + 4 log(m)/q^e (Theorem 5). Its first term reads as a typo for log(ℓ)/|C| (inferred). It does not enter v1's own bounds, which Lean derives.
