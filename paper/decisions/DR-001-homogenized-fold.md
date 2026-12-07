# DR-001: fold with a homogenizing slack instead of fixing y_0 to 1

Status: **Accepted** for v1 and approved for the Rust implementation by the user, 2026-10-21. Approved for Lean formalization on 2026-10-20, after Lean refuted Theorem 2's soundness for the paper's PGL-Fold (`theorem2Soundness_false`). **Amended by DR-015**, 2026-10-28: v1 runs this fold at `k = 1` and `d = 1` on the claim rows at the merged sum-check's point, with the input accumulator `(σ⃗, 0)` in place of its own `(β, e)` (see "v1's use since DR-015"). The fold itself is unchanged. Not confirmed with the paper's authors. If the repair they intended differs, a new record replaces this one, and only the fold changes.

## Problem

PGL-Fold (Figure 2) fixes y_0 ← 1 so that the accumulator's coefficient in w* is 1 and its norm grows linearly over the 64 folds of Table 3 (Cyclo's trick). With the index set corrected by ERR-PGL-002, the allowed corrections Σ K_rs(1, y) Z_rs(1, y), with deg K_rs ≤ d − 2, are exactly the polynomials of degree at most d that vanish at (1, …, 1). Because w*(1, …, 1) = w_0, f(w*(1, y)) − F(α) vanishes there for every input. So the verifier never tests f on the fresh witnesses, and a prover folds witnesses that violate f (ERR-PGL-003, `errata.md`).

Sampling y_0 as well would, we expect, block the attack (not checked, and D.4 would still need the tree or binding argument of ERR-PGL-015), but the accumulator's norm can then grow by a factor of T = 480 per fold, about 2^570 after 64 folds.

## What the paper fixes and what it leaves open

The paper fixes:

- the relations of Definitions 5 and 6, with commitments t = A·w and bounded-norm witnesses;
- a constant number of rounds (three) and k + 2 challenges per fold;
- the accumulator coefficient 1, which gives linear norm growth;
- the architecture of Section 4.2: a folding range proof on fresh inputs, and the accumulator reconstructed rather than extracted (Corollary 1).

The paper leaves open how the fresh constraints get tested once the accumulator's coefficient is identically 1.

## Decision

Keep the coefficient 1 and test each fresh witness through the top-degree coefficient of a homogenized constraint system. This is the relaxation used by Nova and Protostar, both cited by the paper.

1. **Homogenize.** Split each f_i into its homogeneous parts, f_i = Σ_{l=1}^{d} f_{i,l}. There is no l = 0 part, because f(0) = 0. Define f_i^h(u, ω) = Σ_l u^{d−l} f_{i,l}(ω). Then f_i^h(1, ω) = f_i(ω), and f_i^h is homogeneous of degree d in (u, ω).
2. **Relations.** A fresh instance has u = 1, so Definition 5 is unchanged. The accumulator instance gains one ring element u, and Definition 6's accumulator equation becomes Σ_i pow_i(β) f_i^h(u, x_RP, w) = e.
3. **Rounds 1 and 2.** These are unchanged (δ, then F_1, …, F_t, then α, then β* = β + αδ⃗), with F(X) = Σ_i pow_i(β + Xδ⃗) f_i^h(u_0, ω_0).
4. **Round 3.** Write Φ*_h(u, ω) = Σ_i pow_i(β*) f_i^h(u, ω) and G(c) = Φ*_h(u_0 + Σ_j c_j, ω_0 + Σ_j c_j ω_j). This is a polynomial of degree d in c = (c_1, …, c_k). Its constant term is F(α), and its c_j^d coefficient is Φ*_h(1, ω_j) = Φ*(ω_j). The prover sends the coefficients g_a of every monomial c^a with 1 ≤ |a| ≤ d, except the k pure powers c_j^d. The verifier samples c_1, …, c_k ∈ C and outputs:
   - t* = t_0 + Σ c_j t_j
   - x_RP* = x_0 + Σ c_j x_j
   - u* = u_0 + Σ c_j
   - β*
   - e* = F(α) + Σ_a g_a c^a

   The paper's coefficients c_j = y_j − y_{j−1} with y_0 = 1 work as well; they are an affine change of variables.
5. **Completeness.** Honest fresh witnesses have Φ*(ω_j) = 0, so G(c) = e*. The output witness w* = w_0 + Σ c_j w_j has norm at most γ + kTB, so the growth stays linear.
6. **Soundness, algebraic step.** Suppose the verifier accepts on enough challenge tuples: a grid of d + 1 values per coordinate from a strong sampling set, or a random tuple via Lemma 1. Then G(c) − F(α) − Σ g_a c^a is the zero polynomial. Its c_j^d coefficient gives Φ*(ω̄_j) = 0, and its constant term gives Φ*_h(u_0, ω̄_0) = F(α). The (α, δ) step then follows as in D.4.
7. **Soundness, commitment step.** Rewinding c_j alone gives (c_j − c_j′) ω̄_j = w* − w*′. That is a relaxed opening with a slack of operator norm at most 2T, and no telescoping product as in D.4. The accumulator is reconstructed as w̄_0 = w* − Σ c_j w̄_j.
8. **PGL-Boot is unaffected.** It keeps u fixed and works with the map ω ↦ Σ_i pow_i(β) f_i^h(u, ω). That map is a polynomial map with no constant term, so Theorem 1, the ghost zero witness and the corrected D check apply as before. The output accumulator keeps the same u.

### v1's use since DR-015

DR-015 (accepted 2026-10-28) runs this fold unchanged at `k = 1` and `d = 1`. Its rows, input, message and output are these:

- **The rows.** f is the claim rows at the merged sum-check's point r'_hi: for each l ≤ s and each coordinate a of E, coord_a(Σ_j eq(r'_hi, j)·L_l(u, w)_j − Y_l), where L_0 is the witness itself and L_l, for l ≥ 1, the CCS's matrix l applied to it. The point is a parameter of the rows, not a variable, so they have degree d = 1 and no constant term (Lean `PointAccRelation`).
- **The input.** The input accumulator is (cm_0, Y'_0, β_in = (σ, σ², σ⁴), e_in = 0, u_0), with σ ∈ C squeezed after the claims, in place of the accumulator's own (β, e), which the sum-check consumed. Eight values of σ with unit differences give every accumulator row (Lean `SigmaSeed`).
- **The message.** At d = 1 the prover sends F only, t ring elements: the count t + binom(k + d, d) − 1 − k is t, and DR-001's checks hold exactly when G = 0, so the wire carries no G (DR-015, section 3). Lean proves the fold at d = 1 with this input complete and sound on trees (`MergedFold`).
- **The output.** The output accumulator carries the point r* = r'_hi instead of folding it, with Y* = Y'_0 + c·Y'_1 and u* = u_0 + c.

Before DR-015, v1 ran this fold at d = 24 on DR-003's range rows and DR-010's claim rows, with the accumulator's own (β, e).

## Cost

| | Figure 2 (Table 4) | This decision |
|---|---|---|
| Prover ring elements | t + k(k+1)/2 · binom(k+d−2, k) | t + binom(k+d, d) − 1 − k |
| k = 1, d = 2 | t + 1 | t + 1 |
| k = 2, d = 5 | t + 30 | t + 18 |
| k = 3, d = 5 | t + 120 | t + 52 |
| Accumulator instance | t, x_RP, β, e | adds u |
| Rounds, challenges | 3, k + 2 | 3, k + 2 |

The two counts are equal for every k when d = 2.

## Consequences

- Definitions 5, 6 and 8, and Tables 4 and 5, change. The parameter milestone recomputes the sizes and the MSIS bound.
- PGL-Fold no longer needs Theorem 1 or Proposition 1. PGL-Boot still uses both.
- The Rust implementation follows this decision only once it is approved and its Lean unit is closed. Until then it is a proposal.

## Verification

Lean proves items 1, 4, 5 and 6. The targets are in `formal/tests/V1/SlackFold.lean`, with every theorem's axioms audited:

- `Homogenization` covers item 1 and the coefficient facts behind item 4: the constant term of G is Φ*_h(u_0, ω_0), and the c_j^d coefficient is f(ω_j).
- `HFoldComplete` covers item 5, with output norm bound γ + kTB. It does not need f(0) = 0.
- `HFoldSound` covers item 6. If the checks pass and the output equation holds at every challenge of a grid from a sampling set S, every fresh witness satisfies every row and the accumulator equation holds. It needs d ≥ 1, n ≤ 2^t, |S| > d and |S| > 2^t − 1.
- `SeedCoefficients` is the (α, δ) step of item 6 on its own. It is also D.4's last step, with the per-variable degrees of ERR-PGL-006.
- `HFoldRejectsCheat` shows that on the ZMod 11 input that fools Figure 2 (w_0 = 2, fresh w_1 = −1, f(w) = w² − w), no prover passes every challenge.

In Lean, G names the polynomial the prover sends: Φ*_h(u_0 + Σ c_j, ω_0 + Σ c_j ω_j) − F(α), whose constant term and pure c_j^d coefficients the verifier checks are zero. This is the same message as item 4's list of coefficients. Lean's homogenization sums over l = 0, …, d, which agrees with item 1 when f(0) = 0.

Since then, `HFoldExtraction` (`formal/tests/Paper/Extraction.lean`) proves item 7 with explicit bounds: each fresh input gets a relaxed witness in Ξ^fold with bound 2γ and slack of operator norm at most 2T, the accumulator gets bound (k + 1)(2T)^k γ and slack at most (2T)^k, and the binding break is an explicit vector built from the transcripts, either 0 or an MSIS solution of norm at most 2(k + 1)(2T)^k γ. `HBootComplete` and `HBootSound` (`formal/tests/V1/SlackFold.lean`) prove item 8, with the output keeping u.

Corollary 1 for this fold is proved too (`StepSound`, `formal/tests/V1/Corollary1.lean`): with a folding range proof on each fresh input, the extracted fresh witnesses are tight (norm at most B), the reconstructed accumulator w̄_0 = w* − Σ_j c_j w̄_j has slack 1 and bound γ + kTB, and the binding break is an explicit vector of norm at most 2(k + 1)(2T)^k γ. Corollary 1 states γ' + 2kTB, because Figure 2's coefficients y_j − y_{j−1} have operator norm up to 2T where DR-001's c_j have T (inferred).

The executable fold prover (`execHonest`, `formal/ProtogaLattice/Implementation/Folding/SlackFold/Computation/Basic.lean`) runs on any rows whose evaluations are proved to denote polynomials (`RowEval.Denotes`). Its messages are the specification's F and G (`execHonest_F`, `execHonest_G`). Since DR-015 v1's step uses the executable verifier at d = 1 (`execVerifier`) on the claim rows at a point: the honest step sends F = 0 and no G (`FSHonestOutput`), and every honest run of at most L folds passes the final check (`HonestRunDecide`, `formal/tests/Exec/ExecRun.lean`). Before DR-015 the prover ran v1's step rows, DR-003's range rows and DR-010's claim rows.

The cost table's counts are Lean facts (`QuotientCounts`, `formal/tests/Paper/AuthorPoints.lean`), and a probabilistic form of the soundness step for one step at k = 1 is proved by the binding route (`formal/tests/V1/Binding.lean`), with ACK21's collision bound proved too (`CollisionGameQueries`). Not proved: the probabilistic form for k > 1, and Fiat–Shamir.

## Open

- The slack u grows without bound (u = 1 + the sum of all fold challenges, reduced mod q) and PGL-Boot never resets it. No proof needs a bound: u is an arbitrary ring element in `HAccRel`, and `hfold_complete`, `hfold_sound`, `hfold_extract`, `hboot_complete` and `hboot_sound` place no condition on it (not even that it is a unit). The norm bounds and the MSIS instance involve only the witnesses. So this is settled for v1 unless a later unit finds a use of u's size.

- Whether the authors intended a different repair.
- The full probabilistic knowledge-soundness proof and this variant's MSIS bound.
