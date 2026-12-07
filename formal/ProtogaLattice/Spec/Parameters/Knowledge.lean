import ProtogaLattice.Spec.Parameters.V1
import ProtogaLattice.Spec.Folding.Merged.FrontEnd
import ProtogaLattice.Proofs.Security.Oracle.Tree
import Mathlib.Tactic.NormNum

/-!
# v1's knowledge errors: rounds, `Er(k; N)` and tree sizes

[AFK22] turns special soundness on trees into knowledge soundness with knowledge error
`Er(k; N)` (`RoK.knowledgeError`), by an extractor that makes an expected number of at most
`K = ∏_i k_i` prover calls (`RoK.treeSize`), or `K + Q (K − 1)` random oracle queries after
Fiat–Shamir. The theorem is cited; its premise for a step is `Protocols.lane_step_tree_extract`.
This module lists each protocol's rounds `(k_i, N_i)`:

* v1's step, DR-030's on the lane cube at `ℓ_hi` element variables (`laneRoundList`), in
  transcript order: `2` for each of the `ℓ_lo + ℓ_hi` coordinates of `α` and the `ℓ_lo` of `β_lo`,
  `3` for `γ`, `max(2b, deg + 1) + 1` for each round of the sum-check (`Protocols.laneDeg`), then
  `2` for each of the `ℓ₂` coordinates of `λ⃗`, out of `|E|`; then `ν` for `σ` and for `δ`, `t + 1`
  for `α_f` at `t = ⌈log₂ ν⌉` and `2` for `c`, out of `|C| = (2B_C + 1)^N`;
* DR-001's fold at `k = 1` (`foldRounds`): `δ` with `n + ν` children, `α` with `t + 1`, `c` with
  `d_fold + 1`, each out of `|C|` (`hfold_extract_tree`), the fold of the deferred boot's
  sub-digit steps;
* PGL-Boot with `k' = 2` (`bootRounds`): `y_1` with `d_fold + 1` out of `|C|` (`hboot_extract`);
* DR-004's sub-digit fold step: Π_NC on one sub-digit at range `B_d + 1` (`digitNCRoundList`),
  then the fold's rounds.

At v1 (DR-012's 120-bit target) the step's error is between `235/2^{128}` and `237/2^{128}`, at
most ACK21's sum `236/q² + 4/5^64`, and its tree has `2^{38} · 3 · 9^{25}` leaves, between
`2^{118}` and `2^{119}` (`V1LaneKnowledgeErrors`). The CCS has degree `7` (DR-026), so the
rounds have arity `9`. AFK22's Fiat–Shamir error scales with the prover's query count (`v1_fs_knowledgeError`). At the deferred boot's profile `v1Boot`,
the boot's is below `2^{−143}` and Π_NC on a sub-digit about `2^{−118.5}`, below the target: the
boot needs its own parameters when it comes back. `mergedRoundElems_eq_sum`: the elements of `E`
the rounds send are the merged sum-check's degrees.
-/

namespace ProtogaLattice.Params

open ProtogaLattice.RoK

variable (p : Params)

/-- `|C| = (2B_C + 1)^N`, the size of the challenge set (`FoldChecks.challengeSet`). -/
def challengeCount : ℕ := (2 * p.BC + 1) ^ p.N

/-- `|E| = q^ν`, the size of the sum-checks' challenge field `F_{q^ν}` (DR-003). -/
def ncFieldSize : ℕ := p.q ^ p.ν

/-- DR-001's fold at `k = 1`: the rounds `δ`, `α`, `c` with arities `n + ν`, `t + 1`,
`d_fold + 1`, out of `|C|`. -/
def foldRounds : List (ℕ × ℕ) :=
  [(p.rows, p.challengeCount), (p.t + 1, p.challengeCount), (p.foldDegree + 1, p.challengeCount)]

/-- PGL-Boot with `k' = 2` on the fold's accumulator: one challenge `y_1` with arity
`d_fold + 1`, out of `|C|`. -/
def bootRounds : List (ℕ × ℕ) :=
  [(p.foldDegree + 1, p.challengeCount)]

/-- DR-030's step on the lane cube (`Protocols.lane_step_tree_extract`) at `ℓ_hi` element
variables. Out of `|E|`: `α` (`ℓ_lo + ℓ_hi` coordinates of arity `2`), `β_lo` (`ℓ_lo` of arity
`2`), `γ` (arity `3`), the sum-check's `ℓ_lo + ℓ_hi` rounds (arity `max(2b, deg + 1) + 1`, every
round at the position rounds' degree, `Protocols.laneDeg`), then the `ℓ₂` coordinates of `λ⃗`
(arity `2`). Out of `|C|`: `σ` and `δ` (arity `ν`), `α_f` (`t + 1`) and `c` (`2`). -/
def laneRoundList (ℓhi : ℕ) : List (ℕ × ℕ) :=
  List.replicate (p.logN + ℓhi) (2, p.ncFieldSize) ++ List.replicate p.logN (2, p.ncFieldSize) ++
    [(3, p.ncFieldSize)] ++
    List.replicate (p.logN + ℓhi) (max (2 * p.bNC) (p.degCCS + 1) + 1, p.ncFieldSize) ++
    List.replicate p.stackLam (2, p.ncFieldSize) ++
    [(p.ν, p.challengeCount), (p.ν, p.challengeCount), (p.stackT + 1, p.challengeCount),
      (2, p.challengeCount)]

/-- Π_NC on one sub-digit (DR-004): the batching round `γ` of arity `1`, `ℓ` zero-check rounds of
arity `2`, and `ℓ` sumcheck rounds of arity `2(B_d + 1) + 1`, out of `|E| = q^ν`. -/
def digitNCRoundList : List (ℕ × ℕ) :=
  [(1, p.ncFieldSize)] ++ List.replicate p.ncRounds (2, p.ncFieldSize) ++
    List.replicate p.ncRounds (2 * p.digitBNC + 1, p.ncFieldSize)

theorem v1_rounds :
    v1.challengeCount = 5 ^ 64 ∧ v1.ncFieldSize = v1Modulus ^ 2 ∧
      v1Boot.bootRounds = [(26, 5 ^ 64)] := by
  decide

/-- PGL-Boot's knowledge error at `v1Boot`: `Er(26; 5^64) = 25/5^64`, between `2^{−144}` and
`2^{−143}`. -/
theorem v1_boot_knowledgeError :
    knowledgeError v1Boot.bootRounds = 25 / 5 ^ 64 ∧
      (1 : ℚ) / 2 ^ 144 < knowledgeError v1Boot.bootRounds ∧
      knowledgeError v1Boot.bootRounds < 1 / 2 ^ 143 := by
  rw [v1_rounds.2.2]
  simp only [knowledgeError, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num

/-- AFK22's Theorem 3 multiplies the interactive error by the prover's query count plus one. -/
theorem v1_fs_knowledgeError (Q : ℕ) {e : ℚ} (he : e < 1 / 2 ^ 120) :
    (Q + 1 : ℚ) * knowledgeError v1Boot.bootRounds < (Q + 1) * (1 / 2 ^ 143) ∧
    (Q + 1 : ℚ) * e < (Q + 1) * (1 / 2 ^ 120) := by
  have positive : (0 : ℚ) < Q + 1 := by positivity
  exact ⟨mul_lt_mul_of_pos_left v1_boot_knowledgeError.2.2 positive, mul_lt_mul_of_pos_left he positive⟩

/-- A sub-digit fold step at `v1Boot`: Π_NC on the sub-digit, then `v1Boot`'s fold, whose degree
`25` counts DR-004's selector. -/
theorem v1_digit_rounds :
    v1Boot.digitNCRoundList = [(1, v1Modulus ^ 2)] ++
      List.replicate 26 (2, v1Modulus ^ 2) ++
      List.replicate 26 (27, v1Modulus ^ 2) ∧
      v1Boot.foldRounds = [(10, 5 ^ 64), (5, 5 ^ 64), (26, 5 ^ 64)] := by
  decide

/-- Π_NC's knowledge error on a sub-digit at `v1Boot`, with `ℓ = 26` and range `B_d + 1 = 13`:
`Er = 1 − (1 − 1/q²)^{26} (1 − 26/q²)^{26}`, between `2^{−119}` and `2^{−118}`, below DR-012's
target. A sub-digit fold step runs it and then the fold, with `Er < 2^{−118}`. -/
theorem v1_digit_knowledgeError :
    knowledgeError v1Boot.digitNCRoundList =
        1 - (1 - 1 / (v1Modulus : ℚ) ^ 2) ^ 26 *
          (1 - 26 / (v1Modulus : ℚ) ^ 2) ^ 26 ∧
      (1 : ℚ) / 2 ^ 119 < knowledgeError v1Boot.digitNCRoundList ∧
      knowledgeError v1Boot.digitNCRoundList < 1 / 2 ^ 118 ∧
      knowledgeError (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) < 1 / 2 ^ 118 := by
  rw [v1_digit_rounds.1, v1_digit_rounds.2]
  simp only [knowledgeError, List.map_append, List.map_replicate, List.prod_append,
    List.prod_replicate, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num [v1Modulus]

/-- The tree sizes of a sub-digit fold step at `v1Boot`: `54^{26}` for Π_NC (between `2^{149}` and
`2^{150}`), and `54^{26} · 1300` with the fold (between `2^{159}` and `2^{160}`). -/
theorem v1_digit_treeSize :
    treeSize v1Boot.digitNCRoundList = 54 ^ 26 ∧ 2 ^ 149 < treeSize v1Boot.digitNCRoundList ∧
      treeSize v1Boot.digitNCRoundList < 2 ^ 150 ∧
      treeSize (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) = 54 ^ 26 * 1300 ∧
      2 ^ 159 < treeSize (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) ∧
      treeSize (v1Boot.digitNCRoundList ++ v1Boot.foldRounds) < 2 ^ 160 := by
  rw [v1_digit_rounds.1, v1_digit_rounds.2]
  simp only [treeSize, List.map_append, List.map_replicate, List.prod_append, List.prod_replicate,
    List.map_cons, List.map_nil, List.prod_cons, List.prod_nil]
  norm_num

open Finset ProtogaLattice.Protocols in
theorem mergedRoundElems_eq_sum :
    p.mergedRoundElems = ∑ i, mergedDeg p.logN p.logM p.bNC p.degCCS i :=
  (sum_mergedDeg _ _ _ _).symm

end ProtogaLattice.Params
