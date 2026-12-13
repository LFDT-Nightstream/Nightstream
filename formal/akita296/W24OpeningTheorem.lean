import W24OpeningReduction
import W24SetupCoverage
import W24SetupExpansion
import W24SamplerCost

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option exponentiation.threshold 5000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open W24Link (Coord)
open scoped BigOperators

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E

noncomputable section

variable {Wire Seed : Type} [Finite Wire] (f : Format Wire) (program : ProverFamily Wire Seed)
  (q : ℕ) (stream : Lazy.StreamFees) (fees : SolverFees)

attribute [local irreducible] standalone

structure Costs (s : SetupVector) (seed : Seed) : Prop where
  calls : let x := standalone f s
    (𝔼 coins : Coins Wire Coord 568 (2 ^ 47), (x.runs (program s seed) coins : ℝ)) ≤
      226492858368 + (q + 1 : ℝ) * 226492858367
  reads : let x := standalone f s
    (𝔼 σ : x.Cells (2 ^ 47) → Slot,
      (((x.request (program s seed) (2 ^ 47)).queries σ).length : ℝ)) ≤ requests q
  timeout : let x := standalone f s
    (𝔼 σ : x.Cells (2 ^ 47) → Slot,
      if cap q < ((x.request (program s seed) (2 ^ 47)).queries σ).length then (1 : ℝ)
        else 0) ≤ 1 / 2 ^ 14
  sampler : Sampler.Costed (cap q) ((standalone f s).limited (program s seed) q)

theorem costs (s : SetupVector) (seed : Seed) (bounded : (program s seed).QueryBound q)
    (limit : q ≤ 2 ^ 21) : Costs f program q s seed := by
  let x := standalone f s
  exact ⟨x.expected_runs _ bounded _, x.expected_requests _ bounded _, x.timeout _ bounded _,
    x.sampler_cost _ q limit⟩

variable [Fintype Seed]

theorem missed_nonneg (s : SetupVector) : 0 ≤ missed (standalone f) program s := by
  unfold missed Engine.failure
  refine Finset.expect_nonneg fun _ _ => Finset.expect_nonneg fun _ _ => ?_
  split <;> norm_num

omit [Finite Wire] in
theorem average_solver :
    (𝔼 b : Pages.Blocks, if Pages.Good b then
        fixed (standalone f) program q stream (Pages.vector b) else 0) / Pages.success =
      ∑ i, ordinary (standalone f) program q stream fees i :=
  (Pages.conditional_law _).trans (ordinary_sum (standalone f) program q stream fees)

variable [Nonempty Seed]

theorem setup_bound (bounded : ∀ s seed, (program s seed).QueryBound q) (limit : q ≤ 2 ^ 21) :
    (𝔼 b : Pages.Blocks, if Pages.Good b then
      missed (standalone f) program (Pages.vector b) else 1) ≤
        (22 / 2 ^ 18 + ∑ i, ordinary (standalone f) program q stream fees i) + 1 / 2 ^ 2917 :=
  (Pages.charge_abort_le _ (missed_nonneg f program)).trans (add_le_add_left
    (uniform_bound (standalone f) program q stream fees bounded limit) _)

theorem pinned_ten (s : SetupVector) (bounded : ∀ seed, (program s seed).QueryBound q)
    (limit : q ≤ 2 ^ 21) (msis : fixed (standalone f) program q stream s ≤ 39 / 2 ^ 18) :
    missed (standalone f) program s ≤ 61 / 2 ^ 18 ∧
    missed (standalone f) program s < 1 / 2 ^ 10 ∧
    (∀ seed, Costs f program q s seed) := by
  have h : missed (standalone f) program s ≤ 61 / 2 ^ 18 :=
    (pinned_bound (standalone f) program q stream s bounded limit).trans
      ((add_le_add_right msis _).trans (by norm_num))
  exact ⟨h, h.trans_lt (by norm_num), fun seed => costs f program q s seed (bounded seed) limit⟩

private theorem numerical {x : ℝ} (n : ℕ) (large : 18 ≤ n)
    (h : x ≤ 61 / 2 ^ 18 + 1 / 2 ^ n) : x < 1 / 2 ^ 10 := by
  have tiny : (1 : ℝ) / 2 ^ n ≤ 1 / 2 ^ 18 :=
    one_div_le_one_div_of_le (by positivity)
      (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 2) large)
  calc
    _ ≤ 61 / 2 ^ 18 + 1 / 2 ^ n := h
    _ ≤ 61 / 2 ^ 18 + 1 / 2 ^ 18 := add_le_add_right tiny _
    _ < 1 / 2 ^ 10 := by norm_num

/-- Akita Theorem 10.46, W24 one-group schedule. Setup abort counts as failure.
The solver for each occurrence receives a uniform matrix, with the other coefficients
filled from an independent tape. The pinned experiment has its own premise in pinned_ten. -/
theorem uniform_ten (bounded : ∀ s seed, (program s seed).QueryBound q) (limit : q ≤ 2 ^ 21)
    (msis : ∀ i, ordinary (standalone f) program q stream fees i ≤ 1 / 2 ^ 18) :
    let failure := 𝔼 b : Pages.Blocks, if Pages.Good b then
      missed (standalone f) program (Pages.vector b) else 1
    failure ≤ 61 / 2 ^ 18 + 1 / 2 ^ 2917 ∧ failure < 1 / 2 ^ 10 ∧
    (∀ s seed, Costs f program q s seed) ∧
    ∀ i matrix coins, (solver (standalone f) program q stream fees i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time q stream) := by
  intro failure
  have sum : (∑ i, ordinary (standalone f) program q stream fees i) ≤ 39 / 2 ^ 18 := by
    refine (Finset.sum_le_sum (s := Finset.univ) fun i _ => msis i).trans ?_
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, occurrences]
    norm_num
  have h : failure ≤ 61 / 2 ^ 18 + 1 / 2 ^ 2917 := by
    refine (setup_bound f program q stream fees bounded limit).trans ?_
    exact add_le_add_left ((add_le_add_right sum _).trans (by norm_num)) _
  clear_value failure
  exact ⟨h, numerical 2917 (by decide) h, fun s seed => costs f program q s seed (bounded s seed) limit,
    solver_cost (standalone f) program q stream fees⟩

end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.costs
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.missed_nonneg
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.average_solver
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.setup_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.pinned_ten
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.uniform_ten
