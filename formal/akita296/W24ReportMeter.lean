import W24ReportNode

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.W24
open Meter
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Wire Coord Seed : Type} [Fintype Coord] [DecidableEq Coord]
  {total queries budget : ℕ} (p : Prices)
  (family : ∀ s, Experiment Wire Coord total s)
  (program : SetupVector → Seed → Prover Wire Coord total)

def Meter.Prices.base (p : Prices) := p.setup + 1 + (p.output + 1)

/-- Reserve setup work once, including reconstruction of the registry from the
sampled setup. The final reservation converts the outcome to a binding break.
Embedding and reporting the ordinary kernel have separate costs. -/
def metered (budget : ℕ) : Computation (Samples Seed Wire Coord total budget) :=
  fun s sample =>
    Steps.reserve (fun _ =>
      let x := family s
      let coins := sample.2
      (Meter.run p x.create.row.checkpoint (program s sample.1) budget
        coins.1 (x.tapeEquiv budget coins.2)).bind fun out =>
          Steps.paid p.output (fun _ => out.bind Sum.getRight?)) p.setup

variable (bounded : ∀ s seed, (program s seed).QueryBound queries) (positive : 0 < budget)

include bounded positive in
theorem metered_within (s : SetupVector) (sample : Samples Seed Wire Coord total budget) :
    (metered p family program budget s sample).Within (extractBreak family program budget s sample)
      (p.base + p.rate queries total total * (family s).runs (program s sample.1) sample.2) := by
  let x := family s
  have h := Meter.run_within p x.create.row.checkpoint (program s sample.1) (bounded s sample.1)
    positive x.create.locality sample.2.1 (x.tapeEquiv budget sample.2.2)
  have stages : x.create.row.checkpoint.protocol.stages = total :=
    congrArg NightstreamFPrime.Spec.Checkpoint.Protocol.stages x.create.row.checked.protocol
  rw [congrArg (fun n => p.rate queries n n) stages] at h
  unfold metered Meter.Prices.base
  rw [Nat.add_assoc, Nat.add_comm (p.output + 1)]
  refine Steps.reserve_within _ (h.bind ?_)
  exact Steps.paid_within _ _

variable [Finite Wire] [Fintype Seed] [Nonempty Seed]

include bounded positive in
theorem metered_expected :
    expectedSteps (metered p family program budget) ≤ p.base +
      (p.rate queries total total : ℝ) * (452985716736 + (queries + 1 : ℝ) * 452985716735) :=
  expectedSteps_le family program bounded budget _ _ _ fun s sample =>
    (metered_within p family program bounded positive s sample).2

include bounded positive in
/-- Akita Lemma 10.20 (ii) applied to the W24 create extractor. The time cap
counts the explicit transition prices of the common computation. A solver
additionally embeds one challenge and reindexes one returned vector. -/
theorem failure_le_metered {towerError : ℝ} (stages : ∀ s, (family s).error ≤ towerError)
    {t : ℕ} (time : 0 < t) :
    failure family program budget ≤ extractionError queries budget towerError +
      ((p.base + (p.rate queries total total : ℝ) *
        (452985716736 + (queries + 1 : ℝ) * 452985716735)) / t +
        ∑ i : Index, advantage (stopped (metered p family program budget) t) i) := by
  refine (failure_le_stopped family program bounded stages positive
    (metered p family program budget) (fun s sample =>
      (metered_within p family program bounded positive s sample).1) time).trans ?_
  exact add_le_add_right (add_le_add_left (div_le_div_of_nonneg_right
    (metered_expected p family program bounded positive) (by positivity)) _) _

def profileCost (p : Prices) (total : ℕ) :=
  p.base + p.rate (2 ^ 21) total total * 949980807793672191

def profileTime (p : Prices) (total : ℕ) := 2 ^ 14 * profileCost p total

theorem profileCost_pos : 0 < profileCost p total := by
  unfold profileCost Meter.Prices.base
  omega

theorem failure_profile
    (limited : ∀ s seed, (program s seed).QueryBound (2 ^ 21))
    {towerError : ℝ} (stages : ∀ s, (family s).error ≤ towerError) :
    failure family program (2 ^ 47) ≤ extractionError (2 ^ 21) (2 ^ 47) towerError +
      (1 / 2 ^ 14 + ∑ i : Index,
        advantage (stopped (metered p family program (2 ^ 47)) (profileTime p total)) i) := by
  have pos : 0 < profileCost p total := profileCost_pos p
  have cap : 0 < profileTime p total := Nat.mul_pos (by decide) pos
  have h := failure_le_metered p family program limited (by decide : 0 < 2 ^ 47) stages cap
  have exactCost : (p.base : ℝ) + (p.rate (2 ^ 21) total total : ℝ) *
      (452985716736 + (((2 ^ 21 : ℕ) : ℝ) + 1) * 452985716735) = profileCost p total := by
    unfold profileCost
    norm_num
  rw [exactCost] at h
  have scale : (profileCost p total : ℝ) / profileTime p total = 1 / 2 ^ 14 := by
    have nz : (profileCost p total : ℝ) ≠ 0 := by positivity
    rw [profileTime, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
    field_simp
  rwa [scale] at h

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.metered_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.metered_expected
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.failure_le_metered
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.failure_profile

end
end ProtogaLattice.Akita.Fresh24.W24
