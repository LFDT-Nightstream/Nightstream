import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightKnowledge

set_option autoImplicit false

namespace NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightQueryPrice

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.RandomOracle
open NightstreamFPrime.Lifecycle.PaperAlgebra NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open scoped BigOperators

variable {lw : Nat} {fits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}

def maxAddressWeight : Nat := 326

def weight : (LightSchedule.schedule lw fits).Challenge → Nat
  | .alpha _ => 1
  | .gamma => 322
  | .round _ => 8
  | .rho _ => 0

private theorem test_weight (ch : (LightSchedule.schedule lw fits).Challenge) :
    Test.error (LightSchedule.schedule lw fits) 8 ch =
      (weight ch : ℝ) / (fieldModulus : ℝ)^2 := by
  have count : (LightSchedule.schedule lw fits).shape.jointCoefficientCount - 1 = 322 := by
    change LightShape.jointCoefficientCount - 1 = 322
    rw [LightTest.lightShape_eq]
    decide +kernel
  cases ch <;> simp [weight, Test.error, count]

private def bucket : (LightSchedule.schedule lw fits).Challenge → Nat
  | .alpha i => i.val / 6
  | .gamma => 4
  | .round i => 4 + i.val * 2 + 2
  | .rho _ => 0

private abbrev C := (LightSchedule.schedule lw fits).Challenge

private def indices : C (fits := fits) ≃ Fin 28 ⊕ Unit ⊕ Fin 28 ⊕ Fin 1 where
  toFun
    | .alpha i => .inl i
    | .gamma => .inr (.inl ())
    | .round i => .inr (.inr (.inl i))
    | .rho i => .inr (.inr (.inr i))
  invFun
    | .inl i => .alpha i
    | .inr (.inl _) => .gamma
    | .inr (.inr (.inl i)) => .round i
    | .inr (.inr (.inr i)) => .rho i
  left_inv c := by cases c <;> rfl
  right_inv i := by rcases i with i | u | i | i <;> rfl

private theorem split_sum (f : C (fits := fits) → Nat) :
    (∑ c, f c) = (∑ i, f (.alpha i)) + f .gamma + (∑ i, f (.round i)) + f (.rho (0 : Fin 1)) := by
  rw [← (indices (fits := fits)).symm.sum_comp f]
  simp only [Fintype.sum_sum_type,Fintype.sum_unique,Nat.add_assoc]
  rfl

private theorem small_buckets (n : Fin 61) :
    (∑ i : Fin 28, if i.val / 6 = n.val then 1 else 0) +
      (if 4 = n.val then 322 else 0) +
      (∑ i : Fin 28, if 4 + i.val * 2 + 2 = n.val then 8 else 0) ≤ 326 := by
  revert n
  decide +kernel

private theorem bucket_mass (k : Nat) :
    (∑ ch : (LightSchedule.schedule lw fits).Challenge, if bucket ch = k then weight ch else 0) ≤ 326 := by
  by_cases small : k < 61
  · rw [split_sum]
    rw [show (if bucket (Schedule.Challenge.rho (schedule := LightSchedule.schedule lw fits) (0 : Fin 1)) = k then weight (.rho (0 : Fin 1) : C (fits := fits)) else 0) = 0 by split <;> rfl,Nat.add_zero]
    exact small_buckets ⟨k,small⟩
  · have zero (ch : (LightSchedule.schedule lw fits).Challenge) : (if bucket ch = k then weight ch else 0) = 0 := by
      cases ch with
      | rho => simp [weight]
      | gamma => apply ite_eq_right; intro eq; change 4 = k at eq; omega
      | alpha i => have h : i.val < 28 := i.isLt
                   apply ite_eq_right; intro eq; change i.val / 6 = k at eq; omega
      | round i => have h : i.val < 28 := i.isLt
                   apply ite_eq_right; intro eq; change 4 + i.val * 2 + 2 = k at eq; omega
    simp [zero]

private theorem total : (∑ ch : C (fits := fits), weight ch) = 574 := by
  rw [split_sum]
  simp [weight,show (LightSchedule.schedule lw fits).shape.cubeVariables = 28 from rfl]

private theorem cover {Out : Type} (st : Out → (LightSchedule.schedule lw fits).Statement)
    (msg : Out → (LightSchedule.schedule lw fits).Messages 8) (ch : C (fits := fits)) (out base : Out)
    (nz : weight ch ≠ 0) :
    bucket ch = (Test.point (st out) (msg out) ch).val.length - ((LightSchedule.schedule lw fits).statementCalls (st base)).length := by
  change bucket ch = ((LightSchedule.schedule lw fits).challengeCalls (st out) (msg out) ch).length - _
  rw [Schedule.challengeCalls_length, (LightSchedule.schedule lw fits).statementCalls_length (st out) (st base), Nat.add_sub_cancel_left]
  have dims : (LightSchedule.schedule lw fits).shape.cubeVariables = 28 := rfl
  have blocks : Schedule.roundCallCount 8 = 2 := rfl
  cases ch <;> first | exact (nz rfl).elim | simp [bucket, Schedule.offset, dims, blocks]

theorem price_le_of_distinct {Out : Type} (a : OracleComp (Test.Point (LightSchedule.schedule lw fits) 8) Test.Answer Out)
    (st : Out → (LightSchedule.schedule lw fits).Statement)
    (msg : Out → (LightSchedule.schedule lw fits).Messages 8) {q : Nat}
    (cap : ∀ o, (a.queries o).toFinset.card ≤ q) :
    SelectedQueries.price a st msg ≤ ((326 * q + 574 : Nat) : ℝ) / (fieldModulus : ℝ)^2 := by
  classical
  let pt := fun (ch : (LightSchedule.schedule lw fits).Challenge) out => Test.point (st out) (msg out) ch
  unfold SelectedQueries.price
  rw [← Finset.expect_sum_comm]
  apply (Finset.expect_le_expect (g := fun _ => ((326 * q + 574 : Nat) : ℝ) / (fieldModulus : ℝ)^2) _).trans (Finset.expect_const Finset.univ_nonempty _).le
  intro o _
  let baseLength := ((LightSchedule.schedule lw fits).statementCalls (st (a.run o))).length
  let classOf := fun (p : Test.Point (LightSchedule.schedule lw fits) 8) => p.val.length - baseLength
  let eligible := fun (ch : C (fits := fits)) p => bucket ch = classOf p
  let decideEligible (i : C (fits := fits)) (p : Test.Point (LightSchedule.schedule lw fits) 8) :
      Decidable (eligible i p) := Nat.decEq (bucket i) (classOf p)
  have covers (ch : C (fits := fits)) (out : Out) (nonzero : weight (fits := fits) ch ≠ 0) : eligible ch (pt ch out) :=
    cover (fits := fits) st msg ch out (a.run o) nonzero
  have limits (p : Test.Point (LightSchedule.schedule lw fits) 8) :
      (∑ ch : C (fits := fits), if eligible ch p then weight ch else 0) ≤ 326 := by
    simpa only [eligible] using bucket_mass (fits := fits) (classOf p)
  have score := SelectedQueries.weighted_cap a pt (weight (fits := fits)) eligible covers 326 limits o
  have ceiling := score.trans (Nat.add_le_add_right (Nat.mul_le_mul_right 326 (cap o)) _)
  rw [total, Nat.mul_comm q 326] at ceiling
  simp_rw [test_weight, ← mul_div_assoc]
  rw [← Finset.sum_div]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast ceiling

theorem price_le {Out : Type} (a : OracleComp (Test.Point (LightSchedule.schedule lw fits) 8) Test.Answer Out)
    (st : Out → (LightSchedule.schedule lw fits).Statement)
    (msg : Out → (LightSchedule.schedule lw fits).Messages 8) {q : Nat} (cap : a.QueryBound q) :
    SelectedQueries.price a st msg ≤ ((maxAddressWeight * q + 574 : Nat) : ℝ) / (fieldModulus : ℝ)^2 :=
  price_le_of_distinct a st msg fun o => (List.toFinset_card_le _).trans (cap.queries_length_le o)

end NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightQueryPrice
