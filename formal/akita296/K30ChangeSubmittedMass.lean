import K30ChangeSubmittedRecovery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.Factored.Small.Ideal
open Wire
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) {Tape Coin : Type} [Fintype Tape] [Fintype Coin]
  (p : Adversary b Tape) (P : Pool b Tape Coin) (x : Fold.Plan P.typed)
  (test : Test)

def recoveredMass : ℝ :=
  𝔼 d, mean b.programs (recovered b p P x test d)

def jointFailure : ℝ :=
  unclean b p test + 𝔼 d, mean b.programs (missing b p P x test d)

omit [Fintype Coin] in
theorem split_at (d : Fold.Draw Coin) :
    mean b.programs (matchedTrial b p test) =
      mean b.programs (recovered b p P x test d) + mean b.programs (missing b p P x test d) := by
  unfold mean chance Bundle.Application.probability
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_congr rfl fun a _ => Finset.expect_congr rfl fun s _ =>
    Finset.expect_congr rfl fun r _ => Finset.expect_congr rfl fun t _ => ?_
  by_cases good : Fold.Delivered b.programs b.registration (reader b) (family b p)
    P.typed x d a s r t <;> simp [recovered, missing, good]

theorem failure_nonneg : 0 ≤ jointFailure b p P x test := by
  refine add_nonneg (unclean_nonneg b p test) ?_
  unfold mean chance Bundle.Application.probability
  repeat' refine Finset.expect_nonneg fun _ _ => ?_
  split <;> norm_num

theorem false_zero : recoveredMass b p P x (falseOutput b) = 0 := by
  unfold recoveredMass mean chance Bundle.Application.probability
  simp only [ite_eq_right (no_false_recovery b p P x _), Finset.expect_const_zero]

theorem missing_le :
    (𝔼 d, mean b.programs (missing b p P x test d)) ≤
      𝔼 d, mean b.programs (Fold.failure b.programs b.registration (reader b)
        (family b p) P.typed x d) :=
  Finset.expect_le_expect fun d _ => mean_mono b.programs (fun _ _ _ _ => failure b p P x test d)

variable [Nonempty Tape] [Nonempty Coin]

theorem split_probability :
    probability b p test = recoveredMass b p P x test + jointFailure b p P x test := by
  have h : mean b.programs (matchedTrial b p test) =
      𝔼 d, (mean b.programs (recovered b p P x test d) + mean b.programs (missing b p P x test d)) := by
    simp only [← split_at, Finset.expect_const Finset.univ_nonempty]
  rw [clean_split, h, Finset.expect_add_distrib, recoveredMass, jointFailure, add_left_comm]

theorem false_eq :
    probability b p (falseOutput b) = jointFailure b p P x (falseOutput b) := by
  rw [split_probability b p P x, false_zero, zero_add]

omit [Nonempty Coin] in
theorem joint_le (lim : Budget b p)
    (typed_bound : (𝔼 d, mean b.programs (Fold.failure b.programs b.registration
      (reader b) (family b p) P.typed x d)) ≤ Fold.allowance) :
    jointFailure b p P x test ≤ 1 / 2^200 + Fold.allowance :=
  add_le_add (unclean_le b p test lim) ((missing_le b p P x test).trans typed_bound)

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.split_at
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.failure_nonneg
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.false_zero
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.missing_le
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.split_probability
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.false_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.joint_le
