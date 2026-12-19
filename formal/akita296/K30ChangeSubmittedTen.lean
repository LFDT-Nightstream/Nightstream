import K30ChangeSubmittedMass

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

private theorem observed_all {a : Seed} {s : Supply} {v : Option (Compact.Reading Parsed)}
    (hit : observed b test a s v) : observed b all a s v := by
  cases v with
  | none => contradiction
  | some _ => exact ⟨hit.1, trivial⟩

theorem subset : jointFailure b p P x test ≤ jointFailure b p P x all := by
  unfold jointFailure
  refine add_le_add ?_ (Finset.expect_le_expect fun d _ => mean_mono b.programs ?_)
  · unfold unclean
    repeat' refine Finset.expect_le_expect fun _ _ => ?_
    dsimp only
    split
    · rename_i bad
      rw [ite_eq_left ⟨bad.1, observed_all b test bad.2⟩]
    · split <;> norm_num
  · intro a s r t miss
    exact ⟨⟨miss.1.1, observed_all b test miss.1.2⟩, miss.2⟩

theorem scale : 1 / 2^200 + Fold.allowance = 1 / 2^200 + 657 / 2^20 ∧
    1 / 2^200 + Fold.allowance < 1 / 2^10 := by
  rw [Fold.scale.1]
  norm_num

variable [Nonempty Tape] [Nonempty Coin]

theorem ten
    (budget : Budget b p)
    (akita : Fold.matrixRisk b.programs (reader b) (family b p) ≤ 1 / 2^12)
    (localFold : Fold.Knowledge b.programs (reader b) b.registration.guard
      (family b p) P.typed (1 / 2^19))
    (msis : ∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.binding b.programs (reader b) (family b p) P.typed y d)) ≤ 1 / 2^13)
    (state : ∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.collision b.programs (reader b) (family b p) P.typed y d)) ≤ 1 / 2^13)
    (roots : ∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.endpoint b.programs b.registration (reader b) (family b p) P.typed y d)) ≤ 1 / 2^13) :
    ∃ y : Fold.Plan P.typed,
      probability b p (falseOutput b) ≤ jointFailure b p P y all ∧
      jointFailure b p P y all ≤ 1 / 2^200 + 657 / 2^20 ∧
      (1 : ℝ) / 2^200 + 657 / 2^20 < 1 / 2^10 ∧
      (∀ f : Test, probability b p f = recoveredMass b p P y f + jointFailure b p P y f ∧
        0 ≤ jointFailure b p P y f ∧ jointFailure b p P y f ≤ jointFailure b p P y all) ∧
      Recovers b p P y ∧
      (∀ a, Work (b.programs.deploy a) (reader b) (family b p a)) ∧
      ∀ d a s r t, Fold.calls b.programs (reader b) (family b p) P.typed y d a s r t ≤ 8 := by
  obtain ⟨y, _, bound, _, work, calls⟩ :=
    Live.ten b (reader b) (family b p) P.typed (bounded b p budget) akita localFold msis state roots
  refine ⟨y, ?_, ?_, scale.1 ▸ scale.2, ?_, recovers b p P y, work, calls⟩
  · rw [false_eq b p P y]
    exact subset b p P y (falseOutput b)
  · rw [← scale.1]
    exact joint_le b p P y all budget bound
  · intro f
    exact ⟨split_probability b p P y f, failure_nonneg b p P y f, subset b p P y f⟩

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.subset
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.scale
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.ten
