import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessReduction
import ProtogaLattice.Proofs.History.Checkpoint.Replay.FixedAcceptance

/-! # Producer budget and necessary breadth of the accepted support for the short example -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointVerifierBudget CheckpointFixedAcceptance CheckpointPermutation
open PhysicalBitProgram PhysicalRecursiveStage AdaptiveChildStage
variable {b : ℕ} (F : Family b)

def ProducerBound (S : ℕ) := ∀ z t, MixedBound (F z t).2 S

theorem guarded {S : ℕ} (budget : ProducerBound F S) : Guarded F (S + 69615) := by
  intro z t
  have h := guarded_verified_budget (F z t).1 (List.ofFn z) (F z t).2 S (budget z t)
  have width : ((F z t).1.lane (List.ofFn z)).dk.cs.w = 4 := rfl
  simp only [rowCost,width] at h
  exact h

set_option maxRecDepth 4096
attribute [local irreducible] seedWitness average readerProfile result acceptedMass

theorem producer_success {J : ℕ} {obs : Observer b (2^83) J} {p : Charge} {ε δ : ℝ}
    (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass)
    (run : ObservedMachine p (observed obs) (packed ∘ record F 16 (2^32) (2^32) (2^20) 4 (2^83)))
    (sis : ReporterBound F (2^83) obs (readerProfile p kernelReader) VectorWin ε)
    (hash : ReporterBound F (2^83) obs (readerProfile p digestReader) DigestWin δ) :
    997/2000 - ε - δ ≤ seedWitness F 16 (2^32) (2^32) (2^20) 4 (2^83) :=
  fixed_success F (guarded F budget) accept run sis hash

def SmallSupport (a : Application) (s : List UInt8) (A : Producer a s) : Prop :=
  ∃ pool : Finset (Submission a s), pool.card ≤ 2^127 ∧ (∀ r ∈ pool, r.1.fresh.1 ≠ 0) ∧
    ∀ p r, result A (environment a s p) = some r → r ∈ pool

private theorem price {size : ℕ} (bound : size ≤ 2^127) :
    (size:ℝ) * queryLoss (2^20) ≤ 17/50 := by
  unfold queryLoss
  rw [CheckpointLambdaUniform.block_card]
  have le : (size:ℝ) ≤ (2:ℝ)^127 := by exact_mod_cast bound
  refine le_trans (mul_le_mul_of_nonneg_right le (by positivity)) ?_
  norm_num [Params.v1Modulus]

theorem support_limit (a : Application) (s : List UInt8) (A : Producer a s)
    (budget : MixedBound (CheckpointPermutation.guard a s (CheckpointBlockExposure.verified a s A)) (2^20))
    (small : SmallSupport a s A) : acceptedMass a s A ≤ 17/50 := by
  obtain ⟨pool,size,nonzero,cover⟩ := small
  have room : 2^20 ≤ Fintype.card Block := by rw [CheckpointLambdaUniform.block_card]; decide
  have bound := catalogue a s A pool nonzero (2^20) (mixed_bound a s _ _ budget) room
  refine le_trans ?_ (bound.trans (price size))
  unfold acceptedMass
  apply expect_le_expect
  intro p _
  unfold indicator
  split
  · rename_i accepted
    obtain ⟨r,hit⟩ := Option.isSome_iff_exists.mp accepted
    have inside : acceptedIn a s A pool p := ⟨r,cover p r hit,(forward_result a s A p).trans hit⟩
    rw [ite_eq_left inside]
  · split <;> norm_num

noncomputable def outside (a : Application) (s : List UInt8) (A : Producer a s) :=
  indicator (¬SmallSupport a s A)

private theorem breadth_fraction {x y : ℝ} (accept : 1/2 ≤ x) (le : x ≤ 17/50 + 33/50*y) :
    8/33 ≤ y := by linarith

theorem needs_breadth (budget : ProducerBound F 978961) (accept : 1/2 ≤ average F acceptedMass) :
    8/33 ≤ average F outside := by
  apply breadth_fraction accept
  unfold average
  have bound : ∀ z t, acceptedMass (F z t).1 (List.ofFn z) (F z t).2 ≤
      17/50 + 33/50 * outside (F z t).1 (List.ofFn z) (F z t).2 := by
    intro z t
    by_cases small : SmallSupport (F z t).1 (List.ofFn z) (F z t).2
    · simpa [outside,indicator,small] using
        support_limit (F z t).1 (List.ofFn z) (F z t).2 (guarded F budget z t) small
    · have one : acceptedMass (F z t).1 (List.ofFn z) (F z t).2 ≤ 1 := by
        unfold acceptedMass indicator
        exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
      norm_num [outside,indicator,small]
      exact one
  have mean := expect_le_expect (s := Finset.univ) fun z _ =>
    expect_le_expect (s := Finset.univ) fun t _ => bound z t
  simpa only [expect_add_distrib,← Finset.mul_expect,Fintype.expect_const] using mean

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
