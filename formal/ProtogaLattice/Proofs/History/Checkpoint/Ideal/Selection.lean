import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Permutation

/-! # A successful first-query search supplies a typed byte fork -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

open CheckpointPairPresence (gain retryCharge)
open CheckpointNestedBlock (win)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

abbrev Bits (slack m : ℕ) := Retry.Tape (Coin slack) m

variable (p : World) (bits : Bits slack m)

noncomputable def replayWorld : World :=
  match (CheckpointPhysicalPair.counted a seed A slack m bits p).1 with
  | none => p
  | some (_,q,_) => q

theorem counted_fork (clean : ¬ escape a seed A p) (pair : CheckpointFourExperiment.Pair a seed)
    (got : (CheckpointPhysicalPair.counted a seed A slack m bits p).1 = some pair) :
    Valid A ⟨environment a seed p,environment a seed pair.2.1,pair.1,pair.2.2⟩ := by
  let B := forward (checkedProgram a seed A)
  unfold CheckpointPhysicalPair.counted at got
  dsimp only at got
  split at got
  next => contradiction
  next orig raw =>
    split at got <;> try contradiction
    next s site =>
      split at got
      next live =>
        let x := finalInput a seed orig.1 p
        let read := report a seed x s.next s.before
        let base : Completion s.before := ⟨p,live.1⟩
        change (CheckpointNestedBlock.trial base live.2.1 live.2.2 read slack m bits).1.map
          (fun v => (orig,v)) = some pair at got
        obtain ⟨⟨q,t⟩,hit,rfl⟩ := Option.map_eq_some_iff.mp got
        have one := CheckpointFixedRow.verified_output a seed p A orig raw
        exact from_site a seed A q orig t s base one clean site live.2.1 live.2.2 m
          (trialTape base live.2.2 slack m bits) hit
      next => contradiction

noncomputable def suppliedPair :=
  attempt A (environment a seed p) (environment a seed (replayWorld a seed A slack m p bits))

theorem paired (clean : ¬ escape a seed A p) :
    win ((CheckpointPairProgram.run a seed A slack m bits).run p) ≤ win (suppliedPair a seed A slack m p bits) := by
  rw [CheckpointPairProgram.value]
  unfold suppliedPair replayWorld
  cases h : (CheckpointPhysicalPair.counted a seed A slack m bits p).1 with
  | none => simp [win,idle]
  | some z =>
    let fork : Fork a seed A := ⟨_,counted_fork a seed A slack m p bits clean z h⟩
    have ok := (attempt_iff A (environment a seed p) (environment a seed z.2.1) fork).mpr ⟨rfl,rfl⟩
    simp only [win,Option.isSome_map,Option.isSome_some,ok,le_refl]

theorem measured_pairs :
    measured a seed A (gain a seed slack m) p ≤ 𝔼 u, win (suppliedPair a seed A slack m p u) := by
  by_cases dirty : escape a seed A p
  · have zero : measured a seed A (gain a seed slack m) p = 0 := by
      unfold measured CheckpointStageCharge.measured
      dsimp only
      split <;> simp [dirty]
    rw [zero]
    exact expect_nonneg fun _ _ => by unfold win; split <;> norm_num
  · exact (CheckpointPairPresence.measured_le a seed A slack m p).trans
      (expect_le_expect fun u _ => paired a seed A slack m p u dirty)

theorem pair_rate (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) - retryCharge N m slack ≤
      𝔼 p : World, 𝔼 u, win (suppliedPair a seed A slack m p u) := by
  refine le_trans (b := 𝔼 p, measured a seed A (gain a seed slack m) p) ?_
    (expect_le_expect fun p _ => measured_pairs a seed A slack m p)
  refine recovery a seed A (gain a seed slack m) ?_ _ (by unfold CheckpointBlockVisit.loss; positivity) N budget room ?_
  · intro x next h fresh fits p
    exact expect_le univ_nonempty (fun u _ => CheckpointFourRate.branch_le p fresh fits (report a seed x next h) slack m u)
  · intro x next h fresh fits live size
    have bound := finite_loss live.some fresh fits (report a seed x next h) slack m
    have mono := CheckpointBlockVisits.loss_mono size room m
    change (𝔼 p : Completion h, win (report a seed x next h p.val)) -
      (𝔼 p : Completion h, 𝔼 u, win (branch fresh fits (report a seed x next h) slack m u p.val)) ≤ _
    linarith

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
