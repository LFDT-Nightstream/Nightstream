import ProtogaLattice.Proofs.History.Checkpoint.Replay.Zero.Replay
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Return

/-! # Finite retries of the zero-fresh return at its original initial address -/

namespace ProtogaLattice.Exec.IVC.CheckpointZeroRetry
open Protocols.IVC LaneCost AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointSavedPair CheckpointPermutation
  CheckpointBlockExposure CheckpointInitialBlock CheckpointEmbeddedSite CheckpointInitialWalk CheckpointInitialResample
  CheckpointZeroReplay CheckpointRawReturn CheckpointShiftedRate RoK.SelectedCheckpoint RoK.PermQuery OracleComp OracleSpec
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "Row" => Submission k.app seed
variable (A : OracleComp Mixed (Option (Submission k.app (List.ofFn k.seed))))

noncomputable def mark (x : Block) (p : Equiv.Perm Block) : Bool :=
  ((raw k A).run p).any fun r => decide (r.1.folds < 64 ∧ CheckpointBlockMatch.Clean k.app seed (guarded k A) p ∧
    r.1.fresh.1 = 0 ∧ CheckpointAdaptiveRow.opens k r.1.running.cm 16384 r.2 ∧ rawInput k.app seed r.1 p = x)

theorem mark_iff (x : Block) (p : Equiv.Perm Block) :
    mark k A x p = true ↔ ∃ t, returnsAt k A x p t := by
  cases ret : (raw k A).run p with
  | none => simp [mark,returnsAt,usable,ret]
  | some r => simp [mark,returnsAt,usable,ret,and_assoc]

noncomputable def retry (p : Equiv.Perm Block) (r : Row) (padding n : ℕ)
    (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n) : Option (Equiv.Perm Block) :=
  let x := rawInput k.app seed r.1 p
  match (inspect x (forward (guarded k A)) []).run (answer p) with
  | .found s =>
    if old : RoK.Agrees p s.before then
      if ok : FreshProfile s.before x (profile p x) then
        replayMarked (mark k A) ok ⟨p,old,rfl⟩ padding n bits
      else none
    else none
  | _ => none

open CheckpointBlockChosen CheckpointBlockMatch CheckpointRepeatedOpening in
open HistoryFoldCollision in
theorem returned_bound (p q : Equiv.Perm Block) (r : Row) (original : usable k A p r)
    (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (hit : retry k A p r padding n bits = some q) :
    let x := rawInput k.app seed r.1 p
    rates q x ≠ rates p x ∧ ∃ t, returnsAt k A x q t ∧
      (evidence k r t ∨ (fileStatement k.app seed r.1 = fileStatement k.app seed t.1 ∧ r.2 = t.2) ∧
        passes k t.1 (zeroCandidate k t) q = passes k r.1 (zeroCandidate k r) q) := by
  intro x
  obtain ⟨s,found,old,_,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history k.app seed
    (absorbedOps k.app seed) (tail k.app seed) (file_ops k.app seed) (query k.app seed) p A r
    ((raw_value k A p).symm.trans original.1) original.2.2.1
  simp only [retry,found,dite_eq_left old] at hit
  split at hit
  next ok =>
    have marked := (mark_iff k A x p).2 ⟨r,original,rfl⟩
    unfold replayMarked at hit
    dsimp only at hit
    change mark k A (rawInput k.app seed r.1 p) p = true at marked
    simp only [marked,ite_true] at hit
    obtain ⟨b,kept,rfl⟩ := Option.map_eq_some_iff.mp hit
    obtain ⟨selected,distinct⟩ := Option.filter_eq_some_iff.mp kept
    have other := search_read _ n bits b selected
    obtain ⟨t,two,addr⟩ := (mark_iff k A x _).1 other
    obtain ⟨ag,_,rate⟩ := realized ok ⟨p,old,rfl⟩ (sample padding b)
    exact ⟨fun h => (of_decide_eq_true distinct) (rate.symm.trans h),t,⟨two,addr⟩,
      transfer_bound k A _ _ r t original two s found ag addr.symm ((stable _ ag).1.trans addr.symm)⟩
  next => contradiction

open CheckpointBlockChosen CheckpointBlockMatch CheckpointRepeatedOpening in
theorem returned (p q : Equiv.Perm Block) (r : Row) (original : usable k A p r)
    (padding n : ℕ) (bits : Retry.Tape (CheckpointWalkTrial.Coin padding) n)
    (hit : retry k A p r padding n bits = some q) :
    let x := rawInput k.app seed r.1 p
    rates q x ≠ rates p x ∧ ∃ t, returnsAt k A x q t ∧
      (evidence k r t ∨ passes k t.1 (zeroCandidate k t) q = passes k r.1 (zeroCandidate k r) q) := by
  obtain ⟨distinct,t,atX,ev⟩ := returned_bound k A p q r original padding n bits hit
  exact ⟨distinct,t,atX,ev.imp_right And.right⟩

noncomputable def miss (p : Equiv.Perm Block) (padding n : ℕ) : ℝ :=
  match (raw k A).run p with
  | none => 0
  | some r => if usable k A p r then
      𝔼 b, if (retry k A p r padding n b).isNone then (1:ℝ) else 0
    else 0

private theorem miss_le (p : Equiv.Perm Block) (padding n : ℕ) :
    miss k A p padding n ≤ selectedScore k A (markedSiteLoss (mark k A) padding n) p := by
  unfold miss selectedScore
  cases ret : (raw k A).run p with
  | none => exact le_rfl
  | some r =>
    let x := rawInput k.app seed r.1 p
    let locate := (inspect x (forward (guarded k A)) []).run (answer p)
    have unit : (𝔼 b, if (retry k A p r padding n b).isNone then (1:ℝ) else 0) ≤ 1 :=
      Finset.expect_le Finset.univ_nonempty fun _ _ => by split <;> norm_num
    change (if usable k A p r then _ else _) ≤ match locate with
      | .found s => if old : RoK.Agrees p s.before then markedSiteLoss (mark k A) padding n ⟨p,old⟩ x else 1
      | _ => 1
    cases site : locate with
    | found s =>
      dsimp only
      by_cases old : RoK.Agrees p s.before
      swap
      · rw [dite_eq_right old]; split <;> first | exact unit | norm_num
      rw [dite_eq_left old]
      by_cases ok : FreshProfile s.before x (profile p x)
      swap
      · simp only [markedSiteLoss,dite_eq_right ok]
        split <;> first | exact unit | norm_num
      simp only [markedSiteLoss,dite_eq_left ok]
      rw [marked_loss (mark k A) ok ⟨p,old,rfl⟩ padding n]
      change (inspect x (forward (guarded k A)) []).run (answer p) = .found s at site
      by_cases yes : usable k A p r
      · have marked := (mark_iff k A x p).2 ⟨r,yes,rfl⟩
        rw [ite_eq_left yes]
        simp only [retry,show rawInput k.app seed r.1 p = x from rfl,site,dite_eq_left old,dite_eq_left ok,marked,true_and,le_refl]
      · rw [ite_eq_right yes]
        exact Finset.expect_nonneg fun _ _ => by split <;> norm_num
    | previous | inverse | absent => split <;> first | exact unit | norm_num

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
theorem original_miss (padding n S : ℕ) (budget : MixedBound A S) :
    let N := S + 2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, miss k A p padding n) ≤ capacityLoss N +
      N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N) := by
  intro N room
  exact (Finset.expect_le_expect (s := Finset.univ) (fun p _ => miss_le k A p padding n)).trans
    (selected_marked_retry k A (mark k A) padding n S budget room)

open CheckpointBlockWork CheckpointVerifierBudget CheckpointBlockChosen in
theorem saved_miss (B : OracleComp Mixed CheckpointClearFileProducer.Arguments)
    (limits : ℕ → CheckpointHistoryReplay.Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries)
    (padding n S : ℕ) (budget : MixedBound B S) :
    let P := CheckpointSavedSite.producer k B limits caps tries history
    let N := (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 2*rowCost k.app seed
    N < Params.v1Modulus^5 →
    (𝔼 p, miss k P p padding n) ≤ capacityLoss N +
      N*(CheckpointAdaptiveReturn.retryBound padding n + CheckpointInitialAverage.capLoss N) :=
  original_miss k _ padding n _ (CheckpointSavedSite.calls k B limits caps tries history S budget)

end ProtogaLattice.Exec.IVC.CheckpointZeroRetry
