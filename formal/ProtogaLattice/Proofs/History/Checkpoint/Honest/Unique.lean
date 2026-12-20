import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowSearch
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Line
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.VisitWork

/-! # One selectable initial visit for a fixed honest state -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
open CheckpointBlockExposure CheckpointPermutation CheckpointInitialBlock
  CheckpointBlockChronology RoK.SelectedCheckpoint Finset
open CheckpointBlockChosen (checkedProgram)
open RoK.PermQuery (answer)
open HistoryCheckpointBytes

theorem fixed_input (q p : World) (r : Submission a seed)
    (ok : result A (environment a seed q) = some r) :
    rawInput a seed r.1 p =
      rawInput a seed (response a seed ps (environment a seed p).bytes).1 p := by
  unfold result at ok
  rw [row_eq a seed ps _ _ ok]
  unfold rawInput CheckpointAbsorbedSite.inputAt CheckpointAbsorbedSite.program absorbedOps response
  rw [pack_input,pack_input]

variable (slack m : ℕ) (i : Sample slack m)
local notation "P" => forward (checkedProgram a seed A)
local notation "V" => visited a seed A slack m
local notation "pick" => Rows.pick a seed A slack m

attribute [local irreducible] producer result Rows.pick

theorem supported_key (k : VisitKey) (mem : k ∈ supported V pick i) :
    k = visitKey a seed A i.1
      (rawInput a seed (response a seed ps (environment a seed i.1).bytes).1 i.1) := by
  obtain ⟨prior,j,hit⟩ := (supported_mem V pick i k).mp mem
  obtain ⟨r,ok,clean,rfl⟩ := (Rows.selected_row a seed A slack m k j).mp hit
  have out := (original_result a seed A j.1).symm.trans ok
  obtain ⟨s,site,_,_,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history a seed
    (absorbedOps a seed) (CheckpointInitialBlock.tail a seed) (file_ops a seed)
    (query a seed) j.1 (verified a seed A) r out clean
  let x := rawInput a seed r.1 j.1
  change (inspect x P []).run (answer j.1) = .found s at site
  have agree := visit_agrees a seed A i.1 (visitKey a seed A j.1 x) prior
  simp only [visitKey,site] at agree
  have addr : rawInput a seed r.1 i.1 = x := (stable i.1 agree).1
  have other : (inspect x P []).run (answer i.1) = .found s := by
    rw [inspect,ite_eq_right (by simp)] at site ⊢
    exact CheckpointBlockMatch.locate_stable _ x [] j.1 i.1 s site agree
  rw [← fixed_input a seed ps j.1 i.1 r ok,addr]
  change visitKey a seed A j.1 x = _
  simp only [visitKey,site,other]

theorem support_one : (supported V pick i).card ≤ 1 :=
  Finset.card_le_one.mpr fun k hk l hl =>
    (supported_key a seed ps slack m i k hk).trans (supported_key a seed ps slack m i l hl).symm

end ProtogaLattice.Exec.IVC.HistoryHonest
