import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaSelection
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaReading
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedFork
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnTrial

/-! # Stop at the first clean row before attempting either final replay -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open HistoryFoldCollision
open Restoration (selection selection_run select_iff reading reading_run)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n : ℕ)
local notation "V" => visited a seed A slack m
local notation "R" => retained a seed A slack m

noncomputable def pick (i : Sample slack m) := (selection a seed A).run i.1
local notation "P" => pick a seed A slack m
local notation "T" => ReturnTape a seed A slack m n
local notation "S" => seek V P n
variable (k : VisitKey) (i : Sample slack m)
open CheckpointInitialBlock (rawInput)

theorem selected_row :
    P i = some k ↔ ∃ r, result A (environment a seed i.1) = some r ∧
      ¬escape a seed A i.1 ∧ visitKey a seed A i.1 (rawInput a seed r.1 i.1) = k := by
  rw [pick,selection_run,select_iff]

theorem cover (j : Sample slack m) (h : VisitKey) (hit : P j = some h) : h ∈ V j := by
  obtain ⟨r,ok,_,rfl⟩ := (selected_row a seed A slack m h j).mp hit
  exact visit_original a seed A j.1 r ok

theorem draws (hit : P i = some k) (j : Sample slack m) :
    j ∈ pool V k ↔ RoK.Agrees j.1 k.2 := by
  obtain ⟨r,ok,_,rfl⟩ := (selected_row a seed A slack m k i).mp hit
  rw [pool,mem_filter,and_iff_right (mem_univ _)]
  exact visit_completions a seed A i.1 r ok j.1

theorem retained_pick (u : Fork a seed A) (got : R i = some u) :
    P i = some (keyOf a seed A slack m i u) := by
  obtain ⟨clean,first,_⟩ := retained_origin a seed A slack m i u got
  exact (selected_row a seed A slack m _ i).mpr ⟨_,first,clean,rfl⟩

noncomputable def read (j : Sample slack m) := (reading a seed A slack m j.2).run j.1

theorem read_eq (hit : P i = some k) : read a seed A slack m i = (R i).map Lazy.saveFork := by
  obtain ⟨_,_,clean,_⟩ := (selected_row a seed A slack m _ i).mp hit
  exact reading_run a seed A slack m i.2 i.1 clean

noncomputable def run (t : T k) : Option (ReturnProof a seed) := do
  let j ← (S k t).1
  let u ← read a seed A slack m i
  let v ← read a seed A slack m j.val
  Lazy.joinSaved u v

variable (t : ReturnTape a seed A slack m n k) (hit : pick a seed A slack m i = some k)
include hit

theorem run_eq :
    run a seed A slack m n k i t =
      ((S k t).1.bind fun j => (R i).bind fun u => (R j.val).bind (joinForks u)) := by
  unfold run
  cases found : (S k t).1 with
  | none => rfl
  | some j =>
    have second := seek_selected V P n k t j found
    simp only [bind,Option.bind,read_eq a seed A slack m k i hit,read_eq a seed A slack m k j.val second]
    cases R i with
    | none => rfl
    | some u =>
      cases R j.val with
      | none => rfl
      | some v => exact Lazy.join_saved u v

theorem sound (e : ReturnProof a seed) (out : run a seed A slack m n k i t = some e) :
    ∃ r, result A (environment a seed i.1) = some r ∧ Proves (statement a seed r.1) e := by
  rw [run_eq a seed A slack m n k i t hit] at out
  obtain ⟨j,found,out⟩ := Option.bind_eq_some_iff.mp out
  obtain ⟨u,one,out⟩ := Option.bind_eq_some_iff.mp out
  obtain ⟨v,two,ev⟩ := Option.bind_eq_some_iff.mp out
  have right := seek_selected V P n k t j found
  have eq := (retained_pick a seed A slack m i u one).symm.trans
    (hit.trans (right.symm.trans (retained_pick a seed A slack m j.val v two)))
  have same := route_match a seed A slack m i u j.val v one two (by simp only [route,one,two,Option.map_some,eq])
  exact ⟨_,(retained_origin a seed A slack m i u one).2.1,join_sound u v same e ev⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows
