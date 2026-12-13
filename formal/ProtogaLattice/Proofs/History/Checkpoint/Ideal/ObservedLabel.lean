import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ObservedRoute

/-! # Computing the invalid opening label from the two recorded responses -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel
open Math Relations Protocols RoK
attribute [local irreducible] Good
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

theorem two_rows {B : Type*} [CommRing B] {n : ℕ} (w : (Fin 1 → B) → Fin n → B)
    (c d : Fin 1 → B) :
    let pair := interpolate (c 0) (d 0) (w c) (w d)
    rewindExtract w c d = Fin.cons pair.1 (fun _ : Fin 1 => pair.2) := by
  have eq : rewindOpening w c d = fun _ => (interpolate (c 0) (d 0) (w c) (w d)).2 := by
    funext j
    rw [Subsingleton.elim j 0,rewindOpening,update_fin_one]
    rfl
  simp only [rewindExtract,eq,Fin.sum_univ_one,interpolate]

noncomputable def line (r : CheckpointPairProgram.Reading a seed) : Openings :=
  let p := interpolate (RqC.toRq (CheckpointFinalEntry.decode (finalWords r.old)))
    (RqC.toRq (CheckpointFinalEntry.decode r.replacement))
    (fun j => RqC.toRq (r.original.2 j)) (fun j => RqC.toRq (r.alternate.2 j))
  Fin.cons p.1 (fun _ : Fin 1 => p.2)

noncomputable def readLabel (r : CheckpointPairProgram.Reading a seed) : Option (Statement seed × Openings) :=
  if ¬ (r.original.1.running ≠ r.alternate.1.running ∧
      (a.lane seed).xof.digest r.original.1.running = (a.lane seed).xof.digest r.alternate.1.running) then
    if Good seed (statement a seed r.original.1) (line a seed r) then none
    else some (statement a seed r.original.1,line a seed r)
  else none

variable (p : World) (b : Bits slack m) (clean : ¬ escape a seed A p) (z : CheckpointFourExperiment.Pair a seed)
  (got : (CheckpointPhysicalPair.counted a seed A slack m b p).1 = some z)
local notation "fork" => (Subtype.mk _ (counted_fork a seed A slack m p b clean z got) : Fork a seed A)

include clean got in
theorem pair_line (c : ¬ DigestCollision fork) :
    candidate (certificate fork c) = line a seed (CheckpointPairProgram.view a seed p z) := by
  let t := certificate fork c
  have eq := two_rows (response t) (fun _ => t.c.val) (fun _ => t.d.val)
  have lhs : t.c.val = finalValue (environment a seed p) (HistoryAdaptiveFork.checkpoint a seed z.1.1) :=
    terminal a seed (environment a seed p) z.1.1
  have rhs : t.d.val = finalValue (environment a seed z.2.1) (HistoryAdaptiveFork.checkpoint a seed z.1.1) :=
    terminal a seed (environment a seed z.2.1) z.1.1
  have shared := (counted_fork a seed A slack m p b clean z got).shared
  change HistoryAdaptiveFork.checkpoint a seed z.1.1 = HistoryAdaptiveFork.checkpoint a seed z.2.2.1 at shared
  rw [decoded_final] at lhs
  rw [shared,decoded_final] at rhs
  unfold fileOutput at rhs
  rw [CheckpointPairOpening.input_matches a seed A slack m b p z got] at rhs
  obtain ⟨one,two⟩ := endpoints fork c
  refine eq.trans ?_
  rw [show response t (fun _ => t.c.val) = _ from one,show response t (fun _ => t.d.val) = _ from two,lhs,rhs]
  rfl

include clean got in
theorem pair_label :
    invalidLabel fork = readLabel a seed (CheckpointPairProgram.view a seed p z) := by
  unfold invalidLabel readLabel
  split
  next c =>
    rw [pair_line a seed A slack m p b clean z got c]
    exact (ite_eq_left c).symm
  next c => exact (ite_eq_right c).symm

local notation "O" => observe a seed A slack m

theorem logged_label (i : Sample slack m) (safe : ¬ escape a seed A i.1) :
    labels a seed A slack m i = (O i).2.1.bind (readLabel a seed) := by
  change _ = ((CheckpointPairProgram.run a seed A slack m i.2).run i.1).bind _
  rw [CheckpointPairProgram.value,labels,retained,ite_eq_right safe]
  unfold suppliedPair replayWorld
  cases h : (CheckpointPhysicalPair.counted a seed A slack m i.2 i.1).1 with
  | none => simp [idle]
  | some y =>
    let x : Fork a seed A := ⟨_,counted_fork a seed A slack m i.1 i.2 safe y h⟩
    rw [(attempt_iff A (environment a seed i.1) (environment a seed y.2.1) x).mpr ⟨rfl,rfl⟩]
    exact pair_label a seed A slack m i.1 i.2 safe y h

theorem label_preserved (i j : Sample slack m) (same : O i = O j) :
    labels a seed A slack m i = labels a seed A slack m j := by
  have esc : escape a seed A i.1 ↔ escape a seed A j.1 := by
    unfold escape
    rw [checked_log a seed A slack m i j same]
  by_cases dirty : escape a seed A i.1
  · simp [labels,retained,dirty,esc.mp dirty]
  rw [logged_label a seed A slack m i dirty,logged_label a seed A slack m j (mt esc.mpr dirty),same]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
