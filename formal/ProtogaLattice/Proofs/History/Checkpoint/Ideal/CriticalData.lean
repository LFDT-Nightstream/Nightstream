import ProtogaLattice.Proofs.History.Checkpoint.Ideal.TrialLog

/-! # Akita Definition 10.16(vi) on the two recorded challenges and responses -/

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

abbrev CriticalData := (NegaQ Q 64 × (Fin (2^19) → NegaQ Q 64)) × (NegaQ Q 64 × (Fin (2^19) → NegaQ Q 64))

variable {seed : List UInt8} {s : Statement seed}

def endpointsOf (t : Certificate seed s) : CriticalData :=
  ((t.c.val,response t (fun _ => t.c.val)),(t.d.val,response t (fun _ => t.d.val)))

noncomputable def fitLine (x : CriticalData) : Openings :=
  let p := interpolate x.1.1 x.2.1 x.1.2 x.2.2
  Fin.cons p.1 (fun _ : Fin 1 => p.2)

noncomputable def kernelOf (x y : CriticalData) :=
  let diff := fun z : NegaQ Q 64 × (Fin (2^19) → NegaQ Q 64) =>
    Candidate.fromThree x.1.1 x.2.1 z.1 x.1.2 x.2.2 z.2
  if diff y.1 = 0 then diff y.2 else diff y.1

theorem fit_endpoints (t : Certificate seed s) : fitLine (endpointsOf t) = candidate t :=
  (two_rows (response t) (fun _ => t.c.val) (fun _ => t.d.val)).symm

theorem kernel_endpoints (x y : Certificate seed s) :
    kernelOf (endpointsOf x) (endpointsOf y) = collision x y := rfl

theorem endpoints_cast {r : Statement seed} (t : Certificate seed s) (eq : s = r) :
    endpointsOf (eq ▸ t : Certificate seed r) = endpointsOf t := by subst r; rfl

variable {a : Application} {A : Producer a seed} (x : Fork a seed A)

noncomputable def critical : CriticalData :=
  let checkpoint := HistoryAdaptiveFork.checkpoint a seed x.val.first.1
  ((finalValue x.val.original checkpoint,fun j => RqC.toRq (x.val.first.2 j)),
    (finalValue x.val.replay checkpoint,fun j => RqC.toRq (x.val.second.2 j)))

theorem critical_endpoints (clean : ¬ DigestCollision x) :
    endpointsOf (certificate x clean) = critical x := by
  obtain ⟨left,right⟩ := endpoints x clean
  have one : (certificate x clean).c.val =
      finalValue x.val.original (HistoryAdaptiveFork.checkpoint a seed x.val.first.1) :=
    terminal a seed _ _
  have two : (certificate x clean).d.val =
      finalValue x.val.replay (HistoryAdaptiveFork.checkpoint a seed x.val.first.1) :=
    terminal a seed _ _
  unfold endpointsOf
  rw [left,right,one,two]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
