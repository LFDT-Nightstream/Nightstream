import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Shared

/-! # Constructing the binary checkpoint certificate from two byte executions -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open _root_.OracleComp _root_.OracleSpec

variable {a : Application} {seed : List UInt8}

noncomputable def finalValue (H : Environment) (tr : Exec.Transcript) :=
  RqC.toRq (sampleChallenge Q 64 (H.bytes tr 40))

structure Runs (T : Type) where
  original : Environment
  replay : Environment
  first : T
  second : T

structure Valid (A : Prover a seed) (x : Runs (Submission a seed)) : Prop where
  accepted : Returned a seed x.original A x.first
  repeated : Returned a seed x.replay A x.second
  shared : HistoryAdaptiveFork.checkpoint a seed x.first.1 = HistoryAdaptiveFork.checkpoint a seed x.second.1
  fixed : Earlier a seed x.original x.replay x.first.1
  different : finalValue x.original (HistoryAdaptiveFork.checkpoint a seed x.first.1) ≠
    finalValue x.replay (HistoryAdaptiveFork.checkpoint a seed x.first.1)

abbrev Fork (a : Application) (seed : List UInt8) (A : Prover a seed) := { x // Valid A x }

variable {A : Prover a seed} (x : Fork a seed A)

def input := statement a seed x.val.first.1

def DigestCollision : Prop :=
  x.val.first.1.running ≠ x.val.second.1.running ∧
    (a.lane seed).xof.digest x.val.first.1.running = (a.lane seed).xof.digest x.val.second.1.running

theorem distinct : value a seed x.val.original x.val.first.1 ≠ value a seed x.val.replay x.val.first.1 := by
  intro eq
  have e := congrArg Subtype.val eq
  rw [terminal,terminal] at e
  exact x.property.different e

noncomputable def leftView := view a seed x.val.original x.val.first.1 x.val.first.2
noncomputable def rightView := view a seed x.val.replay x.val.first.1 x.val.second.2

theorem left_checked :
    Replay.checks seed (input x) (leaf (pre a seed x.val.original x.val.first.1)
      (value a seed x.val.original x.val.first.1)) (leftView x) :=
  (checks_iff a seed _ _ _).mp
    ((HistoryJointOracle.returned a seed x.val.original.bytes (byteRun x.val.original A) x.val.first).mp x.property.accepted).2

theorem right_checked (clean : ¬ DigestCollision x) :
    Replay.checks seed (input x) (leaf (pre a seed x.val.original x.val.first.1)
      (value a seed x.val.replay x.val.first.1)) (rightView x) := by
  have accepted := ((HistoryJointOracle.returned a seed x.val.replay.bytes (byteRun x.val.replay A) x.val.second).mp x.property.repeated).2
  have cap : x.val.first.1.folds < 64 := (left_checked x).1
  have same := (same_verification a seed x.val.first.1 x.property.shared cap _ _ accepted).resolve_right clean
  rw [same_pre a seed _ _ _ x.property.fixed]
  exact (checks_iff a seed _ _ _).mp same

noncomputable def certificate (clean : ¬ DigestCollision x) : Certificate seed (input x) :=
  combine (pre a seed x.val.original x.val.first.1) (value a seed x.val.original x.val.first.1)
    (value a seed x.val.replay x.val.first.1) (leftView x) (rightView x) (distinct x)
    (messages a seed _ _ _ _ _ x.property.fixed) (left_checked x) (right_checked x clean)

theorem endpoints (clean : ¬ DigestCollision x) :
    let b := certificate x clean
    response b (fun _ => b.c.val) = (fun j => RqC.toRq (x.val.first.2 j)) ∧
      response b (fun _ => b.d.val) = (fun j => RqC.toRq (x.val.second.2 j)) := by
  intro b
  have ne : b.d.val ≠ b.c.val := b.distinct.symm
  change (if b.c.val = b.c.val then (leftView x).opening else (rightView x).opening).w = _ ∧
    (if b.d.val = b.c.val then (leftView x).opening else (rightView x).opening).w = _
  rw [ite_eq_left rfl,ite_eq_right ne]
  exact ⟨rfl,rfl⟩

def Observed : Log := fun i w =>
  ∃ k ∈ schedule (leftView x),
    (encodeKey (origin a seed x.val.first.1) k,width k) ∈
      (runLog (answer x.val.original.bytes) (HistoryJointOracle.checked a seed (byteRun x.val.original A))).map (fun e => e.1) ∧
    stage (table a seed x.val.original x.val.first.1) k = i ∧ table a seed x.val.original x.val.first.1 k = w

theorem actual_prefix :
    prefixOf (table a seed x.val.original x.val.first.1) (leftView x) = pre a seed x.val.original x.val.first.1 := by
  have h := (path_view a seed x.val.original x.val.first.1 x.val.first.2).trans (leaf_eq a seed x.val.original x.val.first.1).symm
  exact congrArg (fun y : Path => (y.1,y.2.1,y.2.2.1)) h

theorem recorded (clean : ¬ DigestCollision x) : Covered (Observed x) (certificate x clean) := by
  change CoveredAt (Observed x) (Replay.answers (leftView x)) (pre a seed x.val.original x.val.first.1)
    (leftView x).foldCoefficients
  rw [← actual_prefix]
  apply covered
  intro k mem
  refine ⟨k,mem,?_,rfl,rfl⟩
  rw [returned_log a seed _ _ _ x.property.accepted]
  exact List.mem_append_right _ (List.mem_map.mpr ⟨k,mem,rfl⟩)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
