import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededSubmission
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerWork

/-! # Replaying the producer on the selected application and locating the first changed answer -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Responsive
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096
open CheckpointChosenApplication (Raw replay_value replay_bound args same_submission)
open CheckpointPermutation (Block lift_value)
open Kind14Arguments (Arguments)
open _root_.OracleComp _root_.OracleSpec
local notation "fixed" => CheckpointDeployedWorld.world

variable (D : Raw) (v : Arguments) (key : KeyInput)

theorem projected (P : World) :
    input key (CheckpointChosenApplication.replay D v) P = CheckpointChosenApplication.project v (D.run P) := by
  rw [input,CheckpointChosenApplication.replay,evalWithAnswerFn_map,evalWithAnswerFn_simulateQ]
  change CheckpointChosenApplication.project v (evalWithAnswerFn (CheckpointPermutation.answers P) (CheckpointPermutation.lift D)) = _
  rw [lift_value]

def Stable := ∀ P : World, CheckpointChosenApplication.project v (D.run P) = CheckpointChosenApplication.project v (D.run fixed)

theorem stationary (stable : Stable D v) : ConstantInput key (CheckpointChosenApplication.replay D v) := by
  intro P
  rw [projected,projected,stable P]

def Fork :=
  ∃ (P : World) (pre : List (Block × Block)) (x : Block) (left right : List (Block × Block)),
    CheckpointChosenApplication.project v (D.run P) ≠ CheckpointChosenApplication.project v (D.run fixed) ∧
    D.trace fixed = pre ++ (x,fixed x) :: left ∧ D.trace P = pre ++ (x,P x) :: right ∧
    fixed x ≠ P x ∧ x ∉ pre.map Prod.fst ∧ fixed x ∉ pre.map Prod.snd ∧ P x ∉ pre.map Prod.snd

theorem fork_iff : Fork D v ↔ ¬Stable D v := by
  constructor
  · rintro ⟨P,_,_,_,_,changed,_⟩ stable
    exact changed (stable P)
  · intro active
    obtain ⟨P,changed⟩ := not_forall.mp active
    have ne : D.run fixed ≠ D.run P := fun h => changed (congrArg (CheckpointChosenApplication.project v) h.symm)
    obtain ⟨pre,x,l,r,one,two,diff,fresh,first,second⟩ := RoK.OracleComp.first_difference ne
    exact ⟨P,pre,x,l,r,changed,one,two,diff,fresh,first (fixed).injective,second P.injective⟩

theorem reported_fork (c : Profile) (t : Tapes c.width)
    (h : Reports key c (CheckpointChosenApplication.replay D v) t fixed) : Fork D v :=
  (fork_iff D v).mpr fun stable => constant_silent key c (CheckpointChosenApplication.replay D v) t fixed (stationary D v key stable) h

variable (z : Seed) (s : Kind14History.Submission)

theorem selected_false (read : Kind14Arguments.encoding.decode (D.run fixed) = some v)
    (checked : v.check = some s) :
    Kind14Work.falseFile (List.ofFn z) (D.run fixed) ↔
      FalseSubmission (s.key z) (input (s.key z) (CheckpointChosenApplication.replay D v) fixed) := by
  have same : input (s.key z) (CheckpointChosenApplication.replay D v) fixed = args v := replay_value _ D v read
  have sub := same_submission v s checked
  have decoded := (Kind14Arguments.decode_iff _ _).mpr
    ⟨v,(Kind14Arguments.encoding.canonical _ v).mp read,checked⟩
  rw [same,FalseSubmission]
  change _ ↔ Kind14Verifier.verifyV1 (s.key z) (args v).steps (args v).start (args v).finish
    (args v).file = some () ∧ ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app (args v)) z
  rw [sub,show (args v).steps = s.steps from congrArg Kind14History.Submission.steps sub,
    show (args v).start = s.start from congrArg Kind14History.Submission.start sub,
    show (args v).finish = s.finish from congrArg Kind14History.Submission.finish sub,
    show (args v).file = s.file from congrArg Kind14History.Submission.file sub]
  constructor
  · rintro ⟨k,w,salt,hit,ok,bad⟩
    cases List.ofFn_injective salt
    cases Option.some.inj (hit.symm.trans decoded)
    exact ⟨ok,bad⟩
  · rintro ⟨ok,bad⟩
    exact ⟨z,s,rfl,decoded,ok,bad⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Responsive
