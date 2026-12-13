import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConstantFile

/-! # Failure without collision reports on accepted constant files of positive length -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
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
open CheckpointReachedPair CheckpointVerifierBudget AdaptiveChildStage LaneCost
open CheckpointFullOutput
open CheckpointPairFuel (limit)

theorem start_done {T : Protocols.IVC.Types} (scheme : Scheme T)
    (x : Claim T T.RunningWitness) (e : Extraction T)
    (done : Pending.start scheme (fun _ _ w => w) x = .done e) : e = .history [] := by
  unfold Pending.start at done
  split at done
  · exact (Pending.done.inj done).symm
  split at done
  · contradiction
  exact (Pending.done.inj done).symm

variable (key : KeyInput) (c : Profile) (B : Submit) (t : Tapes c.width) (p : World)
local notation "first" => root key B
local notation "fixed" => CheckpointDeployedWorld.world

attribute [local irreducible] drive emitted
variable (same : ConstantInput key B)
include same

theorem constant_done (e : Extraction key.lane.types)
    (done : lastState key c B t p = .done e) : e = .history [] := by
  have h := stationary_drive key c B t same 64 p
  rw [root,CheckpointClearHistory.start_value] at h
  let x := CheckpointClearHistory.original key (CheckpointClearFileProducer.producer key B) p
  refine start_done key.lane.scheme x e ?_
  exact (congrArg Prod.snd (eq_of_heq (Sigma.mk.inj h).2)).symm.trans done

theorem constant_silent : ¬ Reports key c B t p := by
  rintro (⟨i,hit⟩ | ⟨x,y,done,_⟩ | ⟨b,done,_⟩)
  · unfold Collision at hit
    rw [stationary_empty key c _ i (stationary_stages key c B t same i) p (t i)] at hit
    exact Delivery.no_digest _ hit
  · cases constant_done key c B t p same (.collision x y) done
  · cases constant_done key c B t p same (.broken b) done

variable (ok : Accepted key B fixed) (pos : 0 < (input key B fixed).steps.toNat)
include ok pos

theorem constant_failure : Failed key c B t p := by
  constructor
  · unfold Accepted
    rw [same p]
    exact ok
  · rintro ⟨ws,z,done,_,len,_⟩
    have empty := Extraction.history.inj (constant_done key c B t p same (.history ws) done)
    rw [same p,empty] at len
    exact (Nat.ne_of_lt pos) len

theorem constant_loss : Lost key c (first) t fixed :=
  ((file_failure key c B t fixed (constant_failure key c B t fixed same ok pos)).resolve_left
    (no_disagree key c (first) t)).resolve_left (constant_silent key c B t fixed same)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private
