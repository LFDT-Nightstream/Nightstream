import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedWorld
import ProtogaLattice.Proofs.IVC.Verifier.Clear.VerifierDepth

/-! # Bounded replay starting at a clear claim chosen by the original oracle program -/

namespace ProtogaLattice.Exec.IVC.CheckpointClearHistory
open AdaptiveFoldGame CheckpointReachedPair CheckpointBlockWork CheckpointBlockChosen
  CheckpointPermutation CheckpointHistoryReplay AdaptiveChildStage HistoryChainSoundness
  InitialHistoryRecord Protocols.IVC LaneCost OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput)
local notation "seed" => List.ofFn setup.seed
abbrev Producer := OracleComp Mixed (Claim setup.lane.types setup.lane.types.RunningWitness)

noncomputable def start (A : Producer setup) : Stage setup :=
  (fun claim => (InitialHistoryRecord.record ⟨setup,claim⟩).2) <$> A

noncomputable def original (A : Producer setup) (p : World) :=
  evalWithAnswerFn (mixedAnswers (Duplex.oracle ⟨p⟩ (tag setup.app seed)) p) A

theorem start_value (A : Producer setup) (p : World) :
    stateAt setup (start setup A) p = InitialHistoryRecord.record ⟨setup,original setup A p⟩ := by
  unfold stateAt
  apply congrArg (Sigma.mk setup)
  rw [(mixed setup.app seed p _).1]
  exact evalWithAnswerFn_map (β := State setup) _ (fun claim => (InitialHistoryRecord.record ⟨setup,claim⟩).2) A

theorem start_budget (A : Producer setup) (S : ℕ) (bound : MixedBound A S) : MixedBound (start setup A) S :=
  (CheckpointVerifierBudget.mapBudget _ _ _).2 bound

attribute [local irreducible] CheckpointLimitedPath.next

theorem same_claim (schedule : ℕ → Limits) (d : ℕ) (stage : Stage setup) (S : ℕ) (bits : Tapes schedule d)
    (bound : MixedBound stage S) (p : World) :
    (stateAt setup (CheckpointLimitedHistory.finish setup schedule d stage S bits) p).2.1 = (stateAt setup stage p).2.1 := by
  induction d generalizing stage S with
  | zero => rfl
  | succ d ih =>
    obtain ⟨b,r⟩ := bits
    simp only [CheckpointLimitedHistory.finish]
    refine (ih _ _ r (CheckpointLimitedPath.next_budget setup stage S _ _ b bound)).trans ?_
    have h := CheckpointLimitedPath.next_value setup stage S _ _ b bound p
    have rows := eq_of_heq (Sigma.mk.inj h).2
    have claim := congrArg (fun x : State setup => x.1) rows
    exact claim

attribute [local irreducible] CheckpointLimitedHistory.finish in
theorem deployed (schedule : ℕ → Limits) (A : Producer setup) (S : ℕ) (bits : Tapes schedule 64)
    (bound : MixedBound A S) (accepted : clearAccepts setup.app seed (original setup A CheckpointDeployedWorld.world))
    (opens : ¬CheckpointLimitedHistory.occurs setup schedule (missed setup) 64 (start setup A) S bits CheckpointDeployedWorld.world) :
    let claim := original setup A CheckpointDeployedWorld.world
    let final := stateAt setup (CheckpointLimitedHistory.finish setup schedule 64 (start setup A) S bits) CheckpointDeployedWorld.world
    ∃ result, final.2.2 = .done result ∧ Reached setup.app seed claim (.done result) ∧
      result.Valid setup.lane.scheme (setup.app.relation seed) claim := by
  have cap := ClearVerifierDepth.accepted_steps setup.app seed _ accepted
  have budget := start_budget setup A S bound
  have inv := HistoryChainSoundness.initial ⟨setup,original setup A CheckpointDeployedWorld.world⟩ cap accepted
  rw [←start_value] at inv
  obtain ⟨result,done,reached,valid⟩ := CheckpointDeployedWorld.terminal setup schedule 64 _ S bits budget inv opens
  have eq := same_claim setup schedule 64 _ S bits budget CheckpointDeployedWorld.world
  have startEq := congrArg Prod.fst (eq_of_heq (Sigma.mk.inj (start_value setup A CheckpointDeployedWorld.world)).2)
  have eq := eq.trans startEq
  change _ = original setup A CheckpointDeployedWorld.world at eq
  exact ⟨result,done,eq ▸ reached,eq ▸ valid⟩

end ProtogaLattice.Exec.IVC.CheckpointClearHistory
