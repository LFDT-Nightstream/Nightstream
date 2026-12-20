import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CoinPrefix

/-! # The consumed inner coins of a successful replay are recoverable from its log -/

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

def probePrice : Prices := ⟨0,0,0,1⟩

theorem probe_count {S α : Type} [DecidableEq S] {M w : ℕ} (codec : Fin M ≃ S) (k : ℕ)
    (P : Plan S α) (h : Hist S) (fuel : ℕ) (t : Tape w k fuel) (p : Equiv.Perm S)
    (out : α × Hist S) (hit : (P.execute codec k probePrice h fuel t).1 = some out)
    (ag : RoK.Agrees p out.2) : (P.execute codec k probePrice h fuel t).2 = P.retries p := by
  induction P generalizing h fuel out with
  | pure => rfl
  | retry next ih =>
    rw [Plan.execute,Plan.retries]
    exact (Nat.add_comm 1 _).trans (congrArg Nat.succ (ih () _ _ _ _ hit ag))
  | ask x next ih =>
    rw [Plan.execute.eq_def] at hit ⊢
    dsimp only at hit ⊢
    cases he : lookup x h with
    | some y =>
      rw [he] at hit
      obtain ⟨v,ok,rfl⟩ := Option.map_eq_some_iff.mp hit
      obtain ⟨eq,tail⟩ := RoK.agrees_cons.mp ag
      rw [Plan.retries,show p x = y from eq]
      exact (Nat.zero_add _).trans (ih y h fuel t v ok tail)
    | none =>
      rw [he] at hit
      cases fuel with
      | zero => contradiction
      | succ n =>
        obtain ⟨b,rest⟩ := t
        dsimp only at hit ⊢
        cases hs : sample codec h k b with
        | none => rw [hs] at hit; contradiction
        | some y =>
          rw [hs] at hit
          obtain ⟨v,ok,rfl⟩ := Option.map_eq_some_iff.mp hit
          obtain ⟨eq,tail⟩ := RoK.agrees_cons.mp ag
          rw [Plan.retries,show p x = y.val from eq]
          exact (Nat.zero_add _).trans (ih y.val _ n rest v ok tail)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
