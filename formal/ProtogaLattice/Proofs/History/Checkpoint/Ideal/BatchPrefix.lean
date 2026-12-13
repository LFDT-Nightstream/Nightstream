import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StageCount
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.VerifierBudget

/-! # A first visit before the batch returns, or a common batch result -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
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
open RoK.PermQuery (answer)
variable {α β : Type}

def batchKeys (p : World) : OracleComp PermSpec α → List (Block × Block) → List VisitKey
  | .pure _,_ => []
  | .liftBind x k,h => (x,h) :: batchKeys p (k (p x)) ((x,p x)::h)

theorem batch_length (p : World) (P : OracleComp PermSpec α) (h : List (Block × Block)) :
    (batchKeys p P h).length = ((forward P).trace (answer p)).length := by
  induction P using OracleComp.inductionOn generalizing h with
  | pure => rfl
  | query_bind x k ih =>
    change (_ :: batchKeys p (k (p x)) ((x,p x)::h)).length =
      ((.inl x,p x) :: ((forward (k (p x))).trace (answer p))).length
    exact congrArg Nat.succ (ih (p x) _)

theorem batch_prefix (P : OracleComp PermSpec α) (K : α → OracleComp PermSpec β)
    (x : Block) (h : List (Block × Block)) (p q : World) (s : Site Block β)
    (found : (locate x (forward (P >>= K)) h).run (answer q) = .found s)
    (agree : RoK.Agrees p s.before) :
    (x,s.before) ∈ batchKeys p P h ∨
      evalWithAnswerFn (CheckpointPermutation.answers p) P =
      evalWithAnswerFn (CheckpointPermutation.answers q) P := by
  induction P using OracleComp.inductionOn generalizing h with
  | pure => exact .inr rfl
  | query_bind y next ih =>
    rw [bind_assoc] at found
    change (if y=x then RoK.OracleComp.pure (.found ⟨h,fun z => forward (next z >>= K)⟩) else
      RoK.OracleComp.query (.inl y) (fun z => locate x (forward (next z >>= K)) ((y,z)::h))).run _ = _ at found
    change (x,s.before) ∈ (y,h) :: batchKeys p (next (p y)) ((y,p y)::h) ∨
      evalWithAnswerFn (CheckpointPermutation.answers p) (next (p y)) =
      evalWithAnswerFn (CheckpointPermutation.answers q) (next (q y))
    by_cases same : y=x
    · simp only [same,ite_true,RoK.OracleComp.run_pure',Result.found.injEq] at found
      subst s
      exact .inl (List.mem_cons.mpr (.inl (by simp [same])))
    rw [ite_eq_right same] at found
    have prior := (located_log q (next (q y) >>= K) x ((y,q y)::h) s found p agree).2
    have eq : p y = q y := (RoK.agrees_cons.mp prior).1
    rw [eq]
    exact (ih (q y) _ found).imp_left (List.mem_cons_of_mem _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
