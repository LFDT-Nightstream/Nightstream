import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnLoss

/-! # Stability of a query history exposed before a later first visit -/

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

theorem prior_visit {α : Type} (B : OracleComp PermSpec α) (x y : Block) (h : List (Block × Block))
    (p q : World) (s : Site Block α)
    (found : (locate x (forward B) h).run (answer p) = .found s)
    (agree : RoK.Agrees q s.before) (new : y ∉ h.map Prod.fst) (past : y ∈ s.before.map Prod.fst) :
    (locate y (forward B) h).run (answer p) = (locate y (forward B) h).run (answer q) := by
  induction B using OracleComp.inductionOn generalizing h with
  | pure v => contradiction
  | query_bind t next ih =>
    change (if t=x then RoK.OracleComp.pure (.found ⟨h,fun z => forward (next z)⟩) else
      RoK.OracleComp.query (.inl t) (fun z => locate x (forward (next z)) ((t,z)::h))).run _ = _ at found
    by_cases last : t=x
    · simp only [ite_eq_left last,RoK.OracleComp.run_pure',Result.found.injEq] at found
      subst s
      exact (new past).elim
    rw [ite_eq_right last] at found
    change (if t=y then RoK.OracleComp.pure (.found ⟨h,fun z => forward (next z)⟩) else
      RoK.OracleComp.query (.inl t) (fun z => locate y (forward (next z)) ((t,z)::h))).run _ =
      (if t=y then RoK.OracleComp.pure (.found ⟨h,fun z => forward (next z)⟩) else
      RoK.OracleComp.query (.inl t) (fun z => locate y (forward (next z)) ((t,z)::h))).run _
    by_cases early : t=y
    · simp only [ite_eq_left early,RoK.OracleComp.run_pure']
    obtain ⟨_,prior⟩ := located_log p (next (p t)) x ((t,p t)::h) s found q agree
    have same : q t = p t := (RoK.agrees_cons.mp prior).1
    rw [ite_eq_right early]
    change (locate y (forward (next (p t))) ((t,p t)::h)).run _ =
      (locate y (forward (next (q t))) ((t,q t)::h)).run _
    rw [same]
    exact ih (p t) _ found (by simp [new,Ne.symm early])

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

theorem key_stable (x y : Block) (s : Site Block (Option (Submission a seed))) (p q : World)
    (first : FirstVisit a seed A x p s) (agree : RoK.Agrees q s.before)
    (past : y ∈ s.before.map Prod.fst) :
    visitKey a seed A p y = visitKey a seed A q y := by
  unfold FirstVisit at first
  rw [inspect,ite_eq_right (by simp)] at first
  have eq := prior_visit _ x y [] p q s first agree (by simp) past
  simp only [visitKey,inspect,ite_eq_right (by simp : y ∉ ([] : List (Block × Block)).map Prod.fst),eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
