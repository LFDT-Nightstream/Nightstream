import ProtogaLattice.Proofs.History.Checkpoint.Honest.FinalInput

/-! # Expected final retry count within one saved history -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  CheckpointPermutation CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockLeaf RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World checkedProgram escape report selected)
open _root_.OracleComp _root_.OracleSpec
open RoK.PermQuery (answer)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
local notation "M" => forward (checkedProgram a seed A)
local notation "row" => finalRow a seed ps
local notation "target" => finalTarget a seed ps
local notation "keyOf" => finalKey a seed ps
open CheckpointBlockChosen (siteStats record_value test)
open CheckpointBlockWork (MixedBound)
attribute [local irreducible] producer result finalRow Finset.expect siteStats

local notation "ready" => fun p => result A (environment a seed p) = some (row p) ∧ ¬escape a seed A p
local notation "choice" => Site Block (Option (Submission a seed))

theorem chosen_value (B : CheckpointBlockChosen.Producer a seed) (p : World) (n : ℕ) :
    CheckpointBlockChosen.selected a seed B p n =
      match result B (environment a seed p) with
      | none => (0,0)
      | some r => if escape a seed B p then (1,0) else
        match (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed B)) []).run (answer p) with
        | .found s => siteStats a seed (finalInput a seed r.1 p) s p n | _ => (1,0) := by
  rw [← forward_result]
  unfold CheckpointBlockChosen.selected
  dsimp only
  rw [record_value]
  rfl

theorem stopped_cost (p : World) (n : ℕ) (off : ¬(ready) p) : (CheckpointBlockChosen.selected a seed A p n).2 = 0 := by
  rw [chosen_value]
  cases ok : result A (environment a seed p) with
  | none => rfl
  | some r =>
    have dirty : escape a seed A p := by
      by_contra clean
      exact off ⟨ok.trans (congrArg some (successful_row a seed ps p r ok)),clean⟩
    dsimp only
    rw [ite_eq_left dirty]

theorem cost_at (p : World) (n : ℕ) (onSite : (ready) p) (x : Block) (s : choice)
    (eq : target p = x) (site : (inspect x M []).run (answer p) = .found s) :
    (CheckpointBlockChosen.selected a seed A p n).2 = (siteStats a seed x s p n).2 := by
  have clean := onSite.2
  unfold finalTarget at eq
  rw [chosen_value,onSite.1]
  dsimp only
  rw [ite_eq_right clean,eq,site]

theorem key_agreement (p : World) (s : choice)
    (site : (inspect (target p) M []).run (answer p) = .found s)
    (fixed : ∀ q : World, RoK.Agrees q s.before → target q = target p) (q : World) :
    keyOf q = keyOf p ↔ RoK.Agrees q s.before := by
  constructor
  · intro same
    have h := final_agrees a seed ps q
    rw [same] at h
    simpa only [finalKey,visitKey,site] using h
  · intro agree
    have other : (inspect (target p) M []).run (answer q) = .found s := by
      rw [inspect,ite_eq_right (by simp)] at site ⊢
      exact locate_stable _ _ [] p q s site agree
    simp only [finalKey,visitKey,fixed q agree,site,other]

theorem report_at (p : World) (s : choice) (x : Block) (good : (ready) p)
    (eq : target p = x)
    (out : evalWithAnswerFn (answers p) (checkedProgram a seed A) =
      (s.next (p x)).run (answer p))
    (trace : (M).trace (answer p) =
      s.before.reverse.map forwardEntry ++ (.inl x,p x) :: (s.next (p x)).trace (answer p)) :
    (report a seed x s.next s.before p).isSome = true := by
  have clean := good.2
  unfold escape at clean
  rw [trace,RoK.traceEscapes_append,known_forward,List.append_nil] at clean
  unfold finalTarget at eq
  refine Option.isSome_iff_exists.mpr ⟨row p,(CheckpointBlockChosen.report_iff ..).mpr ⟨?_,eq,?_⟩⟩
  · rw [← out,checkedProgram,guard_value,← original_result]
    exact good.1
  · exact fun bad => clean (Or.inr bad)

end ProtogaLattice.Exec.IVC.HistoryHonest
