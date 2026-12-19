import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrivateSearch

/-! # The initial replay prefix is determined by the ordered forward log -/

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
open CheckpointPairOracle (lower of_lowered)
open RoK.PermQuery (answer)
open CheckpointInitialBlock (rawInput absorbedOps)

theorem same_forward {α : Type} (B : _root_.OracleComp PermSpec α) (p q : World)
    (agree : RoK.Agrees q ((CheckpointPairOracle.lower (forward B)).trace p)) :
    (forward B).trace (answer p) = (forward B).trace (answer q) := by
  induction B using OracleComp.inductionOn with
  | pure => rfl
  | query_bind t next ih =>
    change RoK.Agrees q ((t,p t)::(CheckpointPairOracle.lower (forward (next (p t)))).trace p) at agree
    obtain ⟨h,tail⟩ := RoK.agrees_cons.mp agree
    change (Sum.inl t,p t)::(forward (next (p t))).trace (answer p) =
      (Sum.inl t,q t)::(forward (next (q t))).trace (answer q)
    rw [show q t = p t from h,ih _ tail]

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "P" => forward (checkedProgram a seed A)
local notation "Obs" => observe a seed A slack m

theorem checked_log (i j : Sample slack m) (same : Obs i = Obs j) :
    (P).trace (answer i.1) = (P).trace (answer j.1) := by
  have log := congrArg (fun v : View a seed slack m => v.2.2) same
  apply same_forward
  intro e he
  have mem : e ∈ (Obs i).2.2 := by
    change e ∈ (CheckpointPairProgram.run a seed A slack m i.2).trace i.1
    rw [CheckpointPairProgram.run,RoK.OracleComp.trace_bind]
    exact List.mem_append_left _ he
  rw [log] at mem
  exact (RoK.OracleComp.eq_of_mem_trace (A := CheckpointPairProgram.run a seed A slack m j.2)
    (O := j.1) mem).symm

theorem key_from_log (p q : World) (r : Submission a seed)
    (same : (P).trace (answer p) = (P).trace (answer q))
    (ok : result A (environment a seed p) = some r) (clean : ¬ escape a seed A p) :
    visitKey a seed A p (rawInput a seed r.1 p) = visitKey a seed A q (rawInput a seed r.1 q) := by
  have out := (original_result a seed A p).symm.trans ok
  obtain ⟨s,site,old,_,_,_,stable⟩ := CheckpointAbsorbedSite.returned_history a seed
    (absorbedOps a seed) (CheckpointInitialBlock.tail a seed) (CheckpointInitialBlock.file_ops a seed)
    (CheckpointInitialBlock.query a seed) p (verified a seed A) r out clean
  let x := rawInput a seed r.1 p
  change (inspect x P []).run (answer p) = .found s at site
  have agree : RoK.Agrees q s.before := by
    intro e he
    have mem : forwardEntry e ∈ (P).trace (answer p) := by
      erw [(stable p old).2.2]
      exact List.mem_append_left _ (List.mem_map.mpr ⟨e,List.mem_reverse.mpr he,rfl⟩)
    rw [same] at mem
    exact (RoK.OracleComp.eq_of_mem_trace mem).symm
  have addr : rawInput a seed r.1 q = x := (stable q agree).1
  have other : (inspect x P []).run (answer q) = .found s := by
    rw [inspect,ite_eq_right (by simp)] at site ⊢
    exact locate_stable _ x [] p q s site agree
  rw [addr]
  change visitKey a seed A p x = _
  simp only [visitKey,site,other]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
