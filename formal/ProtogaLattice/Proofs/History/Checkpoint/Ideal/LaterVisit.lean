import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialPrefix

/-! # A prediction is fixed across clean files at the same later visit -/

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

open CheckpointInitialBlock (rawInput absorbedOps)
open CheckpointAbsorbedSite (inputAt)
open CheckpointFileSchedule (accepted_index)
open HistoryAddressPrefixes

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  {ops tail : File a seed → Exec.Transcript} (site : LaterSite a seed ops tail)
include site

theorem same_initial (f g : File a seed) (hf : f.folds < 64) (hg : g.folds < 64)
    (same : ops f = ops g) : absorbedOps a seed f = absorbedOps a seed g := by
  obtain ⟨u,one⟩ := initial_prefix a seed site f
  obtain ⟨v,two⟩ := initial_prefix a seed site g
  have len : (absorbedOps a seed f).length = (absorbedOps a seed g).length :=
    (CheckpointFileSchedule.statement_schedule a seed f g hf hg).length_eq
  have h := congrArg (List.take (absorbedOps a seed f).length) (one.symm.trans (same.trans two))
  rw [List.take_left,len,List.take_left] at h
  exact h

theorem same_initial_visit (x : Block) (cp : Site Block (Option (Submission a seed)))
    (p q : World) (r t : Submission a seed) (s u : Statement seed)
    (left : Visit a seed A s ops x cp p r) (right : Visit a seed A u ops x cp q t)
    (agree : RoK.Agrees q cp.before) :
    visitKey a seed A p (rawInput a seed r.1 p) = visitKey a seed A q (rawInput a seed t.1 q) := by
  have first := left.first
  rw [← left.input] at first
  have one := (original_result a seed A p).symm.trans left.original
  have two := (original_result a seed A q).symm.trans right.original
  have blocks := CheckpointAbsorbedSite.returned_blocks a seed ops tail site.1 site.2.2.2
    (verified a seed A) p q r t cp one two left.clean right.clean first agree (left.input.trans right.input.symm)
  have hf := accepted_index a seed r.1 ((verified_row a seed p A r).mp one).2
  have hg := accepted_index a seed t.1 ((verified_row a seed q A t).mp two).2
  have same := CheckpointAbsorbedSite.matching_ops a seed ops r.1 tail site.1 t.1 site.2.1 hf hg blocks
  have start := same_initial a seed site r.1 t.1 hf hg same
  obtain ⟨cp',seen,_,_,logged,_⟩ := CheckpointAbsorbedSite.returned_history a seed ops tail site.1
    site.2.2.2 p (verified a seed A) r one left.clean
  have eq : cp' = cp := Result.found.inj (seen.symm.trans first)
  subst cp'
  have past := List.mem_map_of_mem (f := Prod.fst) (logged _ (initial_exposed a seed site r.1 p))
  obtain ⟨rest,facts⟩ := initial_prefix a seed site r.1
  unfold CheckpointAbsorbedSite.program at logged
  rw [facts,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace] at logged
  have stable := (replay_trace (CheckpointInitialBlock.program a seed r.1) p q
    (fun e he => agree e (logged _ (List.mem_append_left _ he)))).1
  have common : rawInput a seed r.1 p = rawInput a seed t.1 q := by
    change ((CheckpointInitialBlock.program a seed r.1).run p).1.block = _
    rw [←stable]
    simp only [CheckpointInitialBlock.rawInput,CheckpointInitialBlock.program,inputAt,
      CheckpointAbsorbedSite.program,start]
  rw [← common]
  exact key_stable a seed A x _ cp p q left.first agree past

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
