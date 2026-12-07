import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Causal
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Fork

/-! # First exposure after a scheduled absorb -/

namespace ProtogaLattice.Exec.IVC.CheckpointAbsorbedSite
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure
  OracleSpec OracleComp RoK.SelectedCheckpoint
variable (a : Application) (seed : List UInt8)
variable (ops : File a seed → Transcript) (f : File a seed)
local notation "Q" => Params.v1Modulus
noncomputable def program := RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed)) ((ops f).map Duplex.opOf)
noncomputable def inputAt (p : Equiv.Perm Block) := ((program a seed ops f).run p).1.block

variable (tail : File a seed → Transcript)
variable (suffix : ∀ f, HistoryAdaptiveFork.checkpoint a seed f = ops f ++ tail f)

include suffix in
theorem file_prefix (p : Equiv.Perm Block) (n : ℕ) :
    (program a seed ops f).trace p <+: rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ <+: (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed)) ((HistoryAdaptiveFork.checkpoint a seed f).map Duplex.opOf)).trace p
  rw [suffix f,List.map_append,RoK.Duplex.run,CheckpointBlockCoverage.fold_trace]
  exact List.prefix_append _ _

variable (seenQuery : ∀ f (p : Equiv.Perm Block) n, (inputAt a seed ops f p,p (inputAt a seed ops f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)))

include seenQuery in
theorem returned_site (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    let B := simulateQ (lower a seed) (guard a seed A)
    let x := inputAt a seed ops r.1 p
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  intro B x
  have seen := CheckpointBlockCoverage.returned_read p a seed A r returned _ (seenQuery r.1 p 40)
  obtain ⟨s,site⟩ := first_found x (forward B) [] p (by simp) (forward_first p B x seen)
  have atSite := site
  rw [inspect,ite_eq_right (by simp)] at atSite
  obtain ⟨old,fresh,run⟩ := located x (forward B) [] p (by simp [RoK.Agrees]) (by simp) s atSite
  refine ⟨s,site,old,fresh,?_,?_⟩
  · exact (run p old).1.symm.trans ((forward_run p B).trans ((guard_value a seed p A).trans returned))
  · intro q okay
    exact ⟨(forward_run q B).symm.trans (run q okay).1,by simpa using (located_log p B x [] s atSite q okay).1⟩

open RoK HistoryCheckpointBytes
attribute [local irreducible] Duplex.rootOf in
include suffix seenQuery in
theorem returned_history (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    let B := simulateQ (lower a seed) (guard a seed A)
    let x := inputAt a seed ops r.1 p
    let pp := tag a seed
    let tr := (program a seed ops r.1).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        inputAt a seed ops r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  intro B x pp tr clean
  obtain ⟨s,site,old,fresh,original,law⟩ := returned_site a seed ops seenQuery p A r returned
  have prefixOps := suffix
  have splitLog := (law p old).2
  let suffix := (Sum.inl x,p x) :: (s.next (p x)).trace (RoK.PermQuery.answer p)
  have known : RoK.known [] (s.before.reverse.map forwardEntry) = s.before := (known_forward s.before []).trans (List.append_nil _)
  change (forward B).trace (RoK.PermQuery.answer p) = s.before.reverse.map forwardEntry ++ suffix at splitLog
  have cleanTail : ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) s.before suffix := by
    rw [splitLog,RoK.traceEscapes_append,known] at clean
    exact fun h => clean (Or.inr h)
  have seen : ∀ e ∈ tr, e ∈ RoK.known s.before suffix := by
    intro e he
    have full := CheckpointBlockCoverage.returned_read p a seed A r returned e
      ((file_prefix a seed ops r.1 tail prefixOps p 40).subset he)
    change e ∈ (runLog (answers p) B).map (fun z => (z.1,z.2)) at full
    have found : forwardEntry e ∈ (forward B).trace (RoK.PermQuery.answer p) := by
      rw [forward_trace]
      obtain ⟨entry,mem,rfl⟩ := List.mem_map.mp full
      exact List.mem_map_of_mem mem
    have recorded : e ∈ RoK.known [] ((forward B).trace (RoK.PermQuery.answer p)) :=
      RoK.mem_known.mpr (Or.inr ⟨_,found,rfl⟩)
    rwa [splitLog,RoK.known_append,known] at recorded
  have follows := RoK.Duplex.follows_run (⇑p) (Duplex.rootOf pp) ((ops r.1).map Duplex.opOf)
  have chain : BTChain {Duplex.rootOf pp} (RoK.known s.before suffix) x (tr.reverse ++ []) :=
    RoK.Duplex.btChain_follows follows seen (Finset.mem_singleton_self _)
  have before := chain_at_forward_query ((s.next (p x)).trace (RoK.PermQuery.answer p)) s.before
    (fun _ he => RoK.OracleComp.eq_of_mem_trace he) old cleanTail chain
  have earlier (e) (he : e ∈ tr) := chain_pairs before e (by simpa using he)
  refine ⟨s,site,old,fresh,earlier,original,fun q ok => ⟨?_,law q ok⟩⟩
  exact congrArg (fun out => out.1.block) (replay_trace (program a seed ops r.1) p q (fun e he => ok e (earlier e he))).1


include suffix seenQuery in
theorem accepted_history (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := inputAt a seed ops r.1 p
    let pp := tag a seed
    let tr := (program a seed ops r.1).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        inputAt a seed ops r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) :=
  returned_history a seed ops tail suffix seenQuery p (verified a seed A) r ((verified_row a seed p A r).2 ⟨returned,accepted⟩)


open CheckpointBlockMatch
noncomputable def blocksAt := RoK.Duplex.blocks (r := Duplex.rate) (Duplex.rootOf (tag a seed)) ((ops f).map Duplex.opOf)

theorem same_blocks (g : File a seed) (p q : Equiv.Perm Block)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag a seed)} h)
    (left : ∀ e ∈ (program a seed ops f).trace p, e ∈ h)
    (right : ∀ e ∈ (program a seed ops g).trace q, e ∈ h)
    (same : inputAt a seed ops f p = inputAt a seed ops g q) : blocksAt a seed ops f = blocksAt a seed ops g := by
  have address (z : File a seed) (w : Equiv.Perm Block) (included : ∀ e ∈ (program a seed ops z).trace w, e ∈ h) :
      RoK.backTrack {Duplex.rootOf (tag a seed)} h (inputAt a seed ops z w) =
        .found (Duplex.rootOf (tag a seed),(blocksAt a seed ops z).reverse) :=
    RoK.Duplex.backTrack_run_end (O := ⇑w) (Finset.mem_singleton_self (Duplex.rootOf (tag a seed))) _ unique included
  have l := address f p left
  rw [same,address g q right] at l
  simpa using l.symm

attribute [local irreducible] Duplex.rootOf in
include suffix seenQuery in
theorem returned_blocks (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) A) = some t)
    (cleanP : Clean a seed (simulateQ (lower a seed) (guard a seed A)) p) (cleanQ : Clean a seed (simulateQ (lower a seed) (guard a seed A)) q)
    (site : (inspect (inputAt a seed ops r.1 p) (forward (simulateQ (lower a seed) (guard a seed A))) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : inputAt a seed ops r.1 p = inputAt a seed ops t.1 q) :
    blocksAt a seed ops r.1 = blocksAt a seed ops t.1 := by
  let B := simulateQ (lower a seed) (guard a seed A)
  let x := inputAt a seed ops r.1 p
  obtain ⟨s₁,h₁,old,_,left,_,law⟩ := returned_history a seed ops tail suffix seenQuery p A r one cleanP
  have hs : s₁ = s := Result.found.inj (h₁.symm.trans site)
  subst s₁
  obtain ⟨s₂,h₂,_,_,right,_⟩ := returned_history a seed ops tail suffix seenQuery q A t two cleanQ
  rw [← same] at h₂
  rw [inspect,ite_eq_right (by simp)] at h₂ site
  have hs' : s₂ = s := Result.found.inj (h₂.symm.trans (locate_stable B x [] p q s site agree))
  subst s₂
  have unique := chainsUnique_before cleanP ⟨_, (law p old).2.2.symm⟩
  exact same_blocks a seed ops r.1 t.1 p q s.before unique left right same

include suffix seenQuery in
theorem compatible_blocks (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (inputAt a seed ops r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : inputAt a seed ops r.1 p = inputAt a seed ops t.1 q) :
    blocksAt a seed ops r.1 = blocksAt a seed ops t.1 :=
  returned_blocks a seed ops tail suffix seenQuery (verified a seed A) p q r t s one two cleanP cleanQ site agree same

open CheckpointFileSchedule
include suffix in
theorem matching_ops (g : File a seed) (tailLen : ∀ f g, (tail f).length = (tail g).length) (hf : f.folds < 64) (hg : g.folds < 64)
    (same : blocksAt a seed ops f = blocksAt a seed ops g) : ops f = ops g := by
  have all := file_schedule a seed f g hf hg
  rw [suffix f,suffix g] at all
  have len : (ops f).length = (ops g).length := by
    have eq := all.length_eq
    simp only [List.length_append,tailLen f g] at eq
    omega
  have paired := List.forall₂_take (ops f).length all
  rw [List.take_left,len,List.take_left] at paired
  have erased {u v : Transcript} (ok : List.Forall₂ Aligned u v) :
      (u.map (Duplex.opOf (q := Q))).map RoK.SpongeOp.erase = (v.map (Duplex.opOf (q := Q))).map RoK.SpongeOp.erase := by
    induction ok with
    | nil => rfl
    | cons he _ ih => exact congrArg₂ List.cons (erased_aligned he) ih
  have ops := RoK.Duplex.Layout.blocks_inj_same_schedule (r := Duplex.rate) (by decide) (Duplex.rootOf (tag a seed)) (erased paired) same
  apply fixed_schedule_opOf_injective (by decide : Q ≤ 2^64) _ ops
  apply paired.imp
  rintro _ _ ⟨h,done | ⟨k,k',⟨xs,ys,l,r⟩,_⟩⟩
  · exact ⟨h,Or.inl done⟩
  · exact ⟨h,Or.inr ⟨k,k',xs,ys,l,r⟩⟩


end ProtogaLattice.Exec.IVC.CheckpointAbsorbedSite
