import ProtogaLattice.Proofs.History.Checkpoint.Block.Chronology
import ProtogaLattice.Proofs.History.Checkpoint.Address.FileSchedule
import ProtogaLattice.Proofs.Transcript.Duplex.Layout

/-! # Common absorbed blocks of two checked folds replayed from one primitive input -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockMatch
open CheckpointBlockExposure CheckpointPermutation OracleComp OracleSpec RoK.SelectedCheckpoint

theorem locate_stable {α : Type} (B : OracleComp PermSpec α) (x : Block) (h : List (Block × Block))
    (p q : Equiv.Perm Block) (s : Site Block α)
    (hit : (locate x (forward B) h).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) :
    (locate x (forward B) h).run (RoK.PermQuery.answer q) = .found s := by
  induction B using OracleComp.inductionOn generalizing h with
  | pure v => contradiction
  | query_bind t next ih =>
    change (if t=x then RoK.OracleComp.pure (.found ⟨h,fun y => forward (next y)⟩) else
      RoK.OracleComp.query (.inl t) (fun y => locate x (forward (next y)) ((t,y)::h))).run _ = _ at hit ⊢
    by_cases eq : t = x
    · simpa only [ite_eq_left eq,RoK.OracleComp.run_pure'] using hit
    · rw [ite_eq_right eq] at hit ⊢
      obtain ⟨_,prior⟩ := located_log p (next (p t)) x ((t,p t)::h) s hit q agree
      obtain ⟨same,_⟩ := RoK.agrees_cons.mp prior
      change (locate x (forward (next (q t))) ((t,q t)::h)).run _ = _
      rw [show q t = p t from same]
      exact ih (p t) _ hit

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes CheckpointFinalBlock CheckpointPermutation

noncomputable def added (a : Application) (seed : List UInt8) (f : File a seed) :=
  let pp := tag a seed
  let operations := beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]
  RoK.Duplex.blocks (r := Duplex.rate) (Duplex.rootOf pp) (operations.map Duplex.opOf)

attribute [local irreducible] RoK.backTrack Duplex.rootOf beforeF in
theorem block_address (a : Application) (seed : List UInt8) (f : File a seed) (p : Equiv.Perm Block)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag a seed)} h)
    (included : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p, e ∈ h) :
    RoK.backTrack {Duplex.rootOf (tag a seed)} h (finalInput a seed f p) =
      .found (Duplex.rootOf (tag a seed),(added a seed f).reverse) := by
  let pp := tag a seed
  let ops := (beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]).map (Duplex.opOf (q := Params.v1Modulus))
  have found := RoK.Duplex.backTrack_run_end (O := ⇑p) (Finset.mem_singleton_self (Duplex.rootOf pp)) ops unique included
  unfold finalInput input absorbed added
  simp only [Duplex.run_eq]
  exact found

theorem same_added (a : Application) (seed : List UInt8) (f g : File a seed) (p q : Equiv.Perm Block)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag a seed)} h)
    (left : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed f) (RqC.encodeVec f.proof.F)).trace p, e ∈ h)
    (right : ∀ e ∈ (absorbProgram (tag a seed) (beforeF a seed g) (RqC.encodeVec g.proof.F)).trace q, e ∈ h)
    (same : finalInput a seed f p = finalInput a seed g q) :
    added a seed f = added a seed g := by
  have old := block_address a seed f p h unique left
  have new := block_address a seed g q h unique right
  rw [same,new] at old
  simpa using old.symm
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure OracleComp OracleSpec
open RoK.SelectedCheckpoint CheckpointBlockChronology

noncomputable abbrev guardedRun (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed))) :=
  simulateQ (lower a seed) (guard a seed (verified a seed A))

def Clean (a : Application) (seed : List UInt8) (B : OracleComp PermSpec (Option (Submission a seed)))
    (p : Equiv.Perm Block) :=
  ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag a seed)}) [] ((forward B).trace (RoK.PermQuery.answer p))

theorem chainsUnique_before {a : Application} {seed : List UInt8}
    {B : OracleComp PermSpec (Option (Submission a seed))} {p : Equiv.Perm Block} {h : List (Block × Block)}
    (clean : Clean a seed B p) (prior : h.reverse.map forwardEntry <+: (forward B).trace (RoK.PermQuery.answer p)) :
    RoK.ChainsUnique {Duplex.rootOf (tag a seed)} h := by
  obtain ⟨tail, splitLog⟩ := prior
  unfold Clean at clean
  rw [← splitLog, RoK.traceEscapes_append] at clean
  have consistent (e) (he : e ∈ h.reverse.map forwardEntry) : e.2 = RoK.PermQuery.answer p e.1 := by
    apply RoK.OracleComp.eq_of_mem_trace (A := forward B)
    rw [← splitLog]
    exact List.mem_append_left tail he
  have unique := RoK.chainsUnique_known consistent (by simp [RoK.Agrees]) RoK.chainsUnique_nil
    (fun escaped => clean (Or.inl escaped))
  simpa only [known_forward, List.append_nil] using unique

theorem compatible_blocks (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (finalInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : finalInput a seed r.1 p = finalInput a seed t.1 q) :
    added a seed r.1 = added a seed t.1 := by
  let B := guardedRun a seed A
  let x := finalInput a seed r.1 p
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨s₁,h₁,old,_,left,_,law⟩ := accepted_history a seed p A r got ok cleanP
  have hs : s₁ = s := Result.found.inj (h₁.symm.trans site)
  subst s₁
  obtain ⟨got',ok'⟩ := (verified_row a seed q A t).mp two
  obtain ⟨s₂,h₂,_,_,right,_⟩ := accepted_history a seed q A t got' ok' cleanQ
  rw [← same] at h₂
  rw [inspect,ite_eq_right (by simp)] at h₂ site
  have hs' : s₂ = s := Result.found.inj (h₂.symm.trans (locate_stable B x [] p q s site agree))
  subst s₂
  have unique := chainsUnique_before cleanP ⟨_, (law p old).2.2.symm⟩
  exact same_added a seed r.1 t.1 p q s.before unique left right same

theorem matching_checkpoints (a : Application) (seed : List UInt8) (f g : File a seed)
    (hf : f.folds < 64) (hg : g.folds < 64) (blocks : added a seed f = added a seed g) :
    HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g :=
  CheckpointFileSchedule.recover_checkpoint a seed f g hf hg
    (RoK.Duplex.Layout.blocks_inj_same_schedule (r := Duplex.rate) (by decide)
      (Duplex.rootOf (tag a seed)) (CheckpointFileSchedule.erased_schedule a seed f g hf hg) blocks)

end ProtogaLattice.Exec.IVC.CheckpointBlockMatch
