import ProtogaLattice.Implementation.Circuits.Rows.TranscriptParts
import ProtogaLattice.Proofs.History.Checkpoint.Final.Block

/-! # Recovering the v1 file checkpoint from its canonical scheduled sponge operations -/

namespace ProtogaLattice.Exec
open Duplex

theorem canonical_absorb_payload_injective {q : ℕ} [NeZero q] (hq : q ≤ 2^64)
    (xs ys : List (Fin q)) :
    opOf (q := q) ⟨.absorb, [], bytesOfElems xs⟩ =
      opOf (q := q) ⟨.absorb, [], bytesOfElems ys⟩ → bytesOfElems xs = bytesOfElems ys := by
  simp only [opOf, Circuit.elemsOfBytes_bytesOfElems hq, RoK.SpongeOp.absorb.injEq]
  exact congrArg bytesOfElems

theorem fixed_schedule_opOf_injective {q : ℕ} [NeZero q] (hq : q ≤ 2^64)
    {l r : Transcript}
    (fixed : List.Forall₂ (fun a b : Op =>
      a.label = b.label ∧
        ((a.kind = .squeeze ∧ a = b) ∨
          (a.kind = .absorb ∧ b.kind = .absorb ∧
            ∃ xs ys : List (Fin q), a.payload = bytesOfElems xs ∧ b.payload = bytesOfElems ys))) l r)
    (same : l.map (opOf (q := q)) = r.map (opOf (q := q))) : l = r := by
  induction fixed with
  | nil => rfl
  | @cons a b l r head tail ih =>
    obtain ⟨h, t⟩ := List.cons.inj same
    refine congrArg₂ List.cons ?_ (ih t)
    obtain ⟨label, done | canonical⟩ := head
    · exact done.2
    · obtain ⟨ha, hb, xs, ys, hxs, hys⟩ := canonical
      cases a
      cases b
      simp only at ha hb label hxs hys
      subst_vars
      have payload := canonical_absorb_payload_injective hq xs ys h
      simp only [payload]
end ProtogaLattice.Exec

namespace ProtogaLattice.Exec.IVC.CheckpointFileSchedule
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes CheckpointFinalBlock Circuit
local notation "Q" => Params.v1Modulus
def Encoded (b c : List UInt8) : Prop :=
  (∃ v w : List (Fin Q), b = Duplex.bytesOfElems v ∧ c = Duplex.bytesOfElems w) ∧ b.length = c.length
def Aligned (a b : Op) : Prop :=
  a.label = b.label ∧ ((a.kind = .squeeze ∧ a=b) ∨ (a.kind = .absorb ∧ b.kind = .absorb ∧ Encoded a.payload b.payload))

theorem absorb_aligned (l : String) {b c} (ok : Encoded b c) : Aligned (absorb l b) (absorb l c) :=
  ⟨rfl,Or.inr ⟨rfl,rfl,ok⟩⟩
theorem squeeze_aligned (l : String) (k : UInt8) (n : ℕ) : Aligned (squeeze l k n) (squeeze l k n) :=
  ⟨rfl,Or.inl ⟨rfl,rfl⟩⟩
theorem append_encoded {b c d e : List UInt8} (bc : Encoded b c) (de : Encoded d e) :
    Encoded (b++d) (c++e) := by
  obtain ⟨⟨x,y,rfl,rfl⟩,h⟩ := bc
  obtain ⟨⟨u,v,rfl,rfl⟩,h'⟩ := de
  exact ⟨⟨x++u,y++v,(bytesOfElems_append ..).symm,(bytesOfElems_append ..).symm⟩,by simp [h,h']⟩
theorem round_encoded {k : ℕ} (x y : Fin k → Fq2 Q 2) : Encoded (encodeRound x) (encodeRound y) :=
  ⟨⟨_,_,encodeRound_eq x,encodeRound_eq y⟩,by simp only [length_encodeRound]⟩
theorem vec_encoded {k : ℕ} (x y : Fin k → RqC Q 64) : Encoded (RqC.encodeVec x) (RqC.encodeVec y) :=
  ⟨⟨_,_,encodeVec_eq x,encodeVec_eq y⟩,by simp only [RqC.length_encodeVec]⟩

theorem paired_rounds {k n : ℕ} (xs ys : Fin n → Fin k → Fq2 Q 2) :
    List.Forall₂ (List.Forall₂ Aligned) ((List.ofFn fun i => encodeRound (xs i)).map roundOps)
      ((List.ofFn fun i => encodeRound (ys i)).map roundOps) := by
  rw [List.map_ofFn,List.map_ofFn]
  apply List.forall₂_of_length_eq_of_get (by simp)
  intro i hi hj
  simp only [List.get_eq_getElem,List.getElem_ofFn,Function.comp_apply]
  exact .cons (absorb_aligned _ (round_encoded _ _)) (.cons (squeeze_aligned ..) .nil)

variable (a : Application) (seed : List UInt8) (f g : File a seed)
theorem proof_schedule : List.Forall₂ Aligned (blocks (ℓ₂ := 3) f.proof).flatten (blocks (ℓ₂ := 3) g.proof).flatten := by
  apply List.rel_flatten
  unfold blocks StackProof.roundBytes
  rw [List.map_append,List.map_append]
  apply List.rel_append
  · apply List.rel_append
    · exact .cons (.cons (squeeze_aligned ..) .nil) (.cons (.cons (squeeze_aligned ..) .nil) (.cons (.cons (squeeze_aligned ..) .nil) .nil))
    · exact List.rel_append (paired_rounds _ _) (paired_rounds _ _)
  · have v := absorb_aligned "sum/values" (append_encoded (round_encoded f.proof.v1 g.proof.v1) (round_encoded f.proof.v0 g.proof.v0))
    have c := absorb_aligned "sum/claims" (append_encoded (vec_encoded f.proof.Y1 g.proof.Y1) (vec_encoded f.proof.Y0 g.proof.Y0))
    exact .cons (.cons v (.cons (squeeze_aligned ..) .nil)) (.cons (.cons c (.cons (squeeze_aligned ..) .nil))
      (.cons (.cons (squeeze_aligned ..) .nil) (.cons (.cons (absorb_aligned _ (vec_encoded _ _)) (.cons (squeeze_aligned ..) .nil))
        (.cons (.cons (squeeze_aligned ..) .nil) .nil))))

theorem statement_schedule (hf : f.folds < 64) (hg : g.folds < 64) :
    List.Forall₂ Aligned
      (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f))
      (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed g)) := by
  let X := a.lane seed
  have pp : Encoded (fileStatement a seed f).pp (fileStatement a seed g).pp := ⟨⟨_,_,rfl,rfl⟩,rfl⟩
  have index (i : ℕ) (h : i < 64) : wordBytes 8 i = Duplex.bytesOfElems [⟨i,h.trans (by decide : 64 < Q)⟩] := by
    simp [Duplex.bytesOfElems]
  have ix : Encoded (wordBytes 8 f.folds) (wordBytes 8 g.folds) := ⟨⟨_,_,index _ hf,index _ hg⟩,by simp only [length_wordBytes]⟩
  have dig : Encoded (X.xof.digest f.running) (X.xof.digest g.running) := by
    refine ⟨⟨_,_,rfl,rfl⟩,?_⟩
    change (Duplex.bytesOfElems (Duplex.hash (q := Q) _ _ _ 4)).length = (Duplex.bytesOfElems (Duplex.hash (q := Q) _ _ _ 4)).length
    simp only [length_bytesOfElems,length_hash]
  have st : Encoded (encodeFn (fun u : Fin Q => wordBytes 8 u.val) _ f.fresh.2)
      (encodeFn (fun u : Fin Q => wordBytes 8 u.val) _ g.fresh.2) := by
    refine ⟨⟨_,_,encodeFn_wordBytes ..,encodeFn_wordBytes ..⟩,?_⟩
    simp only [encodeFn_wordBytes,length_bytesOfElems,List.length_ofFn]
  unfold laneStatementTranscript laneStatementAbsorbs
  split
  · exact .cons (absorb_aligned _ pp) (.cons (absorb_aligned _ ix) (.cons (absorb_aligned _ dig)
      (.cons (absorb_aligned _ (vec_encoded f.fresh.1 g.fresh.1)) .nil)))
  · exact .cons (absorb_aligned _ pp) (.cons (absorb_aligned _ ix) (.cons (absorb_aligned _ dig)
      (.cons (absorb_aligned _ (vec_encoded f.fresh.1 g.fresh.1)) (.cons (absorb_aligned _ st) .nil))))

theorem file_schedule (hf : f.folds < 64) (hg : g.folds < 64) :
    List.Forall₂ Aligned (HistoryAdaptiveFork.checkpoint a seed f) (HistoryAdaptiveFork.checkpoint a seed g) := by
  rw [HistoryAdaptiveFork.checkpoint,CheckpointObserved.final_ops,HistoryAdaptiveFork.checkpoint,CheckpointObserved.final_ops]
  exact List.rel_append (statement_schedule a seed f g hf hg) (proof_schedule a seed f g)

theorem same_checkpoint (hf : f.folds < 64) (hg : g.folds < 64) :
    (HistoryAdaptiveFork.checkpoint a seed f).map (Duplex.opOf (q := Q)) =
    (HistoryAdaptiveFork.checkpoint a seed g).map (Duplex.opOf (q := Q)) →
    HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g := by
  apply fixed_schedule_opOf_injective (by decide : Q ≤ 2^64)
  apply (file_schedule a seed f g hf hg).imp
  rintro _ _ ⟨h,done | ⟨k,k',⟨xs,ys,l,r⟩,_⟩⟩
  · exact ⟨h,Or.inl done⟩
  · exact ⟨h,Or.inr ⟨k,k',xs,ys,l,r⟩⟩

theorem erased_aligned {u v : Op} (ok : Aligned u v) :
    (Duplex.opOf (q := Q) u).erase = (Duplex.opOf (q := Q) v).erase := by
  obtain ⟨_,same | ⟨hu,hv,⟨xs,ys,hxs,hys⟩,len⟩⟩ := ok
  · rw [same.2]
  · rw [hxs,hys,length_bytesOfElems,length_bytesOfElems] at len
    have eq : xs.length = ys.length := by omega
    cases u
    cases v
    simp only at hu hv hxs hys
    subst_vars
    simp [Duplex.opOf,elemsOfBytes_bytesOfElems (by decide : Q ≤ 2^64),RoK.SpongeOp.erase,List.map_const',eq]

noncomputable def absorbTranscript := beforeF a seed f ++ [absorb "fold/F" (RqC.encodeVec f.proof.F)]

theorem suffix_ops : HistoryAdaptiveFork.checkpoint a seed f = absorbTranscript a seed f ++
    [squeeze "fold/alpha" kindC 1,LaneFinalFork.request] := by
  change alphaAddress a seed f ++ [LaneFinalFork.request] = _
  rw [address]
  simp [absorbTranscript,List.append_assoc]

theorem erased_schedule (hf : f.folds < 64) (hg : g.folds < 64) :
    ((absorbTranscript a seed f).map (Duplex.opOf (q := Q))).map RoK.SpongeOp.erase =
      ((absorbTranscript a seed g).map (Duplex.opOf (q := Q))).map RoK.SpongeOp.erase := by
  have both := file_schedule a seed f g hf hg
  let shape (u : Op) := (Duplex.opOf (q := Q) u).erase
  have all {l r : Transcript} (ok : List.Forall₂ Aligned l r) : l.map shape = r.map shape := by
    induction ok with
    | nil => rfl
    | cons he _ ih => exact congrArg₂ List.cons (erased_aligned he) ih
  have same := all both
  rw [suffix_ops,suffix_ops,List.map_append,List.map_append] at same
  simpa only [List.map_map,Function.comp_def,shape] using List.append_cancel_right same

theorem recover_checkpoint (hf : f.folds < 64) (hg : g.folds < 64)
    (same : (absorbTranscript a seed f).map (Duplex.opOf (q := Q)) =
      (absorbTranscript a seed g).map (Duplex.opOf (q := Q))) :
    HistoryAdaptiveFork.checkpoint a seed f = HistoryAdaptiveFork.checkpoint a seed g := by
  apply same_checkpoint a seed f g hf hg
  rw [suffix_ops,suffix_ops,List.map_append,List.map_append,same]

attribute [local instance] Circuit.fact_nonSquare_v1 in
open HistoryCheckpointBytes in
theorem accepted_index {X : LaneHash Q 2 64 17 6 19 4 3 1} {w : HistoryCheckpointGame.W a seed}
    (accepted : checkedUnder a seed X f w) : f.folds < 64 := by
  obtain ⟨out,verify,_⟩ := accepted
  exact ((laneFsVerify_eq_some_iff_holds _ _ _ _ _ _ _ _ out).mp verify).1

end ProtogaLattice.Exec.IVC.CheckpointFileSchedule
