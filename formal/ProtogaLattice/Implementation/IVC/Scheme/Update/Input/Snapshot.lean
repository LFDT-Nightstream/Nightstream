import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Encoding
import ProtogaLattice.Implementation.IVC.Verifier.Clear.ProofBytes
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Preparation
import ProtogaLattice.Implementation.Folding.Lane.Verifier.Compact.Prefix

/-!
# Bounds and canonical readback for dynamic update fields
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Snapshot

open Protocols.IVC Circuit CompilerModel CompilerCCS

/-- All advice fits in the packed opening after the 41 lanes for every preceding field column. -/
theorem advice_count (c : Configuration) : c.lane.ww ≤ 29551442 := by
  obtain ⟨_,_,spans,room⟩ := (v1LaneFits_iff_first c.h8 _ _).mp c.fits
  have count := FoldProverSetup.span_budget c.spans
  unfold spanElements v1LaneFirstColumn at room
  change 4+c.block.k ≤ 29551442
  omega

theorem prior_size (u : Update) : (prior u).length ≤ 268466001 := by
  unfold prior
  cases u.2.prior with
  | none => change 1 ≤ 268466001; decide
  | some p => change (u.1.lane.clearProofBytes p).length+1 ≤ _; rw [clear_size]

def bound := 7 + 65*(4+4+29551442) + 268466001

theorem size (u : Update) (cap : u.2.i < 64) : (dynamic u).length ≤ bound := by
  have sizeI : (bits [u.2.i]).length ≤ 7 := by
    have digits := (Nat.length_toDigits_le_iff (by decide : 1 < 2) (by decide : 0 < 6)).mpr
      (show u.2.i < 2^6 from cap)
    simpa [bits] using Nat.succ_le_succ digits
  have z0 := field_bytes_bound u.2.z0
  have zi := field_bytes_bound u.2.zi
  change _ ≤ 65*4 at z0 zi
  have adv := field_bytes_bound u.2.advice
  have n := advice_count u.1
  have proof := prior_size u
  simp only [dynamic,bound,ShapeMatrix.bits_append,List.length_append]
  omega

def snapshot (a : Seed.Accepted) : {bs : List UInt8 // bs.length ≤ bound} :=
  ⟨dynamic a.val,size a.val a.property.2.1⟩

theorem writer : ByteTime.Timed (controlSize dynamicProgram.tm)
    (fun a : Seed.Accepted => 26*a.val.inputBytes.length+16) (fun a => a.val.inputBytes) (fun a => (snapshot a).val) :=
  dynamic_affine

def text (u : Update) := publicHeader u ++ fieldWords u.2.advice

theorem frame (u : Update) : dynamic u = bits (text u) ++ prior u := rfl

theorem stop_text (xs : List UInt8) (safe : ∀ b ∈ xs, tagged b = false)
    (b : UInt8) (tag : tagged b = true) (tail : List UInt8) :
    (xs ++ b::tail).takeWhile (fun c => !tagged c) = xs ∧
    (xs ++ b::tail).dropWhile (fun c => !tagged c) = b::tail := by
  induction xs with
  | nil => simp [tag]
  | cons x xs ih =>
    have next := ih (fun c hc => safe c (.tail _ hc))
    simp [safe x (by simp),next.1,next.2]

theorem read_frame (u : Update) :
    readWords ((dynamic u).takeWhile (fun c => !tagged c)) = text u ∧
    (dynamic u).dropWhile (fun c => !tagged c) = prior u := by
  obtain ⟨b,tail,eq,tag⟩ : ∃ b tail, prior u=b::tail ∧ tagged b=true := by
    unfold prior
    cases u.2.prior with
    | none => exact ⟨0,[],rfl,rfl⟩
    | some p => exact ⟨1,_,rfl,rfl⟩
  rw [frame,eq]
  have h := stop_text _ (before_tag (text u)) b tag tail
  rw [h.1,readWords_bits]; exact ⟨rfl,h.2⟩

theorem canonical_prior (u : Update) :
    ClearProofCodec.tagged u.1.lane (by decide) ((dynamic u).dropWhile (fun c => !tagged c)) = some u.2.prior :=
  (ClearProofCodec.update u.1 _ u.2.prior).mpr (read_frame u).2.symm

structure Agrees (a b : Update) : Prop where
  index : a.2.i = b.2.i
  initial : (a.2.z0 : Fin 4 → F) = b.2.z0
  current : (a.2.zi : Fin 4 → F) = b.2.zi
  advice : List.ofFn a.2.advice = List.ofFn b.2.advice
  prior : UpdateInput.prior a = UpdateInput.prior b

theorem readback (a b : Update) (same : dynamic a = dynamic b) : Agrees a b := by
  have wordEq := (read_frame a).1.symm.trans ((congrArg (fun bs => readWords (bs.takeWhile (fun c => !tagged c))) same).trans (read_frame b).1)
  have priorEq := (read_frame a).2.symm.trans ((congrArg (fun bs => bs.dropWhile (fun c => !tagged c)) same).trans (read_frame b).2)
  have parts := VerifierCompact.split_fixed ((public_count a).trans (public_count b).symm) wordEq
  have h := List.cons.inj parts.1
  have four (u : Update) : (fieldWords u.2.z0).length = 4 := by simp only [fieldWords,List.length_map,List.length_ofFn]; rfl
  have states := VerifierCompact.split_fixed ((four a).trans (four b).symm) h.2
  have advice := List.map_injective_iff.mpr (fun (x y : F) (eq : x.val = y.val) => Fin.ext eq) parts.2
  exact ⟨h.1,VerifierCompact.fieldWords_injective (n:=4) states.1,VerifierCompact.fieldWords_injective (n:=4) states.2,
    advice,priorEq⟩

theorem Agrees.block_columns {a b : Update} (h : Agrees a b) : a.1.block.k = b.1.block.k := by
  have width := congrArg List.length h.advice
  rw [List.length_ofFn,List.length_ofFn] at width
  change 4+a.1.block.k = 4+b.1.block.k at width
  omega

def layoutBound := 26 + 2*29551438 + bound

theorem layout_size (u : Update) (cap : u.2.i < 64) : (UpdateCount.suffix u).length ≤ layoutBound := by
  have cols := advice_count u.1
  change 4+u.1.block.k ≤ 29551442 at cols
  have spanCount : u.1.spans.length = u.1.block.k := u.1.fits.2.2.1
  have digits := (Nat.length_toDigits_le_iff (by decide : 1 < 2) (by decide : 0 < 25)).mpr
    (show u.1.spans.length < 2^25 by omega)
  have body := size u cap
  rw [← span_tape,Spans.tape,List.length_append,List.length_append,Spans.width,MatrixReader.word_length]
  simp only [CellReader.digits,List.length_map]
  unfold layoutBound
  omega

def withLayout (a : Seed.Accepted) : {bs : List UInt8 // bs.length ≤ layoutBound} :=
  ⟨UpdateCount.suffix a.val,layout_size a.val a.property.2.1⟩

theorem layout_writer : ByteTime.Timed (controlSize UpdateCount.suffixProgram.tm)
    (fun a : Seed.Accepted => 20*a.val.inputBytes.length+8) (fun a => a.val.inputBytes) (fun a => (withLayout a).val) :=
  ⟨⟨UpdateCount.suffixProgram⟩,le_rfl,fun a => UpdateCount.suffix_time a.val a.property⟩

theorem layout_readback (a b : Update) (same : UpdateCount.suffix a = UpdateCount.suffix b) :
    a.1.spans = b.1.spans ∧ Agrees a b := by
  rw [← span_tape,← span_tape] at same
  have head (n : ℕ) : bits [n] = MatrixReader.word n := List.append_nil _
  simp only [Spans.tape,← head] at same
  have count := VerifierCompact.split_bits (a:=[a.1.spans.length]) (b:=[b.1.spans.length]) (by rfl) same
  have widths : (a.1.spans.map Span.word).length = (b.1.spans.map Span.word).length := by
    simpa only [List.length_map] using (List.cons.inj count.1).1
  have layout := VerifierCompact.split_bits widths count.2
  refine ⟨List.map_injective_iff.mpr (fun x y eq => ?_) layout.1,readback a b layout.2⟩
  cases x <;> cases y <;> first | rfl | exact absurd eq (by decide)

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Snapshot
