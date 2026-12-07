import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Spans.Tape
import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Spans.Stream

/-! # Matching serialized DR-033 slices to the canonical F′ witness fields
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanDecode
open Turing Protocols.IVC BytePipeline Circuit AdaptiveWitnessStream
open FreshColumnMachine AdaptiveSpanTape FreshColumnBatch

def width (s : Span) := 8*s.width 41
def rows : List Span → List UInt8 → List (Span × List UInt8)
  | [], _ => []
  | s::ss, bs => (s,bs.take (width s)) :: rows ss (bs.drop (width s))

theorem spans (ss : List Span) (bs : List UInt8) : (rows ss bs).map Prod.fst = ss := by
  induction ss generalizing bs with
  | nil => rfl
  | cons s ss ih => simp [rows,ih]

theorem split_bytes (ss : List Span) (bs : List UInt8) :
    (rows ss bs).flatMap Prod.snd ++ bs.drop (8*spanLanes 41 ss) = bs := by
  induction ss generalizing bs with
  | nil => simp [rows,spanLanes]
  | cons s ss ih =>
    simp only [rows,List.flatMap_cons,List.append_assoc,spanLanes_cons,Nat.mul_add]
    rw [←List.drop_drop]
    change bs.take (width s) ++ ((rows ss (bs.drop (width s))).flatMap Prod.snd ++ (bs.drop (width s)).drop _) = bs
    rw [ih,List.take_append_drop]

theorem at_index (ss : List Span) (bs : List UInt8) (i : Fin ss.length) :
    (rows ss bs)[i.val]? = some (ss.get i,(bs.drop (8*spanLanes 41 (ss.take i.val))).take (width (ss.get i))) := by
  induction ss generalizing bs with
  | nil => exact Fin.elim0 i
  | cons s ss ih =>
    refine Fin.cases ?_ (fun j => ?_) i
    · simp [rows,spanLanes]
    · change (rows ss (bs.drop (width s)))[j.val]? = _
      rw [ih _ j]
      simp [spanLanes_cons,width,Nat.mul_add,List.drop_drop]

def start := appStart/8
def source (x : Pair) := (openingBytes (.inl x)).drop start

def row (a : Application) (x : Pair) (j : Fin a.spans.length) :=
  (a.spans.get j,columnBytes a (column a j) (.inl x))

theorem actual (a : Application) (x : Pair) : rows a.spans (source x) = List.ofFn (row a x) := by
  apply List.ext_getElem?
  intro n
  by_cases h : n<a.spans.length
  · rw [at_index _ _ (⟨n,h⟩ : Fin a.spans.length),List.getElem?_ofFn,dite_eq_left h]
    simp only [row,source,List.drop_drop,columnBytes,column_width,FreshColumnRead.start,span_location]
    have eqn : start+8*spanLanes 41 (a.spans.take n) =
        (8+PhysicalOpeningParts.vectorBits+64*(41*(v1LaneFirstColumn-1)+spanLanes 41 (a.spans.take n)))/8 := by
      unfold start appStart
      rw [Nat.mul_add]
      omega
    rw [eqn]; rfl
  · have len := congrArg List.length (spans a.spans (source x))
    simp only [List.length_map] at len
    rw [List.getElem?_eq_none (by omega),List.getElem?_eq_none (by simp; omega)]

theorem valid (a : Application) (x : Pair) (r : Span × List UInt8) (h : r ∈ rows a.spans (source x)) :
    AdaptiveSpanTape.fits r := by
  rw [actual,List.mem_ofFn] at h
  obtain ⟨j,rfl⟩ := h
  change (columnBytes _ _ _).length = _
  rw [column_words]
  unfold FreshColumnMachine.words
  rw [length_flatten_ofFn _ (fun _ => length_wordBytes ..),Nat.mul_comm,column_width]
  rfl

def decoded (a : Application) (s : List UInt8) (x : Pair) := List.ofFn fun j : Fin a.spans.length =>
  ((a.relation s).read x.2).1.witness (index a j)

def descriptorInput (a : Application) (x : Pair) (suffix : List UInt8) := AdaptiveSpanTape.words a.spans ++ 255 :: (source x ++ suffix)
def machine := (Compiled.ofProgram AdaptiveSpanTape.program).sequence AdaptiveSpanStream.mapped

theorem weaken {m : FinTM2} {xs : List (m.Γ m.k₀)} {ys : List (m.Γ m.k₁)} {t u : ℕ}
    (h : Nonempty (TM2OutputsInTime m xs (some ys) t)) (le : t ≤ u) :
    Nonempty (TM2OutputsInTime m xs (some ys) u) := by
  obtain ⟨r⟩ := h
  exact ⟨{r with steps_le_m := r.steps_le_m.trans le}⟩

attribute [local irreducible] AdaptiveSpanTape.copy AdaptiveSpanTape.program AdaptiveSpanStream.mapped in
theorem decoded_time (a : Application) (s : List UInt8) (x : Pair) (suffix : List UInt8) :
    Nonempty (TM2OutputsInTime machine.body.tm (descriptorInput a x suffix)
      (some ((decoded a s x).flatMap CompilerModel.CompilerCCS.FieldMachine.packed))
      (203*a.spans.length + (source x).length + suffix.length + 9)) := by
  let rs := rows a.spans (source x)
  let tail := (source x).drop (8*spanLanes 41 a.spans) ++ suffix
  have first := AdaptiveSpanTape.time rs (valid a x) tail
  have shape : rs.map Prod.fst = a.spans := spans ..
  have recover : rs.flatMap Prod.snd ++ tail = source x ++ suffix := by
    unfold tail; rw [←List.append_assoc,split_bytes]
  rw [shape,recover] at first
  let js := List.finRange a.spans.length
  have second := AdaptiveSpanStream.stream_time a s x js
  have ord : rs = js.map (row a x) := (actual a x).trans (List.ofFn_eq_map ..)
  have eqin : rs.flatMap tagged = js.flatMap (AdaptiveSpanStream.input a x) := by rw [ord,List.flatMap_map]; rfl
  have eqout : js.flatMap (AdaptiveSpanStream.output a s x) =
      (decoded a s x).flatMap CompilerModel.CompilerCCS.FieldMachine.packed := by
    rw [decoded,List.ofFn_eq_map,List.flatMap_map]; rfl
  erw [eqin] at first
  erw [eqout] at second
  have combined := thenRun_time AdaptiveSpanTape.program AdaptiveSpanStream.mapped.body _ _ _ _ _ first second
  have n : js.length = a.spans.length := List.length_finRange
  have m : rs.length = a.spans.length := by simpa only [List.length_map] using congrArg List.length shape
  have count (us : List (Span × List UInt8)) :
      (us.flatMap tagged).length = us.length+(us.flatMap Prod.snd).length := by
    induction us with
    | nil => rfl
    | cons u us ih => simp only [List.flatMap_cons,List.length_append,tagged,List.length_cons] at *; omega
  have len := congrArg List.length recover
  simp only [List.length_append] at len
  have lenTagged := (congrArg List.length eqin.symm).trans (count rs)
  apply weaken combined
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveSpanDecode
