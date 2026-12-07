import ProtogaLattice.Implementation.IVC.Scheme.Update.Adaptive.Fields

/-! # Reading the recursive application witness from the DR-033 spans in order
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessStream

open Circuit AdaptiveUpdateFields FreshColumnRead FreshColumnBatch
attribute [local instance] fact_nonSquare_v1

def spanBits (s : Span) := 64 * s.width 41

def scan : List Span → List Bool → List (Fin Params.v1Modulus)
  | [], _ => []
  | s :: spans, bs => readDigits (s.width 41) (bs.take (spanBits s)) :: scan spans (bs.drop (spanBits s))

theorem scan_at (spans : List Span) (bs : List Bool) (i : ℕ) (s : Span) (found : spans[i]? = some s) :
    (scan spans bs)[i]? = some (readDigits (s.width 41) ((bs.drop (64*spanLanes 41 (spans.take i))).take (spanBits s))) := by
  induction spans generalizing bs i with
  | nil => simp at found
  | cons first rest ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at found
      subst first
      simp [scan,spanLanes]
    | succ j =>
      change (scan rest (bs.drop (spanBits first)))[j]? = _
      rw [ih _ j found,List.drop_drop,List.take_succ_cons,spanLanes_cons,Nat.mul_add]
      rfl

def appStart := 8 + PhysicalOpeningParts.vectorBits + 64*(41*(v1LaneFirstColumn-1))

def index (a : Application) (j : Fin a.spans.length) : Fin (4+a.block.k) :=
  ⟨4+j.val,by rw [←a.fits.2.2.1]; omega⟩

def column (a : Application) (j : Fin a.spans.length) :=
  (binEquiv a.logCols).symm (FreshStateWitness.witnessPos a (index a j))

theorem column_index (a : Application) (j : Fin a.spans.length) :
    (binEquiv a.logCols (column a j)).val = v1LaneFirstColumn + j.val := by
  simp [column,index,FreshStateWitness.witnessPos]

theorem nonzero (a : Application) (j : Fin a.spans.length) :
    column a j ≠ fun _ => false := by
  intro h
  have zero := (binEquiv_eq_zero_iff _ _).mpr h
  rw [column_index] at zero
  unfold v1LaneFirstColumn at zero
  omega

theorem span_location (a : Application) (j : Fin a.spans.length) :
    spanPlace 41 v1LaneFirstColumn a.spans (binEquiv _ (column a j)) =
      (41*(v1LaneFirstColumn-1)+spanLanes 41 (a.spans.take j.val),a.spans[j].width 41) := by
  have hn : (binEquiv a.logCols (column a j)).val ≠ 0 := by rw [column_index]; unfold v1LaneFirstColumn; omega
  rw [spanPlace,ite_eq_right hn,column_index,ite_eq_right (by omega),Nat.add_sub_cancel_left,List.getElem?_eq_getElem j.isLt]
  rfl

theorem column_width (a : Application) (j : Fin a.spans.length) :
    (layout a).span.width (column a j) = a.spans[j].width 41 := by
  have positive := spanLayoutC_width_pos (nonzero a j) (by decide : 1 ≤ 41)
    (by rw [column_index]; omega) (FreshSpanPrefix.fits a)
  change spanWidth _ _ _ _ _ _ (column a j) = _
  rw [spanWidth_eq (i:=0) (by exact positive),span_location]

theorem field (a : Application) (seed : List UInt8) (x : Pair) (j : Fin a.spans.length) :
    (scan a.spans ((openingEncoding.encode (.inl x)).drop appStart))[j.val]? =
      some (((a.relation seed).read x.2).1.witness (index a j)) := by
  let c := column a j
  have nz := nonzero a j
  have width := column_width a j
  have place := span_location a j
  have read := FreshStateWitness.witness_read a seed x (index a j)
  change _ = (a.lane seed).lay.decodeAt x.2 c at read
  rw [scan_at _ _ _ _ (List.getElem?_eq_getElem j.isLt),read,←assignment a c seed x.1 x.2]
  have raw : value a c (packed a c (.inl x)) = readDigits ((layout a).span.width c) (packed a c (.inl x)) := by
    unfold value
    rw [ite_eq_right nz]
    rfl
  rw [raw,width]
  simp only [c,packed,start,FreshColumnRead.width,width,place,appStart,List.drop_drop,Nat.mul_add,spanBits,Nat.add_assoc]
  rfl

def prefixIndex (a : Application) (i : Fin 4) : Fin (4+a.block.k) := ⟨i.val,by omega⟩

theorem prefix_value (a b : Application) (s t : List UInt8) (x : Pair) (i : Fin 4) :
    ((a.relation s).read x.2).1.witness (prefixIndex a i) = ((b.relation t).read x.2).1.witness (prefixIndex b i) := by
  rw [FreshStateWitness.witness_read a s x _,FreshStateWitness.witness_read b t x _]
  have pos (v : Application) : FreshStateWitness.witnessPos v (prefixIndex v i) =
      position v (30+i.val) (by have := i.isLt; unfold v1LaneFirstColumn; omega) := by
    apply Fin.ext
    change (if i.val < 4 then _ else _) = 30+i.val
    rw [ite_eq_left i.isLt]
    rfl
  rw [pos,pos]
  exact head_value a b s t x (30+i.val) (by omega) _

def witness (template : Application) (spans : List Span) (x : Pair) :=
  (List.ofFn fun i : Fin 4 => ((template.relation []).read x.2).1.witness (prefixIndex template i)) ++
    scan spans ((openingEncoding.encode (.inl x)).drop appStart)

@[simp] theorem length_scan (spans : List Span) (bits : List Bool) : (scan spans bits).length = spans.length := by
  induction spans generalizing bits with
  | nil => rfl
  | cons first rest ih => simp only [scan,List.length_cons,ih]

theorem full (template a : Application) (s : List UInt8) (x : Pair) :
    witness template a.spans x = List.ofFn ((a.relation s).read x.2).1.witness := by
  let w : Fin (4+a.block.k) → Fin Params.v1Modulus := ((a.relation s).read x.2).1.witness
  change _ = List.ofFn w
  rw [List.ofFn_add]
  apply congrArg₂ List.append
  · apply congrArg List.ofFn
    funext i
    exact prefix_value template a [] s x i
  · apply List.ext_getElem?
    intro i
    by_cases h : i < a.spans.length
    · rw [List.getElem?_ofFn,dite_eq_left (show i < a.block.k by rwa [←a.fits.2.2.1])]
      exact field a s x ⟨i,h⟩
    · rw [List.getElem?_eq_none (by simpa only [length_scan] using Nat.le_of_not_gt h),
        List.getElem?_eq_none (by rw [List.length_ofFn,←a.fits.2.2.1]; omega)]
def witnessBytes (template : Application) (spans : List Span) (x : Pair) :=
  (witness template spans x).flatMap (fun z => wordBytes 8 z.val)

theorem encoded (template a : Application) (s : List UInt8) (x : Pair) :
    seedBits (witnessBytes template a.spans x) =
      (CanonicalStageWire.witness a s).encode ((a.relation s).read x.2).1.witness := by
  rw [witnessBytes,full]
  change seedBits _ = seedBits (encodeFn _ _ _)
  simp only [encodeFn,List.flatMap_def,List.map_ofFn,Function.comp_def]
  rfl

theorem consumed (spans : List Span) : (spans.map spanBits).sum = 64 * spanLanes 41 spans := by
  induction spans with
  | nil => simp [spanLanes]
  | cons s ss ih => simp only [List.map_cons,List.sum_cons,ih,spanLanes_cons,Nat.mul_add,spanBits]

theorem fits (a : Application) : appStart + (a.spans.map spanBits).sum ≤ 8+2*PhysicalOpeningParts.vectorBits := by
  have limit := FreshSpanPrefix.fits a
  rw [consumed]
  unfold FreshSpanPrefix.count spanElements at limit
  unfold appStart PhysicalOpeningParts.vectorBits v1LaneFirstColumn at *
  omega
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveWitnessStream
