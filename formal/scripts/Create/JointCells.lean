import scripts.Create.JointLoweringProof
import ProtogaLattice.Implementation.Circuits.Lane.Package

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice ProtogaLattice.Exec Circuit Memory IVC
open Fin.CommRing
open private dot equation from scripts.Create.JointLoweringProof

namespace Physical

private abbrev Triple := ℕ × ℕ × F

private def entries (m : Array Cell) : List Triple :=
  m.toList.map fun c => (c.row,c.col,natWord c.value)

private def cells (r : Registration) : CellBlock fieldModulus :=
  ⟨r.spans.size, r.defines.size, fun i => entries (r.cells[i.val]?.getD #[])⟩

private def spans (r : Registration) : List Span :=
  r.spans.toList.map (fun w => if w = 1 then .lane else .field)

private theorem count (r : Registration) : (spans r).length = (cells r).k := by
  simp [spans,cells]

private theorem row_eq (a : Array Cell) (z : Memory.Env) (i : ℕ) :
    (((entries a).filter fun t => t.1 = i).map fun t => t.2.2 * z t.2.1).sum = dot z a i := by
  unfold entries dot
  induction a.toList with
  | nil => simp
  | cons c cs ih =>
    by_cases h : c.row = i <;> simp [h,ih]

private theorem satisfies_iff (r : Registration) (h : r.cells.size = 4) (z : Memory.Env) :
    Satisfies z r ↔ (cells r).Holds z := by
  have ht : ∃ a b c s, r.cells = #[a,b,c,s] := by
    refine ⟨r.cells[0],r.cells[1],r.cells[2],r.cells[3],?_⟩
    apply Array.ext (by simpa using h)
    intro i hi _
    rw [h] at hi
    interval_cases i <;> rfl
  obtain ⟨a,b,c,s,ha⟩ := ht
  simp only [Satisfies,ha,CellBlock.Holds,CellBlock.rowValue,cells]
  change (∃ x y w t, #[a,b,c,s] = #[x,y,w,t] ∧ ∀ i < r.defines.size, equation z x y w t i) ↔ _
  constructor
  · rintro ⟨x,y,w,t,e,h⟩
    have m := congrArg Array.toList e
    simp at m
    obtain ⟨rfl,rfl,rfl,rfl⟩ := m
    simpa [row_eq,equation] using h
  · intro h
    refine ⟨a,b,c,s,rfl,?_⟩
    simpa [row_eq,equation] using h

private def ordered (m : List Triple) : Bool :=
  m.zipWith (fun a b => decide (a.1 < b.1 ∨ a.1 = b.1 ∧ a.2.1 < b.2.1)) m.tail |>.all id

private theorem ordered_iff (m : List Triple) : ordered m = true ↔ m.IsChain CellBlock.Before := by
  induction m with
  | nil => simp [ordered]
  | cons a t ih =>
    cases t with
    | nil => simp [ordered]
    | cons b bs =>
      unfold ordered at ih ⊢
      rw [List.tail_cons] at ih
      simp only [List.tail_cons,List.zipWith_cons_cons,List.all_cons,id_eq,Bool.and_eq_true,
        decide_eq_true_eq,List.isChain_cons_cons,ih,CellBlock.Before]

private def valid (C : CellBlock fieldModulus) : Bool :=
  (List.finRange 4).all fun j => ordered (C.mats j) && (C.mats j).all fun t =>
    t.2.2 != 0 && t.2.1 < 9 + C.k && t.1 < C.used

private theorem wellFormed {C : CellBlock fieldModulus} (h : valid C = true) : C.WellFormed 4 := by
  simp only [valid,List.all_eq_true,List.mem_finRange,forall_const,Bool.and_eq_true,ordered_iff,
    bne_iff_ne,decide_eq_true_eq] at h
  exact fun j => ⟨(h j).1,fun t ht => ((and_assoc).mp ((h j).2 t ht))⟩

private abbrev Profile := List (ℕ × F)

private def record (a : Array Profile) (x : Triple) :=
  a.modify x.1 (x.2 :: ·)

private def indexRows (C : CellBlock fieldModulus) (i : Fin 4) :=
  (C.mats i).foldl record (Array.replicate C.used [])

private def value (z : Memory.Env) (p : Profile) := (p.map fun x => x.2 * z x.1).sum

private theorem index_value (m : List Triple) (a : Array Profile) (j : ℕ) (h : j < a.size)
    (z : Memory.Env) : value z ((m.foldl record a)[j]?.getD []) =
    value z (a[j]?.getD []) +
      ((m.filter fun t => t.1 = j).map fun t => t.2.2 * z t.2.1).sum := by
  induction m generalizing a with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons,ih _ (by simpa [record] using h)]
    simp only [record,Array.getElem?_modify,Array.getElem?_eq_getElem h]
    by_cases e : x.1 = j <;> simp [e,value,add_assoc,add_left_comm]

private theorem lookup (C : CellBlock fieldModulus) (i : Fin 4) (j : ℕ) (h : j < C.used)
    (z : Memory.Env) :
    value z ((indexRows C i)[j]?.getD []) = C.rowValue i j z := by
  rw [indexRows,index_value _ _ _ (by simpa)]
  simp [value,CellBlock.rowValue,h]

private structure Table where
  a : Array Profile
  b : Array Profile
  c : Array Profile
  s : Array Profile

private def table (C : CellBlock fieldModulus) : Table :=
  ⟨indexRows C 0,indexRows C 1,indexRows C 2,indexRows C 3⟩

private def isBitRow (t : Table) (i j : ℕ) : Bool :=
  t.a[i]? == some [(j,1)] && t.b[i]? == some [(j,1)] &&
    t.c[i]? == some [(j,1)] && t.s[i]? == some []

private def bitIndices (C : CellBlock fieldModulus) (t : Table) : Array ℕ :=
  (List.range C.used).foldl (fun a i =>
    match t.a[i]? with
    | some [(j,_)] => if isBitRow t i j then a.setIfInBounds j i else a
    | _ => a) (Array.replicate (9+C.k) C.used)

private def covers (C : CellBlock fieldModulus) (ss : List Span) : Bool :=
  let t := table C
  let rows := bitIndices C t
  ss.zipIdx.all fun (s,j) =>
    let i := rows[9+j]?.getD C.used
    s == .field || (i < C.used && isBitRow t i (9+j))

private theorem bit_value {C : CellBlock fieldModulus} {i j : ℕ}
    (row : i < C.used) (bit : isBitRow (table C) i j = true)
    {z : Memory.Env} (sat : C.Holds z) : z j = 0 ∨ z j = 1 := by
  let _ : Fact fieldModulus.Prime := ⟨Params.v1_prime⟩
  simp only [isBitRow,table,Bool.and_eq_true,beq_iff_eq] at bit
  obtain ⟨⟨⟨a,b⟩,c⟩,s⟩ := bit
  have eq := sat i row
  simp only [← lookup _ _ _ row,a,b,c,s,Option.getD_some] at eq
  simp [value] at eq
  have e : z j * (z j - 1) = 0 := by rw [mul_sub,mul_one,eq,sub_self]
  exact (mul_eq_zero_fin e).imp_right sub_eq_zero.mp

private theorem fits_spans (C : CellBlock fieldModulus) (ss : List Span)
    (h : covers C ss = true) : (Circuit.Block.ofCells C : Circuit.Block fieldModulus 4).FitsSpans ss := by
  intro z w valid j hj lane
  let env := (Circuit.Block.ofCells C : Circuit.Block fieldModulus 4).env z w
  have sat := (Circuit.Block.valid_ofCells C z w).mp valid
  simp only [covers,List.all_eq_true] at h
  have b := h (.lane,j) (by simpa [List.mem_zipIdx_iff_getElem?] using lane)
  simp only [beq_iff_eq,reduceCtorEq,Bool.or_eq_true,false_or,Bool.and_eq_true,
    decide_eq_true_eq] at b
  have e : env (9+j) = w ⟨4+j,by omega⟩ := by
    simpa only [show 1+4+(4+j)=9+j by omega] using
      (Circuit.Block.env_witness (Circuit.Block.ofCells C) z w ⟨4+j,by omega⟩)
  rw [← e]
  rcases bit_value b.1 b.2 sat with v | v <;> change env _ = _ at v <;> rw [v] <;> decide

private def accept (r : Registration) : Bool :=
  let C := cells r
  let ss := spans r
  r.cells.size == 4 && r.cells.all (fun m => m.all fun c => c.value < fieldModulus) &&
    r.spans.all (fun x => x == 1 || x == 41) &&
    valid C && covers C ss && v1LaneFirstRow + C.used ≤ 2^(6+19) &&
    spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19

private theorem accepted {r : Registration} (h : accept r = true) :
    let C := cells r
    let ss := spans r
    C.WellFormed 4 ∧ ss.length = C.k ∧
    v1LaneFirstRow + C.used ≤ 2^(6+19) ∧
    spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19 ∧
    (Circuit.Block.ofCells C : Circuit.Block fieldModulus 4).FitsSpans ss ∧
    (∀ z, Satisfies z r ↔ C.Holds z) := by
  simp only [accept,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨four,_⟩,_⟩,valid⟩,covered⟩,rows⟩,size⟩ := h
  exact ⟨wellFormed valid,count _,rows,size,fits_spans _ _ covered,satisfies_iff _ four⟩

end Physical

end CreateHistory.JointCircuit.Lowering

#audit_axioms CreateHistory.JointCircuit.Lowering.Physical.accepted private_in scripts.Create.JointCells
