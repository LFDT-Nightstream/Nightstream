import W24MediumScalarValue

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native

open Exec Math
open Exec.Memory (fieldModulus)
open Exec.IVC.DirectFresh.ThreeRunCreate (linked512 weights)
open Wire.Native (ScalarCell claim)
open Pieces.V2 (Registered)
open Pieces.V2.Linked (Argument Draws roundCounts)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC
local notation "E" => Fq2 fieldModulus 2

noncomputable section
open scoped Classical

namespace PrivateCells

abbrev rounds (c : Fin 5) := roundCounts (linked512.group c)

private theorem row_bound (c : Fin 5) : 2 ^ rounds c ≤ 2 ^ (6 + 19) := by
  fin_cases c <;> decide

variable (r : Registered) (c : Fin 5)

abbrev Col := Fin (r.geom.cols c) → Bool
abbrev Cell := FqCell fieldModulus (2 ^ (6 + 19)) (2 ^ r.geom.cols c)

def live (col : Col r c) : Prop :=
  col ≠ (fun _ => false) ∧ col ∉ (r.lane c).dk.cs.pubSet ∧
    (r.lane c).lay.span.width col ≠ 0 ∧ (binEquiv _ col).val < r.profile.directCols c

def address (col : Col r c) :=
  r.profile.chunkOffset c * 2 ^ r.profile.chunkVars + (binEquiv _ col).val

def unitWeight (x : ℕ) (col : Col r c) : E :=
  if live r c col ∧ x = address r c col then 1 else 0

theorem lane_weight (row x : ℕ) :
    weights r.geom r.profile linked512 c 0 row x =
      ∑ col : Col r c,
        (if r.profile.isLane c row ∧ (binEquiv _ col).val = row then 1 else 0) *
          unitWeight r c x col := by
  rfl

theorem matrix_weight (l : Fin 4) (row x : ℕ) (hr : row < 2 ^ rounds c) :
    weights r.geom r.profile linked512 c l.succ row x =
      ∑ col : Col r c,
        algebraMap (ZMod fieldModulus) E ((r.lane c).dk.cs.toSpec.M l
          ((binEquiv _).symm ⟨row, hr.trans_le (row_bound c)⟩) col) * unitWeight r c x col := by
  have h := hr.trans_le (row_bound c)
  change (∑ col : Col r c,
    (if h : row < 2 ^ (6 + 19) then
      algebraMap (ZMod fieldModulus) E ((r.lane c).dk.cs.toSpec.M l
        ((binEquiv _).symm ⟨row, h⟩) col) else 0) * unitWeight r c x col) = _
  simp only [dite_eq_left h]

structure Source where
  row : ℕ
  col : Col r c
  value : E

def pack (cells : List (Source r c)) : List (ScalarCell E) :=
  (cells.filter fun a => decide (a.row < 2 ^ rounds c ∧ live r c a.col)).map
    fun a => ⟨a.row, address r c a.col, a.value⟩

theorem pack_entries (cells : List (Source r c)) (row x : ℕ) (hr : row < 2 ^ rounds c) :
    ((pack r c cells).map fun a => a.entry row x).sum =
      (cells.map fun a => if row = a.row then a.value * unitWeight r c x a.col else 0).sum := by
  induction cells with
  | nil => simp [pack]
  | cons a cells ih =>
    unfold pack at ih ⊢
    rw [List.filter_cons]
    split
    · rename_i h
      have hl := (of_decide_eq_true h).2
      simp only [List.map_cons, List.sum_cons, ih]
      simp only [ScalarCell.entry, unitWeight, hl, true_and,
        mul_ite, mul_one, mul_zero]
    · rename_i h
      rw [ih, List.map_cons, List.sum_cons]
      by_cases he : row = a.row
      · have hn : ¬ live r c a.col := fun hl => h (decide_eq_true ⟨he ▸ hr, hl⟩)
        simp [unitWeight, hn]
      · simp [he]

def laneCells : List (ScalarCell E) :=
  pack r c (((Finset.univ : Finset (Col r c)).filter fun col =>
    r.profile.isLane c (binEquiv _ col).val).toList.map fun col => ⟨(binEquiv _ col).val, col, 1⟩)

theorem lane_entries (row x : ℕ) (hr : row < 2 ^ rounds c) :
    weights r.geom r.profile linked512 c 0 row x =
      ((laneCells r c).map fun a => a.entry row x).sum := by
  rw [lane_weight, laneCells, pack_entries r c _ row x hr, List.map_map, Finset.sum_map_toList,
    Finset.sum_filter]
  refine Finset.sum_congr rfl fun col _ => ?_
  by_cases h : (binEquiv _ col).val = row
  · simp [h]
  · simp [h, Ne.symm h]

def matrixCells (l : Fin 4) : List (ScalarCell E) :=
  pack r c (((r.lane c).dk.cs.mats l).map fun a =>
    ⟨a.row.val, (binEquiv _).symm a.col, algebraMap (ZMod fieldModulus) E (Exec.toZ a.val)⟩)

theorem matrix_entries (l : Fin 4) (row x : ℕ) (hr : row < 2 ^ rounds c) :
    weights r.geom r.profile linked512 c l.succ row x =
      ((matrixCells r c l).map fun a => a.entry row x).sum := by
  rw [matrix_weight r c l row x hr, matrixCells, pack_entries r c _ row x hr]
  simp only [FqCCS.toSpec, Equiv.apply_symm_apply, List.map_map, Function.comp_def]
  generalize (r.lane c).dk.cs.mats l = cells
  induction cells with
  | nil => simp
  | cons a cells ih =>
    have split : ∀ col : Col r c, (((a :: cells).filter fun b =>
        b.row = ⟨row, hr.trans_le (row_bound c)⟩ ∧ b.col = binEquiv _ col).map
          fun b : Cell r c => Exec.toZ b.val).sum =
        (if row = a.row.val then if col = (binEquiv _).symm a.col then Exec.toZ a.val else 0 else 0) +
        ((cells.filter fun b => b.row = ⟨row, hr.trans_le (row_bound c)⟩ ∧
          b.col = binEquiv _ col).map fun b : Cell r c => Exec.toZ b.val).sum := by
      intro col
      rw [List.filter_cons]
      have hr' : a.row = ⟨row, hr.trans_le (row_bound c)⟩ ↔ row = a.row.val := by
        rw [Fin.ext_iff, eq_comm]
      have hc : a.col = binEquiv _ col ↔ col = (binEquiv _).symm a.col := by
        rw [Equiv.eq_symm_apply, eq_comm]
      simp only [decide_eq_true_eq, hr', hc]
      by_cases h : row = a.row.val <;> by_cases k : col = (binEquiv _).symm a.col <;> simp [h, k]
    simp only [split, map_add, add_mul, Finset.sum_add_distrib, ih, List.map_cons, List.sum_cons]
    by_cases h : row = a.row.val <;> simp [h, apply_ite, ite_mul]

theorem pack_bounds (cells : List (Source r c))
    (a : ScalarCell E) (ha : a ∈ pack r c cells) :
    a.row < 2 ^ rounds c ∧ a.x < 2 ^ 24 := by
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp ha
  obtain ⟨hr, _, _, _, lt⟩ := of_decide_eq_true (List.mem_filter.mp hb).2
  exact ⟨hr, (Nat.add_lt_add_left lt _).trans_le (by rw [← r.width]; exact r.packed c)⟩

end PrivateCells

open PrivateCells

def privateCells (r : Registered) : ScalarCells := fun c =>
  Fin.cons (laneCells r c) (matrixCells r c)

theorem representsPrivate (r : Registered) :
    RepresentsScalarWeights r (privateCells r) := by
  intro c e
  refine Fin.cases ?_ (fun l => ?_) e
  · rw [privateCells, Fin.cons_zero]
    exact ⟨pack_bounds r c _, fun row hr x _ => lane_entries r c row x hr⟩
  · rw [privateCells, Fin.cons_succ]
    exact ⟨pack_bounds r c _, fun row hr x _ => matrix_entries r c l row x hr⟩

theorem claim_privateCells {raw : ByteArray} {widths : Fin 5 → ℕ}
    (a : Argument raw widths) (r : Registered) (d : Draws) :
    claim (sparseScalarValues (privateCells r) d) d.omega d.mu = a.weight r d :=
  claim_sparseScalarValues a d (representsPrivate r)

end

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.representsPrivate
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native.claim_privateCells

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Native
