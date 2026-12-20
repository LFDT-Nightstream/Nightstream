import W22Compiled
import W24ProfileRows

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.IVC Exec.IVC.Lane.JointHistory
open Exec.IVC.DirectFresh
open Circuit Math
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Fresh24.Profile (gateTerms cells)
open Fin.CommRing
attribute [local irreducible] laneFprimeRowsOf laneFprimeOn

variable {e : ℕ} (run : Fin 3 → RunSpec e) (c : Fin 3)

def cs : FqCCS Params.v1Modulus (2^25) (2^e) 4 := ((run c).app.lane []).dk.cs

def columns := v1LaneFirstColumn + (run c).block.k

def rows := v1LaneFirstRow + (run c).block.rows.length

theorem matrix_bound {n m : ℕ} (rs : List (Row Params.v1Modulus)) (l : Fin 4)
    (cell : FqCell Params.v1Modulus n m) (h : cell ∈ (linkedCCS n 4 rs m).mats l) :
    cell.row.val < 8 + rs.length := by
  fin_cases l <;> have le := (Poseidon2.row_mem_formRows (k := 0) h).2 <;>
    simpa only [List.length_map, List.length_append, linkRows, List.length_range, zero_add] using le

theorem row_bound (l : Fin 4) (cell)
    (h : cell ∈ (cs run c).mats l) : cell.row.val < rows run c := by
  let X := v1LaneBase (run c).room [] (run c).block (run c).spans
  have le := matrix_bound (assemble (laneFprimeRowsOf X (run c).room 6 v1_hk) (laneZiColumn X)
    (laneFprimeEnd X (run c).room 6 v1_hk) X.app) l cell h
  rw [assemble, List.length_append, List.length_map, ← Nat.add_assoc] at le
  have start := v1_laneFirstRow (run c).room [] (run c).block (run c).spans
  exact le.trans_eq (congrArg (· + (run c).block.rows.length) start)

theorem direct_layout (a : Seed) :
    DirectLayout (ℓ₀ := 6) ((circuits run a).lane c) := by
  refine ⟨rfl, ?_, ?_⟩
  · intro col
    let w := spanWidth e (2 ^ 19) 64 41 v1LaneFirstColumn (run c).spans col
    change w = 0 ∨ w = 1 ∨ w = 41
    unfold w spanWidth
    split
    · unfold spanPlace
      split
      · exact .inl rfl
      split
      · exact .inr (.inr rfl)
      split
      · next s _ => cases s <;> simp [Span.width]
      · exact .inl rfl
    · exact .inl rfl
  · intro col h
    have pub := of_decide_eq_true (Finset.mem_filter.mp h).2
    change 0 < (binEquiv e col).val ∧ (binEquiv e col).val ≤ 4 + 4 at pub
    let w := spanWidth e (2 ^ 19) 64 41 v1LaneFirstColumn (run c).spans col
    change w = 0 ∨ w = 41
    unfold w spanWidth
    split
    · right
      rw [spanPlace, ite_eq_right pub.1.ne', ite_eq_left (pub.2.trans_lt (by decide))]
    · exact .inl rfl

def BooleanRowPattern {n k : ℕ} (matrix : FqCCS Params.v1Modulus n (2 ^ k) 4)
    (i : Fin (2 ^ k)) : Prop :=
  ∃ r, cells matrix r 0 = [⟨r, i, 1⟩] ∧
    (cells matrix r 1 = [⟨r, 0, -1⟩, ⟨r, i, 1⟩] ∨
     cells matrix r 1 = [⟨r, i, 1⟩, ⟨r, 0, -1⟩]) ∧
    cells matrix r 2 = [] ∧ cells matrix r 3 = []

theorem boolean_row {n k : ℕ} {matrix : FqCCS Params.v1Modulus n (2 ^ k) 4}
    {i : Fin (2 ^ k)} (terms : matrix.terms = gateTerms)
    (row : BooleanRowPattern matrix i) (z : Fin (2 ^ k) → Fin Params.v1Modulus)
    (sat : matrix.satC z = true) (normalized : z (binEquiv k (fun _ => false)) = 1) :
    toZ (z i) * (toZ (z i) - 1) = 0 := by
  obtain ⟨r, a, b | b, c, d⟩ := row
  · exact Fresh24.Profile.boolean_row terms ⟨r, a, b, c, d⟩ z sat normalized
  have zero : binEquiv k (fun _ => false) = 0 :=
    Fin.ext ((binEquiv_eq_zero_iff _ _).mpr rfl)
  rw [zero] at normalized
  simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies,
    decide_eq_true_eq] at sat
  have h := sat r
  unfold cells at a b c d
  simp only [FqCCS.rowValC, terms, gateTerms, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, List.prod_cons, List.prod_nil, FqCCS.mulVecC, a, b, c, d,
    List.foldr_cons, List.foldr_nil, normalized] at h
  have p : z i * (z i - 1) = 0 := by simpa [sub_eq_add_neg] using h
  rw [← toZ_one, ← toZ_sub, ← toZ_mul, p, toZ_zero]

def Uncovered (col : Fin e → Bool) : Prop :=
  ((run c).app.lane []).lay.span.width col = 1 ∧
  ¬ BooleanRowPattern (cs run c) (binEquiv _ col)

open scoped Classical

def keep (i : ℕ) : Bool :=
  decide (∃ col, (binEquiv e col).val = i ∧ Uncovered run c col)

theorem keep_iff (col : Fin e → Bool) :
    keep run c (binEquiv e col).val = true ↔ Uncovered run c col := by
  simp only [keep, decide_eq_true_eq, Fin.val_inj, EmbeddingLike.apply_eq_iff_eq, exists_eq_left]

theorem keep_bounds (i : ℕ) (h : keep run c i = true) : 8 < i ∧ i < columns run c := by
  obtain ⟨col, rfl, lane, _⟩ := of_decide_eq_true h
  change (spanLayoutC e (2 ^ 19) 64 41 v1LaneFirstColumn (run c).spans).span.width col = 1 at lane
  rcases spanLayoutC_width lane.ge with hw | ⟨lower, entry, _⟩
  · omega
  have inside := (List.getElem?_eq_some_iff.mp entry).choose
  rw [(run c).fits.2.2.1] at inside
  change (binEquiv e col).val - v1LaneFirstColumn < (run c).block.k at inside
  unfold columns v1LaneFirstColumn at *
  omega

theorem keep_at (j : ℕ) (lane : (run c).spans[j]? = some .lane) :
    keep run c (v1LaneFirstColumn + j) = true ↔
      ∀ i : Fin (2 ^ e), i.val = v1LaneFirstColumn + j → ¬ BooleanRowPattern (cs run c) i := by
  have fits := ((v1LaneFits_iff_first (run c).room _ _).mp (run c).fits)
  have inside := Nat.add_lt_add_left (List.getElem?_eq_some_iff.mp lane).choose v1LaneFirstColumn
  have cube := inside
  rw [fits.2.2.1] at cube
  let i : Fin (2 ^ e) := ⟨_, cube.trans_le fits.2.1⟩
  let col := (binEquiv e).symm i
  have eq : binEquiv e col = i := Equiv.apply_symm_apply _ _
  have pos : i.val ≠ 0 := Nat.ne_of_gt (Nat.add_pos_left (by decide : 0 < v1LaneFirstColumn) _)
  have width := spanLayoutC_width_pos (c := col)
    (by rw [Ne, ← binEquiv_eq_zero_iff, eq]; exact pos) (by decide)
    (by rw [eq]; exact inside) fits.2.2.2
  have one : spanWidth e (2 ^ 19) 64 41 v1LaneFirstColumn (run c).spans col = 1 := by
    rw [spanWidth_eq width, eq, spanPlace, ite_eq_right pos,
      ite_eq_right (show ¬ i.val < v1LaneFirstColumn from Nat.not_lt.mpr (Nat.le_add_right _ _)),
      show i.val - v1LaneFirstColumn = j from Nat.add_sub_cancel_left _ _, lane]
    rfl
  have kept := keep_iff run c col
  unfold Uncovered at kept
  rw [eq] at kept
  refine ⟨fun h x hx => ?_, fun h => kept.mpr ⟨one, h i rfl⟩⟩
  rw [show x = i from Fin.ext hx]
  exact (kept.mp h).2

theorem boolean (z : Fin (2^e) → Fin Params.v1Modulus)
    (sat : (cs run c).satC z = true)
    (one : z (binEquiv e (fun _ => false)) = 1) (col : Fin e → Bool)
    (lane : ((run c).app.lane []).lay.span.width col = 1)
    (off : keep run c (binEquiv e col).val = false) :
    toZ (z (binEquiv e col)) * (toZ (z (binEquiv e col)) - 1) = 0 := by
  have row : BooleanRowPattern (cs run c) (binEquiv _ col) := by
    by_contra no
    exact Bool.false_ne_true (off.symm.trans ((keep_iff run c col).mpr ⟨lane, no⟩))
  exact boolean_row rfl row z sat one

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.cs
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.columns
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.rows
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.matrix_bound
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.row_bound
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.direct_layout
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.BooleanRowPattern
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.boolean_row
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.Uncovered
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.keep
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.keep_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.keep_bounds
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.keep_at
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.boolean
