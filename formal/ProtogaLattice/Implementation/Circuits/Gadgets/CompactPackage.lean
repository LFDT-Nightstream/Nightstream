import ProtogaLattice.Implementation.Circuits.Gadgets.CompactAssembly
import ProtogaLattice.Implementation.Circuits.Lane.Package

/-!
# Sparse package assembly for the compact lane
-/

namespace ProtogaLattice.Exec.Circuit.CompactLane

open IVC
local notation "Q" => Params.v1Modulus
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- The compact link and folding rows before inserting an application. -/
noncomputable def packageAlone : FqCCS Q (2^25) (2^ℓz) 4 :=
  linkedCCS (2^25) 4 (rowsOf (base h8 [] ⟨0, []⟩ []) h8) (2^ℓz)

theorem slotFC_padCols {ℓz' : ℕ} (h8' : 4 + 4 < 2 ^ ℓz') (seed : List UInt8)
    (B : Block Q 4) (spans : List Span) (c : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz) 4)
    (h : 2 ^ ℓz ≤ 2 ^ ℓz') (hc : c.w + c.w < 2 ^ ℓz)
    (hc' : (c.padCols h).w + (c.padCols h).w < 2 ^ ℓz') :
    slotFC ((base h8' seed B spans).withCCS [] (c.padCols h) hc') fprime_hN Nat.zero_lt_one 6 v1_hk
        (inputForms ((base h8' seed B spans).withCCS [] (c.padCols h) hc')) =
      slotFC ((base h8 seed B spans).withCCS [] c hc) fprime_hN Nat.zero_lt_one 6 v1_hk
        (inputForms ((base h8 seed B spans).withCCS [] c hc)) := by
  unfold slotFC foldFC
  simp only [LaneIVC.withCCS, laneVerifierFC_padCols]
  rfl

theorem rowsOf_padCols {ℓz' : ℕ} (h8' : 4 + 4 < 2 ^ ℓz') (h : 2 ^ ℓz ≤ 2 ^ ℓz')
    (h17 : 17 ≤ 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span) :
    rowsOf (base h8' seed B spans) h8' =
      rowsOf (base h8 seed B spans) h8 := by
  have hlink : linkedCCS (2 ^ (6 + 19)) 4 [] (2 ^ ℓz') =
      (linkedCCS (q := Q) (2 ^ (6 + 19)) 4 [] (2 ^ ℓz)).padCols h := by
    simp only [linkedCCS, List.map_nil, List.append_nil, compile_eq]
    exact compileCells_padCols h (by omega) 4 _ fun r hr => (linkRows_dependsBelow 4 r hr).mono h17
  have key : ∀ (c : FqCCS Q (2 ^ (6 + 19)) (2 ^ ℓz') 4) (hc : c.w + c.w < 2 ^ ℓz'),
      c = (linkedCCS (q := Q) (2 ^ (6 + 19)) 4 [] (2 ^ ℓz)).padCols h →
      rows (KaratsubaBasis.encodedOps (inputSlot ((base h8' seed B spans).withCCS [] c hc)).width 2
        ((slotFC ((base h8' seed B spans).withCCS [] c hc) fprime_hN Nat.zero_lt_one 6 v1_hk
          (inputForms ((base h8' seed B spans).withCCS [] c hc))).main.ops
          (inputSlot ((base h8' seed B spans).withCCS [] c hc)).width)) =
        rowsOf (base h8 seed B spans) h8 := by
    rintro c hc rfl
    rw [slotFC_padCols h8 h8' seed B spans _ h h8 hc]
    rfl
  exact key _ h8' hlink

theorem packageAlone_eq_padCols (h : 2 ^ 17 ≤ 2 ^ ℓz) :
    packageAlone h8 = (packageAlone (ℓz := 17) (by norm_num)).padCols h := by
  have h17 : 4 + 4 < 2 ^ 17 := by norm_num
  have hend : slotEnd (base h17 [] ⟨0, []⟩ []) h17 + (1 + 4 + 4) =
      firstColumn := by
    rw [← firstColumn_eq (base h17 [] ⟨0, []⟩ []) h17 rfl rfl]
    omega
  unfold packageAlone linkedCCS
  rw [rowsOf_padCols h17 h8 h (by norm_num) [] ⟨0, []⟩ [], compile_eq, compile_eq]
  refine compileCells_padCols h (by norm_num) 4 _ fun r hr => ?_
  rcases List.mem_append.mp hr with hr | hr
  · exact (linkRows_dependsBelow 4 r hr).mono (by norm_num)
  · obtain ⟨r', hr', rfl⟩ := List.mem_map.mp hr
    have hd := (rowsOf_dependsBelow (base h17 [] ⟨0, []⟩ []) h17 r' hr').shift (1 + 4 + 4)
    rw [hend] at hd
    exact hd.mono (by norm_num [firstColumn])

theorem columns_ge_17 {k : ℕ} (hK : firstColumn + k ≤ 2 ^ ℓz) : 2 ^ 17 ≤ 2 ^ ℓz := by
  have h : 2 ^ 16 < 2 ^ ℓz := by
    rw [firstColumn] at hK
    norm_num
    omega
  exact Nat.pow_le_pow_right two_pos ((Nat.pow_lt_pow_iff_right (by norm_num)).mp h)

theorem packageAssembly (seed : List UInt8) (C : CellBlock Q) (spans : List Span)
    (hC : C.WellFormed 4) (hR : firstRow + C.used ≤ 2^25)
    (hK : firstColumn + C.k ≤ 2^ℓz) :
    assembleCells 4 26 firstRow firstColumn
      ((packageAlone (ℓz := 17) (by decide)).padCols (columns_ge_17 hK)) C =
      assembledCCS (base h8 seed (Block.ofCells C) spans) h8 := by
  let X := base h8 seed (Block.ofCells C) spans
  have hr := firstRow_eq X h8 rfl rfl
  have hc := firstColumn_eq X h8 rfl rfl
  have hz : laneZiColumn X + X.zw + X.zw ≤ slotEnd X h8 := by
    change 17 + 4 + 4 ≤ _
    unfold firstColumn at hc
    omega
  have he := assembleCells_linkedCCS (n := 2^25) (M := 2^ℓz) (rowsOf X h8) 4
    (laneZiColumn X) (slotEnd X h8) C hC hz
    (by rw [show 4+4=8 from rfl, hr]; exact hR) (by rw [hc]; exact hK)
  rw [← packageAlone_eq_padCols h8, ← hr, ← hc]
  exact he

theorem packagePp (seed : List UInt8) (C : CellBlock Q) (spans : List Span)
    (hC : C.WellFormed 4) (hR : firstRow + C.used ≤ 2^25)
    (hK : firstColumn + C.k ≤ 2^ℓz) :
    (assembled (base h8 seed (Block.ofCells C) spans) h8).pp =
      ppDigest Q Duplex.v1 Params.v1.words seed 17 (2^19)
        (assembleCells 4 26 firstRow firstColumn
          ((packageAlone (ℓz := 17) (by decide)).padCols (columns_ge_17 hK)) C)
        (spanWords firstColumn spans) := by
  rw [packageAssembly h8 seed C spans hC hR hK]
  rfl

end ProtogaLattice.Exec.Circuit.CompactLane
