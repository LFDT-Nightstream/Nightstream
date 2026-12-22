import ProtogaLattice.Proofs.IVC.Scheme.SevenCompression

/-! # Radix-7 fresh sum-check and opening equations -/

namespace ProtogaLattice.Exec.Compress.Lane.Seven

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.RoK
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game ProtogaLattice.Compression
open scoped Matrix
section Tables

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ℓ₀ ℓ₁ ℓz s : ℕ}

local notation "ι" => algebraMap (ZMod q) E

local notation "crT" => negaCoeffRep q (2 ^ ℓ₀)

local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)
noncomputable def freshZ (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    (Fin ℓz → Bool) → ZMod q :=
  decodeLane crT (L.toLayoutBase 7 q) w

noncomputable def freshRow (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (i : ℕ) : ZMod q :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    (cs.inst P x).mulVec l (freshZ L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩)
  else 0

theorem freshRow_binEquiv (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (l : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) :
    freshRow cs P x L w l (binEquiv (ℓ₀ + ℓ₁) y) = (cs.inst P x).mulVec l (freshZ L w) y := by
  rw [freshRow, dite_eq_left (binEquiv (ℓ₀ + ℓ₁) y).isLt, Fin.eta, Equiv.symm_apply_apply]

noncomputable def freshTables (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (α : Fin (ℓ₀ + ℓ₁) → E) : Fin (s + 2) → ℕ → E :=
  Fin.cases (eqAt (List.ofFn α))
    (Fin.cases (fun i => ι (witnessCell w i)) fun l i => ι (freshRow cs P x L w l i))

noncomputable def freshCCSTable (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (i : ℕ) : E :=
  if h : i < 2 ^ (ℓ₀ + ℓ₁) then
    ι ((cs.inst P x).rowVal (freshZ L w) ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨i, h⟩))
  else 0
theorem freshTruth_start (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) :
    combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L w α) (freshComb cs b γ) [] =
      mle (List.ofFn α) (freshNCTable b w) + γ * mle (List.ofFn α) (freshCCSTable cs P x L w) := by
  rw [combTruth_nil, mle_eq_cubeSum, mle_eq_cubeSum, List.length_ofFn, ← cubeSum_mul_left,
    ← cubeSum_add, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  refine sum_congr rfl fun i member => ?_
  have lt := mem_range.mp member
  rw [eval_freshComb]
  simp only [freshTables, Fin.cases_zero, Fin.cases_succ]
  have hcomb : (cs.combine fun l => ι (freshRow cs P x L w l i)) = freshCCSTable cs P x L w i := by
    simp only [freshCCSTable, dite_eq_left lt, freshRow, FieldCCS.combine, FieldCCS.rowVal,
      map_list_sum, List.map_map]
    congr 1
    refine List.map_congr_left fun T _ => ?_
    simp only [Function.comp_apply, map_mul, map_list_prod, List.map_map]
    rfl
  have hnc : (∏ a ∈ Ioo (-(b : ℤ)) b, (ι (witnessCell w i) - a)) = freshNCTable b w i := by
    simp only [freshNCTable, map_prod, map_sub, map_intCast]
  rw [hcomb, hnc]
  ring

theorem freshTruth [Fintype E] [DecidableEq E] (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ) (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) :
    FreshTruth (ℓ₀ + ℓ₁) (1 + max (2 * b - 1) cs.degree) (freshNCTable (E := E) b w)
      (freshCCSTable (E := E) cs P x L w) (freshTables cs P x L w) (freshComb cs b) :=
  ⟨totalDegree_freshComb_le cs b, freshTruth_start cs P x L b w⟩

theorem freshTruth_final (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) :
    combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L w α) (freshComb cs b γ) (List.ofFn r) =
      eqEval (List.ofFn α) (List.ofFn r) *
        (∏ a ∈ Ioo (-(b : ℤ)) b, (mle (List.ofFn r) (fun i => ι (witnessCell w i)) - a) +
          γ * cs.combine fun l => mle (List.ofFn r) (fun i => ι (freshRow cs P x L w l i))) := by
  have final := combTruth_final (freshTables cs P x L w α) (freshComb cs b γ) (List.ofFn r)
  rw [List.length_ofFn] at final
  rw [final, eval_freshComb]
  simp only [freshTables, Fin.cases_zero, Fin.cases_succ]
  rw [mle_eqAt _ _ (by simp)]

theorem fresh_valid (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (b : ℕ)
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀))
    (hNC : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshNCTable (E := E) b w i = 0)
    (hCCS : ∀ i < 2 ^ (ℓ₀ + ℓ₁), freshCCSTable (E := E) cs P x L w i = 0) :
    (negaNorm q (2 ^ ℓ₀)).vecNorm w ≤ b - 1 ∧ cs.Sat (pubSubst P x (freshZ L w)) := by
  refine ⟨?_, ?_⟩
  · rw [(negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff]
    intro j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro h
    have cell : 2 ^ ℓ₀ * (j : ℕ) + h < 2 ^ (ℓ₀ + ℓ₁) := by
      have := Nat.mul_le_mul_left (2 ^ ℓ₀) (show (j : ℕ) + 1 ≤ 2 ^ ℓ₁ from j.isLt)
      have := h.isLt
      rw [pow_add]
      rw [mul_add, mul_one] at *
      omega
    have zero := hNC _ cell
    rw [freshNCTable, map_eq_zero_iff _ (algebraMap (ZMod q) E).injective,
      witnessCell_block w j h.isLt] at zero
    obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp zero
    have same : cells (w j) h = Nega.cf (ZMod q) (2 ^ ℓ₀) (w j) h := by
      rw [cells, dite_eq_left h.isLt]
    rw [← same, sub_eq_zero.mp hx]
    refine (cabs_intCast_le a).trans ?_
    rw [mem_Ioo] at ha
    omega
  · refine (cs.inst_sat_iff P x (decodeLane_zero crT (L.toLayoutBase 7 q) w)).mp fun y => ?_
    have zero := hCCS _ (binEquiv (ℓ₀ + ℓ₁) y).isLt
    rw [freshCCSTable, dite_eq_left (binEquiv (ℓ₀ + ℓ₁) y).isLt, Fin.eta, Equiv.symm_apply_apply,
      map_eq_zero_iff _ (algebraMap (ZMod q) E).injective] at zero
    exact zero

theorem mle_freshRow (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)) (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin s) :
    mle (List.ofFn r) (fun i => ι (freshRow cs P x L w l i)) =
      (∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT (L.toLayoutBase 7 q) (cs.priv P) l 1 w y) 0)) +
        cs.pubEval P x l r := by
  rw [← sum_cube_eq_mle]
  simp only [freshRow_binEquiv]
  have inst := cs.eval_mle_inst (E := E) P x (decodeLane_zero crT (L.toLayoutBase 7 q) w) l r
  rw [eval_mle_eq_sum, eval_mle_eq_sum] at inst
  rw [freshZ, inst]
  congr 1
  refine sum_congr rfl fun y _ => ?_
  rw [cells_eq_coeff _ (pow_pos two_pos _), ct_laneRowVal]

variable {κ n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (Ls : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (css : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

theorem freshCheck_truth (st : Statement (params (E := E) A Ls css bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (params A Ls css bound table lookups rowVars layout) st W)
    (c : Fin n) (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (hL : Ls c = L)
    (hcs : css c = cs.priv P) (cm : Fin κ → NegaQ q (2 ^ ℓ₀)) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (value : E) (check : FreshCheck b cs P x cm α γ r value (st c)) :
    A *ᵥ sliceWitness W (layout.witness c) = cm ∧
      value = combTruth (ℓ₀ + ℓ₁) (freshTables cs P x L (sliceWitness W (layout.witness c)) α)
        (freshComb cs b γ) (List.ofFn r) := by
  obtain ⟨commit, point, final⟩ := check
  obtain ⟨hcm, hK, hA⟩ := claim_rings A Ls css bound table lookups rowVars layout st W holds c r point
  refine ⟨funext fun e => eq_of_cells fun l lane => (hcm e e.isLt l lane).trans
    (commit e e.isLt l lane), ?_⟩
  rw [freshTruth_final, final]
  have lanes : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
  have hw : (st c).evalK 0 = mle (List.ofFn r)
      (fun i => ι (witnessCell (sliceWitness (lv := ℓ₀) (ℓ₁ := ℓ₁) W (layout.witness c)) i)) := by
    rw [hK 0 lanes, mle_witnessCell]
  have hrow : ∀ l : Fin s, (st c).evalA l 0 + colWeight (cs.priv P) r l (fun _ => false) +
      cs.pubEval P x l r = mle (List.ofFn r)
        (fun i => ι (freshRow cs P x L (sliceWitness (lv := ℓ₀) (ℓ₁ := ℓ₁) W (layout.witness c)) l
          i)) := fun l => by
    rw [mle_freshRow]
    have ring := hA 1 l 0 lanes
    rw [cells_one_zero, map_one, mul_one, hcs, hL] at ring
    rw [ring]
  rw [hw]
  simp only [hrow]
end Tables

end ProtogaLattice.Exec.Compress.Lane.Seven
