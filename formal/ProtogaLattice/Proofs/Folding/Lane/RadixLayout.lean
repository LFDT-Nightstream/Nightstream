import ProtogaLattice.Proofs.Folding.Lane.Layout
import ProtogaLattice.Spec.Parameters.Ring

/-!
# Balanced odd-radix spans and exact base-seven field width
-/

namespace ProtogaLattice.Protocols

open Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {ℓz m : ℕ}

namespace SpanLayout

variable (L : SpanLayout ℓz m D)

def toLayoutBase (radix q : ℕ) : Layout q ℓz m D :=
  fun c k t => ∑ i : Fin (L.width c), if L.lane ⟨c, i⟩ = (k, t) then (radix : ZMod q) ^ (i : ℕ) else 0

theorem toLayoutBase_three (q : ℕ) : L.toLayoutBase 3 q = L.toLayout q := by
  funext c k t
  unfold toLayoutBase toLayout
  push_cast
  rfl

theorem decodeLane_span_base (radix : ℕ) (w : Fin m → R) {c : Fin ℓz → Bool} (hc : c ≠ fun _ => false) :
    decodeLane cr (L.toLayoutBase radix q) w c = ∑ i : Fin (L.width c),
      (radix : ZMod q) ^ (i : ℕ) * (cr.rep (w (L.lane ⟨c, i⟩).1)).coeff (L.lane ⟨c, i⟩).2 := by
  rw [decodeLane_of_ne cr _ w hc]
  simp only [toLayoutBase, sum_mul, ite_mul, zero_mul]
  rw [← Fintype.sum_prod_type' (f := fun k t => ∑ i : Fin (L.width c),
    if L.lane ⟨c, i⟩ = (k, t) then (radix : ZMod q) ^ (i : ℕ) * (cr.rep (w k)).coeff t else 0), sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_eq_single (L.lane ⟨c, i⟩) (fun p _ hp => ite_eq_right fun h => hp (h.symm.trans rfl))
    (fun h => absurd (mem_univ _) h), ite_eq_left rfl]

theorem fits_of_le_base [NeZero q] {radix B : ℕ} {D' w : ℕ} (hq : q / 2 ≤ B * ∑ i ∈ range D', radix ^ i) (hw : D' ≤ w)
    (a : ZMod q) : a.valMinAbs.natAbs ≤ B * ∑ i ∈ range w, radix ^ i :=
  (ZMod.natAbs_valMinAbs_le a).trans (hq.trans (Nat.mul_le_mul_left _ (sum_le_sum_of_subset (range_subset_range.mpr hw))))

theorem exists_encodeLane_base [NeZero q] {N : NormModel R}
    {radix B : ℕ} (hr : radix = 2 * B + 1)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (S : Finset (Fin ℓz → Bool)) (z : (Fin ℓz → Bool) → ZMod q)
    (hz : ∀ c ∈ S, (z c).valMinAbs.natAbs ≤ B * ∑ i ∈ range (L.width c), radix ^ i) :
    ∃ w : Fin m → R, N.vecNorm w ≤ B ∧ ∀ c ∈ S, ∑ i : Fin (L.width c),
      (radix : ZMod q) ^ (i : ℕ) * (cr.rep (w (L.lane ⟨c, i⟩).1)).coeff (L.lane ⟨c, i⟩).2 = z c := by
  classical
  have hpos : 0 < radix := by rw [hr]; exact Nat.succ_pos _
  have hdig : ∀ c, ∃ d : Fin (L.width c) → ℤ, (∀ j, |d j| ≤ (B : ℤ)) ∧
      (c ∈ S → (z c).valMinAbs = ∑ j : Fin (L.width c), (radix : ℤ) ^ (j : ℕ) * d j) := fun c => by
    by_cases hc : c ∈ S
    · obtain ⟨d, hd, he⟩ := Int.exists_balancedDigits (Bs := radix) (Bd := B) hpos
        hr.le (s := L.width c) (x := (z c).valMinAbs) (by
          rw [Int.abs_eq_natAbs]
          exact_mod_cast hz c hc)
      exact ⟨d, hd, fun _ => he⟩
    · exact ⟨0, fun _ => by simp, fun h => absurd h hc⟩
  choose d hd hsum using hdig
  set v : Fin m × Fin D → ℤ := fun p =>
    if h : ∃ x, L.lane x = p then d h.choose.1 h.choose.2 else 0 with hvdef
  have hv : ∀ x, v (L.lane x) = d x.1 x.2 := fun x => by
    have h : ∃ y, L.lane y = L.lane x := ⟨x, rfl⟩
    rw [hvdef]
    simp only [dite_eq_left h]
    rw [L.lane_injective h.choose_spec]
  have hv1 : ∀ p, |v p| ≤ (B : ℤ) := fun p => by
    rw [hvdef]
    simp only
    split_ifs with h
    · exact hd _ _
    · simp
  have hcf : ∀ k (t : Fin D), (cr.rep (cr.ofCoeffs fun t => ((v (k, t) : ℤ) : ZMod q))).coeff t =
      ((v (k, t) : ℤ) : ZMod q) := fun k t => cr.coeff_rep_ofCoeffs _ t
  refine ⟨fun k => cr.ofCoeffs fun t => ((v (k, t) : ℤ) : ZMod q),
    N.vecNorm_le_iff.mpr fun k => (hN _ _).mpr fun t => ?_, fun c hc => ?_⟩
  · rw [hcf]
    refine (cabs_intCast_le _).trans ?_
    have h : ((v (k, t)).natAbs : ℤ) ≤ B := by
      rw [Int.natCast_natAbs]
      exact hv1 _
    exact_mod_cast h
  · simp only [hcf, Prod.mk.eta, hv]
    conv_rhs => rw [← ZMod.coe_valMinAbs (z c), hsum c hc]
    push_cast
    rfl

end SpanLayout

variable {ℓn s κ : ℕ} [Fact q.Prime]

theorem exists_ccsFreshLane_base [NeZero q] {N : NormModel R}
    {radix B : ℕ} (hr : radix = 2 * B + 1)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (L : SpanLayout ℓz m D) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓn ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) {z : (Fin ℓz → Bool) → ZMod q}
    (hz : z (fun _ => false) = 1) (hx : ∀ c ∈ P, z c = x c) (hsat : cs.Sat z)
    (hfit : ∀ c, c ∉ P → c ≠ (fun _ => false) →
      (z c).valMinAbs.natAbs ≤ B * ∑ i ∈ range (L.width c), radix ^ i) :
    ∃ w, pubSubst P x (decodeLane cr (L.toLayoutBase radix q) w) = z ∧
      CCSFreshRelLane cr N A (L.toLayoutBase radix q) cs P x B (A *ᵥ w) w := by
  classical
  obtain ⟨w, hn, hd⟩ := L.exists_encodeLane_base cr hr hN (univ.filter fun c => c ∉ P ∧ c ≠ fun _ => false)
    z fun c hc => by
      rw [mem_filter] at hc
      exact hfit c hc.2.1 hc.2.2
  have he : pubSubst P x (decodeLane cr (L.toLayoutBase radix q) w) = z := funext fun c => by
    unfold pubSubst
    split_ifs with hc
    · exact (hx c hc).symm
    · by_cases h0 : c = fun _ => false
      · subst h0
        rw [decodeLane_zero, hz]
      · rw [L.decodeLane_span_base cr radix w h0]
        exact hd c (mem_filter.mpr ⟨mem_univ _, hc, h0⟩)
  exact ⟨w, he, rfl, hn, he ▸ hsat⟩

theorem modulus_lt_seven_pow_23 : Params.v1Modulus < 7 ^ 23 := by decide

theorem seven_pow_22_lt_modulus : 7 ^ 22 < Params.v1Modulus := by decide

theorem base_seven_reach_23 :
    (Params.v1Modulus - 1) / 2 ≤ 3 * ∑ i ∈ range 23, 7 ^ i := by
  norm_num [sum_range_succ, Params.v1Modulus_eq]

theorem base_seven_short_22 :
    3 * ∑ i ∈ range 22, 7 ^ i < (Params.v1Modulus - 1) / 2 := by
  norm_num [sum_range_succ, Params.v1Modulus_eq]

end ProtogaLattice.Protocols
