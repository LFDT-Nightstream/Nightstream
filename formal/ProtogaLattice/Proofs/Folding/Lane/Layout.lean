import ProtogaLattice.Spec.CCS.Encoding.Coeff
import ProtogaLattice.Implementation.Folding.Stack.Twist

/-!
# DR-030: the hybrid layout, a witness's lanes decoded into its columns

Decision record: `paper/decisions/DR-030-hybrid-encoding.md`, sections 1 and 2. It replaces
DR-010's decoding of one ring element per column read with `θ` (`Spec.CCS.Encoding.Coeff`).

Setting as in `Spec.CCS.Encoding.Coeff`: `K = ℤ_q`, a ring `R` with a coefficient representation
`cr : CoeffRep q R D`, and a CCS over `K` with columns `{0,1}^{ℓz}`, of which column `0` is the
constant. A lane is one coefficient of one ring element of the witness `w ∈ R^m`, coefficient `t`
of `w_k`, written `cf(w_k)_t`.

* `Layout q ℓz m D` gives a weight `G(c, k, t)` to every column and lane. `decodeLane G w` is the
  decoding `z = G · cf(w)`: `z_0 = 1`, and `z_c = ∑_k ∑_t G(c, k, t) cf(w_k)_t` for `c ≠ 0`.
* `SpanLayout` is a well-formed layout. Column `c` holds `width c` balanced-ternary digits, digit
  `i` on the lane `lane ⟨c, i⟩` with weight `3^i`, and no lane holds two digits. DR-030's three
  kinds are spans: a column of `−1, 0, 1` has width `1`, a narrow column at most `36` lanes, and a
  field value `41` lanes (DR-033, item 4). `decodeLane_span`:
  `z_c = ∑_i 3^i cf(lane ⟨c, i⟩)`.
* `exists_encodeLane`: a field vector whose columns in `S` fit their spans,
  `|z_c| ≤ ∑_{i < width c} 3^i`, is decoded on `S` from a witness with coefficients in
  `{−1, 0, 1}`, its columns' balanced-ternary digits on their lanes and `0` on every other lane. A
  column of `D'` lanes or more fits every value when `q/2 ≤ ∑_{i<D'} 3^i` (`fits_of_le`), so a
  field value's `41` lanes fit it at v1.
* `CCSFreshRelLane`: the commitment opens to a witness of norm at most `B` whose decoding, with
  `z_P = x`, satisfies the CCS. `exists_ccsFreshLane`: every solution with `z_0 = 1`, `z_P = x`
  and its private columns fitting their spans is a fresh input with bound `1`.
* `laneEntry` is the ring entry of matrix `l` at row `y` on element `k`,
  `tw(∑_{c ≠ 0} M_l(y, c) G(c, k, ·))` for a ring twist `rt` (`Implementation.Folding.Stack.Twist`), and
  `laneRowVal l u w y = M_l(y, 0) u + ∑_k entry(l, y, k) w_k` is row `y`'s ring value with the
  slack `u`, linear in `(u, w)`. `ct_laneRowVal`, the twist's identity:
  `ct(laneRowVal l 1 w y) = (M_l z)_y` for `z = decodeLane G w`. So a matrix reads the witness only
  through public ring entries, and every claim is read through `ct` (DR-030, section 2).
-/

namespace ProtogaLattice.Protocols

open Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

/-- A layout: the weight `G(c, k, t)` of coefficient `t` of ring element `k` in column `c`. -/
abbrev Layout (q ℓz m D : ℕ) : Type :=
  (Fin ℓz → Bool) → Fin m → Fin D → ZMod q

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {ℓz m : ℕ}

/-! ## The decoding -/

/-- The decoding `z = G · cf(w)`: `z_0 = 1`, and `z_c = ∑_k ∑_t G(c, k, t) cf(w_k)_t`. -/
noncomputable def decodeLane (G : Layout q ℓz m D) (w : Fin m → R) (c : Fin ℓz → Bool) :
    ZMod q :=
  if c = (fun _ => false) then 1 else ∑ k, ∑ t, G c k t * (cr.rep (w k)).coeff t

theorem decodeLane_zero (G : Layout q ℓz m D) (w : Fin m → R) :
    decodeLane cr G w (fun _ => false) = 1 :=
  ite_eq_left rfl

theorem decodeLane_of_ne (G : Layout q ℓz m D) (w : Fin m → R) {c : Fin ℓz → Bool}
    (hc : c ≠ fun _ => false) :
    decodeLane cr G w c = ∑ k, ∑ t, G c k t * (cr.rep (w k)).coeff t :=
  ite_eq_right hc

/-- A well-formed layout: column `c` holds `width c` balanced-ternary digits, digit `i` on the
lane `lane ⟨c, i⟩ = (k, t)`, coefficient `t` of element `k`, and no lane holds two digits. -/
structure SpanLayout (ℓz m D : ℕ) where
  width : (Fin ℓz → Bool) → ℕ
  lane : (Σ c : Fin ℓz → Bool, Fin (width c)) → Fin m × Fin D
  lane_injective : Function.Injective lane

namespace SpanLayout

variable (L : SpanLayout ℓz m D)

/-- The weights of a span layout: `3^i` on the lane of digit `i` of column `c`, and `0` on every
other lane. -/
def toLayout (q : ℕ) : Layout q ℓz m D :=
  fun c k t => ∑ i : Fin (L.width c), if L.lane ⟨c, i⟩ = (k, t) then 3 ^ (i : ℕ) else 0

/-- `z_c = ∑_i 3^i cf(lane ⟨c, i⟩)`: a column is its digits' balanced-ternary value. -/
theorem decodeLane_span (w : Fin m → R) {c : Fin ℓz → Bool} (hc : c ≠ fun _ => false) :
    decodeLane cr (L.toLayout q) w c = ∑ i : Fin (L.width c),
      3 ^ (i : ℕ) * (cr.rep (w (L.lane ⟨c, i⟩).1)).coeff (L.lane ⟨c, i⟩).2 := by
  rw [decodeLane_of_ne cr _ w hc]
  simp only [toLayout, sum_mul, ite_mul, zero_mul]
  rw [← Fintype.sum_prod_type' (f := fun k t => ∑ i : Fin (L.width c),
    if L.lane ⟨c, i⟩ = (k, t) then 3 ^ (i : ℕ) * (cr.rep (w k)).coeff t else 0), sum_comm]
  refine sum_congr rfl fun i _ => ?_
  rw [sum_eq_single (L.lane ⟨c, i⟩) (fun p _ hp => ite_eq_right fun h => hp (h.symm.trans rfl))
    (fun h => absurd (mem_univ _) h), ite_eq_left rfl]

/-- A column of at least `D'` lanes fits every value when `q/2 ≤ ∑_{i<D'} 3^i`. -/
theorem fits_of_le [NeZero q] {D' w : ℕ} (hq : q / 2 ≤ ∑ i ∈ range D', 3 ^ i) (hw : D' ≤ w)
    (a : ZMod q) : a.valMinAbs.natAbs ≤ ∑ i ∈ range w, 3 ^ i :=
  (ZMod.natAbs_valMinAbs_le a).trans (hq.trans (sum_le_sum_of_subset (range_subset_range.mpr hw)))

/-- Every field vector whose columns in `S` fit their spans is decoded on `S` from a witness with
coefficients in `{−1, 0, 1}`: each column's balanced-ternary digits on its lanes, and `0` on every
other lane. -/
theorem exists_encodeLane [NeZero q] {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (S : Finset (Fin ℓz → Bool)) (z : (Fin ℓz → Bool) → ZMod q)
    (hz : ∀ c ∈ S, (z c).valMinAbs.natAbs ≤ ∑ i ∈ range (L.width c), 3 ^ i) :
    ∃ w : Fin m → R, N.vecNorm w ≤ 1 ∧ ∀ c ∈ S, ∑ i : Fin (L.width c),
      3 ^ (i : ℕ) * (cr.rep (w (L.lane ⟨c, i⟩).1)).coeff (L.lane ⟨c, i⟩).2 = z c := by
  classical
  have hdig : ∀ c, ∃ d : Fin (L.width c) → ℤ, (∀ j, |d j| ≤ 1) ∧
      (c ∈ S → (z c).valMinAbs = ∑ j : Fin (L.width c), (3 : ℤ) ^ (j : ℕ) * d j) := fun c => by
    by_cases hc : c ∈ S
    · obtain ⟨d, hd, he⟩ := Int.exists_balancedDigits (Bs := 3) (Bd := 1) (by norm_num)
        (by norm_num) (s := L.width c) (x := (z c).valMinAbs) (by
          rw [Int.abs_eq_natAbs, Nat.cast_one, one_mul]
          exact_mod_cast hz c hc)
      exact ⟨d, fun j => by exact_mod_cast hd j, fun _ => he⟩
    · exact ⟨0, fun _ => by simp, fun h => absurd h hc⟩
  choose d hd hsum using hdig
  set v : Fin m × Fin D → ℤ := fun p =>
    if h : ∃ x, L.lane x = p then d h.choose.1 h.choose.2 else 0 with hvdef
  have hv : ∀ x, v (L.lane x) = d x.1 x.2 := fun x => by
    have h : ∃ y, L.lane y = L.lane x := ⟨x, rfl⟩
    rw [hvdef]
    simp only [dite_eq_left h]
    rw [L.lane_injective h.choose_spec]
  have hv1 : ∀ p, |v p| ≤ 1 := fun p => by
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
    have h : ((v (k, t)).natAbs : ℤ) ≤ 1 := by
      rw [Int.natCast_natAbs]
      exact hv1 _
    exact_mod_cast h
  · simp only [hcf, Prod.mk.eta, hv]
    conv_rhs => rw [← ZMod.coe_valMinAbs (z c), hsum c hc]
    push_cast
    rfl

end SpanLayout

/-! ## The fresh relation -/

variable {ℓn s κ : ℕ} [Fact q.Prime]

/-- The fresh relation over `R` with the layout `G`: `A w = cm`, `‖w‖ ≤ B`, and the decoding
`z = G · cf(w)` with its public columns replaced by `x` satisfies the CCS over `ℤ_q`. -/
def CCSFreshRelLane (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (G : Layout q ℓz m D)
    (cs : FieldCCS (ZMod q) ℓn ℓz s) (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (B : ℕ) (cm : Fin κ → R) (w : Fin m → R) : Prop :=
  A *ᵥ w = cm ∧ N.vecNorm w ≤ B ∧ cs.Sat (pubSubst P x (decodeLane cr G w))

/-- Every solution `z` of the CCS with `z_0 = 1`, `z_P = x` and its private columns fitting their
spans is the decoding of a fresh input with bound `1`. -/
theorem exists_ccsFreshLane [NeZero q] {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (L : SpanLayout ℓz m D) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓn ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) {z : (Fin ℓz → Bool) → ZMod q}
    (hz : z (fun _ => false) = 1) (hx : ∀ c ∈ P, z c = x c) (hsat : cs.Sat z)
    (hfit : ∀ c, c ∉ P → c ≠ (fun _ => false) →
      (z c).valMinAbs.natAbs ≤ ∑ i ∈ range (L.width c), 3 ^ i) :
    ∃ w, pubSubst P x (decodeLane cr (L.toLayout q) w) = z ∧
      CCSFreshRelLane cr N A (L.toLayout q) cs P x 1 (A *ᵥ w) w := by
  classical
  obtain ⟨w, hn, hd⟩ := L.exists_encodeLane cr hN (univ.filter fun c => c ∉ P ∧ c ≠ fun _ => false)
    z fun c hc => by
      rw [mem_filter] at hc
      exact hfit c hc.2.1 hc.2.2
  have he : pubSubst P x (decodeLane cr (L.toLayout q) w) = z := funext fun c => by
    unfold pubSubst
    split_ifs with hc
    · exact (hx c hc).symm
    · by_cases h0 : c = fun _ => false
      · subst h0
        rw [decodeLane_zero, hz]
      · rw [L.decodeLane_span cr w h0]
        exact hd c (mem_filter.mpr ⟨mem_univ _, hc, h0⟩)
  exact ⟨w, he, rfl, hn, he ▸ hsat⟩

/-! ## Claims with ring entries -/

variable {cr} (rt : RingTwist cr)

/-- The ring entry of matrix `l` at row `y` on element `k`:
`tw(∑_{c ≠ 0} M_l(y, c) G(c, k, ·))`. -/
noncomputable def laneEntry (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (y : Fin ℓn → Bool) (k : Fin m) : R :=
  rt.tw fun t => ∑ c, (if c = (fun _ => false) then 0 else cs.M l y c) * G c k t

/-- Row `y`'s ring value for matrix `l` with the slack `u`:
`M_l(y, 0) u + ∑_k entry(l, y, k) w_k`. -/
noncomputable def laneRowVal (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (u : R) (w : Fin m → R) (y : Fin ℓn → Bool) : R :=
  algebraMap (ZMod q) R (cs.M l y fun _ => false) * u + ∑ k, laneEntry rt G cs l y k * w k

theorem laneRowVal_add (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (u u' : R) (w w' : Fin m → R) (y : Fin ℓn → Bool) :
    laneRowVal rt G cs l (u + u') (w + w') y =
      laneRowVal rt G cs l u w y + laneRowVal rt G cs l u' w' y := by
  simp only [laneRowVal, Pi.add_apply,
    mul_add, sum_add_distrib]
  ring

theorem laneRowVal_smul (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (c u : R) (w : Fin m → R) (y : Fin ℓn → Bool) :
    laneRowVal rt G cs l (c * u) (c • w) y = c * laneRowVal rt G cs l u w y := by
  simp only [laneRowVal, Pi.smul_apply, smul_eq_mul, mul_add, mul_sum]
  congr 1
  · ring
  · exact sum_congr rfl fun k _ => by ring

theorem laneRowVal_zero (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (y : Fin ℓn → Bool) : laneRowVal rt G cs l (0 : R) 0 y = 0 := by
  simp only [laneRowVal, mul_zero, Pi.zero_apply, sum_const_zero, add_zero]

/-- The twist's identity: `ct(laneRowVal l 1 w y) = (M_l z)_y` for the decoding `z = G · cf(w)`. -/
theorem ct_laneRowVal (G : Layout q ℓz m D) (cs : FieldCCS (ZMod q) ℓn ℓz s) (l : Fin s)
    (w : Fin m → R) (y : Fin ℓn → Bool) :
    (cr.rep (laneRowVal rt G cs l 1 w y)).coeff 0 = cs.mulVec l (decodeLane cr G w) y := by
  have hc : ∀ c, cs.M l y c * decodeLane cr G w c =
      (if c = (fun _ => false) then cs.M l y c else 0) +
        (if c = (fun _ => false) then 0 else cs.M l y c) *
          ∑ k, ∑ t, G c k t * (cr.rep (w k)).coeff t := fun c => by
    by_cases h : c = fun _ => false
    · rw [ite_eq_left h, ite_eq_left h, h, decodeLane_zero]
      ring
    · rw [ite_eq_right h, ite_eq_right h, decodeLane_of_ne cr G w h]
      ring
  rw [laneRowVal, map_add, cr.rep_algebraMap_mul, cr.rep_one, map_sum, Polynomial.coeff_add,
    Polynomial.finsetSum_coeff, AddMonoidAlgebra.coeff_smul_apply, AddMonoidAlgebra.coeff_one_zero,
    smul_eq_mul, mul_one, FieldCCS.mulVec]
  simp only [hc, sum_add_distrib, sum_ite_eq', mem_univ, ite_true, laneEntry, rt.ct_tw_mul,
    sum_mul, mul_sum, mul_assoc]
  congr 1
  conv_lhs => enter [2, k]; rw [Finset.sum_comm]
  exact Finset.sum_comm

end ProtogaLattice.Protocols
