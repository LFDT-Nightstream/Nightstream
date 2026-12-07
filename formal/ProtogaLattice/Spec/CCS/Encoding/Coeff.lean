import ProtogaLattice.Spec.CCS.Encoding.Public
import ProtogaLattice.Proofs.Folding.Range.Coeff
import PGLToMathlib.Data.Int.Digits

/-!
# DR-010: a CCS over `ℤ_q` on a committed digit witness

Decision records: `paper/decisions/DR-010-field-circuits-ccs-linearization.md`, items 1–4,
DR-012, `paper/decisions/DR-022-field-ring.md`, and
`paper/decisions/DR-014-public-state-linked-runs.md`, decision 3. Source: Cyclo's Sections 7.1–7.3
(`docs/Cyclo-Lightweight-Lattice-based-Folding-via-Partial-Range-Checks_2026-359.md`).

Setting as in `Proofs.Folding.Range.Coeff`: `K = ℤ_q`, a ring `R` with a coefficient representation
`cr : CoeffRep q R D`, a norm model whose norm is the largest centred coefficient, an extension `E`
of `K` with basis `bE`, and the application, a CCS over `K` (`FieldCCS`) with columns
`{0,1}^{ℓz}`, of which column `0` is the constant. The fresh witness `w ∈ R^m` has one ring element
per value: value `b` is `w_{pos b}`, for `pos : {0,1}^{ℓz} ≃ Fin m`, read with Cyclo's `θ_3`.
The columns in `P` are public, with values `x` the verifier knows (`Spec.CCS.Encoding.Public`).

* `thetaCoeff cr` is Cyclo's `θ_3`, `x ↦ rep(x)(3)`, linear over `K` but not a ring map.
* `ringValCoeff pos w b` is value `b` in the ring: `1` for the constant column, and `w_{pos b}`
  otherwise. `decodeCoeff cr pos w b = θ(ringValCoeff pos w b)` is the field value, so value
  `b ≠ 0` is `θ(w_{pos b})` (`decodeCoeff_of_ne`).
* `ringValPolyCoeff pos b` is the ring value as a polynomial in `w`, of degree at most `1`, and
  `claimValCoeff y = ∑_a θ(y_a) e_a` is the field value of a claim sent as `ν` ring elements. This
  is where `θ`'s linearity replaces the ring's multiplication. DR-015's merged front end reads its
  claims this way (`Spec.Folding.Merged.FrontEnd`).
* `CCSFreshRelCoeff`: the commitment opens to a witness of norm at most `B` whose decoded `z`, with
  `z_P = x` (`pubSubst`), satisfies the CCS. The witness's public slots are read by no row.
* `exists_encodeCoeff`: every field vector with `z_0 = 1` is decoded from a witness with
  coefficients in `{−1, 0, 1}`, the balanced ternary digits of the centred values, when
  `q/2 ≤ ∑_{i<D} 3^i`, so every solution of the CCS with `z_P = x` is a fresh input
  (`exists_ccsFreshCoeff`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)

/-! ## `θ` and the decoding -/

/-- Cyclo's `θ_3`: `x ↦ rep(x)(3)`, linear over `ℤ_q`. -/
noncomputable def thetaCoeff : R →ₗ[ZMod q] ZMod q :=
  (Polynomial.leval (3 : ZMod q)).comp cr.rep

theorem thetaCoeff_apply (x : R) : thetaCoeff cr x = (cr.rep x).eval 3 :=
  rfl

theorem thetaCoeff_algebraMap_mul (c : ZMod q) (x : R) :
    thetaCoeff cr (algebraMap (ZMod q) R c * x) = c * thetaCoeff cr x := by
  rw [thetaCoeff_apply, thetaCoeff_apply, cr.rep_algebraMap_mul, Polynomial.eval_smul, smul_eq_mul]

theorem thetaCoeff_one : thetaCoeff cr (1 : R) = 1 := by
  rw [thetaCoeff_apply, cr.rep_one, Polynomial.eval_one]

variable {ℓz m : ℕ} (pos : (Fin ℓz → Bool) ≃ Fin m)

/-- Value `b` in the ring: `1` for the constant column, and `w_{pos b}` otherwise. -/
noncomputable def ringValCoeff (w : Fin m → R) (b : Fin ℓz → Bool) : R :=
  if b = fun _ => false then 1 else w (pos b)

/-- The decoded field value `z_b = θ(w'_b)`. -/
noncomputable def decodeCoeff (w : Fin m → R) (b : Fin ℓz → Bool) : ZMod q :=
  thetaCoeff cr (ringValCoeff pos w b)

theorem decodeCoeff_zero (w : Fin m → R) : decodeCoeff cr pos w (fun _ => false) = 1 := by
  rw [decodeCoeff, ringValCoeff, ite_eq_left rfl, thetaCoeff_one]

theorem decodeCoeff_of_ne (w : Fin m → R) {b : Fin ℓz → Bool} (hb : b ≠ fun _ => false) :
    decodeCoeff cr pos w b = thetaCoeff cr (w (pos b)) := by
  rw [decodeCoeff, ringValCoeff, ite_eq_right hb]

/-- `θ(x) = ∑_{t<D} rep(x)_t 3^t`. -/
theorem thetaCoeff_eq_sum (x : R) :
    thetaCoeff cr x = ∑ t : Fin D, (cr.rep x).coeff t * 3 ^ (t : ℕ) := by
  rw [thetaCoeff_apply]
  conv_lhs => rw [(cr.rep x).as_sum_range' D (cr.natDegree_lt x)]
  rw [Polynomial.eval_finsetSum, ← Fin.sum_univ_eq_sum_range
    (fun i => Polynomial.eval 3 (Polynomial.monomial i ((cr.rep x).coeff i)))]
  exact sum_congr rfl fun t _ => by rw [Polynomial.eval_monomial]

variable {N : NormModel R}

/-- Every field vector with `z_0 = 1` is the decoding of a witness with coefficients in
`{−1, 0, 1}` when `q/2 ≤ ∑_{i<D} 3^i`: each centred value has `D` balanced ternary digits, the
coefficients of its ring element (DR-010 item 2). -/
theorem exists_encodeCoeff [NeZero q] (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (hq : q / 2 ≤ ∑ i ∈ range D, 3 ^ i) (z : (Fin ℓz → Bool) → ZMod q)
    (hz : z (fun _ => false) = 1) :
    ∃ w : Fin m → R, N.vecNorm w ≤ 1 ∧ decodeCoeff cr pos w = z := by
  have hdig : ∀ b, ∃ d : Fin D → ℤ, (∀ j, |d j| ≤ 1) ∧
      (z b).valMinAbs = ∑ j : Fin D, (3 : ℤ) ^ (j : ℕ) * d j := fun b => by
    have hle : (z b).valMinAbs.natAbs ≤ ∑ i ∈ range D, 3 ^ i :=
      (ZMod.natAbs_valMinAbs_le (z b)).trans hq
    obtain ⟨d, hd, he⟩ := Int.exists_balancedDigits (Bs := 3) (Bd := 1) (by norm_num) (by norm_num)
      (s := D) (x := (z b).valMinAbs) (by
        rw [Int.abs_eq_natAbs, Nat.cast_one, one_mul]
        exact_mod_cast hle)
    exact ⟨d, fun j => by exact_mod_cast hd j, by exact_mod_cast he⟩
  choose d hd hsum using hdig
  have hcf : ∀ b (t : Fin D), (cr.rep (cr.ofCoeffs fun t => ((d b t : ℤ) : ZMod q))).coeff t =
      ((d b t : ℤ) : ZMod q) := fun b t => cr.coeff_rep_ofCoeffs _ t
  refine ⟨fun i => cr.ofCoeffs fun t => ((d (pos.symm i) t : ℤ) : ZMod q),
    N.vecNorm_le_iff.mpr fun i => (hN _ _).mpr fun t => ?_, funext fun b => ?_⟩
  · rw [hcf]
    refine (cabs_intCast_le _).trans ?_
    have h : ((d (pos.symm i) t).natAbs : ℤ) ≤ 1 := by
      rw [Int.natCast_natAbs]
      exact hd _ _
    exact_mod_cast h
  · by_cases hb : b = fun _ => false
    · subst hb
      rw [decodeCoeff_zero, hz]
    · rw [decodeCoeff_of_ne cr pos _ hb, Equiv.symm_apply_apply, thetaCoeff_eq_sum]
      simp only [hcf]
      conv_rhs => rw [← ZMod.coe_valMinAbs (z b), hsum b]
      push_cast
      exact sum_congr rfl fun t _ => mul_comm _ _

/-! ## The claim rows -/

variable {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  {ℓn s mx : ℕ}

variable [Fact q.Prime]

/-- The ring value as a polynomial in `w`: the constant `1` for the constant column. -/
noncomputable def ringValPolyCoeff (b : Fin ℓz → Bool) : MvPolynomial (Fin mx ⊕ Fin m) R :=
  if b = fun _ => false then 1 else X (Sum.inr (pos b))

theorem eval_ringValPolyCoeff (v : Fin mx → R) (w : Fin m → R) (b : Fin ℓz → Bool) :
    eval (Sum.elim v w) (ringValPolyCoeff (mx := mx) pos b) = ringValCoeff pos w b := by
  unfold ringValPolyCoeff ringValCoeff
  split_ifs <;> simp

theorem totalDegree_ringValPolyCoeff_le (b : Fin ℓz → Bool) :
    (ringValPolyCoeff (R := R) (mx := mx) pos b).totalDegree ≤ 1 := by
  unfold ringValPolyCoeff
  split_ifs
  · simp
  · exact MvPolynomial.totalDegree_X_le _

/-- The verifier's value of a claim from its `ν` ring elements: `∑_a θ(D_a) e_a ∈ E`. -/
noncomputable def claimValCoeff (y : Fin ν → R) : E :=
  ∑ a, thetaCoeff cr (y a) • bE a

/-! ## The fresh relation -/

variable {κ : ℕ}

/-- The fresh relation over `R`: `A w = t`, `‖w‖ ≤ B`, and the decoded `z` with its public
columns replaced by `x` satisfies the CCS over `ℤ_q`. -/
def CCSFreshRelCoeff (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓn ℓz s) (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (B : ℕ) (cm : Fin κ → R) (w : Fin m → R) : Prop :=
  A *ᵥ w = cm ∧ N.vecNorm w ≤ B ∧ cs.Sat (pubSubst P x (decodeCoeff cr pos w))

/-- Every solution `z` of the CCS with `z_0 = 1` and `z_P = x` is the decoding of a fresh input
with bound `1`. -/
theorem exists_ccsFreshCoeff
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    (hq : q / 2 ≤ ∑ i ∈ range D, 3 ^ i) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓn ℓz s) (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    {z : (Fin ℓz → Bool) → ZMod q}
    (hz : z (fun _ => false) = 1) (hx : ∀ c ∈ P, z c = x c) (hsat : cs.Sat z) :
    ∃ w, decodeCoeff cr pos w = z ∧ CCSFreshRelCoeff cr pos N A cs P x 1 (A *ᵥ w) w := by
  obtain ⟨w, hn, hd⟩ := exists_encodeCoeff cr pos hN hq z hz
  exact ⟨w, hd, rfl, hn, by rw [hd, pubSubst_of_eqOn hx]; exact hsat⟩

end ProtogaLattice.Protocols
