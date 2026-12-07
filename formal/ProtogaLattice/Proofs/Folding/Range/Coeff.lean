import ProtogaLattice.Proofs.Security.Oracle.RangeProof
import ProtogaLattice.Proofs.Folding.Range.Embed
import ProtogaLattice.Foundations.Norms.BasisNorm
import Mathlib.Algebra.Polynomial.Eval.SMul

/-!
# DR-003: Π_NC through the Neo embedding, as a folding range proof

Decision records: `paper/decisions/DR-003-range-proof-embedding.md`, items 1–5, DR-012, and
`paper/decisions/DR-022-field-ring.md`. Paper: Definition 7 (lines 334–342), Appendix C.2
(Π_NC, lines 996–1024) and line 1054 of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Setting: `K = ℤ_q` with `q` prime, a commutative `K`-algebra `R`, and an extension field `E` of
`K` with a `K`-basis `e_0, …, e_{ν−1}` (`bE`). `R` comes with

* a coefficient representation `CoeffRep q R D`: an injective `ℤ_q`-linear map `rep` onto
  polynomials of degree below `D`, with `rep 1 = 1`;
* a norm model whose norm is the largest centred coefficient of `rep x`;
* a `CtTwist E D` for the challenge field (`Proofs.Folding.Range.Embed`);
* a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` of the coefficients with `D ≤ M`, zero-padded.

v1's ring `ℤ_q[X]/(X^64 + 1)` with `M = 64` is the instance of `Proofs.Folding.Range.Nega`.

A fresh witness `w ∈ R^m` is indexed by `pos : {0,1}^{ℓ₁} ≃ Fin m` (DR-003 item 1). The range proof
runs Π_NC on `cf(w)` with challenges `(α, γ, r')` in `E`. After the sumcheck the prover sends `ν`
ring elements `ŷ_a ∈ R`. The verifier lifts them to `ŷ = ∑_a e_a ŷ_a ∈ E[X]` (`liftECoeff`),
derives `y' = ct(tw(ê(r'_lo)) · ŷ)` and runs step 4 (DR-003 item 2). Its output is
`x_RP = (r'_hi in coordinates, ŷ_0, …, ŷ_{ν−1})`, `ν ℓ₁ + ν` entries of `R` (`ncX`), and `f_RP` has
one row per `a < ν` (DR-003 item 3): `f_RP,a(x_RP, w) = ŷ_a − ∑_j E_{j,a}(r'_hi) w_{pos j}`. Here
`E_{j,a}` is the polynomial in the coordinates of `r'_hi` that gives the `a`-th coordinate of
`eq(r'_hi, j) ∈ E` (`eqCoordPoly`). Its coefficients are coordinates of products of basis elements,
and its degree is `ℓ₁`, so `deg f_RP ≤ ℓ₁ + 1` (`totalDegree_ncFRP_le`, DR-003 item 4).

* `liftECoeff_eq_ringEval` splits the claim over `E[X]` into `ν` rows over `R`, and
  `liftECoeff_eq_ringEval_iff` adds the converse, so the rows say exactly what the claim says.
* `ncCoeff_complete`: for `‖w‖ ≤ b − 1` the honest prover passes on every path and the rows
  vanish.
* `ncCoeff_sound`: with `1 ≤ b` and `2b < |S|`, an opening that satisfies the rows on every path of
  `S^{ℓ₀+ℓ₁} × S × S^{ℓ₀+ℓ₁}` has `‖w̄‖ ≤ b − 1` (DR-003 item 5), whatever its relaxed bound and
  slack.
* `ncCoeffRangeProof` packages these as a `FoldingRangeProof` for `Ξ_{f,n,b−1}`, for every `f`,
  `A`, `B_ext` and `ϱ`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Rows

/-! ## The instance part `x_RP` and the rows `f_RP`

These depend only on `R` as a `ℤ_q`-algebra. -/

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {E : Type*} [Field E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m : ℕ}

/-- The position in `x_RP` of the coordinate `a` of `r_hi,s`. -/
def rIdx (s : Fin ℓ₁) (a : Fin ν) : Fin (ℓ₁ * ν + ν) :=
  Fin.castAdd ν (finProdFinEquiv (s, a))

/-- The position in `x_RP` of `ŷ_a`. -/
def yIdx (a : Fin ν) : Fin (ℓ₁ * ν + ν) :=
  Fin.natAdd (ℓ₁ * ν) a

/-- `x_RP = (coord_a(r_hi,s))_{s,a}` followed by `ŷ_0, …, ŷ_{ν−1}`, as elements of `R`. -/
noncomputable def ncX (r₁ : Fin ℓ₁ → E) (y : Fin ν → R) : Fin (ℓ₁ * ν + ν) → R :=
  Fin.append (fun i => algebraMap (ZMod q) (R)
    (bE.repr (r₁ (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2)) y

theorem ncX_rIdx (r₁ : Fin ℓ₁ → E) (y : Fin ν → R) (s : Fin ℓ₁) (a : Fin ν) :
    ncX bE r₁ y (rIdx s a) = algebraMap (ZMod q) (R) (bE.repr (r₁ s) a) := by
  rw [ncX, rIdx, Fin.append_left, Equiv.symm_apply_apply]

theorem ncX_yIdx (r₁ : Fin ℓ₁ → E) (y : Fin ν → R) (a : Fin ν) :
    ncX bE r₁ y (yIdx a) = y a := by
  rw [ncX, yIdx, Fin.append_right]

/-- `E_{j,a}` in any layout: the polynomial in the variables `idx s b`, the coordinates of a point
`r ∈ E^ℓ`, that is the `a`-th coordinate of `eq(r, j) = ∏_s (r_s if j_s, else 1 − r_s)`, by
expanding each factor in the basis. -/
noncomputable def eqCoordAt {σ : Type*} {ℓ : ℕ} (idx : Fin ℓ → Fin ν → σ) (j : Fin ℓ → Bool)
    (a : Fin ν) : MvPolynomial σ (R) :=
  ∑ β : Fin ℓ → Fin ν, C (algebraMap (ZMod q) (R) (bE.repr (∏ s, bE (β s)) a)) *
    ∏ s, (if j s then X (idx s (β s))
      else C (algebraMap (ZMod q) (R) (bE.repr 1 (β s))) - X (idx s (β s)))

/-- `E_{j,a}` for `r_hi`, in the layout of `x_RP`. -/
noncomputable def eqCoordPoly (j : Fin ℓ₁ → Bool) (a : Fin ν) :
    MvPolynomial (Fin (ℓ₁ * ν + ν) ⊕ Fin m) (R) :=
  eqCoordAt bE (fun s b => Sum.inl (rIdx s b)) j a

/-- DR-003 item 3: `f_RP,a(x_RP, w) = ŷ_a − ∑_j E_{j,a}(r_hi) w_{pos j}`. -/
noncomputable def ncFRP (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (a : Fin ν) :
    MvPolynomial (Fin (ℓ₁ * ν + ν) ⊕ Fin m) (R) :=
  X (Sum.inl (yIdx a)) - ∑ j, eqCoordPoly bE j a * X (Sum.inr (pos j))

/-- `coord_a(∏_s g_s) = ∑_β coord_a(∏_s e_{β_s}) ∏_s coord_{β_s}(g_s)`. -/
theorem repr_prod (g : Fin ℓ₁ → E) (a : Fin ν) :
    bE.repr (∏ s, g s) a =
      ∑ β : Fin ℓ₁ → Fin ν, bE.repr (∏ s, bE (β s)) a * ∏ s, bE.repr (g s) (β s) := by
  have hg : ∏ s, g s = ∑ β : Fin ℓ₁ → Fin ν, (∏ s, bE.repr (g s) (β s)) • ∏ s, bE (β s) := by
    conv_lhs => rw [show g = fun s => ∑ b, bE.repr (g s) b • bE b from
      funext fun s => (bE.sum_repr (g s)).symm]
    rw [Fintype.prod_sum]
    exact sum_congr rfl fun β _ => prod_smul _ _ _
  rw [hg, map_sum, Finsupp.coe_finsetSum, Finset.sum_apply]
  exact sum_congr rfl fun β _ => by rw [map_smul, Finsupp.smul_apply, smul_eq_mul, mul_comm]

theorem eval_eqCoordAt {σ : Type*} {ℓ : ℕ} (idx : Fin ℓ → Fin ν → σ) (v : σ → R)
    (r : Fin ℓ → E) (hv : ∀ s b, v (idx s b) = algebraMap (ZMod q) (R) (bE.repr (r s) b))
    (j : Fin ℓ → Bool) (a : Fin ν) :
    eval v (eqCoordAt bE idx j a) =
      algebraMap (ZMod q) (R) (bE.repr (eqVal (cube j) r) a) := by
  have hfac : ∀ (s : Fin ℓ) (b : Fin ν),
      eval v (if j s then X (idx s b)
        else C (algebraMap (ZMod q) (R) (bE.repr 1 b)) - X (idx s b)) =
      algebraMap (ZMod q) (R) (bE.repr (if j s then r s else 1 - r s) b) := fun s b => by
    split_ifs <;> simp [hv]
  rw [eqVal_cube, repr_prod, map_sum, eqCoordAt, map_sum]
  refine sum_congr rfl fun β _ => ?_
  rw [eval_mul, eval_C, map_mul, map_prod (eval _), map_prod (algebraMap (ZMod q) (R))]
  exact congrArg _ (prod_congr rfl fun s _ => hfac s (β s))

theorem eval_eqCoordPoly (r₁ : Fin ℓ₁ → E) (y : Fin ν → R) (w : Fin m → R)
    (j : Fin ℓ₁ → Bool) (a : Fin ν) :
    eval (Sum.elim (ncX bE r₁ y) w) (eqCoordPoly bE (m := m) j a) =
      algebraMap (ZMod q) (R) (bE.repr (eqVal (cube j) r₁) a) :=
  eval_eqCoordAt bE _ _ r₁ (fun s b => by simp [ncX_rIdx]) j a

theorem totalDegree_eqCoordAt_le {σ : Type*} {ℓ : ℕ} (idx : Fin ℓ → Fin ν → σ)
    (j : Fin ℓ → Bool) (a : Fin ν) : (eqCoordAt (R := R) bE idx j a).totalDegree ≤ ℓ := by
  have hlin : ∀ (s : Fin ℓ) (b : Fin ν),
      (if j s then X (idx s b)
        else C (algebraMap (ZMod q) (R) (bE.repr 1 b)) - X (idx s b) :
          MvPolynomial σ (R)).totalDegree ≤ 1 := fun s b => by
    split_ifs
    · exact MvPolynomial.totalDegree_X_le _
    · exact (totalDegree_sub _ _).trans (max_le (by simp) (MvPolynomial.totalDegree_X_le _))
  refine totalDegree_finsetSum_le fun β _ => (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  refine (totalDegree_finsetProd _ _).trans ?_
  calc ∑ s, (if j s then X (idx s (β s))
        else C (algebraMap (ZMod q) (R) (bE.repr 1 (β s))) - X (idx s (β s)) :
          MvPolynomial σ (R)).totalDegree
      ≤ ∑ _s : Fin ℓ, 1 := sum_le_sum fun s _ => hlin s (β s)
    _ = ℓ := by simp

theorem eval_ncFRP (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (r₁ : Fin ℓ₁ → E) (y : Fin ν → R)
    (w : Fin m → R) (a : Fin ν) :
    eval (Sum.elim (ncX bE r₁ y) w) (ncFRP bE pos a) =
      y a - ∑ j, algebraMap (ZMod q) (R) (bE.repr (eqVal (cube j) r₁) a) * w (pos j) := by
  simp only [ncFRP, map_sub, map_sum, eval_mul, eval_X, Sum.elim_inl, Sum.elim_inr, ncX_yIdx,
    eval_eqCoordPoly]

/-- DR-003 item 4's degree: `deg f_RP,a ≤ ℓ₁ + 1`, degree `ℓ₁` in `r_hi` and `1` in `w`. -/
theorem totalDegree_ncFRP_le (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (a : Fin ν) :
    (ncFRP (R := R) bE pos a).totalDegree ≤ ℓ₁ + 1 :=
  (totalDegree_sub _ _).trans (max_le ((MvPolynomial.totalDegree_X_le _).trans (by omega))
    (totalDegree_finsetSum_le fun j _ => (totalDegree_mul _ _).trans
      (Nat.add_le_add (totalDegree_eqCoordAt_le bE _ j a) (MvPolynomial.totalDegree_X_le _))))

/-- Π_NC's rows vanish at `0`. -/
theorem eval_zero_ncFRP (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (a : Fin ν) :
    eval 0 (ncFRP (R := R) bE pos a) = 0 := by
  simp only [ncFRP, map_sub, map_sum, eval_mul, eval_X, Pi.zero_apply, mul_zero, sum_const_zero,
    sub_zero]

end Rows

/-- A challenge path of Π_NC: `α ∈ E^ℓ`, `γ ∈ E` and the sumcheck challenges `r' ∈ E^ℓ`. -/
abbrev NCPath (E : Type*) (ℓ : ℕ) : Type _ :=
  (Fin ℓ → E) × E × (Fin ℓ → E)

/-- A coefficient representation: an injective `ℤ_q`-linear map from `R` to polynomials of degree
below `D`, onto them (`ofCoeffs` has any prescribed coefficients), with `rep 1 = 1`. -/
structure CoeffRep (q : ℕ) (R : Type*) [CommRing R] [Algebra (ZMod q) R] (D : ℕ) where
  rep : R →ₗ[ZMod q] Polynomial (ZMod q)
  injective : Function.Injective rep
  natDegree_lt : ∀ x, (rep x).natDegree < D
  ofCoeffs : (Fin D → ZMod q) → R
  coeff_rep_ofCoeffs : ∀ (c : Fin D → ZMod q) (t : Fin D), (rep (ofCoeffs c)).coeff t = c t
  rep_one : rep 1 = 1

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ}
  (cr : CoeffRep q R D) {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₀ ℓ₁ m M : ℕ}

theorem CoeffRep.rep_algebraMap_mul (c : ZMod q) (x : R) :
    cr.rep (algebraMap (ZMod q) R c * x) = c • cr.rep x := by
  rw [← Algebra.smul_def, map_smul]

/-- The verifier's `ŷ = ∑_a e_a ŷ_a ∈ E[X]` from the `ν` ring elements `ŷ_a ∈ R`. -/
noncomputable def liftECoeff (y : Fin ν → R) : Polynomial E :=
  ∑ a, Polynomial.C (bE a) * (cr.rep (y a)).map (algebraMap (ZMod q) E)

theorem coeff_liftECoeff (y : Fin ν → R) (t : ℕ) :
    (liftECoeff cr bE y).coeff t = ∑ a, (cr.rep (y a)).coeff t • bE a := by
  rw [liftECoeff, Polynomial.finsetSum_coeff]
  refine sum_congr rfl fun a _ => ?_
  rw [Polynomial.coeff_C_mul, Polynomial.coeff_map, Algebra.smul_def, mul_comm]

variable [Fact q.Prime]

/-- DR-003 item 3: if `ŷ_a = ∑_j coord_a(eq(r_hi, j)) w_j` in `R` for every `a < ν`, the lifted
`ŷ` is `∑_j eq(r_hi, j) w_j` over `E[X]`. -/
theorem liftECoeff_eq_ringEval {y : Fin ν → R} {w : (Fin ℓ₁ → Bool) → R} {r₁ : Fin ℓ₁ → E}
    (h : ∀ a, y a = ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j) r₁) a) * w j) :
    liftECoeff cr bE y = ringEval (fun j => cr.rep (w j)) r₁ := by
  have hy : ∀ a, (cr.rep (y a)).map (algebraMap (ZMod q) E) = ∑ j,
      Polynomial.C (algebraMap (ZMod q) E (bE.repr (eqVal (cube j) r₁) a)) *
        (cr.rep (w j)).map (algebraMap (ZMod q) E) := fun a => by
    rw [h a, map_sum, Polynomial.map_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [cr.rep_algebraMap_mul, Polynomial.map_smul, Polynomial.smul_eq_C_mul]
  have hcoef : ∀ j, ∑ a, Polynomial.C (bE a) *
      Polynomial.C (algebraMap (ZMod q) E (bE.repr (eqVal (cube j) r₁) a)) =
        Polynomial.C (eqVal (cube j) r₁) := fun j => by
    simp only [← Polynomial.C_mul, ← map_sum]
    congr 1
    conv_rhs => rw [← bE.sum_repr (eqVal (cube j) r₁)]
    exact sum_congr rfl fun a _ => by rw [Algebra.smul_def, mul_comm]
  calc liftECoeff cr bE y = ∑ a, Polynomial.C (bE a) * ∑ j,
        Polynomial.C (algebraMap (ZMod q) E (bE.repr (eqVal (cube j) r₁) a)) *
          (cr.rep (w j)).map (algebraMap (ZMod q) E) := by simp only [liftECoeff, hy]
    _ = ∑ j, (∑ a, Polynomial.C (bE a) *
          Polynomial.C (algebraMap (ZMod q) E (bE.repr (eqVal (cube j) r₁) a))) *
            (cr.rep (w j)).map (algebraMap (ZMod q) E) := by
        simp only [mul_sum, sum_mul, mul_assoc]
        exact sum_comm
    _ = ringEval (fun j => cr.rep (w j)) r₁ := by simp only [hcoef, ringEval]

/-- The split is exact: the claim over `E[X]` holds iff the `ν` rows over `R` hold. -/
theorem liftECoeff_eq_ringEval_iff {y : Fin ν → R} {w : (Fin ℓ₁ → Bool) → R}
    {r₁ : Fin ℓ₁ → E} :
    liftECoeff cr bE y = ringEval (fun j => cr.rep (w j)) r₁ ↔
      ∀ a, y a = ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j) r₁) a) * w j := by
  refine ⟨fun h a => cr.injective (AddMonoidAlgebra.ext <| Finsupp.ext fun t => ?_), liftECoeff_eq_ringEval cr bE⟩
  have h' := congrArg (fun p => bE.repr (p.coeff t) a)
    (h.trans (liftECoeff_eq_ringEval cr bE (y := fun a => ∑ j, algebraMap (ZMod q) R
      (bE.repr (eqVal (cube j) r₁) a) * w j) fun _ => rfl).symm)
  simpa only [coeff_liftECoeff, Module.Basis.repr_sum_self] using h'

/-! ## The verifier, the honest prover and Definition 7 -/

/-- A deterministic prover for the range proof over `R`: the sumcheck prover after `α, γ`, and
the `ν` ring elements `ŷ_a ∈ R` after the sumcheck challenges. -/
structure NCCoeffProver (R : Type*) (E : Type*) [Field E] (ℓ ν : ℕ) where
  sc : (Fin ℓ → E) → E → RoK.SumcheckProver E ℓ
  yhat : (Fin ℓ → E) → E → (Fin ℓ → E) → Fin ν → R

/-- DR-003's verifier over `R` for one fresh witness, with challenges from `S`: Π_NC's checks with
`y' = ct(tw(ê(r'_lo)) · ŷ)` for the lifted `ŷ`, and the output `x_RP = ncX r'_hi ŷ`. -/
noncomputable def ncCoeffVerifier {κ : ℕ} (ctw : CtTwist E D) (b : ℕ) (S : Finset E)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m) :
    RangeVerifier R κ m (ℓ₁ * ν + ν) ν (NCPath E (ℓ₀ + ℓ₁)) (NCCoeffProver R E (ℓ₀ + ℓ₁) ν) where
  fRP := ncFRP bE pos
  grid := {ρ | (∀ j, ρ.1 j ∈ S) ∧ ρ.2.1 ∈ S ∧ ∀ j, ρ.2.2 j ∈ S}
  accepts _ P ρ := ncAccepts b ρ.1 ρ.2.1 ((P.sc ρ.1 ρ.2.1).msgs ρ.2.2) ρ.2.2 fun _ : Fin 1 =>
    ctw.ct (ctw.tw (eqLo idx fun t => ρ.2.2 (Fin.castAdd ℓ₁ t)) *
      liftECoeff cr bE (P.yhat ρ.1 ρ.2.1 ρ.2.2))
  xRP _ P ρ := ncX bE (fun s => ρ.2.2 (Fin.natAdd ℓ₀ s)) (P.yhat ρ.1 ρ.2.1 ρ.2.2)

/-- The honest prover on `w ∈ R^m`: Π_NC's honest sumcheck prover on the padded `cf(w)`, then
`ŷ_a = ∑_j coord_a(eq(r'_hi, j)) w_{pos j}`. -/
noncomputable def ncCoeffHonest (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → R) : NCCoeffProver R E (ℓ₀ + ℓ₁) ν where
  sc := (ncHonest (E := E) b fun _ : Fin 1 => cfVec idx fun j => cr.rep (w (pos j))).sc
  yhat _ _ r a := ∑ j, algebraMap (ZMod q) R
    (bE.repr (eqVal (cube j) fun s => r (Fin.natAdd ℓ₀ s)) a) * w (pos j)

variable {N : NormModel R}

/-- Definition 7's completeness for the range proof over `R`: for `(t; w) ∈ Ξ_{f,n,b−1}` and
every path, the honest prover passes Π_NC's checks with the derived `y'`, and
`((t, x_RP); (w, 1)) ∈ Ξ^fold_{(f,f_RP),b−1,1}`. -/
theorem ncCoeff_complete (ctw : CtTwist E D) (hD : 1 ≤ D) (hDM : D ≤ M)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    {κ n : ℕ} {b : ℕ} (hb : 1 ≤ b) (S : Finset E)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R) :
    (ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).Complete
      (fun _ w => ncCoeffHonest cr bE b idx pos w) N A f (b - 1) := by
  rintro cm w ⟨hA, hn, hf⟩ ⟨α, γ, r⟩
  set w' : (Fin ℓ₁ → Bool) → Polynomial (ZMod q) := fun j => cr.rep (w (pos j))
  have hnorm : NormRel (com := fun _ : (Fin (ℓ₀ + ℓ₁) → Bool) → ZMod q => ()) b (fun _ => ())
      fun _ : Fin 1 => cfVec idx w' := fun _ => ⟨rfl, fun x => by
    have hc : cabs (cfVec idx w' x) ≤ b - 1 := by
      rw [cfVec]
      by_cases ht : ((idx fun t => x (Fin.castAdd ℓ₁ t) : Fin M) : ℕ) < D
      · exact (hN _ _).mp (N.vecNorm_le_iff.mp hn (pos fun s => x (Fin.natAdd ℓ₀ s)))
          ⟨_, ht⟩
      · rw [Polynomial.coeff_eq_zero_of_natDegree_lt
          ((cr.natDegree_lt _).trans_le (Nat.le_of_not_lt ht)), cabs_zero]
        exact Nat.zero_le _
    refine ⟨(cfVec idx w' x).valMinAbs, ?_, (ZMod.coe_valMinAbs _).symm⟩
    rw [cabs] at hc
    rw [mem_Ioo]
    omega⟩
  obtain ⟨⟨hrc, hv⟩, -⟩ := nc_complete (E := E) hnorm α γ r
  have hlift : liftECoeff cr bE ((ncCoeffHonest cr bE b idx pos w).yhat α γ r) =
      ringEval w' fun s => r (Fin.natAdd ℓ₀ s) :=
    liftECoeff_eq_ringEval cr bE (w := fun j => w (pos j)) fun _ => rfl
  have hy : (fun _ : Fin 1 => ctw.ct (ctw.tw (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) *
      liftECoeff cr bE ((ncCoeffHonest cr bE b idx pos w).yhat α γ r))) =
        (ncHonest (E := E) b fun _ : Fin 1 => cfVec idx w').y α γ r := funext fun _ => by
    rw [hlift, ct_tw_ringEval ctw hD hDM idx (fun j => cr.natDegree_lt _),
      Fin.append_castAdd_natAdd]
    rfl
  refine ⟨⟨hrc, hv.trans ?_⟩, N.opNorm_one_le, hA, by rwa [one_smul],
    eval_withRP_eq_zero_iff.mpr ⟨hf, fun a => ?_⟩⟩
  · rw [← hy]
  · show eval (Sum.elim (ncX bE (fun s => r (Fin.natAdd ℓ₀ s))
      ((ncCoeffHonest cr bE b idx pos w).yhat α γ r)) w) (ncFRP bE pos a) = 0
    rw [eval_ncFRP, sub_eq_zero]
    rfl

/-- Definition 7's knowledge soundness for the range proof over `R`. Let `1 ≤ b` and `2b < |S|`.
If a prover is accepted on every path of `S^{ℓ₀+ℓ₁} × S × S^{ℓ₀+ℓ₁}` and one opening `w̄` of `t`
satisfies `(f, f_RP)` there, with any relaxed bound and slack, then `(t; w̄) ∈ Ξ_{f,n,b−1}`. -/
theorem ncCoeff_sound (ctw : CtTwist E D) (hD : 1 ≤ D) (hDM : D ≤ M)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    {κ n : ℕ} {b : ℕ} (hb : 1 ≤ b) {S : Finset E} (hcard : 2 * b < S.card)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R) (Bext ϱ : ℕ) :
    (ncCoeffVerifier (κ := κ) cr bE ctw b S idx pos).Sound N A f (b - 1) Bext ϱ := by
  intro cm P wbar s h
  obtain ⟨s₀, hs₀⟩ : S.Nonempty := card_pos.mp (by omega)
  obtain ⟨-, -, hA, -, hrows⟩ := h ⟨fun _ => s₀, s₀, fun _ => s₀⟩ ⟨fun _ => hs₀, hs₀, fun _ => hs₀⟩
  have hcoeff := ncRing_sound ctw hD hDM idx hb hcard (k := 1) (by omega)
    (w := fun _ j => cr.rep (wbar (pos j))) (fun _ j => cr.natDegree_lt _) P.sc
    (fun α γ r _ => liftECoeff cr bE (P.yhat α γ r)) fun α hα γ hγ r hr => by
      obtain ⟨hacc, -, -, -, hrw⟩ := h ⟨α, γ, r⟩ ⟨hα, hγ, hr⟩
      refine ⟨hacc, fun _ => liftECoeff_eq_ringEval cr bE fun a => ?_⟩
      have h0 : eval (Sum.elim (ncX bE (fun s => r (Fin.natAdd ℓ₀ s)) (P.yhat α γ r)) wbar)
          (ncFRP bE pos a) = 0 := (eval_withRP_eq_zero_iff.mp hrw).2 a
      rw [eval_ncFRP, sub_eq_zero] at h0
      exact h0
  refine ⟨hA, N.vecNorm_le_iff.mpr fun i => (hN _ _).mpr fun t => ?_,
    (eval_withRP_eq_zero_iff.mp hrows).1⟩
  obtain ⟨a, ha, hx⟩ := hcoeff 0 (pos.symm i) ⟨t, t.isLt.trans_le hDM⟩
  rw [Equiv.apply_symm_apply] at hx
  rw [show ((t : ℕ)) = ((⟨t, t.isLt.trans_le hDM⟩ : Fin M) : ℕ) from rfl, hx]
  refine (cabs_intCast_le a).trans ?_
  rw [mem_Ioo] at ha
  omega

/-- DR-003's range proof over `R` as Definition 7's folding range proof for `Ξ_{f,n,b−1}`, for
every `A`, `f`, `B_ext` and `ϱ`. -/
noncomputable def ncCoeffRangeProof (ctw : CtTwist E D) (hD : 1 ≤ D) (hDM : D ≤ M)
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B)
    {κ n : ℕ} {b : ℕ} (hb : 1 ≤ b) {S : Finset E} (hcard : 2 * b < S.card)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin m) R) (Bext ϱ : ℕ) :
    FoldingRangeProof N A f (b - 1) Bext ϱ (ℓ₁ * ν + ν) ν (NCPath E (ℓ₀ + ℓ₁))
      (NCCoeffProver R E (ℓ₀ + ℓ₁) ν) where
  toRangeVerifier := ncCoeffVerifier cr bE ctw b S idx pos
  honest _ w := ncCoeffHonest cr bE b idx pos w
  complete := ncCoeff_complete cr bE ctw hD hDM hN hb S idx pos A f
  sound := ncCoeff_sound cr bE ctw hD hDM hN hb hcard idx pos A f Bext ϱ

end ProtogaLattice.Protocols
