import ProtogaLattice.Spec.Folding.Merged.Acc

/-!
# DR-015: the accumulator's equation as a cube sum

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 2 items 2 and 5. Source of
the constant-term identity: SuperNeo's Lemma 6 (`docs/SuperNeo.pdf.md`), as `Proofs.Folding.Range.Embed`
states it (`CtTwist`).

Setting as in `Spec.Folding.Merged.Acc`, with a coefficient representation `cr : CoeffRep q R D`, a
`CtTwist E D` and a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` of the coefficients, `D ≤ M`, zero-padded.
The cube has the `ℓ₀` coefficient variables first, then the `ℓ₁` position variables.

* `ctAt c p` is `ct(tw(c) · p)` for `p ∈ R`, so `ct(ê(β_lo) · p)` with `c = eqLo idx β_lo`. It is
  `∑_{t<D} c_t p_t` (`ctAt_eq_sum`), and `ℤ_q`-linear.
* `kVecL c β_lo` is the coefficient vector over `E`, in the layout `idx`, of the map
  `p ↦ ct(ê(β_lo) · c · p)` for a weight `c ∈ R`. DR-015's `K_i` is `kVec β β_lo i`, the weight
  `pow_i(β)` (`kVec_eq_lin`). `eCoord r a` is `e_a(j) = coord_a(eq(r, j))`.
* The front end reads the accumulator only through one linear equation in its witness, `AccLin`:
  the point `r`, the weights `ω`, the constant `c_0` and the slack `u`, with
  `∑_i ω_i X_i(u, w) = c_0`. Here `X_i(u, w) = ∑_j e_a(j) L_l(u, w)_j` (`pointVal`) is the claim
  row `i = νl + a` without its claim, `row^r_i(u, Y, w) = X_i(u, w) − Y_i`
  (`pointRow_eq_pointVal_sub`). DR-015's accumulator is the instance `PointAccInst.toLin`:
  `ω = pow(β)` and `c_0 = e + ∑_i pow_i(β) Y_i`, and its equation is this one
  (`pointAccEq_iff_lin`).
* `accPolyL` is DR-015's `Acc(X) = ∑_i K̃_i(X_lo) · ẽ_a(X_hi) · L̃_l(X)` for the row `i = νl + a`,
  with `K_i = kVecL ω_i`, `vAccL` is `v_acc = ct(ê(β_lo) · c_0)`, and `accZL` is
  `Z = ∑_i ω_i X_i − c_0`. DR-015's `accPoly`, `vAcc = ct(ê(β_lo) · (e + ∑_i pow_i(β) Y_i))` and
  `accZ = ∑_i pow_i(β) row^r_i − e` are these at `toLin` (`accPoly_eq_lin`, `vAcc_eq_lin`,
  `accZ_eq_lin`).
* `cubeSum_accPolyL_sub_vAccL`, the batching identity: `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z)`
  (`cubeSum_accPoly_sub_vAcc` at `toLin`), and `ctAt_eqLo_eq_sum_cube`:
  `ct(ê(β_lo) · Z) = ∑_x eq(β_lo, x) cf(Z)_{idx(x)}`. So the third term of the merged sum-check is
  the multilinear extension of `Z`'s padded coefficients at `β_lo`.
* `eval_mle_kVecL`: `K̃(x) = ct(ê(β_lo) · c · a(x))` for the weight `c`, where `a(x) ∈ R ⊗ E` has
  coefficient `t` equal to `eq(idx⁻¹(t), x)` (`eqLoElt` gives its coordinates in `R`), the closed
  form the verifier computes; `eval_mle_kVec` at `c = pow_i(β)`.
* `eval_mle_eCoord_zero`, `eval_mle_eCoord_one`: for `E = F_q(√d)` with basis `1, √d` and its
  conjugation `σ`, `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` and `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2√d)`
  with `r̄ = σ(r)`, for every `x`, since conjugation fixes `F_q` (`sum_eqVal_cube_mul`: `eq(r, ·)`
  is its own multilinear extension).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Coeff

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)

/-- The coefficient basis of `R`: the element with coefficients `[t = t']`, `X^t`. -/
noncomputable def CoeffRep.basisElt (t : Fin D) : R :=
  cr.ofCoeffs (Pi.single t 1)

theorem CoeffRep.coeff_rep_basisElt (t : Fin D) (k : ℕ) :
    (cr.rep (cr.basisElt t)).coeff k = if k = t then 1 else 0 := by
  by_cases hk : k < D
  · rw [show k = ((⟨k, hk⟩ : Fin D) : ℕ) from rfl, CoeffRep.basisElt, cr.coeff_rep_ofCoeffs,
      Pi.single_apply]
    exact if_congr Fin.ext_iff rfl rfl
  · rw [Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt _).trans_le (not_lt.mp hk)),
      ite_eq_right fun h : k = (t : ℕ) => hk (h ▸ t.isLt)]

/-- `p = ∑_{t<D} p_t X^t`. -/
theorem CoeffRep.sum_basisElt (p : R) :
    ∑ t : Fin D, algebraMap (ZMod q) R ((cr.rep p).coeff t) * cr.basisElt t = p := by
  refine cr.injective (AddMonoidAlgebra.ext <| Finsupp.ext fun k => ?_)
  simp only [map_sum, cr.rep_algebraMap_mul, Polynomial.finsetSum_coeff, AddMonoidAlgebra.coeff_smul_apply,
    smul_eq_mul, cr.coeff_rep_basisElt, mul_ite, mul_one, mul_zero]
  by_cases hk : k < D
  · rw [Finset.sum_eq_single (⟨k, hk⟩ : Fin D)
      (fun t _ ht => ite_eq_right fun h : k = (t : ℕ) => ht (Fin.ext h.symm))
      fun h => absurd (mem_univ _) h, ite_eq_left rfl]
  · rw [Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt p).trans_le (not_lt.mp hk))]
    exact sum_eq_zero fun t _ => ite_eq_right fun h : k = (t : ℕ) => hk (h ▸ t.isLt)

end Coeff

section CtAt

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D)

/-- `ct(tw(c) · p)` for `p ∈ R`, with `p` as its representative of degree below `D` over `E`. -/
noncomputable def ctAt (c : ℕ → E) (p : R) : E :=
  ctw.ct (ctw.tw c * (cr.rep p).map (algebraMap (ZMod q) E))

theorem ctAt_eq_sum (c : ℕ → E) (p : R) :
    ctAt cr ctw c p = ∑ t ∈ range D, c t * algebraMap (ZMod q) E ((cr.rep p).coeff t) := by
  rw [ctAt, ctw.ct_tw_mul c (Polynomial.natDegree_map_le.trans_lt (cr.natDegree_lt p))]
  simp only [Polynomial.coeff_map]

theorem ctAt_add (c : ℕ → E) (p p' : R) :
    ctAt cr ctw c (p + p') = ctAt cr ctw c p + ctAt cr ctw c p' := by
  simp only [ctAt_eq_sum, map_add, Polynomial.coeff_add, mul_add, sum_add_distrib]

theorem ctAt_sub (c : ℕ → E) (p p' : R) :
    ctAt cr ctw c (p - p') = ctAt cr ctw c p - ctAt cr ctw c p' := by
  simp only [ctAt_eq_sum, map_sub, Polynomial.coeff_sub, mul_sub, sum_sub_distrib]

theorem ctAt_sum {ι : Type*} (c : ℕ → E) (s : Finset ι) (f : ι → R) :
    ctAt cr ctw c (∑ i ∈ s, f i) = ∑ i ∈ s, ctAt cr ctw c (f i) := by
  simp only [ctAt_eq_sum, map_sum, Polynomial.finsetSum_coeff, mul_sum]
  exact sum_comm

theorem ctAt_algebraMap_mul (c : ℕ → E) (a : ZMod q) (p : R) :
    ctAt cr ctw c (algebraMap (ZMod q) R a * p) = algebraMap (ZMod q) E a * ctAt cr ctw c p := by
  simp only [ctAt_eq_sum, cr.rep_algebraMap_mul, AddMonoidAlgebra.coeff_smul_apply, smul_eq_mul, map_mul,
    mul_sum]
  exact sum_congr rfl fun t _ => by ring

variable {ℓ₀ M : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)

/-- `ct(ê(β_lo) · p) = ∑_x eq(β_lo, x) cf(p)_{idx(x)}`: the multilinear extension of `p`'s padded
coefficients at `β_lo`. -/
theorem ctAt_eqLo_eq_sum_cube (hDM : D ≤ M) (βlo : Fin ℓ₀ → E) (p : R) :
    ctAt cr ctw (eqLo idx βlo) p =
      ∑ x : Fin ℓ₀ → Bool,
        eqVal βlo (cube x) * algebraMap (ZMod q) E ((cr.rep p).coeff (idx x)) := by
  have hpad : ∑ t ∈ range D, eqLo idx βlo t * algebraMap (ZMod q) E ((cr.rep p).coeff t) =
      ∑ t ∈ range M, eqLo idx βlo t * algebraMap (ZMod q) E ((cr.rep p).coeff t) := by
    have hz : ∑ t ∈ Ico D M, eqLo idx βlo t * algebraMap (ZMod q) E ((cr.rep p).coeff t) = 0 :=
      sum_eq_zero fun t ht => by
        rw [Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt p).trans_le
          (mem_Ico.mp ht).1), map_zero, mul_zero]
    rw [← sum_range_add_sum_Ico _ hDM, hz, add_zero]
  rw [ctAt_eq_sum, hpad, ← Fin.sum_univ_eq_sum_range
    (fun t => eqLo idx βlo t * algebraMap (ZMod q) E ((cr.rep p).coeff t)), ← idx.sum_comp]
  refine sum_congr rfl fun x _ => ?_
  simp [eqLo, eqVal_comm]

variable {t : ℕ}

/-- Coefficient `t` of the map `p ↦ ct(ê(β_lo) · pow_i(β) · p)` on `R`: its value on `X^t` for
`t < D`, and `0` on the padded slots. -/
noncomputable def kCoeff (β : Fin t → R) (βlo : Fin ℓ₀ → E) (i k : ℕ) : E :=
  if h : k < D then ctAt cr ctw (eqLo idx βlo) (pow β i * cr.basisElt ⟨k, h⟩) else 0

/-- DR-015's `K_i` in the layout `idx`: slot `idx(x)` holds coefficient `idx(x)` of the map
`p ↦ ct(ê(β_lo) · pow_i(β) · p)`. -/
noncomputable def kVec (β : Fin t → R) (βlo : Fin ℓ₀ → E) (i : ℕ) (x : Fin ℓ₀ → Bool) : E :=
  kCoeff cr ctw idx β βlo i (idx x)

/-- Coefficient `t` of the map `p ↦ ct(ê(β_lo) · c · p)` on `R` for a weight `c ∈ R`: its value on
`X^t` for `t < D`, and `0` on the padded slots. -/
noncomputable def kCoeffL (c : R) (βlo : Fin ℓ₀ → E) (k : ℕ) : E :=
  if h : k < D then ctAt cr ctw (eqLo idx βlo) (c * cr.basisElt ⟨k, h⟩) else 0

/-- The weight `c`'s vector in the layout `idx`: slot `idx(x)` holds coefficient `idx(x)` of the map
`p ↦ ct(ê(β_lo) · c · p)`. -/
noncomputable def kVecL (c : R) (βlo : Fin ℓ₀ → E) (x : Fin ℓ₀ → Bool) : E :=
  kCoeffL cr ctw idx c βlo (idx x)

/-- `K_i` is the vector of the weight `pow_i(β)`. -/
theorem kVec_eq_lin (β : Fin t → R) (βlo : Fin ℓ₀ → E) (i : ℕ) :
    kVec cr ctw idx β βlo i = kVecL cr ctw idx (pow β i) βlo :=
  rfl

/-- `∑_{x ∈ {0,1}^{ℓ₀}} g(idx x) = ∑_{k<D} g k` for `g` vanishing on the padded slots. -/
theorem sum_cube_idx_eq_sum_range (hDM : D ≤ M) (g : ℕ → E) (hg : ∀ k, D ≤ k → g k = 0) :
    ∑ x : Fin ℓ₀ → Bool, g (idx x) = ∑ k ∈ range D, g k := by
  rw [idx.sum_comp (fun k => g k), Fin.sum_univ_eq_sum_range g M]
  exact (sum_subset (range_subset_range.mpr hDM) fun k _ hk => hg k (by
    simpa using hk)).symm

/-- `∑_x K(x) cf(p)_{idx(x)} = ct(ê(β_lo) · c · p)` for the weight `c`'s vector `K`. -/
theorem sum_kVecL_mul (hDM : D ≤ M) (c : R) (βlo : Fin ℓ₀ → E) (p : R) :
    ∑ x : Fin ℓ₀ → Bool,
        kVecL cr ctw idx c βlo x * algebraMap (ZMod q) E ((cr.rep p).coeff (idx x)) =
      ctAt cr ctw (eqLo idx βlo) (c * p) := by
  refine (sum_cube_idx_eq_sum_range idx hDM
    (fun k => kCoeffL cr ctw idx c βlo k * algebraMap (ZMod q) E ((cr.rep p).coeff k))
    fun k hk => by simp only [kCoeffL, dite_eq_right (show ¬ k < D by omega), zero_mul]).trans ?_
  conv_rhs => rw [← cr.sum_basisElt p]
  rw [mul_sum, ctAt_sum, ← Fin.sum_univ_eq_sum_range
    (fun k => kCoeffL cr ctw idx c βlo k * algebraMap (ZMod q) E ((cr.rep p).coeff k)) D]
  refine sum_congr rfl fun k _ => ?_
  rw [kCoeffL, dite_eq_left k.isLt, mul_left_comm, ctAt_algebraMap_mul, mul_comm]

/-- `∑_x K_i(x) cf(p)_{idx(x)} = ct(ê(β_lo) · pow_i(β) · p)`. -/
theorem sum_kVec_mul (hDM : D ≤ M) (β : Fin t → R) (βlo : Fin ℓ₀ → E) (i : ℕ) (p : R) :
    ∑ x : Fin ℓ₀ → Bool,
        kVec cr ctw idx β βlo i x * algebraMap (ZMod q) E ((cr.rep p).coeff (idx x)) =
      ctAt cr ctw (eqLo idx βlo) (pow β i * p) :=
  sum_kVecL_mul cr ctw idx hDM (pow β i) βlo p

end CtAt

/-- The accumulator's linear equation in its witness, `∑_i ω_i X_i(u, w) = c_0`: the carried point
`r ∈ E^{ℓ₁}`, the weights `ω`, the constant `c_0` and the slack `u`. -/
structure AccLin (R E : Type*) (ℓ₁ n : ℕ) where
  r : Fin ℓ₁ → E
  ω : Fin n → R
  c0 : R
  u : R

/-- DR-015's accumulator as its linear equation: `ω = pow(β)` and `c_0 = e + ∑_i pow_i(β) Y_i`. -/
def PointAccInst.toLin {R E : Type*} [CommRing R] {κ ℓ₁ n t : ℕ}
    (inst : PointAccInst R E κ ℓ₁ n t) : AccLin R E ℓ₁ n :=
  ⟨inst.r, fun i => pow inst.β i, inst.e + ∑ i : Fin n, pow inst.β i * inst.Y i, inst.u⟩

section Acc

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) [Fact q.Prime]

/-- `e_a(j) = coord_a(eq(r, j))`. -/
noncomputable def eCoord (r : Fin ℓ₁ → E) (a : Fin ν) (j : Fin ℓ₁ → Bool) : ZMod q :=
  bE.repr (eqVal (cube j) r) a

/-- DR-015's `Acc(X) = ∑_i K̃_i(X_lo) · ẽ_a(X_hi) · L̃_l(X)` for the rows `i = νl + a`, where `L̃_l`
is the multilinear extension of `(x_lo, j) ↦ cf(L_l(u, w)_j)_{idx(x_lo)}`. -/
noncomputable def accPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (β : Fin t → R)
    (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) : MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  ∑ i : Fin ((s + 1) * ν),
    rename (Fin.castAdd ℓ₁) (mle (K := E) (kVec cr ctw idx β βlo i)) *
      rename (Fin.natAdd ℓ₀) (mle (eCoord bE r (finProdFinEquiv.symm i).2)) *
      mle (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm i).1 u w j))

/-- DR-015's `v_acc = ct(ê(β_lo) · (e + ∑_i pow_i(β) Y_i))`. -/
noncomputable def vAcc {n : ℕ} (β : Fin t → R) (βlo : Fin ℓ₀ → E) (e : R) (Y : Fin n → R) : E :=
  ctAt cr ctw (eqLo idx βlo) (e + ∑ i : Fin n, pow β i * Y i)

/-- `Z = ∑_i pow_i(β) row^r_i(u, Y, w) − e`, zero exactly when the accumulator's equation holds. -/
noncomputable def accZ (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (β : Fin t → R) (e u : R)
    (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) : R :=
  ∑ i : Fin ((s + 1) * ν), pow β i * pointRow bE pos cs r i u Y w - e

/-- `X_i(u, w) = ∑_j e_a(j) L_l(u, w)_j` for the row `i = νl + a`: the claim row at `r` without its
claim. -/
noncomputable def pointVal (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (u : R) (w : Fin m → R) : R :=
  ∑ j, algebraMap (ZMod q) R (eCoord bE r (finProdFinEquiv.symm i).2 j) *
    claimLVal pos cs (finProdFinEquiv.symm i).1 u w j

omit [Fact q.Prime] in
/-- `row^r_i(u, Y, w) = X_i(u, w) − Y_i`. -/
theorem pointRow_eq_pointVal_sub (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    pointRow bE pos cs r i u Y w = pointVal bE pos cs r i u w - Y i :=
  rfl

omit [Fact q.Prime] in
/-- DR-015's accumulator equation `∑_i pow_i(β) row^r_i(u, Y, w) = e` is the linear equation of
`toLin`, `∑_i pow_i(β) X_i(u, w) = e + ∑_i pow_i(β) Y_i`. -/
theorem pointAccEq_iff_lin {κ : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w : Fin m → R) :
    ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos cs inst.r i inst.u inst.Y w = inst.e ↔
      ∑ i : Fin ((s + 1) * ν),
        inst.toLin.ω i * pointVal bE pos cs inst.toLin.r i inst.toLin.u w = inst.toLin.c0 := by
  simp only [PointAccInst.toLin, pointRow_eq_pointVal_sub, mul_sub, sum_sub_distrib]
  exact sub_eq_iff_eq_add

/-- `Acc(X) = ∑_i K̃_i(X_lo) · ẽ_a(X_hi) · L̃_l(X)` for the rows `i = νl + a` and `K_i = kVecL ω_i`,
where `L̃_l` is the multilinear extension of `(x_lo, j) ↦ cf(L_l(u, w)_j)_{idx(x_lo)}`. -/
noncomputable def accPolyL (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) :
    MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  ∑ i : Fin ((s + 1) * ν),
    rename (Fin.castAdd ℓ₁) (mle (K := E) (kVecL cr ctw idx (ω i) βlo)) *
      rename (Fin.natAdd ℓ₀) (mle (eCoord bE r (finProdFinEquiv.symm i).2)) *
      mle (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm i).1 u w j))

/-- `v_acc = ct(ê(β_lo) · c_0)`. -/
noncomputable def vAccL (βlo : Fin ℓ₀ → E) (c0 : R) : E :=
  ctAt cr ctw (eqLo idx βlo) c0

/-- `Z = ∑_i ω_i X_i(u, w) − c_0`, zero exactly when the accumulator's linear equation holds. -/
noncomputable def accZL (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (ω : Fin ((s + 1) * ν) → R) (c0 u : R) (w : Fin m → R) : R :=
  ∑ i : Fin ((s + 1) * ν), ω i * pointVal bE pos cs r i u w - c0

/-- DR-015's `Acc` is `accPolyL` at the weights `pow(β)`. -/
theorem accPoly_eq_lin (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (β : Fin t → R)
    (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) :
    accPoly cr ctw idx bE pos cs r β βlo u w =
      accPolyL cr ctw idx bE pos cs r (fun i => pow β i) βlo u w :=
  rfl

omit [Fact q.Prime] in
/-- DR-015's `v_acc` is `vAccL` at `c_0 = e + ∑_i pow_i(β) Y_i`. -/
theorem vAcc_eq_lin {n : ℕ} (β : Fin t → R) (βlo : Fin ℓ₀ → E) (e : R) (Y : Fin n → R) :
    vAcc cr ctw idx β βlo e Y = vAccL cr ctw idx βlo (e + ∑ i : Fin n, pow β i * Y i) :=
  rfl

omit [Fact q.Prime] in
/-- DR-015's `Z` is `accZL` at the weights `pow(β)` and `c_0 = e + ∑_i pow_i(β) Y_i`. -/
theorem accZ_eq_lin (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (β : Fin t → R) (e u : R)
    (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    accZ bE pos cs r β e u Y w =
      accZL bE pos cs r (fun i => pow β i) (e + ∑ i : Fin ((s + 1) * ν), pow β i * Y i) u w := by
  simp only [accZ, accZL, pointRow_eq_pointVal_sub, mul_sub, sum_sub_distrib]
  ring

theorem eval_cube_rename_castAdd {p : MvPolynomial (Fin ℓ₀) E} (x : Fin (ℓ₀ + ℓ₁) → Bool) :
    eval (cube x) (rename (Fin.castAdd ℓ₁) p) = eval (cube fun j => x (Fin.castAdd ℓ₁ j)) p := by
  rw [eval_rename]
  rfl

theorem eval_cube_rename_natAdd {p : MvPolynomial (Fin ℓ₁) E} (x : Fin (ℓ₀ + ℓ₁) → Bool) :
    eval (cube x) (rename (Fin.natAdd ℓ₀) p) = eval (cube fun j => x (Fin.natAdd ℓ₀ j)) p := by
  rw [eval_rename]
  rfl

omit [Fact q.Prime] in
/-- `∑_j e_a(j) L_j = row^r_i + Y_i` for the row `i = νl + a`. -/
theorem sum_eCoord_mul_claimLVal (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (i : Fin ((s + 1) * ν)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    ∑ j, algebraMap (ZMod q) R (eCoord bE r (finProdFinEquiv.symm i).2 j) *
        claimLVal pos cs (finProdFinEquiv.symm i).1 u w j =
      pointRow bE pos cs r i u Y w + Y i := by
  rw [pointRow, sub_add_cancel]
  rfl

/-- The batching identity: `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z)`. -/
theorem cubeSum_accPolyL_sub_vAccL (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (r : Fin ℓ₁ → E) (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (c0 u : R) (w : Fin m → R) :
    cubeSum (accPolyL cr ctw idx bE pos cs r ω βlo u w) - vAccL cr ctw idx βlo c0 =
      ctAt cr ctw (eqLo idx βlo) (accZL bE pos cs r ω c0 u w) := by
  have hterm : ∀ i : Fin ((s + 1) * ν), ∑ x : Fin (ℓ₀ + ℓ₁) → Bool, eval (cube x)
      (rename (Fin.castAdd ℓ₁) (mle (K := E) (kVecL cr ctw idx (ω i) βlo)) *
        rename (Fin.natAdd ℓ₀) (mle (eCoord bE r (finProdFinEquiv.symm i).2)) *
        mle (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm i).1 u w j))) =
      ctAt cr ctw (eqLo idx βlo) (ω i * pointVal bE pos cs r i u w) := fun i => by
    rw [← (Fin.appendEquiv ℓ₀ ℓ₁).sum_comp, Fintype.sum_prod_type, sum_comm]
    simp only [show ∀ y : (Fin ℓ₀ → Bool) × (Fin ℓ₁ → Bool),
      (Fin.appendEquiv ℓ₀ ℓ₁) y = Fin.append y.1 y.2 from fun _ => rfl, eval_mul,
      eval_cube_rename_castAdd, eval_cube_rename_natAdd, Fin.append_left, Fin.append_right,
      eval_cube_mle, Algebra.algebraMap_self, RingHom.id_apply, cfVec]
    rw [pointVal, mul_sum, ctAt_sum]
    refine sum_congr rfl fun j _ => ?_
    conv_rhs => rw [mul_left_comm, ctAt_algebraMap_mul, ← sum_kVecL_mul cr ctw idx hDM, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    ring
  rw [cubeSum, accPolyL]
  simp only [map_sum]
  rw [sum_comm, sum_congr rfl fun i _ => hterm i, ← ctAt_sum, vAccL, accZL, ← ctAt_sub]

/-- The batching identity for DR-015's accumulator: `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z)`. -/
theorem cubeSum_accPoly_sub_vAcc (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (β : Fin t → R) (βlo : Fin ℓ₀ → E) (e u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R) :
    cubeSum (accPoly cr ctw idx bE pos cs r β βlo u w) - vAcc cr ctw idx β βlo e Y =
      ctAt cr ctw (eqLo idx βlo) (accZ bE pos cs r β e u Y w) := by
  rw [accZ_eq_lin]
  exact cubeSum_accPolyL_sub_vAccL cr ctw idx bE pos hDM cs r (fun i => pow β i) βlo
    (e + ∑ i : Fin ((s + 1) * ν), pow β i * Y i) u w

end Acc

section Closed

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {t : ℕ}

/-- The coordinates in `R` of `a(x) ∈ R ⊗ E`, the element with coefficient `k` equal to
`eq(idx⁻¹(k), x)`: coordinate `b` has coefficients `coord_b(eq(idx⁻¹(k), x))`. -/
noncomputable def eqLoElt (x : Fin ℓ₀ → E) (b : Fin ν) : R :=
  cr.ofCoeffs fun k => bE.repr (eqLo idx x k) b

theorem natDegree_liftECoeff_lt (hD : 1 ≤ D) (y : Fin ν → R) :
    (liftECoeff cr bE y).natDegree < D :=
  lt_of_le_of_lt (Polynomial.natDegree_sum_le_of_forall_le _ _ fun a _ =>
    (Polynomial.natDegree_C_mul_le _ _).trans (Polynomial.natDegree_map_le.trans
      (Nat.le_sub_one_of_lt (cr.natDegree_lt _)))) (by omega)

/-- The closed form of the weight `c`'s vector: `K̃(x) = ct(ê(β_lo) · c · a(x))`, with `c · a(x)`
taken coordinate by coordinate in `R ⊗ E`. -/
theorem eval_mle_kVecL (hD : 1 ≤ D) (hDM : D ≤ M) (c : R) (βlo : Fin ℓ₀ → E) (x : Fin ℓ₀ → E) :
    eval x (mle (K := E) (kVecL cr ctw idx c βlo)) =
      ctw.ct (ctw.tw (eqLo idx βlo) * liftECoeff cr bE fun b => c * eqLoElt cr idx bE x b) := by
  have hL : eval x (mle (K := E) (kVecL cr ctw idx c βlo)) =
      ∑ k ∈ range D, kCoeffL cr ctw idx c βlo k * eqLo idx x k := by
    refine Eq.trans ?_ (sum_cube_idx_eq_sum_range idx hDM
      (fun k => kCoeffL cr ctw idx c βlo k * eqLo idx x k) fun k hk => by
        simp only [kCoeffL, dite_eq_right (show ¬ k < D by omega), zero_mul])
    simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, Algebra.algebraMap_self,
      RingHom.id_apply, kVecL]
    exact sum_congr rfl fun y _ => by simp [eqLo]
  have hct : ∀ b : Fin ν, ctAt cr ctw (eqLo idx βlo) (c * eqLoElt cr idx bE x b) =
      ∑ k : Fin D, algebraMap (ZMod q) E (bE.repr (eqLo idx x k) b) *
        kCoeffL cr ctw idx c βlo k := fun b => by
    conv_lhs => rw [← cr.sum_basisElt (eqLoElt cr idx bE x b)]
    rw [mul_sum, ctAt_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_left_comm, ctAt_algebraMap_mul, eqLoElt, cr.coeff_rep_ofCoeffs, kCoeffL,
      dite_eq_left k.isLt]
  have hR : ctw.ct (ctw.tw (eqLo idx βlo) * liftECoeff cr bE fun b => c * eqLoElt cr idx bE x b) =
      ∑ b, bE b * ctAt cr ctw (eqLo idx βlo) (c * eqLoElt cr idx bE x b) := by
    rw [ctw.ct_tw_mul _ (natDegree_liftECoeff_lt cr bE hD _)]
    simp only [coeff_liftECoeff, ctAt_eq_sum, mul_sum, Algebra.smul_def]
    rw [sum_comm]
    exact sum_congr rfl fun b _ => sum_congr rfl fun k _ => by ring
  rw [hL, hR]
  simp only [hct, mul_sum]
  rw [sum_comm, ← Fin.sum_univ_eq_sum_range
    (fun k => kCoeffL cr ctw idx c βlo k * eqLo idx x k) D]
  refine sum_congr rfl fun k _ => ?_
  conv_lhs => rw [← bE.sum_repr (eqLo idx x k)]
  simp only [Algebra.smul_def, mul_sum]
  exact sum_congr rfl fun b _ => by ring

/-- `K̃_i`'s closed form: `K̃_i(x) = ct(ê(β_lo) · pow_i(β) · a(x))`, with `pow_i(β) · a(x)` taken
coordinate by coordinate in `R ⊗ E`. -/
theorem eval_mle_kVec (hD : 1 ≤ D) (hDM : D ≤ M) (β : Fin t → R) (βlo : Fin ℓ₀ → E) (i : ℕ)
    (x : Fin ℓ₀ → E) :
    eval x (mle (K := E) (kVec cr ctw idx β βlo i)) =
      ctw.ct (ctw.tw (eqLo idx βlo) *
        liftECoeff cr bE fun b => pow β i * eqLoElt cr idx bE x b) :=
  eval_mle_kVecL cr ctw idx bE hD hDM (pow β i) βlo x

end Closed

section Conj

variable {E : Type*} [Field E] {ℓ : ℕ}

/-- `eq(r, ·)` is its own multilinear extension: `∑_j eq(j, r) eq(j, x) = eq(r, x)`. -/
theorem sum_eqVal_cube_mul (r x : Fin ℓ → E) :
    ∑ j : Fin ℓ → Bool, eqVal (cube j) r * eqVal (cube j) x = eqVal r x := by
  simp only [eqVal_cube, ← prod_mul_distrib]
  rw [← Fintype.prod_sum fun s (b : Bool) =>
    (if b then r s else 1 - r s) * (if b then x s else 1 - x s)]
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false, eqVal]

variable {q : ℕ} [Algebra (ZMod q) E]

/-- A map of `F_q`-algebras commutes with `eq` at a point of the cube. -/
theorem algHom_eqVal_cube (σ : E →ₐ[ZMod q] E) (j : Fin ℓ → Bool) (r : Fin ℓ → E) :
    σ (eqVal (cube j) r) = eqVal (cube j) fun s => σ (r s) := by
  simp only [eqVal_cube, map_prod]
  exact prod_congr rfl fun s _ => by split_ifs <;> simp

variable [Fact q.Prime] (bE : Module.Basis (Fin 2) (ZMod q) E) (σ : E →ₐ[ZMod q] E)

/-- For the basis `1, √d` and the conjugation `σ(√d) = −√d`: `coord_0(y) = (y + σ(y))/2`. -/
theorem algebraMap_repr_zero (hb0 : bE 0 = 1) (hσ : σ (bE 1) = -bE 1) (h2 : (2 : E) ≠ 0)
    (y : E) : algebraMap (ZMod q) E (bE.repr y 0) = (y + σ y) / 2 := by
  have hy : y =
      algebraMap (ZMod q) E (bE.repr y 0) + algebraMap (ZMod q) E (bE.repr y 1) * bE 1 := by
    conv_lhs => rw [← bE.sum_repr y]
    rw [Fin.sum_univ_two, Algebra.smul_def, Algebra.smul_def, hb0, mul_one]
  have hσy : σ y =
      algebraMap (ZMod q) E (bE.repr y 0) - algebraMap (ZMod q) E (bE.repr y 1) * bE 1 := by
    conv_lhs => rw [hy]
    rw [map_add, map_mul, AlgHom.commutes, AlgHom.commutes, hσ]
    ring
  rw [eq_div_iff h2]
  linear_combination -hy - hσy

/-- For the basis `1, √d` and the conjugation `σ(√d) = −√d`: `coord_1(y) = (y − σ(y))/(2√d)`. -/
theorem algebraMap_repr_one (hb0 : bE 0 = 1) (hσ : σ (bE 1) = -bE 1) (h2 : (2 : E) ≠ 0)
    (y : E) : algebraMap (ZMod q) E (bE.repr y 1) = (y - σ y) / (2 * bE 1) := by
  have hy : y =
      algebraMap (ZMod q) E (bE.repr y 0) + algebraMap (ZMod q) E (bE.repr y 1) * bE 1 := by
    conv_lhs => rw [← bE.sum_repr y]
    rw [Fin.sum_univ_two, Algebra.smul_def, Algebra.smul_def, hb0, mul_one]
  have hσy : σ y =
      algebraMap (ZMod q) E (bE.repr y 0) - algebraMap (ZMod q) E (bE.repr y 1) * bE 1 := by
    conv_lhs => rw [hy]
    rw [map_add, map_mul, AlgHom.commutes, AlgHom.commutes, hσ]
    ring
  rw [eq_div_iff (mul_ne_zero h2 (bE.ne_zero 1))]
  linear_combination -hy + hσy

/-- DR-015's `ẽ_0` for `E = F_q(√d)`: `ẽ_0(x) = (eq(r, x) + eq(r̄, x))/2` with `r̄ = σ(r)`, for
every `x`. -/
theorem eval_mle_eCoord_zero (hb0 : bE 0 = 1) (hσ : σ (bE 1) = -bE 1)
    (h2 : (2 : E) ≠ 0) (r x : Fin ℓ → E) :
    eval x (mle (eCoord bE r 0)) = (eqVal r x + eqVal (fun s => σ (r s)) x) / 2 := by
  simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, eCoord,
    algebraMap_repr_zero bE σ hb0 hσ h2, algHom_eqVal_cube]
  rw [← sum_eqVal_cube_mul r x, ← sum_eqVal_cube_mul (fun s => σ (r s)) x, ← sum_add_distrib,
    sum_div]
  exact sum_congr rfl fun j _ => by ring

/-- DR-015's `ẽ_1` for `E = F_q(√d)`: `ẽ_1(x) = (eq(r, x) − eq(r̄, x))/(2√d)` with `r̄ = σ(r)`,
for every `x`. -/
theorem eval_mle_eCoord_one (hb0 : bE 0 = 1) (hσ : σ (bE 1) = -bE 1)
    (h2 : (2 : E) ≠ 0) (r x : Fin ℓ → E) :
    eval x (mle (eCoord bE r 1)) = (eqVal r x - eqVal (fun s => σ (r s)) x) / (2 * bE 1) := by
  simp only [mle, map_sum, eval_mul, eval_C, eval_eqPoly, eCoord,
    algebraMap_repr_one bE σ hb0 hσ h2, algHom_eqVal_cube]
  rw [← sum_eqVal_cube_mul r x, ← sum_eqVal_cube_mul (fun s => σ (r s)) x, ← sum_sub_distrib,
    sum_div]
  exact sum_congr rfl fun j _ => by ring

end Conj

end ProtogaLattice.Protocols
