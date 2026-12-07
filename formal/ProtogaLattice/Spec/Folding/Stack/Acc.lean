import ProtogaLattice.Spec.Folding.Merged.FrontEnd
import ProtogaLattice.Implementation.Folding.Stack.Twist

/-!
# The stacked accumulator: one claim in `R ⊗ E` under ring multipliers

Decision record: `paper/decisions/DR-027-stacked-claims.md`, sections 2, 4 and 5. It carries one
claim `Ŷ ∈ R ⊗ E` at the carried point in place of DR-015's `s + 1` claims
(`Spec.Folding.Merged.Acc`): `Ŷ = ∑_l G_l · X_l(u, w)`, with multipliers `G_l = G_{C_l}` of a ring
twist (`Implementation.Folding.Stack.Twist`).

Setting as in `Proofs.Folding.Merged.Batch`, with a ring twist `rt : RingTwist cr`. Claim `l` of the
witness at `r` is `X_l(u, w) = ∑_j eq(r, j) L_l(u, w)_j ∈ R ⊗ E`, given by its `ν` coordinates
`X_{νl+b}(u, w)` (`claimOf` of `pointVal`, and `pointRows_eq_zero_iff` for the lift to `E[X]`).

* `mulCoordCoeff C b a` is the coefficient of `y_b` in coordinate `a` of `G_C · y`
  (`mulCoord_eq_sum`).
* `stackRow r G a u Ŷ w` is the claim row `a < ν`: coordinate `a` of `∑_l G_l · X_l(u, w) − Ŷ`.
  `stackRows_eq_zero_iff`: the `ν` rows vanish exactly when `Ŷ = ∑_l G_l · X_l(u, w)`.
* The rows are linear in `(u, Ŷ, w)` (`stackRow_add`, `stackRow_smul`) with no constant term
  (`stackRow_zero`). They are DR-001's homogenized rows of degree `1`: `stackRowPoly r G a` has
  total degree at most `1` (`totalDegree_stackRowPoly_le`), it is the row at `u = 1`
  (`eval_stackRowPoly`), and its homogenization at `(u, Ŷ, w)` is the row
  (`eval_homogenize_stackRowPoly`). These are the hypotheses of `Proofs.Folding.Merged.Fold`'s
  `rowFold_…` at `n = ν` rows.
* `StackAccInst` is `(cm, r, G, Ŷ, β, e, u)`, and `StackAccRel` is the relation `A w = cm`,
  `‖w‖ ≤ γ` and `∑_a pow_a(β) row_a(u, Ŷ, w) = e`. The all-zero accumulator, with any carried point
  and multipliers, holds at `w = 0` (`stackAccRel_zero`).
* `StackAccInst.toLin` is the accumulator as the front end's `AccLin`:
  `ω_{νl+b} = ∑_a pow_a(β) mulCoordCoeff(G_l, b, a)` and `c_0 = e + ∑_a pow_a(β) Ŷ_a`. Its equation
  is the stacked one (`stackAccEq_iff_lin`), so `MergedValidL` at `toLin` is the stacked
  accumulator's equation for the rows of `priv P` (`mergedValidL_stack_iff`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D}
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ m s : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)

/-- The coefficient of `y_b` in coordinate `a` of `G_C · y`. -/
noncomputable def mulCoordCoeff (C : Fin D → E) (b a : Fin ν) : R :=
  ∑ c, algebraMap (ZMod q) R (bE.repr (bE c * bE b) a) * twR bE rt C c

theorem mulCoord_eq_sum (C : Fin D → E) (y : Fin ν → R) (a : Fin ν) :
    mulCoord bE rt C y a = ∑ b, mulCoordCoeff bE rt C b a * y b := by
  simp only [mulCoord, mulCoordCoeff, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun b _ => sum_congr rfl fun c _ => by ring

theorem pointVal_add (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν))
    (u u' : R) (w w' : Fin m → R) :
    pointVal bE pos cs r i (u + u') (w + w') =
      pointVal bE pos cs r i u w + pointVal bE pos cs r i u' w' := by
  simp only [pointVal, claimLVal_add, mul_add, sum_add_distrib]

theorem pointVal_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν))
    (c u : R) (w : Fin m → R) :
    pointVal bE pos cs r i (c * u) (c • w) = c * pointVal bE pos cs r i u w := by
  simp only [pointVal, claimLVal_smul, mul_sum]
  exact sum_congr rfl fun j _ => by ring

theorem pointVal_zero (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (i : Fin ((s + 1) * ν)) :
    pointVal bE pos cs r i (0 : R) 0 = 0 := by
  simp only [pointVal, claimLVal_zero, mul_zero, sum_const_zero]

/-- The stacked claim row `a < ν`: coordinate `a` of `∑_l G_l · X_l(u, w) − Ŷ`, with claim `l` of
the witness `X_l(u, w)` in the coordinates `X_{νl+b}(u, w)`. -/
noncomputable def stackRow (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) : R :=
  ∑ l, mulCoord bE rt (G l) (claimOf (fun i => pointVal bE pos cs r i u w) l) a - Y a

theorem stackRow_eq_sum (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    stackRow bE rt pos cs r G a u Y w = ∑ l, ∑ b, mulCoordCoeff bE rt (G l) b a *
      pointVal bE pos cs r (finProdFinEquiv (l, b)) u w - Y a := by
  simp only [stackRow, mulCoord_eq_sum, claimOf]

theorem stackRow_add (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u u' : R) (Y Y' : Fin ν → R) (w w' : Fin m → R) :
    stackRow bE rt pos cs r G a (u + u') (Y + Y') (w + w') =
      stackRow bE rt pos cs r G a u Y w + stackRow bE rt pos cs r G a u' Y' w' := by
  simp only [stackRow_eq_sum, pointVal_add, mul_add, sum_add_distrib, Pi.add_apply]
  ring

theorem stackRow_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (c u : R) (Y : Fin ν → R) (w : Fin m → R) :
    stackRow bE rt pos cs r G a (c * u) (c • Y) (c • w) =
      c * stackRow bE rt pos cs r G a u Y w := by
  simp only [stackRow_eq_sum, pointVal_smul, Pi.smul_apply, smul_eq_mul, mul_sub, mul_sum]
  congr 1
  exact sum_congr rfl fun l _ => sum_congr rfl fun b _ => by ring

/-- The rows have no constant term. -/
theorem stackRow_zero (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) : stackRow bE rt pos cs r G a (0 : R) 0 0 = 0 := by
  simp only [stackRow_eq_sum, pointVal_zero, mul_zero, sum_const_zero, Pi.zero_apply, sub_zero]

/-- The fold's combination: the rows at `ω_0 + c ω_1` are the rows at `ω_0` plus `c` times those
at `ω_1`. -/
theorem stackRow_add_smul (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (c u u' : R) (Y Y' : Fin ν → R)
    (w w' : Fin m → R) :
    stackRow bE rt pos cs r G a (u + c * u') (Y + c • Y') (w + c • w') =
      stackRow bE rt pos cs r G a u Y w + c * stackRow bE rt pos cs r G a u' Y' w' := by
  rw [stackRow_add, stackRow_smul]

theorem stackRow_affine (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    stackRow bE rt pos cs r G a u Y w = u * stackRow bE rt pos cs r G a 1 0 0 +
      (stackRow bE rt pos cs r G a 1 Y w - stackRow bE rt pos cs r G a 1 0 0) := by
  have h1 := stackRow_add_smul bE rt pos cs r G a u 0 1 Y 0 w 0
  have h2 := stackRow_add_smul bE rt pos cs r G a 1 1 0 0 Y 0 w
  simp only [zero_add, mul_one, smul_zero, add_zero, one_mul, one_smul] at h1 h2
  rw [h1, h2]
  ring

/-- The `ν` rows vanish exactly when `Ŷ = ∑_l G_l · X_l(u, w)` in `R ⊗ E`. -/
theorem stackRows_eq_zero_iff (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    (∀ a, stackRow bE rt pos cs r G a u Y w = 0) ↔
      Y = ∑ l, mulCoord bE rt (G l) (claimOf (fun i => pointVal bE pos cs r i u w) l) := by
  rw [funext_iff]
  refine forall_congr' fun a => ?_
  rw [stackRow, Finset.sum_apply (M := fun _ : Fin ν => R), sub_eq_zero, eq_comm]

/-! ## The rows as DR-001's homogenized rows of degree `1` -/

/-- The stacked claim row `a` before homogenization, as a polynomial in `(Ŷ, w)` of degree `1`:
`∑_{l,b} mulCoordCoeff(G_l, b, a) ∑_j e_b(j) L_l(1, w)_j − Ŷ_a`. -/
noncomputable def stackRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) : MvPolynomial (Fin ν ⊕ Fin m) R :=
  ∑ l, ∑ b, C (mulCoordCoeff bE rt (G l) b a) *
    ∑ j, C (algebraMap (ZMod q) R (eCoord bE r b j)) * claimLPoly pos cs l j - X (Sum.inl a)

theorem eval_stackRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (Y : Fin ν → R) (w : Fin m → R) :
    eval (Sum.elim Y w) (stackRowPoly bE rt pos cs r G a) = stackRow bE rt pos cs r G a 1 Y w := by
  simp only [stackRowPoly, stackRow_eq_sum, pointVal, Equiv.symm_apply_apply, map_sub, map_sum,
    eval_mul, eval_C, eval_claimLPoly, eval_X, Sum.elim_inl]

theorem totalDegree_stackRowPoly_le (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) :
    (stackRowPoly bE rt pos cs r G a).totalDegree ≤ 1 :=
  (totalDegree_sub _ _).trans (max_le (totalDegree_finsetSum_le fun l _ =>
    totalDegree_finsetSum_le fun b _ => (totalDegree_mul _ _).trans (by
      rw [totalDegree_C, zero_add]
      exact totalDegree_finsetSum_le fun j _ => (totalDegree_mul _ _).trans (by
        rw [totalDegree_C, zero_add]
        exact totalDegree_claimLPoly_le pos cs l j))) (MvPolynomial.totalDegree_X_le _))

/-- The homogenized row at `(u, Ŷ, w)` is `stackRow r G a u Ŷ w`. -/
theorem eval_homogenize_stackRowPoly (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    eval (Option.elim' u (Sum.elim Y w)) (homogenize 1 (stackRowPoly bE rt pos cs r G a)) =
      stackRow bE rt pos cs r G a u Y w := by
  have h0 : (0 : Fin ν ⊕ Fin m → R) = Sum.elim (0 : Fin ν → R) (0 : Fin m → R) :=
    funext fun v => by cases v <;> rfl
  rw [eval_homogenize_one_of_totalDegree_le (totalDegree_stackRowPoly_le bE rt pos cs r G a), h0,
    eval_stackRowPoly, eval_stackRowPoly, stackRow_affine bE rt pos cs r G a u Y w]

/-! ## The accumulator relation -/

/-- The stacked accumulator instance `(cm, r, G, Ŷ, β, e, u)`: the carried point `r ∈ E^{ℓ₁}`, the
multipliers `G_l = G_{C_l}` given by `C_l ∈ E^D`, and the claim `Ŷ ∈ R ⊗ E` in its `ν`
coordinates. -/
structure StackAccInst (R E : Type*) (κ ℓ₁ s D ν t : ℕ) where
  cm : Fin κ → R
  r : Fin ℓ₁ → E
  G : Fin (s + 1) → Fin D → E
  Y : Fin ν → R
  β : Fin t → R
  e : R
  u : R

/-- The stacked accumulator relation: `A w = cm`, `‖w‖ ≤ γ` and
`∑_a pow_a(β) row_a(u, Ŷ, w) = e`, for the rows of the CCS `cs`. -/
def StackAccRel {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (inst : StackAccInst R E κ ℓ₁ s D ν t)
    (w : Fin m → R) : Prop :=
  A *ᵥ w = inst.cm ∧ N.vecNorm w ≤ γ ∧
    ∑ a : Fin ν, pow inst.β a * stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w = inst.e

/-- The all-zero accumulator, with any carried point and multipliers, holds at `w = 0`. -/
theorem stackAccRel_zero {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (γ : ℕ) (r : Fin ℓ₁ → E) (G : Fin (s + 1) → Fin D → E) :
    StackAccRel bE rt pos N A cs γ (⟨0, r, G, 0, 0, 0, 0⟩ : StackAccInst R E κ ℓ₁ s D ν t) 0 :=
  ⟨Matrix.mulVec_zero A, N.vecNorm_le_iff.mpr fun _ => by simp [N.norm_zero],
    by simp only [stackRow_zero, mul_zero, sum_const_zero]⟩

/-- The stacked accumulator as its linear equation:
`ω_{νl+b} = ∑_a pow_a(β) mulCoordCoeff(G_l, b, a)` and `c_0 = e + ∑_a pow_a(β) Ŷ_a`. -/
noncomputable def StackAccInst.toLin {κ t : ℕ} (inst : StackAccInst R E κ ℓ₁ s D ν t) :
    AccLin R E ℓ₁ ((s + 1) * ν) :=
  ⟨inst.r, fun i => ∑ a : Fin ν, pow inst.β a *
      mulCoordCoeff bE rt (inst.G (finProdFinEquiv.symm i).1) (finProdFinEquiv.symm i).2 a,
    inst.e + ∑ a : Fin ν, pow inst.β a * inst.Y a, inst.u⟩

/-- The stacked equation `∑_a pow_a(β) row_a(u, Ŷ, w) = e` is the linear equation of `toLin`,
`∑_i ω_i X_i(u, w) = e + ∑_a pow_a(β) Ŷ_a`. -/
theorem stackAccEq_iff_lin {κ t : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (w : Fin m → R) :
    ∑ a : Fin ν, pow inst.β a * stackRow bE rt pos cs inst.r inst.G a inst.u inst.Y w = inst.e ↔
      ∑ i : Fin ((s + 1) * ν), (inst.toLin bE rt).ω i *
          pointVal bE pos cs (inst.toLin bE rt).r i (inst.toLin bE rt).u w =
        (inst.toLin bE rt).c0 := by
  have h : ∑ i : Fin ((s + 1) * ν),
      (inst.toLin bE rt).ω i * pointVal bE pos cs inst.r i inst.u w =
        ∑ a : Fin ν, pow inst.β a * ∑ l, ∑ b, mulCoordCoeff bE rt (inst.G l) b a *
          pointVal bE pos cs inst.r (finProdFinEquiv (l, b)) inst.u w := by
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    simp only [StackAccInst.toLin, Equiv.symm_apply_apply, sum_mul, mul_sum]
    conv_rhs => rw [sum_comm]; enter [2, l]; rw [sum_comm]
    exact sum_congr rfl fun l _ => sum_congr rfl fun b _ => sum_congr rfl fun a _ => by ring
  change _ ↔ ∑ i : Fin ((s + 1) * ν),
    (inst.toLin bE rt).ω i * pointVal bE pos cs inst.r i inst.u w =
      inst.e + ∑ a : Fin ν, pow inst.β a * inst.Y a
  rw [h]
  simp only [stackRow_eq_sum, mul_sub, sum_sub_distrib]
  exact sub_eq_iff_eq_add

/-- `MergedValidL` at `toLin` is the stacked accumulator's equation at `r` for the rows of
`priv P`, with the fresh opening's conditions. -/
theorem mergedValidL_stack_iff [Fact q.Prime] {ℓ₀ M κ t : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : StackAccInst R E κ ℓ₁ s D ν t) (w0 w1 : Fin m → R) :
    MergedValidL cr idx bE pos b cs P x (inst.toLin bE rt) w0 w1 ↔
      (∀ y, freshNC cr idx pos (ℓ₁ := ℓ₁) b w1 y = 0) ∧
        cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
        ∑ a : Fin ν, pow inst.β a *
          stackRow bE rt pos (cs.priv P) inst.r inst.G a inst.u inst.Y w0 = inst.e :=
  and_congr_right' (and_congr_right' (stackAccEq_iff_lin bE rt pos (cs.priv P) inst w0).symm)

end ProtogaLattice.Protocols
