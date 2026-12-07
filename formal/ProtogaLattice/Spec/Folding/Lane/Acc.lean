import ProtogaLattice.Proofs.Folding.Lane.Layout
import ProtogaLattice.Spec.Folding.Stack.Acc

/-!
# DR-030: the stacked accumulator on the lane cube

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, sections 2 and 3, and
`paper/decisions/DR-027-stacked-claims.md`, sections 2, 4 and 5, which it amends. The CCS's rows
live on the lane cube `{0,1}^{ℓ₀+ℓ₁}`, the `ℓ₀` coefficient variables first, and a matrix reads the
witness through the ring entries of `Proofs.Folding.Lane.Layout`.

Setting as in `Spec.Folding.Stack.Acc`, with a layout `lay` and a CCS `cs` over `ℤ_q` whose rows are
the lane cube's points. The carried point is `r = (r_lo, r_hi) ∈ E^{ℓ₀+ℓ₁}`.

* `laneVal r i u w` is coordinate `a` of claim `l` of the witness at `r`, for `i = νl + a`. The
  witness claim `l = 0` is DR-027's, `X_{0,a} = ∑_j coord_a(eq(r_hi, j)) w_{pos j}` over the
  elements. A matrix claim is on the lane cube, `X_{l+1,a} = ∑_y coord_a(eq(r, y)) ρ_l(u, w, y)` with
  `ρ = laneRowVal`. It is linear in `(u, w)` (`laneVal_add`, `laneVal_smul`, `laneVal_zero`).
* `laneStackRow r G a u Ŷ w` is coordinate `a` of `∑_l G_l · X_l(u, w) − Ŷ`, as DR-027's
  `stackRow`. Its rows vanish exactly when `Ŷ = ∑_l G_l · X_l(u, w)` (`laneStackRows_eq_zero_iff`).
  They are DR-001's homogenized rows of degree `1` (`laneStackRowPoly`,
  `totalDegree_laneStackRowPoly_le`, `eval_homogenize_laneStackRowPoly`).
* `LaneAccRel` is DR-027's relation on these rows, for an accumulator `StackAccInst` whose carried
  point has `ℓ₀ + ℓ₁` coordinates: `A w = cm`, `‖w‖ ≤ γ` and `∑_a pow_a(β) row_a(u, Ŷ, w) = e`. The
  all-zero accumulator holds at `w = 0` (`laneAccRel_zero`). Its equation is the linear equation of
  `StackAccInst.toLin` (`laneAccEq_iff_lin`).
* `laneAccPoly` is DR-030's `Acc(X)` for the linear equation `(r, ω, c_0, u)`. The witness claim
  keeps DR-015's terms `K̃_{0,a}(X_lo) ẽ_a(X_hi) cf(w)~(X)`, with `ẽ_a` at `r_hi`. A matrix claim
  `l + 1` gives `ẽ_a(X) Ṽ_{l,a}(X)` with `ẽ_a` at `r` and `V_{l,a}(y) = ct(ê(β_lo) · ω_{l+1,a} ·
  ρ_l(u, w, y))`, so its coefficients are batched inside `ct`. `cubeSum_laneAccPoly_sub_vAccL`, the
  batching identity: `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z)` with `Z = ∑_i ω_i X_i(u, w) − c_0`
  (`laneAccZ`). `Acc` has degree at most `2` in every variable (`degreeOf_laneAccPoly_le`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D}
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₀ ℓ₁ ℓz m s : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) [Fact q.Prime]

/-! ## The claims at the carried point -/

/-- Coordinate `a` of claim `l` of the witness at `r = (r_lo, r_hi)`, for `i = νl + a`:
`X_{0,a}(u, w) = ∑_j coord_a(eq(r_hi, j)) w_{pos j}`, and
`X_{l+1,a}(u, w) = ∑_y coord_a(eq(r, y)) ρ_l(u, w, y)` over the lane cube. -/
noncomputable def laneVal (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) (u : R) (w : Fin m → R) : R :=
  Fin.cases (motive := fun _ => R)
    (∑ j, algebraMap (ZMod q) R
      (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2 j) * w (pos j))
    (fun l => ∑ y, algebraMap (ZMod q) R (eCoord bE r (finProdFinEquiv.symm i).2 y) *
      laneRowVal rt lay cs l u w y)
    (finProdFinEquiv.symm i).1

theorem laneVal_zero_idx (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (a : Fin ν) (u : R) (w : Fin m → R) :
    laneVal bE rt pos lay cs r (finProdFinEquiv (0, a)) u w =
      ∑ j, algebraMap (ZMod q) R (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) a j) * w (pos j) := by
  simp only [laneVal, Equiv.symm_apply_apply, Fin.cases_zero]

theorem laneVal_succ (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (l : Fin s) (a : Fin ν) (u : R) (w : Fin m → R) :
    laneVal bE rt pos lay cs r (finProdFinEquiv (l.succ, a)) u w =
      ∑ y, algebraMap (ZMod q) R (eCoord bE r a y) * laneRowVal rt lay cs l u w y := by
  simp only [laneVal, Equiv.symm_apply_apply, Fin.cases_succ]

theorem laneVal_add (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) (u u' : R) (w w' : Fin m → R) :
    laneVal bE rt pos lay cs r i (u + u') (w + w') =
      laneVal bE rt pos lay cs r i u w + laneVal bE rt pos lay cs r i u' w' := by
  unfold laneVal
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero, Pi.add_apply, mul_add, sum_add_distrib]
  · simp only [Fin.cases_succ, laneRowVal_add, mul_add, sum_add_distrib]

theorem laneVal_smul (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) (c u : R) (w : Fin m → R) :
    laneVal bE rt pos lay cs r i (c * u) (c • w) = c * laneVal bE rt pos lay cs r i u w := by
  unfold laneVal
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero, Pi.smul_apply, smul_eq_mul, mul_sum]
    exact sum_congr rfl fun j _ => by ring
  · simp only [Fin.cases_succ, laneRowVal_smul, mul_sum]
    exact sum_congr rfl fun y _ => by ring

theorem laneVal_zero (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) : laneVal bE rt pos lay cs r i (0 : R) 0 = 0 := by
  unfold laneVal
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero, Pi.zero_apply, mul_zero, sum_const_zero]
  · simp only [Fin.cases_succ, laneRowVal_zero, mul_zero, sum_const_zero]

/-! ## The stacked rows -/

/-- The stacked claim row `a < ν` on the lane cube: coordinate `a` of `∑_l G_l · X_l(u, w) − Ŷ`. -/
noncomputable def laneStackRow (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) : R :=
  ∑ l, mulCoord bE rt (G l) (claimOf (fun i => laneVal bE rt pos lay cs r i u w) l) a - Y a

theorem laneStackRow_eq_sum (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    laneStackRow bE rt pos lay cs r G a u Y w = ∑ l, ∑ b, mulCoordCoeff bE rt (G l) b a *
      laneVal bE rt pos lay cs r (finProdFinEquiv (l, b)) u w - Y a := by
  simp only [laneStackRow, mulCoord_eq_sum, claimOf]

theorem laneStackRow_add (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u u' : R) (Y Y' : Fin ν → R) (w w' : Fin m → R) :
    laneStackRow bE rt pos lay cs r G a (u + u') (Y + Y') (w + w') =
      laneStackRow bE rt pos lay cs r G a u Y w + laneStackRow bE rt pos lay cs r G a u' Y' w' := by
  simp only [laneStackRow_eq_sum, laneVal_add, mul_add, sum_add_distrib, Pi.add_apply]
  ring

theorem laneStackRow_smul (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (c u : R) (Y : Fin ν → R) (w : Fin m → R) :
    laneStackRow bE rt pos lay cs r G a (c * u) (c • Y) (c • w) =
      c * laneStackRow bE rt pos lay cs r G a u Y w := by
  simp only [laneStackRow_eq_sum, laneVal_smul, Pi.smul_apply, smul_eq_mul, mul_sub, mul_sum]
  congr 1
  exact sum_congr rfl fun l _ => sum_congr rfl fun b _ => by ring

/-- The rows have no constant term. -/
theorem laneStackRow_zero (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) :
    laneStackRow bE rt pos lay cs r G a (0 : R) 0 0 = 0 := by
  simp only [laneStackRow_eq_sum, laneVal_zero, mul_zero, sum_const_zero, Pi.zero_apply,
    sub_zero]

/-- The fold's combination: the rows at `ω_0 + c ω_1` are the rows at `ω_0` plus `c` times those
at `ω_1`. -/
theorem laneStackRow_add_smul (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (c u u' : R) (Y Y' : Fin ν → R)
    (w w' : Fin m → R) :
    laneStackRow bE rt pos lay cs r G a (u + c * u') (Y + c • Y') (w + c • w') =
      laneStackRow bE rt pos lay cs r G a u Y w +
        c * laneStackRow bE rt pos lay cs r G a u' Y' w' := by
  rw [laneStackRow_add, laneStackRow_smul]

theorem laneStackRow_affine (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R) (w : Fin m → R) :
    laneStackRow bE rt pos lay cs r G a u Y w = u * laneStackRow bE rt pos lay cs r G a 1 0 0 +
      (laneStackRow bE rt pos lay cs r G a 1 Y w - laneStackRow bE rt pos lay cs r G a 1 0 0) := by
  have h1 := laneStackRow_add_smul bE rt pos lay cs r G a u 0 1 Y 0 w 0
  have h2 := laneStackRow_add_smul bE rt pos lay cs r G a 1 1 0 0 Y 0 w
  simp only [zero_add, mul_one, smul_zero, add_zero, one_mul, one_smul] at h1 h2
  rw [h1, h2]
  ring

/-- The `ν` rows vanish exactly when `Ŷ = ∑_l G_l · X_l(u, w)` in `R ⊗ E`. -/
theorem laneStackRows_eq_zero_iff (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E) (u : R) (Y : Fin ν → R)
    (w : Fin m → R) :
    (∀ a, laneStackRow bE rt pos lay cs r G a u Y w = 0) ↔
      Y = ∑ l, mulCoord bE rt (G l) (claimOf (fun i => laneVal bE rt pos lay cs r i u w) l) := by
  rw [funext_iff]
  refine forall_congr' fun a => ?_
  rw [laneStackRow, Finset.sum_apply (M := fun _ : Fin ν => R), sub_eq_zero, eq_comm]

/-! ## The rows as DR-001's homogenized rows of degree `1` -/

/-- The claim coordinate `X_i(1, w)` as a polynomial in `(Ŷ, w)` of degree `1`. -/
noncomputable def laneValPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) : MvPolynomial (Fin ν ⊕ Fin m) R :=
  Fin.cases (motive := fun _ => MvPolynomial (Fin ν ⊕ Fin m) R)
    (∑ j, C (algebraMap (ZMod q) R
      (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2 j)) *
        X (Sum.inr (pos j)))
    (fun l => ∑ y, C (algebraMap (ZMod q) R (eCoord bE r (finProdFinEquiv.symm i).2 y)) *
      (C (algebraMap (ZMod q) R (cs.M l y fun _ => false)) +
        ∑ k, C (laneEntry rt lay cs l y k) * X (Sum.inr k)))
    (finProdFinEquiv.symm i).1

theorem eval_laneValPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) (Y : Fin ν → R) (w : Fin m → R) :
    eval (Sum.elim Y w) (laneValPoly bE rt pos lay cs r i) = laneVal bE rt pos lay cs r i 1 w := by
  unfold laneValPoly laneVal
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero, map_sum, eval_mul, eval_C, eval_X, Sum.elim_inr]
  · simp only [Fin.cases_succ, map_sum, map_add, eval_mul, eval_C, eval_X, Sum.elim_inr,
      laneRowVal, mul_one]

theorem totalDegree_laneValPoly_le (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (i : Fin ((s + 1) * ν)) :
    (laneValPoly bE rt pos lay cs r i).totalDegree ≤ 1 := by
  have hX : ∀ (c : R) (v : Fin ν ⊕ Fin m), (C c * X v : MvPolynomial (Fin ν ⊕ Fin m) R).totalDegree ≤ 1 :=
    fun c v => (totalDegree_mul _ _).trans (by
      rw [totalDegree_C, zero_add]
      exact totalDegree_X_le _)
  unfold laneValPoly
  refine Fin.cases ?_ (fun l => ?_) (finProdFinEquiv.symm i).1
  · simp only [Fin.cases_zero]
    exact totalDegree_finsetSum_le fun j _ => hX _ _
  · simp only [Fin.cases_succ]
    refine totalDegree_finsetSum_le fun y _ => (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    refine (totalDegree_add _ _).trans (max_le (by rw [totalDegree_C]; exact Nat.zero_le _) ?_)
    exact totalDegree_finsetSum_le fun k _ => hX _ _

/-- The stacked claim row `a` before homogenization, as a polynomial in `(Ŷ, w)` of degree `1`:
`∑_{l,b} mulCoordCoeff(G_l, b, a) X_{νl+b}(1, w) − Ŷ_a`. -/
noncomputable def laneStackRowPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E) (a : Fin ν) :
    MvPolynomial (Fin ν ⊕ Fin m) R :=
  ∑ l, ∑ b, C (mulCoordCoeff bE rt (G l) b a) *
    laneValPoly bE rt pos lay cs r (finProdFinEquiv (l, b)) - X (Sum.inl a)

theorem eval_laneStackRowPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (Y : Fin ν → R) (w : Fin m → R) :
    eval (Sum.elim Y w) (laneStackRowPoly bE rt pos lay cs r G a) =
      laneStackRow bE rt pos lay cs r G a 1 Y w := by
  simp only [laneStackRowPoly, laneStackRow_eq_sum, map_sub, map_sum, eval_mul, eval_C,
    eval_laneValPoly, eval_X, Sum.elim_inl]

theorem totalDegree_laneStackRowPoly_le (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E) (a : Fin ν) :
    (laneStackRowPoly bE rt pos lay cs r G a).totalDegree ≤ 1 :=
  (totalDegree_sub _ _).trans (max_le (totalDegree_finsetSum_le fun l _ =>
    totalDegree_finsetSum_le fun b _ => (totalDegree_mul _ _).trans (by
      rw [totalDegree_C, zero_add]
      exact totalDegree_laneValPoly_le bE rt pos lay cs r _)) (totalDegree_X_le _))

/-- The homogenized row at `(u, Ŷ, w)` is `laneStackRow r G a u Ŷ w`. -/
theorem eval_homogenize_laneStackRowPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E) (a : Fin ν) (u : R) (Y : Fin ν → R)
    (w : Fin m → R) :
    eval (Option.elim' u (Sum.elim Y w)) (homogenize 1 (laneStackRowPoly bE rt pos lay cs r G a)) =
      laneStackRow bE rt pos lay cs r G a u Y w := by
  have h0 : (0 : Fin ν ⊕ Fin m → R) = Sum.elim (0 : Fin ν → R) (0 : Fin m → R) :=
    funext fun v => by cases v <;> rfl
  rw [eval_homogenize_one_of_totalDegree_le
      (totalDegree_laneStackRowPoly_le bE rt pos lay cs r G a), h0,
    eval_laneStackRowPoly, eval_laneStackRowPoly, laneStackRow_affine bE rt pos lay cs r G a u Y w]

/-! ## The accumulator relation -/

/-- The stacked accumulator relation on the lane cube: `A w = cm`, `‖w‖ ≤ γ` and
`∑_a pow_a(β) row_a(u, Ŷ, w) = e`, for the rows of the CCS `cs`. -/
def LaneAccRel {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w : Fin m → R) : Prop :=
  A *ᵥ w = inst.cm ∧ N.vecNorm w ≤ γ ∧
    ∑ a : Fin ν, pow inst.β a *
      laneStackRow bE rt pos lay cs inst.r inst.G a inst.u inst.Y w = inst.e

/-- The all-zero accumulator, with any carried point and multipliers, holds at `w = 0`. -/
theorem laneAccRel_zero {κ t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (γ : ℕ) (r : Fin (ℓ₀ + ℓ₁) → E)
    (G : Fin (s + 1) → Fin D → E) :
    LaneAccRel bE rt pos lay N A cs γ
      (⟨0, r, G, 0, 0, 0, 0⟩ : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) 0 :=
  ⟨Matrix.mulVec_zero A, N.vecNorm_le_iff.mpr fun _ => by simp [N.norm_zero],
    by simp only [laneStackRow_zero, mul_zero, sum_const_zero]⟩

/-- The stacked equation `∑_a pow_a(β) row_a(u, Ŷ, w) = e` is the linear equation of `toLin`,
`∑_i ω_i X_i(u, w) = e + ∑_a pow_a(β) Ŷ_a`. -/
theorem laneAccEq_iff_lin {κ t : ℕ} (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w : Fin m → R) :
    ∑ a : Fin ν, pow inst.β a *
        laneStackRow bE rt pos lay cs inst.r inst.G a inst.u inst.Y w = inst.e ↔
      ∑ i : Fin ((s + 1) * ν), (inst.toLin bE rt).ω i *
          laneVal bE rt pos lay cs (inst.toLin bE rt).r i (inst.toLin bE rt).u w =
        (inst.toLin bE rt).c0 := by
  have h : ∑ i : Fin ((s + 1) * ν),
      (inst.toLin bE rt).ω i * laneVal bE rt pos lay cs inst.r i inst.u w =
        ∑ a : Fin ν, pow inst.β a * ∑ l, ∑ b, mulCoordCoeff bE rt (inst.G l) b a *
          laneVal bE rt pos lay cs inst.r (finProdFinEquiv (l, b)) inst.u w := by
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
    simp only [StackAccInst.toLin, Equiv.symm_apply_apply, sum_mul, mul_sum]
    conv_rhs => rw [sum_comm]; enter [2, l]; rw [sum_comm]
    exact sum_congr rfl fun l _ => sum_congr rfl fun b _ => sum_congr rfl fun a _ => by ring
  change _ ↔ ∑ i : Fin ((s + 1) * ν),
    (inst.toLin bE rt).ω i * laneVal bE rt pos lay cs inst.r i inst.u w =
      inst.e + ∑ a : Fin ν, pow inst.β a * inst.Y a
  rw [h]
  simp only [laneStackRow_eq_sum, mul_sub, sum_sub_distrib]
  exact sub_eq_iff_eq_add

/-! ## The accumulator's term of the merged sum-check -/

variable (ctw : CtTwist E D) {M : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)

/-- `V_{l,a}(y) = ct(ê(β_lo) · c · ρ_l(u, w, y))` for the weight `c`, on the lane cube. -/
noncomputable def laneAccV (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (c : R) (βlo : Fin ℓ₀ → E)
    (l : Fin s) (u : R) (w : Fin m → R) (y : Fin (ℓ₀ + ℓ₁) → Bool) : E :=
  ctAt cr ctw (eqLo idx βlo) (c * laneRowVal rt lay cs l u w y)

/-- DR-030's `Acc(X)` for the linear equation with weights `ω` at `r`: the witness claim's terms
`K̃_{0,a}(X_lo) ẽ_a(X_hi) cf(w)~(X)` with `ẽ_a` at `r_hi`, and each matrix claim's terms
`ẽ_a(X) Ṽ_{l,a}(X)` with `ẽ_a` at `r`. -/
noncomputable def laneAccPoly (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) :
    MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  (∑ a : Fin ν,
    rename (Fin.castAdd ℓ₁) (mle (K := E) (kVecL cr ctw idx (ω (finProdFinEquiv (0, a))) βlo)) *
      rename (Fin.natAdd ℓ₀) (mle (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) a)) *
      mle (cfVec idx fun j => cr.rep (w (pos j)))) +
  ∑ l : Fin s, ∑ a : Fin ν, mle (eCoord bE r a) *
    mle (K := E) (laneAccV rt lay ctw idx cs (ω (finProdFinEquiv (l.succ, a))) βlo l u w)

/-- `Z = ∑_i ω_i X_i(u, w) − c_0`, zero exactly when the accumulator's linear equation holds. -/
noncomputable def laneAccZ (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (ω : Fin ((s + 1) * ν) → R) (c0 u : R) (w : Fin m → R) : R :=
  ∑ i : Fin ((s + 1) * ν), ω i * laneVal bE rt pos lay cs r i u w - c0

/-- The batching identity on the lane cube: `∑_x Acc(x) − v_acc = ct(ê(β_lo) · Z)`. -/
theorem cubeSum_laneAccPoly_sub_vAccL (hDM : D ≤ M) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (c0 u : R)
    (w : Fin m → R) :
    cubeSum (laneAccPoly bE rt pos lay ctw idx cs r ω βlo u w) - vAccL cr ctw idx βlo c0 =
      ctAt cr ctw (eqLo idx βlo) (laneAccZ bE rt pos lay cs r ω c0 u w) := by
  have h0 : ∀ a : Fin ν, ∑ x : Fin (ℓ₀ + ℓ₁) → Bool, eval (cube x)
      (rename (Fin.castAdd ℓ₁) (mle (K := E) (kVecL cr ctw idx (ω (finProdFinEquiv (0, a))) βlo)) *
        rename (Fin.natAdd ℓ₀) (mle (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) a)) *
        mle (cfVec idx fun j => cr.rep (w (pos j)))) =
      ctAt cr ctw (eqLo idx βlo) (ω (finProdFinEquiv (0, a)) *
        laneVal bE rt pos lay cs r (finProdFinEquiv (0, a)) u w) := fun a => by
    rw [← (Fin.appendEquiv ℓ₀ ℓ₁).sum_comp, Fintype.sum_prod_type, sum_comm]
    simp only [show ∀ y : (Fin ℓ₀ → Bool) × (Fin ℓ₁ → Bool),
      (Fin.appendEquiv ℓ₀ ℓ₁) y = Fin.append y.1 y.2 from fun _ => rfl, eval_mul,
      eval_cube_rename_castAdd, eval_cube_rename_natAdd, Fin.append_left, Fin.append_right,
      eval_cube_mle, Algebra.algebraMap_self, RingHom.id_apply, cfVec]
    rw [laneVal_zero_idx, mul_sum, ctAt_sum]
    refine sum_congr rfl fun j _ => ?_
    conv_rhs => rw [mul_left_comm, ctAt_algebraMap_mul, ← sum_kVecL_mul cr ctw idx hDM, mul_sum]
    refine sum_congr rfl fun x _ => ?_
    ring
  have h1 : ∀ (l : Fin s) (a : Fin ν), ∑ x : Fin (ℓ₀ + ℓ₁) → Bool, eval (cube x)
      (mle (eCoord bE r a) * mle (K := E)
        (laneAccV rt lay ctw idx cs (ω (finProdFinEquiv (l.succ, a))) βlo l u w)) =
      ctAt cr ctw (eqLo idx βlo) (ω (finProdFinEquiv (l.succ, a)) *
        laneVal bE rt pos lay cs r (finProdFinEquiv (l.succ, a)) u w) := fun l a => by
    simp only [eval_mul, eval_cube_mle, Algebra.algebraMap_self, RingHom.id_apply, laneAccV]
    rw [laneVal_succ, mul_sum, ctAt_sum]
    refine sum_congr rfl fun y _ => ?_
    rw [mul_left_comm, ctAt_algebraMap_mul]
  have hsplit : ∑ i : Fin ((s + 1) * ν), ctAt cr ctw (eqLo idx βlo)
      (ω i * laneVal bE rt pos lay cs r i u w) =
      ∑ a : Fin ν, ctAt cr ctw (eqLo idx βlo) (ω (finProdFinEquiv (0, a)) *
        laneVal bE rt pos lay cs r (finProdFinEquiv (0, a)) u w) +
      ∑ l : Fin s, ∑ a : Fin ν, ctAt cr ctw (eqLo idx βlo) (ω (finProdFinEquiv (l.succ, a)) *
        laneVal bE rt pos lay cs r (finProdFinEquiv (l.succ, a)) u w) := by
    rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type, Fin.sum_univ_succ]
  rw [laneAccZ, ctAt_sub, vAccL, sub_left_inj, ctAt_sum, hsplit, cubeSum, laneAccPoly]
  simp only [map_add, map_sum, sum_add_distrib]
  congr 1
  · rw [sum_comm]
    exact sum_congr rfl fun a _ => h0 a
  · rw [sum_comm]
    refine sum_congr rfl fun l _ => ?_
    rw [sum_comm]
    exact sum_congr rfl fun a _ => h1 l a

/-- `Acc` has degree at most `2` in every variable. -/
theorem degreeOf_laneAccPoly_le (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (laneAccPoly bE rt pos lay ctw idx cs r ω βlo u w).degreeOf i ≤ 2 := by
  refine (degreeOf_add_le _ _ _).trans (max_le ?_ ?_)
  · refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun a _ => ?_)
    refine (degreeOf_mul_le _ _ _).trans ?_
    refine le_trans (Nat.add_le_add_right (degreeOf_mul_le _ _ _) _) ?_
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · rw [degreeOf_rename_of_injective (Fin.castAdd_injective ℓ₀ ℓ₁),
        degreeOf_rename_eq_zero (Fin.natAdd_injective ℓ₁ ℓ₀) _ fun k =>
          (castAdd_ne_natAdd j k).symm]
      have := degreeOf_mle_le (E := E) (K := E)
        (kVecL cr ctw idx (ω (finProdFinEquiv (0, a))) βlo) j
      have := degreeOf_mle_le (E := E) (cfVec idx fun j => cr.rep (w (pos j))) (Fin.castAdd ℓ₁ j)
      omega
    · rw [degreeOf_rename_eq_zero (Fin.castAdd_injective ℓ₀ ℓ₁) _ fun k =>
          castAdd_ne_natAdd k j,
        degreeOf_rename_of_injective (Fin.natAdd_injective ℓ₁ ℓ₀)]
      have := degreeOf_mle_le (E := E) (eCoord bE (fun k => r (Fin.natAdd ℓ₀ k)) a) j
      have := degreeOf_mle_le (E := E) (cfVec idx fun j => cr.rep (w (pos j))) (Fin.natAdd ℓ₀ j)
      omega
  · refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun l _ => ?_)
    refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun a _ => ?_)
    refine (degreeOf_mul_le _ _ _).trans ?_
    have := degreeOf_mle_le (E := E) (eCoord bE r a) i
    have := degreeOf_mle_le (E := E) (K := E)
      (laneAccV rt lay ctw idx cs (ω (finProdFinEquiv (l.succ, a))) βlo l u w) i
    omega

end ProtogaLattice.Protocols
