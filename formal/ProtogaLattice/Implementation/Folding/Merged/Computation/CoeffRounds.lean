import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover

/-!
# DR-015's merged sum-check: the coefficient rounds from the accumulator's claims

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, section 2. The honest prover
`mergedHonestLC` sends, in round `i < ℓ₀`, the message `X ↦ ∑_x Q(ρ_0, …, ρ_{i−1}, X, x)`, a sum
over the remaining coefficient bits and every position. In the accumulator's term
`γ² ∑_{l,a} K̃_{2l+a}(X_lo) · ẽ_a(X_hi) · L̃_l(X)` the positions are all summed over the cube, so
the term is `γ²` times the round's message of `∑_i K̃_i(X_lo) · X̃_i(X_lo)` on the `ℓ₀` coefficient
variables alone, where `X_{2l+a} = ∑_j coord_a(eq(r, j)) L_l(u, w_0)_j` are the accumulator's
claims at its own point `r` (`accClaimsC`) and `X̃_i` the multilinear extension of `X_i`'s
coefficients in the layout `idx` (`cfLoC`).

* `honest_msgs_castAdd`: if summing the last `b` variables of `Q` over the cube gives `P`, the
  honest messages of `Q` in its first `a` rounds are those of `P`.
* `aeval_append_tabPoly`: the bits `z` put in the last `b` variables of a table's multilinear
  extension give the extension of the table at `(·, z)`.
* `sum_eCoord_mul_cfTab`: `∑_j e_a(j) · cf(v_j)_{idx(x)} = cf(∑_j coord_a(eq(r, j)) v_j)_{idx(x)}`.
* `sum_aeval_accTerm`: the accumulator's term summed over the positions is `accLoVPoly`'s.
* `msgs_mergedHonestLC_coeff`: in round `i < ℓ₀`, `mergedHonestLC`'s message is the message of
  `Q` with the tables `L_l` zero plus `γ²` times `accLoVPoly`'s message on the claims at `r`.
* `accClaimsC_fold`: the claims are linear in the slack and the witness, so at the fold
  `(u₀ + c, w₀ + c w₁)` of `(u₀, w₀)` and `(1, w₁)` they are `X(u₀, w₀) + c · X(1, w₁)`.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

/-! ## Summing the last variables first -/

section Generic

variable {R : Type*} [CommRing R]

/-- In a round `i < a`, the substitution at the bits `(y, z)` is the round's substitution at `y`
in the first `a` variables, then the bits `z`. -/
theorem roundPt_append {a b : ℕ} (r : Fin (a + b) → R) (y : Fin a → Bool) (z : Fin b → Bool)
    (i : Fin a) :
    roundPt r (Fin.append y z) (Fin.castAdd b i) =
      Fin.append (roundPt (fun j => r (Fin.castAdd b j)) y i)
        fun j => Polynomial.C (cube z j) := by
  funext j
  refine Fin.addCases (fun j => ?_) (fun j => ?_) j
  · have hlt : Fin.castAdd b j < Fin.castAdd b i ↔ j < i := by
      rw [Fin.lt_def, Fin.lt_def, Fin.val_castAdd, Fin.val_castAdd]
    simp only [roundPt, Fin.append_left, cube, hlt, (Fin.castAdd_injective a b).eq_iff]
  · have hlt : ¬ Fin.natAdd a j < Fin.castAdd b i := by
      rw [Fin.lt_def, Fin.val_natAdd, Fin.val_castAdd]
      have := i.isLt
      omega
    have hne : Fin.natAdd a j ≠ Fin.castAdd b i := by
      rw [Ne, Fin.ext_iff, Fin.val_natAdd, Fin.val_castAdd]
      have := i.isLt
      omega
    simp only [roundPt, Fin.append_right, cube, hlt, hne, ite_false]

/-- If summing the last `b` variables of `Q` over the cube gives `P`, the honest messages of `Q`
in its first `a` rounds are `P`'s, on the first `a` challenges. -/
theorem honest_msgs_castAdd {a b : ℕ} (Q : MvPolynomial (Fin (a + b)) R)
    (P : MvPolynomial (Fin a) R)
    (h : ∑ z : Fin b → Bool,
      aeval (Fin.append X fun j => C (cube z j) : Fin (a + b) → MvPolynomial (Fin a) R) Q = P)
    (r : Fin (a + b) → R) (i : Fin a) :
    (honest Q).msgs r (Fin.castAdd b i) = (honest P).msgs (fun j => r (Fin.castAdd b j)) i := by
  have hcomp : ∀ (y : Fin a → Bool) (z : Fin b → Bool),
      aeval (roundPt r (Fin.append y z) (Fin.castAdd b i)) Q =
        aeval (roundPt (fun j => r (Fin.castAdd b j)) y i)
          (aeval (Fin.append X fun j => C (cube z j) : Fin (a + b) → MvPolynomial (Fin a) R) Q) := by
    intro y z
    rw [roundPt_append, ← AlgHom.comp_apply, comp_aeval]
    congr 2
    funext j
    refine Fin.addCases (fun j => ?_) (fun j => ?_) j
    · rw [Fin.append_left, Fin.append_left, aeval_X]
    · rw [Fin.append_right, Fin.append_right, aeval_C, Polynomial.algebraMap_eq]
  have hfilt : ∀ (y : Fin a → Bool) (z : Fin b → Bool),
      (∀ j, j ≤ Fin.castAdd b i → Fin.append y z j = false) ↔ ∀ j, j ≤ i → y j = false := by
    intro y z
    constructor
    · intro hy j hj
      have h' := hy (Fin.castAdd b j) (by rw [Fin.le_def, Fin.val_castAdd, Fin.val_castAdd]; exact hj)
      rwa [Fin.append_left] at h'
    · intro hy j
      refine Fin.addCases (fun j hj => ?_) (fun j hj => ?_) j
      · rw [Fin.append_left]
        exact hy j (by rwa [Fin.le_def, Fin.val_castAdd, Fin.val_castAdd] at hj)
      · rw [Fin.le_def, Fin.val_natAdd, Fin.val_castAdd] at hj
        omega
  rw [honest_msgs_eq, honest_msgs_eq, ← h, sum_filter, sum_filter,
    ← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type]
  refine sum_congr rfl fun y _ => ?_
  simp only [show ∀ z, (Fin.appendEquiv a b) (y, z) = Fin.append y z from fun _ => rfl, hfilt]
  by_cases hy : ∀ j, j ≤ i → y j = false
  · simp only [ite_eq_left hy, map_sum]
    exact sum_congr rfl fun z _ => hcomp y z
  · simp only [ite_eq_right hy, sum_const_zero]

/-- The honest messages of a sum are the sums of the messages. -/
theorem honest_msgs_add {ℓ : ℕ} (P Q : MvPolynomial (Fin ℓ) R) (r : Fin ℓ → R) (i : Fin ℓ) :
    (honest (P + Q)).msgs r i = (honest P).msgs r i + (honest Q).msgs r i := by
  simp only [honest_msgs_eq, map_add, sum_add_distrib]

/-- The honest messages of `c Q` are `c` times `Q`'s. -/
theorem honest_msgs_C_mul {ℓ : ℕ} (c : R) (Q : MvPolynomial (Fin ℓ) R) (r : Fin ℓ → R)
    (i : Fin ℓ) :
    (honest (C c * Q)).msgs r i = Polynomial.C c * (honest Q).msgs r i := by
  simp only [honest_msgs_eq, map_mul, aeval_C, Polynomial.algebraMap_eq, mul_sum]

/-- `∏_j (C(cube z j) if w_j, else 1 − C(cube z j))` is `1` at `w = z` and `0` elsewhere. -/
theorem prod_C_cube_eq {a b : ℕ} (w z : Fin b → Bool) :
    (∏ j, if w j then (C (cube z j) : MvPolynomial (Fin a) R) else 1 - C (cube z j)) =
      if w = z then 1 else 0 := by
  have h : ∀ j, (if w j then (C (cube z j) : MvPolynomial (Fin a) R) else 1 - C (cube z j)) =
      if w j = z j then 1 else 0 := fun j => by
    simp only [cube]
    cases w j <;> cases z j <;> simp
  simp only [h, prod_boole, mem_univ, true_implies, funext_iff]

/-- The bits `z` put in the last `b` variables of a table's multilinear extension give the
extension of the table at `(·, z)`. -/
theorem aeval_append_tabPoly {a b : ℕ} (z : Fin b → Bool) (T : (Fin (a + b) → Bool) → R) :
    aeval (Fin.append X fun j => C (cube z j) : Fin (a + b) → MvPolynomial (Fin a) R)
        (VPoly.tabPoly T) =
      VPoly.tabPoly fun y => T (Fin.append y z) := by
  simp only [VPoly.tabPoly, map_sum, map_mul, aeval_C, algebraMap_eq, map_prod,
    apply_ite (aeval _), aeval_X, map_sub, map_one]
  rw [← (Fin.appendEquiv a b).sum_comp, Fintype.sum_prod_type]
  refine sum_congr rfl fun y _ => ?_
  simp only [show ∀ w, (Fin.appendEquiv a b) (y, w) = Fin.append y w from fun _ => rfl,
    Fin.prod_univ_add, Fin.append_left, Fin.append_right, prod_C_cube_eq, mul_ite, mul_one,
    mul_zero, sum_ite_eq', mem_univ, ite_true]

/-- The multilinear extension of a constant table is the constant. -/
theorem tabPoly_const {n : ℕ} (c : R) : VPoly.tabPoly (fun _ : Fin n → Bool => c) = C c := by
  rw [VPoly.tabPoly, ← mul_sum, sum_prod_cube, mul_one]

/-- A sum of multiples of multilinear extensions is the extension of the sum of the tables. -/
theorem sum_C_mul_tabPoly {n : ℕ} {ι : Type*} [Fintype ι] (c : ι → R)
    (T : ι → (Fin n → Bool) → R) :
    ∑ z, C (c z) * VPoly.tabPoly (T z) = VPoly.tabPoly fun y => ∑ z, c z * T z y := by
  simp only [VPoly.tabPoly, mul_sum, map_sum, map_mul, sum_mul]
  rw [sum_comm]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

end Generic

variable {q r μ M : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] {ℓ₀ ℓ₁ s n t : ℕ}

/-! ## The accumulator's term on the coefficient variables -/

/-- The coefficients of `p` in the layout `idx`: at `x`, coefficient `idx(x)` of `p` in `E`, and
`0` in the slots past `μ`. `cfTab` is it at each position. -/
def cfLoC (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (p : RqC q μ) : (Fin ℓ₀ → Bool) → Fq2 q r :=
  fun x => Fq2.ofBase (if ht : (idx x : ℕ) < μ then p.coeff ⟨_, ht⟩ else 0)

/-- The accumulator's claims at its point `r`: `X_{2l+a} = ∑_j coord_a(eq(r, j)) L_l(u, w_0)_j`
(`claimsOfVec` of `claimLC`), what `mergedHonestLC` sends as `Y'_0` at `ρ_hi = r`. -/
def accClaimsC (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (w0 : Fin (2 ^ ℓ₁) → RqC q μ)
    (i : Fin ((s + 1) * 2)) : RqC q μ :=
  claimsOfVec (Vector.ofFn (claimLC cs L.u w0 (finProdFinEquiv.symm i).1)) L.r
    (finProdFinEquiv.symm i).2

/-- `∑_i K̃_i(X) · X̃_i(X)` on the coefficient variables: `kT i` the vector `K_i` and `X̃_i` the
multilinear extension of `X_i`'s coefficients in the layout `idx`. -/
def accLoVPoly (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (kT : Fin n → (Fin ℓ₀ → Bool) → Fq2 q r)
    (X : Fin n → RqC q μ) : VPoly (Fq2 q r) ℓ₀ :=
  VPoly.sumList (List.ofFn fun i => .mul (.tab (kT i)) (.tab (cfLoC idx (X i))))

/-- `∑_j e_a(j) · cf(v_j)_{idx(x)} = cf(∑_j coord_a(eq(r, j)) v_j)_{idx(x)}`: the coefficient
tables of `v` summed against `e_a` over the positions are the coefficients of `v`'s claim. -/
theorem sum_eCoord_mul_cfTab (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (v : Fin (2 ^ ℓ₁) → RqC q μ)
    (rc : Fin ℓ₁ → Fq2 q r) (a : Fin 2) (y : Fin ℓ₀ → Bool) :
    ∑ z : Fin ℓ₁ → Bool, eCoordC (eqVec rc) a z * cfTab idx (binEquiv ℓ₁) v (Fin.append y z) =
      cfLoC idx (claimsOfVec (Vector.ofFn v) rc a) y := by
  simp only [eCoordC, cfTab, cfLoC, Fin.append_left, Fin.append_right]
  split_ifs with ht
  · simp only [ofBase_eq_algebraMap, ← map_mul, ← map_sum]
    congr 1
    have hz : ∀ p : RqC q μ, toZ (p.coeff ⟨_, ht⟩) = RqC.zcoeff p ⟨_, ht⟩ := fun _ => rfl
    rw [hz, claimsOfVec, map_sumCube (fun p => RqC.zcoeff p ⟨_, ht⟩)
      (fun p p' => by rw [RqC.zcoeff_add]; rfl)]
    refine sum_congr rfl fun z _ => ?_
    simp only [RqC.scale, RqC.zcoeff_ofFn, toZ_mul, cubeGet_eqVec, eqVal_cube,
      Vector.getElem_ofFn]
  · simp only [ofBase_eq_algebraMap, toZ_zero, map_zero, mul_zero, sum_const_zero]

/-- The accumulator's term of `mergedVPoly` on the tables `L_l = cf(v_l)`, summed over the
positions, is `accLoVPoly` on the claims of the `v_l` at `r`. -/
theorem sum_aeval_accTerm (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (kT : Fin ((s + 1) * 2) → (Fin ℓ₀ → Bool) → Fq2 q r) (rc : Fin ℓ₁ → Fq2 q r)
    (v : Fin (s + 1) → Fin (2 ^ ℓ₁) → RqC q μ) :
    ∑ z : Fin ℓ₁ → Bool, aeval (Fin.append X fun j => C (cube z j) :
        Fin (ℓ₀ + ℓ₁) → MvPolynomial (Fin ℓ₀) (Fq2 q r))
      (VPoly.toMv (VPoly.sumList (List.ofFn fun i : Fin ((s + 1) * 2) =>
        .mul (.mul (.tab fun x => kT i fun j => x (Fin.castAdd ℓ₁ j))
            (.tab fun x => eCoordC (eqVec rc) (finProdFinEquiv.symm i).2
              fun j => x (Fin.natAdd ℓ₀ j)))
          (.tab (cfTab idx (binEquiv ℓ₁) (v (finProdFinEquiv.symm i).1)))))) =
      VPoly.toMv (accLoVPoly idx kT fun i =>
        claimsOfVec (Vector.ofFn (v (finProdFinEquiv.symm i).1)) rc (finProdFinEquiv.symm i).2) := by
  simp only [accLoVPoly, VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, Function.comp_def,
    VPoly.toMv_mul, VPoly.toMv_tab, map_sum, map_mul, aeval_append_tabPoly, Fin.append_left,
    Fin.append_right, tabPoly_const]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  simp only [mul_assoc, ← mul_sum]
  congr 1
  rw [sum_C_mul_tabPoly]
  congr 1
  funext y
  exact sum_eCoord_mul_cfTab idx _ rc _ y

/-! ## The coefficient rounds of the honest prover -/

/-- The sum-check of `mergedHonestLC` is the honest prover of `mergedVPoly` on its tables. -/
theorem toSpec_sc_mergedHonestLC (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) :
    ((mergedHonestLC (t := t) b idx cs L w0 w1).sc α βlo γ).run.toSpec =
      honest (VPoly.toMv (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
        (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
        (eCoordC (eqVec L.r)) (fun l => cfTab idx (binEquiv ℓ₁) (claimLC cs L.u w0 l)) α γ)) := by
  show SumcheckProverC.toSpec (TExpr.prover (mergedTabs (eqVec α)
    (cfTabVec idx (binEquiv ℓ₁) w1) _ _ _ _) (mergedTExpr b cs γ)) = _
  rw [TExpr.toSpec_prover, toV_mergedTExpr, toSpec_prover]
  simp only [Fin.getElem_fin, Vector.getElem_ofFn, cubeGet_ofFn, cubeGet_mulVecVec, cfTabVec]

/-- The coefficient rounds from the accumulator's claims: on the challenge path `ρ`, the message
of `mergedHonestLC` in round `i < ℓ₀` is the message of `Q` with the accumulator's tables `L_l`
zero, plus `γ²` times the message of `∑_i K̃_i(X_lo) · X̃_i(X_lo)` on the coefficient variables,
for the accumulator's claims `X_i` at its point `r` (`accClaimsC`). -/
theorem msgs_mergedHonestLC_coeff (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s) (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2))
    (w0 w1 : Fin (2 ^ ℓ₁) → RqC q μ) (α : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (βlo : Fin ℓ₀ → Fq2 q r)
    (γ : Fq2 q r) (ρ : Fin (ℓ₀ + ℓ₁) → Fq2 q r) (i : Fin ℓ₀) :
    (((mergedHonestLC (t := t) b idx cs L w0 w1).sc α βlo γ).run.msgs ρ
        (Fin.castAdd ℓ₁ i)).toPoly =
      ((VPoly.prover (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
          (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
          (eCoordC (eqVec L.r)) (fun _ _ => 0) α γ)).msgs ρ (Fin.castAdd ℓ₁ i)).toPoly +
        Polynomial.C (γ ^ 2) * ((VPoly.prover (accLoVPoly idx (fun i => kVecP idx (L.ω i) βlo)
          (accClaimsC cs L w0))).msgs (fun j => ρ (Fin.castAdd ℓ₁ j)) i).toPoly := by
  have hm : ∀ {ℓ : ℕ} (P : SumcheckProverC (Fq2 q r) ℓ) (ρ : Fin ℓ → Fq2 q r) (i : Fin ℓ),
      (P.msgs ρ i).toPoly = P.toSpec.msgs ρ i := fun _ _ _ => rfl
  rw [hm, hm, hm, toSpec_sc_mergedHonestLC, toSpec_prover, toSpec_prover]
  have hsplit : ∀ LT : Fin (s + 1) → (Fin (ℓ₀ + ℓ₁) → Bool) → Fq2 q r,
      VPoly.toMv (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
        (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
        (eCoordC (eqVec L.r)) LT α γ) =
      VPoly.toMv (mergedVPoly b cs (cfTab idx (binEquiv ℓ₁) w1)
        (fun l => mulVecTab cs l (decodeC w1)) (fun i => kVecP idx (L.ω i) βlo)
        (eCoordC (eqVec L.r)) (fun _ _ => 0) α γ) +
      C (γ ^ 2) * VPoly.toMv (VPoly.sumList (List.ofFn fun i : Fin ((s + 1) * 2) =>
        .mul (.mul (.tab fun x => kVecP idx (L.ω i) βlo fun j => x (Fin.castAdd ℓ₁ j))
            (.tab fun x => eCoordC (eqVec L.r) (finProdFinEquiv.symm i).2
              fun j => x (Fin.natAdd ℓ₀ j)))
          (.tab (LT (finProdFinEquiv.symm i).1)))) := fun LT => by
    simp only [mergedVPoly, VPoly.toMv_add, VPoly.toMv_mul, VPoly.toMv_const, VPoly.toMv_tab,
      VPoly.toMv_sumList, List.map_ofFn, List.sum_ofFn, Function.comp_def, tabPoly_const, C_0,
      mul_zero, sum_const_zero, add_zero]
  rw [hsplit, honest_msgs_add, honest_msgs_C_mul,
    honest_msgs_castAdd _ _ (sum_aeval_accTerm idx _ L.r (claimLC cs L.u w0)) ρ i]
  rfl

/-! ## The claims at a fold -/

/-- The accumulator's claims are linear in its slack and witness: at the fold `(u₀ + c, w₀ + c w₁)`
of `(u₀, w₀)` and `(1, w₁)` by `c`, at the same point, they are `X(u₀, w₀) + c · X(1, w₁)`. -/
theorem accClaimsC_fold [NeZero μ] (cs : FqCCS q (2 ^ ℓ₁) (2 ^ ℓ₁) s)
    (L : AccLin (RqC q μ) (Fq2 q r) ℓ₁ ((s + 1) * 2)) (u₀ c : RqC q μ)
    (w₀ w₁ : Fin (2 ^ ℓ₁) → RqC q μ) (hu : L.u = u₀ + c) (i : Fin ((s + 1) * 2)) :
    accClaimsC cs L (w₀ + c • w₁) i =
      accClaimsC cs { L with u := u₀ } w₀ i + c * accClaimsC cs { L with u := 1 } w₁ i := by
  apply RqC.toRq_injective
  have hw : (fun j => RqC.toRq ((w₀ + c • w₁) j)) =
      (fun j => RqC.toRq (w₀ j)) + RqC.toRq c • fun j => RqC.toRq (w₁ j) :=
    funext fun j => by
      simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, RqC.toRq_add, RqC.toRq_mul]
  have hu' : RqC.toRq L.u = RqC.toRq u₀ + RqC.toRq c * RqC.toRq 1 := by
    rw [hu, RqC.toRq_add, RqC.toRq_one, mul_one]
  simp only [accClaimsC, RqC.toRq_add, RqC.toRq_mul, toRq_claimsOfVec, toRq_claimLC, hw, hu',
    claimLVal_add, claimLVal_smul, mul_sum, ← sum_add_distrib]
  exact sum_congr rfl fun j _ => by ring

end ProtogaLattice.Exec
