import ProtogaLattice.Spec.Folding.Merged.FrontEnd
import ProtogaLattice.Implementation.Folding.Stack.Twist

/-!
# The stacked step's readings: the values the merged verifier reads, stacked into one claim

Decision records: `paper/decisions/DR-015-merged-sumcheck.md` and
`paper/decisions/DR-027-stacked-claims.md`, sections 1 and 2 ("The readings", "The stacked claim").

Setting as in `Implementation.Folding.Stack.Twist` and `Spec.Folding.Merged.FrontEnd`. An instance has `n` claims
`Y_l ∈ R ⊗ E`, each by its `ν` coordinates in `R`, and `Ŷ_l = liftECoeff Y_l`. A reading is a
coefficient functional `read_C(Y) = ∑_l ∑_{t<D} C_{l,t} Ŷ_{l,t}` of vectors `C_l ∈ E^D`
(`readCf`). In the stacked step an instance sends the values of `J` readings and one claim, and
the verifier checks the claim's constant term against the values.

* `ctE_eq_sum`, `claimValCoeff_eq_sum`: `ct(ê(x) · y) = ∑_{t<D} ê(x)_t ŷ_t` and
  `θ(y) = ∑_{t<D} 3^t ŷ_t`, where `1 ≤ D` for every coefficient representation (`CoeffRep.one_le`).
  So `ct(ê(x) · ·)` has the vector `ê(x)` on its first `D` slots: its slots `D, …, M − 1` meet
  coefficients of `ŷ` above its degree, and the identity needs no `D ≤ M`.
* `mergedRead r'_lo μ Y`: the `s + 2` readings of DR-015's final check, `ct(ê(r'_lo) · Y_0)` and
  `θ(Y_l)` for `l = 1, …, s`, then `∑_l μ_l ct(ê(r'_lo) · Y_l)`. `mergedCf` are their vectors:
  `ê(r'_lo)` on claim `0` and `(3^t)_t` on claim `l`, each `0` on the other claims, and
  `μ_l ê(r'_lo)` on every claim `l` (`readCf_mergedCf`).
* `accWt`: the accumulator's weights `μ_l = ∑_a K̃_{νl+a}(r'_lo) ẽ_a(r'_hi)`.
* `finalV`: the final check on values, `eq(r', α)(NC(v_{1,0}) + γ ∑_j c_j ∏_{l ∈ S_j}
  (v_{1,l} + P_l(r'_hi))) + γ² v_0`. `mergedFinalL_eq_finalV`: the final check reads the claims only
  through the first `s + 1` readings of `Y'_1` and the last reading of `Y'_0`, at `μ = accWt`.
* `stackCf bits C λ`: the readings `k < J` at the points `bits(k)` of `{0,1}^ℓ`, stacked with
  `λ ∈ E^ℓ` into `G_l = ∑_k eq(λ, bits(k)) C_{k,l}`. `stackClaim` is `∑_l G_l · Y_l ∈ R ⊗ E`,
  additive and `R`-linear in `Y` (`stackClaim_add`, `stackClaim_smul`), with
  `ct(stackClaim) = ∑_k eq(λ, bits(k)) read_{C_k}(Y)` (`ctR_stackClaim`). `binBits` is the binary
  layout of `J ≤ 2^ℓ` readings; DR-015's `s + 2` readings at `s = 4` take `ℓ = 3`.
* `eq_of_stack_tree`: if `∑_k eq(λ, bits(k)) v_k = ∑_k eq(λ, bits(k)) w_k` on every path of a tree
  with at least `2` children per node, then `v = w`. `card_stack_zeros_le`: if `v ≠ w`, it holds
  for at most `ℓ |S|^{ℓ−1}` of the `λ ∈ S^ℓ`, `3 |S|^2` at `ℓ = 3`. Both are the zero-check
  (`eq_zero_of_zeroCheck_tree`, `card_zeroCheck_zeros_le`) on `v − w` placed at the points
  `bits(k)` and `0` elsewhere (`sum_eqVal_bits`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Reads

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ s : ℕ}

theorem CoeffRep.one_le (cr : CoeffRep q R D) : 1 ≤ D := by
  have := cr.natDegree_lt 0
  omega

/-- The coefficient functional of the vectors `C_l ∈ E^D` on the claims `Y_l ∈ R ⊗ E`:
`∑_l ∑_{t<D} C_{l,t} Ŷ_{l,t}` with `Ŷ_l = liftECoeff Y_l`. -/
noncomputable def readCf {n : ℕ} (C : Fin n → Fin D → E) (Y : Fin n → Fin ν → R) : E :=
  ∑ l, ∑ t : Fin D, C l t * (liftECoeff cr bE (Y l)).coeff t

theorem ctE_eq_sum (x : Fin ℓ₀ → E) (y : Fin ν → R) :
    ctE cr ctw idx bE x y = ∑ t : Fin D, eqLo idx x t * (liftECoeff cr bE y).coeff t := by
  rw [ctE, ctw.ct_tw_mul _ (natDegree_liftECoeff_lt cr bE cr.one_le y),
    ← Fin.sum_univ_eq_sum_range (fun t => eqLo idx x t * (liftECoeff cr bE y).coeff t)]

theorem claimValCoeff_eq_sum (y : Fin ν → R) :
    claimValCoeff cr bE y = ∑ t : Fin D, (3 : E) ^ (t : ℕ) * (liftECoeff cr bE y).coeff t := by
  simp only [claimValCoeff, thetaCoeff_eq_sum, coeff_liftECoeff, mul_sum, sum_smul]
  rw [sum_comm]
  refine sum_congr rfl fun t _ => sum_congr rfl fun a _ => ?_
  simp only [Algebra.smul_def, map_mul, map_pow, map_ofNat]
  ring

/-- The `s + 2` readings of DR-015's final check: `ct(ê(r'_lo) · Y_0)`, `θ(Y_l)` for
`l = 1, …, s`, and `∑_l μ_l ct(ê(r'_lo) · Y_l)`. -/
noncomputable def mergedRead (rlo : Fin ℓ₀ → E) (μ : Fin (s + 1) → E)
    (Y : Fin ((s + 1) * ν) → R) : Fin (s + 2) → E :=
  Fin.snoc (α := fun _ => E)
    (Fin.cases (motive := fun _ => E) (ctE cr ctw idx bE rlo (claimOf Y 0))
      fun l => claimValCoeff cr bE (claimOf Y l.succ))
    (∑ l, μ l * ctE cr ctw idx bE rlo (claimOf Y l))

/-- The vectors of `mergedRead`: `ê(r'_lo)` on its first `D` slots for claim `0`, `(3^t)_t` for
claim `l = 1, …, s`, and `μ_l ê(r'_lo)` on every claim `l`. -/
noncomputable def mergedCf (rlo : Fin ℓ₀ → E) (μ : Fin (s + 1) → E) :
    Fin (s + 2) → Fin (s + 1) → Fin D → E :=
  Fin.snoc (α := fun _ => Fin (s + 1) → Fin D → E)
    (fun k => Pi.single k (Fin.cases (motive := fun _ => Fin D → E) (fun t => eqLo idx rlo t)
      (fun _ t => (3 : E) ^ (t : ℕ)) k))
    fun l t => μ l * eqLo idx rlo t

theorem readCf_mergedCf (rlo : Fin ℓ₀ → E) (μ : Fin (s + 1) → E) (Y : Fin ((s + 1) * ν) → R)
    (k : Fin (s + 2)) :
    readCf cr bE (mergedCf idx rlo μ k) (claimOf Y) = mergedRead cr ctw idx bE rlo μ Y k := by
  induction k using Fin.lastCases with
  | last =>
    simp only [mergedCf, mergedRead, Fin.snoc_last, readCf, ctE_eq_sum, mul_sum, mul_assoc]
  | cast k =>
    simp only [mergedCf, mergedRead, Fin.snoc_castSucc]
    rw [readCf, sum_eq_single k (fun l _ hl => by simp only [Pi.single_eq_of_ne hl, Pi.zero_apply,
      zero_mul, sum_const_zero]) (fun hk => absurd (mem_univ k) hk), Pi.single_eq_same]
    cases k using Fin.cases with
    | zero => rw [Fin.cases_zero, Fin.cases_zero, ctE_eq_sum]
    | succ l => rw [Fin.cases_succ, Fin.cases_succ, claimValCoeff_eq_sum]

variable [Fact q.Prime]

/-- The accumulator's weights `μ_l = ∑_a K̃_{νl+a}(r'_lo) ẽ_a(r'_hi)`, with `K_i = kVecL ω_i` and
`ẽ_a` at `L.r`. -/
noncomputable def accWt (L : AccLin R E ℓ₁ ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin (s + 1)) : E :=
  ∑ a : Fin ν,
    eval (fun j => r (Fin.castAdd ℓ₁ j))
        (mle (K := E) (kVecL cr ctw idx (L.ω (finProdFinEquiv (l, a))) βlo)) *
      eval (fun j => r (Fin.natAdd ℓ₀ j)) (mle (eCoord bE L.r a))

/-- DR-015's final check on the values `v_1` of the fresh input's readings and `v_0` of the
accumulator's: `eq(r', α)(NC(v_{1,0}) + γ ∑_j c_j ∏_{l ∈ S_j} (v_{1,l} + P_l(r'_hi))) + γ² v_0`. -/
noncomputable def finalV (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (v1 : Fin (s + 1) → E) (v0 : E) : E :=
  eqVal α r * (ncTheta b 1 (fun _ : Fin 1 => v1 0) +
    γ * cs.combine fun l => v1 l.succ + cs.pubEval P x l fun j => r (Fin.natAdd ℓ₀ j)) +
  γ ^ 2 * v0

/-- The final check reads `Y'_1` through its first `s + 1` readings and `Y'_0` through its last. -/
theorem mergedFinalL_eq_finalV (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (Y1 Y0 : Fin ((s + 1) * ν) → R) :
    mergedFinalL cr ctw idx bE b cs P x L α βlo γ r Y1 Y0 =
      finalV b cs P x α γ r
        (fun l => mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
          (accWt cr ctw idx bE L βlo r) Y1 l.castSucc)
        (mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (accWt cr ctw idx bE L βlo r) Y0
          (Fin.last _)) := by
  simp only [mergedFinalL, finalV, mergedRead, Fin.snoc_castSucc, Fin.snoc_last, Fin.cases_zero,
    Fin.cases_succ, accWt, sum_mul]
  congr 2
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  simp only [Equiv.symm_apply_apply]

end Reads

section Stack

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D}
  {E : Type*} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ J n : ℕ} (bits : Fin J ↪ (Fin ℓ → Bool))

/-- The binary layout of `J ≤ 2^ℓ` readings: reading `k` at the point `(bit_i(k))_{i<ℓ}`. -/
def binBits (hJ : J ≤ 2 ^ ℓ) : Fin J ↪ (Fin ℓ → Bool) :=
  ⟨fun k i => (k : ℕ).testBit i, fun k k' h => Fin.ext (Nat.eq_of_testBit_eq fun i => by
    by_cases hi : i < ℓ
    · exact congrFun h ⟨i, hi⟩
    · have h2 : 2 ^ ℓ ≤ 2 ^ i := Nat.pow_le_pow_right two_pos (not_lt.mp hi)
      rw [Nat.testBit_lt_two_pow (by omega), Nat.testBit_lt_two_pow (by omega)])⟩

/-- The stacked vectors `G_l = ∑_k eq(λ, bits(k)) C_{k,l}` of the readings `C_k`. -/
noncomputable def stackCf (C : Fin J → Fin n → Fin D → E) (lam : Fin ℓ → E) (l : Fin n) :
    Fin D → E :=
  ∑ k, eqVal lam (cube (bits k)) • C k l

/-- The stacked claim `∑_l G_l · Y_l ∈ R ⊗ E`, by its `ν` coordinates in `R`. -/
noncomputable def stackClaim (C : Fin J → Fin n → Fin D → E) (lam : Fin ℓ → E)
    (Y : Fin n → Fin ν → R) : Fin ν → R :=
  ∑ l, mulCoord bE rt (stackCf bits C lam l) (Y l)

/-- `ct(∑_l G_l · Y_l) = ∑_k eq(λ, bits(k)) read_{C_k}(Y)`. -/
theorem ctR_stackClaim (C : Fin J → Fin n → Fin D → E) (lam : Fin ℓ → E)
    (Y : Fin n → Fin ν → R) :
    ctR cr bE (stackClaim bE rt bits C lam Y) =
      ∑ k, eqVal lam (cube (bits k)) * readCf cr bE (C k) Y := by
  rw [stackClaim, ctR_sum_mulCoord]
  simp only [stackCf, readCf, Finset.sum_apply (M := fun _ : Fin D => E), Pi.smul_apply,
    smul_eq_mul, sum_mul, mul_sum]
  conv_rhs => rw [sum_comm]; enter [2, l]; rw [sum_comm]
  simp only [mul_assoc]

theorem stackClaim_add (C : Fin J → Fin n → Fin D → E) (lam : Fin ℓ → E)
    (Y Y' : Fin n → Fin ν → R) :
    stackClaim bE rt bits C lam (Y + Y') =
      stackClaim bE rt bits C lam Y + stackClaim bE rt bits C lam Y' := by
  funext a
  simp only [stackClaim, mulCoord, Finset.sum_apply (M := fun _ : Fin ν => R), Pi.add_apply,
    mul_add, sum_add_distrib]

theorem stackClaim_smul (C : Fin J → Fin n → Fin D → E) (lam : Fin ℓ → E) (c : R)
    (Y : Fin n → Fin ν → R) :
    stackClaim bE rt bits C lam (c • Y) = c • stackClaim bE rt bits C lam Y := by
  funext a
  simp only [stackClaim, mulCoord, Finset.sum_apply (M := fun _ : Fin ν => R), Pi.smul_apply,
    smul_eq_mul, mul_sum]
  exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring

/-- `∑_x eq(λ, x) u'(x) = ∑_k eq(λ, bits(k)) u_k` for `u'` equal to `u_k` at `bits(k)` and `0`
elsewhere. -/
theorem sum_eqVal_bits (lam : Fin ℓ → E) (u : Fin J → E) :
    ∑ x, eqVal lam (cube x) * ∑ k, (if bits k = x then u k else 0) =
      ∑ k, eqVal lam (cube (bits k)) * u k := by
  simp only [mul_sum, mul_ite, mul_zero]
  rw [sum_comm]
  simp only [sum_ite_eq, mem_univ, ite_true]

/-- The zero-check on the readings: if `∑_k eq(λ, bits(k)) v_k = ∑_k eq(λ, bits(k)) w_k` on every
path `λ` of a tree with at least `2` children per node, then `v = w`. -/
theorem eq_of_stack_tree (T : ChallengeTree E ℓ) (hT : ∀ i pre, 1 < (T i pre).card)
    {v w : Fin J → E}
    (h : ∀ lam, T.IsPath lam →
      ∑ k, eqVal lam (cube (bits k)) * v k = ∑ k, eqVal lam (cube (bits k)) * w k) :
    v = w := by
  have hf := eq_zero_of_zeroCheck_tree T hT
    (f := fun x => ∑ k, if bits k = x then v k - w k else 0) fun lam hlam => by
      rw [sum_eqVal_bits]
      simp only [mul_sub, sum_sub_distrib, h lam hlam, sub_self]
  funext k
  have hk := hf (bits k)
  rw [sum_eq_single k (fun k' _ hk' => ite_eq_right (bits.injective.ne hk'))
    (fun hk => absurd (mem_univ k) hk), ite_eq_left rfl] at hk
  exact sub_eq_zero.mp hk

open Classical in
/-- The zero-check on the readings, counted: if `v ≠ w`, then
`∑_k eq(λ, bits(k)) v_k = ∑_k eq(λ, bits(k)) w_k` for at most `ℓ |S|^{ℓ−1}` of the `λ ∈ S^ℓ`. -/
theorem card_stack_zeros_le (S : Finset E) {v w : Fin J → E} (hvw : v ≠ w) :
    #{lam ∈ Fintype.piFinset (fun _ : Fin ℓ => S) |
        ∑ k, eqVal lam (cube (bits k)) * v k = ∑ k, eqVal lam (cube (bits k)) * w k} ≤
      ℓ * #S ^ (ℓ - 1) := by
  obtain ⟨k₀, hk₀⟩ := Function.ne_iff.mp hvw
  have hf : (∑ k, if bits k = bits k₀ then v k - w k else 0) ≠ 0 := by
    rw [sum_eq_single k₀ (fun k' _ hk' => ite_eq_right (bits.injective.ne hk'))
      (fun hk => absurd (mem_univ k₀) hk), ite_eq_left rfl]
    exact sub_ne_zero.mpr hk₀
  refine le_trans (card_le_card fun lam hlam => ?_) (card_zeroCheck_zeros_le S
    (h := fun x => ∑ k, if bits k = x then v k - w k else 0) hf)
  rw [mem_filter] at hlam ⊢
  refine ⟨hlam.1, ?_⟩
  rw [sum_eqVal_bits]
  simp only [mul_sub, sum_sub_distrib, hlam.2, sub_self]

end Stack

end ProtogaLattice.Protocols
