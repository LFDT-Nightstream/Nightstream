import ProtogaLattice.Spec.Folding.Lane.Acc
import ProtogaLattice.Spec.Folding.Stack.FrontEnd

/-!
# DR-030: the stacked front end on the lane cube

Decision records: `paper/decisions/DR-030-hybrid-encoding.md`, section 3, which amends
`paper/decisions/DR-015-merged-sumcheck.md`, section 2, and
`paper/decisions/DR-027-stacked-claims.md`, sections 1 and 2. It is DR-027's stacked front end
(`Spec.Folding.Stack.FrontEnd`) with the CCS's rows on the lane cube `{0,1}^{ℓ₀+ℓ₁}` and every claim
read through `ct`.

Setting as in `Spec.Folding.Lane.Acc`, with a `CtTwist E D`, a coefficient layout
`idx : {0,1}^{ℓ₀} ≃ Fin M` with `D ≤ M`, the readings' points `bits : Fin (s + 2) ↪ {0,1}^{ℓ₂}`,
and an input accumulator `inst : StackAccInst` read through its linear equation `L = toLin`. A
path is DR-027's `StackPath` and the prover is DR-027's `StackProver`.

* `laneQ` is `Q(X) = eq(X, α)(NC(w̃_1(X)) + γ F(X)) + γ² Acc(X)` on the openings `(w̄_0, w̄_1)`.
  `F` is the polynomial of the CCS of the public values on all `ℓ₀ + ℓ₁` variables, at the
  decoding `z = G · cf(w̄_1)` (`Proofs.Folding.Lane.Layout`), and `Acc` is `laneAccPoly`. So `Q` has
  degree at most `max(2b, deg + 1)` in every variable (`laneDeg`, `degreeOf_laneQ_le`), and the
  coefficient rounds rise from DR-015's `2b` to that bound.
* `laneCf L β_lo r'` are the `s + 2` readings' vectors at `r'`: `ê(r'_lo)` on the witness claim,
  the constant coefficient, read by `ct`, on matrix claim `l + 1`, and the accumulator's reading,
  `μ_0 ê(r'_lo)` on the witness claim and `K_l` on matrix claim `l + 1` (`laneWt0`, `laneWtK`).
  `laneReads` are the true claims' readings. The witness reading is `cf(w)~(r')`
  (`readCf_laneCf_zero`), the matrix readings are `(M_l z)~(r')` (`readCf_laneCf_succ`, by the
  twist's identity `ct_laneRowVal`), and the accumulator's reading is `Acc(r')`
  (`readCf_laneCf_last`).
* `laneFinalV` is the final check on values: `eq(r', α)(NC(v_{1,0}) + γ ∑_j c_j ∏_{l ∈ S_j}
  (v_{1,l} + P_l(r'))) + γ² v_0`, with DR-014's public term at the whole point `r'`. At the true
  readings it is `Q(r')` (`eval_laneQ`).
* `laneAccepts` is the verifier on one path: the round checks with the bounds `laneDeg` for the
  claim `γ² v_acc`, the final check, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for both instances.
  The output point is the whole `r'`, and the output multipliers are `G_l = ∑_k eq(λ⃗, bits(k))
  C_{k,l}` of `C = laneCf` (`laneMult`). `LaneExact`: the `ν` stacked rows at `r'` with those
  multipliers vanish for the openings, the fresh input's at `u = 1` and the accumulator's at its
  `u`.
* `LaneValid`: `NC(w̄_1) = 0` on the cube, the decoding of `w̄_1` with `z_P = x` satisfies the
  CCS, and `∑_i ω_i X_i(u, w̄_0) = c_0`. Then `∑_x Q(x) = γ² v_acc` for every `(α, β_lo, γ)`
  (`cubeSum_laneQ_of_valid`).
* `lane_complete`: from `LaneValid` at `toLin`, the honest prover (`laneHonest`) passes on every
  path, with exact claims. `laneValid_of_rel` starts from `CCSFreshRelLane` and `LaneAccRel`.
* `lane_sound_tree`: on fixed openings and no norm, if every leaf of DR-027's `stackTree` with at
  least `2` children per coordinate of `α`, `β_lo` and `λ⃗`, `3` values of `γ` and more than
  `max(2b, deg + 1)` children in every round accepts with exact claims, then `LaneValid` at
  `toLin`. Over the tree of `λ⃗` the values are the true readings (`eq_of_stack_tree`), then the
  sum-check (`sumcheck_sound_tree_at`), the three values of `γ` (`eq_zero_of_batch`) and the
  zero-checks over `α` and `β_lo` (`laneValid_of_identities`). `lane_sound_tree_fresh` gives the
  fresh opening in `CCSFreshRelLane` with bound `b − 1` (`freshNC_iff`) and the stacked
  accumulator's equation at `r`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

/-- DR-030's round degrees: `max(2b, deg + 1)` in every variable of the lane cube. -/
def laneDeg (ℓ b dg : ℕ) : Fin ℓ → ℕ :=
  fun _ => max (2 * b) (dg + 1)

theorem sum_laneDeg (ℓ b dg : ℕ) : ∑ i, laneDeg ℓ b dg i = max (2 * b) (dg + 1) * ℓ := by
  simp only [laneDeg, sum_const, card_univ, Fintype.card_fin, smul_eq_mul]
  ring

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Readings

omit [Fact q.Prime] in
/-- `∑_{t<D} kCoeffL(c, β_lo)_t cf(p)_t = ct(ê(β_lo) · c · p)`. -/
theorem sum_kCoeffL_mul (c : R) (βlo : Fin ℓ₀ → E) (p : R) :
    ∑ k : Fin D, kCoeffL cr ctw idx c βlo k * algebraMap (ZMod q) E ((cr.rep p).coeff k) =
      ctAt cr ctw (eqLo idx βlo) (c * p) := by
  conv_rhs => rw [← cr.sum_basisElt p]
  rw [mul_sum, ctAt_sum]
  refine sum_congr rfl fun k _ => ?_
  rw [kCoeffL, dite_eq_left k.isLt, mul_left_comm, ctAt_algebraMap_mul, mul_comm]

/-- The accumulator's weight on the witness claim at `r'`, `μ_0 = ∑_a K̃_{0,a}(r'_lo) ẽ_a(r'_hi)`,
with `ẽ_a` at `r_hi` for the carried point `r` of `L`. -/
noncomputable def laneWt0 (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) : E :=
  ∑ a : Fin ν, eval (fun j => r (Fin.castAdd ℓ₁ j))
      (mle (K := E) (kVecL cr ctw idx (L.ω (finProdFinEquiv (0, a))) βlo)) *
    eval (fun j => r (Fin.natAdd ℓ₀ j)) (mle (eCoord bE (fun k => L.r (Fin.natAdd ℓ₀ k)) a))

/-- The accumulator's vector on matrix claim `l + 1` at `r'`:
`K_{l,t} = ∑_a ẽ_a(r') kCoeffL(ω_{l+1,a}, β_lo)_t`, with `ẽ_a` at the carried point `r` of `L`. -/
noncomputable def laneWtK (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin s) (t : Fin D) : E :=
  ∑ a : Fin ν, eval r (mle (eCoord bE L.r a)) *
    kCoeffL cr ctw idx (L.ω (finProdFinEquiv (l.succ, a))) βlo t

omit [Fact q.Prime] in
/-- The `s + 2` readings' vectors from their generators `r'_lo`, `μ_0` and `K`: `ê(r'_lo)` on the
witness claim, the constant coefficient on matrix claim `l + 1`, and the accumulator's reading,
`μ_0 ê(r'_lo)` on the witness claim and `K_l` on matrix claim `l + 1`. -/
noncomputable def laneCfOf (rlo : Fin ℓ₀ → E) (μ0 : E) (K : Fin s → Fin D → E) :
    Fin (s + 2) → Fin (s + 1) → Fin D → E :=
  Fin.snoc (α := fun _ => Fin (s + 1) → Fin D → E)
    (fun k => Pi.single k (Fin.cases (motive := fun _ => Fin D → E)
      (fun t => eqLo idx rlo t) (fun _ t => if (t : ℕ) = 0 then 1 else 0) k))
    (Fin.cases (motive := fun _ => Fin D → E) (fun t => μ0 * eqLo idx rlo t) K)

/-- The `s + 2` readings' vectors at `r'`, `laneCfOf` at `r'_lo` with the weights
`μ_0 = laneWt0` and `K = laneWtK`. -/
noncomputable def laneCf (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) : Fin (s + 2) → Fin (s + 1) → Fin D → E :=
  laneCfOf idx (fun j => r (Fin.castAdd ℓ₁ j)) (laneWt0 cr ctw idx bE L βlo r)
    (laneWtK cr ctw idx bE L βlo r)

/-- The readings of the true claims of the opening `w` with the slack `u` at `r'`, for the rows of
`priv P`. -/
noncomputable def laneReads (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E) (r : Fin (ℓ₀ + ℓ₁) → E) (u : R)
    (w : Fin m → R) : Fin (s + 2) → E :=
  fun k => readCf cr bE (laneCf cr ctw idx bE L βlo r k)
    (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i u w)

/-- The witness claim at `r` lifts to `∑_j eq(r_hi, j) w_{pos j}` over `E[X]`. -/
theorem liftECoeff_laneClaim_zero (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (u : R) (w : Fin m → R) :
    liftECoeff cr bE (claimOf (fun i => laneVal bE rt pos lay cs r i u w) 0) =
      ringEval (fun j => cr.rep (w (pos j))) (fun k => r (Fin.natAdd ℓ₀ k)) :=
  liftECoeff_eq_ringEval cr bE fun a => by
    simp only [claimOf, laneVal_zero_idx, eCoord]

/-- Coefficient `t` of matrix claim `l + 1` at `r` is `∑_y eq(y, r) cf(ρ_l(u, w, y))_t`. -/
theorem coeff_liftECoeff_laneClaim_succ (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin s) (u : R) (w : Fin m → R) (t : ℕ) :
    (liftECoeff cr bE (claimOf (fun i => laneVal bE rt pos lay cs r i u w) l.succ)).coeff t =
      ∑ y, eqVal (cube y) r *
        algebraMap (ZMod q) E ((cr.rep (laneRowVal rt lay cs l u w y)).coeff t) := by
  rw [liftECoeff_eq_ringEval cr bE (w := fun y => laneRowVal rt lay cs l u w y) (r₁ := r)
    fun a => by simp only [claimOf, laneVal_succ, eCoord]]
  simp only [ringEval, Polynomial.finsetSum_coeff, Polynomial.coeff_C_mul, Polynomial.coeff_map]

/-- `eval r (mle v) = ∑_y eq(y, r) v(y)`. -/
theorem eval_mle_eq_sum {ℓ : ℕ} {K : Type*} [Field K] [Algebra K E] (v : (Fin ℓ → Bool) → K)
    (r : Fin ℓ → E) : eval r (mle v) = ∑ y, eqVal (cube y) r * algebraMap K E (v y) := by
  rw [eval_mle]
  exact sum_congr rfl fun y _ => by rw [eqVal_cube, mul_comm]

/-- The witness reading of the true claims is `cf(w)~(r')`. -/
theorem readCf_laneCf_zero (hDM : D ≤ M) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E) (r : Fin (ℓ₀ + ℓ₁) → E) (u : R)
    (w : Fin m → R) :
    readCf cr bE (laneCf cr ctw idx bE L βlo r (0 : Fin (s + 1)).castSucc)
        (claimOf fun i => laneVal bE rt pos lay cs r i u w) =
      eval r (mle (freshCf cr idx pos w)) := by
  have hr : Fin.append (fun j => r (Fin.castAdd ℓ₁ j)) (fun j => r (Fin.natAdd ℓ₀ j)) = r :=
    Fin.append_castAdd_natAdd
  rw [readCf, sum_eq_single 0 (fun l _ hl => by simp only [laneCf, laneCfOf, Fin.snoc_castSucc,
    Pi.single_eq_of_ne hl, Pi.zero_apply, zero_mul, sum_const_zero])
    (fun h => absurd (mem_univ _) h)]
  simp only [laneCf, laneCfOf, Fin.snoc_castSucc, Pi.single_eq_same, Fin.cases_zero]
  rw [← ctE_eq_sum cr ctw idx bE, ctE, liftECoeff_laneClaim_zero,
    ct_tw_ringEval ctw cr.one_le hDM idx (fun j => cr.natDegree_lt _), hr]
  rfl

/-- Matrix reading `l + 1` of the true claims at `u = 1` is `(M_l z)~(r')` for `z = G · cf(w)`. -/
theorem readCf_laneCf_succ (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (l : Fin s) (w : Fin m → R) :
    readCf cr bE (laneCf cr ctw idx bE L βlo r l.succ.castSucc)
        (claimOf fun i => laneVal bE rt pos lay cs r i 1 w) =
      eval r (mle (cs.mulVec l (decodeLane cr lay w))) := by
  rw [readCf, sum_eq_single l.succ (fun l' _ hl => by simp only [laneCf, laneCfOf, Fin.snoc_castSucc,
    Pi.single_eq_of_ne hl, Pi.zero_apply, zero_mul, sum_const_zero])
    (fun h => absurd (mem_univ _) h)]
  simp only [laneCf, laneCfOf, Fin.snoc_castSucc, Pi.single_eq_same, Fin.cases_succ]
  rw [sum_eq_single (⟨0, cr.one_le⟩ : Fin D) (fun t _ ht => by
      rw [ite_eq_right fun h => ht (Fin.ext h), zero_mul]) (fun h => absurd (mem_univ _) h),
    ite_eq_left rfl, one_mul, coeff_liftECoeff_laneClaim_succ, eval_mle_eq_sum]
  exact sum_congr rfl fun y _ => by rw [ct_laneRowVal]

/-- The accumulator's reading of the true claims is `Acc(r')`. -/
theorem readCf_laneCf_last (hDM : D ≤ M) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E) (r : Fin (ℓ₀ + ℓ₁) → E) (u : R)
    (w : Fin m → R) :
    readCf cr bE (laneCf cr ctw idx bE L βlo r (Fin.last _))
        (claimOf fun i => laneVal bE rt pos lay cs r i u w) =
      eval r (laneAccPoly bE rt pos lay ctw idx cs L.r L.ω βlo u w) := by
  have hr : Fin.append (fun j => r (Fin.castAdd ℓ₁ j)) (fun j => r (Fin.natAdd ℓ₀ j)) = r :=
    Fin.append_castAdd_natAdd
  have h0 : ∑ t : Fin D, laneWt0 cr ctw idx bE L βlo r * eqLo idx (fun j => r (Fin.castAdd ℓ₁ j)) t *
      (liftECoeff cr bE (claimOf (fun i => laneVal bE rt pos lay cs r i u w) 0)).coeff t =
      laneWt0 cr ctw idx bE L βlo r * eval r (mle (freshCf cr idx pos w)) := by
    simp only [mul_assoc, ← mul_sum]
    rw [← ctE_eq_sum cr ctw idx bE, ctE, liftECoeff_laneClaim_zero,
      ct_tw_ringEval ctw cr.one_le hDM idx (fun j => cr.natDegree_lt _), hr]
    rfl
  have h1 : ∀ l : Fin s, ∑ t : Fin D, laneWtK cr ctw idx bE L βlo r l t *
      (liftECoeff cr bE (claimOf (fun i => laneVal bE rt pos lay cs r i u w) l.succ)).coeff t =
      ∑ a : Fin ν, eval r (mle (eCoord bE L.r a)) *
        eval r (mle (K := E) (laneAccV rt lay ctw idx cs (L.ω (finProdFinEquiv (l.succ, a)))
          βlo l u w)) := fun l => by
    simp only [coeff_liftECoeff_laneClaim_succ, laneWtK, eval_mle_eq_sum, laneAccV,
      Algebra.algebraMap_self, RingHom.id_apply, ← sum_kCoeffL_mul cr ctw idx, sum_mul, mul_sum]
    conv_lhs => enter [2, t]; rw [Finset.sum_comm]
    rw [Finset.sum_comm]
    refine sum_congr rfl fun a _ => ?_
    rw [Finset.sum_comm]
    refine sum_congr rfl fun y _ => sum_congr rfl fun k _ => sum_congr rfl fun i _ => ?_
    ring
  rw [readCf, Fin.sum_univ_succ]
  simp only [laneCf, laneCfOf, Fin.snoc_last, Fin.cases_zero, Fin.cases_succ]
  rw [h0, sum_congr rfl fun l _ => h1 l, laneAccPoly]
  simp only [map_add, map_sum, eval_mul, eval_rename]
  rw [laneWt0, sum_mul]
  rfl

end Readings

section Verifier

/-- The final check on the values `v_1` of the fresh input's readings and `v_0` of the
accumulator's: `eq(r', α)(NC(v_{1,0}) + γ ∑_j c_j ∏_{l ∈ S_j} (v_{1,l} + P_l(r'))) + γ² v_0`. -/
noncomputable def laneFinalV (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) (α : Fin (ℓ₀ + ℓ₁) → E) (γ : E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (v1 : Fin (s + 1) → E) (v0 : E) : E :=
  eqVal α r * (ncTheta b 1 (fun _ : Fin 1 => v1 0) +
    γ * cs.combine fun l => v1 l.succ + cs.pubEval P x l r) +
  γ ^ 2 * v0

/-- The output multipliers `G_l = ∑_k eq(λ⃗, bits(k)) C_{k,l}` of the readings `C = laneCf` at
`r'`. -/
noncomputable def laneMult (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (lam : Fin ℓ₂ → E) : Fin (s + 1) → Fin D → E :=
  stackCf bits (laneCf cr ctw idx bE L βlo r) lam

/-- The verifier on one path `(α, β_lo, γ, r', λ⃗)` for the input accumulator `inst`: the round
checks with the bounds `laneDeg` for the claim `γ² v_acc` of `L = toLin`, the final check on
`v_{1,0}, …, v_{1,s}` and `v_{0,s+1}`, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for both
instances. -/
def laneAccepts (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (lam : Fin ℓ₂ → E) (g : Fin (ℓ₀ + ℓ₁) → Polynomial E) (v1 v0 : Fin (s + 2) → E)
    (Y1 Y0 : Fin ν → R) : Prop :=
  RoundChecksAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r ∧
    reducedClaim (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r =
      laneFinalV b cs P x α γ r (fun l => v1 l.castSucc) (v0 (Fin.last _)) ∧
    ctR cr bE Y1 = ∑ k, eqVal lam (cube (bits k)) * v1 k ∧
    ctR cr bE Y0 = ∑ k, eqVal lam (cube (bits k)) * v0 k

/-- The prover `pr` is accepted on the path `π`. -/
def StackProver.LaneAccepts (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  laneAccepts cr ctw idx bE rt bits b cs P x inst π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2
    ((pr.sc π.1.1 π.1.2.1 π.1.2.2.1).msgs π.1.2.2.2) (pr.v1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2)
    (pr.v0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2) (pr.Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)
    (pr.Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2)

/-- The prover's claims on the path `π` are exact for the openings `(w̄_0, w̄_1)`: the `ν` stacked
rows of `priv P` at `r'` with the multipliers `laneMult` vanish, the fresh input's at `u = 1` and
the accumulator's at `inst.u`. -/
def StackProver.LaneExact (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (w0 w1 : Fin m → R)
    (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  ∀ a, laneStackRow bE rt pos lay (cs.priv P) π.1.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2) a 1
      (pr.Y1 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) w1 = 0 ∧
    laneStackRow bE rt pos lay (cs.priv P) π.1.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2 π.2) a inst.u
      (pr.Y0 π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2 π.2) w0 = 0

/-- When the `ν` stacked rows at `r` with the multipliers of the readings `C` vanish,
`ct(Ŷ) = ∑_k eq(λ⃗, bits(k)) read_{C_k}(X(u, w))`. -/
theorem ctR_of_laneStackRows (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (C : Fin (s + 2) → Fin (s + 1) → Fin D → E) (lam : Fin ℓ₂ → E) (u : R) (Y : Fin ν → R)
    (w : Fin m → R) (h : ∀ a, laneStackRow bE rt pos lay cs r (stackCf bits C lam) a u Y w = 0) :
    ctR cr bE Y = ∑ k, eqVal lam (cube (bits k)) *
      readCf cr bE (C k) (claimOf fun i => laneVal bE rt pos lay cs r i u w) := by
  rw [(laneStackRows_eq_zero_iff bE rt pos lay cs r _ u Y w).mp h]
  exact ctR_stackClaim bE rt bits C lam _

end Verifier

section Poly

/-- DR-030's `Q(X) = eq(X, α)(NC(w̃_1(X)) + γ F(X)) + γ² Acc(X)` on the openings `(w̄_0, w̄_1)` for
the accumulator's linear equation `L`, with `F` on all `ℓ₀ + ℓ₁` variables. -/
noncomputable def laneQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (w0 w1 : Fin m → R) : MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  ncQ b α 1 (fun _ : Fin 1 => freshCf cr idx pos w1) +
    C γ * (eqPoly α * (cs.inst P x).poly (decodeLane cr lay w1)) +
    C (γ ^ 2) * laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0

/-- Row `y` of the CCS of the public values `x` at the decoding of `w̄_1`, on the lane cube. -/
noncomputable def laneCCS (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (w : Fin m → R) (y : Fin (ℓ₀ + ℓ₁) → Bool) : ZMod q :=
  (cs.inst P x).rowVal (decodeLane cr lay w) y

/-- `Q` has degree at most `max(2b, deg + 1)` in every variable. -/
theorem degreeOf_laneQ_le {b : ℕ} (hb : 1 ≤ b) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (w0 w1 : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1).degreeOf i ≤
      laneDeg (ℓ₀ + ℓ₁) b cs.degree i := by
  have hnc := degreeOf_ncQ_le hb α (1 : E) (fun _ : Fin 1 => freshCf cr idx pos w1) i
  have hacc := degreeOf_laneAccPoly_le bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0 i
  have hF : (C γ * (eqPoly α * (cs.inst P x).poly (E := E) (decodeLane cr lay w1))).degreeOf i ≤
      1 + cs.degree := by
    have := (cs.inst P x).degreeOf_poly_le (E := E) (decodeLane cr lay w1) i
    rw [FieldCCS.degree_inst] at this
    exact (degreeOf_C_mul_le _ _ _).trans ((degreeOf_mul_le _ _ _).trans
      (Nat.add_le_add (degreeOf_eqPoly_le α i) this))
  have hA := (degreeOf_C_mul_le
    (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) i (γ ^ 2)).trans hacc
  simp only [laneDeg]
  exact (degreeOf_add_le _ _ _).trans (max_le ((degreeOf_add_le _ _ _).trans
    (max_le (hnc.trans (le_max_left _ _)) (hF.trans (by omega))))
    (hA.trans ((by omega : 2 ≤ 2 * b).trans (le_max_left _ _))))

/-- `∑_x Q(x) = A_0(α) + γ A_1(α) + γ² ∑_x Acc(x)`, with `A_0(α) = ∑_y eq(α, y) NC(cf(w̄_1)(y))` and
`A_1(α) = ∑_y eq(α, y) F(y)`. -/
theorem cubeSum_laneQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (w0 w1 : Fin m → R) :
    cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1) =
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) +
        γ * ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y) +
        γ ^ 2 * cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) := by
  simp only [cubeSum, laneQ, map_add, map_mul, eval_C, sum_add_distrib, mul_sum]
  congr 2
  · refine sum_congr rfl fun y _ => ?_
    rw [ncQ, eval_mul, eval_eqPoly, eval_cube_ncPoly, ncTheta_one, freshNC, map_prod]
    simp only [map_sub, map_intCast]
  · refine sum_congr rfl fun y _ => ?_
    rw [eval_eqPoly, laneCCS, ← FieldCCS.eval_cube_poly]

/-- At the true readings the final check is `Q(r')`. -/
theorem eval_laneQ (hDM : D ≤ M) (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (w0 w1 : Fin m → R) :
    laneFinalV b cs P x α γ r
        (fun l => laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 w1 l.castSucc)
        (laneReads cr ctw idx bE rt pos lay cs P L βlo r L.u w0 (Fin.last _)) =
      eval r (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1) := by
  have hN : ncTheta b 1 (fun _ : Fin 1 =>
      laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 w1 (0 : Fin (s + 1)).castSucc) =
        eval r (ncPoly b 1 fun _ : Fin 1 => freshCf cr idx pos w1) := by
    rw [eval_ncPoly, laneReads, readCf_laneCf_zero cr ctw idx bE rt pos lay hDM]
  have hF : (cs.combine fun l =>
      laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 w1 l.succ.castSucc + cs.pubEval P x l r) =
        eval r ((cs.inst P x).poly (decodeLane cr lay w1)) := by
    rw [FieldCCS.eval_poly]
    refine congrArg cs.combine (funext fun l => ?_)
    rw [laneReads, readCf_laneCf_succ, FieldCCS.eval_mle_inst _ _ _ (decodeLane_zero cr lay w1)]
  have hA : laneReads cr ctw idx bE rt pos lay cs P L βlo r L.u w0 (Fin.last _) =
      eval r (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) := by
    rw [laneReads, readCf_laneCf_last cr ctw idx bE rt pos lay hDM]
  rw [laneFinalV, laneQ, ncQ]
  simp only [map_add, map_mul, eval_C, eval_eqPoly]
  rw [hN, hF, hA]
  ring

end Poly

section Valid

/-- What the front end establishes about the openings `(w̄_0, w̄_1)` for the accumulator's linear
equation `L`: `NC(w̄_1) = 0` on the cube, the decoding of `w̄_1` with `z_P = x` satisfies the CCS,
and `∑_i ω_i X_i(u, w̄_0) = c_0` for the rows of `priv P`. -/
def LaneValid (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (w0 w1 : Fin m → R) : Prop :=
  (∀ y, freshNC cr idx pos (ℓ₁ := ℓ₁) b w1 y = 0) ∧
    cs.Sat (pubSubst P x (decodeLane cr lay w1)) ∧
    ∑ i : Fin ((s + 1) * ν), L.ω i * laneVal bE rt pos lay (cs.priv P) L.r i L.u w0 = L.c0

/-- `LaneValid` makes `∑_x Q(x) = γ² v_acc` for every `(α, β_lo, γ)`. -/
theorem cubeSum_laneQ_of_valid (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : LaneValid cr idx bE rt pos lay b cs P x L w0 w1) (α : Fin (ℓ₀ + ℓ₁) → E)
    (βlo : Fin ℓ₀ → E) (γ : E) :
    cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1) =
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 := by
  have hccs : (cs.inst P x).Sat (decodeLane cr lay w1) :=
    (cs.inst_sat_iff P x (decodeLane_zero cr lay w1)).mpr hv.2.1
  have hZ : laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0 = 0 := by
    rw [laneAccZ, hv.2.2, sub_self]
  have hacc := cubeSum_laneAccPoly_sub_vAccL bE rt pos lay ctw idx hDM (cs.priv P) L.r L.ω βlo
    L.c0 L.u w0
  rw [hZ, ctAt_eq_sum] at hacc
  simp only [map_zero, Polynomial.coeff_zero, mul_zero, sum_const_zero, sub_eq_zero] at hacc
  rw [cubeSum_laneQ, hacc]
  simp only [laneCCS, hv.1, hccs _, map_zero, mul_zero, sum_const_zero, zero_add]

/-- The front end's last steps. If `A_0(α) = ∑_y eq(α, y) NC(cf(w̄_1)(y))` and
`A_1(α) = ∑_y eq(α, y) F(y)` vanish on every path of a tree `Tα` with at least two children per
node, and `∑_x Acc(x) − v_acc` vanishes on every path `β_lo` of such a tree `Tβ`, then
`LaneValid`. -/
theorem laneValid_of_identities (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : ChallengeTree E ℓ₀} (hβ : ∀ i pre, 1 < (Tβ i pre).card)
    (hA0 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) = 0)
    (hA1 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y) = 0)
    (hA2 : ∀ βlo, Tβ.IsPath βlo →
      cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) -
        vAccL cr ctw idx βlo L.c0 = 0) :
    LaneValid cr idx bE rt pos lay b cs P x L w0 w1 := by
  have hNC : ∀ y, freshNC cr idx pos b w1 y = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tα hα (f := fun y => algebraMap (ZMod q) E
        (freshNC cr idx pos b w1 y)) hA0 y)
  have hCCS : ∀ y, laneCCS cr lay cs P x w1 y = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tα hα (f := fun y => algebraMap (ZMod q) E
        (laneCCS cr lay cs P x w1 y)) hA1 y)
  set Z := laneAccZ bE rt pos lay (cs.priv P) L.r L.ω L.c0 L.u w0
  have hZcoeff : ∀ y : Fin ℓ₀ → Bool, (cr.rep Z).coeff (idx y) = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tβ hβ (f := fun y => algebraMap (ZMod q) E
        ((cr.rep Z).coeff (idx y))) (fun βlo hβ' => by
          rw [← ctAt_eqLo_eq_sum_cube cr ctw idx hDM, ← cubeSum_laneAccPoly_sub_vAccL bE rt pos
            lay ctw idx hDM]
          exact hA2 βlo hβ') y)
  have hZ : Z = 0 := by
    apply cr.injective
    rw [map_zero]
    refine AddMonoidAlgebra.ext <| Finsupp.ext fun k => ?_
    rw [Polynomial.coeff_zero]
    by_cases hk : k < M
    · simpa using hZcoeff (idx.symm ⟨k, hk⟩)
    · exact Polynomial.coeff_eq_zero_of_natDegree_lt ((cr.natDegree_lt Z).trans_le
        (hDM.trans (not_lt.mp hk)))
  exact ⟨hNC, (cs.inst_sat_iff P x (decodeLane_zero cr lay w1)).mp hCCS, sub_eq_zero.mp hZ⟩

/-- `LaneValid` from the relations: a fresh witness in `CCSFreshRelLane` with bound `b − 1` and an
accumulator witness in `LaneAccRel` for the rows of `priv P`, for a norm that is the largest
centred coefficient. -/
theorem laneValid_of_rel {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    {γacc : ℕ} (hfresh : CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 w1)
    (hacc : LaneAccRel bE rt pos lay N A (cs.priv P) γacc inst w0) :
    LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) w0 w1 :=
  ⟨(freshNC_iff cr idx pos hN hb hDM w1).mpr hfresh.2.1, hfresh.2.2,
    (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst w0).mp hacc.2.2⟩

end Valid

section Complete

/-- The honest prover on the openings `(w̄_0, w̄_1)`: the honest sum-check prover for `Q` of
`L = toLin`, the true readings at `r'`, and the true claims stacked with the multipliers
`laneMult` (`stackClaim`). -/
noncomputable def laneHonest (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w0 w1 : Fin m → R) :
    StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν where
  sc α βlo γ := honest (laneQ cr ctw idx bE rt pos lay b cs P x (inst.toLin bE rt) α βlo γ w0 w1)
  v1 _ βlo _ r := laneReads cr ctw idx bE rt pos lay cs P (inst.toLin bE rt) βlo r 1 w1
  v0 _ βlo _ r := laneReads cr ctw idx bE rt pos lay cs P (inst.toLin bE rt) βlo r inst.u w0
  Y1 _ βlo _ r lam := stackClaim bE rt bits (laneCf cr ctw idx bE (inst.toLin bE rt) βlo r) lam
    (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i 1 w1)
  Y0 _ βlo _ r lam := stackClaim bE rt bits (laneCf cr ctw idx bE (inst.toLin bE rt) βlo r) lam
    (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i inst.u w0)

/-- Completeness: if `LaneValid` holds at `toLin`, the honest prover is accepted on every path,
with exact claims. -/
theorem lane_complete {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) {w0 w1 : Fin m → R}
    (hv : LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) w0 w1)
    (π : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    (laneHonest cr ctw idx bE rt pos lay bits b cs P x inst w0 w1).LaneAccepts cr ctw idx bE rt
        bits b cs P x inst π ∧
      (laneHonest cr ctw idx bE rt pos lay bits b cs P x inst w0 w1).LaneExact cr ctw idx bE rt pos
        lay bits cs P inst w0 w1 π := by
  obtain ⟨⟨α, βlo, γ, r⟩, lam⟩ := π
  obtain ⟨hc, hval⟩ := sumcheck_complete_at
    (degreeOf_laneQ_le cr ctw idx bE rt pos lay hb cs P x (inst.toLin bE rt) α βlo γ w0 w1) r
  rw [cubeSum_laneQ_of_valid cr ctw idx bE rt pos lay hDM cs P x _ hv] at hc hval
  have hrows : ∀ (u : R) (w : Fin m → R), ∀ a, laneStackRow bE rt pos lay (cs.priv P) r
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) βlo r lam) a u
      (stackClaim bE rt bits (laneCf cr ctw idx bE (inst.toLin bE rt) βlo r) lam
        (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i u w)) w = 0 :=
    fun u w => (laneStackRows_eq_zero_iff bE rt pos lay (cs.priv P) r _ u _ w).mpr rfl
  refine ⟨⟨hc, hval.trans (eval_laneQ cr ctw idx bE rt pos lay hDM b cs P x _ α βlo γ r w0
      w1).symm,
    ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1 _ w1 (hrows 1 w1),
    ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam inst.u _ w0
      (hrows inst.u w0)⟩, fun a => ⟨hrows 1 w1 a, hrows inst.u w0 a⟩⟩

end Complete

section Sound

/-- Soundness on trees, on fixed openings `(w̄_0, w̄_1)` and with no norm assumed. Let every node of
`Tα` and of every `Tβ α` have at least two children, every `Sγ α β_lo` at least three elements,
every node of every `Tr α β_lo γ` more than `max(2b, deg + 1)` children, and every node of every
`Tlam ρ` at least two children. If at every leaf the prover is accepted and its claims are exact
for `(w̄_0, w̄_1)`, then `LaneValid` at `toLin`. -/
theorem lane_sound_tree {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo γ i pre).card)
    {Tlam : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam,
      pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 π) :
    LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) w0 w1 := by
  set L := inst.toLin bE rt
  have hreads : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr,
      pr.v1 ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2 =
          laneReads cr ctw idx bE rt pos lay cs P L ρ.2.1 ρ.2.2.2 1 w1 ∧
        pr.v0 ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2 =
          laneReads cr ctw idx bE rt pos lay cs P L ρ.2.1 ρ.2.2.2 inst.u w0 := by
    rintro ⟨α, βlo, γ, r⟩ hρ
    refine ⟨eq_of_stack_tree bits (Tlam (α, βlo, γ, r)) (hlam _) fun lam hlam' => ?_,
      eq_of_stack_tree bits (Tlam (α, βlo, γ, r)) (hlam _) fun lam hlam' => ?_⟩
    · obtain ⟨⟨-, -, h1, -⟩, hex⟩ := h ((α, βlo, γ, r), lam) ⟨hρ, hlam'⟩
      exact h1.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1 _ w1
        fun a => (hex a).1)
    · obtain ⟨⟨-, -, -, h0⟩, hex⟩ := h ((α, βlo, γ, r), lam) ⟨hρ, hlam'⟩
      exact h0.symm.trans (ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam inst.u
        _ w0 fun a => (hex a).2)
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (laneCCS cr lay cs P x w1 y)
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    cubeSum (laneAccPoly bE rt pos lay ctw idx (cs.priv P) L.r L.ω βlo L.u w0) -
      vAccL cr ctw idx βlo L.c0
  have h1 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → ∀ γ ∈ Sγ α βlo,
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 =
        cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ w0 w1) :=
    fun α hα' βlo hβ' γ hγ' => sumcheck_sound_tree_at (Tr α βlo γ)
      (fun i pre => ⟨sampling_field _, hr α βlo γ i pre⟩)
      (degreeOf_laneQ_le cr ctw idx bE rt pos lay hb cs P x L α βlo γ w0 w1) (pr.sc α βlo γ)
      fun r hr' => by
        have hρ : (α, βlo, γ, r) ∈ mergedTree Tα Tβ Sγ Tr := ⟨hα', hβ', hγ', hr'⟩
        obtain ⟨lam₀, hlam₀⟩ := (Tlam (α, βlo, γ, r)).exists_isPath fun i pre =>
          card_pos.mp (by have := hlam (α, βlo, γ, r) i pre; omega)
        obtain ⟨⟨hc, hfin, -, -⟩, -⟩ := h ((α, βlo, γ, r), lam₀) ⟨hρ, hlam₀⟩
        obtain ⟨hv1, hv0⟩ := hreads _ hρ
        refine ⟨hc, hfin.trans ?_⟩
        simp only at hv1 hv0
        rw [hv1, hv0]
        exact eval_laneQ cr ctw idx bE rt pos lay hDM b cs P x L α βlo γ r w0 w1
  have h2 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → A0 α = 0 ∧ A1 α = 0 ∧ A2 βlo = 0 :=
    fun α hα' βlo hβ' => by
      have hbatch : ∀ γ ∈ Sγ α βlo, ∑ i : Fin 3, γ ^ (i : ℕ) * ![A0 α, A1 α, A2 βlo] i = 0 :=
        fun γ hγ' => by
          have h' := h1 α hα' βlo hβ' γ hγ'
          rw [cubeSum_laneQ] at h'
          simp only [Fin.sum_univ_three, Fin.val_zero, Fin.val_one, Fin.val_two, pow_zero,
            pow_one, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
            Matrix.head_cons, Matrix.tail_cons, one_mul, A0, A1, A2]
          linear_combination -h'
      exact ⟨eq_zero_of_batch (hγ α βlo) hbatch 0, eq_zero_of_batch (hγ α βlo) hbatch 1,
        eq_zero_of_batch (hγ α βlo) hbatch 2⟩
  have hβpath : ∀ α, ∃ βlo, (Tβ α).IsPath βlo := fun α =>
    (Tβ α).exists_isPath fun i pre => card_pos.mp (by have := hβ α i pre; omega)
  have hA0 : ∀ α, Tα.IsPath α → A0 α = 0 := fun α hα' => by
    obtain ⟨βlo, hβ'⟩ := hβpath α
    exact (h2 α hα' βlo hβ').1
  have hA1 : ∀ α, Tα.IsPath α → A1 α = 0 := fun α hα' => by
    obtain ⟨βlo, hβ'⟩ := hβpath α
    exact (h2 α hα' βlo hβ').2.1
  obtain ⟨α₀, hα₀⟩ := Tα.exists_isPath fun i pre => card_pos.mp (by have := hα i pre; omega)
  exact laneValid_of_identities cr ctw idx bE rt pos lay hDM cs P x L w0 w1 hα (hβ α₀) hA0 hA1
    fun βlo hβ' => (h2 α₀ hα₀ βlo hβ').2.2

/-- `lane_sound_tree` with the fresh opening in `CCSFreshRelLane`: for a norm that is the largest
centred coefficient, an opening `w̄_1` of `cm_1` that passes the tree is a fresh witness with
bound `b − 1`, and `w̄_0` satisfies the stacked accumulator's equation at `r` for the rows of
`priv P`. -/
theorem lane_sound_tree_fresh {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    (hA : A *ᵥ w1 = cm1)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo γ i pre).card)
    {Tlam : MergedPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    (h : ∀ π ∈ stackTree Tα Tβ Sγ Tr Tlam,
      pr.LaneAccepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.LaneExact cr ctw idx bE rt pos lay bits cs P inst w0 w1 π) :
    CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 w1 ∧
      ∑ a : Fin ν, pow inst.β a *
        laneStackRow bE rt pos lay (cs.priv P) inst.r inst.G a inst.u inst.Y w0 = inst.e := by
  obtain ⟨hNC, hsat, heq⟩ := lane_sound_tree cr ctw idx bE rt pos lay bits hb hDM cs P x inst pr
    w0 w1 hα hβ hγ hr hlam h
  exact ⟨⟨hA, (freshNC_iff cr idx pos hN hb hDM w1).mp hNC, hsat⟩,
    (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst w0).mpr heq⟩

end Sound

end ProtogaLattice.Protocols
