import ProtogaLattice.Spec.Folding.Lane.FrontEnd

/-!
# DR-020's refresh on the lane cube, with stacked claims

Decision records: `paper/decisions/DR-038-incremental-memory.md`, Route A's item 1, which brings
back `paper/decisions/DR-020-refresh.md`, section 2, on DR-030's lane cube
(`Spec.Folding.Lane.FrontEnd`) with DR-027's stacked claims.

A refresh splits the accumulator's opening into `K` children `w_j` and checks them with the fresh
input `w_f` in one sum-check. The parent is `∑_j 2^j w_j` (`recomb`), and child `0` carries the
slack (`childSlack`). A path is `(α, β_lo, θ, γ, r')`, then `λ⃗` (`RefreshPath`). `θ` is drawn
after `β_lo` and before `γ`.

* `laneRefreshQ` is DR-020's
  `Q_R(X) = eq(X, α)(∑_{i ≤ K} θ^i NC(w̃_i(X)) + γ F(X)) + γ² Acc(X)` with `w_0 = w_f`,
  `w_{1+j}` child `j` and `Acc` on the parent: `laneQ` on `(∑_j 2^j w_j, w_f)` plus
  `θ eq(X, α) ∑_j θ^j NC(w̃_j(X))`. Its degree in every variable is `laneQ`'s
  (`degreeOf_laneRefreshQ_le`), so the rounds do not change.
* `cubeSum_laneRefreshQ`: `∑_x Q_R(x)` is `laneQ`'s sum plus `∑_j θ^{j+1} A_{0,j}(α)`, a polynomial
  of degree `K` in `θ`.
* `laneReads_recomb`: the parent's readings are `∑_j 2^j` times the children's.
* `laneRefreshFinalV` is the final check on values: `laneFinalV` on the fresh input's readings and
  the parent's last reading `∑_j 2^j v_{j,s+1}`, plus `θ eq(r', α) ∑_j θ^j NC(v_{j,0})`. At the true
  readings it is `Q_R(r')` (`eval_laneRefreshQ`).
* `laneRefreshAccepts`: the round checks with the bounds `laneDeg` for the claim `γ² v_acc`, the
  final check, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for the fresh input and every child.
  `RefreshProver.LaneExact`: the `ν` stacked rows at `r'` with the light step's multipliers
  `laneMult` vanish, the fresh input's at `u = 1` and child `j`'s at its slack.
* `LaneRefreshValid`: `LaneValid` on `(∑_j 2^j w_j, w_f)` and `NC(w_j) = 0` on the cube for every
  child. Then `∑_x Q_R(x) = γ² v_acc` for every `(α, β_lo, θ, γ)`
  (`cubeSum_laneRefreshQ_of_valid`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Defs

/-- A path of the refresh's sum-check on the lane cube: `α ∈ E^ℓ`, `β_lo ∈ E^{ℓ₀}`, `θ`, `γ ∈ E`
and the sum-check's point `r' ∈ E^ℓ`, in transcript order. -/
abbrev RefreshFrontPath (E : Type*) (ℓ₀ ℓ : ℕ) : Type _ :=
  (Fin ℓ → E) × (Fin ℓ₀ → E) × E × E × (Fin ℓ → E)

/-- A path of the stacked refresh: a path `(α, β_lo, θ, γ, r')`, then `λ⃗ ∈ E^{ℓ₂}`. -/
abbrev RefreshPath (E : Type*) (ℓ₀ ℓ ℓ₂ : ℕ) : Type _ :=
  RefreshFrontPath E ℓ₀ ℓ × (Fin ℓ₂ → E)

/-- A deterministic prover for the stacked refresh. The sum-check prover depends on
`(α, β_lo, θ, γ)`; the values `v_f` of the fresh input's `J` readings and `v_j` of child `j`'s
depend on `(α, β_lo, θ, γ, r')`; the claims `Ŷ_f` and `Ŷ_j ∈ R ⊗ E`, by their `ν` coordinates,
depend on the whole path. -/
structure RefreshProver (R E : Type*) [CommRing E] (ℓ₀ ℓ ℓ₂ J ν K : ℕ) where
  sc : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → E → SumcheckProver E ℓ
  vf : RefreshFrontPath E ℓ₀ ℓ → Fin J → E
  vc : RefreshFrontPath E ℓ₀ ℓ → Fin K → Fin J → E
  Yf : RefreshPath E ℓ₀ ℓ ℓ₂ → Fin ν → R
  Yc : RefreshPath E ℓ₀ ℓ ℓ₂ → Fin K → Fin ν → R

variable {R : Type*} [CommRing R] {m K : ℕ}

/-- DR-020's parent of the children `w_j`: `∑_j 2^j w_j`. -/
def recomb (w : Fin K → Fin m → R) : Fin m → R :=
  ∑ j : Fin K, (2 : R) ^ (j : ℕ) • w j

/-- Child `j`'s slack: child `0` carries the accumulator's `u`, the others `0`. -/
def childSlack (u : R) (j : Fin K) : R :=
  if (j : ℕ) = 0 then u else 0

theorem sum_childSlack (hK : 0 < K) (u : R) :
    ∑ j : Fin K, (2 : R) ^ (j : ℕ) * childSlack u j = u := by
  rw [sum_eq_single (⟨0, hK⟩ : Fin K) (fun j _ hj => by
      have hj' : (j : ℕ) ≠ 0 := fun h => hj (Fin.ext h)
      simp [childSlack, hj'])
    (fun h => absurd (mem_univ _) h)]
  simp [childSlack]

end Defs

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

section Reads

theorem laneVal_sum {ι : Type*} (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (r : Fin (ℓ₀ + ℓ₁) → E)
    (i : Fin ((s + 1) * ν)) (S : Finset ι) (c u : ι → R) (w : ι → Fin m → R) :
    laneVal bE rt pos lay cs r i (∑ j ∈ S, c j * u j) (∑ j ∈ S, c j • w j) =
      ∑ j ∈ S, c j * laneVal bE rt pos lay cs r i (u j) (w j) := by
  classical
  refine Finset.induction_on S ?_ fun j S hj ih => ?_
  · simp only [sum_empty]
    exact laneVal_zero bE rt pos lay cs r i
  · rw [sum_insert hj, sum_insert hj, sum_insert hj, laneVal_add, laneVal_smul, ih]

/-- The parent's claim coordinates are `∑_j 2^j` times the children's. -/
theorem laneVal_recomb (hK : 0 < K) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (i : Fin ((s + 1) * ν)) (u : R) (w : Fin K → Fin m → R) :
    laneVal bE rt pos lay cs r i u (recomb w) =
      ∑ j : Fin K, (2 : R) ^ (j : ℕ) * laneVal bE rt pos lay cs r i (childSlack u j) (w j) := by
  conv_lhs => rw [← sum_childSlack hK u]
  exact laneVal_sum cr bE rt pos lay cs r i univ _ _ w

omit [Fact q.Prime] in
theorem readCf_sum {n : ℕ} (C : Fin n → Fin D → E) (c : Fin K → ZMod q)
    (Y : Fin K → Fin n → Fin ν → R) :
    readCf cr bE C (fun l a => ∑ j, algebraMap (ZMod q) R (c j) * Y j l a) =
      ∑ j, algebraMap (ZMod q) E (c j) * readCf cr bE C (Y j) := by
  simp only [readCf, coeff_liftECoeff, map_sum, cr.rep_algebraMap_mul, Polynomial.finsetSum_coeff,
    AddMonoidAlgebra.coeff_smul_apply, smul_eq_mul, mul_sum, sum_smul]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun l _ => ?_
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun t _ => ?_
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun a _ => sum_congr rfl fun j _ => ?_
  rw [mul_smul, Algebra.smul_def (c j)]
  ring

/-- The parent's readings are `∑_j 2^j` times the children's, child `0` carrying the slack. -/
theorem laneReads_recomb (hK : 0 < K) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : R) (w : Fin K → Fin m → R) (k : Fin (s + 2)) :
    laneReads cr ctw idx bE rt pos lay cs P L βlo r u (recomb w) k =
      ∑ j : Fin K, (2 : E) ^ (j : ℕ) *
        laneReads cr ctw idx bE rt pos lay cs P L βlo r (childSlack u j) (w j) k := by
  have h2 : ∀ j : Fin K, (2 : R) ^ (j : ℕ) = algebraMap (ZMod q) R (2 ^ (j : ℕ)) := fun j => by
    rw [map_pow, map_ofNat]
  have h2E : ∀ j : Fin K, (2 : E) ^ (j : ℕ) = algebraMap (ZMod q) E (2 ^ (j : ℕ)) := fun j => by
    rw [map_pow, map_ofNat]
  have hc : (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i u (recomb w)) =
      fun l a => ∑ j : Fin K, algebraMap (ZMod q) R (2 ^ (j : ℕ)) *
        claimOf (fun i => laneVal bE rt pos lay (cs.priv P) r i (childSlack u j) (w j)) l a := by
    funext l a
    simp only [claimOf, laneVal_recomb cr bE rt pos lay hK, h2]
  simp only [laneReads]
  rw [hc, readCf_sum]
  simp only [h2E]

end Reads

section Poly

/-- DR-020's `Q_R(X) = eq(X, α)(∑_{i ≤ K} θ^i NC(w̃_i(X)) + γ F(X)) + γ² Acc(X)` on the fresh opening
`w_f` and the children `w_j`, with `Acc` on the parent `∑_j 2^j w_j` for the accumulator's linear
equation `L`: `laneQ` plus `θ eq(X, α) ∑_j θ^j NC(w̃_j(X))`. -/
noncomputable def laneRefreshQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) : MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ (recomb w) wf +
    C θ * ncQ b α θ (fun j => freshCf cr idx pos (w j))

/-- `Q_R` has `laneQ`'s degree bound `max(2b, deg + 1)` in every variable. -/
theorem degreeOf_laneRefreshQ_le {b : ℕ} (hb : 1 ≤ b) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L α βlo θ γ wf w).degreeOf i ≤
      laneDeg (ℓ₀ + ℓ₁) b cs.degree i := by
  have hQ := degreeOf_laneQ_le cr ctw idx bE rt pos lay hb cs P x L α βlo γ (recomb w) wf i
  have hN := (degreeOf_C_mul_le (ncQ b α θ fun j => freshCf cr idx pos (w j)) i θ).trans
    (degreeOf_ncQ_le hb α θ (fun j => freshCf cr idx pos (w j)) i)
  exact (degreeOf_add_le _ _ _).trans (max_le hQ (hN.trans (le_max_left _ _)))

/-- `∑_x Q_R(x)` is `laneQ`'s sum on `(∑_j 2^j w_j, w_f)` plus `∑_j θ^{j+1} A_{0,j}(α)`, with
`A_{0,j}(α) = ∑_y eq(α, y) NC(cf(w_j)(y))`. -/
theorem cubeSum_laneRefreshQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) :
    cubeSum (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L α βlo θ γ wf w) =
      cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ (recomb w) wf) +
        ∑ j : Fin K, θ ^ ((j : ℕ) + 1) *
          ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b (w j) y) := by
  rw [laneRefreshQ]
  simp only [cubeSum, map_add, sum_add_distrib, map_mul, eval_C]
  congr 1
  simp only [ncQ, eval_mul, eval_eqPoly, eval_cube_ncPoly, ncTheta, mul_sum, freshNC, map_prod,
    map_sub, map_intCast]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => sum_congr rfl fun y _ => ?_
  ring

/-- At the true readings the final check is `Q_R(r')`. -/
noncomputable def laneRefreshFinalV (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q) (α : Fin (ℓ₀ + ℓ₁) → E)
    (θ γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (vf : Fin (s + 2) → E) (vc : Fin K → Fin (s + 2) → E) :
    E :=
  laneFinalV b cs P x α γ r (fun l => vf l.castSucc)
      (∑ j : Fin K, (2 : E) ^ (j : ℕ) * vc j (Fin.last _)) +
    θ * (eqVal α r * ncTheta b θ fun j => vc j (0 : Fin (s + 1)).castSucc)

theorem eval_laneRefreshQ (hK : 0 < K) (hDM : D ≤ M) (b : ℕ)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (wf : Fin m → R) (w : Fin K → Fin m → R) :
    laneRefreshFinalV b cs P x α θ γ r (laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 wf)
        (fun j => laneReads cr ctw idx bE rt pos lay cs P L βlo r (childSlack L.u j) (w j)) =
      eval r (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L α βlo θ γ wf w) := by
  rw [laneRefreshFinalV, ← laneReads_recomb cr ctw idx bE rt pos lay hK,
    eval_laneQ cr ctw idx bE rt pos lay hDM, laneRefreshQ, map_add, map_mul, eval_C, ncQ,
    eval_mul, eval_eqPoly, eval_ncPoly]
  congr 3
  refine congrArg (ncTheta b θ) (funext fun j => ?_)
  rw [laneReads, readCf_laneCf_zero cr ctw idx bE rt pos lay hDM]

end Poly

section Verifier

/-- The stacked refresh's verifier on one path `(α, β_lo, θ, γ, r', λ⃗)` for the input accumulator
`inst`, with the sum-check's messages `g`, the values `v_f`, `v_j` and the claims `Ŷ_f`, `Ŷ_j`: the
round checks with the bounds `laneDeg` for the claim `γ² v_acc` of `L = toLin`, the final check
`laneRefreshFinalV`, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for the fresh input and every
child. -/
def laneRefreshAccepts (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (lam : Fin ℓ₂ → E) (g : Fin (ℓ₀ + ℓ₁) → Polynomial E)
    (vf : Fin (s + 2) → E) (vc : Fin K → Fin (s + 2) → E) (Yf : Fin ν → R)
    (Yc : Fin K → Fin ν → R) : Prop :=
  RoundChecksAt (laneDeg (ℓ₀ + ℓ₁) b cs.degree)
      (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r ∧
    reducedClaim (γ ^ 2 * vAccL cr ctw idx βlo (inst.toLin bE rt).c0) g r =
      laneRefreshFinalV b cs P x α θ γ r vf vc ∧
    ctR cr bE Yf = ∑ k, eqVal lam (cube (bits k)) * vf k ∧
    ∀ j, ctR cr bE (Yc j) = ∑ k, eqVal lam (cube (bits k)) * vc j k

/-- The prover `pr` is accepted on the path `π`. -/
def RefreshProver.LaneAccepts (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) (π : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    Prop :=
  laneRefreshAccepts cr ctw idx bE rt bits b cs P x inst π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2.1
    π.1.2.2.2.2 π.2 ((pr.sc π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2.1).msgs π.1.2.2.2.2) (pr.vf π.1)
    (pr.vc π.1) (pr.Yf π) (pr.Yc π)

/-- The prover's claims on the path `π` are exact for the fresh opening `w_f` and the children
`w_j`: the `ν` stacked rows of `priv P` at `r'` with the multipliers `laneMult` vanish, the fresh
input's at `u = 1` and child `j`'s at its slack. -/
def RefreshProver.LaneExact (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) (wf : Fin m → R)
    (w : Fin K → Fin m → R) (π : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) : Prop :=
  ∀ a, laneStackRow bE rt pos lay (cs.priv P) π.1.2.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2 π.2) a 1 (pr.Yf π)
      wf = 0 ∧
    ∀ j, laneStackRow bE rt pos lay (cs.priv P) π.1.2.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2 π.2) a
      (childSlack inst.u j) (pr.Yc π j) (w j) = 0

end Verifier

section Valid

/-- What the refresh establishes about the fresh opening `w_f` and the children `w_j` for the
accumulator's linear equation `L`: `LaneValid` on the parent `∑_j 2^j w_j` and `w_f`, and
`NC(w_j) = 0` on the cube for every child. -/
def LaneRefreshValid (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (wf : Fin m → R)
    (w : Fin K → Fin m → R) : Prop :=
  LaneValid cr idx bE rt pos lay b cs P x L (recomb w) wf ∧
    ∀ j y, freshNC cr idx pos (ℓ₁ := ℓ₁) b (w j) y = 0

/-- `LaneRefreshValid` makes `∑_x Q_R(x) = γ² v_acc` for every `(α, β_lo, θ, γ)`. -/
theorem cubeSum_laneRefreshQ_of_valid (hDM : D ≤ M) {b : ℕ}
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) {wf : Fin m → R}
    {w : Fin K → Fin m → R} (hv : LaneRefreshValid cr idx bE rt pos lay b cs P x L wf w)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ γ : E) :
    cubeSum (laneRefreshQ cr ctw idx bE rt pos lay b cs P x L α βlo θ γ wf w) =
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 := by
  rw [cubeSum_laneRefreshQ, cubeSum_laneQ_of_valid cr ctw idx bE rt pos lay hDM cs P x L hv.1]
  simp only [hv.2, map_zero, mul_zero, sum_const_zero, add_zero]

end Valid

end ProtogaLattice.Protocols
