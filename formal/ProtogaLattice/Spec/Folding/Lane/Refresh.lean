import ProtogaLattice.Spec.Folding.Lane.FrontEnd
import ProtogaLattice.Proofs.Folding.SlackFold.Extract

/-!
# The refresh front end on the lane cube: range-checked children at a radix

Decision records: `paper/decisions/DR-020-refresh.md`, section 2, on DR-030's lane cube
(`Spec.Folding.Lane.FrontEnd`) with DR-027's stacked claims, at a radix `d` in place of `2`.

A refresh splits the accumulator's opening into `K` children `w_j` and checks them with the fresh
input `w_f` in one sum-check. The parent is `∑_j d^j w_j` (`recomb`), and child `0` carries the
slack (`childSlack`). A path is `(α, β_lo, θ, γ, r')`, then `λ⃗` (`RefreshPath`). `θ` is drawn
after `β_lo` and before `γ`.

* `laneRefreshQ` is DR-020's
  `Q_R(X) = eq(X, α)(∑_{i ≤ K} θ^i NC(w̃_i(X)) + γ F(X)) + γ² Acc(X)` with `w_0 = w_f`,
  `w_{1+j}` child `j` and `Acc` on the parent: `laneQ` on `(∑_j d^j w_j, w_f)` plus
  `θ eq(X, α) ∑_j θ^j NC(w̃_j(X))`. Its degree in every variable is `laneQ`'s
  (`degreeOf_laneRefreshQ_le`), so the rounds do not change.
* `cubeSum_laneRefreshQ`: `∑_x Q_R(x)` is `laneQ`'s sum plus `∑_j θ^{j+1} A_{0,j}(α)`, a polynomial
  of degree `K` in `θ`.
* `laneReads_recomb`: the parent's readings are `∑_j d^j` times the children's.
* `laneRefreshFinalV` is the final check on values: `laneFinalV` on the fresh input's readings and
  the parent's last reading `∑_j d^j v_{j,s+1}`, plus `θ eq(r', α) ∑_j θ^j NC(v_{j,0})`. At the true
  readings it is `Q_R(r')` (`eval_laneRefreshQ`).
* `laneRefreshAccepts`: the round checks with the bounds `laneDeg` for the claim `γ² v_acc`, the
  final check, and `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` for the fresh input and every child.
  `RefreshProver.LaneExact`: the `ν` stacked rows at `r'` with the light step's multipliers
  `laneMult` vanish, the fresh input's at `u = 1` and child `j`'s at its slack.
* `LaneRefreshValid`: `LaneValid` on `(∑_j d^j w_j, w_f)` and `NC(w_j) = 0` on the cube for every
  child. Then `∑_x Q_R(x) = γ² v_acc` for every `(α, β_lo, θ, γ)`
  (`cubeSum_laneRefreshQ_of_valid`). `laneRefreshValid_of_rel` starts from `CCSFreshRelLane`,
  children of norm at most `b − 1` and their parent in `LaneAccRel`.
* `laneRefresh_complete`: from `LaneRefreshValid` at `toLin`, the honest prover
  (`laneRefreshHonest`) passes on every path, with exact claims.
* `mulVec_recomb` and `vecNorm_recomb_le`: the parent opens `∑_j d^j cm_j`, and
  `‖∑_j d^j w_j‖ ≤ B ∑_{j < K} d^j` when every `‖w_j‖ ≤ B`.
* `refreshFrontTree` and `refreshTree` are the paths of a tree of the front end, without and
  with `λ⃗`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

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

/-- The parent of the children `w_j` at the radix `d`: `∑_j d^j w_j`. -/
def recomb (d : ℕ) (w : Fin K → Fin m → R) : Fin m → R :=
  ∑ j : Fin K, (d : R) ^ (j : ℕ) • w j

/-- Child `j`'s slack: child `0` carries the accumulator's `u`, the others `0`. -/
def childSlack (u : R) (j : Fin K) : R :=
  if (j : ℕ) = 0 then u else 0

theorem sum_childSlack (d : ℕ) (hK : 0 < K) (u : R) :
    ∑ j : Fin K, (d : R) ^ (j : ℕ) * childSlack u j = u := by
  rw [sum_eq_single (⟨0, hK⟩ : Fin K) (fun j _ hj => by
      have hj' : (j : ℕ) ≠ 0 := fun h => hj (Fin.ext h)
      simp [childSlack, hj'])
    (fun h => absurd (mem_univ _) h)]
  simp [childSlack]

/-- The parent opens `∑_j d^j cm_j` when child `j` opens `cm_j`. -/
theorem mulVec_recomb {κ : ℕ} (d : ℕ) (A : Matrix (Fin κ) (Fin m) R) (w : Fin K → Fin m → R) :
    A *ᵥ recomb d w = recomb d fun j => A *ᵥ w j := by
  simp only [recomb, Matrix.mulVec_sum, Matrix.mulVec_smul]

/-- `‖∑_j d^j w_j‖ ≤ B ∑_{j < K} d^j` when every `‖w_j‖ ≤ B`. -/
theorem vecNorm_recomb_le {N : NormModel R} (d : ℕ) {B : ℕ} {w : Fin K → Fin m → R}
    (h : ∀ j, N.vecNorm (w j) ≤ B) : N.vecNorm (recomb d w) ≤ B * ∑ j ∈ range K, d ^ j := by
  refine (vecNorm_sum_le _ _).trans ?_
  calc ∑ j : Fin K, N.vecNorm ((d : R) ^ (j : ℕ) • w j)
      ≤ ∑ j : Fin K, d ^ (j : ℕ) * B := sum_le_sum fun j _ => by
        rw [← Nat.cast_pow]
        exact (vecNorm_natCast_smul_le _ _).trans (Nat.mul_le_mul_left _ (h j))
    _ = B * ∑ j ∈ range K, d ^ j := by
        rw [Fin.sum_univ_eq_sum_range (fun j => d ^ j * B), ← sum_mul, mul_comm]

/-- The paths of a tree of the refresh's sum-check: `α` a path of `Tα`, `β_lo` a path of `Tβ α`,
`θ ∈ Sθ α β_lo`, `γ ∈ Sγ α β_lo θ`, and `r'` a path of `Tr α β_lo θ γ`. -/
def refreshFrontTree {E : Type*} {ℓ₀ ℓ : ℕ} (Tα : ChallengeTree E ℓ)
    (Tβ : (Fin ℓ → E) → ChallengeTree E ℓ₀) (Sθ : (Fin ℓ → E) → (Fin ℓ₀ → E) → Finset E)
    (Sγ : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → Finset E)
    (Tr : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E ℓ) :
    Set (RefreshFrontPath E ℓ₀ ℓ) :=
  {ρ | Tα.IsPath ρ.1 ∧ (Tβ ρ.1).IsPath ρ.2.1 ∧ ρ.2.2.1 ∈ Sθ ρ.1 ρ.2.1 ∧
    ρ.2.2.2.1 ∈ Sγ ρ.1 ρ.2.1 ρ.2.2.1 ∧ (Tr ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2.1).IsPath ρ.2.2.2.2}

/-- The paths of a tree of the stacked refresh: `ρ` a path of `refreshFrontTree`, and `λ⃗` a path
of `Tlam ρ`. -/
def refreshTree {E : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} (Tα : ChallengeTree E ℓ)
    (Tβ : (Fin ℓ → E) → ChallengeTree E ℓ₀) (Sθ : (Fin ℓ → E) → (Fin ℓ₀ → E) → Finset E)
    (Sγ : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → Finset E)
    (Tr : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E ℓ)
    (Tlam : RefreshFrontPath E ℓ₀ ℓ → ChallengeTree E ℓ₂) : Set (RefreshPath E ℓ₀ ℓ ℓ₂) :=
  {π | π.1 ∈ refreshFrontTree Tα Tβ Sθ Sγ Tr ∧ (Tlam π.1).IsPath π.2}

end Defs

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime] (d : ℕ)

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

/-- The parent's claim coordinates are `∑_j d^j` times the children's. -/
theorem laneVal_recomb (hK : 0 < K) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (i : Fin ((s + 1) * ν)) (u : R) (w : Fin K → Fin m → R) :
    laneVal bE rt pos lay cs r i u (recomb d w) =
      ∑ j : Fin K, (d : R) ^ (j : ℕ) * laneVal bE rt pos lay cs r i (childSlack u j) (w j) := by
  conv_lhs => rw [← sum_childSlack d hK u]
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

/-- The parent's readings are `∑_j d^j` times the children's, child `0` carrying the slack. -/
theorem laneReads_recomb (hK : 0 < K) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (βlo : Fin ℓ₀ → E)
    (r : Fin (ℓ₀ + ℓ₁) → E) (u : R) (w : Fin K → Fin m → R) (k : Fin (s + 2)) :
    laneReads cr ctw idx bE rt pos lay cs P L βlo r u (recomb d w) k =
      ∑ j : Fin K, (d : E) ^ (j : ℕ) *
        laneReads cr ctw idx bE rt pos lay cs P L βlo r (childSlack u j) (w j) k := by
  have h2 : ∀ j : Fin K, (d : R) ^ (j : ℕ) = algebraMap (ZMod q) R ((d : ZMod q) ^ (j : ℕ)) := fun j => by
    rw [map_pow, map_natCast]
  have h2E : ∀ j : Fin K, (d : E) ^ (j : ℕ) = algebraMap (ZMod q) E ((d : ZMod q) ^ (j : ℕ)) := fun j => by
    rw [map_pow, map_natCast]
  have hc : (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i u (recomb d w)) =
      fun l a => ∑ j : Fin K, algebraMap (ZMod q) R ((d : ZMod q) ^ (j : ℕ)) *
        claimOf (fun i => laneVal bE rt pos lay (cs.priv P) r i (childSlack u j) (w j)) l a := by
    funext l a
    simp only [claimOf, laneVal_recomb cr bE rt pos lay d hK, h2]
  simp only [laneReads]
  rw [hc, readCf_sum]
  simp only [h2E]

end Reads

section Poly

/-- DR-020's `Q_R(X) = eq(X, α)(∑_{i ≤ K} θ^i NC(w̃_i(X)) + γ F(X)) + γ² Acc(X)` on the fresh opening
`w_f` and the children `w_j`, with `Acc` on the parent `∑_j d^j w_j` for the accumulator's linear
equation `L`: `laneQ` plus `θ eq(X, α) ∑_j θ^j NC(w̃_j(X))`. -/
noncomputable def laneRefreshQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) : MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ (recomb d w) wf +
    C θ * ncQ b α θ (fun j => freshCf cr idx pos (w j))

/-- `Q_R` has `laneQ`'s degree bound `max(2b, deg + 1)` in every variable. -/
theorem degreeOf_laneRefreshQ_le {b : ℕ} (hb : 1 ≤ b) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x L α βlo θ γ wf w).degreeOf i ≤
      laneDeg (ℓ₀ + ℓ₁) b cs.degree i := by
  have hQ := degreeOf_laneQ_le cr ctw idx bE rt pos lay hb cs P x L α βlo γ (recomb d w) wf i
  have hN := (degreeOf_C_mul_le (ncQ b α θ fun j => freshCf cr idx pos (w j)) i θ).trans
    (degreeOf_ncQ_le hb α θ (fun j => freshCf cr idx pos (w j)) i)
  exact (degreeOf_add_le _ _ _).trans (max_le hQ (hN.trans (le_max_left _ _)))

/-- `∑_x Q_R(x)` is `laneQ`'s sum on `(∑_j d^j w_j, w_f)` plus `∑_j θ^{j+1} A_{0,j}(α)`, with
`A_{0,j}(α) = ∑_y eq(α, y) NC(cf(w_j)(y))`. -/
theorem cubeSum_laneRefreshQ (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (θ γ : E) (wf : Fin m → R) (w : Fin K → Fin m → R) :
    cubeSum (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x L α βlo θ γ wf w) =
      cubeSum (laneQ cr ctw idx bE rt pos lay b cs P x L α βlo γ (recomb d w) wf) +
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
      (∑ j : Fin K, (d : E) ^ (j : ℕ) * vc j (Fin.last _)) +
    θ * (eqVal α r * ncTheta b θ fun j => vc j (0 : Fin (s + 1)).castSucc)

theorem eval_laneRefreshQ (hK : 0 < K) (hDM : D ≤ M) (b : ℕ)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (wf : Fin m → R) (w : Fin K → Fin m → R) :
    laneRefreshFinalV d b cs P x α θ γ r (laneReads cr ctw idx bE rt pos lay cs P L βlo r 1 wf)
        (fun j => laneReads cr ctw idx bE rt pos lay cs P L βlo r (childSlack L.u j) (w j)) =
      eval r (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x L α βlo θ γ wf w) := by
  rw [laneRefreshFinalV, ← laneReads_recomb cr ctw idx bE rt pos lay d hK,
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
      laneRefreshFinalV d b cs P x α θ γ r vf vc ∧
    ctR cr bE Yf = ∑ k, eqVal lam (cube (bits k)) * vf k ∧
    ∀ j, ctR cr bE (Yc j) = ∑ k, eqVal lam (cube (bits k)) * vc j k

/-- The prover `pr` is accepted on the path `π`. -/
def RefreshProver.LaneAccepts (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) (π : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    Prop :=
  laneRefreshAccepts cr ctw idx bE rt bits d b cs P x inst π.1.1 π.1.2.1 π.1.2.2.1 π.1.2.2.2.1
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
accumulator's linear equation `L`: `LaneValid` on the parent `∑_j d^j w_j` and `w_f`, and
`NC(w_j) = 0` on the cube for every child. -/
def LaneRefreshValid (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) (wf : Fin m → R)
    (w : Fin K → Fin m → R) : Prop :=
  LaneValid cr idx bE rt pos lay b cs P x L (recomb d w) wf ∧
    ∀ j y, freshNC cr idx pos (ℓ₁ := ℓ₁) b (w j) y = 0

/-- `LaneRefreshValid` makes `∑_x Q_R(x) = γ² v_acc` for every `(α, β_lo, θ, γ)`. -/
theorem cubeSum_laneRefreshQ_of_valid (hDM : D ≤ M) {b : ℕ}
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (L : AccLin R E (ℓ₀ + ℓ₁) ((s + 1) * ν)) {wf : Fin m → R}
    {w : Fin K → Fin m → R} (hv : LaneRefreshValid cr idx bE rt pos lay d b cs P x L wf w)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ γ : E) :
    cubeSum (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x L α βlo θ γ wf w) =
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 := by
  rw [cubeSum_laneRefreshQ, cubeSum_laneQ_of_valid cr ctw idx bE rt pos lay hDM cs P x L hv.1]
  simp only [hv.2, map_zero, mul_zero, sum_const_zero, add_zero]

/-- `LaneRefreshValid` from the relations: a fresh witness in `CCSFreshRelLane` with bound `b − 1`,
children of norm at most `b − 1`, and their parent in `LaneAccRel` for the rows of `priv P`, for a
norm that is the largest centred coefficient. -/
theorem laneRefreshValid_of_rel {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) {cmf : Fin κ → R} {wf : Fin m → R}
    {w : Fin K → Fin m → R} {γacc : ℕ}
    (hfresh : CCSFreshRelLane cr N A lay cs P x (b - 1) cmf wf)
    (hw : ∀ j, N.vecNorm (w j) ≤ b - 1)
    (hacc : LaneAccRel bE rt pos lay N A (cs.priv P) γacc inst (recomb d w)) :
    LaneRefreshValid cr idx bE rt pos lay d b cs P x (inst.toLin bE rt) wf w :=
  ⟨laneValid_of_rel cr idx bE rt pos lay hN hb hDM A cs P x inst hfresh hacc,
    fun j => (freshNC_iff cr idx pos hN hb hDM (w j)).mpr (hw j)⟩

end Valid

section Complete

/-- The honest prover on the fresh opening `w_f` and the children `w_j`: the honest sum-check
prover for `Q_R` of `L = toLin`, the true readings at `r'`, child `j`'s at its slack, and the true
claims stacked with the multipliers `laneMult` (`stackClaim`). -/
noncomputable def laneRefreshHonest (b : ℕ) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (wf : Fin m → R) (w : Fin K → Fin m → R) :
    RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K where
  sc α βlo θ γ := honest
    (laneRefreshQ cr ctw idx bE rt pos lay d b cs P x (inst.toLin bE rt) α βlo θ γ wf w)
  vf ρ := laneReads cr ctw idx bE rt pos lay cs P (inst.toLin bE rt) ρ.2.1 ρ.2.2.2.2 1 wf
  vc ρ j := laneReads cr ctw idx bE rt pos lay cs P (inst.toLin bE rt) ρ.2.1 ρ.2.2.2.2
    (childSlack inst.u j) (w j)
  Yf π := stackClaim bE rt bits
    (laneCf cr ctw idx bE (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2) π.2
    (claimOf fun i => laneVal bE rt pos lay (cs.priv P) π.1.2.2.2.2 i 1 wf)
  Yc π j := stackClaim bE rt bits
    (laneCf cr ctw idx bE (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2) π.2
    (claimOf fun i => laneVal bE rt pos lay (cs.priv P) π.1.2.2.2.2 i (childSlack inst.u j) (w j))

/-- Completeness: if `LaneRefreshValid` holds at `toLin`, the honest prover is accepted on every
path, with exact claims. -/
theorem laneRefresh_complete (hK : 0 < K) {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    {wf : Fin m → R} {w : Fin K → Fin m → R}
    (hv : LaneRefreshValid cr idx bE rt pos lay d b cs P x (inst.toLin bE rt) wf w)
    (π : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) :
    (laneRefreshHonest cr ctw idx bE rt pos lay bits d b cs P x inst wf w).LaneAccepts cr ctw idx
        bE rt bits d b cs P x inst π ∧
      (laneRefreshHonest cr ctw idx bE rt pos lay bits d b cs P x inst wf w).LaneExact cr ctw idx
        bE rt pos lay bits cs P inst wf w π := by
  obtain ⟨⟨α, βlo, θ, γ, r⟩, lam⟩ := π
  obtain ⟨hc, hval⟩ := sumcheck_complete_at
    (degreeOf_laneRefreshQ_le cr ctw idx bE rt pos lay d hb cs P x (inst.toLin bE rt) α βlo θ γ wf
      w) r
  rw [cubeSum_laneRefreshQ_of_valid cr ctw idx bE rt pos lay d hDM cs P x _ hv] at hc hval
  have hrows : ∀ (u : R) (w' : Fin m → R), ∀ a, laneStackRow bE rt pos lay (cs.priv P) r
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) βlo r lam) a u
      (stackClaim bE rt bits (laneCf cr ctw idx bE (inst.toLin bE rt) βlo r) lam
        (claimOf fun i => laneVal bE rt pos lay (cs.priv P) r i u w')) w' = 0 :=
    fun u w' => (laneStackRows_eq_zero_iff bE rt pos lay (cs.priv P) r _ u _ w').mpr rfl
  refine ⟨⟨hc, hval.trans (eval_laneRefreshQ cr ctw idx bE rt pos lay d hK hDM b cs P x _ α βlo θ
      γ r wf w).symm,
    ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam 1 _ wf (hrows 1 wf),
    fun j => ctR_of_laneStackRows cr bE rt pos lay bits (cs.priv P) r _ lam _ _ (w j)
      (hrows _ (w j))⟩, fun a => ⟨hrows 1 wf a, fun j => hrows _ (w j) a⟩⟩

end Complete

end ProtogaLattice.Protocols
