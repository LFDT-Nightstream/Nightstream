import ProtogaLattice.Proofs.Folding.Merged.Batch
import ProtogaLattice.Proofs.Folding.Range.Count
import ProtogaLattice.Proofs.Folding.Range.Tree
import ProtogaLattice.Foundations.Sumcheck.Rounds

/-!
# DR-015: one sum-check for Π_NC, Π_CCS and the accumulator's claims

Decision record: `paper/decisions/DR-015-merged-sumcheck.md`, sections 2 and 5. Paper: line 1054
of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md` ("the sumcheck can be batched
with that of the range proof").

Setting as in `Proofs.Folding.Merged.Batch`: a step reads an accumulator and a fresh commitment `cm_1`
with public values `x` (DR-014). The front end reads the accumulator only through its linear
equation `L = (r, ω, c_0, u)` (`AccLin`), and every definition and theorem below with the suffix
`L` is for any `L`. DR-015's step reads an instance `(cm_0, r, Y, β, e, u)` and is the case
`L = toLin`: each definition without the suffix is its `L` version there (`mergedQ_eq_lin`,
`mergedFinal_eq_lin`, `mergedAccepts_iff_lin`, `MergedProver.accepts_iff_lin`,
`MergedProver.exact_iff_lin`, `mergedHonest_eq_lin`, `mergedValid_iff_lin`), and each theorem
without the suffix follows from its `L` version. The cube is `{0,1}^{ℓ₀+ℓ₁}`, the coefficient
variables first. The challenges are `α ∈ E^{ℓ₀+ℓ₁}`, then `β_lo ∈ E^{ℓ₀}`, then `γ ∈ E`, then the
sum-check's point `r'`; a path is `MergedPath`. The prover (`MergedProver`) sends the sum-check's
messages after `(α, β_lo, γ)`, then the fresh input's claims `Y'_1` and the accumulator's claims
`Y'_0` at `r'_hi`.

* `mergedQL` is `Q(X) = eq(X, α) (NC(w̃_1(X)) + γ F(X_hi)) + γ² Acc(X)` on the openings
  `(w̄_0, w̄_1)`, with `NC` at bound `b` (`b = 2` in DR-015) and `F` the polynomial of the CCS of
  the public values (`FieldCCS.inst`). Its degree is at most `2b` in a coefficient variable and
  `max(2b, deg + 1)` in a position variable (`mergedDeg`, `degreeOf_mergedQL_le`,
  `mergedDeg_le_max`).
* `mergedHi ρ` is `r'_hi`, the position part of the sum-check's point on the path `ρ`;
  `mergedSTree Γ Sσ` is the paths of `Γ` with `σ ∈ Sσ ρ`.
* `mergedAcceptsL` is the verifier on one path: the round checks with the bounds `mergedDeg` for
  the claim `γ² v_acc`, `v_acc = ct(ê(β_lo) · c_0)`, and the final check
  `v = eq(r', α)(NC(ỹ) + γ ∑_j c_j ∏_{l ∈ S_j} (θ(D'_l) + P_l(r'_hi))) +
  γ² ∑_i K̃_i(r'_lo) ẽ_a(r'_hi) ct(ê(r'_lo) · Y'_{0,l})` with `ỹ = ct(ê(r'_lo) · ŷ'_1)`,
  `K_i = kVecL ω_i` and DR-014's public term `P_l = pubEval`.
* `ClaimsExact`: the claims are exact for the openings, every claim row at `r'_hi` vanishes, the
  fresh input's at `u = 1` and the accumulator's at its `u`. Then the final check is the value of
  `Q` at `r'` (`eval_mergedQL_of_exact`), claim by claim (`ctE_claimOf_of_rows`).
* `MergedValidL`: `NC(w̄_1) = 0` on the cube, the decoding of `w̄_1` with `z_P = x` satisfies the
  CCS, and `∑_i ω_i X_i(u, w̄_0) = c_0`. Then `∑_x Q(x) = γ² v_acc` for every `(α, β_lo, γ)`
  (`cubeSum_mergedQL_of_valid`). At `toLin` its last part is the accumulator's equation at `r`
  (`MergedValid`). With a norm that is the largest centred coefficient, its first part is
  `‖w̄_1‖ ≤ b − 1` (`freshNC_iff`, `mergedValid_iff_norm`).
* `merged_completeL`: from `MergedValidL`, the honest prover passes on every path, with exact
  claims; `merged_complete_of_rel` starts from `CCSFreshRelCoeff` and `PointAccRel`.
* `merged_sound_treeL`: on fixed openings and no norm, if every leaf of a tree (`mergedTree`) with
  at least `2` children per coordinate of `α` and of `β_lo`, `3` values of `γ` and more than
  `mergedDeg i` children in round `i` accepts with exact claims, then `MergedValidL`. The steps:
  the sum-check at each `(α, β_lo, γ)` (`sumcheck_sound_tree_at`); the three values of `γ` split
  `∑_x Q = γ² v_acc` into `A_0(α) = 0`, `A_1(α) = 0` and `∑_x Acc − v_acc = 0`, since `β_lo` is
  drawn before `γ` (`eq_zero_of_batch`); the zero-check over the tree of `α` gives `NC` and the
  CCS on the cube, and over the tree of `β_lo` the coefficients of `Z` (`eq_zero_of_zeroCheck_tree`,
  `cubeSum_accPolyL_sub_vAccL`). These zero-checks are `mergedValidL_of_identities`; DR-020's
  refresh front end reuses `mergedValidL_of_identities`.
* `merged_sound_tree_freshL`: the same conclusion with the fresh opening in `CCSFreshRelCoeff` with
  bound `b − 1`, for a norm that is the largest centred coefficient (`freshNC_iff`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Rename

variable {R : Type*} [CommRing R]

/-- A renamed polynomial has degree `0` in a variable outside the image. -/
theorem degreeOf_rename_eq_zero {σ τ : Type*} {f : σ → τ} (hf : Function.Injective f)
    (p : MvPolynomial σ R) {i : τ} (hi : ∀ j, f j ≠ i) : (rename f p).degreeOf i = 0 := by
  classical
  rw [degreeOf, degrees_rename_of_injective hf, Multiset.count_eq_zero]
  simp only [Multiset.mem_map, not_exists, not_and]
  exact fun j _ => hi j

theorem castAdd_ne_natAdd {a b : ℕ} (j : Fin a) (k : Fin b) :
    (Fin.castAdd b j : Fin (a + b)) ≠ Fin.natAdd a k := fun h => by
  have := congrArg Fin.val h
  simp only [Fin.val_castAdd, Fin.val_natAdd] at this
  omega

end Rename

section Defs

/-- A path of the merged front end: `α ∈ E^ℓ`, `β_lo ∈ E^{ℓ₀}`, `γ ∈ E` and the sum-check's point
`r' ∈ E^ℓ`, in transcript order. -/
abbrev MergedPath (E : Type*) (ℓ₀ ℓ : ℕ) : Type _ :=
  (Fin ℓ → E) × (Fin ℓ₀ → E) × E × (Fin ℓ → E)

/-- A deterministic prover for the merged front end. The sum-check prover depends on
`(α, β_lo, γ)`; the fresh input's claims `Y'_1` and the accumulator's claims `Y'_0`, claim `l` in
the coordinates `νl + a`, depend on the whole path. -/
structure MergedProver (R E : Type*) [CommRing E] (ℓ₀ ℓ n : ℕ) where
  sc : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → SumcheckProver E ℓ
  fresh : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → Fin n → R
  acc : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → (Fin ℓ → E) → Fin n → R

/-- The round degrees: `2b` in a coefficient variable and `max(2b, deg + 1)` in a position
variable. -/
def mergedDeg (ℓ₀ ℓ₁ b dg : ℕ) : Fin (ℓ₀ + ℓ₁) → ℕ :=
  Fin.append (fun _ : Fin ℓ₀ => 2 * b) fun _ : Fin ℓ₁ => max (2 * b) (dg + 1)

theorem sum_mergedDeg (ℓ₀ ℓ₁ b dg : ℕ) :
    ∑ i, mergedDeg ℓ₀ ℓ₁ b dg i = 2 * b * ℓ₀ + max (2 * b) (dg + 1) * ℓ₁ := by
  rw [Fin.sum_univ_add]
  simp only [mergedDeg, Fin.append_left, Fin.append_right, sum_const, card_univ, Fintype.card_fin,
    smul_eq_mul]
  ring

/-- A tree with `2b + 1` children in each coefficient round and `max(2b, deg + 1) + 1` in each
position round has more than `mergedDeg i` children in round `i`. -/
theorem mergedDeg_lt_of_arity {E : Type*} {ℓ₀ ℓ₁ b dg : ℕ}
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hlo : ∀ α βlo γ (i : Fin ℓ₀) pre, 2 * b + 1 ≤ (Tr α βlo γ (Fin.castAdd ℓ₁ i) pre).card)
    (hhi : ∀ α βlo γ (i : Fin ℓ₁) pre,
      max (2 * b) (dg + 1) + 1 ≤ (Tr α βlo γ (Fin.natAdd ℓ₀ i) pre).card) :
    ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b dg i < (Tr α βlo γ i pre).card := by
  intro α βlo γ i
  refine Fin.addCases (fun j pre => ?_) (fun j pre => ?_) i
  · simp only [mergedDeg, Fin.append_left]
    have := hlo α βlo γ j pre
    omega
  · simp only [mergedDeg, Fin.append_right]
    have := hhi α βlo γ j pre
    omega

/-- The paths of a tree of the merged front end: `α` a path of `Tα`, `β_lo` a path of `Tβ α`,
`γ ∈ Sγ α β_lo`, and `r'` a path of `Tr α β_lo γ`. -/
def mergedTree {E : Type*} {ℓ₀ ℓ : ℕ} (Tα : ChallengeTree E ℓ)
    (Tβ : (Fin ℓ → E) → ChallengeTree E ℓ₀) (Sγ : (Fin ℓ → E) → (Fin ℓ₀ → E) → Finset E)
    (Tr : (Fin ℓ → E) → (Fin ℓ₀ → E) → E → ChallengeTree E ℓ) : Set (MergedPath E ℓ₀ ℓ) :=
  {ρ | Tα.IsPath ρ.1 ∧ (Tβ ρ.1).IsPath ρ.2.1 ∧ ρ.2.2.1 ∈ Sγ ρ.1 ρ.2.1 ∧
    (Tr ρ.1 ρ.2.1 ρ.2.2.1).IsPath ρ.2.2.2}

/-- `r'_hi`, the position part of the sum-check's point on the front end's path `ρ`. -/
def mergedHi {E : Type*} {ℓ₀ ℓ₁ : ℕ} (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) : Fin ℓ₁ → E :=
  fun j => ρ.2.2.2 (Fin.natAdd ℓ₀ j)

/-- The front end's paths with `σ`: `ρ` in the set `Γ` and `σ ∈ Sσ ρ`. -/
def mergedSTree {E R : Type*} {ℓ₀ ℓ : ℕ} (Γ : Set (MergedPath E ℓ₀ ℓ))
    (Sσ : MergedPath E ℓ₀ ℓ → Finset R) : Set (MergedPath E ℓ₀ ℓ × R) :=
  {τ | τ.1 ∈ Γ ∧ τ.2 ∈ Sσ τ.1}

end Defs

section Degrees

variable {ℓ₀ ℓ₁ : ℕ}

/-- A round has degree at most `max(2b, deg + 1)`. -/
theorem mergedDeg_le_max (b dg : ℕ) (i : Fin (ℓ₀ + ℓ₁)) :
    mergedDeg ℓ₀ ℓ₁ b dg i ≤ max (2 * b) (dg + 1) := by
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i
  · simp only [mergedDeg, Fin.append_left]
    exact le_max_left _ _
  · simp only [mergedDeg, Fin.append_right, le_refl]

end Degrees

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {ℓ₁ m s κ t : ℕ}
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) [Fact q.Prime]

section Verifier

/-- Claim `l` of `Y` as its `ν` coordinates in `R`. -/
def claimOf (Y : Fin ((s + 1) * ν) → R) (l : Fin (s + 1)) : Fin ν → R :=
  fun a => Y (finProdFinEquiv (l, a))

/-- `ct(ê(x) · y)` for `y ∈ R ⊗ E` given by its `ν` coordinates in `R`. -/
noncomputable def ctE (x : Fin ℓ₀ → E) (y : Fin ν → R) : E :=
  ctw.ct (ctw.tw (eqLo idx x) * liftECoeff cr bE y)

/-- The verifier's final value at `r'` from the claims `Y'_1` and `Y'_0`:
`eq(r', α)(NC(ỹ) + γ ∑_j c_j ∏_{l ∈ S_j} (θ(D'_l) + P_l(r'_hi))) +
γ² ∑_i K̃_i(r'_lo) ẽ_a(r'_hi) ct(ê(r'_lo) · Y'_{0,l})`, with `ỹ = ct(ê(r'_lo) · ŷ'_1)`. -/
noncomputable def mergedFinal (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (Y1 Y0 : Fin ((s + 1) * ν) → R) : E :=
  eqVal α r * (ncTheta b 1 (fun _ : Fin 1 =>
      ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y1 0)) +
    γ * cs.combine fun l => claimValCoeff cr bE (claimOf Y1 l.succ) +
      cs.pubEval P x l fun j => r (Fin.natAdd ℓ₀ j)) +
  γ ^ 2 * ∑ i : Fin ((s + 1) * ν),
    eval (fun j => r (Fin.castAdd ℓ₁ j)) (mle (K := E) (kVec cr ctw idx inst.β βlo i)) *
      eval (fun j => r (Fin.natAdd ℓ₀ j)) (mle (eCoord bE inst.r (finProdFinEquiv.symm i).2)) *
      ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y0 (finProdFinEquiv.symm i).1)

/-- The verifier's final value at `r'` from the claims `Y'_1` and `Y'_0`, for the accumulator's
linear equation `L`: `eq(r', α)(NC(ỹ) + γ ∑_j c_j ∏_{l ∈ S_j} (θ(D'_l) + P_l(r'_hi))) +
γ² ∑_i K̃_i(r'_lo) ẽ_a(r'_hi) ct(ê(r'_lo) · Y'_{0,l})`, with `ỹ = ct(ê(r'_lo) · ŷ'_1)`,
`K_i = kVecL ω_i` and `ẽ_a` at `L.r`. -/
noncomputable def mergedFinalL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (Y1 Y0 : Fin ((s + 1) * ν) → R) : E :=
  eqVal α r * (ncTheta b 1 (fun _ : Fin 1 =>
      ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y1 0)) +
    γ * cs.combine fun l => claimValCoeff cr bE (claimOf Y1 l.succ) +
      cs.pubEval P x l fun j => r (Fin.natAdd ℓ₀ j)) +
  γ ^ 2 * ∑ i : Fin ((s + 1) * ν),
    eval (fun j => r (Fin.castAdd ℓ₁ j)) (mle (K := E) (kVecL cr ctw idx (L.ω i) βlo)) *
      eval (fun j => r (Fin.natAdd ℓ₀ j)) (mle (eCoord bE L.r (finProdFinEquiv.symm i).2)) *
      ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y0 (finProdFinEquiv.symm i).1)

/-- DR-015's final value is `mergedFinalL` at `toLin`. -/
theorem mergedFinal_eq_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (Y1 Y0 : Fin ((s + 1) * ν) → R) :
    mergedFinal cr ctw idx bE b cs P x inst α βlo γ r Y1 Y0 =
      mergedFinalL cr ctw idx bE b cs P x inst.toLin α βlo γ r Y1 Y0 :=
  rfl

/-- The merged verifier on one path `(α, β_lo, γ, r')`, with the sum-check's messages `g` and the
claims `Y'_1`, `Y'_0`: the round checks with the bounds `mergedDeg` for the claim `γ² v_acc`, and
the final check. -/
def mergedAccepts (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial E) (Y1 Y0 : Fin ((s + 1) * ν) → R) : Prop :=
  RoundChecksAt (mergedDeg ℓ₀ ℓ₁ b cs.degree) (γ ^ 2 * vAcc cr ctw idx inst.β βlo inst.e inst.Y)
      g r ∧
    reducedClaim (γ ^ 2 * vAcc cr ctw idx inst.β βlo inst.e inst.Y) g r =
      mergedFinal cr ctw idx bE b cs P x inst α βlo γ r Y1 Y0

/-- The merged verifier on one path `(α, β_lo, γ, r')` for the accumulator's linear equation `L`,
with the sum-check's messages `g` and the claims `Y'_1`, `Y'_0`: the round checks with the bounds
`mergedDeg` for the claim `γ² v_acc`, `v_acc = ct(ê(β_lo) · c_0)`, and the final check. -/
def mergedAcceptsL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E)
    (g : Fin (ℓ₀ + ℓ₁) → Polynomial E) (Y1 Y0 : Fin ((s + 1) * ν) → R) : Prop :=
  RoundChecksAt (mergedDeg ℓ₀ ℓ₁ b cs.degree) (γ ^ 2 * vAccL cr ctw idx βlo L.c0) g r ∧
    reducedClaim (γ ^ 2 * vAccL cr ctw idx βlo L.c0) g r =
      mergedFinalL cr ctw idx bE b cs P x L α βlo γ r Y1 Y0

/-- DR-015's verifier is `mergedAcceptsL` at `toLin`. -/
theorem mergedAccepts_iff_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) (g : Fin (ℓ₀ + ℓ₁) → Polynomial E)
    (Y1 Y0 : Fin ((s + 1) * ν) → R) :
    mergedAccepts cr ctw idx bE b cs P x inst α βlo γ r g Y1 Y0 ↔
      mergedAcceptsL cr ctw idx bE b cs P x inst.toLin α βlo γ r g Y1 Y0 :=
  Iff.rfl

/-- The prover `pr` is accepted on the path `ρ`. -/
def MergedProver.Accepts (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) : Prop :=
  mergedAccepts cr ctw idx bE b cs P x inst ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2
    ((pr.sc ρ.1 ρ.2.1 ρ.2.2.1).msgs ρ.2.2.2) (pr.fresh ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2)
    (pr.acc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2)

/-- The prover `pr` is accepted on the path `ρ`, for the accumulator's linear equation `L`. -/
def MergedProver.AcceptsL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) : Prop :=
  mergedAcceptsL cr ctw idx bE b cs P x L ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2
    ((pr.sc ρ.1 ρ.2.1 ρ.2.2.1).msgs ρ.2.2.2) (pr.fresh ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2)
    (pr.acc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2)

/-- DR-015's acceptance is `AcceptsL` at `toLin`. -/
theorem MergedProver.accepts_iff_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    pr.Accepts cr ctw idx bE b cs P x inst ρ ↔ pr.AcceptsL cr ctw idx bE b cs P x inst.toLin ρ :=
  Iff.rfl

omit [Fact q.Prime] in
/-- The claims are exact for the openings `(w̄_0, w̄_1)` at `r'_hi`: every claim row of the CCS `cs`
vanishes, the fresh input's at `u = 1` and the accumulator's at `u_0`. -/
def ClaimsExact (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (rhi : Fin ℓ₁ → E) (u0 : R)
    (Y1 Y0 : Fin ((s + 1) * ν) → R) (w0 w1 : Fin m → R) : Prop :=
  ∀ i, pointRow bE pos cs rhi i 1 Y1 w1 = 0 ∧ pointRow bE pos cs rhi i u0 Y0 w0 = 0

/-- The prover's claims on the path `ρ` are exact for `(w̄_0, w̄_1)`, with the rows of `priv P`. -/
def MergedProver.Exact (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
    (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) : Prop :=
  ClaimsExact bE pos (cs.priv P) (fun j => ρ.2.2.2 (Fin.natAdd ℓ₀ j)) inst.u
    (pr.fresh ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2) (pr.acc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2) w0 w1

/-- The prover's claims on the path `ρ` are exact for `(w̄_0, w̄_1)`, with the rows of `priv P` and
the accumulator's slack `L.u`. -/
def MergedProver.ExactL (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν))
    (w0 w1 : Fin m → R) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) : Prop :=
  ClaimsExact bE pos (cs.priv P) (fun j => ρ.2.2.2 (Fin.natAdd ℓ₀ j)) L.u
    (pr.fresh ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2) (pr.acc ρ.1 ρ.2.1 ρ.2.2.1 ρ.2.2.2) w0 w1

/-- DR-015's exact claims are `ExactL` at `toLin`. -/
theorem MergedProver.exact_iff_lin (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
    (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    pr.Exact bE pos cs P inst w0 w1 ρ ↔ pr.ExactL bE pos cs P inst.toLin w0 w1 ρ :=
  Iff.rfl

end Verifier

section Poly

/-- The fresh witness's coefficient vector on the cube, `cf(w̄_1)`. -/
noncomputable def freshCf (w : Fin m → R) : (Fin (ℓ₀ + ℓ₁) → Bool) → ZMod q :=
  cfVec idx fun j => cr.rep (w (pos j))

/-- `NC(cf(w̄_1)(y)) = ∏_{a=−b+1}^{b−1} (cf(w̄_1)(y) − a)` at a point `y` of the cube. -/
noncomputable def freshNC (b : ℕ) (w : Fin m → R) (y : Fin (ℓ₀ + ℓ₁) → Bool) : ZMod q :=
  ∏ a ∈ Ioo (-(b : ℤ)) b, (freshCf cr idx pos w y - a)

/-- Row `y_hi` of the CCS of the public values `x` at the decoding of `w̄_1`. -/
noncomputable def freshCCS (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (w : Fin m → R) (y : Fin (ℓ₀ + ℓ₁) → Bool) : ZMod q :=
  (cs.inst P x).rowVal (decodeCoeff cr pos w) fun j => y (Fin.natAdd ℓ₀ j)

/-- DR-015's `Q(X) = eq(X, α) (NC(w̃_1(X)) + γ F(X_hi)) + γ² Acc(X)` on the openings
`(w̄_0, w̄_1)`. -/
noncomputable def mergedQ (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (w0 w1 : Fin m → R) :
    MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  ncQ b α 1 (fun _ : Fin 1 => freshCf cr idx pos w1) +
    C γ * (eqPoly α * rename (Fin.natAdd ℓ₀) ((cs.inst P x).poly (decodeCoeff cr pos w1))) +
    C (γ ^ 2) * accPoly cr ctw idx bE pos (cs.priv P) inst.r inst.β βlo inst.u w0

/-- `Q(X) = eq(X, α) (NC(w̃_1(X)) + γ F(X_hi)) + γ² Acc(X)` on the openings `(w̄_0, w̄_1)`, for the
accumulator's linear equation `L`. -/
noncomputable def mergedQL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (w0 w1 : Fin m → R) :
    MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  ncQ b α 1 (fun _ : Fin 1 => freshCf cr idx pos w1) +
    C γ * (eqPoly α * rename (Fin.natAdd ℓ₀) ((cs.inst P x).poly (decodeCoeff cr pos w1))) +
    C (γ ^ 2) * accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0

/-- DR-015's `Q` is `mergedQL` at `toLin`. -/
theorem mergedQ_eq_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (w0 w1 : Fin m → R) :
    mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1 =
      mergedQL cr ctw idx bE pos b cs P x inst.toLin α βlo γ w0 w1 :=
  rfl

theorem degreeOf_accPolyL_le (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E)
    (ω : Fin ((s + 1) * ν) → R) (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (accPolyL cr ctw idx bE pos cs r ω βlo u w).degreeOf i ≤ 2 := by
  refine (degreeOf_sum_le _ _ _).trans (Finset.sup_le fun k _ => ?_)
  refine (degreeOf_mul_le _ _ _).trans ?_
  refine le_trans (Nat.add_le_add_right (degreeOf_mul_le _ _ _) _) ?_
  have hL := degreeOf_mle_le (E := E)
    (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm k).1 u w j)) i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [degreeOf_rename_of_injective (Fin.castAdd_injective ℓ₀ ℓ₁),
      degreeOf_rename_eq_zero (Fin.natAdd_injective ℓ₁ ℓ₀) _ fun k => (castAdd_ne_natAdd j k).symm]
    have := degreeOf_mle_le (E := E) (K := E) (kVecL cr ctw idx (ω k) βlo) j
    have := degreeOf_mle_le (E := E)
      (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm k).1 u w j))
      (Fin.castAdd ℓ₁ j)
    omega
  · rw [degreeOf_rename_eq_zero (Fin.castAdd_injective ℓ₀ ℓ₁) _ fun k => castAdd_ne_natAdd k j,
      degreeOf_rename_of_injective (Fin.natAdd_injective ℓ₁ ℓ₀)]
    have := degreeOf_mle_le (E := E) (eCoord bE r (finProdFinEquiv.symm k).2) j
    have := degreeOf_mle_le (E := E)
      (cfVec idx fun j => cr.rep (claimLVal pos cs (finProdFinEquiv.symm k).1 u w j))
      (Fin.natAdd ℓ₀ j)
    omega

theorem degreeOf_accPoly_le (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (r : Fin ℓ₁ → E) (β : Fin t → R)
    (βlo : Fin ℓ₀ → E) (u : R) (w : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (accPoly cr ctw idx bE pos cs r β βlo u w).degreeOf i ≤ 2 :=
  degreeOf_accPolyL_le cr ctw idx bE pos cs r (fun i => pow β i) βlo u w i

/-- `Q` has degree at most `2b` in a coefficient variable and `max(2b, deg + 1)` in a position
variable. -/
theorem degreeOf_mergedQL_le {b : ℕ} (hb : 1 ≤ b) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (w0 w1 : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1).degreeOf i ≤
      mergedDeg ℓ₀ ℓ₁ b cs.degree i := by
  have hnc := degreeOf_ncQ_le hb α (1 : E) (fun _ : Fin 1 => freshCf cr idx pos w1) i
  have hacc := degreeOf_accPolyL_le cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0 i
  have hlow : 2 * b ≤ mergedDeg ℓ₀ ℓ₁ b cs.degree i := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;>
      simp only [mergedDeg, Fin.append_left, Fin.append_right, le_refl, le_max_left]
  have hF : (C γ * (eqPoly α * rename (Fin.natAdd ℓ₀) ((cs.inst P x).poly
      (decodeCoeff cr pos w1)))).degreeOf i ≤ 1 + (rename (Fin.natAdd ℓ₀)
        ((cs.inst P x).poly (E := E) (decodeCoeff cr pos w1))).degreeOf i :=
    (degreeOf_C_mul_le _ _ _).trans ((degreeOf_mul_le _ _ _).trans
      (Nat.add_le_add_right (degreeOf_eqPoly_le α i) _))
  have hF' : 1 + (rename (Fin.natAdd ℓ₀) ((cs.inst P x).poly (E := E)
      (decodeCoeff cr pos w1))).degreeOf i ≤ mergedDeg ℓ₀ ℓ₁ b cs.degree i := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · rw [degreeOf_rename_eq_zero (Fin.natAdd_injective ℓ₁ ℓ₀) _ fun k =>
        (castAdd_ne_natAdd j k).symm]
      simp only [mergedDeg, Fin.append_left]
      omega
    · rw [degreeOf_rename_of_injective (Fin.natAdd_injective ℓ₁ ℓ₀)]
      have := (cs.inst P x).degreeOf_poly_le (E := E) (decodeCoeff cr pos w1) j
      rw [FieldCCS.degree_inst] at this
      simp only [mergedDeg, Fin.append_right]
      omega
  have hA := (degreeOf_C_mul_le (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0)
    i (γ ^ 2)).trans hacc
  exact (degreeOf_add_le _ _ _).trans (max_le ((degreeOf_add_le _ _ _).trans
    (max_le (hnc.trans hlow) (hF.trans hF'))) (hA.trans ((by omega : 2 ≤ 2 * b).trans hlow)))

/-- DR-015's `Q` has degree at most `2b` in a coefficient variable and `max(2b, deg + 1)` in a
position variable. -/
theorem degreeOf_mergedQ_le {b : ℕ} (hb : 1 ≤ b) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (w0 w1 : Fin m → R) (i : Fin (ℓ₀ + ℓ₁)) :
    (mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1).degreeOf i ≤
      mergedDeg ℓ₀ ℓ₁ b cs.degree i :=
  degreeOf_mergedQL_le cr ctw idx bE pos hb cs P x inst.toLin α βlo γ w0 w1 i

omit [Fact q.Prime] in
theorem ncTheta_one (b : ℕ) (y : E) :
    ncTheta b 1 (fun _ : Fin 1 => y) = ∏ a ∈ Ioo (-(b : ℤ)) b, (y - a) := by
  simp [ncTheta]

/-- `∑_x Q(x) = A_0(α) + γ A_1(α) + γ² ∑_x Acc(x)`, with `A_0(α) = ∑_y eq(α, y) NC(cf(w̄_1)(y))`
and `A_1(α) = ∑_y eq(α, y) F(y_hi)`. -/
theorem cubeSum_mergedQL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (w0 w1 : Fin m → R) :
    cubeSum (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1) =
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) +
        γ * ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y) +
        γ ^ 2 * cubeSum (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0) := by
  simp only [cubeSum, mergedQL, map_add, map_mul, eval_C, sum_add_distrib, mul_sum]
  congr 2
  · refine sum_congr rfl fun y _ => ?_
    rw [ncQ, eval_mul, eval_eqPoly, eval_cube_ncPoly, ncTheta_one, freshNC, map_prod]
    simp only [map_sub, map_intCast]
  · refine sum_congr rfl fun y _ => ?_
    rw [eval_eqPoly, eval_rename, freshCCS, ← FieldCCS.eval_cube_poly]
    rfl

/-- `∑_x Q(x) = A_0(α) + γ A_1(α) + γ² ∑_x Acc(x)` for DR-015's `Q`. -/
theorem cubeSum_mergedQ (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (γ : E) (w0 w1 : Fin m → R) :
    cubeSum (mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1) =
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) +
        γ * ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y) +
        γ ^ 2 * cubeSum (accPoly cr ctw idx bE pos (cs.priv P) inst.r inst.β βlo inst.u w0) :=
  cubeSum_mergedQL cr ctw idx bE pos b cs P x inst.toLin α βlo γ w0 w1

/-- When the `ν` claim rows of claim `l` at `r'_hi` vanish, `ct(ê(r'_lo) · Y_l)` is the multilinear
extension of `L_l(u, w)`'s coefficients at `r'`. -/
theorem ctE_claimOf_of_rows (hD : 1 ≤ D) (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (r : Fin (ℓ₀ + ℓ₁) → E) (l : Fin (s + 1)) (u : R) (Y : Fin ((s + 1) * ν) → R) (w : Fin m → R)
    (h : ∀ a,
      pointRow bE pos cs (fun j => r (Fin.natAdd ℓ₀ j)) (finProdFinEquiv (l, a)) u Y w = 0) :
    ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y l) =
      eval r (mle (cfVec idx fun j => cr.rep (claimLVal pos cs l u w j))) := by
  have hr : Fin.append (fun j => r (Fin.castAdd ℓ₁ j)) (fun j => r (Fin.natAdd ℓ₀ j)) = r :=
    Fin.append_castAdd_natAdd
  have h' := (pointRows_eq_zero_iff bE pos cr cs _ l u Y w).mp h
  show ctw.ct (ctw.tw _ * liftECoeff cr bE fun a => Y (finProdFinEquiv (l, a))) = _
  rw [h', ct_tw_ringEval ctw hD hDM idx (fun j => cr.natDegree_lt _), hr]

/-- With exact claims the verifier's final value is `Q(r')`. -/
theorem eval_mergedQL_of_exact (hD : 1 ≤ D) (hDM : D ≤ M) (b : ℕ)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) {Y1 Y0 : Fin ((s + 1) * ν) → R} {w0 w1 : Fin m → R}
    (hex : ClaimsExact bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) L.u Y1 Y0 w0 w1) :
    mergedFinalL cr ctw idx bE b cs P x L α βlo γ r Y1 Y0 =
      eval r (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1) := by
  have hct := ctE_claimOf_of_rows cr ctw idx bE pos hD hDM (cs.priv P) r
  have hN : ncTheta b 1 (fun _ : Fin 1 =>
      ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y1 0)) =
        eval r (ncPoly b 1 fun _ : Fin 1 => freshCf cr idx pos w1) := by
    rw [eval_ncPoly, hct 0 1 Y1 w1 fun a => (hex _).1]
    rfl
  have hz := decodeCoeff_zero cr pos w1
  have hθ : ∀ l : Fin s, claimValCoeff cr bE (claimOf Y1 l.succ) +
      cs.pubEval P x l (fun j => r (Fin.natAdd ℓ₀ j)) =
        eval (fun j => r (Fin.natAdd ℓ₀ j))
          (mle ((cs.inst P x).mulVec l (decodeCoeff cr pos w1))) := fun l => by
    rw [FieldCCS.eval_mle_inst _ _ _ hz]
    congr 1
    have hrow : ∀ a, (claimOf Y1 l.succ) a = ∑ j, algebraMap (ZMod q) R
        (bE.repr (eqVal (cube j) fun k => r (Fin.natAdd ℓ₀ k)) a) *
          claimLVal pos (cs.priv P) l.succ 1 w1 j := fun a => by
      have h0 := (hex (finProdFinEquiv (l.succ, a))).1
      rw [pointRow, Equiv.symm_apply_apply, sub_eq_zero] at h0
      exact h0.symm
    have hθa : ∀ a, thetaCoeff cr ((claimOf Y1 l.succ) a) =
        ∑ j, bE.repr (eqVal (cube j) fun k => r (Fin.natAdd ℓ₀ k)) a *
          (cs.priv P).mulVec l (decodeCoeff cr pos w1) j := fun a => by
      rw [hrow a, map_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [thetaCoeff_algebraMap_mul, claimLVal_succ, map_sum, FieldCCS.mulVec]
      congr 1
      exact sum_congr rfl fun b _ => by
        rw [thetaCoeff_algebraMap_mul, ringValAt_one, decodeCoeff]
    rw [claimValCoeff, eval_mle]
    simp only [hθa, sum_smul]
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    rw [← eqVal_cube, ← Algebra.smul_def]
    simp only [mul_comm (bE.repr _ _), mul_smul]
    rw [← smul_sum, bE.sum_repr]
  have hF : (cs.combine fun l => claimValCoeff cr bE (claimOf Y1 l.succ) +
      cs.pubEval P x l fun j => r (Fin.natAdd ℓ₀ j)) =
        eval r (rename (Fin.natAdd ℓ₀) ((cs.inst P x).poly (decodeCoeff cr pos w1))) := by
    rw [eval_rename, FieldCCS.eval_poly]
    exact congrArg cs.combine (funext hθ)
  have hA : (∑ i : Fin ((s + 1) * ν),
      eval (fun j => r (Fin.castAdd ℓ₁ j)) (mle (K := E) (kVecL cr ctw idx (L.ω i) βlo)) *
        eval (fun j => r (Fin.natAdd ℓ₀ j)) (mle (eCoord bE L.r (finProdFinEquiv.symm i).2)) *
        ctE cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j)) (claimOf Y0 (finProdFinEquiv.symm i).1)) =
      eval r (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0) := by
    rw [accPolyL, map_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [eval_mul, eval_mul, eval_rename, eval_rename, hct _ L.u Y0 w0 fun a => (hex _).2]
    rfl
  rw [mergedFinalL, mergedQL, ncQ]
  simp only [map_add, map_mul, eval_C, eval_eqPoly]
  rw [← hN, ← hF, ← hA]
  ring

/-- With exact claims DR-015's final value is `Q(r')`. -/
theorem eval_mergedQ_of_exact (hD : 1 ≤ D) (hDM : D ≤ M) (b : ℕ)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E)
    (γ : E) (r : Fin (ℓ₀ + ℓ₁) → E) {Y1 Y0 : Fin ((s + 1) * ν) → R} {w0 w1 : Fin m → R}
    (hex : ClaimsExact bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) inst.u Y1 Y0 w0 w1) :
    mergedFinal cr ctw idx bE b cs P x inst α βlo γ r Y1 Y0 =
      eval r (mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1) :=
  eval_mergedQL_of_exact cr ctw idx bE pos hD hDM b cs P x inst.toLin α βlo γ r hex

end Poly

section Sound

/-- What the merged front end establishes about the openings `(w̄_0, w̄_1)`: `NC(w̄_1) = 0` on the
cube, the decoding of `w̄_1` with `z_P = x` satisfies the CCS, and `w̄_0` satisfies the
accumulator's equation at `r` for the rows of `priv P`. -/
def MergedValid (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (w0 w1 : Fin m → R) : Prop :=
  (∀ y, freshNC cr idx pos (ℓ₁ := ℓ₁) b w1 y = 0) ∧ cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
    ∑ i : Fin ((s + 1) * ν), pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y w0 =
      inst.e

/-- What the merged front end establishes about the openings `(w̄_0, w̄_1)` for the accumulator's
linear equation `L`: `NC(w̄_1) = 0` on the cube, the decoding of `w̄_1` with `z_P = x` satisfies
the CCS, and `∑_i ω_i X_i(u, w̄_0) = c_0` for the rows of `priv P`. -/
def MergedValidL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (L : AccLin R E ℓ₁ ((s + 1) * ν)) (w0 w1 : Fin m → R) :
    Prop :=
  (∀ y, freshNC cr idx pos (ℓ₁ := ℓ₁) b w1 y = 0) ∧ cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
    ∑ i : Fin ((s + 1) * ν), L.ω i * pointVal bE pos (cs.priv P) L.r i L.u w0 = L.c0

/-- `MergedValid` is `MergedValidL` at `toLin`. -/
theorem mergedValid_iff_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (w0 w1 : Fin m → R) :
    MergedValid cr idx bE pos b cs P x inst w0 w1 ↔
      MergedValidL cr idx bE pos b cs P x inst.toLin w0 w1 :=
  and_congr_right' (and_congr_right' (pointAccEq_iff_lin bE pos (cs.priv P) inst w0))

/-- `MergedValidL` makes `∑_x Q(x) = γ² v_acc` for every `(α, β_lo, γ)`. -/
theorem cubeSum_mergedQL_of_valid (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : MergedValidL cr idx bE pos b cs P x L w0 w1) (α : Fin (ℓ₀ + ℓ₁) → E)
    (βlo : Fin ℓ₀ → E) (γ : E) :
    cubeSum (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1) =
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 := by
  have hccs : (cs.inst P x).Sat (decodeCoeff cr pos w1) :=
    (cs.inst_sat_iff P x (decodeCoeff_zero cr pos w1)).mpr hv.2.1
  have hZ : accZL bE pos (cs.priv P) L.r L.ω L.c0 L.u w0 = 0 := by
    rw [accZL, hv.2.2, sub_self]
  have hacc := cubeSum_accPolyL_sub_vAccL cr ctw idx bE pos hDM (cs.priv P) L.r L.ω βlo L.c0 L.u w0
  rw [hZ, ctAt_eq_sum] at hacc
  simp only [map_zero, Polynomial.coeff_zero, mul_zero, sum_const_zero, sub_eq_zero] at hacc
  rw [cubeSum_mergedQL, hacc]
  simp only [freshCCS, hv.1, hccs _, map_zero, mul_zero, sum_const_zero, zero_add]

/-- `MergedValid` makes `∑_x Q(x) = γ² v_acc` for every `(α, β_lo, γ)`. -/
theorem cubeSum_mergedQ_of_valid (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) {w0 w1 : Fin m → R}
    (hv : MergedValid cr idx bE pos b cs P x inst w0 w1) (α : Fin (ℓ₀ + ℓ₁) → E)
    (βlo : Fin ℓ₀ → E) (γ : E) :
    cubeSum (mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1) =
      γ ^ 2 * vAcc cr ctw idx inst.β βlo inst.e inst.Y :=
  cubeSum_mergedQL_of_valid cr ctw idx bE pos hDM cs P x inst.toLin
    ((mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).mp hv) α βlo γ

/-- The honest prover on the openings `(w̄_0, w̄_1)`: the honest sum-check prover for `Q`, and the
exact claims at `r'_hi`. -/
noncomputable def mergedHonest (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w0 w1 : Fin m → R) :
    MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν) where
  sc α βlo γ := honest (mergedQ cr ctw idx bE pos b cs P x inst α βlo γ w0 w1)
  fresh _ _ _ r i := ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j)
    fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2) *
      claimLVal pos (cs.priv P) (finProdFinEquiv.symm i).1 1 w1 j
  acc _ _ _ r i := ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j)
    fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2) *
      claimLVal pos (cs.priv P) (finProdFinEquiv.symm i).1 inst.u w0 j

/-- The honest prover on the openings `(w̄_0, w̄_1)` for the accumulator's linear equation `L`: the
honest sum-check prover for `Q`, and the exact claims at `r'_hi`. -/
noncomputable def mergedHonestL (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) (w0 w1 : Fin m → R) :
    MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν) where
  sc α βlo γ := honest (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1)
  fresh _ _ _ r i := ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j)
    fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2) *
      claimLVal pos (cs.priv P) (finProdFinEquiv.symm i).1 1 w1 j
  acc _ _ _ r i := ∑ j, algebraMap (ZMod q) R (bE.repr (eqVal (cube j)
    fun k => r (Fin.natAdd ℓ₀ k)) (finProdFinEquiv.symm i).2) *
      claimLVal pos (cs.priv P) (finProdFinEquiv.symm i).1 L.u w0 j

/-- DR-015's honest prover is `mergedHonestL` at `toLin`. -/
theorem mergedHonest_eq_lin (b : ℕ) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w0 w1 : Fin m → R) :
    mergedHonest cr ctw idx bE pos b cs P x inst w0 w1 =
      mergedHonestL cr ctw idx bE pos b cs P x inst.toLin w0 w1 :=
  rfl

/-- Completeness: if `MergedValidL` holds, the honest prover is accepted on every path, with exact
claims. -/
theorem merged_completeL {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) {w0 w1 : Fin m → R}
    (hv : MergedValidL cr idx bE pos b cs P x L w0 w1) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    (mergedHonestL cr ctw idx bE pos b cs P x L w0 w1).AcceptsL cr ctw idx bE b cs P x L ρ ∧
      (mergedHonestL cr ctw idx bE pos b cs P x L w0 w1).ExactL bE pos cs P L w0 w1 ρ := by
  obtain ⟨α, βlo, γ, r⟩ := ρ
  have hex : (mergedHonestL cr ctw idx bE pos b cs P x L w0 w1).ExactL bE pos cs P L w0 w1
      (α, βlo, γ, r) := fun i => ⟨sub_self _, sub_self _⟩
  obtain ⟨hc, hval⟩ := sumcheck_complete_at
    (degreeOf_mergedQL_le cr ctw idx bE pos hb cs P x L α βlo γ w0 w1) r
  rw [cubeSum_mergedQL_of_valid cr ctw idx bE pos hDM cs P x L hv] at hc hval
  exact ⟨⟨hc, hval.trans (eval_mergedQL_of_exact cr ctw idx bE pos hD hDM b cs P x L α βlo γ r
    hex).symm⟩, hex⟩

/-- Completeness: if `MergedValid` holds, the honest prover is accepted on every path, with exact
claims. -/
theorem merged_complete {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) {w0 w1 : Fin m → R}
    (hv : MergedValid cr idx bE pos b cs P x inst w0 w1) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Accepts cr ctw idx bE b cs P x inst ρ ∧
      (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Exact bE pos cs P inst w0 w1 ρ :=
  merged_completeL cr ctw idx bE pos hb hD hDM cs P x inst.toLin
    ((mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).mp hv) ρ

/-- The front end's last steps. If `A_0(α) = ∑_y eq(α, y) NC(cf(w̄_1)(y))` and
`A_1(α) = ∑_y eq(α, y) F(y_hi)` vanish on every path of a tree `Tα` with at least two children per
node, and `∑_x Acc(x) − v_acc` vanishes on every path `β_lo` of such a tree `Tβ`, then
`MergedValidL`: the zero-check over `Tα` gives `NC` and the CCS on the cube, and over `Tβ` the
coefficients of `Z`. -/
theorem mergedValidL_of_identities (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν)) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : ChallengeTree E ℓ₀} (hβ : ∀ i pre, 1 < (Tβ i pre).card)
    (hA0 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) = 0)
    (hA1 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y) = 0)
    (hA2 : ∀ βlo, Tβ.IsPath βlo →
      cubeSum (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0) -
        vAccL cr ctw idx βlo L.c0 = 0) :
    MergedValidL cr idx bE pos b cs P x L w0 w1 := by
  have hNC : ∀ y, freshNC cr idx pos b w1 y = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tα hα (f := fun y => algebraMap (ZMod q) E
        (freshNC cr idx pos b w1 y)) hA0 y)
  have hCCS : ∀ y, freshCCS cr pos cs P x w1 y = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tα hα (f := fun y => algebraMap (ZMod q) E
        (freshCCS cr pos cs P x w1 y)) hA1 y)
  set Z := accZL bE pos (cs.priv P) L.r L.ω L.c0 L.u w0
  have hZcoeff : ∀ y : Fin ℓ₀ → Bool, (cr.rep Z).coeff (idx y) = 0 := fun y =>
    (map_eq_zero_iff _ (algebraMap (ZMod q) E).injective).mp
      (eq_zero_of_zeroCheck_tree Tβ hβ (f := fun y => algebraMap (ZMod q) E
        ((cr.rep Z).coeff (idx y))) (fun βlo hβ' => by
          rw [← ctAt_eqLo_eq_sum_cube cr ctw idx hDM, ← cubeSum_accPolyL_sub_vAccL cr ctw idx bE
            pos hDM]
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
  refine ⟨hNC, (cs.inst_sat_iff P x (decodeCoeff_zero cr pos w1)).mp fun xhi => ?_,
    sub_eq_zero.mp hZ⟩
  have := hCCS (Fin.append (fun _ => false) xhi)
  simpa [freshCCS, Fin.append_right] using this

/-- The front end's last steps for DR-015's accumulator: `MergedValid` from the identities on the
trees `Tα` and `Tβ`. -/
theorem mergedValid_of_identities (hDM : D ≤ M) {b : ℕ} (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : ChallengeTree E ℓ₀} (hβ : ∀ i pre, 1 < (Tβ i pre).card)
    (hA0 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y) = 0)
    (hA1 : ∀ α, Tα.IsPath α →
      ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y) = 0)
    (hA2 : ∀ βlo, Tβ.IsPath βlo →
      cubeSum (accPoly cr ctw idx bE pos (cs.priv P) inst.r inst.β βlo inst.u w0) -
        vAcc cr ctw idx inst.β βlo inst.e inst.Y = 0) :
    MergedValid cr idx bE pos b cs P x inst w0 w1 :=
  (mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).mpr
    (mergedValidL_of_identities cr ctw idx bE pos hDM cs P x inst.toLin w0 w1 hα hβ hA0 hA1 hA2)

/-- Soundness on trees, on fixed openings `(w̄_0, w̄_1)` and with no norm assumed, for the
accumulator's linear equation `L`. Let every node of `Tα` and of every `Tβ α` have at least two
children, every `Sγ α β_lo` at least three elements, and every node of level `i` of every
`Tr α β_lo γ` more than `mergedDeg i` children. If at every leaf the prover is accepted and its
claims are exact for `(w̄_0, w̄_1)`, then `MergedValidL`. -/
theorem merged_sound_treeL {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    (h : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧
      pr.ExactL bE pos cs P L w0 w1 ρ) :
    MergedValidL cr idx bE pos b cs P x L w0 w1 := by
  set A0 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshNC cr idx pos b w1 y)
  set A1 : (Fin (ℓ₀ + ℓ₁) → E) → E := fun α =>
    ∑ y, eqVal α (cube y) * algebraMap (ZMod q) E (freshCCS cr pos cs P x w1 y)
  set A2 : (Fin ℓ₀ → E) → E := fun βlo =>
    cubeSum (accPolyL cr ctw idx bE pos (cs.priv P) L.r L.ω βlo L.u w0) -
      vAccL cr ctw idx βlo L.c0
  have h1 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → ∀ γ ∈ Sγ α βlo,
      γ ^ 2 * vAccL cr ctw idx βlo L.c0 =
        cubeSum (mergedQL cr ctw idx bE pos b cs P x L α βlo γ w0 w1) :=
    fun α hα' βlo hβ' γ hγ' => sumcheck_sound_tree_at (Tr α βlo γ)
      (fun i pre => ⟨sampling_field _, hr α βlo γ i pre⟩)
      (degreeOf_mergedQL_le cr ctw idx bE pos hb cs P x L α βlo γ w0 w1) (pr.sc α βlo γ)
      fun r hr' => by
        obtain ⟨⟨hc, hv⟩, hex⟩ := h (α, βlo, γ, r) ⟨hα', hβ', hγ', hr'⟩
        exact ⟨hc, hv.trans (eval_mergedQL_of_exact cr ctw idx bE pos hD hDM b cs P x L α βlo γ r
          hex)⟩
  have h2 : ∀ α, Tα.IsPath α → ∀ βlo, (Tβ α).IsPath βlo → A0 α = 0 ∧ A1 α = 0 ∧ A2 βlo = 0 :=
    fun α hα' βlo hβ' => by
      have hbatch : ∀ γ ∈ Sγ α βlo, ∑ i : Fin 3, γ ^ (i : ℕ) * ![A0 α, A1 α, A2 βlo] i = 0 :=
        fun γ hγ' => by
          have h' := h1 α hα' βlo hβ' γ hγ'
          rw [cubeSum_mergedQL] at h'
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
  exact mergedValidL_of_identities cr ctw idx bE pos hDM cs P x L w0 w1 hα (hβ α₀) hA0 hA1
    fun βlo hβ' => (h2 α₀ hα₀ βlo hβ').2.2

/-- Soundness on trees, on fixed openings `(w̄_0, w̄_1)` and with no norm assumed. Let every node of
`Tα` and of every `Tβ α` have at least two children, every `Sγ α β_lo` at least three elements,
and every node of level `i` of every `Tr α β_lo γ` more than `mergedDeg i` children. If at every
leaf the prover is accepted and its claims are exact for `(w̄_0, w̄_1)`, then `MergedValid`. -/
theorem merged_sound_tree {b : ℕ} (hb : 1 ≤ b) (hD : 1 ≤ D) (hDM : D ≤ M)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) (w0 w1 : Fin m → R)
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    (h : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
      pr.Exact bE pos cs P inst w0 w1 ρ) :
    MergedValid cr idx bE pos b cs P x inst w0 w1 :=
  (mergedValid_iff_lin cr idx bE pos b cs P x inst w0 w1).mpr
    (merged_sound_treeL cr ctw idx bE pos hb hD hDM cs P x inst.toLin pr w0 w1 hα hβ hγ hr h)

/-- `NC(w̄_1) = 0` on the cube exactly when `‖w̄_1‖ ≤ b − 1`, for a norm that is the largest centred
coefficient. -/
theorem freshNC_iff {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (w : Fin m → R) :
    (∀ y, freshNC cr idx pos (ℓ₁ := ℓ₁) b w y = 0) ↔ N.vecNorm w ≤ b - 1 := by
  constructor
  · intro h
    refine N.vecNorm_le_iff.mpr fun i => (hN _ _).mpr fun t => ?_
    have hy := h (Fin.append (idx.symm ⟨t, t.isLt.trans_le hDM⟩) (pos.symm i))
    obtain ⟨a, ha, hx⟩ := prod_eq_zero_iff.mp hy
    have hc : (cr.rep (w i)).coeff t = a := by
      simpa [freshCf, cfVec, Fin.append_left, Fin.append_right, sub_eq_zero] using hx
    rw [hc]
    refine (cabs_intCast_le a).trans ?_
    rw [mem_Ioo] at ha
    omega
  · intro hn y
    have hc : cabs (freshCf cr idx pos w y) ≤ b - 1 := by
      rw [freshCf, cfVec]
      by_cases ht : ((idx fun t => y (Fin.castAdd ℓ₁ t) : Fin M) : ℕ) < D
      · exact (hN _ _).mp (N.vecNorm_le_iff.mp hn (pos fun s => y (Fin.natAdd ℓ₀ s))) ⟨_, ht⟩
      · rw [Polynomial.coeff_eq_zero_of_natDegree_lt
          ((cr.natDegree_lt _).trans_le (Nat.le_of_not_lt ht)), cabs_zero]
        exact Nat.zero_le _
    refine prod_eq_zero (i := (freshCf cr idx pos w y).valMinAbs) ?_ ?_
    · rw [cabs] at hc
      rw [mem_Ioo]
      omega
    · rw [ZMod.coe_valMinAbs, sub_self]

/-- `MergedValid` with the fresh opening's range check as a norm bound, for a norm that is the
largest centred coefficient. -/
theorem mergedValid_iff_norm {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool))
    (x : (Fin ℓ₁ → Bool) → ZMod q) (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (w0 w1 : Fin m → R) :
    MergedValid cr idx bE pos b cs P x inst w0 w1 ↔ N.vecNorm w1 ≤ b - 1 ∧
      cs.Sat (pubSubst P x (decodeCoeff cr pos w1)) ∧
      ∑ i : Fin ((s + 1) * ν),
        pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y w0 = inst.e := by
  rw [MergedValid, freshNC_iff cr idx pos hN hb hDM]

/-- Completeness from the relations: for a fresh witness in `CCSFreshRelCoeff` with bound `b − 1`
and an accumulator witness in `PointAccRel` for the rows of `priv P`, the honest prover is
accepted on every path, with exact claims. -/
theorem merged_complete_of_rel {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hD : 1 ≤ D) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    {γacc : ℕ} (hfresh : CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1)
    (hacc : PointAccRel bE pos N A (cs.priv P) γacc inst w0) (ρ : MergedPath E ℓ₀ (ℓ₀ + ℓ₁)) :
    (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Accepts cr ctw idx bE b cs P x inst ρ ∧
      (mergedHonest cr ctw idx bE pos b cs P x inst w0 w1).Exact bE pos cs P inst w0 w1 ρ :=
  merged_complete cr ctw idx bE pos hb hD hDM cs P x inst
    ((mergedValid_iff_norm cr idx bE pos hN hb hDM cs P x inst w0 w1).mpr
      ⟨hfresh.2.1, hfresh.2.2, hacc.2.2⟩) ρ

/-- `merged_sound_treeL` with the fresh opening in `CCSFreshRelCoeff`: for a norm that is the
largest centred coefficient, an opening `w̄_1` of `cm_1` that passes the tree is a fresh witness
with bound `b − 1`, and `∑_i ω_i X_i(u, w̄_0) = c_0`. -/
theorem merged_sound_tree_freshL {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hD : 1 ≤ D) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (L : AccLin R E ℓ₁ ((s + 1) * ν))
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    (hA : A *ᵥ w1 = cm1) {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    (h : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.AcceptsL cr ctw idx bE b cs P x L ρ ∧
      pr.ExactL bE pos cs P L w0 w1 ρ) :
    CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 ∧
      ∑ i : Fin ((s + 1) * ν), L.ω i * pointVal bE pos (cs.priv P) L.r i L.u w0 = L.c0 := by
  obtain ⟨hNC, hsat, heq⟩ := merged_sound_treeL cr ctw idx bE pos hb hD hDM cs P x L pr w0 w1 hα
    hβ hγ hr h
  exact ⟨⟨hA, (freshNC_iff cr idx pos hN hb hDM w1).mp hNC, hsat⟩, heq⟩

/-- `merged_sound_tree` with the fresh opening in `CCSFreshRelCoeff`: for a norm that is the
largest centred coefficient, an opening `w̄_1` of `cm_1` that passes the tree is a fresh witness
with bound `b − 1`, and `w̄_0` satisfies the accumulator's equation at `r`. -/
theorem merged_sound_tree_fresh {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hD : 1 ≤ D) (hDM : D ≤ M) (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s)
    (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : PointAccInst R E κ ℓ₁ ((s + 1) * ν) t)
    (pr : MergedProver R E ℓ₀ (ℓ₀ + ℓ₁) ((s + 1) * ν)) {cm1 : Fin κ → R} {w0 w1 : Fin m → R}
    (hA : A *ᵥ w1 = cm1) {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hγ : ∀ α βlo, 3 ≤ (Sγ α βlo).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo γ i pre, mergedDeg ℓ₀ ℓ₁ b cs.degree i < (Tr α βlo γ i pre).card)
    (h : ∀ ρ ∈ mergedTree Tα Tβ Sγ Tr, pr.Accepts cr ctw idx bE b cs P x inst ρ ∧
      pr.Exact bE pos cs P inst w0 w1 ρ) :
    CCSFreshRelCoeff cr pos N A cs P x (b - 1) cm1 w1 ∧
      ∑ i : Fin ((s + 1) * ν),
        pow inst.β i * pointRow bE pos (cs.priv P) inst.r i inst.u inst.Y w0 = inst.e := by
  obtain ⟨hfr, heq⟩ := merged_sound_tree_freshL cr ctw idx bE pos hN hb hD hDM A cs P x inst.toLin
    pr hA hα hβ hγ hr h
  exact ⟨hfr, (pointAccEq_iff_lin bE pos (cs.priv P) inst w0).mpr heq⟩

end Sound

end ProtogaLattice.Protocols
