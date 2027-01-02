import ProtogaLattice.Spec.Folding.Lane.Refresh
import ProtogaLattice.Spec.Folding.Lane.Step

/-!
# The refresh step on the lane cube: range-checked children, then one fold of `K + 1` inputs

Decision records: `paper/decisions/DR-020-refresh.md`, sections 3 and 5, on DR-030's lane cube
with DR-027's stacked claims, at a radix `d`. A refresh step reads an accumulator instance
`(cm, r, G, Ŷ, β, e, u)` and a fresh commitment `cm_f` with public values `x`. Its prover first
sends the children's commitments `cm_j`, `j < K`, and the verifier checks `∑_j d^j cm_j = cm`. Its
challenges are the front end's path `π = (α, β_lo, θ, γ, r', λ⃗)` (`Spec.Folding.Lane.Refresh`),
then `σ`, `δ`, `α_f` and the vector `c ∈ C^{K+1}`; a tuple is `((π, σ), δ, α_f, c)`
(`LaneRefreshTuple`).

* The fold is DR-001's at `d = 1` with `K + 1` fresh inputs, the fresh instance first and then the
  children, onto the zero accumulator `(0, 0, σ⃗, 0)` (`starFoldInput`). Each input's slack is a
  public coordinate beside its claims, `x_i = (u_i, Ŷ_i)`: `1` for the fresh instance, `u` for
  child `0` and `0` for the rest (`refreshSlacks`). For rows `f_i` in `(Ŷ, w)`, `slackRowPoly f` is
  `f_i^h(u, Ŷ, w)` as a polynomial in `(x, w)`, homogeneous of degree `1`, so DR-001's own slack
  never enters it (`eval_homogenize_slackRowPoly`) and it is linear
  (`eval_add_smul_of_isHomogeneous_one`, `eval_sum_smul_of_isHomogeneous_one`). `slackAcc` reads
  DR-001's accumulator with the slack from `x` (`hAccRel_slackRowPoly_iff`, `starFold_out`).
* `starFold_complete`: on rows that vanish at every input's opening, the honest fold is accepted at
  every `c ∈ C^{K+1}` with output bound `(K + 1) T B`, its output witness is `∑_i c_i w_i`, and
  every row of its output vanishes.
* The fold's challenges `c_0, …, c_K` are one round, a vector of `C^{K+1}`. Its tree is a star
  (`StarLeaf`): a base `c` and, for each `i`, the vector `c[i ↦ c'_i]` that differs from it in
  coordinate `i` only; this is coordinate-wise special soundness ([FMN23], ePrint 2023/846).
* `LaneRefreshStepAccepts`: the children's commitments recombine to `cm`, the front end accepts
  `π`, and DR-001's verifier accepts the fold at `(δ, α_f, c)` with output bound `γ` on the rows
  `slackRowPoly (laneStackRowPoly r' G')`, where `G' = laneMult` of `π`. The output accumulator is
  `laneRefreshStepOut`, at `r'` with `G'`, in `LaneAccRel` (`laneRefreshStepAccepts_out`).
* `laneRefresh_step_complete`: from children `w_j` of norm at most `b − 1` whose parent
  `∑_j d^j w_j` is in `LaneAccRel`, and a fresh witness in `CCSFreshRelLane` with bound `b − 1`,
  the honest prover (`laneRefreshStepHonest`) is accepted at every tuple with `c ∈ C^{K+1}`, with
  output bound `(K + 1) T (b − 1)`; the output witness is `∑_i c_i w_i`, the output accumulator is
  in `LaneAccRel` at `r'` with that bound, every stacked row of it vanishes, and its `e*` is `0`.
  Such children exist for a basis norm when `0 < d ≤ 2b − 1` and the parent has norm at most
  `(b − 1) ∑_{j < K} d^j` (`Math.exists_vec_balancedDigits_basis`); at `d = 3` and `b = 2` that
  bound is `(3^K − 1)/2`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Linear

variable {R : Type*} [CommRing R] {τ : Type*} {g : MvPolynomial τ R}

/-- A polynomial that is homogeneous of degree `1` is linear: `g(a + c b) = g(a) + c g(b)`. -/
theorem eval_add_smul_of_isHomogeneous_one (hg : g.IsHomogeneous 1) (a b : τ → R) (c : R) :
    eval (a + c • b) g = eval a g + c * eval b g := by
  have hmem : g ∈ Submodule.span R (Set.range (X : τ → MvPolynomial τ R)) := by
    rw [← homogeneousSubmodule_one_eq_span_X]
    exact hg
  clear hg
  induction hmem using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨v, rfl⟩ := hx
    simp only [eval_X, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  | zero => simp only [map_zero, mul_zero, add_zero]
  | add x y _ _ hx hy =>
    rw [map_add, map_add, map_add, hx, hy]
    ring
  | smul r x _ hx =>
    rw [smul_eval, smul_eval, smul_eval, hx]
    ring

/-- A polynomial that is homogeneous of degree `1` is linear: `g(∑_i c_i a_i) = ∑_i c_i g(a_i)`. -/
theorem eval_sum_smul_of_isHomogeneous_one {ι : Type*} (hg : g.IsHomogeneous 1) (S : Finset ι)
    (c : ι → R) (a : ι → τ → R) :
    eval (∑ i ∈ S, c i • a i) g = ∑ i ∈ S, c i * eval (a i) g := by
  have hmem : g ∈ Submodule.span R (Set.range (X : τ → MvPolynomial τ R)) := by
    rw [← homogeneousSubmodule_one_eq_span_X]
    exact hg
  clear hg
  induction hmem using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨v, rfl⟩ := hx
    simp only [eval_X, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  | zero => simp only [map_zero, mul_zero, sum_const_zero]
  | add x y _ _ hx hy =>
    rw [map_add, hx, hy, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [map_add, mul_add]
  | smul r x _ hx =>
    rw [smul_eval, hx, mul_sum]
    exact sum_congr rfl fun i _ => by rw [smul_eval]; ring

end Linear

section Rows

variable {R : Type*} [CommRing R] {m : ℕ}

/-- The fold's variables: the homogenizing slack `none` is coordinate `0` of `x`, and claim
`i` is coordinate `i + 1`. -/
def slackVar {n : ℕ} : Option (Fin n ⊕ Fin m) → Fin (n + 1) ⊕ Fin m :=
  Option.elim' (Sum.inl 0) (Sum.elim (fun i => Sum.inl i.succ) Sum.inr)
/-- Rows `f_i` in `(Y, w)` with the slack as a public coordinate: `f_i^h(u, Y, w)` as a polynomial
in `(x, w)` with `x = (u, Y)`, homogeneous of degree `1`. -/
noncomputable def slackRowPoly {p n : ℕ} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R)
    (i : Fin n) : MvPolynomial (Fin (p + 1) ⊕ Fin m) R :=
  rename slackVar (homogenize 1 (f i))

theorem eval_slackRowPoly {p n : ℕ} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R) (i : Fin n)
    (x : Fin (p + 1) → R) (w : Fin m → R) :
    eval (Sum.elim x w) (slackRowPoly f i) =
      eval (Option.elim' (x 0) (Sum.elim (Fin.tail x) w)) (homogenize 1 (f i)) := by
  have e : (Sum.elim x w ∘ slackVar : Option (Fin p ⊕ Fin m) → R) =
      Option.elim' (x 0) (Sum.elim (Fin.tail x) w) := by
    funext o
    rcases o with _ | v | v <;> rfl
  rw [slackRowPoly, eval_rename, e]

theorem totalDegree_slackRowPoly_le {p n : ℕ} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R)
    (i : Fin n) : (slackRowPoly f i).totalDegree ≤ 1 :=
  (totalDegree_rename_le _ _).trans (totalDegree_homogenize_le 1 _)

/-- The rows do not read DR-001's slack `U`: their homogenization at `(U, x, w)` is
`f_i^h(x_0, (x_1, …), w)`. -/
theorem eval_homogenize_slackRowPoly {p n : ℕ} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R)
    (i : Fin n) (U : R) (x : Fin (p + 1) → R) (w : Fin m → R) :
    eval (Option.elim' U (Sum.elim x w)) (homogenize 1 (slackRowPoly f i)) =
      eval (Option.elim' (x 0) (Sum.elim (Fin.tail x) w)) (homogenize 1 (f i)) := by
  have hh : (slackRowPoly f i).IsHomogeneous 1 :=
    (isHomogeneous_homogenize 1 (f i)).rename_isHomogeneous
  rw [homogenize_of_isHomogeneous hh le_rfl, Nat.sub_self, pow_zero, one_mul, eval_rename]
  exact eval_slackRowPoly f i x w
/-- DR-001's accumulator `o` over `x = (u, Y)` read with the slack from `x`: `(cm, Y, β, e, u)`.
DR-001's own slack is dropped, since the rows do not read it. -/
def slackAcc {κ p t : ℕ} (o : HAccInst R κ (p + 1) t) : HAccInst R κ p t :=
  ⟨⟨o.cm, Fin.tail o.x, o.β, o.e⟩, o.x 0⟩

/-- For the rows `slackRowPoly f` and slack `1`, DR-001's homogenized relation at `o` is its
relation for `f` at `slackAcc o`. -/
theorem hAccRel_slackRowPoly_iff {κ p n t : ℕ} (N : NormModel R)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R) (γ : ℕ)
    (o : HAccInst R κ (p + 1) t) (w : Fin m → R) :
    HAccRel N A (slackRowPoly f) 1 γ 1 o ⟨w, 1⟩ ↔
      HAccRel N A f 1 γ 1 (slackAcc o) ⟨w, 1⟩ := by
  simp only [HAccRel, HAccEq, eval_homogenize_slackRowPoly, slackAcc]

/-- An accepted fold's output, read with the slack from `x*`, is in DR-001's relation for `f`
with the output witness. -/
theorem starFold_out {κ p n t k : ℕ} {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R} {γ : ℕ} {inp : HFoldInput R κ (p + 1) t k}
    {P : HFoldProver R m t k} {δ α : R} {c : Fin k → R}
    (h : HFoldAccepts N A (slackRowPoly f) 1 γ inp P δ α c) :
    HAccRel N A f 1 γ 1 (slackAcc (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c))
      ⟨(P.out δ α c).w, 1⟩ := by
  obtain ⟨-, hs, hrel⟩ := h
  refine (hAccRel_slackRowPoly_iff N A f γ _ _).mp ?_
  have he : (⟨(P.out δ α c).w, 1⟩ : RelWit R m) = P.out δ α c := by
    rw [← hs]
  rw [he]
  exact hrel
end Rows

section Defs

/-- The leaves of a star of `R^k`: the base `cb`, and `cb[i ↦ ca_i]` for each `i`. The fold's
challenges are one round, a vector of `C^{K+1}`, and its tree is such a star. -/
def StarLeaf {R : Type*} {k : ℕ} (cb ca c : Fin k → R) : Prop :=
  c = cb ∨ ∃ i, c = Function.update cb i (ca i)
/-- The slacks of the fold's inputs: `1` for the fresh instance, then the children's. -/
def refreshSlacks {R : Type*} [CommRing R] {K : ℕ} (u : R) : Fin (K + 1) → R :=
  Fin.cons 1 (childSlack u)

/-- A tuple of the refresh step: the front end's path with `σ`, then `δ`, `α_f` and the vector
`c ∈ C^{K+1}`. -/
abbrev LaneRefreshTuple (R E : Type*) (ℓ₀ ℓ ℓ₂ K : ℕ) : Type _ :=
  (RefreshPath E ℓ₀ ℓ ℓ₂ × R) × R × R × (Fin (K + 1) → R)

/-- A node of the refresh step's tree, `((π, σ), δ, α_f)`: `π ∈ Γ`, `σ ∈ Sσ π`, `δ ∈ Sδ (π, σ)` and
`α_f ∈ Sα (π, σ) δ`. -/
def LaneRefreshNode {R E : Type*} {ℓ₀ ℓ ℓ₂ : ℕ} (Γ : Set (RefreshPath E ℓ₀ ℓ ℓ₂))
    (Sσ : RefreshPath E ℓ₀ ℓ ℓ₂ → Finset R) (Sδ : RefreshPath E ℓ₀ ℓ ℓ₂ × R → Finset R)
    (Sα : RefreshPath E ℓ₀ ℓ ℓ₂ × R → R → Finset R)
    (z : (RefreshPath E ℓ₀ ℓ ℓ₂ × R) × R × R) : Prop :=
  z.1.1 ∈ Γ ∧ z.1.2 ∈ Sσ z.1.1 ∧ z.2.1 ∈ Sδ z.1 ∧ z.2.2 ∈ Sα z.1 z.2.1

/-- The leaves of the refresh step's tree: a node `z` and a leaf of its star `(cb z, ca z)`. -/
def LaneRefreshLeaf {R E : Type*} {ℓ₀ ℓ ℓ₂ K : ℕ} (Γ : Set (RefreshPath E ℓ₀ ℓ ℓ₂))
    (Sσ : RefreshPath E ℓ₀ ℓ ℓ₂ → Finset R) (Sδ : RefreshPath E ℓ₀ ℓ ℓ₂ × R → Finset R)
    (Sα : RefreshPath E ℓ₀ ℓ ℓ₂ × R → R → Finset R)
    (cb ca : (RefreshPath E ℓ₀ ℓ ℓ₂ × R) × R × R → Fin (K + 1) → R)
    (y : LaneRefreshTuple R E ℓ₀ ℓ ℓ₂ K) : Prop :=
  LaneRefreshNode Γ Sσ Sδ Sα (y.1, y.2.1, y.2.2.1) ∧
    StarLeaf (cb (y.1, y.2.1, y.2.2.1)) (ca (y.1, y.2.1, y.2.2.1)) y.2.2.2

/-- A deterministic prover for the refresh step that has fixed its input: the children's
commitments `cm_j` it sends first, its front end, and DR-001's fold prover on the path `(π, σ)`. -/
structure LaneRefreshStepProver (R E : Type*) [CommRing R] [CommRing E]
    (ℓ₀ ℓ ℓ₂ J ν m t κ K : ℕ) where
  cms : Fin K → Fin κ → R
  fe : RefreshProver R E ℓ₀ ℓ ℓ₂ J ν K
  fold : RefreshPath E ℓ₀ ℓ ℓ₂ × R → HFoldProver R m t (K + 1)

end Defs

section Fold

variable {R : Type*} [CommRing R] {κ : ℕ}

/-- The refresh fold's input: the zero accumulator `(0, 0, σ⃗, 0)` with slack `0`, and `K + 1`
fresh inputs, the fresh instance `(cm_f, (1, Y_f))` first and then child `j`'s
`(cm_j, (u_j, Y_j))` at its slack `u_j = childSlack u j`. -/
def starFoldInput {n : ℕ} (t K : ℕ) (cmf : Fin κ → R) (cms : Fin K → Fin κ → R) (u : R)
    (Yf : Fin n → R) (Y : Fin K → Fin n → R) (σ : R) : HFoldInput R κ (n + 1) t (K + 1) :=
  ⟨⟨⟨0, 0, sigmaVec t σ, 0⟩, 0⟩, fun i =>
    ⟨(Fin.cons cmf cms : Fin (K + 1) → Fin κ → R) i,
      Fin.cons (refreshSlacks u i) ((Fin.cons Yf Y : Fin (K + 1) → Fin n → R) i)⟩⟩

theorem starFoldInput_β {n : ℕ} (t K : ℕ) (cmf : Fin κ → R) (cms : Fin K → Fin κ → R) (u : R)
    (Yf : Fin n → R) (Y : Fin K → Fin n → R) (σ : R) :
    (starFoldInput t K cmf cms u Yf Y σ).acc.β = sigmaVec t σ :=
  rfl

/-- Input `i`'s slack, coordinate `0` of its `x`. -/
theorem starFoldInput_slack {n : ℕ} (t K : ℕ) (cmf : Fin κ → R) (cms : Fin K → Fin κ → R)
    (u : R) (Yf : Fin n → R) (Y : Fin K → Fin n → R) (σ : R) (i : Fin (K + 1)) :
    ((starFoldInput t K cmf cms u Yf Y σ).fresh i).x 0 = refreshSlacks u i :=
  rfl

/-- Input `i`'s claims, the rest of its `x`. -/
theorem starFoldInput_claims {n : ℕ} (t K : ℕ) (cmf : Fin κ → R) (cms : Fin K → Fin κ → R)
    (u : R) (Yf : Fin n → R) (Y : Fin K → Fin n → R) (σ : R) (i : Fin (K + 1)) :
    Fin.tail ((starFoldInput t K cmf cms u Yf Y σ).fresh i).x =
      (Fin.cons Yf Y : Fin (K + 1) → Fin n → R) i :=
  rfl

/-- Completeness of the refresh fold on any rows `f_i`. Let every input's rows vanish at its
opening, `f_l^h(u_i, Y_i, w_i) = 0` at the slacks `refreshSlacks u`, with `A w_i = cm_i` and
`‖w_i‖ ≤ B`. For every `σ`, `δ` and `α`, the honest fold of the inputs onto the zero accumulator is
accepted at every `c ∈ C^{K+1}` with output bound `(K + 1) T B`; its output witness is
`∑_i c_i w_i`; and every row of its output, read with the slack from `x*`, vanishes. -/
theorem starFold_complete {m p n t K : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (u : R) (Yf : Fin p → R) (Y : Fin K → Fin p → R)
    {ws : Fin (K + 1) → Fin m → R} {B : ℕ}
    (hA : ∀ i, A *ᵥ ws i = (Fin.cons cmf cms : Fin (K + 1) → Fin κ → R) i)
    (hn : ∀ i, N.vecNorm (ws i) ≤ B)
    (hex : ∀ i l, eval (Option.elim' (refreshSlacks u i)
      (Sum.elim ((Fin.cons Yf Y : Fin (K + 1) → Fin p → R) i) (ws i))) (homogenize 1 (f l)) = 0)
    (σ δ α : R) (c : Fin (K + 1) → R) (hc : ∀ i, c i ∈ Ch.C) :
    HFoldAccepts N A (slackRowPoly f) 1 ((K + 1) * Ch.T * B)
        (starFoldInput t K cmf cms u Yf Y σ)
        (hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ) (Fin.cons 0 ws))
        δ α c ∧
      ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
        (Fin.cons 0 ws)).out δ α c).w = ∑ i, c i • ws i ∧
      ∀ l, eval (Option.elim'
        (slackAcc (hfoldVerifier (starFoldInput t K cmf cms u Yf Y σ) δ α
          ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
            (Fin.cons 0 ws)).F δ)
          ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
            (Fin.cons 0 ws)).G δ α) c)).u
        (Sum.elim (slackAcc (hfoldVerifier (starFoldInput t K cmf cms u Yf Y σ) δ α
          ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
            (Fin.cons 0 ws)).F δ)
          ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
            (Fin.cons 0 ws)).G δ α) c)).x
          ((hfoldHonest 1 (slackRowPoly f) (starFoldInput t K cmf cms u Yf Y σ)
            (Fin.cons 0 ws)).out δ α c).w)) (homogenize 1 (f l)) = 0 := by
  set inp := starFoldInput t K cmf cms u Yf Y σ
  set ws' : Fin (K + 1 + 1) → Fin m → R := Fin.cons 0 ws
  have hacc0 : HAccRel N A (slackRowPoly f) 1 0 1 inp.acc ⟨ws' 0, 1⟩ := by
    refine ⟨N.opNorm_one_le, Matrix.mulVec_zero A, ?_, ?_⟩
    · show N.vecNorm ((1 : R) • (0 : Fin m → R)) ≤ 0
      rw [smul_zero]
      exact N.vecNorm_le_iff.mpr fun _ => by simp [N.norm_zero]
    · have h0 : (Option.elim' 0 (Sum.elim 0 0) : Option (Fin (p + 1) ⊕ Fin m) → R) =
          Option.elim' 0 0 := funext fun o => by rcases o with _ | v | v <;> rfl
      show ∑ l : Fin n, pow (sigmaVec t σ) l *
        eval (Option.elim' 0 (Sum.elim 0 0)) (homogenize 1 (slackRowPoly f l)) = 0
      simp only [h0, eval_homogenize_zero_zero le_rfl, mul_zero, sum_const_zero]
  have hfr : ∀ i, FoldRel N A (slackRowPoly f) B 1 (inp.fresh i) ⟨ws' i.succ, 1⟩ := fun i =>
    ⟨N.opNorm_one_le, hA i, by rw [one_smul]; exact hn i, fun l => by
      rw [eval_slackRowPoly]
      exact hex i l⟩
  obtain ⟨hchk, hout⟩ := hfold_complete Ch (totalDegree_slackRowPoly_le f) hacc0 hfr δ α
  have hw : ((hfoldHonest 1 (slackRowPoly f) inp ws').out δ α c).w = ∑ i, c i • ws i := by
    show ws' 0 + ∑ i, c i • ws' i.succ = _
    simp only [ws', Fin.cons_zero, Fin.cons_succ, zero_add]
  refine ⟨⟨hchk, rfl, by simpa only [zero_add] using hout c hc⟩, hw, fun l => ?_⟩
  have hpt : (Option.elim' (slackAcc (hfoldVerifier inp δ α
      ((hfoldHonest 1 (slackRowPoly f) inp ws').F δ)
      ((hfoldHonest 1 (slackRowPoly f) inp ws').G δ α) c)).u
      (Sum.elim (slackAcc (hfoldVerifier inp δ α
        ((hfoldHonest 1 (slackRowPoly f) inp ws').F δ)
        ((hfoldHonest 1 (slackRowPoly f) inp ws').G δ α) c)).x
        ((hfoldHonest 1 (slackRowPoly f) inp ws').out δ α c).w) :
        Option (Fin p ⊕ Fin m) → R) =
      ∑ i, c i • Option.elim' (refreshSlacks u i)
        (Sum.elim ((Fin.cons Yf Y : Fin (K + 1) → Fin p → R) i) (ws i)) := by
    rw [hw]
    funext o
    rcases o with _ | v | v <;>
      simp [slackAcc, hfoldVerifier, inp, starFoldInput, Fin.tail, Finset.sum_apply]
  rw [hpt, eval_sum_smul_of_isHomogeneous_one (isHomogeneous_homogenize 1 (f l))]
  exact sum_eq_zero fun i _ => by rw [hex i l, mul_zero]

end Fold

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime] (d : ℕ)

section Accept

/-- The fold's input on the path `(π, σ)`, with the children's commitments `cms` and the front
end's claims on `π`. -/
def laneRefreshFoldInput (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (cms : Fin K → Fin κ → R) (fe : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K)
    (τ : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) : HFoldInput R κ (ν + 1) t (K + 1) :=
  starFoldInput t K cmf cms inst.u (fe.Yf τ.1) (fe.Yc τ.1) τ.2

/-- The refresh step accepts at the tuple `y = ((π, σ), δ, α_f, c)` with output bound `γ`: the
children's commitments recombine to the accumulator's, `∑_j d^j cm_j = cm`; the front end accepts
`π`, which range-checks the fresh input and every child and recombines the children's claims; and
DR-001's verifier accepts the fold at degree `1` of the `K + 1` inputs onto the zero accumulator,
on the `ν` stacked rows at `r'` with the multipliers `laneMult` of `π`. -/
def LaneRefreshStepAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (b γ : ℕ)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cmf : Fin κ → R) (pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : Prop :=
  recomb d pr.cms = inst.cm ∧ pr.fe.LaneAccepts cr ctw idx bE rt bits d b cs P x inst y.1.1 ∧
    HFoldAccepts N A (slackRowPoly (laneStackRowPoly bE rt pos lay (cs.priv P) y.1.1.1.2.2.2.2
        (laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2.2 y.1.1.2))) 1 γ
      (laneRefreshFoldInput inst cmf pr.cms pr.fe y.1) (pr.fold y.1) y.2.1 y.2.2.1 y.2.2.2

/-- The output witness at `y`. -/
def laneRefreshStepWit (pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : Fin m → R :=
  ((pr.fold y.1).out y.2.1 y.2.2.1 y.2.2.2).w

/-- The output accumulator at `y`: `(∑_i c_i cm_i, r', G', ∑_i c_i Ŷ_i, σ⃗ + α_f δ⃗,
∑_i F_i α_f^i + G(c), ∑_i c_i u_i)`, with the multipliers `G' = laneMult` of `π`. -/
noncomputable def laneRefreshStepOut (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cmf : Fin κ → R) (pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t :=
  stackInst (slackAcc (hfoldVerifier (laneRefreshFoldInput inst cmf pr.cms pr.fe y.1) y.2.1
      y.2.2.1 ((pr.fold y.1).F y.2.1) ((pr.fold y.1).G y.2.1 y.2.2.1) y.2.2.2))
    y.1.1.1.2.2.2.2
    (laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2.2 y.1.1.2)

variable {cr ctw idx bE rt pos lay bits d}

/-- The output accumulator of an accepted tuple is in `LaneAccRel` with bound `γ`, with the output
witness. -/
theorem laneRefreshStepAccepts_out {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {b γ : ℕ}
    {cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s} {P : Finset (Fin ℓz → Bool)}
    {x : (Fin ℓz → Bool) → ZMod q} {inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t}
    {cmf : Fin κ → R} {pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K}
    {y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K}
    (h : LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b γ cs P x inst cmf pr y) :
    LaneAccRel bE rt pos lay N A (cs.priv P) γ
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf pr y) (laneRefreshStepWit pr y) :=
  (laneAccRel_stackInst_iff bE rt pos lay N A (cs.priv P) γ _ _ _ _).mpr (starFold_out h.2.2)

end Accept

section Complete

/-- The honest refresh step prover from the children `w_j` and the fresh witness `w_f`: the
children's commitments, the front end's honest prover, and DR-001's honest fold of the `K + 1`
inputs onto the zero accumulator, whose witness is `0`. -/
noncomputable def laneRefreshStepHonest (b : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cmf : Fin κ → R) (wf : Fin m → R) (ws : Fin K → Fin m → R) :
    LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K where
  cms j := A *ᵥ ws j
  fe := laneRefreshHonest cr ctw idx bE rt pos lay bits d b cs P x inst wf ws
  fold τ := hfoldHonest 1 (slackRowPoly (laneStackRowPoly bE rt pos lay (cs.priv P) τ.1.1.2.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) τ.1.1.2.1 τ.1.1.2.2.2.2 τ.1.2)))
    (laneRefreshFoldInput inst cmf (fun j => A *ᵥ ws j)
      (laneRefreshHonest cr ctw idx bE rt pos lay bits d b cs P x inst wf ws) τ)
    (Fin.cons 0 (Fin.cons wf ws))

variable {cr ctw idx bE rt pos lay bits d}

/-- Completeness of the refresh step. For a norm that is the largest centred coefficient, `1 ≤ b`
and at least one child, take children `w_j` of norm at most `b − 1` whose parent `∑_j d^j w_j` is
in `LaneAccRel`, and a fresh witness `w_f` of `cm_f` in `CCSFreshRelLane` with bound `b − 1`. The
honest prover is accepted at every tuple with `c ∈ C^{K+1}`, with output bound
`(K + 1) T (b − 1)`; its output witness is `∑_i c_i w_i` for the fresh witness and the children;
the output accumulator, at `r'` with the multipliers `laneMult` of `π`, is in `LaneAccRel` with
that bound; every stacked row of the output vanishes; and its `e*` is `0`. -/
theorem laneRefresh_step_complete {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hK : 0 < K) (Ch : ChallengeSet N) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    {cmf : Fin κ → R} {wf : Fin m → R} {ws : Fin K → Fin m → R} {γ : ℕ}
    (hacc : LaneAccRel bE rt pos lay N A (cs.priv P) γ inst (recomb d ws))
    (hws : ∀ j, N.vecNorm (ws j) ≤ b - 1)
    (hfresh : CCSFreshRelLane cr N A lay cs P x (b - 1) cmf wf)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K) (hy : ∀ i, y.2.2.2 i ∈ Ch.C) :
    LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b ((K + 1) * Ch.T * (b - 1)) cs P
        x inst cmf (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws)
        y ∧
      laneRefreshStepWit
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y =
        ∑ i, y.2.2.2 i • (Fin.cons wf ws : Fin (K + 1) → Fin m → R) i ∧
      LaneAccRel bE rt pos lay N A (cs.priv P) ((K + 1) * Ch.T * (b - 1))
        (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y)
        (laneRefreshStepWit
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y) ∧
      (∀ a, laneStackRow bE rt pos lay (cs.priv P)
        (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y).r
        (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y).G a
        (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y).u
        (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y).Y
        (laneRefreshStepWit
          (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y) =
          0) ∧
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
        (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws) y).e =
        0 := by
  set pr := laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf ws
  have hv : LaneRefreshValid cr idx bE rt pos lay d b cs P x (inst.toLin bE rt) wf ws :=
    laneRefreshValid_of_rel cr idx bE rt pos lay d hN hb hDM A cs P x inst hfresh hws hacc
  obtain ⟨hfe, hex⟩ := laneRefresh_complete cr ctw idx bE rt pos lay bits d hK hb hDM cs P x inst
    hv y.1.1
  obtain ⟨hfold, hwit, hrow⟩ := starFold_complete (t := t) (A := A) Ch
    (laneStackRowPoly bE rt pos lay (cs.priv P) y.1.1.1.2.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) y.1.1.1.2.1 y.1.1.1.2.2.2.2 y.1.1.2))
    cmf pr.cms inst.u (pr.fe.Yf y.1.1) (pr.fe.Yc y.1.1) (ws := Fin.cons wf ws)
    (fun i => by
      refine Fin.cases ?_ (fun j => ?_) i
      · exact hfresh.1
      · rfl)
    (fun i => by
      refine Fin.cases ?_ (fun j => ?_) i
      · exact hfresh.2.1
      · exact hws j)
    (fun i a => by
      rw [eval_homogenize_laneStackRowPoly]
      refine Fin.cases ?_ (fun j => ?_) i
      · exact (hex a).1
      · exact (hex a).2 j)
    y.1.2 y.2.1 y.2.2.1 y.2.2.2 hy
  have hcms : recomb d pr.cms = inst.cm := by
    show recomb d (fun j => A *ᵥ ws j) = inst.cm
    rw [← mulVec_recomb, hacc.1]
  have hA : LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b
      ((K + 1) * Ch.T * (b - 1)) cs P x inst cmf pr y := ⟨hcms, hfe, hfold⟩
  have hrel := laneRefreshStepAccepts_out hA
  have hrow0 : ∀ a, laneStackRow bE rt pos lay (cs.priv P)
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf pr y).r
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf pr y).G a
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf pr y).u
      (laneRefreshStepOut cr ctw idx bE rt bits inst cmf pr y).Y (laneRefreshStepWit pr y) =
        0 := fun a => by
    rw [← eval_homogenize_laneStackRowPoly]
    exact hrow a
  refine ⟨hA, hwit, hrel, hrow0, ?_⟩
  have he := hrel.2.2
  simp only [hrow0, mul_zero, sum_const_zero] at he
  exact he.symm

end Complete

end ProtogaLattice.Protocols
