import ProtogaLattice.Spec.Folding.Lane.RefreshStep
import ProtogaLattice.Proofs.Folding.Lane.RefreshTree
import ProtogaLattice.Proofs.Folding.SlackFold.Count
import ProtogaLattice.Proofs.Folding.SlackFold.Tree

/-!
# The refresh step on the lane cube: extraction from a star

Decision records: `paper/decisions/DR-020-refresh.md`, section 5, on DR-030's lane cube. The
step is `Spec.Folding.Lane.RefreshStep`.

* `starFold_identity`: at one node `(δ, α_f)`, two leaves `c`, `c[i ↦ c'_i]` of a star whose
  outputs differ by `(c_i − c'_i) w̄_i` make input `i`'s rows at `w̄_i`, batched by `σ⃗ + α_f δ⃗`,
  vanish. The rows are linear, so the accumulator's part and `F` cancel in the difference.
  `starFold_tree`: over `n` values of `δ` and `t + 1` of `α_f` at one path, nodes that extract the
  same openings make every input's rows vanish at them (`eq_zero_of_pow_seed_tree`). DR-001's
  `hfold_sound_tree` does not apply: it asks for the output equation on a whole grid `S^{K+1}` and
  for an opening of the accumulator, and a star has `K + 2` leaves and rewinds no accumulator.
* `starExtract`: the openings a node extracts from its star,
  `w̄_i = (c_i − c'_i)⁻¹(w*(c) − w*(c[i ↦ c'_i]))`. `starCollision`: the break between two nodes'
  openings of input `i`, `z_i z'_i (w̄_i − w̄'_i)`, a combination of four accepted outputs
  (`starCollision_eq`). Each of the two differences has norm at most `2γ` and each `z` has operator
  norm at most `2T`, so the break is `0` or a solution of `MSIS_{8Tγ}` (`starCollision_spec`): each
  input is rewound on its own `c_i`, and no opening is rebuilt from the others.
* `laneRefresh_step_tree_extract`: special soundness on trees. Take a tree of the front end
  (`refreshTree`), below each of its paths one or more values of `σ`, below each `ν` of `δ` for
  the `ν ≤ 2^t` stacked rows, below each `t + 1` of `α_f`, and at each node a star in `C^{K+1}`. If
  the step accepts at every leaf with output bound `γ`, the break of every input between any
  node's openings and the base node's is `0` or a solution of `MSIS_{8Tγ}`; if every break is `0`,
  the fresh opening is in `CCSFreshRelLane` with bound `b − 1`, and the parent `∑_j d^j w̄_j`,
  which opens `cm`, is in `LaneAccRel` at the input's carried point and multipliers with bound
  `(b − 1) ∑_{j < K} d^j`, whatever `γ` is (`LaneRefreshBindValid`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

section Star

variable {R : Type*} [CommRing R] {κ m t : ℕ}

/-- The fold at degree `1` on any rows `f_i`, at one node `(δ, α)` and two leaves `c`,
`c[i ↦ c'_i]` of a star. If `G` passes the checks, both output equations hold, and the outputs
differ by `(c_i − c'_i) o_i` with `c_i − c'_i` a unit, then input `i`'s rows at `o_i`,
`f_l^h(x_{i,0}, (x_{i,1}, …), o_i)`, batched by `β + α δ⃗`, vanish. The rows are linear, so the
accumulator's part and `F` cancel in the difference. -/
theorem starFold_identity {κ p n t k : ℕ} (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R)
    {inp : HFoldInput R κ (p + 1) t k} {F : Fin t → R} {G : MvPolynomial (Fin k) R}
    (hchk : hfoldChecks 1 G) {δ α : R} {c c' : Fin k → R} {i : Fin k} (hz : IsUnit (c i - c' i))
    {W W' o : Fin m → R}
    (h₁ : HAccEq (slackRowPoly f) 1 (hfoldVerifier inp δ α F G c) W)
    (h₂ : HAccEq (slackRowPoly f) 1
      (hfoldVerifier inp δ α F G (Function.update c i (c' i))) W')
    (hline : W - W' = (c i - c' i) • o) :
    ∑ l : Fin n, pow (fun j => inp.acc.β j + α * δ ^ 2 ^ (j : ℕ)) l *
      eval (Option.elim' ((inp.fresh i).x 0) (Sum.elim (Fin.tail (inp.fresh i).x) o))
        (homogenize 1 (f l)) = 0 := by
  rw [(hfoldChecks_one_iff G).mp hchk] at h₁ h₂
  simp only [HAccEq, eval_homogenize_slackRowPoly, hfoldVerifier, map_zero, add_zero] at h₁ h₂
  set X := inp.acc.x + ∑ j, c j • (inp.fresh j).x
  set X' := inp.acc.x + ∑ j, Function.update c i (c' i) j • (inp.fresh j).x
  have hX : X - X' = (c i - c' i) • (inp.fresh i).x := by
    simp only [X, X']
    rw [add_sub_add_left_eq_sub, sum_smul_sub_sum_update_smul]
  have hpt : (Option.elim' (X 0) (Sum.elim (Fin.tail X) W) : Option (Fin p ⊕ Fin m) → R) =
      Option.elim' (X' 0) (Sum.elim (Fin.tail X') W') + (c i - c' i) •
        Option.elim' ((inp.fresh i).x 0) (Sum.elim (Fin.tail (inp.fresh i).x) o) := by
    funext v
    have h : ∀ j, X j = X' j + (c i - c' i) * (inp.fresh i).x j := fun j => by
      rw [← smul_eq_mul, ← Pi.smul_apply, ← hX, Pi.sub_apply, add_sub_cancel]
    rcases v with _ | v | v
    · exact h 0
    · exact h v.succ
    · show W v = W' v + (c i - c' i) * o v
      rw [← smul_eq_mul, ← Pi.smul_apply, ← hline, Pi.sub_apply, add_sub_cancel]
  have hrow : ∀ l, eval (Option.elim' (X 0) (Sum.elim (Fin.tail X) W)) (homogenize 1 (f l)) -
      eval (Option.elim' (X' 0) (Sum.elim (Fin.tail X') W')) (homogenize 1 (f l)) =
        (c i - c' i) * eval (Option.elim' ((inp.fresh i).x 0)
          (Sum.elim (Fin.tail (inp.fresh i).x) o)) (homogenize 1 (f l)) := fun l => by
    rw [hpt, eval_add_smul_of_isHomogeneous_one (isHomogeneous_homogenize 1 (f l)),
      add_sub_cancel_left]
  have hsum : (c i - c' i) * ∑ l : Fin n, pow (fun j => inp.acc.β j + α * δ ^ 2 ^ (j : ℕ)) l *
      eval (Option.elim' ((inp.fresh i).x 0) (Sum.elim (Fin.tail (inp.fresh i).x) o))
        (homogenize 1 (f l)) = 0 := by
    rw [mul_sum]
    have h := congrArg₂ (· - ·) h₁ h₂
    simp only [sub_self, ← sum_sub_distrib, ← mul_sub, hrow] at h
    rw [← h]
    exact sum_congr rfl fun l _ => by ring
  exact hz.mul_right_eq_zero.mp hsum

/-- The refresh fold's tree at one path, on any rows `f_i`: `σ` plays no part. Let `C` be a
sampling set and `n ≤ 2^t`. Take at least `n` values `δ ∈ Sδ ⊆ C`, under each at least `t + 1`
values `α_f ∈ Sα δ ⊆ C`, and at each node `(δ, α_f)` a star `(cb, ca)` with every `cb_i − ca_i` a
unit. If the fold accepts at every leaf of every star and every node extracts the same openings
`o`, then every input's rows vanish at its opening: `f_l^h(x_{i,0}, (x_{i,1}, …), o_i) = 0`. -/
theorem starFold_tree {C : Finset R}
    (hC : ∀ a ∈ C, ∀ b ∈ C, a ≠ b → a - b ∈ nonZeroDivisors R) {m p n t k : ℕ} (hn : n ≤ 2 ^ t)
    {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ}
    (f : Fin n → MvPolynomial (Fin p ⊕ Fin m) R) {inp : HFoldInput R κ (p + 1) t k}
    {P : HFoldProver R m t k} {Sδ : Finset R} (hSδ : Sδ ⊆ C) (hδ : n ≤ #Sδ)
    {Sα : R → Finset R} (hSα : ∀ δ ∈ Sδ, Sα δ ⊆ C ∧ t < #(Sα δ)) {cb ca : R → R → Fin k → R}
    (hz : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ i, IsUnit (cb δ α i - ca δ α i))
    (hacc : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ c, StarLeaf (cb δ α) (ca δ α) c →
      HFoldAccepts N A (slackRowPoly f) 1 γ inp P δ α c)
    {o : Fin k → Fin m → R}
    (ho : ∀ δ ∈ Sδ, ∀ α ∈ Sα δ, ∀ i,
      rewindOpening (fun c => (P.out δ α c).w) (cb δ α) (ca δ α) i = o i)
    (i : Fin k) (l : Fin n) :
    eval (Option.elim' ((inp.fresh i).x 0) (Sum.elim (Fin.tail (inp.fresh i).x) (o i)))
      (homogenize 1 (f l)) = 0 := by
  refine eq_zero_of_pow_seed_tree hC hn hSδ hδ hSα inp.acc.β (v := fun l =>
    eval (Option.elim' ((inp.fresh i).x 0) (Sum.elim (Fin.tail (inp.fresh i).x) (o i)))
      (homogenize 1 (f l))) (fun δ hδ' α hα => ?_) l
  have h₁ := hacc δ hδ' α hα _ (Or.inl rfl)
  have h₂ := hacc δ hδ' α hα _ (Or.inr ⟨i, rfl⟩)
  have hline : (P.out δ α (cb δ α)).w - (P.out δ α (Function.update (cb δ α) i (ca δ α i))).w =
      (cb δ α i - ca δ α i) • o i := by
    rw [← ho δ hδ' α hα i, smul_rewindOpening (hz δ hδ' α hα i)]
  exact starFold_identity f h₁.1 (hz δ hδ' α hα i) h₁.2.2.2.2.2 h₂.2.2.2.2.2 hline

/-- The openings a node `z = (τ, δ, α_f)` of a fold's tree extracts from its star `(cb, ca)`, for
the fold provers `fold τ` on any paths `τ`: `w̄_i = (cb_i − ca_i)⁻¹(w*(cb) − w*(cb[i ↦ ca_i]))`. -/
noncomputable def starExtract {k : ℕ} {Path : Type*} (fold : Path → HFoldProver R m t k)
    (z : Path × R × R) (cb ca : Fin k → R) : Fin k → Fin m → R :=
  rewindOpening (fun c => ((fold z.1).out z.2.1 z.2.2 c).w) cb ca

/-- The break of input `i` between the openings that the nodes `z₀` and `z` extract from their
stars: `(cb⁰_i − ca⁰_i)(cb_i − ca_i)(w̄⁰_i − w̄_i)`. -/
noncomputable def starCollision {k : ℕ} {Path : Type*} (fold : Path → HFoldProver R m t k)
    (z₀ : Path × R × R) (cb₀ ca₀ : Fin k → R) (z : Path × R × R) (cb ca : Fin k → R)
    (i : Fin k) : Fin m → R :=
  ((cb₀ i - ca₀ i) * (cb i - ca i)) • (starExtract fold z₀ cb₀ ca₀ i - starExtract fold z cb ca i)

/-- The break is a combination of four accepted outputs:
`z_i (w*_{z₀}(cb⁰) − w*_{z₀}(cb⁰[i ↦ ca⁰_i])) − z⁰_i (w*_z(cb) − w*_z(cb[i ↦ ca_i]))`. -/
theorem starCollision_eq {k : ℕ} {Path : Type*} {fold : Path → HFoldProver R m t k}
    {z₀ z : Path × R × R} {cb₀ ca₀ cb ca : Fin k → R} {i : Fin k} (hz₀ : IsUnit (cb₀ i - ca₀ i))
    (hz : IsUnit (cb i - ca i)) :
    starCollision fold z₀ cb₀ ca₀ z cb ca i =
      (cb i - ca i) • (((fold z₀.1).out z₀.2.1 z₀.2.2 cb₀).w -
          ((fold z₀.1).out z₀.2.1 z₀.2.2 (Function.update cb₀ i (ca₀ i))).w) -
        (cb₀ i - ca₀ i) • (((fold z.1).out z.2.1 z.2.2 cb).w -
          ((fold z.1).out z.2.1 z.2.2 (Function.update cb i (ca i))).w) := by
  have e : starCollision fold z₀ cb₀ ca₀ z cb ca i =
      (cb i - ca i) • ((cb₀ i - ca₀ i) • starExtract fold z₀ cb₀ ca₀ i) -
        (cb₀ i - ca₀ i) • ((cb i - ca i) • starExtract fold z cb ca i) := by
    rw [starCollision, smul_sub, smul_smul, smul_smul, mul_comm (cb i - ca i) (cb₀ i - ca₀ i)]
  rw [e, starExtract, starExtract, smul_rewindOpening hz₀, smul_rewindOpening hz]

theorem starCollision_eq_zero_iff {k : ℕ} {Path : Type*} {fold : Path → HFoldProver R m t k}
    {z₀ z : Path × R × R} {cb₀ ca₀ cb ca : Fin k → R} {i : Fin k} (hz₀ : IsUnit (cb₀ i - ca₀ i))
    (hz : IsUnit (cb i - ca i)) :
    starCollision fold z₀ cb₀ ca₀ z cb ca i = 0 ↔
      starExtract fold z₀ cb₀ ca₀ i = starExtract fold z cb ca i := by
  rw [starCollision, (hz₀.mul hz).smul_eq_zero, sub_eq_zero]

/-- The opening of input `i` that a node extracts from a star of accepted outputs, each opening
`cm_0 + ∑_i c_i cm_{i+1}` with norm at most `γ`, opens `cm_{i+1}`, and
`‖(cb_i − ca_i) w̄_i‖ ≤ 2γ`. -/
theorem starExtract_opens {k : ℕ} {Path : Type*} {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {γ : ℕ} {cms : Fin (k + 1) → Fin κ → R} {fold : Path → HFoldProver R m t k}
    {z : Path × R × R} {cb ca : Fin k → R} (hz : ∀ i, IsUnit (cb i - ca i))
    (hacc : ∀ c, StarLeaf cb ca c → IsAffOpening N A γ cms c ((fold z.1).out z.2.1 z.2.2 c).w)
    (i : Fin k) :
    A *ᵥ starExtract fold z cb ca i = cms i.succ ∧
      N.vecNorm ((cb i - ca i) • starExtract fold z cb ca i) ≤ 2 * γ := by
  have hw := hacc cb (Or.inl rfl)
  have hwj := fun j => hacc _ (Or.inr ⟨j, rfl⟩)
  refine ⟨mulVec_rewindExtract (w := fun c => ((fold z.1).out z.2.1 z.2.2 c).w) hz hw hwj i.succ,
    ?_⟩
  rw [starExtract, smul_rewindOpening (hz i)]
  exact (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := (hwj i).2; omega)

/-- Each input's break between two nodes whose stars, in `C^k`, have outputs that open the same
commitments with norm at most `γ` is `0` or a solution of `MSIS_{8Tγ}`: both openings open the
same commitment, and the break is two relaxed openings cross-multiplied by each other's slack
(`vecNorm_gap_smul_sub_le`). -/
theorem starCollision_spec {k : ℕ} {Path : Type*} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ} (Ch : ChallengeSet N) {cms : Fin (k + 1) → Fin κ → R}
    {fold : Path → HFoldProver R m t k} {z₀ : Path × R × R} {cb₀ ca₀ : Fin k → R}
    (hC₀ : ∀ i, cb₀ i ∈ Ch.C ∧ ca₀ i ∈ Ch.C ∧ cb₀ i ≠ ca₀ i)
    (hacc₀ : ∀ c, StarLeaf cb₀ ca₀ c →
      IsAffOpening N A γ cms c ((fold z₀.1).out z₀.2.1 z₀.2.2 c).w)
    {z : Path × R × R} {cb ca : Fin k → R} (hC : ∀ i, cb i ∈ Ch.C ∧ ca i ∈ Ch.C ∧ cb i ≠ ca i)
    (hacc : ∀ c, StarLeaf cb ca c → IsAffOpening N A γ cms c ((fold z.1).out z.2.1 z.2.2 c).w)
    (i : Fin k) :
    starCollision fold z₀ cb₀ ca₀ z cb ca i = 0 ∨
      IsMSISSolution N A (8 * Ch.T * γ) (starCollision fold z₀ cb₀ ca₀ z cb ca i) := by
  have hz₀ : ∀ i, IsUnit (cb₀ i - ca₀ i) := fun i =>
    Ch.isUnit_sub _ (hC₀ i).1 _ (hC₀ i).2.1 (hC₀ i).2.2
  have hz : ∀ i, IsUnit (cb i - ca i) := fun i => Ch.isUnit_sub _ (hC i).1 _ (hC i).2.1 (hC i).2.2
  obtain ⟨hA₀, hn₀⟩ := starExtract_opens hz₀ hacc₀ i
  obtain ⟨hA, hn⟩ := starExtract_opens hz hacc i
  by_cases h0 : starCollision fold z₀ cb₀ ca₀ z cb ca i = 0
  · exact Or.inl h0
  · refine Or.inr ⟨h0, ?_, vecNorm_gap_smul_sub_le (Ch.opNorm_sub_le (hC₀ i).1 (hC₀ i).2.1)
      (Ch.opNorm_sub_le (hC i).1 (hC i).2.1) hn₀ hn⟩
    rw [starCollision, Matrix.mulVec_smul, Matrix.mulVec_sub, hA₀, hA, sub_self, smul_zero]

end Star

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime] (d : ℕ)

/-- The openings `o` that a refresh step's tree extracts are valid: the fresh opening `o_0` is a
fresh witness of `cm_f` in `CCSFreshRelLane` with bound `b − 1`, and the parent `∑_j d^j o_{j+1}`
of the children's openings is in `LaneAccRel` at the input's carried point and multipliers with
bound `(b − 1) ∑_{j < K} d^j`. -/
def LaneRefreshBindValid (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool))
    (x : (Fin ℓz → Bool) → ZMod q) (b : ℕ) (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (cmf : Fin κ → R) (o : Fin (K + 1) → Fin m → R) : Prop :=
  CCSFreshRelLane cr N A lay cs P x (b - 1) cmf (o 0) ∧
    LaneAccRel bE rt pos lay N A (cs.priv P) ((b - 1) * ∑ j ∈ range K, d ^ j) inst
      (recomb d fun j => o j.succ)

section Extract

variable {cr ctw idx bE rt pos lay bits d}

/-- Special soundness of the refresh step on trees. For a norm that is the largest centred
coefficient, `1 ≤ b`, `D ≤ M`, at least one child and `ν ≤ 2^t` stacked rows, take a tree of the
front end (`refreshTree`: at least `2` children per coordinate of `α` and of `β_lo`, `K + 1`
values of `θ`, `3` of `γ`, more than `max(2b, deg + 1)` children in every round, and at least `2`
children per coordinate of `λ⃗`), below each of its paths `π` a nonempty set `Sσ π` of values of
`σ`, below each `(π, σ)` a set `Sδ ⊆ C` of at least `ν` values of `δ`, below each a set `Sα ⊆ C`
of at least `t + 1` values of `α_f`, and at each node `z` a star `(cb z, ca z)` in `C^{K+1}` with
`cb_i ≠ ca_i`. Suppose the step accepts at every leaf with output bound `γ`, and extract the
openings `o = starExtract pr.fold z₀` at a node `z₀`. Then the break of every input between any
node's openings and `o` is `0` or a solution of `MSIS_{8Tγ}`; and if every break is `0`, `o` is
valid (`LaneRefreshBindValid`): the fresh opening is in `CCSFreshRelLane` with bound `b − 1`, and
the parent `∑_j d^j o_{j+1}` opens `cm` and is in `LaneAccRel` at the input's carried point and
multipliers with bound `(b − 1) ∑_{j < K} d^j`, whatever `γ` is. -/
theorem laneRefresh_step_tree_extract {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K) {γ : ℕ}
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)} (hα : ∀ i pre, 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀} (hβ : ∀ α i pre, 1 < (Tβ α i pre).card)
    {Sθ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E} (hθ : ∀ α βlo, K + 1 ≤ (Sθ α βlo).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → Finset E}
    (hγ : ∀ α βlo θ, 3 ≤ (Sγ α βlo θ).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr : ∀ α βlo θ γ i pre, laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo θ γ i pre).card)
    {Tlam : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam : ∀ ρ i pre, 1 < (Tlam ρ i pre).card)
    {Sσ : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Finset R}
    (hSσ : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, (Sσ π).Nonempty)
    {Sδ : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → Finset R}
    (hSδ : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, ∀ σ ∈ Sσ π,
      Sδ (π, σ) ⊆ Ch.C ∧ ν ≤ #(Sδ (π, σ)))
    {Sα : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Finset R}
    (hSα : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, ∀ σ ∈ Sσ π, ∀ δ ∈ Sδ (π, σ),
      Sα (π, σ) δ ⊆ Ch.C ∧ t + 1 ≤ #(Sα (π, σ) δ))
    {cb ca : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R → Fin (K + 1) → R}
    (hstar : ∀ z, LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z →
      ∀ i, cb z i ∈ Ch.C ∧ ca z i ∈ Ch.C ∧ cb z i ≠ ca z i)
    (hacc : ∀ y, LaneRefreshLeaf (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα cb ca y →
      LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b γ cs P x inst cmf pr y)
    {z₀ : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R}
    (h₀ : LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z₀) :
    (∀ z, LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z → ∀ i,
        starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0 ∨
          IsMSISSolution N A (8 * Ch.T * γ)
            (starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i)) ∧
      ((∀ z, LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z → ∀ i,
          starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0) →
        LaneRefreshBindValid cr bE rt pos lay d N A cs P x b inst cmf
          (starExtract pr.fold z₀ (cb z₀) (ca z₀))) := by
  classical
  set Γ := refreshTree Tα Tβ Sθ Sγ Tr Tlam
  have hunit : ∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ i, IsUnit (cb z i - ca z i) := fun z hz i =>
    Ch.isUnit_sub _ (hstar z hz i).1 _ (hstar z hz i).2.1 (hstar z hz i).2.2
  have hleaf : ∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ c, StarLeaf (cb z) (ca z) c →
      LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b γ cs P x inst cmf pr
        (z.1, z.2.1, z.2.2, c) :=
    fun z hz c hc => hacc _ ⟨hz, hc⟩
  have haff : ∀ z, LaneRefreshNode Γ Sσ Sδ Sα z → ∀ c, StarLeaf (cb z) (ca z) c →
      IsAffOpening N A γ (Fin.cons 0 (Fin.cons cmf pr.cms) : Fin (K + 1 + 1) → Fin κ → R) c
        ((pr.fold z.1).out z.2.1 z.2.2 c).w :=
    fun z hz c hc => (hleaf z hz c hc).2.2.isAffOpening
  refine ⟨fun z hz i => starCollision_spec (fold := pr.fold) Ch (hstar z₀ h₀) (haff z₀ h₀)
    (hstar z hz) (haff z hz) i, fun hzero => ?_⟩
  set o := starExtract pr.fold z₀ (cb z₀) (ca z₀)
  have hC : ∀ a ∈ Ch.C, ∀ b ∈ Ch.C, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a ha b hb hab).mem_nonZeroDivisors
  have hν : 0 < ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
  have hrows : ∀ π ∈ Γ, ∀ σ ∈ Sσ π, ∀ i a, laneStackRow bE rt pos lay (cs.priv P) π.1.2.2.2.2
      (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2 π.2) a
      (refreshSlacks inst.u i)
      ((Fin.cons (pr.fe.Yf π) (pr.fe.Yc π) : Fin (K + 1) → Fin ν → R) i) (o i) = 0 :=
    fun π hπ σ hσ i a => by
      have h := starFold_tree hC hn (laneStackRowPoly bE rt pos lay (cs.priv P) π.1.2.2.2.2
          (laneMult cr ctw idx bE bits (inst.toLin bE rt) π.1.2.1 π.1.2.2.2.2 π.2))
        (inp := laneRefreshFoldInput inst cmf pr.cms pr.fe (π, σ)) (P := pr.fold (π, σ))
        (Sα := fun δ => Sα (π, σ) δ) (hSδ π hπ σ hσ).1 (hSδ π hπ σ hσ).2
        (fun δ hδ => ⟨(hSα π hπ σ hσ δ hδ).1, by have := (hSα π hπ σ hσ δ hδ).2; omega⟩)
        (cb := fun δ α => cb ((π, σ), δ, α)) (ca := fun δ α => ca ((π, σ), δ, α))
        (fun δ hδ α hα => hunit ((π, σ), δ, α) ⟨hπ, hσ, hδ, hα⟩)
        (fun δ hδ α hα c hc => (hleaf ((π, σ), δ, α) ⟨hπ, hσ, hδ, hα⟩ c hc).2.2) (o := o)
        (fun δ hδ α hα i => ((starCollision_eq_zero_iff (fold := pr.fold) (hunit z₀ h₀ i)
          (hunit ((π, σ), δ, α) ⟨hπ, hσ, hδ, hα⟩ i)).mp
            (hzero ((π, σ), δ, α) ⟨hπ, hσ, hδ, hα⟩ i)).symm) i a
      rw [eval_homogenize_laneStackRowPoly] at h
      exact h
  have hfe : ∀ π ∈ Γ, pr.fe.LaneAccepts cr ctw idx bE rt bits d b cs P x inst π ∧
      pr.fe.LaneExact cr ctw idx bE rt pos lay bits cs P inst (o 0) (fun j => o j.succ) π :=
    fun π hπ => by
      obtain ⟨σ, hσ⟩ := hSσ π hπ
      obtain ⟨δ, hδ⟩ : (Sδ (π, σ)).Nonempty :=
        card_pos.mp (by have := (hSδ π hπ σ hσ).2; omega)
      obtain ⟨α, hα'⟩ : (Sα (π, σ) δ).Nonempty :=
        card_pos.mp (by have := (hSα π hπ σ hσ δ hδ).2; omega)
      exact ⟨(hleaf ((π, σ), δ, α) ⟨hπ, hσ, hδ, hα'⟩ _ (Or.inl rfl)).2.1, fun a =>
        ⟨hrows π hπ σ hσ 0 a, fun j => hrows π hπ σ hσ j.succ a⟩⟩
  have hopen := fun i => (starExtract_opens (fold := pr.fold) (hunit z₀ h₀) (haff z₀ h₀) i).1
  obtain ⟨hfresh, hnorm, heq⟩ := laneRefresh_sound_tree_fresh cr ctw idx bE rt pos lay bits d hN
    hK hb hDM A cs P x inst pr.fe (hopen 0) hα hβ hθ hγ hr hlam hfe
  have hbase := hleaf z₀ h₀ _ (Or.inl rfl)
  refine ⟨hfresh, ?_, vecNorm_recomb_le d hnorm, heq⟩
  rw [mulVec_recomb, ← hbase.1]
  exact congrArg (recomb d) (funext fun j => hopen j.succ)

end Extract

end ProtogaLattice.Protocols
