import ProtogaLattice.Spec.Folding.V1.Step
import ProtogaLattice.Proofs.Folding.Boot.Extract
import ProtogaLattice.Proofs.Folding.Boot.Homog

/-!
# Extraction from relaxed outputs

Paper: Definition 6 (lines 326–330), Corollary 1 (lines 366–378), Section 5.3 (lines 515–521),
Theorem 3 (lines 719–725) and Appendices D.4–D.5 (lines 1243–1437) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; DR-001 item 7.

`step_sound` and `boot_extract` need every accepted output to be a witness with slack `1`. Run
backwards over a schedule, a step's outputs are what the extraction of the later steps returned,
and after a boot those are relaxed openings `(w, σ)` with a unit slack `σ` that differs from one
rewound branch to the next. This file extracts from such outputs. The rewinding points are any
`c, c'` with `c_j ≠ c'_j` and `‖c_j − c'_j‖_op ≤ Z`. A challenge set gives `Z = 2T` for every pair
(`ChallengeSet.opNorm_sub_le`), which is what an extractor that gets its sibling challenges at
random must assume. Smaller `Z` holds only for pairs the extractor picks.

Let the outputs `W(c) = (w(c), σ(c))` open `t_0 + ∑_j c_j t_j` with `‖σ(c)‖_op ≤ ϱ` and
`‖σ(c) w(c)‖ ≤ γ` (`IsRelAffOpening`). The openings are `rewindExtract` of the `w(c)`, as before.
With `σ = σ(c)`, `σ_j = σ(c[j ↦ c'_j])` and `ζ_j = (c_j − c'_j) σ_j` (`relGapSlack`):

* the fresh opening `w̄_j` has the slack `σ ζ_j` (`relFreshSlack`), of operator norm at most
  `Z ϱ²`, and `‖σ ζ_j w̄_j‖ = ‖σ σ_j (w(c) − w(c[j ↦ c'_j]))‖ ≤ 2ϱγ`;
* an affine combination `w(c) + ∑_j a_j w̄_j` has the slack `σ ∏_j ζ_j` (`relSlack`), of operator
  norm at most `Z^k ϱ^{k+1}`, and the norm bound `(Zϱ)^k γ + (∑_j α_j)(Zϱ)^{k−1}(2ϱγ)` when
  `a_j` scales norms by at most `α_j` (`vecNorm_relSlack_smul_le`);
* the collision for an output `W''` at `c''` is `σ σ'' (∏_j ζ_j)(w'' − w̄_0 − ∑_j c''_j w̄_j)`
  (`relCollision`), `0` or a solution of `MSIS_β` with `β = relCollBound k Z T ϱ γ`.

So the slack of an input is a product of output slacks: `σ` and the `σ_j` of the rewound branches.
With `ϱ = 1` the bounds are those of `Proofs.Folding.SlackFold.Extract` and `Proofs.Folding.Boot.Extract` at
`Z = 2T`.

* `step_sound_rel`: Corollary 1's step (`Spec.Folding.V1.Step`) for a fold system `g` and a range
  proof that makes one opening satisfying `g` on every path tight (`RangeTight`). The fresh
  witnesses come out tight, and the accumulator `w̄_0 = w(c) − ∑_j c_j w̄_j` keeps the slack `σ(c)`
  of the main branch with bound `γ + kTϱB`.
* `hboot_extract_rel`: PGL-Boot on the homogenized accumulator. The input witness
  `∑_j b^j w̄_j` gets the slack `σ ∏_j ζ_j`, of operator norm at most `Z^k ϱ^{k+1}`, and the bound
  `relBootBound k Z T ϱ γ b`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m k : ℕ}

/-! ## Relaxed openings of an affine fold -/

/-- A relaxed output of a fold whose commitment is affine in the challenges: `W = (w, σ)` with
`A w = t_0 + ∑_j c_j t_j`, `σ` a unit, `‖σ‖_op ≤ ϱ` and `‖σ w‖ ≤ γ`. -/
def IsRelAffOpening (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (γ ϱ : ℕ)
    (t : Fin (k + 1) → Fin κ → R) (c : Fin k → R) (W : RelWit R m) : Prop :=
  A *ᵥ W.w = t 0 + ∑ j, c j • t j.succ ∧ IsUnit W.s ∧ N.opNorm W.s ≤ ϱ ∧
    N.vecNorm (W.s • W.w) ≤ γ

/-- The openings extracted from relaxed outputs: `rewindExtract` of their openings. -/
noncomputable def relExtract (W : (Fin k → R) → RelWit R m) (c c' : Fin k → R) :
    Fin (k + 1) → Fin m → R :=
  rewindExtract (fun c => (W c).w) c c'

/-- `ζ_j = (c_j − c'_j) σ(c[j ↦ c'_j])`: the gap of coordinate `j` times the slack of the
rewound output. -/
def relGapSlack (W : (Fin k → R) → RelWit R m) (c c' : Fin k → R) (j : Fin k) : R :=
  (c j - c' j) * (W (Function.update c j (c' j))).s

/-- The slack of fresh opening `j`: `σ(c) ζ_j`. -/
def relFreshSlack (W : (Fin k → R) → RelWit R m) (c c' : Fin k → R) (j : Fin k) : R :=
  (W c).s * relGapSlack W c c' j

/-- The slack of an affine combination of the extracted openings, such as the accumulator of a
fold without range proofs or PGL-Boot's input: `σ(c) ∏_j ζ_j`. -/
def relSlack (W : (Fin k → R) → RelWit R m) (c c' : Fin k → R) : R :=
  (W c).s * ∏ j, relGapSlack W c c' j

/-- The candidate collision for an output `W''` at the tuple `c''`, computed from the transcripts:
`σ(c) σ'' (∏_j ζ_j)(w'' − w̄_0 − ∑_j c''_j w̄_j)`. -/
noncomputable def relCollision (W : (Fin k → R) → RelWit R m) (c c' c'' : Fin k → R)
    (W'' : RelWit R m) : Fin m → R :=
  ((W c).s * W''.s * ∏ j, relGapSlack W c c' j) •
    (W''.w - (relExtract W c c' 0 + ∑ j, c'' j • relExtract W c c' j.succ))

/-- The collision's norm bound: `(Zϱ)^k (2ϱγ) + k (2T)(Zϱ)^{k−1} ϱ(2ϱγ)`. At `ϱ = 1` and
`Z = 2T` it is `2(k + 1)(2T)^k γ`. -/
def relCollBound (k Z T ϱ γ : ℕ) : ℕ :=
  (Z * ϱ) ^ k * (2 * ϱ * γ) + k * (2 * T) * (Z * ϱ) ^ (k - 1) * (ϱ * (2 * ϱ * γ))

/-- PGL-Boot's input bound from relaxed outputs:
`(Zϱ)^k γ + (kT + ∑_{l=1}^{k} D_l)(Zϱ)^{k−1}(2ϱγ)` with `D_l = ∑_{j ≤ l} b^j`. At `ϱ = 1` and
`Z = 2T` it is `bootExtBound k T γ b`. -/
def relBootBound (k Z T ϱ γ b : ℕ) : ℕ :=
  (Z * ϱ) ^ k * γ + (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j) * (Z * ϱ) ^ (k - 1) *
    (2 * ϱ * γ)

theorem relCollBound_one (k T γ : ℕ) : relCollBound k (2 * T) T 1 γ = 2 * (k + 1) * (2 * T) ^ k * γ := by
  rw [relCollBound]
  simp only [mul_one, one_mul]
  have := mul_mul_two_pow_pred k T
  nlinarith

theorem relBootBound_one (k T γ b : ℕ) : relBootBound k (2 * T) T 1 γ b = bootExtBound k T γ b := by
  simp [relBootBound, bootExtBound]

theorem isUnit_relGapSlack {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R} {j : Fin k}
    (hz : IsUnit (c j - c' j)) (hs : IsUnit (W (Function.update c j (c' j))).s) :
    IsUnit (relGapSlack W c c' j) :=
  hz.mul hs

theorem opNorm_relGapSlack_le {N : NormModel R} {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R}
    {j : Fin k} {Z ϱ : ℕ} (hz : N.opNorm (c j - c' j) ≤ Z)
    (hs : N.opNorm (W (Function.update c j (c' j))).s ≤ ϱ) :
    N.opNorm (relGapSlack W c c' j) ≤ Z * ϱ :=
  (N.opNorm_mul_le _ _).trans (Nat.mul_le_mul hz hs)

/-- Two relaxed openings `(w₁, σ₁)`, `(w₂, σ₂)` with `‖σ_i‖_op ≤ ϱ` and `‖σ_i w_i‖ ≤ γ` have
`‖σ₁ σ₂ (w₁ − w₂)‖ ≤ 2ϱγ`, since `σ₁ σ₂ (w₁ − w₂) = σ₂ (σ₁ w₁) − σ₁ (σ₂ w₂)`. -/
theorem vecNorm_mul_smul_sub_le {N : NormModel R} {σ₁ σ₂ : R} {w₁ w₂ : Fin m → R} {ϱ γ : ℕ}
    (h₁ : N.opNorm σ₁ ≤ ϱ) (h₂ : N.opNorm σ₂ ≤ ϱ) (hw₁ : N.vecNorm (σ₁ • w₁) ≤ γ)
    (hw₂ : N.vecNorm (σ₂ • w₂) ≤ γ) : N.vecNorm ((σ₁ * σ₂) • (w₁ - w₂)) ≤ 2 * ϱ * γ := by
  have h : (σ₁ * σ₂) • (w₁ - w₂) = σ₂ • (σ₁ • w₁) - σ₁ • (σ₂ • w₂) := by
    rw [smul_sub, smul_smul, smul_smul, mul_comm σ₂ σ₁]
  rw [h]
  refine (N.vecNorm_sub_le _ _).trans ?_
  have := (N.vecNorm_smul_le σ₂ (σ₁ • w₁)).trans (Nat.mul_le_mul h₂ hw₁)
  have := (N.vecNorm_smul_le σ₁ (σ₂ • w₂)).trans (Nat.mul_le_mul h₁ hw₂)
  nlinarith

/-- The extracted openings open the input commitments, from the commitment equations alone. -/
theorem mulVec_relExtract {A : Matrix (Fin κ) (Fin m) R} {t : Fin (k + 1) → Fin κ → R}
    {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R} (hz : ∀ j, IsUnit (c j - c' j))
    (hw : A *ᵥ (W c).w = t 0 + ∑ j, c j • t j.succ)
    (hwj : ∀ j, A *ᵥ (W (Function.update c j (c' j))).w =
      t 0 + ∑ i, Function.update c j (c' j) i • t i.succ) (j : Fin (k + 1)) :
    A *ᵥ relExtract W c c' j = t j := by
  have hfresh : ∀ j, A *ᵥ rewindOpening (fun c => (W c).w) c c' j = t j.succ := fun j => by
    rw [rewindOpening, Matrix.mulVec_smul, Matrix.mulVec_sub, hw, hwj j,
      add_sub_add_left_eq_sub, sum_smul_sub_sum_update_smul, smul_smul,
      Ring.inverse_mul_cancel _ (hz j), one_smul]
  induction j using Fin.cases with
  | zero =>
    show A *ᵥ ((W c).w - ∑ j, c j • rewindOpening (fun c => (W c).w) c c' j) = t 0
    rw [Matrix.mulVec_sub, mulVec_sum_smul, hw]
    simp only [hfresh, add_sub_cancel_right]
  | succ j => exact hfresh j

/-- `ζ_j (σ w̄_j) = σ σ_j (w(c) − w(c[j ↦ c'_j]))`. -/
theorem relGapSlack_smul {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R} {j : Fin k}
    (hz : IsUnit (c j - c' j)) (σ : R) :
    relGapSlack W c c' j • (σ • relExtract W c c' j.succ) =
      (σ * (W (Function.update c j (c' j))).s) •
        ((W c).w - (W (Function.update c j (c' j))).w) := by
  have h := smul_rewindOpening (w := fun c => (W c).w) (c := c) (c' := c') (j := j) hz
  show ((c j - c' j) * (W (Function.update c j (c' j))).s) •
      (σ • rewindOpening (fun c => (W c).w) c c' j) = _
  rw [← h, smul_smul, smul_smul]
  congr 1
  ring

theorem relFreshSlack_smul {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R} {j : Fin k}
    (hz : IsUnit (c j - c' j)) :
    relFreshSlack W c c' j • relExtract W c c' j.succ =
      ((W c).s * (W (Function.update c j (c' j))).s) •
        ((W c).w - (W (Function.update c j (c' j))).w) := by
  rw [← relGapSlack_smul hz, relFreshSlack, smul_smul, mul_comm]

/-- The bound behind the relaxed extraction bounds. With `σ = σ(c)` and `a_j` scaling norms by
at most `α_j`, `‖σ (∏_j ζ_j)(w(c) + ∑_j a_j w̄_j)‖ ≤ (Zϱ)^k γ + (∑_j α_j)(Zϱ)^{k−1}(2ϱγ)`. -/
theorem vecNorm_relSlack_smul_le {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {γ ϱ Z : ℕ} {t : Fin (k + 1) → Fin κ → R} {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (hZ : ∀ j, N.opNorm (c j - c' j) ≤ Z)
    (hw : IsRelAffOpening N A γ ϱ t c (W c))
    (hwj : ∀ j, IsRelAffOpening N A γ ϱ t (Function.update c j (c' j))
      (W (Function.update c j (c' j))))
    {a : Fin k → R} {α : Fin k → ℕ} (ha : ∀ j, ∀ x : Fin m → R, N.vecNorm (a j • x) ≤ α j * N.vecNorm x) :
    N.vecNorm (relSlack W c c' • ((W c).w + ∑ j, a j • relExtract W c c' j.succ)) ≤
      (Z * ϱ) ^ k * γ + (∑ j, α j) * (Z * ϱ) ^ (k - 1) * (2 * ϱ * γ) := by
  have heq : relSlack W c c' • ((W c).w + ∑ j, a j • relExtract W c c' j.succ) =
      (∏ j, relGapSlack W c c' j) • ((W c).s • (W c).w +
        ∑ j, a j • ((W c).s • relExtract W c c' j.succ)) := by
    rw [relSlack, mul_comm, ← smul_smul, smul_add, Finset.smul_sum, smul_add, smul_add,
      Finset.smul_sum, Finset.smul_sum]
    congr 1
    exact sum_congr rfl fun j _ => by rw [smul_comm (W c).s (a j)]
  rw [heq]
  refine (vecNorm_prod_smul_le (I := univ) (T := Z * ϱ) (B := 2 * ϱ * γ)
    (fun j _ => opNorm_relGapSlack_le (hZ j) (hwj j).2.2.1)
    (fun j _ => relGapSlack_smul (hz j) (W c).s)
    (fun j _ => vecNorm_mul_smul_sub_le hw.2.2.1 (hwj j).2.2.1 hw.2.2.2 (hwj j).2.2.2)
    (fun j _ x => ha j x) ((W c).s • (W c).w)).trans ?_
  simp only [card_univ, Fintype.card_fin]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ hw.2.2.2) _

theorem isUnit_relSlack {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (hs : IsUnit (W c).s)
    (hsj : ∀ j, IsUnit (W (Function.update c j (c' j))).s) : IsUnit (relSlack W c c') :=
  hs.mul (IsUnit.prod_iff.mpr fun j _ => isUnit_relGapSlack (hz j) (hsj j))

theorem opNorm_relSlack_le {N : NormModel R} {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R}
    {Z ϱ : ℕ} (hZ : ∀ j, N.opNorm (c j - c' j) ≤ Z) (hs : N.opNorm (W c).s ≤ ϱ)
    (hsj : ∀ j, N.opNorm (W (Function.update c j (c' j))).s ≤ ϱ) :
    N.opNorm (relSlack W c c') ≤ Z ^ k * ϱ ^ (k + 1) := by
  have h := opNorm_prod_le_pow (N := N) (s := univ) (z := relGapSlack W c c') (T := Z * ϱ)
    fun j _ => opNorm_relGapSlack_le (hZ j) (hsj j)
  rw [card_univ, Fintype.card_fin] at h
  calc N.opNorm (relSlack W c c') ≤ N.opNorm (W c).s * N.opNorm (∏ j, relGapSlack W c c' j) :=
        N.opNorm_mul_le _ _
    _ ≤ ϱ * (Z * ϱ) ^ k := Nat.mul_le_mul hs h
    _ = Z ^ k * ϱ ^ (k + 1) := by ring

/-- The collision vanishes exactly when `w''` is the extracted openings' fold, since its factor is
a unit. -/
theorem relCollision_eq_zero_iff {W : (Fin k → R) → RelWit R m} {c c' c'' : Fin k → R}
    {W'' : RelWit R m} (hz : ∀ j, IsUnit (c j - c' j)) (hs : IsUnit (W c).s)
    (hsj : ∀ j, IsUnit (W (Function.update c j (c' j))).s) (hs'' : IsUnit W''.s) :
    relCollision W c c' c'' W'' = 0 ↔
      W''.w = relExtract W c c' 0 + ∑ j, c'' j • relExtract W c c' j.succ := by
  rw [relCollision, ((hs.mul hs'').mul (IsUnit.prod_iff.mpr fun j _ =>
    isUnit_relGapSlack (hz j) (hsj j))).smul_eq_zero, sub_eq_zero]

/-- Consistency by MSIS binding from relaxed outputs. The collision for an output `W''` at `c''`,
with `‖c_j − c''_j‖_op ≤ 2T`, is `0` or a solution of `MSIS_β` with
`β = relCollBound k Z T ϱ γ`: it lies in the kernel of `A`, and it equals
`(∏_j ζ_j)(σ σ'' (w'' − w(c)) + ∑_j (c_j − c''_j) σ'' (σ w̄_j))`. -/
theorem relCollision_spec {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {γ ϱ Z T : ℕ}
    {t : Fin (k + 1) → Fin κ → R} {W : (Fin k → R) → RelWit R m} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (hZ : ∀ j, N.opNorm (c j - c' j) ≤ Z)
    (hw : IsRelAffOpening N A γ ϱ t c (W c))
    (hwj : ∀ j, IsRelAffOpening N A γ ϱ t (Function.update c j (c' j))
      (W (Function.update c j (c' j))))
    {c'' : Fin k → R} (hc'' : ∀ j, N.opNorm (c j - c'' j) ≤ 2 * T) {W'' : RelWit R m}
    (hw'' : IsRelAffOpening N A γ ϱ t c'' W'') :
    relCollision W c c' c'' W'' = 0 ∨
      IsMSISSolution N A (relCollBound k Z T ϱ γ) (relCollision W c c' c'' W'') := by
  by_cases hv0 : relCollision W c c' c'' W'' = 0
  · exact Or.inl hv0
  refine Or.inr ⟨hv0, ?_, ?_⟩
  · have hopen := mulVec_relExtract hz hw.1 fun j => (hwj j).1
    rw [relCollision, Matrix.mulVec_smul, Matrix.mulVec_sub, Matrix.mulVec_add, mulVec_sum_smul,
      hw''.1, hopen]
    simp only [hopen, sub_self, smul_zero]
  · have hv' : W''.w - (relExtract W c c' 0 + ∑ j, c'' j • relExtract W c c' j.succ) =
        (W''.w - (W c).w) + ∑ j, (c j - c'' j) • relExtract W c c' j.succ := by
      show W''.w - ((W c).w - ∑ j, c j • rewindOpening (fun c => (W c).w) c c' j +
        ∑ j, c'' j • rewindOpening (fun c => (W c).w) c c' j) = _
      simp only [sub_smul, sum_sub_distrib]
      show _ = W''.w - (W c).w + (∑ j, c j • rewindOpening (fun c => (W c).w) c c' j -
        ∑ j, c'' j • rewindOpening (fun c => (W c).w) c c' j)
      abel
    have heq : relCollision W c c' c'' W'' =
        (∏ j, relGapSlack W c c' j) • (((W c).s * W''.s) • (W''.w - (W c).w) +
          ∑ j, (c j - c'' j) • (W''.s • ((W c).s • relExtract W c c' j.succ))) := by
      rw [relCollision, hv', smul_add, smul_add, Finset.smul_sum, Finset.smul_sum]
      congr 1
      · rw [smul_smul]
        congr 1
        ring
      · refine sum_congr rfl fun j _ => ?_
        simp only [smul_smul]
        congr 1
        ring
    rw [heq]
    refine (vecNorm_prod_smul_le (I := univ) (T := Z * ϱ) (B := ϱ * (2 * ϱ * γ))
      (α := fun _ => 2 * T) (fun j _ => opNorm_relGapSlack_le (hZ j) (hwj j).2.2.1)
      (fun j _ => by rw [smul_comm, relGapSlack_smul (hz j)])
      (fun j _ => (N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul hw''.2.2.1
        (vecNorm_mul_smul_sub_le hw.2.2.1 (hwj j).2.2.1 hw.2.2.2 (hwj j).2.2.2)))
      (fun j _ x => vecNorm_smul_le_of_opNorm_le (hc'' j) x)
      (((W c).s * W''.s) • (W''.w - (W c).w))).trans ?_
    simp only [card_univ, Fintype.card_fin, sum_const, smul_eq_mul, relCollBound]
    have h := vecNorm_mul_smul_sub_le (w₁ := W''.w) (w₂ := (W c).w) hw''.2.2.1 hw.2.2.1
      hw''.2.2.2 hw.2.2.2
    rw [mul_comm W''.s] at h
    exact Nat.add_le_add_right (Nat.mul_le_mul_left _ h) _

/-! ## Corollary 1's step from relaxed outputs -/

section Step

variable {Path Prover : Type*} {mRP nRP nG t : ℕ}

/-- Definition 7's soundness for a fold system `g`, as the extraction uses it: one opening of `t`
that satisfies every row of `g` at `x_RP(ρ)` on every accepted path of the grid, with relaxed
bound `B_ext` and slack bound `ϱ`, has norm at most `B`. -/
def RangeTight (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (V : RangeVerifier R κ m mRP nRP Path Prover)
    (B Bext ϱ : ℕ) : Prop :=
  ∀ (cm : Fin κ → R) (P : Prover) (wbar : Fin m → R) (s : R),
    (∀ ρ ∈ V.grid, V.accepts cm P ρ ∧ FoldRel N A g Bext ϱ ⟨cm, V.xRP cm P ρ⟩ ⟨wbar, s⟩) →
    N.vecNorm wbar ≤ B

/-- A range proof sound in Definition 7's sense makes openings tight for `(f, f_RP)`. -/
theorem rangeTight_of_sound {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {n : ℕ}
    {f : Fin n → MvPolynomial (Fin m) R} {V : RangeVerifier R κ m mRP nRP Path Prover}
    {B Bext ϱ : ℕ} (h : V.Sound N A f B Bext ϱ) : RangeTight N A (withRP f V.fRP) V B Bext ϱ :=
  fun cm P wbar s hP => (h cm P wbar s hP).2.1

/-- The step's verifier accepts at `(ρ, δ, α, c)` with a relaxed output: every range proof accepts
its path, `G` passes the checks, and the output `(w, σ)` has a unit slack and lies in the
homogenized relation for `g` with bound `γ` and slack bound `ϱ`. -/
def StepAcceptsRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (V : RangeVerifier R κ m mRP nRP Path Prover)
    (d γ ϱ : ℕ) (inp : StepInput R κ mRP t k) (P : StepProver R m t k Path Prover)
    (ρ : Fin k → Path) (δ α : R) (c : Fin k → R) : Prop :=
  (∀ j, V.accepts (inp.fresh j) (P.rp j) (ρ j)) ∧ hfoldChecks d ((P.fold ρ).G δ α) ∧
    IsUnit ((P.fold ρ).out δ α c).s ∧
    HAccRel N A g d γ ϱ (hfoldVerifier (stepFoldInput V inp P.rp ρ) δ α ((P.fold ρ).F δ)
      ((P.fold ρ).G δ α) c) ((P.fold ρ).out δ α c)

/-- `‖σ (w − ∑_j c_j w̄_j)‖ ≤ γ + kTϱB` from `‖σ w‖ ≤ γ`, `‖σ‖_op ≤ ϱ`, `‖c_j‖_op ≤ T` and
`‖w̄_j‖ ≤ B`. -/
theorem vecNorm_smul_sub_sum_le {N : NormModel R} {T γ ϱ B : ℕ} {σ : R} {c : Fin k → R}
    (hc : ∀ j, N.opNorm (c j) ≤ T) (hσ : N.opNorm σ ≤ ϱ) {w : Fin m → R}
    {wbar : Fin k → Fin m → R} (hw : N.vecNorm (σ • w) ≤ γ)
    (hwbar : ∀ j, N.vecNorm (wbar j) ≤ B) :
    N.vecNorm (σ • (w - ∑ j, c j • wbar j)) ≤ γ + k * T * ϱ * B := by
  rw [smul_sub, Finset.smul_sum]
  refine (N.vecNorm_sub_le _ _).trans (Nat.add_le_add hw ((vecNorm_sum_le _ _).trans ?_))
  calc ∑ j, N.vecNorm (σ • c j • wbar j) ≤ ∑ _j : Fin k, ϱ * (T * B) := sum_le_sum fun j _ =>
        (N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul hσ ((N.vecNorm_smul_le _ _).trans
          (Nat.mul_le_mul (hc j) (hwbar j))))
    _ = k * T * ϱ * B := by simp only [sum_const, card_univ, Fintype.card_fin, smul_eq_mul]; ring

/-- Corollary 1's special soundness for its step from relaxed outputs. Let `S ⊆ C` with
`d < |S|` and `2^t − 1 < |S|`, `1 ≤ d`, `n_g ≤ 2^t` and `deg g_i ≤ d`, and let the range proof make
openings tight with bound `B` from `Ξ^fold_{B_ext, ϱ_RP}` for `g`, where `2ϱγ ≤ B_ext` and
`Zϱ² ≤ ϱ_RP`. Suppose the step is accepted on the product grid with relaxed outputs of bound `γ`
and slack bound `ϱ`. Rewind at `ρ_0`, `δ_0, α_0` and `c, c'` with `c_j ≠ c'_j` and
`‖c_j − c'_j‖_op ≤ Z`, with `W = w*(ρ_0, δ_0, α_0, ·)`. Then:

* at every transcript `(ρ, δ, α, c'')` of the grid, the collision
  `relCollision W c c' c'' (w*(ρ, δ, α, c''))` is `0` or a solution of
  `MSIS_{relCollBound k Z T ϱ γ}`;
* if every collision is `0`, each fresh input has the tight opening `w̄_j` with every row of `g`
  vanishing at `(x_RP(ρ_0,j), w̄_j)`, and the accumulator has the witness `(w̄_0, σ(c))` in the
  homogenized relation for `g` with bound `γ + kTϱB` and slack bound `ϱ`, `σ(c)` a unit. -/
theorem step_sound_rel {N : NormModel R} (Ch : ChallengeSet N) {A : Matrix (Fin κ) (Fin m) R}
    (V : RangeVerifier R κ m mRP nRP Path Prover) {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {B Bext ϱRP : ℕ} (hV : RangeTight N A g V B Bext ϱRP) {S : Finset R} (hSC : S ⊆ Ch.C)
    {d γ ϱ Z : ℕ} (hd : 1 ≤ d) (hcard : d < S.card) (hcardt : 2 ^ t - 1 < S.card)
    (hn : nG ≤ 2 ^ t) (hdeg : ∀ i, (g i).totalDegree ≤ d) (hBext : 2 * ϱ * γ ≤ Bext)
    (hϱ : Z * ϱ ^ 2 ≤ ϱRP) {inp : StepInput R κ mRP t k} {P : StepProver R m t k Path Prover}
    (hacc : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R,
      (∀ j, c j ∈ S) → StepAcceptsRel N A g V d γ ϱ inp P ρ δ α c)
    {ρ₀ : Fin k → Path} (hρ₀ : ∀ j, ρ₀ j ∈ V.grid) {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S)
    {c c' : Fin k → R} (hc : ∀ j, c j ∈ S) (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j)
    (hZ : ∀ j, N.opNorm (c j - c' j) ≤ Z) :
    (∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
        (∀ j, c'' j ∈ S) →
        relCollision ((P.fold ρ₀).out δ₀ α₀) c c' c'' ((P.fold ρ).out δ α c'') = 0 ∨
          IsMSISSolution N A (relCollBound k Z Ch.T ϱ γ)
            (relCollision ((P.fold ρ₀).out δ₀ α₀) c c' c'' ((P.fold ρ).out δ α c''))) ∧
      ((∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
          (∀ j, c'' j ∈ S) →
          relCollision ((P.fold ρ₀).out δ₀ α₀) c c' c'' ((P.fold ρ).out δ α c'') = 0) →
        (∀ j : Fin k, A *ᵥ relExtract ((P.fold ρ₀).out δ₀ α₀) c c' j.succ = inp.fresh j ∧
          N.vecNorm (relExtract ((P.fold ρ₀).out δ₀ α₀) c c' j.succ) ≤ B ∧
          ∀ i, eval (Sum.elim (V.xRP (inp.fresh j) (P.rp j) (ρ₀ j))
            (relExtract ((P.fold ρ₀).out δ₀ α₀) c c' j.succ)) (g i) = 0) ∧
        IsUnit ((P.fold ρ₀).out δ₀ α₀ c).s ∧
        HAccRel N A g d (γ + k * Ch.T * ϱ * B) ϱ inp.acc
          ⟨relExtract ((P.fold ρ₀).out δ₀ α₀) c c' 0, ((P.fold ρ₀).out δ₀ α₀ c).s⟩) := by
  set W := (P.fold ρ₀).out δ₀ α₀ with hWdef
  have hCc : ∀ j, c j ∈ Ch.C := fun j => hSC (hc j)
  have hCc' : ∀ j, c' j ∈ Ch.C := fun j => hSC (hc' j)
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hCc j) _ (hCc' j) (hne j)
  have haff : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
      (∀ j, c'' j ∈ S) →
      IsRelAffOpening N A γ ϱ (stepFoldInput V inp P.rp ρ₀).cms c'' ((P.fold ρ).out δ α c'') :=
    fun ρ hρ δ hδ α hα c'' hc'' => by
      obtain ⟨-, -, hu, hop, hA, hnorm, -⟩ := hacc ρ hρ δ hδ α hα c'' hc''
      exact ⟨hA, hu, hop, hnorm⟩
  have hw : IsRelAffOpening N A γ ϱ (stepFoldInput V inp P.rp ρ₀).cms c (W c) :=
    haff ρ₀ hρ₀ δ₀ hδ₀ α₀ hα₀ c hc
  have hwj : ∀ j, IsRelAffOpening N A γ ϱ (stepFoldInput V inp P.rp ρ₀).cms
      (Function.update c j (c' j)) (W (Function.update c j (c' j))) :=
    fun j => haff ρ₀ hρ₀ δ₀ hδ₀ α₀ hα₀ _ (update_mem hc hc' j)
  have hopen : ∀ j, A *ᵥ relExtract W c c' j = (stepFoldInput V inp P.rp ρ₀).cms j :=
    mulVec_relExtract hz hw.1 fun j => (hwj j).1
  refine ⟨fun ρ hρ δ hδ α hα c'' hc'' => relCollision_spec (T := Ch.T) hz hZ hw hwj
    (fun j => Ch.opNorm_sub_le (hCc j) (hSC (hc'' j))) (haff ρ hρ δ hδ α hα c'' hc''),
    fun hzero => ?_⟩
  have hcons : ∀ ρ : Fin k → Path, (∀ j, ρ j ∈ V.grid) → ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R,
      (∀ j, c'' j ∈ S) →
      ((P.fold ρ).out δ α c'').w = relExtract W c c' 0 + ∑ j, c'' j • relExtract W c c' j.succ :=
    fun ρ hρ δ hδ α hα c'' hc'' => (relCollision_eq_zero_iff hz hw.2.1 (fun j => (hwj j).2.1)
      (haff ρ hρ δ hδ α hα c'' hc'').2.1).mp (hzero ρ hρ δ hδ α hα c'' hc'')
  have hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a (hSC ha) b (hSC hb) hab).mem_nonZeroDivisors
  have hsound := fun (ρ : Fin k → Path) (hρ : ∀ j, ρ j ∈ V.grid) =>
    hfold_sound (inp := stepFoldInput V inp P.rp ρ) hS hd hcard hcardt hn hdeg (P.fold ρ)
      (fun δ hδ α hα => (hacc ρ hρ δ hδ α hα c hc).2.1) (ws := relExtract W c c')
      ⟨hopen 0, fun j => hopen j.succ⟩ fun δ hδ α hα c'' hc'' => by
        have h := (hacc ρ hρ δ hδ α hα c'' hc'').2.2.2.2.2.2
        rwa [hcons ρ hρ δ hδ α hα c'' hc''] at h
  have hfr : ∀ j : Fin k, N.vecNorm (relExtract W c c' j.succ) ≤ B := fun j =>
    hV (inp.fresh j) (P.rp j) _ (relFreshSlack W c c' j) fun ρj hρj => by
      have hρ := update_mem_set hρ₀ (j := j) hρj
      have h1 := (hacc _ hρ δ₀ hδ₀ α₀ hα₀ c hc).1 j
      have h2 := ((hsound _ hρ).2 j).2
      rw [Function.update_self] at h1
      refine ⟨h1, ?_, hopen j.succ, ?_, ?_⟩
      · calc N.opNorm (relFreshSlack W c c' j)
            ≤ N.opNorm (W c).s * N.opNorm (relGapSlack W c c' j) := N.opNorm_mul_le _ _
          _ ≤ ϱ * (Z * ϱ) :=
              Nat.mul_le_mul hw.2.2.1 (opNorm_relGapSlack_le (hZ j) (hwj j).2.2.1)
          _ = Z * ϱ ^ 2 := by ring
          _ ≤ ϱRP := hϱ
      · rw [relFreshSlack_smul (hz j)]
        exact (vecNorm_mul_smul_sub_le hw.2.2.1 (hwj j).2.2.1 hw.2.2.2 (hwj j).2.2.2).trans hBext
      · simpa only [stepFoldInput, Function.update_self] using h2
  refine ⟨fun j => ⟨hopen j.succ, hfr j, ((hsound ρ₀ hρ₀).2 j).2⟩, hw.2.1, hw.2.2.1, hopen 0,
    ?_, (hsound ρ₀ hρ₀).1.2⟩
  exact vecNorm_smul_sub_sum_le (fun j => Ch.opNorm_le _ (hCc j)) hw.2.2.1 hw.2.2.2 hfr

end Step

/-! ## PGL-Boot from relaxed outputs -/

section Boot

variable {mRP nG t : ℕ}

/-- PGL-Boot's verifier accepts at `y` with a relaxed output: the three checks pass, and the
output `(w, σ)` has a unit slack and lies in the homogenized relation for `g` with bound `γ` and
slack bound `ϱ`. -/
def HBootAcceptsRel (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R) (d γ ϱ : ℕ) (b : R)
    (inp : HAccInst R κ mRP t) (xs : Fin (k + 1) → Fin mRP → R) (msg : BootMsg R κ k)
    (y : Fin k → R) (W : RelWit R m) : Prop :=
  bootChecks d b inp.toAccInst msg ∧ IsUnit W.s ∧
    HAccRel N A g d γ ϱ (hbootVerifier inp xs msg y) W

theorem isRelAffOpening_of_hboot {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {d γ ϱ : ℕ} {inp : HAccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} {msg : BootMsg R κ k} {y : Fin k → R} {W : RelWit R m}
    (hu : IsUnit W.s) (h : HAccRel N A g d γ ϱ (hbootVerifier inp xs msg y) W) :
    IsRelAffOpening N A γ ϱ (topDiff msg.cms) y W := by
  obtain ⟨hop, hA, hn, -⟩ := h
  refine ⟨?_, hu, hop, hn⟩
  rw [hA]
  exact fig2Comb_fig2Point y msg.cms

/-- PGL-Boot's knowledge soundness from relaxed outputs (Theorem 3, D.5). Let `S ⊆ C` with
`d < |S|` and `d ≥ 2`, and let the public digits satisfy `∑_j b^j x_j = x`. Suppose the verifier
accepts at every `y ∈ S^k` with relaxed outputs `W(y)` of bound `γ` and slack bound `ϱ`. Rewind
at `y, y'` with `y_i ≠ y'_i` and `‖y_i − y'_i‖_op ≤ Z`. Then the slack `σ(y) ∏_i ζ_i` is a unit,
the digit openings `w̄_j` open the `t_j`, and:

* at every `y'' ∈ S^k` the collision `relCollision W y y' y'' (W y'')` is `0` or a solution of
  `MSIS_{relCollBound k Z T ϱ γ}`;
* if every collision is `0`, the input accumulator has the relaxed witness
  `(∑_j b^j w̄_j, σ(y) ∏_i ζ_i)` in the homogenized relation with bound
  `relBootBound k Z T ϱ γ b` and slack bound `Z^k ϱ^{k+1}`. -/
theorem hboot_extract_rel {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R} (hSC : S ⊆ Ch.C)
    {d γ ϱ Z b : ℕ} (hd : 2 ≤ d) (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {g : Fin nG → MvPolynomial (Fin mRP ⊕ Fin m) R} {inp : HAccInst R κ mRP t}
    {xs : Fin (k + 1) → Fin mRP → R} (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    {msg : BootMsg R κ k} {W : (Fin k → R) → RelWit R m}
    (hacc : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      HBootAcceptsRel N A g d γ ϱ (b : R) inp xs msg y (W y))
    {y y' : Fin k → R} (hy : ∀ j, y j ∈ S) (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j)
    (hZ : ∀ j, N.opNorm (y j - y' j) ≤ Z) :
    IsUnit (relSlack W y y') ∧
      (∀ j, A *ᵥ bootExtract (fun y => (W y).w) y y' j = msg.cms j) ∧
      (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        relCollision W y y' y'' (W y'') = 0 ∨
          IsMSISSolution N A (relCollBound k Z Ch.T ϱ γ) (relCollision W y y' y'' (W y''))) ∧
      ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → relCollision W y y' y'' (W y'') = 0) →
        HAccRel N A g d (relBootBound k Z Ch.T ϱ γ b) (Z ^ k * ϱ ^ (k + 1)) inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract (fun y => (W y).w) y y' j,
            relSlack W y y'⟩) := by
  have hCy : ∀ j, y j ∈ Ch.C := fun j => hSC (hy j)
  have hCy' : ∀ j, y' j ∈ Ch.C := fun j => hSC (hy' j)
  have hz : ∀ j, IsUnit (y j - y' j) := fun j => Ch.isUnit_sub _ (hCy j) _ (hCy' j) (hne j)
  have haff : ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
      IsRelAffOpening N A γ ϱ (topDiff msg.cms) y'' (W y'') :=
    fun y'' hy'' => isRelAffOpening_of_hboot (hacc y'' hy'').2.1 (hacc y'' hy'').2.2
  have hw := haff y hy
  have hwj : ∀ j, IsRelAffOpening N A γ ϱ (topDiff msg.cms) (Function.update y j (y' j))
      (W (Function.update y j (y' j))) := fun j => haff _ (update_mem hy hy' j)
  have hE : ∀ j, A *ᵥ relExtract W y y' j = topDiff msg.cms j :=
    mulVec_relExtract hz hw.1 fun j => (hwj j).1
  have hopen : ∀ j, A *ᵥ bootExtract (fun y => (W y).w) y y' j = msg.cms j := fun j => by
    rw [bootExtract, mulVec_topSum]
    have h : (fun l => A *ᵥ rewindExtract (fun y => (W y).w) y y' l) = topDiff msg.cms :=
      funext hE
    rw [h, topSum_topDiff]
  refine ⟨isUnit_relSlack hz hw.2.1 fun j => (hwj j).2.1, hopen, fun y'' hy'' =>
    relCollision_spec (T := Ch.T) hz hZ hw hwj (fun j => Ch.opNorm_sub_le (hCy j) (hSC (hy'' j)))
      (haff y'' hy''), fun hzero => ?_⟩
  have hcons : ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
      (W y'').w = fig2Comb (fig2Point y'') (bootExtract (fun y => (W y).w) y y') :=
    fun y'' hy'' => by
      rw [fig2Comb_bootExtract]
      exact (relCollision_eq_zero_iff hz hw.2.1 (fun j => (hwj j).2.1)
        (haff y'' hy'').2.1).mp (hzero y'' hy'')
  have hS : ∀ a ∈ S, ∀ c ∈ S, a ≠ c → a - c ∈ nonZeroDivisors R := fun a ha c hc hac =>
    (Ch.isUnit_sub a (hSC ha) c (hSC hc) hac).mem_nonZeroDivisors
  obtain ⟨hA, he⟩ := hboot_sound (f := g) (inp := inp) (msg := msg) hS hd hcard hxs
    (hacc y hy).1 hopen fun y'' hy'' => by
      have h := (hacc y'' hy'').2.2.2.2.2
      rwa [hcons y'' hy''] at h
  refine ⟨opNorm_relSlack_le hZ hw.2.2.1 fun j => (hwj j).2.2.1, hA, ?_, he⟩
  rw [sum_pow_smul_bootExtract]
  refine (vecNorm_relSlack_smul_le (a := fun i => bootPoint (b : R) (k + 1) i.succ - y i)
    (α := fun i : Fin k => (∑ j ∈ range (i + 2), b ^ j) + Ch.T) hz hZ hw hwj fun i x => ?_).trans ?_
  · rw [sub_smul, bootPoint_succ_eq_natCast, add_mul]
    exact (N.vecNorm_sub_le _ _).trans (Nat.add_le_add (vecNorm_natCast_smul_le _ x)
      (vecNorm_smul_le_of_opNorm_le (Ch.opNorm_le _ (hCy i)) x))
  · rw [relBootBound, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, smul_eq_mul,
      add_comm (∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j)]

end Boot

end ProtogaLattice.Protocols
