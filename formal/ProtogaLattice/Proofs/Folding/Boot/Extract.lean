import ProtogaLattice.Proofs.Folding.SlackFold.Extract

/-!
# PGL-Boot: extraction by rewinding, with MSIS binding and explicit bounds

Paper: Theorem 3 (lines 719–725) and Appendix D.5 "Soundness" (lines 1395–1437), which runs
D.4's extractor (steps 2–7, lines 1255–1266) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. Conventions of
`Spec.Folding.Boot.Basic`: `k' = k + 1` digits `0, …, k`, challenges `y_1, …, y_k` (numbered `0, …, k − 1`)
and the point `(1, y_1, …, y_k)` (`fig2Point`).

With `y_0 = 1` the coefficients `L_j(1, y)` telescope. Abel summation writes
`∑_j L_j(v) u_j = ∑_j v_j (u_j − u_{j+1})` with `u_{k'} = 0` (`fig2Comb_eq_sum_topDiff`), so
Figure 3's output commitment is `(t_0 − t_1) + ∑_i y_i (t_{i+1} − t_{i+2})`
(`fig2Comb_fig2Point`). That is the affine shape of `Proofs.Folding.SlackFold.Extract`, with the differences
`t_l − t_{l+1}` (`topDiff`) in place of the inputs' commitments. Rewinding `y_i` changes the
coefficients of `t_{i+1}` and `t_{i+2}`, as D.4's step 2 says. So:

* `rewindExtract w y y'` gives `E_0, …, E_k` with `A E_l = t_l − t_{l+1}`. For `l ≥ 1`, `E_l` is
  D.4's `Δ_l` (step 3), and `E_0 = w*(y) − ∑_i y_i E_{i+1}`;
* `bootExtract` takes the partial sums `w̄_j = ∑_{l ≥ j} E_l` (`topSum`), which open the digit
  commitments `t_j` (`mulVec_bootExtract`): D.4's steps 4 and 5, and
  `w̄_0 = w* − ∑_{j ≥ 1} L_j(y) w̄_j` of step 6 (`bootExtract_zero`);
* the input witness is `w̄ = ∑_j b^j w̄_j` with slack `s = ∏_i (y_i − y'_i)`, D.4's `s_0 = s_1`.

Bounds (`vecNorm_bootExtract_le`). `w̄ = w*(y) + ∑_i (D_{i+1} − y_i) E_{i+1}` with
`D_l = ∑_{j ≤ l} b^j` the evaluation point of Section 5.3, so with `γ` the output bound,
`‖s w̄‖ ≤ γ_ext := (2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)` (`bootExtBound`) and
`‖s‖_op ≤ (2T)^k`. The candidate collision at a transcript `y''` is
`s (w*(y'') − ∑_j L_j(1, y'') w̄_j)` (`bootCollision`). It is `0` or a solution of
`MSIS_{2k'(2T)^{k'−1}γ}`.

`boot_extract` combines this with `boot_sound`: if every collision on the grid `S^k` is `0`, the
input accumulator has the relaxed witness `(w̄, s)` in `Ξ^acc_{γ_ext, (2T)^{k'−1}}`.

Theorem 3 states `ϱ = (2T)^{k'}` and `γ_ext = (k' − 1) γ (2T)^{k'} (2γ')` under
`MSIS_{2(k'−1)(2T)^{2k'} γ (2γ')}`. `bootExtract_le_theorem3` shows that these bound the values
here when `T, γ' ≥ 1`, `k' ≥ 2` and `∑_{j < k'} b^j ≤ 2T²γ'`. D.5's chain at line 1411 is not
valid as written. Its fourth line amounts to `2T ∑_{j=1}^{k'−1} b^j + 1 ≤ k' γ`, whose left side
grows like `b^{k'−1}` while `γ = (2T(k' − 1) + 1) b` grows linearly in `b`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m k : ℕ}

/-! ## Abel summation on `Fin (k + 1)` -/

/-- `u_j − u_{j+1}`, with `u_{k+1} = 0`. -/
def topDiff {M : Type*} [AddCommGroup M] (u : Fin (k + 1) → M) (j : Fin (k + 1)) : M :=
  u j - Fin.snoc (α := fun _ => M) u 0 j.succ

/-- The partial sums from the top, `∑_{l ≥ j} E_l`. -/
def topSum {M : Type*} [AddCommMonoid M] (E : Fin (k + 1) → M) (j : Fin (k + 1)) : M :=
  ∑ l ∈ univ.filter (j ≤ ·), E l

theorem topSum_castSucc {M : Type*} [AddCommMonoid M] (E : Fin (k + 1) → M) (i : Fin k) :
    topSum E i.castSucc = E i.castSucc + topSum E i.succ := by
  have h : univ.filter (i.castSucc ≤ ·) = insert i.castSucc (univ.filter (i.succ ≤ ·)) := by
    ext l
    simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.le_iff_val_le_val, Fin.ext_iff,
      Fin.val_castSucc, Fin.val_succ]
    omega
  rw [topSum, h, sum_insert (by simp [Fin.le_iff_val_le_val])]
  rfl

theorem topSum_last {M : Type*} [AddCommMonoid M] (E : Fin (k + 1) → M) :
    topSum E (Fin.last k) = E (Fin.last k) := by
  have h : univ.filter (Fin.last k ≤ ·) = {Fin.last k} := by
    ext l
    simp only [mem_filter, mem_univ, true_and, mem_singleton]
    exact ⟨fun h => le_antisymm (Fin.le_last l) h, fun h => h ▸ le_rfl⟩
  rw [topSum, h, sum_singleton]

/-- For the digits `j + 1 ≥ 1`, `∑_{l ≥ j + 1} E_l = ∑_{i ≥ j} E_{i+1}`: D.4's
`w̄_{j+1} = ∑_{i=j+1}^{k} Δ_i`. -/
theorem topSum_succ {M : Type*} [AddCommMonoid M] (E : Fin (k + 1) → M) (j : Fin k) :
    topSum E j.succ = ∑ i ∈ univ.filter (j ≤ ·), E i.succ := by
  rw [topSum, sum_filter, sum_filter, Fin.sum_univ_succ]
  simp [Fin.succ_le_succ_iff]

theorem topDiff_topSum {M : Type*} [AddCommGroup M] (E : Fin (k + 1) → M) :
    topDiff (topSum E) = E := by
  funext j
  induction j using Fin.lastCases with
  | last => rw [topDiff, Fin.succ_last, Fin.snoc_last, sub_zero, topSum_last]
  | cast i =>
    rw [topDiff, Fin.succ_castSucc, Fin.snoc_castSucc, topSum_castSucc, add_sub_cancel_right]

theorem topSum_topDiff {M : Type*} [AddCommGroup M] (u : Fin (k + 1) → M) :
    topSum (topDiff u) = u := by
  funext j
  induction j using Fin.reverseInduction with
  | last => rw [topSum_last, topDiff, Fin.succ_last, Fin.snoc_last, sub_zero]
  | cast i ih =>
    rw [topSum_castSucc, ih, topDiff, Fin.succ_castSucc, Fin.snoc_castSucc, sub_add_cancel]

theorem mulVec_topSum (A : Matrix (Fin κ) (Fin m) R) (E : Fin (k + 1) → Fin m → R)
    (j : Fin (k + 1)) : A *ᵥ topSum E j = topSum (fun l => A *ᵥ E l) j := by
  rw [topSum, topSum, Matrix.mulVec_sum]

/-- Abel summation: `∑_j L_j(v) u_j = ∑_j v_j (u_j − u_{j+1})`, with `L_0 = Y_0`,
`L_j = Y_j − Y_{j−1}` and `u_{k+1} = 0`. -/
theorem fig2Comb_eq_sum_topDiff {M : ℕ} (v : Fin (k + 1) → R) (u : Fin (k + 1) → Fin M → R) :
    fig2Comb v u = ∑ j, v j • topDiff u j := by
  have hsnoc : ∑ j : Fin (k + 1), v j • Fin.snoc (α := fun _ => Fin M → R) u 0 j.succ =
      ∑ i : Fin k, v i.castSucc • u i.succ := by
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.succ_castSucc, Fin.snoc_castSucc, Fin.succ_last, Fin.snoc_last, smul_zero,
      add_zero]
  rw [fig2Comb_eq_sum]
  simp only [topDiff, smul_sub, sum_sub_distrib, hsnoc]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ (fun j => v j • u j)]
  simp only [eval_lagrange_castSucc_zero, eval_lagrange_succ_castSucc, sub_smul, sum_sub_distrib]
  abel

/-- On Figure 3's slice, `∑_j L_j(1, y) u_j = (u_0 − u_1) + ∑_i y_i (u_{i+1} − u_{i+2})`. -/
theorem fig2Comb_fig2Point {M : ℕ} (y : Fin k → R) (u : Fin (k + 1) → Fin M → R) :
    fig2Comb (fig2Point y) u = topDiff u 0 + ∑ i, y i • topDiff u i.succ := by
  have h0 : fig2Point y 0 = 1 := rfl
  have hs : ∀ i, fig2Point y i.succ = y i := fun _ => rfl
  rw [fig2Comb_eq_sum_topDiff, Fin.sum_univ_succ]
  simp only [h0, hs, one_smul]

/-! ## The extractor -/

/-- PGL-Boot's verifier accepts the message `msg` and the output witness `w` at the challenge `y`
with output bound `γ`: the three checks pass, and `(w, 1)` lies in `Ξ^acc_{γ,1}` for the output
instance. -/
def BootAccepts {n mRP t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d γ : ℕ) (b : R) (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootMsg R κ k) (y : Fin k → R) (w : Fin m → R) :
    Prop :=
  bootChecks d b inp msg ∧ AccRel N A f γ 1 (bootVerifier inp xs msg y) ⟨w, 1⟩

/-- D.4's steps 3–6 for PGL-Boot: the digit openings `w̄_j = ∑_{l ≥ j} E_l`, where
`E = rewindExtract w y y'` opens the differences `t_l − t_{l+1}`. -/
noncomputable def bootExtract (w : (Fin k → R) → Fin m → R) (y y' : Fin k → R) :
    Fin (k + 1) → Fin m → R :=
  topSum (rewindExtract w y y')

/-- The candidate collision at the transcript `y''`: `s (w*(y'') − ∑_j L_j(1, y'') w̄_j)` with
`s = ∏_i (y_i − y'_i)`. -/
noncomputable def bootCollision (w : (Fin k → R) → Fin m → R) (y y' y'' : Fin k → R) :
    Fin m → R :=
  rewindSlack y y' • (w y'' - fig2Comb (fig2Point y'') (bootExtract w y y'))

/-- `γ_ext` for `k' = k + 1` digits, output bound `γ`, expansion factor `T` and base `b`:
`(2T)^k γ + (kT + ∑_{l=1}^{k} D_l)(2T)^{k−1}(2γ)` with `D_l = ∑_{j ≤ l} b^j`. -/
def bootExtBound (k T γ b : ℕ) : ℕ :=
  (2 * T) ^ k * γ + (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j) * (2 * T) ^ (k - 1) * (2 * γ)

theorem bootAccepts_isAffOpening {n mRP t d γ : ℕ} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {b : R}
    {inp : AccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R} {msg : BootMsg R κ k}
    {y : Fin k → R} {w : Fin m → R} (h : BootAccepts N A f d γ b inp xs msg y w) :
    IsAffOpening N A γ (topDiff msg.cms) y w := by
  obtain ⟨-, -, hA, hn, -⟩ := h
  rw [one_smul] at hn
  refine ⟨?_, hn⟩
  rw [hA]
  exact fig2Comb_fig2Point y msg.cms

/-- The digit openings open the digit commitments: `A w̄_j = t_j`. -/
theorem mulVec_bootExtract {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ}
    {t : Fin (k + 1) → Fin κ → R} {w : (Fin k → R) → Fin m → R} {y y' : Fin k → R}
    (hz : ∀ j, IsUnit (y j - y' j)) (hw : IsAffOpening N A γ (topDiff t) y (w y))
    (hwj : ∀ j, IsAffOpening N A γ (topDiff t) (Function.update y j (y' j))
      (w (Function.update y j (y' j)))) (j : Fin (k + 1)) :
    A *ᵥ bootExtract w y y' j = t j := by
  rw [bootExtract, mulVec_topSum]
  have h : (fun l => A *ᵥ rewindExtract w y y' l) = topDiff t :=
    funext (mulVec_rewindExtract hz hw hwj)
  rw [h, topSum_topDiff]

/-- The fold of the digit openings on the slice is the affine fold of `rewindExtract`. -/
theorem fig2Comb_bootExtract (w : (Fin k → R) → Fin m → R) (y y' y'' : Fin k → R) :
    fig2Comb (fig2Point y'') (bootExtract w y y') =
      rewindExtract w y y' 0 + ∑ i, y'' i • rewindExtract w y y' i.succ := by
  rw [fig2Comb_fig2Point, bootExtract, topDiff_topSum]

/-- D.4's step 6: `w̄_0 = w*(y) − ∑_{j ≥ 1} L_j(1, y) w̄_j`. -/
theorem bootExtract_zero (w : (Fin k → R) → Fin m → R) (y y' : Fin k → R) :
    bootExtract w y y' 0 =
      w y - ∑ j : Fin k, eval (fig2Point y) (lagrange R (k + 1) j.succ.castSucc) •
        bootExtract w y y' j.succ := by
  have h1 := fig2Comb_bootExtract w y y' y
  have h2 : rewindExtract w y y' 0 + ∑ i, y i • rewindExtract w y y' i.succ = w y :=
    sub_add_cancel _ _
  have h0 : fig2Point y 0 = 1 := rfl
  rw [h2, fig2Comb_eq_sum, Fin.sum_univ_succ, eval_lagrange_castSucc_zero, h0, one_smul] at h1
  rw [eq_sub_iff_add_eq]
  exact h1

/-- The extractor inverts an honest fold of digits: if `w(y'') = ∑_j L_j(1, y'') u_j` for every
`y''`, then `bootExtract w y y' = u` whenever every `y_i − y'_i` is a unit. -/
theorem bootExtract_of_fig2Comb {w : (Fin k → R) → Fin m → R} {u : Fin (k + 1) → Fin m → R}
    {y y' : Fin k → R} (hz : ∀ j, IsUnit (y j - y' j))
    (hw : ∀ y'' : Fin k → R, w y'' = fig2Comb (fig2Point y'') u) : bootExtract w y y' = u := by
  rw [bootExtract, rewindExtract_of_affine (u := topDiff u) hz fun y'' => by
    rw [hw, fig2Comb_fig2Point], topSum_topDiff]

/-- D.4's form of the digit openings, with `c_j = L_{j+1}(1, y)`: `w̄_{j+1} = ∑_{i ≥ j} Δ_i` and
`w̄_0 = w*(y) − ∑_j c_j w̄_{j+1}`, is `bootExtract`. -/
theorem cons_sum_filter_eq_bootExtract (w : (Fin k → R) → Fin m → R) (y y' c : Fin k → R)
    (hc : ∀ j, c j = eval (fig2Point y) (lagrange R (k + 1) j.succ.castSucc)) :
    (Fin.cons (w y - ∑ j : Fin k, c j • ∑ i ∈ univ.filter (j ≤ ·), rewindOpening w y y' i)
        fun j => ∑ i ∈ univ.filter (j ≤ ·), rewindOpening w y y' i : Fin (k + 1) → Fin m → R) =
      bootExtract w y y' := by
  have hsucc : ∀ j : Fin k,
      bootExtract w y y' j.succ = ∑ i ∈ univ.filter (j ≤ ·), rewindOpening w y y' i := fun j => by
    rw [bootExtract, topSum_succ]
    rfl
  funext j
  induction j using Fin.cases with
  | zero =>
    rw [bootExtract_zero]
    show w y - _ = w y - _
    congr 1
    exact sum_congr rfl fun j _ => by rw [hsucc j, hc j]
  | succ j => exact (hsucc j).symm

theorem bootCollision_eq (w : (Fin k → R) → Fin m → R) (y y' y'' : Fin k → R) :
    bootCollision w y y' y'' = rewindCollision w y y' y'' (w y'') := by
  rw [bootCollision, fig2Comb_bootExtract]
  rfl

/-- `∑_j b^j w̄_j = w*(y) + ∑_i (D_{i+1} − y_i) E_{i+1}`, with `D` Section 5.3's evaluation
point. -/
theorem sum_pow_smul_bootExtract (b : R) (w : (Fin k → R) → Fin m → R) (y y' : Fin k → R) :
    ∑ j : Fin (k + 1), b ^ (j : ℕ) • bootExtract w y y' j =
      w y + ∑ i, (bootPoint b (k + 1) i.succ - y i) • rewindOpening w y y' i := by
  have h1 : ∑ j : Fin (k + 1), b ^ (j : ℕ) • bootExtract w y y' j =
      fig2Comb (bootPoint b (k + 1)) (bootExtract w y y') := by
    rw [fig2Comb_eq_sum]
    simp only [eval_bootPoint_lagrange]
  have h0 : bootPoint b (k + 1) 0 = 1 := by simp [bootPoint]
  rw [h1, fig2Comb_eq_sum_topDiff, bootExtract, topDiff_topSum, Fin.sum_univ_succ, h0, one_smul]
  show w y - ∑ j, y j • rewindOpening w y y' j +
      ∑ i, bootPoint b (k + 1) i.succ • rewindOpening w y y' i = _
  simp only [sub_smul, sum_sub_distrib]
  abel

theorem bootPoint_succ_eq_natCast (b : ℕ) (i : Fin k) :
    bootPoint (b : R) (k + 1) i.succ = ((∑ j ∈ range (i + 2), b ^ j : ℕ) : R) := by
  simp [bootPoint, Fin.val_succ]

/-- PGL-Boot's extracted bound: `‖s ∑_j b^j w̄_j‖ ≤ γ_ext` (`bootExtBound`) with
`s = ∏_i (y_i − y'_i)`. -/
theorem vecNorm_bootExtract_le {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {γ b : ℕ} {t : Fin (k + 1) → Fin κ → R}
    {w : (Fin k → R) → Fin m → R} {y y' : Fin k → R} (hy : ∀ j, y j ∈ Ch.C)
    (hy' : ∀ j, y' j ∈ Ch.C) (hne : ∀ j, y j ≠ y' j) (hw : IsAffOpening N A γ (topDiff t) y (w y))
    (hwj : ∀ j, IsAffOpening N A γ (topDiff t) (Function.update y j (y' j))
      (w (Function.update y j (y' j)))) :
    N.vecNorm (rewindSlack y y' • ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j) ≤
      bootExtBound k Ch.T γ b := by
  have hz : ∀ j, IsUnit (y j - y' j) := fun j => Ch.isUnit_sub _ (hy j) _ (hy' j) (hne j)
  rw [sum_pow_smul_bootExtract, rewindSlack]
  refine (vecNorm_prod_smul_le (T := 2 * Ch.T) (B := 2 * γ)
    (α := fun i : Fin k => (∑ j ∈ range (i + 2), b ^ j) + Ch.T)
    (fun j _ => Ch.opNorm_sub_le (hy j) (hy' j)) (fun j _ => smul_rewindOpening (hz j))
    (fun j _ => (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := (hwj j).2; omega))
    (fun i _ x => ?_) (w y)).trans ?_
  · rw [sub_smul, bootPoint_succ_eq_natCast, add_mul]
    exact (N.vecNorm_sub_le _ _).trans (Nat.add_le_add (vecNorm_natCast_smul_le _ x)
      (vecNorm_smul_le_of_opNorm_le (Ch.opNorm_le _ (hy i)) x))
  · simp only [card_univ, Fintype.card_fin, sum_add_distrib, sum_const, smul_eq_mul, bootExtBound]
    have h := Nat.mul_le_mul_left ((2 * Ch.T) ^ k) hw.2
    rw [add_comm (∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j)]
    omega

/-- PGL-Boot knowledge soundness without probability (Theorem 3; D.5 "Soundness"). Let `S` be a
subset of the challenge set `C` with `d < |S|`, let `d ≥ 2` and `deg f_i ≤ d`, and let the public
digits satisfy `∑_j b^j x_j = x`. Suppose the verifier accepts the message `msg` at every
`y ∈ S^k`, with output witnesses `w*(y)` of slack `1` in `Ξ^acc_{γ,1}`. Rewind at `y, y' ∈ S^k`
with `y_i ≠ y'_i`. Then `s = ∏_i (y_i − y'_i)` is a unit, the digit openings satisfy
`A w̄_j = t_j`, and:

* at every `y'' ∈ S^k` the collision `bootCollision w y y' y''` is `0` or a solution of
  `MSIS_{2k'(2T)^{k'−1}γ}`;
* if every collision is `0`, the input accumulator has the relaxed witness
  `(∑_j b^j w̄_j, s)` in `Ξ^acc_{γ_ext, (2T)^{k'−1}}`, with `γ_ext = bootExtBound k T γ b` and
  `w̄ = bootExtract w y y'`. -/
theorem boot_extract {n mRP t d γ b : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) (hd : 2 ≤ d) (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    {inp : AccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R}
    (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x) {msg : BootMsg R κ k}
    {w : (Fin k → R) → Fin m → R}
    (hacc : ∀ y : Fin k → R, (∀ j, y j ∈ S) → BootAccepts N A f d γ (b : R) inp xs msg y (w y))
    {y y' : Fin k → R} (hy : ∀ j, y j ∈ S) (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, A *ᵥ bootExtract w y y' j = msg.cms j) ∧
      (∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        bootCollision w y y' y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ) (bootCollision w y y' y'')) ∧
      ((∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) → bootCollision w y y' y'' = 0) →
        AccRel N A f (bootExtBound k Ch.T γ b) ((2 * Ch.T) ^ k) inp
          ⟨∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • bootExtract w y y' j, rewindSlack y y'⟩) := by
  have hCy : ∀ j, y j ∈ Ch.C := fun j => hSC (hy j)
  have hCy' : ∀ j, y' j ∈ Ch.C := fun j => hSC (hy' j)
  have hz : ∀ j, IsUnit (y j - y' j) := fun j => Ch.isUnit_sub _ (hCy j) _ (hCy' j) (hne j)
  have haff : ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
      IsAffOpening N A γ (topDiff msg.cms) y'' (w y'') :=
    fun y'' hy'' => bootAccepts_isAffOpening (hacc y'' hy'')
  have hw := haff y hy
  have hwj : ∀ j, IsAffOpening N A γ (topDiff msg.cms) (Function.update y j (y' j))
      (w (Function.update y j (y' j))) := fun j => haff _ (update_mem hy hy' j)
  have hopen : ∀ j, A *ᵥ bootExtract w y y' j = msg.cms j := mulVec_bootExtract (w := w) hz hw hwj
  refine ⟨IsUnit.prod_iff.mpr fun j _ => hz j, hopen, fun y'' hy'' => ?_, fun hzero => ?_⟩
  · rw [bootCollision_eq]
    exact rewindCollision_spec (w := w) Ch hCy hCy' hne hw hwj (fun j => hSC (hy'' j))
      (haff y'' hy'')
  have hcons : ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
      w y'' = fig2Comb (fig2Point y'') (bootExtract w y y') := fun y'' hy'' => by
    have h := hzero y'' hy''
    rw [bootCollision_eq, rewindCollision_eq_zero_iff (w := w) hz] at h
    rw [fig2Comb_bootExtract]
    exact h
  have hS : ∀ a ∈ S, ∀ c ∈ S, a ≠ c → a - c ∈ nonZeroDivisors R := fun a ha c hc hac =>
    (Ch.isUnit_sub a (hSC ha) c (hSC hc) hac).mem_nonZeroDivisors
  obtain ⟨hA, he⟩ := boot_sound (inp := inp) (msg := msg) hS hd hcard hdeg hxs (hacc y hy).1 hopen
    fun y'' hy'' => by
      have h := (hacc y'' hy'').2.2.2.2
      rwa [hcons y'' hy''] at h
  have hs : N.opNorm (rewindSlack y y') ≤ (2 * Ch.T) ^ k := by
    have h := opNorm_prod_le_pow (N := N) (s := univ) (z := fun j => y j - y' j) (T := 2 * Ch.T)
      fun j _ => Ch.opNorm_sub_le (hCy j) (hCy' j)
    rwa [card_univ, Fintype.card_fin] at h
  exact ⟨hs, hA, vecNorm_bootExtract_le (w := w) Ch hCy hCy' hne hw hwj, he⟩

/-! ## Comparison with Theorem 3 -/

/-- Theorem 3 (lines 719–725) with `k' = k + 1`: its slack `(2T)^{k'}`, its
`γ_ext = (k' − 1) γ (2T)^{k'} (2γ')` and its MSIS bound `2(k' − 1)(2T)^{2k'} γ (2γ')` are at
least the slack `(2T)^k`, the bound `bootExtBound` and the MSIS bound `2k'(2T)^k γ` of
`boot_extract`, when `T, γ' ≥ 1`, `k' ≥ 2` and `∑_{j < k'} b^j ≤ 2T²γ'`. -/
theorem bootExtract_le_theorem3 {k T γ γ' b : ℕ} (hk : 1 ≤ k) (hT : 1 ≤ T) (hγ' : 1 ≤ γ')
    (hb : ∑ j ∈ range (k + 1), b ^ j ≤ 2 * T ^ 2 * γ') :
    (2 * T) ^ k ≤ (2 * T) ^ (k + 1) ∧
      bootExtBound k T γ b ≤ k * γ * (2 * T) ^ (k + 1) * (2 * γ') ∧
      2 * (k + 1) * (2 * T) ^ k * γ ≤ 2 * k * (2 * T) ^ (2 * (k + 1)) * γ * (2 * γ') := by
  have hP : (2 * T) ^ k = 2 * T * (2 * T) ^ (k - 1) := by
    rw [← pow_succ']
    congr 1
    omega
  set P := (2 * T) ^ (k - 1) with hPdef
  have hP1 : 1 ≤ P := Nat.one_le_pow _ _ (by omega)
  refine ⟨Nat.pow_le_pow_right (by omega) (by omega), ?_, ?_⟩
  · have hsum : ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j ≤ k * (2 * T ^ 2 * γ') := by
      calc ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j ≤ ∑ _i : Fin k, ∑ j ∈ range (k + 1), b ^ j :=
            sum_le_sum fun i _ => sum_le_sum_of_subset (range_subset_range.mpr (by omega))
        _ ≤ ∑ _i : Fin k, 2 * T ^ 2 * γ' := sum_le_sum fun _ _ => hb
        _ = k * (2 * T ^ 2 * γ') := by simp
    have hlin : 2 * T + 2 * (k * T) ≤ 4 * (k * T ^ 2 * γ') := by
      have h1 : T ≤ k * T ^ 2 * γ' := by
        calc T = 1 * T * 1 * 1 := by ring
          _ ≤ k * T * T * γ' := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul hk le_rfl) hT) hγ'
          _ = k * T ^ 2 * γ' := by ring
      have h2 : k * T ≤ k * T ^ 2 * γ' := by
        calc k * T = k * T * 1 * 1 := by ring
          _ ≤ k * T * T * γ' := Nat.mul_le_mul (Nat.mul_le_mul le_rfl hT) hγ'
          _ = k * T ^ 2 * γ' := by ring
      omega
    have hkey : 2 * T + 2 * (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j) ≤
        8 * (k * T ^ 2 * γ') := by
      have : 2 * (k * (2 * T ^ 2 * γ')) = 4 * (k * T ^ 2 * γ') := by ring
      omega
    calc bootExtBound k T γ b
        = P * γ * (2 * T + 2 * (k * T + ∑ i : Fin k, ∑ j ∈ range (i + 2), b ^ j)) := by
          rw [bootExtBound, hP]
          ring
      _ ≤ P * γ * (8 * (k * T ^ 2 * γ')) := Nat.mul_le_mul_left _ hkey
      _ = k * γ * (2 * T) ^ (k + 1) * (2 * γ') := by
          have hP2 : (2 * T) ^ (k + 1) = 2 * T * (2 * T * P) := by
            rw [pow_succ, hP]
            ring
          rw [hP2]
          ring
  · have h4 : 4 ≤ (2 * T) ^ (k + 2) :=
      calc 4 = 2 ^ 2 := by norm_num
        _ ≤ 2 ^ (k + 2) := Nat.pow_le_pow_right (by norm_num) (by omega)
        _ ≤ (2 * T) ^ (k + 2) := Nat.pow_le_pow_left (by omega) _
    have hsplit : (2 * T) ^ (2 * (k + 1)) = (2 * T) ^ k * (2 * T) ^ (k + 2) := by
      rw [← pow_add]
      congr 1
      ring
    rw [hsplit]
    have hQ := Nat.mul_le_mul_left ((2 * T) ^ k * γ) h4
    have hkk : 2 * (k + 1) ≤ 2 * k * 4 * 2 := by omega
    calc 2 * (k + 1) * (2 * T) ^ k * γ = 2 * (k + 1) * ((2 * T) ^ k * γ) := by ring
      _ ≤ 2 * k * 4 * 2 * ((2 * T) ^ k * γ) := Nat.mul_le_mul_right _ hkk
      _ = 2 * k * 2 * ((2 * T) ^ k * γ * 4) := by ring
      _ ≤ 2 * k * 2 * ((2 * T) ^ k * γ * (2 * T) ^ (k + 2)) := Nat.mul_le_mul_left _ (by
          have := Nat.mul_le_mul_left ((2 * T) ^ k * γ) h4
          linarith)
      _ ≤ 2 * k * ((2 * T) ^ k * (2 * T) ^ (k + 2)) * γ * (2 * γ') := by
          have : 2 * k * 2 * ((2 * T) ^ k * γ * (2 * T) ^ (k + 2)) =
              2 * k * ((2 * T) ^ k * (2 * T) ^ (k + 2)) * γ * 2 := by ring
          rw [this]
          exact Nat.mul_le_mul_left _ (by omega)

end ProtogaLattice.Protocols
