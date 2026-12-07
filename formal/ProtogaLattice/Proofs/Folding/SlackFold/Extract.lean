import ProtogaLattice.Spec.Folding.SlackFold.Basic

/-!
# DR-001 item 7: extraction by rewinding, with MSIS binding and explicit bounds

Decision record: `paper/decisions/DR-001-homogenized-fold.md`, item 7. Paper: Section 2.7
(relaxed binding, lines 236–238), Definition 6 (lines 326–330) and Appendix D.4's extractor
(lines 1243–1333) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

The generic part is a fold whose output commitment is affine in the challenge tuple `c`,
`t*(c) = t_0 + ∑_j c_j t_j`, with output witnesses `w(c)` of norm at most `γ`
(`IsAffOpening`). DR-001's fold has this shape, and so has PGL-Boot's after Abel summation
(`Proofs.Folding.Boot.Extract`). Fix `c` and `c'` in the challenge set with `c_j ≠ c'_j` for every `j`,
and write `c[j ↦ c'_j]` for the tuple that differs from `c` in coordinate `j` only.

* `rewindOpening`: `z_j = c_j − c'_j` is a unit, and `w̄_j = z_j⁻¹ (w(c) − w(c[j ↦ c'_j]))` opens
  `t_j` with `‖z_j w̄_j‖ ≤ 2γ` (`mulVec_rewindExtract`, `vecNorm_smul_rewindExtract_succ_le`).
* `rewindExtract` puts the accumulator first: `w̄_0 = w(c) − ∑_j c_j w̄_j` opens `t_0`. With the
  slack `s = ∏_j z_j` (`rewindSlack`), `‖s‖_op ≤ (2T)^k` and `‖s w̄_0‖ ≤ (k + 1)(2T)^k γ`
  (`vecNorm_rewindSlack_smul_le`).
* Consistency by binding (`rewindCollision_spec`): for every other output `w''` at a tuple `c''`
  of the challenge set, the collision `s (w'' − w̄_0 − ∑_j c''_j w̄_j)` (`rewindCollision`),
  computed from the transcripts, is `0` or a solution of `MSIS_{2(k+1)(2T)^k γ}`. It is `0` exactly
  when `w'' = w̄_0 + ∑_j c''_j w̄_j` (`rewindCollision_eq_zero_iff`). The tuples may come from
  different `δ, α`, since `t*` depends on `c` only.

`hfold_extract` combines this with `hfold_sound`. Suppose DR-001's verifier accepts at every
challenge of a grid `S × S × S^k`, with `S` a large enough subset of the challenge set and output
witnesses of slack `1` in the homogenized relation with bound `γ`. At every transcript of the grid
the collision `hfoldCollision` is `0` or a solution of `MSIS_{2(k+1)(2T)^k γ}`. If all of them are
`0`, every fresh input has the relaxed witness `(w̄_j, z_j)` in `Ξ^fold_{2γ, 2T}`, and the
accumulator has the relaxed witness `(w̄_0, s)` in the homogenized relation with bound
`(k + 1)(2T)^k γ` and `ϱ = (2T)^k`. Every extracted slack is a unit (ERR-PGL-012's fixed reading).
The break is a vector computed from the transcripts, never `∃ v, IsMSISSolution N A β v`: for a
compressing `A` such solutions exist by pigeonhole, and MSIS hardness is about finding one.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m : ℕ}

/-! ## Norm bounds -/

theorem vecNorm_add_le {N : NormModel R} {ι : Type*} [Fintype ι] (u v : ι → R) :
    N.vecNorm (u + v) ≤ N.vecNorm u + N.vecNorm v :=
  N.vecNorm_le_iff.mpr fun i =>
    (N.norm_add_le (u i) (v i)).trans (add_le_add (N.norm_le_vecNorm u i) (N.norm_le_vecNorm v i))

theorem vecNorm_sum_le {N : NormModel R} {ι α : Type*} [Fintype ι] (s : Finset α)
    (v : α → ι → R) : N.vecNorm (∑ a ∈ s, v a) ≤ ∑ a ∈ s, N.vecNorm (v a) :=
  N.vecNorm_le_iff.mpr fun i => by
    rw [Finset.sum_apply]
    exact (N.norm_sum_le s fun a => v a i).trans (sum_le_sum fun a _ => N.norm_le_vecNorm (v a) i)

/-- `‖n x‖ ≤ n ‖x‖` for a natural number `n`. -/
theorem vecNorm_natCast_smul_le {N : NormModel R} {ι : Type*} [Fintype ι] (n : ℕ) (x : ι → R) :
    N.vecNorm ((n : R) • x) ≤ n * N.vecNorm x := by
  induction n with
  | zero => exact N.vecNorm_le_iff.mpr fun i => by simp [N.norm_zero]
  | succ n ih =>
    rw [Nat.cast_succ, add_smul, one_smul, Nat.succ_mul]
    exact (vecNorm_add_le _ _).trans (Nat.add_le_add_right ih _)

/-- `‖∏_{a ∈ s} z_a‖_op ≤ T^{|s|}` when every factor has operator norm at most `T`. -/
theorem opNorm_prod_le_pow {N : NormModel R} {α : Type*} {s : Finset α} {z : α → R} {T : ℕ}
    (hz : ∀ a ∈ s, N.opNorm (z a) ≤ T) : N.opNorm (∏ a ∈ s, z a) ≤ T ^ s.card := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using N.opNorm_one_le
  | insert a s ha ih =>
    rw [prod_insert ha, card_insert_of_notMem ha, pow_succ']
    exact (N.opNorm_mul_le _ _).trans (Nat.mul_le_mul (hz a (mem_insert_self a s))
      (ih fun b hb => hz b (mem_insert_of_mem hb)))

/-- The norm bound behind every extraction bound. Let `z_i w̄_i = Δ_i` with `‖z_i‖_op ≤ T` and
`‖Δ_i‖ ≤ B` for `i ∈ I`, and let `a_i` scale norms by at most `α_i`. Then
`‖(∏_{i ∈ I} z_i)(w + ∑_{i ∈ I} a_i w̄_i)‖ ≤ T^{|I|} ‖w‖ + (∑_{i ∈ I} α_i) T^{|I| − 1} B`, because
`(∏_{l ∈ I} z_l) w̄_i = (∏_{l ∈ I, l ≠ i} z_l) Δ_i`. -/
theorem vecNorm_prod_smul_le {N : NormModel R} {ι : Type*} [DecidableEq ι] {T B : ℕ}
    {I : Finset ι} {z : ι → R} (hz : ∀ i ∈ I, N.opNorm (z i) ≤ T) {wbar Δ : ι → Fin m → R}
    (hzw : ∀ i ∈ I, z i • wbar i = Δ i) (hΔ : ∀ i ∈ I, N.vecNorm (Δ i) ≤ B) {a : ι → R}
    {α : ι → ℕ} (ha : ∀ i ∈ I, ∀ x : Fin m → R, N.vecNorm (a i • x) ≤ α i * N.vecNorm x)
    (w : Fin m → R) :
    N.vecNorm ((∏ i ∈ I, z i) • (w + ∑ i ∈ I, a i • wbar i)) ≤
      T ^ I.card * N.vecNorm w + (∑ i ∈ I, α i) * T ^ (I.card - 1) * B := by
  have hterm : ∀ i ∈ I,
      (∏ l ∈ I, z l) • (a i • wbar i) = a i • ((∏ l ∈ I.erase i, z l) • Δ i) := fun i hi => by
    rw [← hzw i hi, ← mul_prod_erase I z hi, smul_smul, smul_smul, smul_smul]
    congr 1
    ring
  rw [smul_add, Finset.smul_sum, Finset.sum_congr rfl hterm]
  refine (vecNorm_add_le _ _).trans (add_le_add ?_ ?_)
  · exact (N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul_right _ (opNorm_prod_le_pow hz))
  · refine (vecNorm_sum_le _ _).trans ?_
    rw [Finset.sum_mul, Finset.sum_mul]
    refine Finset.sum_le_sum fun i hi => (ha i hi _).trans ?_
    rw [mul_assoc]
    refine Nat.mul_le_mul_left _ ((N.vecNorm_smul_le _ _).trans (Nat.mul_le_mul ?_ (hΔ i hi)))
    rw [← card_erase_of_mem hi]
    exact opNorm_prod_le_pow fun l hl => hz l (mem_of_mem_erase hl)

theorem vecNorm_smul_le_of_opNorm_le {N : NormModel R} {a : R} {T : ℕ} (ha : N.opNorm a ≤ T)
    (x : Fin m → R) : N.vecNorm (a • x) ≤ T * N.vecNorm x :=
  (N.vecNorm_smul_le a x).trans (Nat.mul_le_mul_right _ ha)

/-- `k T (2T)^{k−1} · 2 = k (2T)^k`. -/
theorem mul_mul_two_pow_pred (k T : ℕ) : k * T * (2 * T) ^ (k - 1) * 2 = k * (2 * T) ^ k := by
  cases k with
  | zero => simp
  | succ k => rw [Nat.add_sub_cancel, pow_succ]; ring

/-- A nonzero kernel vector `v` scaled by a unit `s`, with `‖s v‖ ≤ β`, is an `MSIS_β`
solution. -/
theorem isMSISSolution_unit_smul {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {β : ℕ} {s : R}
    (hs : IsUnit s) {v : Fin m → R} (hv : v ≠ 0) (hA : A *ᵥ v = 0)
    (hn : N.vecNorm (s • v) ≤ β) : IsMSISSolution N A β (s • v) :=
  ⟨fun h => hv (hs.smul_eq_zero.mp h), by rw [Matrix.mulVec_smul, hA, smul_zero], hn⟩

/-! ## The rewinding extractor for an affine fold -/

variable {k : ℕ}

/-- An output of a fold whose commitment is affine in the challenges: `w` opens
`t_0 + ∑_j c_j t_j` and has norm at most `γ`. The commitments are numbered `0, …, k`, the
accumulator first. -/
def IsAffOpening (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R) (γ : ℕ)
    (t : Fin (k + 1) → Fin κ → R) (c : Fin k → R) (w : Fin m → R) : Prop :=
  A *ᵥ w = t 0 + ∑ j, c j • t j.succ ∧ N.vecNorm w ≤ γ

/-- DR-001 item 7's fresh opening from rewinding coordinate `j`:
`w̄_j = (c_j − c'_j)⁻¹ (w(c) − w(c[j ↦ c'_j]))`, with `Ring.inverse` the inverse of a unit. -/
noncomputable def rewindOpening (w : (Fin k → R) → Fin m → R) (c c' : Fin k → R) (j : Fin k) :
    Fin m → R :=
  Ring.inverse (c j - c' j) • (w c - w (Function.update c j (c' j)))

/-- The extracted openings, accumulator first: `w̄_0 = w(c) − ∑_j c_j w̄_j`, then the
`rewindOpening`s. -/
noncomputable def rewindExtract (w : (Fin k → R) → Fin m → R) (c c' : Fin k → R) :
    Fin (k + 1) → Fin m → R :=
  Fin.cons (w c - ∑ j, c j • rewindOpening w c c' j) (rewindOpening w c c')

/-- The accumulator's slack `s = ∏_j (c_j − c'_j)`. -/
def rewindSlack (c c' : Fin k → R) : R :=
  ∏ j, (c j - c' j)

/-- Only coordinate `j` changes: `∑_i c_i t_i − ∑_i c[j ↦ x]_i t_i = (c_j − x) t_j`. -/
theorem sum_smul_sub_sum_update_smul {M : Type*} [AddCommGroup M] [Module R M] (c : Fin k → R)
    (j : Fin k) (x : R) (t : Fin k → M) :
    ∑ i, c i • t i - ∑ i, Function.update c j x i • t i = (c j - x) • t j := by
  rw [← sum_sub_distrib, sum_eq_single j (fun i _ hij => by
    rw [Function.update_of_ne hij, sub_self]) (fun h => absurd (mem_univ j) h),
    Function.update_self, sub_smul]

theorem update_mem {α : Type*} {S : Finset α} {c c' : Fin k → α} (hc : ∀ j, c j ∈ S)
    (hc' : ∀ j, c' j ∈ S) (j i : Fin k) : Function.update c j (c' j) i ∈ S := by
  rcases eq_or_ne i j with rfl | hij
  · rw [Function.update_self]
    exact hc' i
  · rw [Function.update_of_ne hij]
    exact hc i

theorem smul_rewindOpening {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R} {j : Fin k}
    (hz : IsUnit (c j - c' j)) :
    (c j - c' j) • rewindOpening w c c' j = w c - w (Function.update c j (c' j)) := by
  rw [rewindOpening, smul_smul, Ring.mul_inverse_cancel _ hz, one_smul]

/-- The extracted openings open the input commitments: `A w̄_j = t_j` for every `j`. -/
theorem mulVec_rewindExtract {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ}
    {t : Fin (k + 1) → Fin κ → R} {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R}
    (hz : ∀ j, IsUnit (c j - c' j)) (hw : IsAffOpening N A γ t c (w c))
    (hwj : ∀ j, IsAffOpening N A γ t (Function.update c j (c' j))
      (w (Function.update c j (c' j)))) (j : Fin (k + 1)) :
    A *ᵥ rewindExtract w c c' j = t j := by
  have hfresh : ∀ j, A *ᵥ rewindOpening w c c' j = t j.succ := fun j => by
    rw [rewindOpening, Matrix.mulVec_smul, Matrix.mulVec_sub, hw.1, (hwj j).1,
      add_sub_add_left_eq_sub, sum_smul_sub_sum_update_smul, smul_smul,
      Ring.inverse_mul_cancel _ (hz j), one_smul]
  induction j using Fin.cases with
  | zero =>
    show A *ᵥ (w c - ∑ j, c j • rewindOpening w c c' j) = t 0
    rw [Matrix.mulVec_sub, mulVec_sum_smul, hw.1]
    simp only [hfresh, add_sub_cancel_right]
  | succ j => exact hfresh j

/-- The extractor inverts an honest affine fold: if `w(c'') = u_0 + ∑_j c''_j u_j` for every
`c''`, then `rewindExtract w c c' = u` whenever every `c_j − c'_j` is a unit. -/
theorem rewindExtract_of_affine {w : (Fin k → R) → Fin m → R} {u : Fin (k + 1) → Fin m → R}
    {c c' : Fin k → R} (hz : ∀ j, IsUnit (c j - c' j))
    (hw : ∀ c'' : Fin k → R, w c'' = u 0 + ∑ j, c'' j • u j.succ) :
    rewindExtract w c c' = u := by
  have hopen : ∀ j, rewindOpening w c c' j = u j.succ := fun j => by
    rw [rewindOpening, hw, hw, add_sub_add_left_eq_sub, sum_smul_sub_sum_update_smul, smul_smul,
      Ring.inverse_mul_cancel _ (hz j), one_smul]
  funext j
  induction j using Fin.cases with
  | zero =>
    show w c - ∑ j, c j • rewindOpening w c c' j = u 0
    simp only [hopen, hw, add_sub_cancel_right]
  | succ j => exact hopen j

/-- Each fresh relaxed opening has `‖(c_j − c'_j) w̄_j‖ = ‖w(c) − w(c[j ↦ c'_j])‖ ≤ 2γ`. -/
theorem vecNorm_smul_rewindExtract_succ_le {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {γ : ℕ} {t : Fin (k + 1) → Fin κ → R} {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R}
    {j : Fin k} (hz : IsUnit (c j - c' j)) (hw : IsAffOpening N A γ t c (w c))
    (hwj : IsAffOpening N A γ t (Function.update c j (c' j)) (w (Function.update c j (c' j)))) :
    N.vecNorm ((c j - c' j) • rewindExtract w c c' j.succ) ≤ 2 * γ := by
  show N.vecNorm ((c j - c' j) • rewindOpening w c c' j) ≤ 2 * γ
  rw [smul_rewindOpening hz]
  exact (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := hwj.2; omega)

/-- The accumulator's relaxed opening: `‖s w̄_0‖ ≤ (k + 1)(2T)^k γ` with `s = ∏_j (c_j − c'_j)`,
since `s w̄_0 = s w(c) − ∑_j c_j (∏_{l ≠ j} z_l)(w(c) − w(c[j ↦ c'_j]))`. -/
theorem vecNorm_rewindSlack_smul_le {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ} {t : Fin (k + 1) → Fin κ → R}
    {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R} (hc : ∀ j, c j ∈ Ch.C)
    (hc' : ∀ j, c' j ∈ Ch.C) (hne : ∀ j, c j ≠ c' j) (hw : IsAffOpening N A γ t c (w c))
    (hwj : ∀ j, IsAffOpening N A γ t (Function.update c j (c' j))
      (w (Function.update c j (c' j)))) :
    N.vecNorm (rewindSlack c c' • rewindExtract w c c' 0) ≤ (k + 1) * (2 * Ch.T) ^ k * γ := by
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hc j) _ (hc' j) (hne j)
  have h0 : rewindExtract w c c' 0 = w c + ∑ j, (-c j) • rewindOpening w c c' j := by
    simp only [neg_smul, sum_neg_distrib, ← sub_eq_add_neg]
    rfl
  rw [h0, rewindSlack]
  refine (vecNorm_prod_smul_le (T := 2 * Ch.T) (B := 2 * γ) (α := fun _ => Ch.T)
    (fun j _ => Ch.opNorm_sub_le (hc j) (hc' j)) (fun j _ => smul_rewindOpening (hz j))
    (fun j _ => (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := (hwj j).2; omega))
    (fun j _ x => vecNorm_smul_le_of_opNorm_le (by rw [N.opNorm_neg]; exact Ch.opNorm_le _ (hc j))
      x) (w c)).trans ?_
  simp only [card_univ, Fintype.card_fin, sum_const, smul_eq_mul]
  have := mul_mul_two_pow_pred k Ch.T
  have h2 := Nat.mul_le_mul_left ((2 * Ch.T) ^ k) hw.2
  nlinarith

/-- The candidate collision for an output `w''` at the tuple `c''`, computed from the
transcripts: `s (w'' − w̄_0 − ∑_j c''_j w̄_j)` with `s = ∏_j (c_j − c'_j)`. -/
noncomputable def rewindCollision (w : (Fin k → R) → Fin m → R) (c c' c'' : Fin k → R)
    (w'' : Fin m → R) : Fin m → R :=
  rewindSlack c c' • (w'' - (rewindExtract w c c' 0 + ∑ j, c'' j • rewindExtract w c c' j.succ))

/-- The collision vanishes exactly when `w''` is the extracted openings' fold, since `s` is a
unit. -/
theorem rewindCollision_eq_zero_iff {w : (Fin k → R) → Fin m → R} {c c' c'' : Fin k → R}
    {w'' : Fin m → R} (hz : ∀ j, IsUnit (c j - c' j)) :
    rewindCollision w c c' c'' w'' = 0 ↔
      w'' = rewindExtract w c c' 0 + ∑ j, c'' j • rewindExtract w c c' j.succ := by
  rw [rewindCollision, rewindSlack, (IsUnit.prod_iff.mpr fun j _ => hz j).smul_eq_zero,
    sub_eq_zero]

/-- Consistency by MSIS binding. Let `w''` be an output at a tuple `c''` of the challenge set.
Its collision `s (w'' − w̄_0 − ∑_j c''_j w̄_j)` is `0`, or it is a solution of
`MSIS_{2(k+1)(2T)^k γ}`: it lies in the kernel of `A`, and it equals
`s (w'' − w(c)) + ∑_j (c_j − c''_j)(∏_{l ≠ j} z_l)(w(c) − w(c[j ↦ c'_j]))`. -/
theorem rewindCollision_spec {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {γ : ℕ} {t : Fin (k + 1) → Fin κ → R}
    {w : (Fin k → R) → Fin m → R} {c c' : Fin k → R} (hc : ∀ j, c j ∈ Ch.C)
    (hc' : ∀ j, c' j ∈ Ch.C) (hne : ∀ j, c j ≠ c' j) (hw : IsAffOpening N A γ t c (w c))
    (hwj : ∀ j, IsAffOpening N A γ t (Function.update c j (c' j))
      (w (Function.update c j (c' j)))) {c'' : Fin k → R} (hc'' : ∀ j, c'' j ∈ Ch.C)
    {w'' : Fin m → R} (hw'' : IsAffOpening N A γ t c'' w'') :
    rewindCollision w c c' c'' w'' = 0 ∨
      IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ) (rewindCollision w c c' c'' w'') := by
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hc j) _ (hc' j) (hne j)
  by_cases hv0 : rewindCollision w c c' c'' w'' = 0
  · exact Or.inl hv0
  refine Or.inr ⟨hv0, ?_, ?_⟩
  · have hopen := mulVec_rewindExtract hz hw hwj
    rw [rewindCollision, Matrix.mulVec_smul, Matrix.mulVec_sub, Matrix.mulVec_add, mulVec_sum_smul,
      hw''.1, hopen]
    simp only [hopen, sub_self, smul_zero]
  · have hv' : w'' - (rewindExtract w c c' 0 + ∑ j, c'' j • rewindExtract w c c' j.succ) =
        (w'' - w c) + ∑ j, (c j - c'' j) • rewindOpening w c c' j := by
      show w'' - (w c - ∑ j, c j • rewindOpening w c c' j + ∑ j, c'' j • rewindOpening w c c' j) = _
      simp only [sub_smul, sum_sub_distrib]
      abel
    rw [rewindCollision, hv', rewindSlack]
    refine (vecNorm_prod_smul_le (T := 2 * Ch.T) (B := 2 * γ) (α := fun _ => 2 * Ch.T)
      (fun j _ => Ch.opNorm_sub_le (hc j) (hc' j)) (fun j _ => smul_rewindOpening (hz j))
      (fun j _ => (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := (hwj j).2; omega))
      (fun j _ x => vecNorm_smul_le_of_opNorm_le (Ch.opNorm_sub_le (hc j) (hc'' j)) x)
      (w'' - w c)).trans ?_
    simp only [card_univ, Fintype.card_fin, sum_const, smul_eq_mul]
    have h1 := mul_mul_two_pow_pred k Ch.T
    have h2 := Nat.mul_le_mul_left ((2 * Ch.T) ^ k)
      ((N.vecNorm_sub_le w'' (w c)).trans (Nat.add_le_add hw''.2 hw.2))
    nlinarith

/-! ## DR-001 -/

variable {mRP n t : ℕ}

/-- The commitments `t_0, …, t_k` of DR-001's input, accumulator first. -/
def HFoldInput.cms (inp : HFoldInput R κ mRP t k) : Fin (k + 1) → Fin κ → R :=
  Fin.cons inp.acc.cm fun j => (inp.fresh j).cm

/-- DR-001's verifier accepts the prover `P` at `(δ, α, c)` with output bound `γ`: `G` passes the
checks of item 4, and the output witness has slack `1` and lies in the homogenized relation with
bound `γ`. -/
def HFoldAccepts (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d γ : ℕ) (inp : HFoldInput R κ mRP t k)
    (P : HFoldProver R m t k) (δ α : R) (c : Fin k → R) : Prop :=
  hfoldChecks d (P.G δ α) ∧ (P.out δ α c).s = 1 ∧
    HAccRel N A f d γ 1 (hfoldVerifier inp δ α (P.F δ) (P.G δ α) c) (P.out δ α c)

/-- DR-001's extractor at `(δ_0, α_0)`: `rewindExtract` of the output witnesses
`w*(δ_0, α_0, ·)`. -/
noncomputable def hfoldExtract (P : HFoldProver R m t k) (δ₀ α₀ : R) (c c' : Fin k → R) :
    Fin (k + 1) → Fin m → R :=
  rewindExtract (fun c => (P.out δ₀ α₀ c).w) c c'

/-- The candidate collision at the transcript `(δ, α, c'')`:
`s (w*(δ, α, c'') − w̄_0 − ∑_j c''_j w̄_j)` for the openings `hfoldExtract P δ_0 α_0 c c'`. -/
noncomputable def hfoldCollision (P : HFoldProver R m t k) (δ₀ α₀ : R) (c c' : Fin k → R)
    (δ α : R) (c'' : Fin k → R) : Fin m → R :=
  rewindCollision (fun c => (P.out δ₀ α₀ c).w) c c' c'' (P.out δ α c'').w

/-- An accepted output opens `t_0 + ∑_j c_j t_j` with norm at most `γ`. -/
theorem HFoldAccepts.isAffOpening {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} {d γ : ℕ} {inp : HFoldInput R κ mRP t k}
    {P : HFoldProver R m t k} {δ α : R} {c : Fin k → R}
    (h : HFoldAccepts N A f d γ inp P δ α c) : IsAffOpening N A γ inp.cms c (P.out δ α c).w := by
  obtain ⟨-, hs, -, hA, hn, -⟩ := h
  rw [hs, one_smul] at hn
  exact ⟨hA, hn⟩

/-- DR-001 knowledge soundness without probability (items 6 and 7). Let `S` be a subset of the
challenge set `C` with `d < |S|` and `2^t − 1 < |S|`, let `1 ≤ d`, `n ≤ 2^t` and `deg f_i ≤ d`.
Suppose the verifier accepts the prover at every `δ, α ∈ S` and `c ∈ S^k`, with output witnesses
of slack `1` in the homogenized relation with bound `γ`. Rewind at `δ_0, α_0 ∈ S` and
`c, c' ∈ S^k` with `c_j ≠ c'_j`. Then every `z_j = c_j − c'_j` and `s = ∏_j z_j` is a unit, and:

* at every transcript of the grid, the collision `hfoldCollision P δ_0 α_0 c c' δ α c''` is `0`
  or a solution of `MSIS_{2(k+1)(2T)^k γ}`;
* if every collision is `0`, every fresh input has the relaxed witness `(w̄_j, z_j)` in
  `Ξ^fold_{2γ, 2T}`, satisfying every constraint row, and the accumulator has the relaxed
  witness `(w̄_0, s)` in the homogenized relation with bound `(k + 1)(2T)^k γ` and
  `ϱ = (2T)^k`, where `w̄ = hfoldExtract P δ_0 α_0 c c'`.

So the extractor outputs the witnesses, or the collision at a transcript where it is nonzero. -/
theorem hfold_extract {d γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) (hd : 1 ≤ d) (hcard : d < S.card) (hcardt : 2 ^ t - 1 < S.card)
    (hn : n ≤ 2 ^ t) {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : HFoldInput R κ mRP t k} {P : HFoldProver R m t k}
    (hacc : ∀ δ ∈ S, ∀ α ∈ S, ∀ c : Fin k → R, (∀ j, c j ∈ S) →
      HFoldAccepts N A f d γ inp P δ α c)
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S) {c c' : Fin k → R} (hc : ∀ j, c j ∈ S)
    (hc' : ∀ j, c' j ∈ S) (hne : ∀ j, c j ≠ c' j) :
    (∀ j, IsUnit (c j - c' j)) ∧ IsUnit (rewindSlack c c') ∧
      (∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
        hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (hfoldCollision P δ₀ α₀ c c' δ α c'')) ∧
      ((∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
          hfoldCollision P δ₀ α₀ c c' δ α c'' = 0) →
        (∀ j, FoldRel N A f (2 * γ) (2 * Ch.T) (inp.fresh j)
            ⟨hfoldExtract P δ₀ α₀ c c' j.succ, c j - c' j⟩) ∧
          HAccRel N A f d ((k + 1) * (2 * Ch.T) ^ k * γ) ((2 * Ch.T) ^ k) inp.acc
            ⟨hfoldExtract P δ₀ α₀ c c' 0, rewindSlack c c'⟩) := by
  set w : (Fin k → R) → Fin m → R := fun c => (P.out δ₀ α₀ c).w
  have hCc : ∀ j, c j ∈ Ch.C := fun j => hSC (hc j)
  have hCc' : ∀ j, c' j ∈ Ch.C := fun j => hSC (hc' j)
  have hz : ∀ j, IsUnit (c j - c' j) := fun j => Ch.isUnit_sub _ (hCc j) _ (hCc' j) (hne j)
  have haff : ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
      IsAffOpening N A γ inp.cms c'' (P.out δ α c'').w :=
    fun δ hδ α hα c'' hc'' => (hacc δ hδ α hα c'' hc'').isAffOpening
  have hw : IsAffOpening N A γ inp.cms c (w c) := haff δ₀ hδ₀ α₀ hα₀ c hc
  have hwj : ∀ j, IsAffOpening N A γ inp.cms (Function.update c j (c' j))
      (w (Function.update c j (c' j))) :=
    fun j => haff δ₀ hδ₀ α₀ hα₀ _ (update_mem hc hc' j)
  have hopen : ∀ j, A *ᵥ hfoldExtract P δ₀ α₀ c c' j = inp.cms j :=
    mulVec_rewindExtract (w := w) hz hw hwj
  have hcoll : ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
      hfoldCollision P δ₀ α₀ c c' δ α c'' = 0 ∨
        IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
          (hfoldCollision P δ₀ α₀ c c' δ α c'') := fun δ hδ α hα c'' hc'' =>
    rewindCollision_spec (w := w) Ch hCc hCc' hne hw hwj (fun j => hSC (hc'' j))
      (haff δ hδ α hα c'' hc'')
  refine ⟨hz, IsUnit.prod_iff.mpr fun j _ => hz j, hcoll, fun hzero => ?_⟩
  have hcons : ∀ δ ∈ S, ∀ α ∈ S, ∀ c'' : Fin k → R, (∀ j, c'' j ∈ S) →
      (P.out δ α c'').w = hfoldExtract P δ₀ α₀ c c' 0 +
        ∑ j, c'' j • hfoldExtract P δ₀ α₀ c c' j.succ := fun δ hδ α hα c'' hc'' =>
    (rewindCollision_eq_zero_iff (w := w) hz).mp (hzero δ hδ α hα c'' hc'')
  have hS : ∀ a ∈ S, ∀ b ∈ S, a ≠ b → a - b ∈ nonZeroDivisors R := fun a ha b hb hab =>
    (Ch.isUnit_sub a (hSC ha) b (hSC hb) hab).mem_nonZeroDivisors
  obtain ⟨⟨-, hacc0⟩, hfresh⟩ := hfold_sound (inp := inp) hS hd hcard hcardt hn hdeg P
    (fun δ hδ α hα => (hacc δ hδ α hα c hc).1) (ws := hfoldExtract P δ₀ α₀ c c')
    ⟨hopen 0, fun j => hopen j.succ⟩ fun δ hδ α hα c'' hc'' => by
      have h := (hacc δ hδ α hα c'' hc'').2.2.2.2.2
      rwa [hcons δ hδ α hα c'' hc''] at h
  have hn1 : ∀ j, N.vecNorm ((c j - c' j) • hfoldExtract P δ₀ α₀ c c' j.succ) ≤ 2 * γ :=
    fun j => vecNorm_smul_rewindExtract_succ_le (w := w) (hz j) hw (hwj j)
  have hn0 : N.vecNorm (rewindSlack c c' • hfoldExtract P δ₀ α₀ c c' 0) ≤
      (k + 1) * (2 * Ch.T) ^ k * γ :=
    vecNorm_rewindSlack_smul_le (w := w) Ch hCc hCc' hne hw hwj
  have hs : N.opNorm (rewindSlack c c') ≤ (2 * Ch.T) ^ k := by
    have h := opNorm_prod_le_pow (N := N) (s := univ) (z := fun j => c j - c' j) (T := 2 * Ch.T)
      fun j _ => Ch.opNorm_sub_le (hCc j) (hCc' j)
    rwa [card_univ, Fintype.card_fin] at h
  exact ⟨fun j => ⟨Ch.opNorm_sub_le (hCc j) (hCc' j), hopen j.succ, hn1 j, (hfresh j).2⟩,
    ⟨hs, hopen 0, hn0, hacc0⟩⟩

end ProtogaLattice.Protocols
