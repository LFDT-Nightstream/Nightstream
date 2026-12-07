import ProtogaLattice.Proofs.Folding.Boot.Extract

/-!
# PGL-Fold: D.4's extraction of the commitments, with MSIS binding and explicit bounds

Paper: Theorem 2 (lines 507–511), Appendix D.4 "Soundness", steps 1–7 and the norm bounds
(lines 1243–1333), and Table 4's MSIS bound (line 772) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. This is the commitment half
of D.4: the openings, slacks, norm bounds and binding step. The constraint half fails for
Figure 2 with `y_0 ← 1` (ERR-PGL-003) and is not claimed.

Figure 2's output commitment is `∑_j L_j(1, y) t_j` (`foldVerifier`), the shape of PGL-Boot's
(`Proofs.Folding.Boot.Extract`). So D.4's extractor at `(δ_0, α_0)` is `bootExtract` applied to the
output witnesses `w*(δ_0, α_0, ·)` (`foldExtract`): `w̄_{j+1} = ∑_{i ≥ j} Δ_i` opens `t_{j+1}`,
and `w̄_0 = w* − ∑_{j ≥ 1} L_j(y) w̄_j` opens `t_0`. The slacks are D.4's
`s_{j+1} = ∏_{i ≥ j} z_i` (`foldSlack`) and `s_0 = s_1 = ∏_i z_i` (`rewindSlack`), with
`z_i = y_i − y'_i`.

* `fold_extract`: `‖s_{j+1}‖_op ≤ (2T)^{k−j}`, `‖s_{j+1} w̄_{j+1}‖ ≤ (k − j)(2T)^{k−j−1}(2γ')`
  (D.4's `(k − j + 1)(2T)^{k−j}(2γ')` in its indexing), `‖s_0‖_op ≤ (2T)^k` and
  `‖s_0 w̄_0‖ ≤ (2T)^k γ' + k(T + 1)(2T)^{k−1}(2γ')`. At every transcript of the grid the
  collision `s_0 (w*(δ, α, y'') − ∑_j L_j(1, y'') w̄_j)` (`foldCollision`) is `0` or a solution
  of `MSIS_{2(k+1)(2T)^k γ'}`. If all of them are `0`, the openings serve every transcript.
* `d4_bounds_le`: for `T ≥ 1` these give D.4's `ϱ = (2T)^k` and
  `B_ext = (2T)^k (k² + k + 1) γ'`.
* `relaxedOpening_collision`: D.4's uniqueness claim (line 1333). Two relaxed openings of one
  commitment in `Ξ_{B, ϱ}` differ by `0` or by an `MSIS_{2ϱB}` solution.
* `fold_msis_bounds`: the bound `2(k + 1)(2T)^k γ'` that the binding step needs is at most each
  printed form of ERR-PGL-009, Theorem 2's `2(2T)^{2k}(2γ' + B)`, Table 4's
  `(2T)^{2k}(k² + k + 1)γ'` and the proof's `2ϱB_ext`, for `T, k ≥ 1`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {κ m k : ℕ}

/-- D.4's step 5 slack of the fresh input `j + 1`: `s_{j+1} = ∏_{i ≥ j} (y_i − y'_i)`. -/
def foldSlack (y y' : Fin k → R) (j : Fin k) : R :=
  ∏ i ∈ univ.filter (j ≤ ·), (y i - y' i)

/-- D.4's extractor at `(δ_0, α_0)`, steps 3–6, from the output witnesses `w*(δ, α, y)`:
`bootExtract` of `w*(δ_0, α_0, ·)`. -/
noncomputable def foldExtract (w : R → R → (Fin k → R) → Fin m → R) (δ₀ α₀ : R)
    (y y' : Fin k → R) : Fin (k + 1) → Fin m → R :=
  bootExtract (w δ₀ α₀) y y'

/-- The candidate collision at the transcript `(δ, α, y'')`:
`s_0 (w*(δ, α, y'') − ∑_j L_j(1, y'') w̄_j)`. -/
noncomputable def foldCollision (w : R → R → (Fin k → R) → Fin m → R) (δ₀ α₀ : R)
    (y y' : Fin k → R) (δ α : R) (y'' : Fin k → R) : Fin m → R :=
  rewindSlack y y' • (w δ α y'' - fig2Comb (fig2Point y'') (foldExtract w δ₀ α₀ y y'))

/-- Figure 2's verifier accepts `P` at `(δ, α, y)` with output bound `γ'`: the quotients pass the
degree check, and the output witness has slack `1` and lies in `Ξ^acc_{γ',1}`. -/
def FoldAccepts {n mRP t : ℕ} (N : NormModel R) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (d γ : ℕ) (inp : FoldInput R κ mRP t k)
    (P : FoldProver R m t k) (δ α : R) (y : Fin k → R) : Prop :=
  (∀ r s, r ≤ s → (P.K δ α r s).totalDegree ≤ d - 2) ∧ (P.out δ α y).s = 1 ∧
    AccRel N A f γ 1 (foldVerifier inp δ α (P.F δ) (P.K δ α) y) (P.out δ α y)

theorem FoldAccepts.isAffOpening {n mRP t d γ : ℕ} {N : NormModel R}
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {inp : FoldInput R κ mRP t k} {P : FoldProver R m t k} {δ α : R} {y : Fin k → R}
    (h : FoldAccepts N A f d γ inp P δ α y) :
    IsAffOpening N A γ (topDiff inp.cms) y (P.out δ α y).w := by
  obtain ⟨-, hs, -, hA, hn, -⟩ := h
  rw [hs, one_smul] at hn
  refine ⟨?_, hn⟩
  rw [hA]
  exact fig2Comb_fig2Point y inp.cms

theorem vecNorm_zero_le (N : NormModel R) : N.vecNorm (0 : Fin m → R) ≤ 0 :=
  N.vecNorm_le_iff.mpr fun i => by simp [N.norm_zero]

theorem topSum_zero {M : Type*} [AddCommMonoid M] (E : Fin (k + 1) → M) :
    topSum E 0 = ∑ l, E l := by
  rw [topSum, filter_true_of_mem fun l _ => Fin.zero_le l]

/-- D.4's accumulator opening: `w̄_0 = w*(y) + ∑_i (1 − y_i) Δ_i`. -/
theorem bootExtract_zero_eq (w : (Fin k → R) → Fin m → R) (y y' : Fin k → R) :
    bootExtract w y y' 0 = w y + ∑ i, (1 - y i) • rewindOpening w y y' i := by
  rw [bootExtract, topSum_zero, Fin.sum_univ_succ]
  show w y - ∑ j, y j • rewindOpening w y y' j + ∑ i, rewindOpening w y y' i = _
  simp only [sub_smul, one_smul, sum_sub_distrib]
  abel

theorem card_filter_le_fin (j : Fin k) : (univ.filter (j ≤ ·)).card = k - j := by
  rw [filter_le_eq_Ici, Fin.card_Ici]

/-- The commitment half of D.4 with exact bounds, with Theorem 2's output bound `γ'` written `γ`.
Let `S ⊆ C`, and suppose that at every `δ, α ∈ S` and `y ∈ S^k` the output witness
`w*(δ, α, y)` opens Figure 2's `t* = ∑_j L_j(1, y) t_j` with norm at most `γ'`, as it does when
the verifier accepts with output bound `γ'` (`FoldAccepts.isAffOpening`). Rewind at
`δ_0, α_0 ∈ S` and `y, y' ∈ S^k` with `y_i ≠ y'_i`. Then the slacks are units, the openings
`w̄ = foldExtract w* δ_0 α_0 y y'` open the inputs, `‖s_{j+1}‖_op ≤ (2T)^{k−j}`,
`‖s_{j+1} w̄_{j+1}‖ ≤ (k − j)(2T)^{k−j−1}(2γ')`, `‖s_0‖_op ≤ (2T)^k`,
`‖s_0 w̄_0‖ ≤ (2T)^k γ' + k(T + 1)(2T)^{k−1}(2γ')`, every collision on the grid is `0` or a
solution of `MSIS_{2(k+1)(2T)^k γ'}`, and if every collision is `0` then
`w*(δ, α, y'') = ∑_j L_j(1, y'') w̄_j` at every transcript of the grid. -/
theorem fold_extract {γ : ℕ} {N : NormModel R} (Ch : ChallengeSet N) {S : Finset R}
    (hSC : S ⊆ Ch.C) {A : Matrix (Fin κ) (Fin m) R} {cms : Fin (k + 1) → Fin κ → R}
    {w : R → R → (Fin k → R) → Fin m → R}
    (hacc : ∀ δ ∈ S, ∀ α ∈ S, ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      IsAffOpening N A γ (topDiff cms) y (w δ α y))
    {δ₀ α₀ : R} (hδ₀ : δ₀ ∈ S) (hα₀ : α₀ ∈ S) {y y' : Fin k → R} (hy : ∀ j, y j ∈ S)
    (hy' : ∀ j, y' j ∈ S) (hne : ∀ j, y j ≠ y' j) :
    IsUnit (rewindSlack y y') ∧ (∀ j, IsUnit (foldSlack y y' j)) ∧
      (∀ j, A *ᵥ foldExtract w δ₀ α₀ y y' j = cms j) ∧
      (∀ j : Fin k, N.opNorm (foldSlack y y' j) ≤ (2 * Ch.T) ^ (k - j) ∧
        N.vecNorm (foldSlack y y' j • foldExtract w δ₀ α₀ y y' j.succ) ≤
          (k - j) * (2 * Ch.T) ^ (k - j - 1) * (2 * γ)) ∧
      N.opNorm (rewindSlack y y') ≤ (2 * Ch.T) ^ k ∧
      N.vecNorm (rewindSlack y y' • foldExtract w δ₀ α₀ y y' 0) ≤
        (2 * Ch.T) ^ k * γ + k * (Ch.T + 1) * (2 * Ch.T) ^ (k - 1) * (2 * γ) ∧
      (∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
        foldCollision w δ₀ α₀ y y' δ α y'' = 0 ∨
          IsMSISSolution N A (2 * (k + 1) * (2 * Ch.T) ^ k * γ)
            (foldCollision w δ₀ α₀ y y' δ α y'')) ∧
      ((∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
          foldCollision w δ₀ α₀ y y' δ α y'' = 0) →
        ∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
          w δ α y'' = fig2Comb (fig2Point y'') (foldExtract w δ₀ α₀ y y')) := by
  set w₀ : (Fin k → R) → Fin m → R := w δ₀ α₀
  have hCy : ∀ j, y j ∈ Ch.C := fun j => hSC (hy j)
  have hCy' : ∀ j, y' j ∈ Ch.C := fun j => hSC (hy' j)
  have hz : ∀ j, IsUnit (y j - y' j) := fun j => Ch.isUnit_sub _ (hCy j) _ (hCy' j) (hne j)
  have hw : IsAffOpening N A γ (topDiff cms) y (w₀ y) := hacc δ₀ hδ₀ α₀ hα₀ y hy
  have hwj : ∀ j, IsAffOpening N A γ (topDiff cms) (Function.update y j (y' j))
      (w₀ (Function.update y j (y' j))) := fun j => hacc δ₀ hδ₀ α₀ hα₀ _ (update_mem hy hy' j)
  have hΔ : ∀ i, N.vecNorm (w₀ y - w₀ (Function.update y i (y' i))) ≤ 2 * γ := fun i =>
    (N.vecNorm_sub_le _ _).trans (by have := hw.2; have := (hwj i).2; omega)
  have hcoll : ∀ δ ∈ S, ∀ α ∈ S, ∀ y'' : Fin k → R, (∀ j, y'' j ∈ S) →
      foldCollision w δ₀ α₀ y y' δ α y'' =
        rewindCollision w₀ y y' y'' (w δ α y'') := fun δ _ α _ y'' _ => by
    rw [foldCollision, foldExtract, fig2Comb_bootExtract]
    rfl
  refine ⟨IsUnit.prod_iff.mpr fun j _ => hz j, fun j => IsUnit.prod_iff.mpr fun i _ => hz i,
    mulVec_bootExtract (w := w₀) hz hw hwj, fun j => ⟨?_, ?_⟩, ?_, ?_, fun δ hδ α hα y'' hy'' => ?_,
    fun hzero δ hδ α hα y'' hy'' => ?_⟩
  · rw [foldSlack, ← card_filter_le_fin j]
    exact opNorm_prod_le_pow fun i _ => Ch.opNorm_sub_le (hCy i) (hCy' i)
  · have hsum : foldExtract w δ₀ α₀ y y' j.succ =
        0 + ∑ i ∈ univ.filter (j ≤ ·), (1 : R) • rewindOpening w₀ y y' i := by
      rw [foldExtract, bootExtract, topSum_succ, zero_add]
      simp only [one_smul]
      rfl
    rw [foldSlack, hsum, ← card_filter_le_fin j]
    refine (vecNorm_prod_smul_le (T := 2 * Ch.T) (B := 2 * γ) (α := fun _ => 1)
      (fun i _ => Ch.opNorm_sub_le (hCy i) (hCy' i)) (fun i _ => smul_rewindOpening (hz i))
      (fun i _ => hΔ i) (fun i _ x => by rw [one_smul, one_mul]) 0).trans ?_
    have h0 := vecNorm_zero_le (m := m) N
    simp only [sum_const, smul_eq_mul, mul_one]
    have : N.vecNorm (0 : Fin m → R) = 0 := Nat.le_zero.mp h0
    rw [this, mul_zero, zero_add]
  · have h := opNorm_prod_le_pow (N := N) (s := univ) (z := fun j => y j - y' j) (T := 2 * Ch.T)
      fun j _ => Ch.opNorm_sub_le (hCy j) (hCy' j)
    rwa [card_univ, Fintype.card_fin] at h
  · rw [foldExtract, bootExtract_zero_eq, rewindSlack]
    refine (vecNorm_prod_smul_le (T := 2 * Ch.T) (B := 2 * γ) (α := fun _ => Ch.T + 1)
      (fun i _ => Ch.opNorm_sub_le (hCy i) (hCy' i)) (fun i _ => smul_rewindOpening (hz i))
      (fun i _ => hΔ i) (fun i _ x => ?_) (w₀ y)).trans ?_
    · rw [sub_smul, one_smul, add_mul, one_mul]
      have := vecNorm_smul_le_of_opNorm_le (Ch.opNorm_le _ (hCy i)) x
      exact (N.vecNorm_sub_le _ _).trans (by omega)
    · simp only [card_univ, Fintype.card_fin, sum_const, smul_eq_mul]
      have := Nat.mul_le_mul_left ((2 * Ch.T) ^ k) hw.2
      omega
  · rw [hcoll δ hδ α hα y'' hy'']
    exact rewindCollision_spec (w := w₀) Ch hCy hCy' hne hw hwj (fun j => hSC (hy'' j))
      (hacc δ hδ α hα y'' hy'')
  · have h := hzero δ hδ α hα y'' hy''
    rw [hcoll δ hδ α hα y'' hy'', rewindCollision_eq_zero_iff (w := w₀) hz] at h
    rw [foldExtract, fig2Comb_bootExtract]
    exact h

/-- D.4's stated bounds from the exact ones, for `T ≥ 1`: every slack has operator norm at most
`ϱ = (2T)^k`, and `(k − j)(2T)^{k−j−1}(2γ')` and `(2T)^k γ' + k(T + 1)(2T)^{k−1}(2γ')` are at
most `B_ext = (2T)^k (k² + k + 1) γ'`. The accumulator's exact bound is at most
`(2k + 1)(2T)^k γ'`. -/
theorem d4_bounds_le {k T γ : ℕ} (hT : 1 ≤ T) :
    (∀ j : Fin k, (2 * T) ^ (k - j) ≤ (2 * T) ^ k ∧
      (k - j) * (2 * T) ^ (k - j - 1) * (2 * γ) ≤ (2 * T) ^ k * (k ^ 2 + k + 1) * γ) ∧
    (2 * T) ^ k * γ + k * (T + 1) * (2 * T) ^ (k - 1) * (2 * γ) ≤ (2 * k + 1) * (2 * T) ^ k * γ ∧
    (2 * k + 1) * (2 * T) ^ k * γ ≤ (2 * T) ^ k * (k ^ 2 + k + 1) * γ := by
  have h2T : 1 ≤ 2 * T := by omega
  refine ⟨fun j => ⟨Nat.pow_le_pow_right h2T (by omega), ?_⟩, ?_, ?_⟩
  · have hp : (2 * T) ^ (k - j - 1) ≤ (2 * T) ^ k := Nat.pow_le_pow_right h2T (by omega)
    have hk : 2 * (k - j) ≤ k ^ 2 + k + 1 := by
      have : k ≤ k ^ 2 := by nlinarith
      omega
    calc (k - j) * (2 * T) ^ (k - j - 1) * (2 * γ)
        = (2 * (k - j)) * (2 * T) ^ (k - j - 1) * γ := by ring
      _ ≤ (k ^ 2 + k + 1) * (2 * T) ^ k * γ :=
          Nat.mul_le_mul_right _ (Nat.mul_le_mul hk hp)
      _ = (2 * T) ^ k * (k ^ 2 + k + 1) * γ := by ring
  · rcases Nat.eq_zero_or_pos k with rfl | hk
    · simp
    · have hP : (2 * T) ^ k = 2 * T * (2 * T) ^ (k - 1) := by
        rw [← pow_succ']
        congr 1
        omega
      have hT1 : T + 1 ≤ 2 * T := by omega
      calc (2 * T) ^ k * γ + k * (T + 1) * (2 * T) ^ (k - 1) * (2 * γ)
          ≤ (2 * T) ^ k * γ + k * (2 * T) * (2 * T) ^ (k - 1) * (2 * γ) := by
            gcongr
        _ = (2 * k + 1) * (2 * T) ^ k * γ := by rw [hP]; ring
  · have : 2 * k + 1 ≤ k ^ 2 + k + 1 := by nlinarith
    calc (2 * k + 1) * (2 * T) ^ k * γ ≤ (k ^ 2 + k + 1) * (2 * T) ^ k * γ :=
          Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ this)
      _ = (2 * T) ^ k * (k ^ 2 + k + 1) * γ := by ring

/-- D.4's uniqueness claim (line 1333) as relaxed binding. Two relaxed openings `(w, s)` and
`(w', s')` of one commitment with `‖s‖_op, ‖s'‖_op ≤ ϱ` and `‖s w‖, ‖s' w'‖ ≤ B` give
`s' (s w) − s (s' w')`, which is `0` or a solution of `MSIS_{2ϱB}`. -/
theorem relaxedOpening_collision {N : NormModel R} {A : Matrix (Fin κ) (Fin m) R} {B ϱ : ℕ}
    {cm : Fin κ → R} {w w' : Fin m → R} {s s' : R} (hA : A *ᵥ w = cm) (hA' : A *ᵥ w' = cm)
    (hs : N.opNorm s ≤ ϱ) (hs' : N.opNorm s' ≤ ϱ) (hn : N.vecNorm (s • w) ≤ B)
    (hn' : N.vecNorm (s' • w') ≤ B) :
    s' • (s • w) - s • (s' • w') = 0 ∨
      IsMSISSolution N A (2 * ϱ * B) (s' • (s • w) - s • (s' • w')) := by
  by_cases h0 : s' • (s • w) - s • (s' • w') = 0
  · exact Or.inl h0
  refine Or.inr ⟨h0, ?_, ?_⟩
  · rw [Matrix.mulVec_sub, Matrix.mulVec_smul, Matrix.mulVec_smul, Matrix.mulVec_smul,
      Matrix.mulVec_smul, hA, hA', smul_smul, smul_smul, mul_comm, sub_self]
  · calc N.vecNorm (s' • (s • w) - s • (s' • w'))
        ≤ N.vecNorm (s' • (s • w)) + N.vecNorm (s • (s' • w')) := N.vecNorm_sub_le _ _
      _ ≤ ϱ * B + ϱ * B := Nat.add_le_add
          ((vecNorm_smul_le_of_opNorm_le hs' _).trans (Nat.mul_le_mul_left _ hn))
          ((vecNorm_smul_le_of_opNorm_le hs _).trans (Nat.mul_le_mul_left _ hn'))
      _ = 2 * ϱ * B := by ring

/-- With unit slacks the collision of `relaxedOpening_collision` vanishes exactly when the two
openings agree. -/
theorem relaxedOpening_collision_eq_zero_iff {w w' : Fin m → R} {s s' : R} (hs : IsUnit s)
    (hs' : IsUnit s') : s' • (s • w) - s • (s' • w') = 0 ↔ w = w' := by
  rw [smul_smul, smul_smul, mul_comm, ← smul_sub, (hs.mul hs').smul_eq_zero, sub_eq_zero]

/-- ERR-PGL-009, commitment half. For `T, k ≥ 1` and `B ≤ γ'`, the bound
`2(k + 1)(2T)^k γ'` of `fold_extract`'s binding step is at most Theorem 2's
`2(2T)^{2k}(2γ' + B)` (line 509) and Table 4's `(2T)^{2k}(k² + k + 1)γ'` (line 772), and both are
at most the proof's `2ϱB_ext = 2(2T)^k (2T)^k (k² + k + 1)γ'` (line 1333). -/
theorem fold_msis_bounds {k T γ' B : ℕ} (hk : 1 ≤ k) (hT : 1 ≤ T) (hB : B ≤ γ') :
    2 * (k + 1) * (2 * T) ^ k * γ' ≤ 2 * (2 * T) ^ (2 * k) * (2 * γ' + B) ∧
      2 * (k + 1) * (2 * T) ^ k * γ' ≤ (2 * T) ^ (2 * k) * (k ^ 2 + k + 1) * γ' ∧
      2 * (2 * T) ^ (2 * k) * (2 * γ' + B) ≤
        2 * (2 * T) ^ k * ((2 * T) ^ k * (k ^ 2 + k + 1) * γ') ∧
      (2 * T) ^ (2 * k) * (k ^ 2 + k + 1) * γ' ≤
        2 * (2 * T) ^ k * ((2 * T) ^ k * (k ^ 2 + k + 1) * γ') := by
  have h2T : 2 ≤ 2 * T := by omega
  have hsq : (2 * T) ^ (2 * k) = (2 * T) ^ k * (2 * T) ^ k := by
    rw [← pow_add]
    congr 1
    omega
  have hpow : 2 ^ k ≤ (2 * T) ^ k := Nat.pow_le_pow_left h2T k
  have hk1 : k + 1 ≤ 2 ^ k := Nat.lt_two_pow_self
  have hP : k + 1 ≤ (2 * T) ^ k := hk1.trans hpow
  set P := (2 * T) ^ k
  rw [hsq]
  refine ⟨?_, ?_, ?_, ?_⟩
  · have h1 : 2 * (k + 1) * P * γ' ≤ 2 * P * P * γ' := by
      have := Nat.mul_le_mul_left (2 * P * γ') hP
      nlinarith
    have h2 : 2 * P * P * γ' ≤ 2 * (P * P) * (2 * γ' + B) := by
      have : 2 * P * P * γ' = 2 * (P * P) * γ' := by ring
      rw [this]
      exact Nat.mul_le_mul_left _ (by omega)
    exact h1.trans h2
  · have hkk : 2 * (k + 1) ≤ k ^ 2 + k + 1 + (k ^ 2 + k + 1) := by nlinarith
    have hPP : 1 ≤ P := Nat.one_le_pow _ _ (by omega)
    have h3 : 2 * (k + 1) * P * γ' ≤ (k ^ 2 + k + 1 + (k ^ 2 + k + 1)) * P * γ' :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hkk)
    have h4 : (k ^ 2 + k + 1 + (k ^ 2 + k + 1)) * P * γ' ≤ P * P * (k ^ 2 + k + 1) * γ' := by
      have h2P : 2 ≤ P := (Nat.pow_le_pow_left h2T k).trans' (Nat.le_self_pow (by omega) 2)
      have : (k ^ 2 + k + 1 + (k ^ 2 + k + 1)) * P * γ' = 2 * P * (k ^ 2 + k + 1) * γ' := by ring
      rw [this]
      exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ h2P))
    exact h3.trans h4
  · have h3 : 3 ≤ k ^ 2 + k + 1 := by nlinarith
    have hkk : 2 * γ' + B ≤ (k ^ 2 + k + 1) * γ' :=
      (show 2 * γ' + B ≤ 3 * γ' by omega).trans (Nat.mul_le_mul_right _ h3)
    calc 2 * (P * P) * (2 * γ' + B) ≤ 2 * (P * P) * ((k ^ 2 + k + 1) * γ') :=
          Nat.mul_le_mul_left _ hkk
      _ = 2 * P * (P * (k ^ 2 + k + 1) * γ') := by ring
  · calc P * P * (k ^ 2 + k + 1) * γ' ≤ 2 * (P * P * (k ^ 2 + k + 1) * γ') := by omega
      _ = 2 * P * (P * (k ^ 2 + k + 1) * γ') := by ring

end ProtogaLattice.Protocols
