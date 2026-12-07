import ProtogaLattice.Spec.Folding.Boot.Basic

/-!
# PGL-Fold: the honest prover of Figure 2 and completeness

Paper: Figure 2 (lines 531–603), Definition 10 (line 503), Theorem 2 (lines 507–511) and
Appendix D.4 "Correctness" (lines 1201–1241) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Figure 2 with ERR-PGL-001 and ERR-PGL-002 applied, in the conventions of `Spec.Folding.PGLFold.Verifier`: the
variables are `Y_0, …, Y_k`, `L_j = lagrange R (k + 1) j.castSucc`, `ω_j = (x_j^{RP}, w_j)` with
the accumulator first, and `δ⃗_ℓ = δ^{2^ℓ}`.

* `foldF` is `F(X) = ∑_i pow_i(β + X δ⃗) f_i(ω_0)` (line 543). It has degree at most `t`
  (`natDegree_foldF_le`), and `F(α) = ∑_i pow_i(β*) f_i(ω_0)` with `β* = β + α δ⃗` (`eval_foldF`).
  So `F(0) = ∑_i pow_i(β) f_i(ω_0)`, which is `e` for a valid accumulator, and the verifier's
  `e + ∑_{i=1}^t F_i α^i` is `F(α)` (`eval_eq_eval_zero_add_coeff`).
* `foldHonest` is the honest prover. It sends the coefficients `F_1, …, F_t`, the quotients
  `divQuot` of `H − Y_0 F(α)` with `H(Y) = ∑_i pow_i(β*) f_i(∑_j L_j(Y) ω_j)` (line 547), and the
  output witness `w* = ∑_j L_j(y) w_j` with slack `1`. Its quotients pass the degree check
  `deg K_rs ≤ d − 2` for every input (`totalDegree_foldHonest_K_le`).
* For valid inputs `H − Y_0 F(α)` is Theorem 1's defect with the ghost zero witness of
  Definition 10, so it lies in the corrected ideal: `Φ*(ω_j) = 0` for the fresh witnesses,
  `Φ*(ω_0) = F(α)` and `Φ*(0) = 0`, where `Φ* = ∑_i pow_i(β*) f_i`.
* `fold_complete` (Theorem 2, completeness; D.4 "Correctness"): from an accumulator in
  `Ξ^acc_{γ,1}` and fresh inputs in `Ξ^fold_{B,1}`, with `deg f_i ≤ d` and `f(0) = 0`, the honest
  quotients pass the degree check and, for every `δ`, `α` and `y ∈ C^k`, the output instance with
  the honest witness lies in `Ξ^acc_{γ',1}` with Theorem 2's `γ' = γ + (2kT + 1)B`. D.4 bounds
  `‖y_1 − 1‖_op` by `T + 1` (line 1214), so no lower bound on `T` is needed
  (`vecNorm_fig2Comb_le_acc`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {σ : Type*}

/-- Figure 2's seed `β + X δ⃗` in `R[X]`, with `δ⃗_ℓ = δ^{2^ℓ}` (line 541). -/
noncomputable def foldSeed {t : ℕ} (β : Fin t → R) (δ : R) : Fin t → Polynomial R :=
  fun l => Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ))

/-- Figure 2's `F(X) = ∑_i pow_i(β + X δ⃗) f_i(ω_0)` (line 543). -/
noncomputable def foldF {n t : ℕ} (β : Fin t → R) (f : Fin n → MvPolynomial σ R) (ω₀ : σ → R)
    (δ : R) : Polynomial R :=
  ∑ i : Fin n, pow (foldSeed β δ) i * Polynomial.C (eval ω₀ (f i))

theorem natDegree_pow_foldSeed_le {t : ℕ} (β : Fin t → R) (δ : R) (i : ℕ) :
    (pow (foldSeed β δ) i).natDegree ≤ t := by
  refine (Polynomial.natDegree_prod_le _ _).trans ?_
  calc ∑ l : Fin t, (if i.testBit l then foldSeed β δ l else 1).natDegree
      ≤ ∑ _l : Fin t, 1 := sum_le_sum fun l _ => by
        split_ifs
        · exact (Polynomial.natDegree_add_le _ _).trans (max_le (by simp)
            ((Polynomial.natDegree_mul_C_le _ _).trans Polynomial.natDegree_X_le))
        · simp
    _ = t := by simp

/-- `F` has degree at most `t`, so the prover's `F_1, …, F_t` determine it with `F(0)`. -/
theorem natDegree_foldF_le {n t : ℕ} (β : Fin t → R) (f : Fin n → MvPolynomial σ R) (ω₀ : σ → R)
    (δ : R) : (foldF β f ω₀ δ).natDegree ≤ t :=
  Polynomial.natDegree_sum_le_of_forall_le _ _ fun i _ =>
    (Polynomial.natDegree_mul_C_le _ _).trans (natDegree_pow_foldSeed_le β δ i)

/-- `F(α) = ∑_i pow_i(β*) f_i(ω_0)` with `β*_ℓ = β_ℓ + α δ^{2^ℓ}` (line 545). -/
theorem eval_foldF {n t : ℕ} (β : Fin t → R) (f : Fin n → MvPolynomial σ R) (ω₀ : σ → R)
    (δ α : R) :
    (foldF β f ω₀ δ).eval α =
      ∑ i : Fin n, pow (fun l => β l + α * δ ^ 2 ^ (l : ℕ)) i * eval ω₀ (f i) := by
  rw [foldF, Polynomial.eval_finsetSum]
  refine sum_congr rfl fun i _ => ?_
  rw [Polynomial.eval_mul, Polynomial.eval_C, ← Polynomial.coe_evalRingHom, pow_map]
  simp [foldSeed]

/-- A polynomial of degree at most `t` is `p(0) + ∑_{i=1}^t p_i x^i`: the verifier's
`F(α) = e + ∑_{i=1}^t F_i α^i` (line 581). -/
theorem eval_eq_eval_zero_add_coeff {p : Polynomial R} {t : ℕ} (hp : p.natDegree ≤ t) (x : R) :
    p.eval x = p.eval 0 + ∑ i : Fin t, p.coeff ((i : ℕ) + 1) * x ^ ((i : ℕ) + 1) := by
  rw [Polynomial.eval_eq_sum_range' (Nat.lt_succ_of_le hp), sum_range_succ',
    ← Polynomial.coeff_zero_eq_eval_zero,
    Fin.sum_univ_eq_sum_range (fun i => p.coeff (i + 1) * x ^ (i + 1))]
  simp [add_comm]

/-- Figure 2's honest prover with ERR-PGL-001 and ERR-PGL-002 applied, from the input instance and
the witnesses `ws` (accumulator first), with `ω_j = (x_j^{RP}, w_j)`. `F_i` is the coefficient of
`X^i` in `F(X) = ∑_i pow_i(β + X δ⃗) f_i(ω_0)` for `1 ≤ i ≤ t`. The `K_rs` are the quotients
`divQuot` of `H(Y) − Y_0 F(α)`, where `H(Y) = ∑_i pow_i(β*) f_i(∑_j L_j(Y) ω_j)` and
`β*_ℓ = β_ℓ + α δ^{2^ℓ}`. The output witness is `w* = ∑_j L_j(y) w_j` with slack `1`. -/
noncomputable def foldHonest {κ m mRP n t k : ℕ} (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (inp : FoldInput R κ mRP t k) (ws : Fin (k + 1) → Fin m → R) : FoldProver R m t k where
  F δ i := (foldF inp.acc.β f (Sum.elim (inp.xs 0) (ws 0)) δ).coeff ((i : ℕ) + 1)
  K δ α := divQuot (bootH (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f)
      (fun j => Sum.elim (inp.xs j) (ws j)) -
    X 0 * C ((foldF inp.acc.β f (Sum.elim (inp.xs 0) (ws 0)) δ).eval α))
  out _ _ y := ⟨fig2Comb (fig2Point y) ws, 1⟩

/-- With a valid accumulator equation `∑_i pow_i(β) f_i(x_0, w_0) = e`, the verifier's
`e + ∑_{i=1}^t F_i α^i` for the honest `F_i` is `Φ*(ω_0) = ∑_i pow_i(β*) f_i(ω_0)`, with
`β*_ℓ = β_ℓ + α δ^{2^ℓ}`. Nothing is assumed about the fresh inputs. -/
theorem foldHonest_F_eval {κ m mRP n t k : ℕ} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    {inp : FoldInput R κ mRP t k} {ws : Fin (k + 1) → Fin m → R}
    (he : ∑ i : Fin n, pow inp.acc.β i * eval (Sum.elim inp.acc.x (ws 0)) (f i) = inp.acc.e)
    (δ α : R) :
    inp.acc.e + ∑ i : Fin t, (foldHonest f inp ws).F δ i * α ^ ((i : ℕ) + 1) =
      eval (Sum.elim (inp.xs 0) (ws 0))
        (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f) := by
  rw [eval_bootPhi, ← eval_foldF, eval_eq_eval_zero_add_coeff (natDegree_foldF_le _ _ _ δ) α,
    eval_foldF, ← he]
  simp only [zero_mul, add_zero]
  rfl

/-- The honest quotients pass the degree check `deg K_rs ≤ d − 2` for every input, because
`deg H ≤ d` and `deg (Y_0 F(α)) ≤ 1`. -/
theorem totalDegree_foldHonest_K_le {κ m mRP n t k d : ℕ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d)
    (inp : FoldInput R κ mRP t k) (ws : Fin (k + 1) → Fin m → R) (δ α : R) (r s : Fin (k + 1)) :
    ((foldHonest f inp ws).K δ α r s).totalDegree ≤ d - 2 := by
  set H := bootH (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f)
    fun j => Sum.elim (inp.xs j) (ws j)
  set c := (foldF inp.acc.β f (Sum.elim (inp.xs 0) (ws 0)) δ).eval α
  have hH : H.totalDegree ≤ d := (totalDegree_bootH_le _ _).trans (totalDegree_bootPhi_le _ hdeg)
  have hY : (X 0 * C c : MvPolynomial (Fin (k + 1)) R).totalDegree ≤ 1 :=
    (totalDegree_mul _ _).trans (by simpa using MvPolynomial.totalDegree_X_le (R := R) (0 : Fin (k + 1)))
  have hsub := totalDegree_sub H (X 0 * C c)
  exact (totalDegree_divQuot_le (H - X 0 * C c) r s).trans (by omega)

/-- D.4's norm bound for the folded witness (lines 1211–1216): with `v_0 = 1`, `‖v_j‖_op ≤ T` for
`j ≥ 1`, `‖w_0‖ ≤ γ` and `‖w_j‖ ≤ B` for `j ≥ 1`, `‖∑_j L_j(v) w_j‖ ≤ γ + (2kT + 1) B`. The first
coefficient `v_1 − v_0 = v_1 − 1` has operator norm at most `T + 1` and the others at most `2T`,
so `T` may be `0`. -/
theorem vecNorm_fig2Comb_le_acc {k : ℕ} {N : NormModel R} {T γ B m : ℕ} {v : Fin (k + 1) → R}
    (h0 : v 0 = 1) (hv : ∀ i : Fin k, N.opNorm (v i.succ) ≤ T) {w : Fin (k + 1) → Fin m → R}
    (hw0 : N.vecNorm (w 0) ≤ γ) (hw : ∀ i : Fin k, N.vecNorm (w i.succ) ≤ B) :
    N.vecNorm (fig2Comb v w) ≤ γ + (2 * k * T + 1) * B := by
  refine N.vecNorm_le_iff.mpr fun c => ?_
  simp only [fig2Comb]
  rw [Fin.sum_univ_succ, eval_lagrange_castSucc_zero, h0, one_mul]
  simp only [eval_lagrange_succ_castSucc]
  have hop : ∀ i : Fin k,
      N.opNorm (v i.succ - v i.castSucc) ≤ 2 * T + if (i : ℕ) = 0 then 1 else 0 := fun i => by
    refine (N.opNorm_sub_le _ _).trans ?_
    have h1 := hv i
    rcases Fin.eq_zero_or_eq_succ i.castSucc with h | ⟨j, h⟩
    · have hi : (i : ℕ) = 0 := by simpa using congrArg Fin.val h
      have := N.opNorm_one_le
      rw [h, h0, ite_eq_left hi]
      omega
    · have := hv j
      rw [h]
      split_ifs <;> omega
  have hcount : ∑ i : Fin k, (if (i : ℕ) = 0 then 1 else 0) ≤ 1 := by
    cases k <;> simp
  have hsum : N.norm (∑ i : Fin k, (v i.succ - v i.castSucc) * w i.succ c) ≤
      (2 * k * T + 1) * B := by
    refine (N.norm_sum_le _ _).trans ?_
    calc ∑ i : Fin k, N.norm ((v i.succ - v i.castSucc) * w i.succ c)
        ≤ ∑ i : Fin k, (2 * T + if (i : ℕ) = 0 then 1 else 0) * B := sum_le_sum fun i _ =>
          (N.norm_mul_le _ _).trans (Nat.mul_le_mul (hop i) ((N.norm_le_vecNorm _ c).trans (hw i)))
      _ = (k * (2 * T) + ∑ i : Fin k, (if (i : ℕ) = 0 then 1 else 0)) * B := by
          rw [← sum_mul, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, smul_eq_mul]
      _ ≤ (2 * k * T + 1) * B := Nat.mul_le_mul_right _ (by nlinarith [hcount])
  exact (N.norm_add_le _ _).trans (Nat.add_le_add ((N.norm_le_vecNorm _ c).trans hw0) hsum)

/-- PGL-Fold completeness (Theorem 2, lines 507–511; D.4 "Correctness", lines 1201–1241), with
ERR-PGL-001 and ERR-PGL-002 applied. Take an accumulator `((t_0, x_0, β, e); (w_0, 1))` in
`Ξ^acc_{γ,1}`, fresh inputs `((t_j, x_j); (w_j, 1))` in `Ξ^fold_{B,1}`, and constraints with
`deg f_i ≤ d` and `f(0) = 0`. For every `δ`, `α` and `y_1, …, y_k ∈ C`, the honest quotients pass
the degree check `deg K_rs ≤ d − 2`, and the verifier's output instance with the honest witness
`(∑_j L_j(y) w_j, 1)` lies in `Ξ^acc_{γ',1}` with `γ' = γ + (2kT + 1)B`. -/
theorem fold_complete {κ m mRP n t k d γ B : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hf0 : ∀ i, eval 0 (f i) = 0)
    {inp : FoldInput R κ mRP t k} {ws : Fin (k + 1) → Fin m → R}
    (hacc : AccRel N A f γ 1 inp.acc ⟨ws 0, 1⟩)
    (hfresh : ∀ j, FoldRel N A f B 1 (inp.fresh j) ⟨ws j.succ, 1⟩) (δ α : R) {y : Fin k → R}
    (hy : ∀ j, y j ∈ Ch.C) :
    (∀ r s, r ≤ s → ((foldHonest f inp ws).K δ α r s).totalDegree ≤ d - 2) ∧
      AccRel N A f (γ + (2 * k * Ch.T + 1) * B) 1
        (foldVerifier inp δ α ((foldHonest f inp ws).F δ) ((foldHonest f inp ws).K δ α) y)
        ((foldHonest f inp ws).out δ α y) := by
  obtain ⟨-, hA0, hn0, he⟩ := hacc
  dsimp only at hA0 hn0 he
  rw [one_smul] at hn0
  set Φ := bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f
  set ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R := fun j => Sum.elim (inp.xs j) (ws j)
  set Fp := foldF inp.acc.β f (Sum.elim (inp.xs 0) (ws 0)) δ
  set K := (foldHonest f inp ws).K δ α
  have hKdef : K = divQuot (bootH Φ ω - X 0 * C (Fp.eval α)) := rfl
  have hΦ0 : eval 0 Φ = 0 := by
    rw [eval_bootPhi]
    exact sum_eq_zero fun i _ => by rw [hf0 i, mul_zero]
  have hΦacc : eval (ω 0) Φ = Fp.eval α := by
    rw [eval_bootPhi, eval_foldF]
  have hΦfresh : ∀ j : Fin k, eval (ω j.succ) Φ = 0 := fun j => by
    rw [eval_bootPhi]
    exact sum_eq_zero fun i _ => by
      rw [show eval (ω j.succ) (f i) = 0 from (hfresh j).2.2.2 i, mul_zero]
  have hL0 : lagrange R (k + 1) (0 : Fin (k + 1)).castSucc = X 0 := by
    rw [Fin.castSucc_zero, lagrange_zero,
      show (0 : Fin (k + 2)) = (0 : Fin (k + 1)).castSucc from rfl, yVar_castSucc]
  have hdefect : bootH Φ ω - X 0 * C (Fp.eval α) = bootDefect Φ ω := by
    rw [bootH_eq hΦ0 ω, Fin.sum_univ_succ, hL0, hΦacc]
    simp only [hΦfresh, map_zero, mul_zero, sum_const_zero, add_zero]
    ring
  have hH : bootH Φ ω = X 0 * C (Fp.eval α) + quotPart K := by
    rw [hKdef, quotPart_divQuot (by rw [hdefect]; exact bootDefect_mem Φ ω)]
    ring
  have hFexp : Fp.eval α =
      inp.acc.e + ∑ i : Fin t, (foldHonest f inp ws).F δ i * α ^ ((i : ℕ) + 1) := by
    rw [foldHonest_F_eval he, hΦacc]
  have hAj : ∀ j, A *ᵥ ws j = inp.cms j := fun j => by
    induction j using Fin.cases with
    | zero => exact hA0
    | succ j => exact (hfresh j).2.1
  refine ⟨fun r s _ => totalDegree_foldHonest_K_le hdeg inp ws δ α r s, N.opNorm_one_le, ?_, ?_, ?_⟩
  · show A *ᵥ fig2Comb (fig2Point y) ws = fig2Comb (fig2Point y) inp.cms
    rw [fig2Comb_eq_sum, fig2Comb_eq_sum, mulVec_sum_smul]
    exact sum_congr rfl fun j _ => by rw [hAj j]
  · show N.vecNorm ((1 : R) • fig2Comb (fig2Point y) ws) ≤ _
    rw [one_smul]
    refine vecNorm_fig2Comb_le_acc rfl (fun i => Ch.opNorm_le _ (hy i)) hn0 fun j => ?_
    have h := (hfresh j).2.2.1
    rwa [one_smul] at h
  · rw [← eval_bootPhi]
    show eval (Sum.elim (fig2Comb (fig2Point y) inp.xs) (fig2Comb (fig2Point y) ws)) Φ =
      inp.acc.e + ∑ i : Fin t, (foldHonest f inp ws).F δ i * α ^ ((i : ℕ) + 1) +
        ∑ r, ∑ s, if r ≤ s then eval (fig2Point y) (K r s) * eval (fig2Point y) (zPoly R r s)
          else 0
    rw [sum_elim_fig2Comb, ← eval_bootH, hH, map_add, map_mul, eval_X, eval_C, eval_quotPart,
      ← hFexp]
    simp only [eval_zPoly]
    rw [show fig2Point y 0 = 1 from rfl, one_mul]

end ProtogaLattice.Protocols
