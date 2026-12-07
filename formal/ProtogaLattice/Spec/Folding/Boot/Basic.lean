import ProtogaLattice.Foundations.Polynomials.Division
import ProtogaLattice.Foundations.Polynomials.Interpolation
import PGLToMathlib.Algebra.MvPolynomial.Grid
import ProtogaLattice.Spec.Folding.PGLFold.Verifier
import ProtogaLattice.Foundations.Commitments.Ajtai
import Mathlib.Tactic.LinearCombination

/-!
# PGL-Boot: the verifier of Figure 3, completeness and deterministic soundness

Paper: Section 5.3 (lines 513–634), Figure 3 (lines 640–715), Theorem 3 (line 719) and
Appendix D.5 (lines 1385–1436) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Index mapping. Figure 3 has `k'` variables `Y_0, …, Y_{k'-1}`, `k'` digits `ω_0, …, ω_{k'-1}`,
and a ghost zero witness whose coefficient is `L_{k'} = 1 - Y_{k'-1}` (line 632). The first part
of the file has `k = k'`:

* `X i : MvPolynomial (Fin k) R` is `Y_i`;
* `lagrange R k j.castSucc` for `j : Fin k` is Figure 3's `L_j` (`L_0 = Y_0`, `L_j = Y_j - Y_{j-1}`);
* `lagrange R k (Fin.last k) = 1 - Y_{k-1}` is the ghost's coefficient, and the digits followed by
  the ghost are `Fin.lastCases 0 ω`, the witness vector of `interpolationDefect`;
* `f` is `Φ = ∑_i pow_i(β) f_i` (D.5, line 1419, `bootPhi`), one polynomial map since `β` is fixed
  in PGL-Boot, so `e = Φ(∑_j b^j ω_j)` and `e_j = Φ(ω_j)`. Its variables are those of
  `(x_RP, w)`, `Fin m_RP ⊕ Fin m`.

`D_j = ∑_{i ≤ j} b^i` (line 634) gives `L_j(D) = b^j` (`eval_bootPoint_lagrange`). The honest
prover's quotient part `P = ∑_{r ≤ s} Z_rs K_rs` is Theorem 1's defect (`bootDefect_mem`), and any
decomposition `H = ∑_j L_j e_j + P` forces `∑_j b^j e_j = e - P(D)` (`bootDCheck`), the corrected
sign of ERR-PGL-004.

The protocol. Here `k' = k + 1`, so the verifier fixes `y_0 ← 1` and samples `y_1, …, y_k`, the
point being `fig2Point y`. `BootMsg` is the prover's message, `bootChecks` the verifier's three
checks, `bootVerifier` its output instance and `bootHonest` the honest prover. The digits of
`x_RP` are an input of `bootVerifier`: Figure 3 has the verifier compute them (line 650), and the
theorems assume `∑_j b^j x_j = x_RP`.

* `boot_complete` (Theorem 3, completeness, D.5 "Correctness"): from a valid accumulator and a
  digit decomposition `w = ∑_j b^j w_j` with every `‖w_j‖ ≤ b - 1`, the honest message passes the
  three checks, including `deg K_rs ≤ d - 2`, and at every challenge the output lies in `Ξ^acc`
  with norm bound `(2Tk + 1)(b - 1)`. This needs `T ≥ 1`, because `y_0 = 1` is not a challenge
  and D.5 bounds `‖y_1 - y_0‖_op` by `2T`.
* `boot_sound` (Theorem 3's algebraic core, D.5 "Soundness"): if the checks pass and fixed openings
  `w̄_j` of the `t_j` satisfy the output equation at every challenge in `S^k`, for a sampling set
  `S` with `d < |S|`, then
  `w̄ = ∑_j b^j w̄_j` opens `t` and satisfies the input accumulator equation. The grid lemma
  `MvPolynomial.eq_zero_of_eval_grid` replaces Lemma 1, and the identity on the `y_0 = 1` slice is evaluated
  at `D`, which lies on that slice (`D_0 = 1`).
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
open scoped Matrix

variable {R : Type*} [CommRing R] {k : ℕ} {σ : Type*}

/-- Section 5.3's evaluation point (line 634): `D_j = ∑_{i=0}^{j} b^i`. -/
def bootPoint (b : R) (k : ℕ) : Fin k → R :=
  fun j => ∑ i ∈ range (j + 1), b ^ i

/-- `H(Y) = f(∑_{j<k'} L_j(Y) ω_j)` (Figure 3, line 660). -/
noncomputable def bootH (f : MvPolynomial σ R) (ω : Fin k → σ → R) : MvPolynomial (Fin k) R :=
  aeval (fun c => ∑ j : Fin k, lagrange R k j.castSucc * C (ω j c)) f

/-- The honest prover's quotient part: Theorem 1's defect for the digits and the ghost zero. -/
noncomputable def bootDefect (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    MvPolynomial (Fin k) R :=
  interpolationDefect f (Fin.lastCases 0 ω)

theorem eval_bootPoint_yVar (b : R) {j : Fin (k + 1)} (hj : (j : ℕ) < k) :
    eval (bootPoint b k) (yVar R k j) = ∑ i ∈ range (j + 1), b ^ i := by
  rw [yVar_eq, dite_eq_left hj, eval_X]
  rfl

/-- `L_j(D) = b^j` for every digit index `j < k'` (Theorem 3, line 719). -/
theorem eval_bootPoint_lagrange (b : R) (j : Fin k) :
    eval (bootPoint b k) (lagrange R k j.castSucc) = b ^ (j : ℕ) := by
  obtain ⟨n, rfl⟩ : ∃ n, k = n + 1 := ⟨k - 1, by have := j.pos; omega⟩
  induction j using Fin.cases with
  | zero =>
    rw [Fin.castSucc_zero, lagrange_zero, eval_bootPoint_yVar b (by simp)]
    simp
  | succ i =>
    rw [← Fin.succ_castSucc, lagrange_succ, map_sub, eval_bootPoint_yVar b (by simp),
      eval_bootPoint_yVar b (by simp)]
    simp [sum_range_succ _ (i + 1)]

/-- `H(v) = f(∑_j L_j(v) ω_j)`. -/
theorem eval_bootH (v : Fin k → R) (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    eval v (bootH f ω) =
      eval (fun c => ∑ j : Fin k, eval v (lagrange R k j.castSucc) * ω j c) f := by
  have hC : (eval v).comp C = RingHom.id R := RingHom.ext fun a => by simp
  simp [bootH]
  rw [hC]
  rfl

/-- `H(D) = f(∑_j b^j ω_j) = e` (D.5, line 1387). -/
theorem eval_bootPoint_bootH (b : R) (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    eval (bootPoint b k) (bootH f ω) = eval (fun c => ∑ j : Fin k, b ^ (j : ℕ) * ω j c) f := by
  simp only [eval_bootH, eval_bootPoint_lagrange]

/-- The honest prover's quotient part lies in the corrected ideal (Theorem 1). -/
theorem bootDefect_mem (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    bootDefect f ω ∈ vanishingIdeal R k :=
  interpolationDefect_mem _ _

/-- With `f(0) = 0` the ghost drops out: `H = ∑_{j<k'} L_j f(ω_j) + P` (Figure 3, line 664). -/
theorem bootH_eq {f : MvPolynomial σ R} (hf0 : eval 0 f = 0) (ω : Fin k → σ → R) :
    bootH f ω = ∑ j : Fin k, lagrange R k j.castSucc * C (eval (ω j) f) + bootDefect f ω := by
  have h0 : constantCoeff f = 0 := by simpa using hf0
  simp [bootDefect, interpolationDefect, bootH, Fin.sum_univ_castSucc, h0]

/-- The corrected `D` check (ERR-PGL-004): every decomposition `H = ∑_j L_j e_j + P` gives
`∑_j b^j e_j = e - P(D)` with `e = f(∑_j b^j ω_j)`. -/
theorem bootDCheck (b : R) {f : MvPolynomial σ R} {ω : Fin k → σ → R}
    {e : Fin k → R} {P : MvPolynomial (Fin k) R}
    (hP : bootH f ω = ∑ j : Fin k, lagrange R k j.castSucc * C (e j) + P) :
    ∑ j : Fin k, b ^ (j : ℕ) * e j =
      eval (fun c => ∑ j : Fin k, b ^ (j : ℕ) * ω j c) f - eval (bootPoint b k) P := by
  have h := congrArg (eval (bootPoint b k)) hP
  simp only [eval_bootPoint_bootH, map_add, map_sum, map_mul, eval_C,
    eval_bootPoint_lagrange] at h
  rw [h]
  ring

/-- Every `∑_j L_j(Y) c_j` with constant `c_j` has degree at most 1. -/
theorem totalDegree_sum_lagrange_le {ι : Type*} (s : Finset ι) (g : ι → Fin (k + 1)) (c : ι → R) :
    (∑ j ∈ s, lagrange R k (g j) * C (c j)).totalDegree ≤ 1 :=
  totalDegree_finsetSum_le fun j _ =>
    (totalDegree_mul _ _).trans (by simpa using totalDegree_lagrange_le (R := R) (g j))

theorem totalDegree_bootH_le (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    (bootH f ω).totalDegree ≤ f.totalDegree := by
  have h := MvPolynomial.totalDegree_aeval_le (D := 1)
    (fun c => totalDegree_sum_lagrange_le univ (fun j : Fin k => j.castSucc) fun j => ω j c) f
  rw [mul_one] at h
  exact h

theorem totalDegree_bootDefect_le (f : MvPolynomial σ R) (ω : Fin k → σ → R) :
    (bootDefect f ω).totalDegree ≤ max f.totalDegree 1 := by
  set w : Fin (k + 1) → σ → R := Fin.lastCases 0 ω
  have h1 : (aeval (fun c => ∑ j, lagrange R k j * C (w j c)) f).totalDegree ≤ f.totalDegree := by
    have h := MvPolynomial.totalDegree_aeval_le (D := 1)
      (fun c => totalDegree_sum_lagrange_le univ (fun j => j) fun j => w j c) f
    rwa [mul_one] at h
  have h2 : (∑ j, lagrange R k j * C (eval (w j) f)).totalDegree ≤ 1 :=
    totalDegree_sum_lagrange_le univ (fun j => j) fun j => eval (w j) f
  exact (totalDegree_sub _ _).trans (max_le_max h1 h2)

/-! ## The protocol with `k' = k + 1` digits -/

/-- `Φ = ∑_i pow_i(β) f_i` (D.5, line 1419). -/
noncomputable def bootPhi {n t : ℕ} (β : Fin t → R) (f : Fin n → MvPolynomial σ R) :
    MvPolynomial σ R :=
  ∑ i : Fin n, C (pow β i) * f i

theorem eval_bootPhi {n t : ℕ} (β : Fin t → R) (f : Fin n → MvPolynomial σ R) (v : σ → R) :
    eval v (bootPhi β f) = ∑ i : Fin n, pow β i * eval v (f i) := by
  simp [bootPhi]

theorem totalDegree_bootPhi_le {n t d : ℕ} (β : Fin t → R) {f : Fin n → MvPolynomial σ R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) : (bootPhi β f).totalDegree ≤ d :=
  totalDegree_finsetSum_le fun i _ => (totalDegree_mul _ _).trans (by simpa using hdeg i)

/-- Figure 3's prover message with `k' = k + 1` digits: commitments `t_j`, errors `e_j`, and
quotients `K_rs` in `Y_0, …, Y_k`, of which only the entries with `r ≤ s` are read
(ERR-PGL-001). -/
structure BootMsg (R : Type*) [CommRing R] (κ k : ℕ) where
  cms : Fin (k + 1) → Fin κ → R
  es : Fin (k + 1) → R
  K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R

/-- Figure 3's three checks with ERR-PGL-001 and ERR-PGL-004 applied: `deg K_rs ≤ d − 2` for
`r ≤ s`, `∑_j b^j t_j = t`, and `∑_j b^j e_j = e − ∑_{r ≤ s} Z_rs(D) K_rs(D)`. -/
def bootChecks {κ mRP t : ℕ} (d : ℕ) (b : R) (inp : AccInst R κ mRP t) (msg : BootMsg R κ k) :
    Prop :=
  (∀ r s, r ≤ s → (msg.K r s).totalDegree ≤ d - 2) ∧
    ∑ j : Fin (k + 1), b ^ (j : ℕ) • msg.cms j = inp.cm ∧
    ∑ j : Fin (k + 1), b ^ (j : ℕ) * msg.es j = inp.e - eval (bootPoint b (k + 1)) (quotPart msg.K)

/-- Figure 3's verifier output with `y_0 ← 1` and challenges `y = (y_1, …, y_k)`: with
`c_j = L_j(y)`, `t* = ∑_j c_j t_j`, `x^{RP,*} = ∑_j c_j x_j^{RP}`, the same `β`, and
`e* = ∑_{r ≤ s} K_rs(y) Z_rs(y) + ∑_j c_j e_j`. The digits `x_j^{RP}` of `x^{RP}` are public. -/
noncomputable def bootVerifier {κ mRP t : ℕ} (inp : AccInst R κ mRP t)
    (xs : Fin (k + 1) → Fin mRP → R) (msg : BootMsg R κ k) (y : Fin k → R) :
    AccInst R κ mRP t where
  cm := fig2Comb (fig2Point y) msg.cms
  x := fig2Comb (fig2Point y) xs
  β := inp.β
  e := eval (fig2Point y) (quotPart msg.K) +
    ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * msg.es j

/-- Figure 3's honest prover, from the digits `ws` of the witness and `xs` of `x^{RP}`:
`t_j = A w_j`, `e_j = Φ(ω_j)` with `ω_j = (x_j^{RP}, w_j)`, and the quotients `divQuot` of the
defect `H − ∑_j L_j e_j`. -/
noncomputable def bootHonest {κ m mRP n t : ℕ} (A : Matrix (Fin κ) (Fin m) R) (β : Fin t → R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R) (xs : Fin (k + 1) → Fin mRP → R)
    (ws : Fin (k + 1) → Fin m → R) : BootMsg R κ k where
  cms j := A *ᵥ ws j
  es j := eval (Sum.elim (xs j) (ws j)) (bootPhi β f)
  K := divQuot (bootDefect (bootPhi β f) fun j => Sum.elim (xs j) (ws j))

theorem fig2Comb_eq_sum {m : ℕ} (y : Fin (k + 1) → R) (w : Fin (k + 1) → Fin m → R) :
    fig2Comb y w = ∑ j, eval y (lagrange R (k + 1) j.castSucc) • w j := by
  funext c
  simp [fig2Comb]

theorem sum_elim_fig2Comb {m mRP : ℕ} (y : Fin (k + 1) → R) (xs : Fin (k + 1) → Fin mRP → R)
    (ws : Fin (k + 1) → Fin m → R) :
    Sum.elim (fig2Comb y xs) (fig2Comb y ws) = fun c =>
      ∑ j : Fin (k + 1), eval y (lagrange R (k + 1) j.castSucc) * Sum.elim (xs j) (ws j) c := by
  funext c
  cases c <;> rfl

theorem sum_elim_digits {m mRP : ℕ} (b : R) (xs : Fin k → Fin mRP → R) (ws : Fin k → Fin m → R) :
    (fun c => ∑ j : Fin k, b ^ (j : ℕ) * Sum.elim (xs j) (ws j) c) =
      Sum.elim (∑ j : Fin k, b ^ (j : ℕ) • xs j) (∑ j : Fin k, b ^ (j : ℕ) • ws j) := by
  funext c
  cases c <;> simp

theorem eval_lagrange_castSucc_zero (v : Fin (k + 1) → R) :
    eval v (lagrange R (k + 1) (0 : Fin (k + 1)).castSucc) = v 0 := by
  rw [Fin.castSucc_zero, lagrange_zero,
    show (0 : Fin (k + 2)) = (0 : Fin (k + 1)).castSucc from rfl, yVar_castSucc, eval_X]

theorem eval_lagrange_succ_castSucc (v : Fin (k + 1) → R) (i : Fin k) :
    eval v (lagrange R (k + 1) i.succ.castSucc) = v i.succ - v i.castSucc := by
  rw [← Fin.succ_castSucc, lagrange_succ, Fin.succ_castSucc, yVar_castSucc, yVar_castSucc]
  simp

/-- D.5's norm bound for the folded witness: with `v_0 = 1`, every `‖v_j‖_op ≤ T` and every
`‖w_j‖ ≤ B`, `‖∑_j L_j(v) w_j‖ ≤ (2Tk + 1) B`, since `L_0(v) = 1` and
`L_j(v) = v_j − v_{j−1}`. -/
theorem vecNorm_fig2Comb_le {N : NormModel R} {T B m : ℕ} {v : Fin (k + 1) → R} (h0 : v 0 = 1)
    (hv : ∀ j, N.opNorm (v j) ≤ T) {w : Fin (k + 1) → Fin m → R}
    (hw : ∀ j, N.vecNorm (w j) ≤ B) : N.vecNorm (fig2Comb v w) ≤ (2 * T * k + 1) * B := by
  refine N.vecNorm_le_iff.mpr fun c => ?_
  have hw' : ∀ j, N.norm (w j c) ≤ B := fun j => (N.norm_le_vecNorm _ c).trans (hw j)
  simp only [fig2Comb]
  rw [Fin.sum_univ_succ, eval_lagrange_castSucc_zero, h0, one_mul]
  simp only [eval_lagrange_succ_castSucc]
  refine (N.norm_add_le _ _).trans ?_
  have hsum : N.norm (∑ i : Fin k, (v i.succ - v i.castSucc) * w i.succ c) ≤ k * (2 * T * B) := by
    refine (N.norm_sum_le _ _).trans ?_
    calc ∑ i : Fin k, N.norm ((v i.succ - v i.castSucc) * w i.succ c)
        ≤ ∑ _i : Fin k, 2 * T * B := sum_le_sum fun i _ => by
          have h1 := hv i.succ
          have h2 := hv i.castSucc
          exact (N.norm_mul_le _ _).trans
            (Nat.mul_le_mul ((N.opNorm_sub_le _ _).trans (by omega)) (hw' _))
      _ = k * (2 * T * B) := by simp
  calc N.norm (w 0 c) + N.norm (∑ i : Fin k, (v i.succ - v i.castSucc) * w i.succ c)
      ≤ B + k * (2 * T * B) := Nat.add_le_add (hw' 0) hsum
    _ = (2 * T * k + 1) * B := by ring

/-- PGL-Boot completeness (Theorem 3, D.5 "Correctness"), with ERR-PGL-001 and ERR-PGL-004
applied. Take a valid input accumulator `((t, x, β, e); w)` and a digit decomposition
`w = ∑_j b^j w_j`, `x = ∑_j b^j x_j` with every `‖w_j‖ ≤ b − 1` (its existence is ERR-PGL-011).
The honest message passes the three checks, including `deg K_rs ≤ d − 2`, and at every challenge
`y_1, …, y_k ∈ C` the output, with witness `∑_j c_j w_j` and slack `1`, lies in `Ξ^acc` with
norm bound `(2Tk + 1)(b − 1)`. Theorem 3's `γ = (2T(k' − 1) + 1) b` is larger. -/
theorem boot_complete {κ m mRP n t d b γ' : ℕ} {N : NormModel R} (Ch : ChallengeSet N)
    (hT : 1 ≤ Ch.T) {A : Matrix (Fin κ) (Fin m) R} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) (hf0 : ∀ i, eval 0 (f i) = 0)
    {inp : AccInst R κ mRP t} {w : Fin m → R} (hacc : AccRel N A f γ' 1 inp ⟨w, 1⟩)
    {xs : Fin (k + 1) → Fin mRP → R} {ws : Fin (k + 1) → Fin m → R}
    (hxs : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • xs j = inp.x)
    (hws : ∑ j : Fin (k + 1), (b : R) ^ (j : ℕ) • ws j = w)
    (hnorm : ∀ j, N.vecNorm (ws j) ≤ b - 1) :
    bootChecks d (b : R) inp (bootHonest A inp.β f xs ws) ∧
      ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        AccRel N A f ((2 * Ch.T * k + 1) * (b - 1)) 1
          (bootVerifier inp xs (bootHonest A inp.β f xs ws) y) ⟨fig2Comb (fig2Point y) ws, 1⟩ := by
  obtain ⟨-, hA, -, he⟩ := hacc
  dsimp only at hA he
  set msg := bootHonest A inp.β f xs ws
  set Φ := bootPhi inp.β f
  set ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R := fun j => Sum.elim (xs j) (ws j)
  have hΦ0 : eval 0 Φ = 0 := by
    rw [eval_bootPhi]
    exact sum_eq_zero fun i _ => by rw [hf0 i, mul_zero]
  have hP : quotPart msg.K = bootDefect Φ ω := quotPart_divQuot (bootDefect_mem _ _)
  have hH : bootH Φ ω =
      ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc * C (msg.es j) + quotPart msg.K := by
    rw [hP]
    exact bootH_eq hΦ0 ω
  refine ⟨⟨fun r s _ => ?_, ?_, ?_⟩, fun y hy => ⟨N.opNorm_one_le, ?_, ?_, ?_⟩⟩
  · have h1 := totalDegree_divQuot_le (bootDefect Φ ω) r s
    have h2 := totalDegree_bootDefect_le Φ ω
    have h3 : Φ.totalDegree ≤ d := totalDegree_bootPhi_le inp.β hdeg
    exact h1.trans (by omega)
  · rw [← hA, ← hws, mulVec_sum_smul]
    rfl
  · rw [bootDCheck (b : R) hH, sum_elim_digits, hxs, hws, eval_bootPhi, he]
  · show A *ᵥ fig2Comb (fig2Point y) ws = fig2Comb (fig2Point y) msg.cms
    rw [fig2Comb_eq_sum, fig2Comb_eq_sum, mulVec_sum_smul]
    rfl
  · rw [one_smul]
    refine vecNorm_fig2Comb_le rfl (fun j => ?_) hnorm
    induction j using Fin.cases with
    | zero => exact N.opNorm_one_le.trans hT
    | succ i => exact Ch.opNorm_le _ (hy i)
  · rw [← eval_bootPhi]
    show eval (Sum.elim (fig2Comb (fig2Point y) xs) (fig2Comb (fig2Point y) ws)) Φ =
      eval (fig2Point y) (quotPart msg.K) +
        ∑ j : Fin (k + 1), eval (fig2Point y) (lagrange R (k + 1) j.castSucc) * msg.es j
    rw [sum_elim_fig2Comb, ← eval_bootH, hH]
    simp [add_comm]

/-- PGL-Boot soundness, deterministic algebraic core (Theorem 3, D.5 "Soundness"), with
ERR-PGL-001 and ERR-PGL-004 applied. Let the challenge set `S` be a finite sampling set with
`d < |S|`, `d ≥ 2` and `deg f_i ≤ d`. Suppose the message passes the three checks, the openings
`w̄_j` satisfy `A w̄_j = t_j`, and at every challenge `y_1, …, y_k ∈ S` the output equation holds
for the witness `∑_j c_j(y) w̄_j`. Then `w̄ = ∑_j b^j w̄_j` satisfies `A w̄ = t` and the input
accumulator equation `∑_i pow_i(β) f_i(x, w̄) = e`.

Assumed: one set of openings `w̄_j` serves every challenge. D.5 obtains this from MSIS binding.
Not modelled: the norm bounds of the extraction, `γ_ext` and the slack `(2T)^{k'}`. D.5's
per-digit `Φ(w̄_j) = e_j` is not concluded; it is false (ERR-PGL-010) and not needed. -/
theorem boot_sound {κ m mRP n t d : ℕ} {S : Finset R}
    (hS : ∀ c ∈ S, ∀ c' ∈ S, c ≠ c' → c - c' ∈ nonZeroDivisors R) (hd : 2 ≤ d)
    (hcard : d < S.card) {A : Matrix (Fin κ) (Fin m) R}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R} (hdeg : ∀ i, (f i).totalDegree ≤ d) {b : R}
    {inp : AccInst R κ mRP t} {xs : Fin (k + 1) → Fin mRP → R}
    (hxs : ∑ j : Fin (k + 1), b ^ (j : ℕ) • xs j = inp.x) {msg : BootMsg R κ k}
    (hchk : bootChecks d b inp msg) {wbar : Fin (k + 1) → Fin m → R}
    (hopen : ∀ j, A *ᵥ wbar j = msg.cms j)
    (hout : ∀ y : Fin k → R, (∀ j, y j ∈ S) →
      ∑ i : Fin n, pow inp.β i *
          eval (Sum.elim (bootVerifier inp xs msg y).x (fig2Comb (fig2Point y) wbar)) (f i) =
        (bootVerifier inp xs msg y).e) :
    A *ᵥ (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j) = inp.cm ∧
      ∑ i : Fin n, pow inp.β i *
          eval (Sum.elim inp.x (∑ j : Fin (k + 1), b ^ (j : ℕ) • wbar j)) (f i) = inp.e := by
  obtain ⟨hK, hcm, hD⟩ := hchk
  refine ⟨by rw [mulVec_sum_smul]; simp only [hopen]; exact hcm, ?_⟩
  set Φ := bootPhi inp.β f
  set ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R := fun j => Sum.elim (xs j) (wbar j)
  set E : MvPolynomial (Fin (k + 1)) R :=
    ∑ j : Fin (k + 1), lagrange R (k + 1) j.castSucc * C (msg.es j) with hE
  set Ψ : MvPolynomial (Fin (k + 1)) R := bootH Φ ω - (E + quotPart msg.K) with hΨ
  set Ψ' : MvPolynomial (Fin k) R := aeval (Fin.cons 1 X) Ψ with hΨ'
  have heval : ∀ y : Fin k → R, eval y Ψ' = eval (fig2Point y) Ψ := fun y => by
    have hpt : (fun i => eval y ((Fin.cons 1 X : Fin (k + 1) → MvPolynomial (Fin k) R) i)) =
        fig2Point y := by
      funext i
      induction i using Fin.cases <;> simp [fig2Point]
    rw [hΨ', MvPolynomial.eval_aeval_eq_eval, hpt]
  have hdegΨ : Ψ.totalDegree ≤ d := by
    refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_add _ _).trans (max_le ?_ ?_)))
    · exact (totalDegree_bootH_le Φ ω).trans (totalDegree_bootPhi_le inp.β hdeg)
    · exact (totalDegree_sum_lagrange_le univ (fun j : Fin (k + 1) => j.castSucc) msg.es).trans
        (by omega)
    · exact totalDegree_quotPart_le hd hK
  have hdegΨ' : Ψ'.totalDegree ≤ d := by
    refine (MvPolynomial.totalDegree_aeval_le (D := 1) (fun i => ?_) Ψ).trans (by simpa using hdegΨ)
    induction i using Fin.cases with
    | zero => simp
    | succ i => simpa using MvPolynomial.totalDegree_X_le (R := R) i
  have hzero : Ψ' = 0 := by
    refine MvPolynomial.eq_zero_of_eval_grid hS hcard (fun i => (degreeOf_le_totalDegree _ i).trans hdegΨ')
      fun y hy => ?_
    have h := hout y hy
    rw [← eval_bootPhi, bootVerifier, sum_elim_fig2Comb, ← eval_bootH] at h
    rw [heval, hΨ, map_sub, map_add, h, hE]
    simp [add_comm]
  have hDpt : bootPoint b (k + 1) = fig2Point (Fin.tail (bootPoint b (k + 1))) := by
    rw [fig2Point, ← Fin.cons_self_tail (bootPoint b (k + 1))]
    simp [bootPoint]
  have hΨD : eval (bootPoint b (k + 1)) Ψ = 0 := by
    rw [hDpt, ← heval, hzero, map_zero]
  rw [hΨ, map_sub, map_add, eval_bootPoint_bootH, sum_elim_digits, hxs, hE] at hΨD
  simp only [map_sum, map_mul, eval_C, eval_bootPoint_lagrange] at hΨD
  rw [← eval_bootPhi]
  linear_combination hΨD + hD

end ProtogaLattice.Protocols
