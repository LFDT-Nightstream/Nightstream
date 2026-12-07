import ProtogaLattice.Proofs.Folding.PGLFold.Cheat
import ProtogaLattice.Spec.Folding.Boot.Basic
import tests.Meta.AxiomAudit
import Mathlib.Algebra.Field.ZMod
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.ZMod.ValMinAbs
import Mathlib.Tactic.NormNum.Prime
import Mathlib.RingTheory.MvPolynomial.Homogeneous

/-!
# Counterexamples to Section 5.2 as printed

Each section states a claim of the paper as a `Prop`, as literally as the paper allows, and refutes
it on a concrete instance over `ZMod 11` or `ℤ`, or over every nontrivial commutative ring. Numeric
facts are discharged by `decide`, `norm_num` or `ring`, so the kernel checks them. Errata IDs refer
to the repository's `paper/errata.md`.

Conventions for Figure 2 (lines 531–603). There are `k` fresh witnesses and `k + 1` challenge
variables `Y_0, …, Y_k`; the ghost zero witness of Definition 10 contributes `L_{k+1} · 0 = 0` and
is omitted. We specialise to one constraint row (`n = 1`): then `t = ⌈log n⌉ = 0`, `β` is empty,
`pow_1(β*) = 1`, `F(X) = f(w_0)` and `F(α) = e = f(w_0)`, so `H(Y) = f(∑_j L_j(Y) w_j)`. A claim
that must hold for all `n` in particular holds for `n = 1`, so refuting the `n = 1` case refutes the
general one.

Section (g) also checks a positive example. Section (h) states the knowledge
soundness of Theorem 2 for every `n`, over the relations of Definition 6 and the norm model.
Section (i) refutes PGL-Boot's choice of the decomposition base, and section (j) shows that the
grid lemma replacing Lemma 1 needs its sampling-set hypothesis. Section (k) shows that Definition 6
admits the slack `s = 0`, which empties its norm clause. Section (l) refutes section (h)'s claim
again when every constraint is homogeneous of degree `d`.
-/

namespace ProtogaLattice.Tests.Counterexamples

open MvPolynomial ProtogaLattice.Math ProtogaLattice.Algebra ProtogaLattice.Relations
  ProtogaLattice.Protocols
open scoped Matrix

/-! ## (a) Theorem 1 with the printed Definition 9 ideal (ERR-PGL-001) -/

/-- Theorem 1 as printed, with Definition 9's ideal. The hypothesis that the `Y_j` and `1 - Y_j` be
"invertible or zero" is omitted: the `Y_j` are indeterminates, and the conclusion is a statement
about polynomials. -/
def LiteralTheorem1 (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m : ℕ) (f : MvPolynomial (Fin m) R) (w : Fin (k + 1) → Fin m → R),
    interpolationDefect f w ∈ Literal.vanishingIdeal R k

/-- `(Y_0, Y_1) = (1, 0)` is a zero of every Definition 9 generator at `k = 2`. -/
theorem literal_generators_vanish :
    ∀ i j : Fin 2, ((i : ℕ) = j ∨ (j : ℕ) + 1 = i) →
      (![1, 0] : Fin 2 → ZMod 11) i * ((![1, 0] : Fin 2 → ZMod 11) j - 1) = 0 := by
  decide

/-- With `f(w) = w²` and `(w_0, w_1, w_2) = (0, 1, 0)`, the defect takes the value `2` at
`(Y_0, Y_1) = (1, 0)`, where the Definition 9 ideal vanishes. -/
theorem literal_theorem1_false : ¬ LiteralTheorem1 (ZMod 11) 2 := by
  intro h
  have hmem := h 1 (X 0 ^ 2) ![![0], ![1], ![0]]
  have hker := span_le_ker_eval (fun i j : Fin 2 => (i : ℕ) = j ∨ (j : ℕ) + 1 = i) ![1, 0]
    literal_generators_vanish hmem
  rw [RingHom.mem_ker, eval_interpolationDefect] at hker
  simp only [map_pow, eval_X, eval_lagrange] at hker
  revert hker
  decide

/-- The corrected Theorem 1 on the same instance, for contrast. -/
theorem corrected_theorem1_instance :
    interpolationDefect (X 0 ^ 2 : MvPolynomial (Fin 1) (ZMod 11)) ![![0], ![1], ![0]] ∈
      vanishingIdeal (ZMod 11) 2 :=
  interpolationDefect_mem _ _

/-! ## Figure 2 conventions

`w*(y) = ∑_{j=0}^{k} L_j(y) w_j` is `Protocols.fig2Comb`, and `fig2Comb_one` is its `k = 1` form. -/

/-- The scalar constraint `f(w) = w² + 3w` used in (b) and (d); `f(0) = 0` and `deg f = 2`. -/
noncomputable def fSq : MvPolynomial (Fin 1) (ZMod 11) :=
  X 0 ^ 2 + C 3 * X 0

theorem eval_fSq (v : Fin 1 → ZMod 11) : eval v fSq = v 0 ^ 2 + 3 * v 0 := by
  simp [fSq]

instance : Fact (1 < 11) := ⟨by decide⟩

theorem totalDegree_fSq : fSq.totalDegree ≤ 2 := by
  refine (totalDegree_add _ _).trans (max_le ?_ ?_)
  · exact (totalDegree_pow _ _).trans (by simp [totalDegree_X])
  · exact (totalDegree_mul _ _).trans (by simp [totalDegree_X])

/-! ## (b) Figure 2 as printed is not complete (ERR-PGL-002) -/

/-- Figure 2's prover step as printed (`n = 1`): for valid inputs the honest prover finds
`(K_rs)_{1 ≤ s ≤ r ≤ k}` such that, at every challenge the verifier can send (`y_0 ← 1`), the output
accumulator satisfies the relation: `f(w*(y)) = e* = F(α) + ∑_{s ≤ r} K_rs(y) Z_rs(y)`, with
`Z_rs = Y_r (Y_s - 1)`. This evaluation reading is weaker than the printed polynomial identity
`H(Y) = F(α) + ∑ K_rs Z_rs`, so its failure implies the failure of the printed one. No degree bound
is imposed on `K_rs`. -/
def LiteralFig2Complete (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m : ℕ) (f : MvPolynomial (Fin m) R) (w : Fin (k + 1) → Fin m → R),
    eval 0 f = 0 → (∀ j : Fin k, eval (w j.succ) f = 0) →
    ∃ K : Fin k → Fin k → MvPolynomial (Fin (k + 1)) R,
      ∀ y : Fin (k + 1) → R, y 0 = 1 →
        eval (fig2Comb y w) f = eval (w 0) f +
          ∑ r : Fin k, ∑ s : Fin k,
            if s ≤ r then eval y (K r s) * eval y (zPoly R r.succ s.succ) else 0

/-- The instance: `f(w) = w² + 3w`, accumulator `w_0 = 4`, fresh `w_1 = -3` (`f(-3) = 0`). -/
def wB : Fin 2 → Fin 1 → ZMod 11 := ![![4], ![-3]]

theorem fSq_wB_valid : eval 0 fSq = 0 ∧ ∀ j : Fin 1, eval (wB j.succ) fSq = 0 := by
  refine ⟨by rw [eval_fSq]; simp, fun j => ?_⟩
  rw [eval_fSq]
  revert j
  decide

/-- At `y = (1, 0)`, `Z_11(y) = 0` and `f(w*(y)) - F(α) = f(7) - f(4) = 42 ≠ 0` in `ZMod 11`. -/
theorem literal_fig2_not_complete : ¬ LiteralFig2Complete (ZMod 11) 1 := by
  intro h
  obtain ⟨K, hK⟩ := h 1 fSq wB fSq_wB_valid.1 fSq_wB_valid.2
  have hy := hK ![1, 0] rfl
  simp only [fig2Comb_one, eval_fSq, eval_zPoly, Fin.sum_univ_one] at hy
  revert hy
  generalize eval ![1, 0] (K 0 0) = κ
  revert κ
  decide

/-- Figure 2 as printed, now with the degree check `deg K_rs ≤ d - 2` and challenges restricted to
a set `S` (the paper's sampling set `C`, which need not contain `0`). -/
def LiteralFig2CompleteDeg (R : Type) [CommRing R] (k : ℕ) (S : Set R) : Prop :=
  ∀ (m d : ℕ) (f : MvPolynomial (Fin m) R) (w : Fin (k + 1) → Fin m → R),
    f.totalDegree ≤ d → eval 0 f = 0 → (∀ j : Fin k, eval (w j.succ) f = 0) →
    ∃ K : Fin k → Fin k → MvPolynomial (Fin (k + 1)) R,
      (∀ r s, (K r s).totalDegree ≤ d - 2) ∧
      ∀ y : Fin (k + 1) → R, y 0 = 1 → (∀ i : Fin k, y i.succ ∈ S) →
        eval (fig2Comb y w) f = eval (w 0) f +
          ∑ r : Fin k, ∑ s : Fin k,
            if s ≤ r then eval y (K r s) * eval y (zPoly R r.succ s.succ) else 0

/-- No constant `K_11` works on the nonzero challenges either: `ZMod 11 \ {0}` is a strong sampling
set, and `f(w*(y)) - F(α) = 9y² - 51y + 42` is not a multiple of `y(y - 1)`. -/
theorem literal_fig2_not_complete_deg :
    ¬ LiteralFig2CompleteDeg (ZMod 11) 1 {y | y ≠ 0} := by
  intro h
  obtain ⟨K, hdeg, hK⟩ := h 1 2 fSq wB totalDegree_fSq fSq_wB_valid.1 fSq_wB_valid.2
  have hconst : K 0 0 = C ((K 0 0).coeff 0) := totalDegree_eq_zero_iff_eq_C.mp (by
    simpa using hdeg 0 0)
  have key : ∀ t : ZMod 11, t ≠ 0 →
      (1 * 4 + (t - 1) * -3) ^ 2 + 3 * (1 * 4 + (t - 1) * -3) =
        (4 : ZMod 11) ^ 2 + 3 * 4 + (K 0 0).coeff 0 * (t * (t - 1)) := by
    intro t ht
    have hy := hK ![1, t] rfl (fun i => by fin_cases i; exact ht)
    simp only [Fin.sum_univ_one, le_refl, ite_true] at hy
    rw [hconst] at hy
    simpa [fig2Comb_one, eval_fSq, eval_zPoly, wB] using hy
  revert key
  generalize (K 0 0).coeff 0 = κ
  revert κ
  decide

/-! ## (c) Figure 2 as printed is not sound (ERR-PGL-002) -/

/-- Soundness of Figure 2's verifier equation as printed (`n = 1`): quotients `K_rs` for
`1 ≤ s ≤ r ≤ k` with `Z_rs = Y_r (Y_s - 1)`, `y_0 ← 1` and `deg K_rs ≤ d - 2`. If
`f(w*(y)) = e*(y) = F(α) + ∑_{s ≤ r} K_rs(y) Z_rs(y)` at every challenge, then every fresh witness
satisfies `f(w_j) = 0`. The adversary chooses the accumulator `w_0` too. -/
def LiteralFig2Sound (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m d : ℕ) (f : MvPolynomial (Fin m) R) (w : Fin (k + 1) → Fin m → R)
    (K : Fin k → Fin k → MvPolynomial (Fin (k + 1)) R),
    f.totalDegree ≤ d → eval 0 f = 0 → (∀ r s, (K r s).totalDegree ≤ d - 2) →
    (∀ y : Fin (k + 1) → R, y 0 = 1 →
      eval (fig2Comb y w) f = eval (w 0) f +
        ∑ r : Fin k, ∑ s : Fin k,
          if s ≤ r then eval y (K r s) * eval y (zPoly R r.succ s.succ) else 0) →
    ∀ j : Fin k, eval (w j.succ) f = 0

/-- `f(w) = w² - w`, whose roots are `0` and `1`; `f(0) = 0` and `deg f = 2`. -/
noncomputable def fBool : MvPolynomial (Fin 1) (ZMod 11) :=
  X 0 ^ 2 - X 0

theorem eval_fBool (v : Fin 1 → ZMod 11) : eval v fBool = v 0 ^ 2 - v 0 := by
  simp [fBool]

theorem totalDegree_fBool : fBool.totalDegree ≤ 2 := by
  refine (totalDegree_sub _ _).trans (max_le ?_ ?_)
  · exact (totalDegree_pow _ _).trans (by simp [totalDegree_X])
  · simp [totalDegree_X]

/-- The instance of `errata_examples.py`: accumulator `w_0 = 0`, fresh `w_1 = -1` with
`f(w_1) = 2 ≠ 0`. All values are ternary. -/
def wS : Fin 2 → Fin 1 → ZMod 11 := ![![0], ![-1]]

/-- `f(w*(1, y)) - f(w_0) = f(1 - y) = y(y - 1) = Z_11(1, y)`, so the constant quotient `K_11 = 1`
passes at every challenge. -/
theorem literal_fig2_not_sound : ¬ LiteralFig2Sound (ZMod 11) 1 := by
  intro h
  have hfresh := h 1 2 fBool wS (fun _ _ => 1) totalDegree_fBool (by rw [eval_fBool]; simp)
    (fun _ _ => by simp) (fun y hy0 => ?_) 0
  · revert hfresh
    rw [eval_fBool]
    decide
  · have hy : y = ![1, y 1] := by
      funext i
      fin_cases i
      · exact hy0
      · rfl
    rw [hy]
    simp [fig2Comb_one, eval_fBool, eval_zPoly, wS]
    ring

/-! ## (d) Corrected ideal with Cyclo's `y_0 ← 1`: the check misses the fresh witness (ERR-PGL-003)

This refutes the algebraic step of the soundness argument (Appendix D.4, lines 1360–1374).
Section (h) refutes the knowledge-soundness direction of Theorem 2 itself, over the relations of
Definition 6. `fig2CheatIdentity` and `foldCheatAccepts` in `tests/Paper/Claims.lean` prove the cheat
for every `f`, `n`, `k` and input. No fix is agreed with the authors. -/

/-- Soundness of the verifier equation, with the corrected generators `Z_rs = Y_r (Y_s - 1)` for
`0 ≤ r ≤ s ≤ k` (the mirrored reduced basis in the `k + 1` variables of Figure 2) and `y_0 ← 1`: if
`f(w*(y)) = e*(y)` for every challenge, with `deg K_rs ≤ d - 2`, then every fresh witness satisfies
`f(w_j) = 0`. This is what D.4 derives from `Ψ = 0` and the uniqueness of Proposition 1. -/
def CorrectedFig2Sound (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m d : ℕ) (f : MvPolynomial (Fin m) R) (w : Fin (k + 1) → Fin m → R)
    (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R),
    f.totalDegree ≤ d → eval 0 f = 0 → (∀ r s, (K r s).totalDegree ≤ d - 2) →
    (∀ y : Fin (k + 1) → R, y 0 = 1 →
      eval (fig2Comb y w) f = eval (w 0) f +
        ∑ r : Fin (k + 1), ∑ s : Fin (k + 1),
          if r ≤ s then eval y (K r s) * eval y (zPoly R r s) else 0) →
    ∀ j : Fin k, eval (w j.succ) f = 0

/-- The instance: `w_0 = 4`, fresh `w_1 = 1` with `f(1) = 4 ≠ 0`. -/
def wC : Fin 2 → Fin 1 → ZMod 11 := ![![4], ![1]]

/-- The cheating prover's constant quotients: `K_01 = 10`, `K_11 = 1`, all others `0`. Then
`f(w*(y)) - f(w_0) = (y_1 - 1)(y_1 + 10) = 10 Z_01(y) + Z_11(y)` whenever `y_0 = 1`. -/
noncomputable def kC : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11) :=
  fun r s => C (![![0, 10], ![0, 1]] r s)

theorem kC_identity : ∀ t : ZMod 11,
    (1 * 4 + (t - 1) * 1) ^ 2 + 3 * (1 * 4 + (t - 1) * 1) =
      (4 : ZMod 11) ^ 2 + 3 * 4 +
        ∑ r : Fin 2, ∑ s : Fin 2,
          if r ≤ s then ![![0, 10], ![0, 1]] r s * ((![1, t] : Fin 2 → ZMod 11) r *
            ((![1, t] : Fin 2 → ZMod 11) s - 1)) else 0 := by
  decide

theorem corrected_fig2_not_sound : ¬ CorrectedFig2Sound (ZMod 11) 1 := by
  intro h
  have hfresh := h 1 2 fSq wC kC totalDegree_fSq (by rw [eval_fSq]; simp)
    (fun r s => by simp [kC]) (fun y hy0 => ?_) 0
  · revert hfresh
    rw [eval_fSq]
    decide
  · have hy : y = ![1, y 1] := by
      funext i
      fin_cases i
      · exact hy0
      · rfl
    rw [hy]
    simpa [fig2Comb_one, eval_fSq, eval_zPoly, kC, wC] using kC_identity (y 1)

/-! ## PGL-Boot conventions

Indices follow `Spec.Folding.Boot.Basic`: `k'` digits `ω_0, …, ω_{k'-1}`, variables `Y_0, …, Y_{k'-1}`,
`L_j = lagrange R k' j.castSucc`, and `D_j = ∑_{i ≤ j} b^i`. The scalar `f` stands for
`Φ = ∑_i pow_i(β) f_i` (D.5, line 1419), a single polynomial map because `β` is fixed. -/

/-! ## (e) PGL-Boot's `D` check as printed (ERR-PGL-004) -/

/-- Completeness of Figure 3's `D` check as printed (lines 672–673): if `f(0) = 0` and the honest
prover's `P = ∑_{r ≤ s} Z_rs K_rs` lies in the corrected ideal with `H = ∑_j L_j f(ω_j) + P`
(line 664), then `∑_j b^j f(ω_j) = e + P(D)`, where `e = f(∑_j b^j ω_j)`. -/
def LiteralBootDCheck (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m : ℕ) (f : MvPolynomial (Fin m) R) (b : R) (ω : Fin k → Fin m → R)
    (P : MvPolynomial (Fin k) R),
    eval 0 f = 0 → P ∈ vanishingIdeal R k →
    aeval (fun c => ∑ j : Fin k, lagrange R k j.castSucc * C (ω j c)) f =
      ∑ j : Fin k, lagrange R k j.castSucc * C (eval (ω j) f) + P →
    ∑ j : Fin k, b ^ (j : ℕ) * eval (ω j) f =
      eval (fun c => ∑ j : Fin k, b ^ (j : ℕ) * ω j c) f +
        eval (fun j : Fin k => ∑ i ∈ Finset.range (j + 1), b ^ i) P

/-- The digits `(2, 1)` of `w = 7` in base `b = 5`. -/
def ωD : Fin 2 → Fin 1 → ℤ := ![![2], ![1]]

/-- With `f(w) = w²`: `e = f(7) = 49` and `∑_j b^j f(ω_j) = 4 + 5 = 9`. -/
theorem boot_instance_values :
    eval (fun c => ∑ j : Fin 2, (5 : ℤ) ^ (j : ℕ) * ωD j c) (X 0 ^ 2) = 49 ∧
      ∑ j : Fin 2, (5 : ℤ) ^ (j : ℕ) * eval (ωD j) (X 0 ^ 2) = 9 := by
  simp [ωD, Fin.sum_univ_two]

/-- The honest prover's `P(D)` is `40`, by the corrected check `9 = 49 - P(D)`. -/
theorem boot_instance_PD : eval (bootPoint 5 2) (bootDefect (X 0 ^ 2) ωD) = 40 := by
  have h := bootDCheck 5 (bootH_eq (f := (X 0 ^ 2 : MvPolynomial (Fin 1) ℤ)) (by simp) ωD)
  rw [boot_instance_values.1, boot_instance_values.2] at h
  linarith

/-- The printed check needs `9 = 49 + 40`. -/
theorem literal_boot_dCheck_false : ¬ LiteralBootDCheck ℤ 2 := by
  intro h
  have hprinted : ∑ j : Fin 2, (5 : ℤ) ^ (j : ℕ) * eval (ωD j) (X 0 ^ 2) =
      eval (fun c => ∑ j : Fin 2, (5 : ℤ) ^ (j : ℕ) * ωD j c) (X 0 ^ 2) +
        eval (bootPoint 5 2) (bootDefect (X 0 ^ 2) ωD) :=
    h 1 (X 0 ^ 2) 5 ωD _ (by simp) (bootDefect_mem _ _) (bootH_eq (by simp) ωD)
  rw [boot_instance_values.1, boot_instance_values.2, boot_instance_PD] at hprinted
  norm_num at hprinted

/-! ## (f) D.5's per-digit claim (ERR-PGL-010) -/

/-- D.5's conclusion `Φ(ω̄_j) = e_j` for every digit (line 1429), from an accepting transcript of
PGL-Boot with `k' = k + 1` digits. The prover sends digit errors `e_j` and quotients `K_rs` for
`0 ≤ r ≤ s ≤ k'-1` (the index set corrected by ERR-PGL-001). The verifier checks
`deg K_rs ≤ d - 2` and the corrected `D` check `∑_j b^j e_j = e - ∑ Z_rs(D) K_rs(D)`
(ERR-PGL-004), where `e = f(∑_j b^j ω_j)`, so the input accumulator is valid. The output
`w*(y) = ∑_j L_j(y) ω_j`, `e*(y) = ∑ K_rs(y) Z_rs(y) + ∑_j L_j(y) e_j` (lines 691–702) satisfies
the relation at every challenge with `y_0 = 1`. Commitments are not modelled: the digits are the
openings of the `t_j`. -/
def LiteralBootPerDigit (R : Type) [CommRing R] (k : ℕ) : Prop :=
  ∀ (m d : ℕ) (f : MvPolynomial (Fin m) R) (b : R) (ω : Fin (k + 1) → Fin m → R)
    (e : Fin (k + 1) → R) (K : Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R),
    let zk : (Fin (k + 1) → R) → R := fun y =>
      ∑ r : Fin (k + 1), ∑ s : Fin (k + 1),
        if r ≤ s then eval y (K r s) * eval y (zPoly R r s) else 0
    f.totalDegree ≤ d → eval 0 f = 0 → (∀ r s, (K r s).totalDegree ≤ d - 2) →
    ∑ j : Fin (k + 1), b ^ (j : ℕ) * e j =
      eval (fun c => ∑ j : Fin (k + 1), b ^ (j : ℕ) * ω j c) f -
        zk (fun j => ∑ i ∈ Finset.range (j + 1), b ^ i) →
    (∀ y : Fin (k + 1) → R, y 0 = 1 →
      eval (fig2Comb y ω) f =
        zk y + ∑ j : Fin (k + 1), eval y (lagrange R (k + 1) j.castSucc) * e j) →
    ∀ j : Fin (k + 1), eval (ω j) f = e j

/-- At `k' = 2`, `∑_j L_j(y) e_j = y_0 e_0 + (y_1 - y_0) e_1`. -/
theorem lagrange_sum_two {R : Type} [CommRing R] (y e : Fin 2 → R) :
    ∑ j : Fin 2, eval y (lagrange R 2 j.castSucc) * e j = y 0 * e 0 + (y 1 - y 0) * e 1 := by
  simp [eval_lagrange, Fin.sum_univ_two]
  rfl

/-- The cheating prover's constant quotients for `f(w) = w²` and digits `(2, 1)`: the honest ones
are `K_00 = 1`, `K_01 = 2`, `K_11 = 1`; the error `δ = f(ω_1) - e_1 = 1` moves into `K_01`, since
`L_1(1, y) = y_1 - 1 = Z_01(1, y)`. -/
noncomputable def kBoot (R : Type) [CommRing R] : Fin 2 → Fin 2 → MvPolynomial (Fin 2) R :=
  fun r s => C (![![1, 3], ![0, 1]] r s)

/-- With `b = 5`, digits `(2, 1)`, `e = 49` and `(e_0, e_1) = (4, 0)`, the `D` check reads
`4 = 49 - (3·5 + 1·30)`, and `e*(1, t) = 3(t - 1) + t(t - 1) + 4 = (t + 1)² = f(w*(1, t))`. Yet
`f(ω_1) = 1 ≠ 0 = e_1`, over every nontrivial commutative ring. -/
theorem literal_boot_per_digit_false (R : Type) [CommRing R] [Nontrivial R] :
    ¬ LiteralBootPerDigit R 1 := by
  intro h
  have hdigit := h 1 2 (X 0 ^ 2) 5 ![![2], ![1]] ![4, 0] (kBoot R)
    ((totalDegree_pow _ _).trans (by simp [totalDegree_X])) (by simp) (fun r s => by simp [kBoot])
    ?_ (fun y hy0 => ?_) 1
  · simp at hdigit
  · simp [Fin.sum_univ_two, kBoot, zPoly, Finset.sum_range_succ]
    norm_num
  · have hy : y = ![1, y 1] := by
      funext i
      fin_cases i
      · exact hy0
      · rfl
    rw [hy, lagrange_sum_two]
    simp [fig2Comb_one, Fin.sum_univ_two, kBoot, zPoly]
    ring

/-! ## (g) Figure 2 examples, all on `f(w) = w² − w` (ERR-PGL-002, ERR-PGL-003)

Examples with `k = 1`, `d = 2`, `n = 1` and `y_0 = 1`, so
`w*(y) = w_0 + (y_1 − 1) w_1` and `F(α) = f(w_0)`. The printed index set's cheat `w_0 = 0`,
`w_1 = −1` is `literal_fig2_not_sound` in (c). -/

/-- Honest inputs: accumulator `w_0 = 2`, fresh `w_1 = 1` with `f(1) = 0`. -/
def wH : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![1]]

theorem fBool_wH_valid : eval 0 fBool = 0 ∧ ∀ j : Fin 1, eval (wH j.succ) fBool = 0 := by
  refine ⟨by rw [eval_fBool]; simp, fun j => ?_⟩
  rw [eval_fBool]
  revert j
  decide

/-- Figure 2 as printed is not complete on the honest inputs: at `y = (1, 0)`, `Z_11(y) = 0`
while `f(w*(y)) − F(α) = (y_1 − 1)(y_1 + 2) = −2`. -/
theorem literal_fig2_not_complete_bool : ¬ LiteralFig2Complete (ZMod 11) 1 := by
  intro h
  obtain ⟨K, hK⟩ := h 1 fBool wH fBool_wH_valid.1 fBool_wH_valid.2
  have hy := hK ![1, 0] rfl
  simp only [fig2Comb_one, eval_fBool, eval_zPoly, Fin.sum_univ_one] at hy
  revert hy
  generalize eval ![1, 0] (K 0 0) = κ
  revert κ
  decide

/-- The honest prover's constant quotients in the corrected index set: `K_01 = 2`, `K_11 = 1`. -/
noncomputable def kH : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11) :=
  fun r s => C (![![0, 2], ![0, 1]] r s)

/-- With the corrected index set `0 ≤ r ≤ s ≤ k` the honest inputs pass at every challenge:
`f(w*(1, y)) − F(α) = (y − 1)(y + 2) = Z_11(1, y) + 2 Z_01(1, y)`. -/
theorem corrected_fig2_complete_bool : ∀ y : Fin 2 → ZMod 11, y 0 = 1 →
    eval (fig2Comb y wH) fBool = eval (wH 0) fBool +
      ∑ r : Fin 2, ∑ s : Fin 2,
        if r ≤ s then eval y (kH r s) * eval y (zPoly (ZMod 11) r s) else 0 := by
  intro y hy0
  have hy : y = ![1, y 1] := by
    funext i
    fin_cases i
    · exact hy0
    · rfl
  rw [hy]
  simp [fig2Comb_one, eval_fBool, eval_zPoly, kH, wH, Fin.sum_univ_two]
  ring

/-- The cheat of ERR-PGL-003: accumulator `w_0 = 2`, fresh `w_1 = −1` with `f(−1) = 2 ≠ 0`. -/
def wCheat : Fin 2 → Fin 1 → ZMod 11 := ![![2], ![-1]]

/-- The cheat's constant quotients: `K_01 = −4`, `K_11 = 1`, all others `0`. -/
noncomputable def kCheat : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11) :=
  fun r s => C (![![0, -4], ![0, 1]] r s)

/-- With the corrected index set the cheat passes at every challenge:
`f(w*(1, y)) − F(α) = (y − 1)(y − 4) = Z_11(1, y) − 4 Z_01(1, y)`, yet `f(w_1) = 2`. -/
theorem corrected_fig2_not_sound_bool : ¬ CorrectedFig2Sound (ZMod 11) 1 := by
  intro h
  have hfresh := h 1 2 fBool wCheat kCheat totalDegree_fBool (by rw [eval_fBool]; simp)
    (fun r s => by simp [kCheat]) (fun y hy0 => ?_) 0
  · revert hfresh
    rw [eval_fBool]
    decide
  · have hy : y = ![1, y 1] := by
      funext i
      fin_cases i
      · exact hy0
      · rfl
    rw [hy]
    simp [fig2Comb_one, eval_fBool, eval_zPoly, kCheat, wCheat, Fin.sum_univ_two]
    ring

/-! ## (h) Theorem 2's knowledge soundness fails for PGL-Fold with `y_0 ← 1` (ERR-PGL-003)

Section (d) and `corrected_fig2_not_sound_bool` refute the algebraic step of D.4. Here the claim is
the knowledge-soundness direction of Theorem 2 itself, stated over Definition 6's relations, the
Ajtai commitment and the norms (`Theorem2Soundness`). The model satisfies every hypothesis the
paper places on `R_q`:

* `R = ZMod 11` is `R_q` for `N = 1` and `q = 11`, since `ℤ[X]/(X + 1) = ℤ`. The norm and the
  operator norm are both the centred absolute value (`cnorm`), and `decide` checks their laws;
* `C = {−1, 0, 1}` with `T = 1` is a strong sampling set, because `ZMod 11` is a field;
* `κ = m = 1`, `A = I`, no `x_RP`, `n = 1` (so `t = 0` and `pow` is `1`), `f(w) = w² − w`,
  `k = 1`, `d = 2`, `B = 1` and `γ = 2`, so `γ' = γ + (2kT + 1)B = 5`;
* the inputs are the cheat of (g): a valid accumulator `w_0 = 2` with `e = f(2)`, and a fresh
  commitment `t_1 = A w_1` to the short `w_1 = −1`, with `f(w_1) = 2`.

`γ' = 5` is the largest norm in `ZMod 11`, so the output norm check accepts every vector there.
The cheat does not rely on it: its outputs have norm at most 4 (`toy_out_norm`). -/

/-- The centred absolute value on `ZMod 11`. -/
def cnorm (x : ZMod 11) : ℕ := min x.val (11 - x.val)

/-- `cnorm` is the absolute value of Mathlib's centred representative `ZMod.valMinAbs`, and it
vanishes only at `0`. -/
theorem cnorm_eq_natAbs_valMinAbs :
    ∀ x : ZMod 11, cnorm x = (ZMod.valMinAbs x).natAbs ∧ (cnorm x = 0 ↔ x = 0) := by
  decide

/-- The norm model on `ZMod 11`: `‖·‖ = ‖·‖_op = cnorm`. For `N = 1`, equation (1) gives
`‖c‖_op = |c|` on centred representatives. -/
def toyNorm : NormModel (ZMod 11) where
  norm := cnorm
  opNorm := cnorm
  norm_zero := by decide
  norm_neg := by decide
  norm_add_le := by decide
  norm_mul_le := by decide
  opNorm_one_le := by decide
  opNorm_add_le := by decide
  opNorm_neg := by decide
  opNorm_mul_le := by decide

instance : Fact (Nat.Prime 11) := ⟨by norm_num⟩

/-- `C = {−1, 0, 1}` with `T = 1`. A difference of distinct challenges is nonzero, hence a unit
in the field `ZMod 11`. -/
def toyC : ChallengeSet toyNorm where
  C := {-1, 0, 1}
  T := 1
  opNorm_le := by decide
  isUnit_sub := fun _ _ _ _ h => (sub_ne_zero.mpr h).isUnit

/-- The commitment key `A = I` (`κ = m = 1`). -/
def toyA : Matrix (Fin 1) (Fin 1) (ZMod 11) := 1

/-- `f(w) = w² − w` as a map of `(x_RP, w)` with `m_RP = 0` and one row. -/
noncomputable def toyF : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
  fun _ => rename Sum.inr fBool

theorem eval_toyF (x : Fin 0 → ZMod 11) (w : Fin 1 → ZMod 11) (i : Fin 1) :
    eval (Sum.elim x w) (toyF i) = w 0 ^ 2 - w 0 := by
  simp [toyF, eval_rename, eval_fBool]

theorem toyF_valid : ∀ i, (toyF i).totalDegree ≤ 2 ∧ eval 0 (toyF i) = 0 := fun _ =>
  ⟨(totalDegree_rename_le _ _).trans totalDegree_fBool, by
    rw [toyF, eval_rename, eval_fBool]
    simp⟩

/-- The inputs: the accumulator `t_0 = A · 2` with empty `β` and `e = f(2) = 2`, and the fresh
commitment `t_1 = A · (−1)`. -/
def toyInput : FoldInput (ZMod 11) 1 0 0 1 where
  acc := { cm := ![2], x := ![], β := ![], e := 2 }
  fresh := fun _ => { cm := ![-1], x := ![] }

/-- The cheating prover: no `F_i` (`t = 0`), the constant quotients `kCheat`, and the honest fold
`w* = w_0 + (y_1 − 1) w_1 = 3 − y_1` with slack `1`. It ignores `δ` and `α`. -/
noncomputable def toyProver : FoldProver (ZMod 11) 1 0 1 where
  F := fun _ => ![]
  K := fun _ _ => kCheat
  out := fun _ _ y => { w := ![3 - y 0], s := 1 }

/-- The input accumulator is valid: `((t_0, (), (), 2); (2, 1)) ∈ Ξ^acc_{γ,1}` with `γ = 2`. -/
theorem toy_acc_valid : AccRel toyNorm toyA toyF 2 1 toyInput.acc ⟨![2], 1⟩ := by
  refine ⟨by decide, by simp [toyA, toyInput], toyNorm.vecNorm_le_iff.mpr (by decide), ?_⟩
  simp [toyInput, pow, eval_toyF]
  norm_num

/-- The fresh commitment opens to a short vector that violates `f`: `t_1 = A w_1`, `‖w_1‖ ≤ B = 1`
and `f(w_1) = 2`. -/
theorem toy_fresh : toyA *ᵥ ![-1] = (toyInput.fresh 0).cm ∧ toyNorm.vecNorm ![(-1 : ZMod 11)] ≤ 1 ∧
    eval (Sum.elim ![] ![-1]) (toyF 0) = 2 := by
  refine ⟨by simp [toyA, toyInput], toyNorm.vecNorm_le_iff.mpr (by decide), ?_⟩
  rw [eval_toyF]
  decide

/-- The cheat's output `w* = 3 − y_1` has norm at most 4 on every challenge. -/
theorem toy_out_norm : ∀ c ∈ toyC.C, cnorm (3 - c) ≤ 4 := by
  decide

/-- At every challenge the degree check passes and the output lies in `Ξ^acc_{γ',1}`. -/
theorem toy_accepts (δ α : ZMod 11) (y : Fin 1 → ZMod 11) (hy : y 0 ∈ toyC.C) :
    (∀ r s, r ≤ s → (toyProver.K δ α r s).totalDegree ≤ 2 - 2) ∧
      AccRel toyNorm toyA toyF (2 + (2 * 1 * toyC.T + 1) * 1) 1
        (foldVerifier toyInput δ α (toyProver.F δ) (toyProver.K δ α) y) (toyProver.out δ α y) := by
  refine ⟨fun r s _ => by simp [toyProver, kCheat], (by decide : cnorm 1 ≤ 1), ?_, ?_, ?_⟩
  · funext c
    fin_cases c
    simp [toyA, toyProver, foldVerifier, fig2Comb_one, fig2Point, FoldInput.cms, toyInput]
    ring
  · refine toyNorm.vecNorm_le_iff.mpr fun i => ?_
    fin_cases i
    simpa [toyProver, toyNorm, toyC] using (toy_out_norm _ hy).trans (by decide : 4 ≤ 5)
  · simp [toyProver, foldVerifier, pow, eval_toyF, fig2Point, kCheat, eval_zPoly, toyInput,
      Fin.sum_univ_two]
    ring

/-- The output check is not vacuous: with `K = 0` the verifier's output at `y_1 = 0` has no
witness in `Ξ^acc_{γ',1}`. `A = I` forces `w* = 3`, and `f(3) = 6 ≠ 2 = e*`. -/
theorem toy_needs_quotients (δ α : ZMod 11) (wit : RelWit (ZMod 11) 1) :
    ¬ AccRel toyNorm toyA toyF 5 1 (foldVerifier toyInput δ α ![] (fun _ _ => 0) ![0]) wit := by
  rintro ⟨-, hA, -, he⟩
  have hw : wit.w 0 = 3 := by
    have h := congrFun hA 0
    simp [toyA, foldVerifier, fig2Comb_one, fig2Point, FoldInput.cms, toyInput] at h
    rw [h]
    norm_num
  simp [foldVerifier, pow, eval_toyF, toyInput, hw] at he
  revert he
  decide

/-- No opening of `t_1` satisfies `f`: `A = I` forces `w = −1`, and `f(−1) = 2`. -/
theorem toy_no_opening (x : Fin 0 → ZMod 11) (w : Fin 1 → ZMod 11) (hw : toyA *ᵥ w = ![-1]) :
    eval (Sum.elim x w) (toyF 0) ≠ 0 := by
  have h : w = ![-1] := by simpa [toyA] using hw
  rw [eval_toyF, h]
  decide

/-- `A = I` has no nonzero kernel vector, so `MSIS` has no solution for any bound. -/
theorem toy_no_collision (β : ℕ) (v : Fin 1 → ZMod 11) : ¬ IsMSISSolution toyNorm toyA β v :=
  fun ⟨hv, hA, _⟩ => hv (by simpa [toyA] using hA)

/-- Knowledge soundness of Theorem 2 (lines 507–511, proof in D.4, lines 1243–1383) for PGL-Fold
with `y_0 ← 1` and the corrected index set, in its strongest deterministic form.

Setting: a norm model, a strong sampling set `C` with expansion factor `T`, a key `A`, and
constraints `f` with `f(0) = 0` (Definition 5) and `deg f_i ≤ d`, where `t = ⌈log n⌉`, `k ≥ 1`,
`d ≥ 2`, and D.4's two Schwartz–Zippel errors `dk/|C|` and `2(2^t − 1)/|C|` (ERR-PGL-006) sum to
less than 1. Claim: take any input whose accumulator lies in `Ξ^acc_{γ,1}` and whose fresh
commitments open to vectors of norm at most `B`, and any deterministic prover. Suppose that at
every challenge tuple from `C` the degree check passes and the verifier's output, with the
prover's output witness, lies in `Ξ^acc_{γ',1}`, where `γ' = γ + (2kT + 1)B`. Then for some bounds
`B_ext` and `ϱ` there are witnesses with the accumulator in `Ξ^acc_{B_ext,ϱ}` and every fresh
input in `Ξ^fold_{B_ext,ϱ}`, or a nonzero kernel vector of `A` of norm at most `2ϱB_ext` (the
collision of D.4's extractor, line 1333).

Theorem 2 quantifies over every input; the two conditions on the input only weaken the claim.
The bounds are existential, so the claim is implied by D.4's `ϱ = (2T)^k` and
`B_ext = (2T)^k (k² + k + 1) γ'`, by Definition 8's accumulator bound `γ' + k B_ext`, and by each
MSIS bound of ERR-PGL-009. The hypothesis is acceptance with probability 1. An extractor whose
failure probability is below 1 then outputs witnesses or a collision on some run, so some exist. -/
def Theorem2Soundness : Prop :=
  ∀ (R : Type) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n t k d B γ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    t = Nat.clog 2 n → 1 ≤ k → 2 ≤ d → d * k + 2 * (2 ^ t - 1) < Ch.C.card →
    (∀ i, (f i).totalDegree ≤ d) → (∀ i, eval 0 (f i) = 0) →
    ∀ (inp : FoldInput R κ mRP t k) (P : FoldProver R m t k),
      (∃ wit, AccRel N A f γ 1 inp.acc wit) →
      (∀ j, ∃ w, A *ᵥ w = (inp.fresh j).cm ∧ N.vecNorm w ≤ B) →
      (∀ δ ∈ Ch.C, ∀ α ∈ Ch.C, ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        (∀ r s, r ≤ s → (P.K δ α r s).totalDegree ≤ d - 2) ∧
          AccRel N A f (γ + (2 * k * Ch.T + 1) * B) 1
            (foldVerifier inp δ α (P.F δ) (P.K δ α) y) (P.out δ α y)) →
      ∃ Bext ϱ : ℕ,
        (∃ wit : Fin (k + 1) → RelWit R m, AccRel N A f Bext ϱ inp.acc (wit 0) ∧
          ∀ j : Fin k, FoldRel N A f Bext ϱ (inp.fresh j) (wit j.succ)) ∨
        ∃ v, IsMSISSolution N A (2 * ϱ * Bext) v

/-- Theorem 2's knowledge soundness fails on the toy model, for every choice of `B_ext` and `ϱ`.
The accumulator is valid, `t_1` commits to a vector of norm 1, and the cheat passes at every
challenge. Yet no opening of `t_1` satisfies `f`, and `A` has no nonzero kernel vector. -/
theorem theorem2Soundness_false : ¬ Theorem2Soundness := by
  intro h
  obtain ⟨Bext, ϱ, ⟨wit, -, hfresh⟩ | ⟨v, hv⟩⟩ :=
    h (ZMod 11) toyNorm toyC 1 1 0 1 0 1 2 1 2 toyA toyF (Nat.clog_one_right 2).symm le_rfl le_rfl
      (by decide) (fun i => (toyF_valid i).1) (fun i => (toyF_valid i).2) toyInput toyProver
      ⟨_, toy_acc_valid⟩ (fun _ => ⟨![-1], toy_fresh.1, toy_fresh.2.1⟩)
      (fun δ _ α _ y hy => toy_accepts δ α y (hy 0))
  · exact toy_no_opening _ _ (hfresh 0).2.1 ((hfresh 0).2.2.2 0)
  · exact toy_no_collision _ v hv

/-! ## (i) PGL-Boot's decomposition base (ERR-PGL-011)

PGL-Boot decomposes a witness of norm at most `γ'` into `k'` digits of norm at most `b − 1`
(D.5, line 1387). The coefficients of `R_q` are centred, so a coefficient `w` with `|w| ≤ γ'` needs
`k'` signed digits in `[−(b − 1), b − 1]`, and those reach at most `b^{k'} − 1`
(`Int.abs_sum_signedDigits_le`). The claims are stated over `ℤ`. For `q > 2 b^{k'}` a
representation modulo `q` with digits that small is one over `ℤ`, so they fail in `R_q` too. -/

/-- Theorem 3's base (line 719) with D.5's correctness step (line 1387): for `k' ≥ 2` and
`b = ⌈(γ' − 1)^{1/k'}⌉`, every integer of absolute value at most `γ'` has `k'` signed digits in
`[−(b − 1), b − 1]`. -/
def LiteralBootBase : Prop :=
  ∀ γ k : ℕ, 2 ≤ k →
    let b : ℤ := ⌈((γ : ℝ) - 1) ^ ((1 : ℝ) / k)⌉
    ∀ w : ℤ, |w| ≤ γ → ∃ d : Fin k → ℤ, (∀ j, |d j| ≤ b - 1) ∧ w = ∑ j : Fin k, b ^ (j : ℕ) * d j

/-- `⌈(10 − 1)^{1/2}⌉ = 3`. -/
theorem bootBase_ten : ⌈(((10 : ℕ) : ℝ) - 1) ^ ((1 : ℝ) / (2 : ℕ))⌉ = (3 : ℤ) := by
  have h9 : ((10 : ℕ) : ℝ) - 1 = 3 ^ (2 : ℝ) := by norm_num
  rw [h9, ← Real.rpow_mul (by norm_num)]
  norm_num

/-- `γ' = 10`, `k' = 2`, so `b = 3`: two digits reach at most `2 + 3·2 = 8 < 10`. -/
theorem literal_boot_base_false : ¬ LiteralBootBase := by
  intro h
  obtain ⟨d, hd, hw⟩ := h 10 2 le_rfl 10 (by norm_num)
  rw [bootBase_ten] at hd hw
  rw [Fin.sum_univ_two] at hw
  have h0 := abs_le.mp (hd 0)
  have h1 := abs_le.mp (hd 1)
  norm_num at hw h0 h1
  omega

/-- Section 5.3's condition (line 607) as a claim: if `b^{k'} ≥ γ' − 1`, every integer of absolute
value at most `γ'` has `k'` signed digits in `[−(b − 1), b − 1]`. -/
def LiteralBootDigits607 : Prop :=
  ∀ b k γ : ℕ, γ - 1 ≤ b ^ k → ∀ w : ℤ, |w| ≤ γ →
    ∃ d : Fin k → ℤ, (∀ j, |d j| ≤ (b : ℤ) - 1) ∧ w = ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j

/-- D.5's condition (line 1387) as a claim: if `b^{k'} ≥ γ'`, the same digits exist. -/
def LiteralBootDigits1387 : Prop :=
  ∀ b k γ : ℕ, γ ≤ b ^ k → ∀ w : ℤ, |w| ≤ γ →
    ∃ d : Fin k → ℤ, (∀ j, |d j| ≤ (b : ℤ) - 1) ∧ w = ∑ j : Fin k, (b : ℤ) ^ (j : ℕ) * d j

/-- `b = 3`, `k' = 2`, `γ' = 10`: `b^{k'} = 9 = γ' − 1`, and `10` has no two digits. -/
theorem literal_boot_digits_607_false : ¬ LiteralBootDigits607 := by
  intro h
  obtain ⟨d, hd, hw⟩ := h 3 2 10 (by norm_num) 10 (by norm_num)
  rw [Fin.sum_univ_two] at hw
  have h0 := abs_le.mp (hd 0)
  have h1 := abs_le.mp (hd 1)
  norm_num at hw h0 h1
  omega

/-- `b = 3`, `k' = 2`, `γ' = 9`: `b^{k'} = 9 = γ'`, and `9` has no two digits. -/
theorem literal_boot_digits_1387_false : ¬ LiteralBootDigits1387 := by
  intro h
  obtain ⟨d, hd, hw⟩ := h 3 2 9 (by norm_num) 9 (by norm_num)
  rw [Fin.sum_univ_two] at hw
  have h0 := abs_le.mp (hd 0)
  have h1 := abs_le.mp (hd 1)
  norm_num at hw h0 h1
  omega

/-! ## (j) The grid lemma needs a sampling set

`Claims.GridVanishing` asks that differences of distinct points be non-zero-divisors, which
Definition 2 calls a sampling set. Over a ring that is not a domain the hypothesis matters. -/

/-- In `ZMod 4`, `{0, 2}` is not a sampling set, and `2X` vanishes on it with degree `1 < 2`. -/
theorem grid_needs_sampling_set :
    ¬ ∀ p : Polynomial (ZMod 4), p.natDegree ≤ 1 →
        (∀ a ∈ ({0, 2} : Finset (ZMod 4)), p.eval a = 0) → p = 0 := by
  intro h
  have h2 := h (Polynomial.C 2 * Polynomial.X)
    ((Polynomial.natDegree_C_mul_le 2 _).trans Polynomial.natDegree_X_le) fun a ha => by
      simp only [Finset.mem_insert, Finset.mem_singleton] at ha
      rcases ha with rfl | rfl
      · simp
      · simp
        decide
  have h1 := congrArg (AddMonoidAlgebra.coeff · 1) h2
  simp only [Polynomial.coeff_C_mul_X, ite_true, Polynomial.coeff_zero] at h1
  revert h1
  decide

/-! ## (k) Definition 6 admits the slack `s = 0` (ERR-PGL-012)

Definition 6 (lines 326–328) asks for a slack `s ∈ R_q` with `‖s‖_op ≤ ϱ` and `‖s w‖ ≤ B`. It
does not exclude `s = 0`, and then `‖s w‖ = 0 ≤ B` for every `w`. So the norm clause bounds
nothing, in every norm model (`zeroSlackAdmitted`). The instance is `ℤ` with the absolute value as
both norms (`intNorm`), the key `A = I` and the constraint `f(w) = w_0 w_1`, of degree 2 with
`f(0) = 0`. For every `B`, `Ξ^fold_{B,1}` and `Ξ^acc_{B,1}` contain the zero-slack witness
`w = (B + 1, 0)` of norm `B + 1` (`zero_slack_unbounded`). With a unit slack the norm clause does
bound the opening there (`unit_slack_bounded`). -/

/-- Definition 6 as printed, with the slack `s = 0`. Every `w` with `A w = t` and
`f(x_RP, w) = 0` gives `((t, x_RP); (w, 0)) ∈ Ξ^fold_{f,n,B,ϱ}`, and every `w` with `A w = t` and
`∑_i pow_i(β) f_i(x_RP, w) = e` gives `((t, x_RP, β, e); (w, 0)) ∈ Ξ^acc_{f,n,B,ϱ}`. This holds
for every bound `B` and every `ϱ ≥ ‖0‖_op`, whatever the norm of `w`. Equation (1) gives
`‖0‖_op = 0` in `R_q`, so there every `ϱ` qualifies. -/
def ZeroSlackAdmitted : Prop :=
  ∀ (R : Type) [CommRing R] (N : NormModel R) (κ m mRP n t B ϱ : ℕ)
    (A : Matrix (Fin κ) (Fin m) R) (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (w : Fin m → R), N.opNorm 0 ≤ ϱ →
    (∀ inst : FoldInst R κ mRP, A *ᵥ w = inst.cm → (∀ i, eval (Sum.elim inst.x w) (f i) = 0) →
      FoldRel N A f B ϱ inst ⟨w, 0⟩) ∧
    ∀ inst : AccInst R κ mRP t, A *ᵥ w = inst.cm →
      ∑ i : Fin n, pow inst.β i * eval (Sum.elim inst.x w) (f i) = inst.e →
      AccRel N A f B ϱ inst ⟨w, 0⟩

theorem zeroSlackAdmitted : ZeroSlackAdmitted := by
  intro R _ N κ m mRP n t B ϱ A f w hϱ
  exact ⟨fun _ hA hf => foldRel_zero_slack hϱ hA hf, fun _ hA he => accRel_zero_slack hϱ hA he⟩

/-- `ℤ` with the absolute value as norm and operator norm. Both product laws hold with equality. -/
def intNorm : NormModel ℤ where
  norm := Int.natAbs
  opNorm := Int.natAbs
  norm_zero := rfl
  norm_neg := Int.natAbs_neg
  norm_add_le := Int.natAbs_add_le
  norm_mul_le c x := (Int.natAbs_mul c x).le
  opNorm_one_le := le_rfl
  opNorm_add_le := Int.natAbs_add_le
  opNorm_neg := Int.natAbs_neg
  opNorm_mul_le a b := (Int.natAbs_mul a b).le

/-- The constraint `f(w) = w_0 w_1` on `ℤ^2`, with no `x_RP` and one row. -/
noncomputable def intF : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 2) ℤ :=
  fun _ => X (Sum.inr 0) * X (Sum.inr 1)

/-- For every bound `B`, the zero-slack witness `w = (B + 1, 0)` has norm `B + 1 > B`. It opens
`t = A w = w` for `A = I` and satisfies `f(w) = 0`, so it lies in `Ξ^fold_{B,1}`, and in
`Ξ^acc_{B,1}` with empty `β` and `e = 0`. -/
theorem zero_slack_unbounded (B : ℕ) :
    B < intNorm.vecNorm ![(B : ℤ) + 1, 0] ∧
      FoldRel intNorm 1 intF B 1 ⟨![(B : ℤ) + 1, 0], ![]⟩ ⟨![(B : ℤ) + 1, 0], 0⟩ ∧
      AccRel intNorm 1 intF B 1 (⟨![(B : ℤ) + 1, 0], ![], ![], 0⟩ : AccInst ℤ 2 0 0)
        ⟨![(B : ℤ) + 1, 0], 0⟩ := by
  have hϱ : intNorm.opNorm 0 ≤ 1 := by decide
  refine ⟨lt_of_lt_of_le ?_ (intNorm.norm_le_vecNorm _ 0),
    foldRel_zero_slack hϱ (Matrix.one_mulVec _) fun _ => by simp [intF],
    accRel_zero_slack hϱ (Matrix.one_mulVec _) (by simp [intF, pow])⟩
  show B < ((B : ℤ) + 1).natAbs
  omega

/-- In `ℤ` the units are `±1`, so with a unit slack the norm clause of `Ξ^fold_{B,ϱ}` bounds the
opening itself: `‖w‖ = ‖s w‖ ≤ B`. -/
theorem unit_slack_bounded {κ m mRP n B ϱ : ℕ} {A : Matrix (Fin κ) (Fin m) ℤ}
    {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) ℤ} {inst : FoldInst ℤ κ mRP} {wit : RelWit ℤ m}
    (hs : IsUnit wit.s) (h : FoldRel intNorm A f B ϱ inst wit) : intNorm.vecNorm wit.w ≤ B := by
  have hs1 : wit.s.natAbs = 1 := Int.isUnit_iff_natAbs_eq.mp hs
  refine intNorm.vecNorm_le_iff.mpr fun i => ?_
  have hi := (intNorm.norm_le_vecNorm _ i).trans h.2.2.1
  simpa [intNorm, Int.natAbs_mul, hs1] using hi

/-! ## (l) Theorem 2's knowledge soundness fails for homogeneous constraints too (ERR-PGL-003)

Section 5.2 (line 501) calls the supported constraints "homogenous, i.e. `f(0) = 0`". Here every
`f_i` is homogeneous of degree `d` in the strict sense (`IsHomogeneous`), which also covers the
weaker reading. The model is section (h)'s with `f(w) = w²`: a valid accumulator `w_0 = 2` with
`e = f(2) = 4`, and a fresh commitment `t_1 = A w_1` to the short `w_1 = 1`, with `f(w_1) = 1`.
The cheat folds honestly, `w* = w_0 + (y_1 − 1) w_1 = 1 + y_1`, and sends the constant quotients
`K_01 = 3`, `K_11 = 1`, so `f(w*(1, y)) − F(α) = (y_1 − 1)(y_1 + 3) = Z_11(1, y) + 3 Z_01(1, y)`.
Its outputs have norm at most 2. -/

/-- `Theorem2Soundness` restricted to constraints that are each homogeneous of degree `d`. It
follows from `Theorem2Soundness`, which has one hypothesis fewer. -/
def Theorem2SoundnessHomogeneous : Prop :=
  ∀ (R : Type) [CommRing R] (N : NormModel R) (Ch : ChallengeSet N)
    (κ m mRP n t k d B γ : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    t = Nat.clog 2 n → 1 ≤ k → 2 ≤ d → d * k + 2 * (2 ^ t - 1) < Ch.C.card →
    (∀ i, (f i).totalDegree ≤ d) → (∀ i, eval 0 (f i) = 0) → (∀ i, (f i).IsHomogeneous d) →
    ∀ (inp : FoldInput R κ mRP t k) (P : FoldProver R m t k),
      (∃ wit, AccRel N A f γ 1 inp.acc wit) →
      (∀ j, ∃ w, A *ᵥ w = (inp.fresh j).cm ∧ N.vecNorm w ≤ B) →
      (∀ δ ∈ Ch.C, ∀ α ∈ Ch.C, ∀ y : Fin k → R, (∀ j, y j ∈ Ch.C) →
        (∀ r s, r ≤ s → (P.K δ α r s).totalDegree ≤ d - 2) ∧
          AccRel N A f (γ + (2 * k * Ch.T + 1) * B) 1
            (foldVerifier inp δ α (P.F δ) (P.K δ α) y) (P.out δ α y)) →
      ∃ Bext ϱ : ℕ,
        (∃ wit : Fin (k + 1) → RelWit R m, AccRel N A f Bext ϱ inp.acc (wit 0) ∧
          ∀ j : Fin k, FoldRel N A f Bext ϱ (inp.fresh j) (wit j.succ)) ∨
        ∃ v, IsMSISSolution N A (2 * ϱ * Bext) v

theorem theorem2SoundnessHomogeneous_of_theorem2Soundness (h : Theorem2Soundness) :
    Theorem2SoundnessHomogeneous :=
  fun R _ N Ch κ m mRP n t k d B γ A f ht hk hd hC hdeg h0 _ =>
    h R N Ch κ m mRP n t k d B γ A f ht hk hd hC hdeg h0

/-- `f(w) = w²` as a map of `(x_RP, w)` with `m_RP = 0` and one row. -/
noncomputable def homF : Fin 1 → MvPolynomial (Fin 0 ⊕ Fin 1) (ZMod 11) :=
  fun _ => X (Sum.inr 0) ^ 2

theorem eval_homF (x : Fin 0 → ZMod 11) (w : Fin 1 → ZMod 11) (i : Fin 1) :
    eval (Sum.elim x w) (homF i) = w 0 ^ 2 := by
  simp [homF]

theorem homF_valid : ∀ i, (homF i).totalDegree ≤ 2 ∧ eval 0 (homF i) = 0 ∧
    (homF i).IsHomogeneous 2 := fun _ =>
  ⟨(totalDegree_pow _ _).trans (by simp),
    by simp [homF], isHomogeneous_X_pow _ _⟩

/-- The inputs: the accumulator `t_0 = A · 2` with empty `β` and `e = f(2) = 4`, and the fresh
commitment `t_1 = A · 1`. -/
def homInput : FoldInput (ZMod 11) 1 0 0 1 where
  acc := { cm := ![2], x := ![], β := ![], e := 4 }
  fresh := fun _ => { cm := ![1], x := ![] }

/-- The cheat's constant quotients: `K_01 = 3`, `K_11 = 1`, all others `0`. -/
noncomputable def kHom : Fin 2 → Fin 2 → MvPolynomial (Fin 2) (ZMod 11) :=
  fun r s => C (![![0, 3], ![0, 1]] r s)

/-- The cheating prover: no `F_i`, the constant quotients `kHom`, and the honest fold
`w* = 1 + y_1` with slack `1`. It ignores `δ` and `α`. -/
noncomputable def homProver : FoldProver (ZMod 11) 1 0 1 where
  F := fun _ => ![]
  K := fun _ _ => kHom
  out := fun _ _ y => { w := ![1 + y 0], s := 1 }

theorem hom_acc_valid : AccRel toyNorm toyA homF 2 1 homInput.acc ⟨![2], 1⟩ := by
  refine ⟨by decide, by simp [toyA, homInput], toyNorm.vecNorm_le_iff.mpr (by decide), ?_⟩
  simp [homInput, pow, eval_homF]
  norm_num

/-- The fresh commitment opens to a short vector that violates `f`: `t_1 = A w_1`, `‖w_1‖ ≤ 1`
and `f(w_1) = 1`. -/
theorem hom_fresh : toyA *ᵥ ![1] = (homInput.fresh 0).cm ∧ toyNorm.vecNorm ![(1 : ZMod 11)] ≤ 1 ∧
    eval (Sum.elim ![] ![1]) (homF 0) = 1 := by
  refine ⟨by simp [toyA, homInput], toyNorm.vecNorm_le_iff.mpr (by decide), ?_⟩
  rw [eval_homF]
  decide

theorem hom_out_norm : ∀ c ∈ toyC.C, cnorm (1 + c) ≤ 2 := by
  decide

/-- At every challenge the degree check passes and the output lies in `Ξ^acc_{γ',1}`. -/
theorem hom_accepts (δ α : ZMod 11) (y : Fin 1 → ZMod 11) (hy : y 0 ∈ toyC.C) :
    (∀ r s, r ≤ s → (homProver.K δ α r s).totalDegree ≤ 2 - 2) ∧
      AccRel toyNorm toyA homF (2 + (2 * 1 * toyC.T + 1) * 1) 1
        (foldVerifier homInput δ α (homProver.F δ) (homProver.K δ α) y) (homProver.out δ α y) := by
  refine ⟨fun r s _ => by simp [homProver, kHom], (by decide : cnorm 1 ≤ 1), ?_, ?_, ?_⟩
  · funext c
    fin_cases c
    simp [toyA, homProver, foldVerifier, fig2Comb_one, fig2Point, FoldInput.cms, homInput]
    ring
  · refine toyNorm.vecNorm_le_iff.mpr fun i => ?_
    fin_cases i
    simpa [homProver, toyNorm, toyC] using (hom_out_norm _ hy).trans (by decide : 2 ≤ 5)
  · simp [homProver, foldVerifier, pow, eval_homF, fig2Point, kHom, eval_zPoly, homInput,
      Fin.sum_univ_two]
    ring

/-- No opening of `t_1` satisfies `f`: `A = I` forces `w = 1`, and `f(1) = 1`. -/
theorem hom_no_opening (x : Fin 0 → ZMod 11) (w : Fin 1 → ZMod 11) (hw : toyA *ᵥ w = ![1]) :
    eval (Sum.elim x w) (homF 0) ≠ 0 := by
  have h : w = ![1] := by simpa [toyA] using hw
  rw [eval_homF, h]
  decide

/-- Theorem 2's knowledge soundness fails with `f(w) = w²`, homogeneous of degree `d = 2`, for
every choice of `B_ext` and `ϱ`. -/
theorem theorem2SoundnessHomogeneous_false : ¬ Theorem2SoundnessHomogeneous := by
  intro h
  obtain ⟨Bext, ϱ, ⟨wit, -, hfresh⟩ | ⟨v, hv⟩⟩ :=
    h (ZMod 11) toyNorm toyC 1 1 0 1 0 1 2 1 2 toyA homF (Nat.clog_one_right 2).symm le_rfl le_rfl
      (by decide) (fun i => (homF_valid i).1) (fun i => (homF_valid i).2.1)
      (fun i => (homF_valid i).2.2) homInput homProver ⟨_, hom_acc_valid⟩
      (fun _ => ⟨![1], hom_fresh.1, hom_fresh.2.1⟩) (fun δ _ α _ y hy => hom_accepts δ α y (hy 0))
  · exact hom_no_opening _ _ (hfresh 0).2.1 ((hfresh 0).2.2.2 0)
  · exact toy_no_collision _ v hv

/-! ## Axiom audit -/

#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_generators_vanish
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_theorem1_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.corrected_theorem1_instance
#audit_axioms ProtogaLattice.Tests.Counterexamples.fSq_wB_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_fig2_not_complete
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_fig2_not_complete_deg
#audit_axioms ProtogaLattice.Tests.Counterexamples.kC_identity
#audit_axioms ProtogaLattice.Tests.Counterexamples.corrected_fig2_not_sound
#audit_axioms ProtogaLattice.Tests.Counterexamples.eval_fBool
#audit_axioms ProtogaLattice.Tests.Counterexamples.totalDegree_fBool
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_fig2_not_sound
#audit_axioms ProtogaLattice.Tests.Counterexamples.boot_instance_values
#audit_axioms ProtogaLattice.Tests.Counterexamples.boot_instance_PD
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_boot_dCheck_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.lagrange_sum_two
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_boot_per_digit_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.fBool_wH_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_fig2_not_complete_bool
#audit_axioms ProtogaLattice.Tests.Counterexamples.corrected_fig2_complete_bool
#audit_axioms ProtogaLattice.Tests.Counterexamples.corrected_fig2_not_sound_bool
#audit_axioms ProtogaLattice.Tests.Counterexamples.cnorm_eq_natAbs_valMinAbs
#audit_axioms ProtogaLattice.Tests.Counterexamples.eval_toyF
#audit_axioms ProtogaLattice.Tests.Counterexamples.toyF_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_acc_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_fresh
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_out_norm
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_accepts
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_needs_quotients
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_no_opening
#audit_axioms ProtogaLattice.Tests.Counterexamples.toy_no_collision
#audit_axioms ProtogaLattice.Tests.Counterexamples.theorem2Soundness_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.bootBase_ten
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_boot_base_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_boot_digits_607_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.literal_boot_digits_1387_false
#audit_axioms ProtogaLattice.Tests.Counterexamples.grid_needs_sampling_set
#audit_axioms ProtogaLattice.Tests.Counterexamples.zeroSlackAdmitted
#audit_axioms ProtogaLattice.Tests.Counterexamples.zero_slack_unbounded
#audit_axioms ProtogaLattice.Tests.Counterexamples.unit_slack_bounded
#audit_axioms ProtogaLattice.Tests.Counterexamples.theorem2SoundnessHomogeneous_of_theorem2Soundness
#audit_axioms ProtogaLattice.Tests.Counterexamples.eval_homF
#audit_axioms ProtogaLattice.Tests.Counterexamples.homF_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.hom_acc_valid
#audit_axioms ProtogaLattice.Tests.Counterexamples.hom_fresh
#audit_axioms ProtogaLattice.Tests.Counterexamples.hom_out_norm
#audit_axioms ProtogaLattice.Tests.Counterexamples.hom_accepts
#audit_axioms ProtogaLattice.Tests.Counterexamples.hom_no_opening
#audit_axioms ProtogaLattice.Tests.Counterexamples.theorem2SoundnessHomogeneous_false

end ProtogaLattice.Tests.Counterexamples

#audit_axioms ProtogaLattice.Tests.Counterexamples.eval_fSq

#audit_axioms ProtogaLattice.Tests.Counterexamples.totalDegree_fSq
