import ProtogaLattice.Foundations.Polynomials.Slice
import ProtogaLattice.Proofs.Folding.PGLFold.Complete

/-!
# PGL-Fold with `y_0 ← 1`: the verifier's equation holds for every input (ERR-PGL-003)

Paper: Figure 2 (lines 531–603, Cyclo's trick on line 587), Theorem 2 (lines 507–511) and
Appendix D.4 (lines 1243–1383) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`.

Figure 2 with ERR-PGL-001 and ERR-PGL-002 applied, in the conventions of `Spec.Folding.PGLFold.Verifier`. For any
`Φ` and any `ω_0, …, ω_k`, let `w*(Y) = ∑_j L_j(Y) ω_j`. On the slice `y_0 = 1`,
`w*(1, …, 1) = ω_0`, so `Φ(w*(1, y)) − Φ(ω_0)` is a polynomial in `y_1, …, y_k` of degree at most
`deg Φ` that vanishes at `(1, …, 1)`. The slice decomposition (`sliceOne_quotPart_sliceQuot`)
writes it as `∑_{r ≤ s} K_rs(1, y) Z_rs(1, y)` with `deg K_rs ≤ deg Φ − 2`.

* `fig2CheatQuot Φ ω` are those quotients. `eval_bootH_fig2CheatQuot` is the identity
  `Φ(w*(1, y)) = Φ(ω_0) + ∑_{r ≤ s} K_rs(1, y) Z_rs(1, y)` at every `y`, and
  `totalDegree_fig2CheatQuot_le` is the degree bound. No condition links `ω_1, …, ω_k` to `Φ`.
* `foldCheat` sends the honest `F_1, …, F_t`, the quotients `fig2CheatQuot` of
  `Φ* = ∑_i pow_i(β*) f_i`, and the honest output `(∑_j L_j(y) w_j, 1)`. `foldCheat_accepts`: for
  every input whose accumulator satisfies `∑_i pow_i(β) f_i(x_0, w_0) = e`, whatever the fresh
  witnesses are, its quotients pass the degree check and the verifier's output satisfies the
  constraint equation of `AccRel` at every `δ`, `α` and `y`.

The norm and opening clauses of `AccRel` are left out. They concern only the output witness, which
is the honest fold of the `w_j`. So `A w* = t*` whenever `A w_j = t_j` (`mulVec_sum_smul`), and
`vecNorm_fig2Comb_le_acc` gives `‖w*‖ ≤ γ + (2kT + 1)B` from `‖w_0‖ ≤ γ` and `‖w_j‖ ≤ B`, as for the
honest prover. `tests/Paper/Counterexamples.lean` (h) uses one instance to refute Theorem 2's knowledge
soundness.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Algebra ProtogaLattice.Relations

variable {R : Type*} [CommRing R] {k : ℕ} {σ : Type*}

/-- At `(1, …, 1)` the fold is `ω_0`, so the slice of `H(Y) = Φ(∑_j L_j(Y) ω_j)` is `Φ(ω_0)`
there. -/
theorem eval_one_sliceOne_bootH (Φ : MvPolynomial σ R) (ω : Fin (k + 1) → σ → R) :
    eval (fun _ => 1) (sliceOne R k (bootH Φ ω)) = eval (ω 0) Φ := by
  rw [eval_sliceOne, cons_one_eq_pt, eval_bootH]
  simp [eval_pt_lagrange]

/-- Figure 2's cheating quotients: `sliceQuot` of `Φ(w*(1, y)) − Φ(ω_0)`. -/
noncomputable def fig2CheatQuot (Φ : MvPolynomial σ R) (ω : Fin (k + 1) → σ → R) :
    Fin (k + 1) → Fin (k + 1) → MvPolynomial (Fin (k + 1)) R :=
  sliceQuot (sliceOne R k (bootH Φ ω - C (eval (ω 0) Φ)))

theorem totalDegree_fig2CheatQuot_le (Φ : MvPolynomial σ R) (ω : Fin (k + 1) → σ → R)
    (r s : Fin (k + 1)) : (fig2CheatQuot Φ ω r s).totalDegree ≤ Φ.totalDegree - 2 := by
  refine (totalDegree_sliceQuot_le _ r s).trans (Nat.sub_le_sub_right ?_ 2)
  refine (totalDegree_sliceOne_le _).trans
    ((totalDegree_sub _ _).trans (max_le (totalDegree_bootH_le Φ ω) ?_))
  simp

/-- The cheat identity on the slice `y_0 = 1`: for every `Φ`, every `ω_0, …, ω_k` and every `y`,
`Φ(w*(1, y)) = Φ(ω_0) + ∑_{r ≤ s} K_rs(1, y) Z_rs(1, y)` with `K = fig2CheatQuot Φ ω`. -/
theorem eval_bootH_fig2CheatQuot (Φ : MvPolynomial σ R) (ω : Fin (k + 1) → σ → R)
    (y : Fin k → R) :
    eval (fig2Point y) (bootH Φ ω) =
      eval (ω 0) Φ + eval (fig2Point y) (quotPart (fig2CheatQuot Φ ω)) := by
  have h0 : eval (fun _ => 1) (sliceOne R k (bootH Φ ω - C (eval (ω 0) Φ))) = 0 := by
    rw [map_sub, map_sub, eval_one_sliceOne_bootH, sliceOne_C, eval_C, sub_self]
  have h := congrArg (eval y) (sliceOne_quotPart_sliceQuot h0)
  rw [eval_sliceOne, eval_sliceOne] at h
  rw [fig2CheatQuot, fig2Point, h, map_sub, eval_C]
  ring

/-- A prover for Figure 2 that ignores the constraints on the fresh witnesses. It sends the honest
`F_1, …, F_t` and the honest output `(∑_j L_j(y) w_j, 1)`, and the quotients `fig2CheatQuot` of
`Φ* = ∑_i pow_i(β*) f_i` with `β*_ℓ = β_ℓ + α δ^{2^ℓ}` and `ω_j = (x_j^{RP}, w_j)`. -/
noncomputable def foldCheat {κ m mRP n t : ℕ} (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R)
    (inp : FoldInput R κ mRP t k) (ws : Fin (k + 1) → Fin m → R) : FoldProver R m t k where
  F := (foldHonest f inp ws).F
  K δ α := fig2CheatQuot (bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f)
    fun j => Sum.elim (inp.xs j) (ws j)
  out := (foldHonest f inp ws).out

/-- ERR-PGL-003 at the level of Figure 2's verifier, with `y_0 ← 1` and ERR-PGL-001 and
ERR-PGL-002 applied. Take constraints with `deg f_i ≤ d`, any input whose accumulator satisfies
`∑_i pow_i(β) f_i(x_0, w_0) = e`, and any fresh witnesses `w_1, …, w_k`. Then `foldCheat`'s
quotients pass the degree check `deg K_rs ≤ d − 2`, and for every `δ`, `α` and `y_1, …, y_k` the
verifier's output `(t*, x*, β*, e*)` and the prover's output witness `w*` satisfy
`∑_i pow_i(β*) f_i(x*, w*) = e*`, the constraint equation of `AccRel`. Neither `f(x_j, w_j) = 0`
nor `f(0) = 0` nor `d ≥ 2` is assumed, and `δ`, `α` and `y` are arbitrary ring elements.

The norm clause is not part of the statement. The output witness is the honest prover's, so its
norm is the honest one: `vecNorm_fig2Comb_le_acc` bounds it by `γ + (2kT + 1)B` from `‖w_0‖ ≤ γ`,
`‖w_j‖ ≤ B` and challenges in `C`. -/
theorem foldCheat_accepts {κ m mRP n t d : ℕ} {f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R}
    (hdeg : ∀ i, (f i).totalDegree ≤ d) {inp : FoldInput R κ mRP t k}
    {ws : Fin (k + 1) → Fin m → R}
    (he : ∑ i : Fin n, pow inp.acc.β i * eval (Sum.elim inp.acc.x (ws 0)) (f i) = inp.acc.e)
    (δ α : R) :
    (∀ r s, ((foldCheat f inp ws).K δ α r s).totalDegree ≤ d - 2) ∧
      ∀ y : Fin k → R,
        let P := foldCheat f inp ws
        let out := foldVerifier inp δ α (P.F δ) (P.K δ α) y
        ∑ i : Fin n, pow out.β i * eval (Sum.elim out.x (P.out δ α y).w) (f i) = out.e := by
  set Φ := bootPhi (fun l => inp.acc.β l + α * δ ^ 2 ^ (l : ℕ)) f
  set ω : Fin (k + 1) → Fin mRP ⊕ Fin m → R := fun j => Sum.elim (inp.xs j) (ws j)
  refine ⟨fun r s => (totalDegree_fig2CheatQuot_le Φ ω r s).trans
    (Nat.sub_le_sub_right (totalDegree_bootPhi_le _ hdeg) 2), fun y => ?_⟩
  intro P out
  rw [← eval_bootPhi]
  show eval (Sum.elim (fig2Comb (fig2Point y) inp.xs) (fig2Comb (fig2Point y) ws)) Φ =
    inp.acc.e + ∑ i : Fin t, (foldHonest f inp ws).F δ i * α ^ ((i : ℕ) + 1) +
      ∑ r, ∑ s, if r ≤ s then eval (fig2Point y) (fig2CheatQuot Φ ω r s) *
        eval (fig2Point y) (zPoly R r s) else 0
  rw [sum_elim_fig2Comb, ← eval_bootH, eval_bootH_fig2CheatQuot, eval_quotPart,
    foldHonest_F_eval he]
  simp only [eval_zPoly]
  rfl

end ProtogaLattice.Protocols
