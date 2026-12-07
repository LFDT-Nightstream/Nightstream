import ProtogaLattice.Implementation.Circuits.Stack.Weights
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Spec.Folding.Stack.FrontEnd

/-!
# Agreement of forms below a column, and the product in `E`

Decision record: `paper/decisions/DR-027-stacked-claims.md`, unit A8b, with DR-018's Phase 3e. The
lemmas DR-027's checks over `E` shared with `F'` on the lane cube (`Implementation.Circuits.Lane.Final`); DR-030's
unit H6e deleted the stacked step's checks on the position cube.

* `eLin_eval_agree`, `rLin_eval_agree`: an element of `E` or of `R_q` over forms that depend only
  on the columns below a point has the same value on assignments that agree there.
* `eMulCircuit_sound`: `eMulCircuit`'s rows give the product in `E`.
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## Accumulators of forms in generator form -/

section Depends

variable {N κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

omit [Fact (Odd q)] in
theorem eLin_eval_agree {x : ELin q} {m : ℕ} (hx : x.DependsBelow m) {E env : Env q}
    (h : ∀ i < m, E i = env i) : (x.eval E : Fq2 q r) = x.eval env := by
  rw [ELin.eval, ELin.eval, hx.1 _ _ h, hx.2 _ _ h]

omit [Fact (Odd q)] in
theorem rLin_eval_agree {y : RLin q N} {m : ℕ} (hy : y.DependsBelow m) {E env : Env q}
    (h : ∀ i < m, E i = env i) : y.eval E = y.eval env := by
  rw [RLin.eval, RLin.eval]
  congr 1
  funext i
  exact hy i _ _ h

end Depends

/-- The rows of a product in `E` give its value. -/
theorem eMulCircuit_sound {x y : ELin q} {m : ℕ} {env : Env q}
    (h : (eMulCircuit r x y).Spec m env) :
    (((eMulCircuit r x y).main.output m).eval env : Fq2 q r) = x.eval env * y.eval env :=
  h

end ProtogaLattice.Exec.Circuit
