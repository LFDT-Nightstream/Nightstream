import ProtogaLattice.Proofs.Circuits.Rows.Claims

/-!
# The final check's circuit: the parts that do not depend on the claims

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3e, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved them here from `Circuit.Final`
so that the stacked check (`Proofs.Circuits.Stack.Claims`, `Implementation.Circuits.Stack.Final`) builds on them without the
merged step's.

* `andThen_eval`: a stage's value carried to the next, so each result enters a proof as a variable.
* `accEval`: an accumulator of forms' values.
* `condEqECircuit`: `e = 0` or `x = y` in `E`, one row per coordinate (`condEqECircuit_spec`).
* `listFC_noPre_ofFn`, `ctFC_noPre`, `eMulCircuit_noPre`, `ringMulCircuit_noPre`: these gadgets
  need nothing of the assignment they start from.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

/-! ## The final value -/

omit [Fact (Odd q)] in
/-- A value through a sequence ending in an element of `E`. -/
theorem andThen_eval {α : Type} {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q (ELin q)}
    {n : ℕ} {env : Env q} {v : Fq2 q r} (P : α → Prop) (h₁ : ∀ m, c₁.Spec m env → P (c₁.main.output m))
    (h₂ : ∀ a m, P a → (c₂ a).Spec m env → (((c₂ a).main.output m).eval env : Fq2 q r) = v)
    (h : (c₁.andThen c₂).Spec n env) : (((c₁.andThen c₂).main.output n).eval env : Fq2 q r) = v :=
  FormalCircuit.andThen_value (Q := fun o : ELin q => (o.eval env : Fq2 q r) = v) h₁ h₂ h

section FinalValue

variable {ℓ₀ ℓ₁ M μ s t : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)

/-- The accumulator's values. -/
def accEval {κ n : ℕ} (inst : Protocols.PointAccInst (RLin q μ) (ELin q) κ ℓ₁ n t) (env : Env q) :
    Protocols.PointAccInst (RqC q μ) (Fq2 q r) κ ℓ₁ n t :=
  ⟨fun i => (inst.cm i).eval env, fun j => (inst.r j).eval env, fun i => (inst.Y i).eval env,
    fun l => (inst.β l).eval env, inst.e.eval env, inst.u.eval env⟩

/-- `e = 0` or `x = y` in `E`: the row `e · (x − y) = 0` per coordinate. `e` is the verifier's
enable bit, which turns the final equality off in `F'`'s base case. -/
def condEqECircuit [Fact q.Prime] (e : Lin q) (x y : ELin q) : FormalCircuit q Unit :=
  (condEqCircuit e x.re y.re).andThen fun _ => condEqCircuit e x.im y.im

omit [Fact (Odd q)] in
theorem condEqECircuit_spec [Fact q.Prime] {e : Lin q} {x y : ELin q} {n : ℕ} {env : Env q}
    (h : (condEqECircuit e x y).Spec n env) (he : e.eval env ≠ 0) :
    (x.eval env : Fq2 q r) = y.eval env :=
  Fq2.ext' (h.1.resolve_left he) (h.2.resolve_left he)

end FinalValue

section LocalityRing

variable {ℓ₀ ℓ₁ M μ s t : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) [Fact q.Prime] [NeZero μ]
  (hq : 2 * μ < q)

/-! ## Completeness -/

omit [Fact (Odd q)] [Fact q.Prime] [NeZero μ] in
theorem listFC_noPre_ofFn {α : Type} {k : ℕ} (f : Fin k → FormalCircuit q α)
    (hf : ∀ i, (f i).NoPre) : (listFC (List.ofFn f)).NoPre := fun m env =>
  listFC_pre _ m env fun c hc m' env' => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact hf i m' env'

omit [Fact q.Prime] [NeZero μ] in
theorem ctFC_noPre (T : List (ELin q)) (y : Fin 2 → RLin q μ) : (ctFC r idx T y).NoPre :=
  fun m env => dotFC_pre r _ m env

omit [Fact q.Prime] [NeZero μ] in
theorem eMulCircuit_noPre (x y : ELin q) : (eMulCircuit r x y).NoPre := fun _ _ => trivial

omit [Fact (Odd q)] in
theorem ringMulCircuit_noPre (x y : RLin q μ) : (ringMulCircuit hq x y).NoPre := fun _ _ => trivial

end LocalityRing

end ProtogaLattice.Exec.Circuit
