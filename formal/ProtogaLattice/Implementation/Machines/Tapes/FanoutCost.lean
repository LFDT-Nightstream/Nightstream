import ProtogaLattice.Proofs.History.Extraction.Physical.RecursiveStage

/-!
# Expected cost of two computations on the same tape
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalTapeFanoutCost

open Protocols.IVC PhysicalRecursiveStage Turing

noncomputable def profile (p q : MachineProfile) (control leftFactor rightFactor scanFactor fixed : ℕ) :
    MachineProfile :=
  ⟨control, 0, Polynomial.C leftFactor * p.time + Polynomial.C rightFactor * q.time +
    Polynomial.C scanFactor * Polynomial.X + Polynomial.C fixed⟩

def certify {τ α β γ : Type} [Fintype τ] {p q : MachineProfile}
    {input : Encoding τ} {left : Encoding α} {right : Encoding β} {output : Encoding γ}
    {f : τ → α} {g : τ → β} {combine : α → β → γ}
    (L : TapeMachine p input left f) (R : TapeMachine q input right g)
    (tm : TM2ComputableAux (Option Bool) Bool)
    (finiteAlphabet : ∀ k, Finite (tm.tm.Γ k))
    (control leftFactor rightFactor scanFactor fixed : ℕ) (controlBound : controlSize tm.tm ≤ control)
    (steps : τ → ℕ)
    (computes : ∀ t, Nonempty (TM2OutputsInTime tm.tm
      ((machineInput (input.encode t) []).map tm.inputAlphabet.symm)
      (some ((output.encode (combine (f t) (g t))).map tm.outputAlphabet.symm)) (steps t)))
    (cost : ∀ t, steps t ≤ leftFactor * L.steps t + rightFactor * R.steps t +
      scanFactor * (input.encode t).length + fixed) :
    TapeMachine (profile p q control leftFactor rightFactor scanFactor fixed) input output
      (fun t => combine (f t) (g t)) where
  machine := tm
  finiteAlphabet := finiteAlphabet
  control := controlBound
  steps := steps
  computes := computes
  expected := by
    intro n fits
    calc
      _ ≤ ∑ t : τ, (leftFactor * L.steps t + rightFactor * R.steps t + scanFactor * n + fixed) :=
        Finset.sum_le_sum fun t _ => (cost t).trans
          (Nat.add_le_add_right (Nat.add_le_add_left (Nat.mul_le_mul_left _ (fits t)) _) _)
      _ = leftFactor * (∑ t, L.steps t) + rightFactor * (∑ t, R.steps t) +
          Fintype.card τ * (scanFactor * n) + Fintype.card τ * fixed := by
        simp only [Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_const,
          Finset.card_univ, nsmul_eq_mul]
        congr 2
      _ ≤ leftFactor * (p.time.eval n * Fintype.card τ) +
          rightFactor * (q.time.eval n * Fintype.card τ) +
          Fintype.card τ * (scanFactor * n) + Fintype.card τ * fixed :=
        Nat.add_le_add_right (Nat.add_le_add_right
          (Nat.add_le_add (Nat.mul_le_mul_left _ (L.expected n fits))
          (Nat.mul_le_mul_left _ (R.expected n fits))) _) _
      _ = _ := by simp only [profile, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C,
          Polynomial.eval_X]; ring

theorem output_length {τ α : Type} [Fintype τ] {p : MachineProfile}
    {input : Encoding τ} {output : Encoding α} {f : τ → α}
    (M : TapeMachine p input output f) (t : τ) :
    (output.encode (f t)).length ≤ (input.encode t).length + 1 + p.control * M.steps t := by
  obtain ⟨out⟩ := M.computes t
  have len := outputs_length_le M.machine.tm out
  simp only [List.length_map,machineInput,List.length_append,List.length_singleton]
    at len
  rw [Nat.mul_comm p.control]
  exact len.trans (Nat.add_le_add_left (Nat.mul_le_mul_left _ M.control) _)

theorem linear_scan_cost {τ α β : Type} [Fintype τ] {p q : MachineProfile}
    {input : Encoding τ} {left : Encoding α} {right : Encoding β}
    {f : τ → α} {g : τ → β}
    (L : TapeMachine p input left f) (R : TapeMachine q input right g)
    (steps : τ → ℕ) (inputFactor leftScan rightScan fixed : ℕ)
    (cost : ∀ t, steps t ≤ L.steps t + R.steps t + inputFactor * (input.encode t).length +
      leftScan * (left.encode (f t)).length + rightScan * (right.encode (g t)).length + fixed) :
    ∀ t, steps t ≤ (1 + leftScan * p.control) * L.steps t +
      (1 + rightScan * q.control) * R.steps t +
      (inputFactor + leftScan + rightScan) * (input.encode t).length + (fixed + leftScan + rightScan) := by
  intro t
  apply (cost t).trans
  have a := Nat.mul_le_mul_left leftScan (output_length L t)
  have b := Nat.mul_le_mul_left rightScan (output_length R t)
  simp only [Nat.mul_add,Nat.add_mul,Nat.mul_one,Nat.one_mul,Nat.mul_assoc] at a b ⊢
  omega

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalTapeFanoutCost
