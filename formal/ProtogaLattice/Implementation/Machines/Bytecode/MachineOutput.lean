import ProtogaLattice.Implementation.Machines.Cost.RandomizedTime

/-!
# Output length for the finite-control machine of DR-018

Each primitive push writes one symbol. A machine transition executes at most one label's syntax tree.
-/

namespace ProtogaLattice.Protocols.IVC

theorem stack_write_bound (tm : Turing.FinTM2) (q : tm.Stmt) (v : tm.σ)
    (S : ∀ k, List (tm.Γ k)) (k : tm.K) :
    ((Turing.TM2.stepAux q v S).stk k).length ≤ (S k).length + statementSize tm q := by
  induction q generalizing v S with
  | push j f rest ih =>
    have h := ih v (Function.update S j (f v :: S j))
    by_cases hj : k = j
    · subst k
      simp [Turing.TM2.stepAux, statementSize, Function.update_self] at h ⊢
      omega
    · simpa [Turing.TM2.stepAux, statementSize, hj] using
        le_trans h (show _ ≤ (S k).length + (1 + statementSize tm rest) by simp [hj])
  | pop j f rest ih =>
    have h := ih (f v (S j).head?) (Function.update S j (S j).tail)
    by_cases hj : k = j
    · subst k
      simp [Turing.TM2.stepAux, statementSize] at h ⊢
      omega
    · simpa [Turing.TM2.stepAux, statementSize, hj] using
        le_trans h (show _ ≤ (S k).length + (1 + statementSize tm rest) by simp [hj])
  | peek j f rest ih =>
    have h := ih (f v (S j).head?) S
    simp only [Turing.TM2.stepAux, statementSize]
    omega
  | load f rest ih =>
    have h := ih (f v) S
    simp only [Turing.TM2.stepAux, statementSize]
    omega
  | branch f r s ihr ihs =>
    have hr := ihr v S
    have hs := ihs v S
    cases hf : f v <;> simp only [Turing.TM2.stepAux, hf, Bool.cond_false, Bool.cond_true, statementSize] <;> omega
  | goto f => simp [Turing.TM2.stepAux, statementSize]
  | halt => simp [Turing.TM2.stepAux, statementSize]

theorem statementSize_le_control (tm : Turing.FinTM2) (l : tm.Λ) :
    statementSize tm (tm.m l) ≤ controlSize tm := by
  let _ := tm.ΛFin
  have h := Finset.single_le_sum (s := Finset.univ)
    (f := fun l => statementSize tm (tm.m l)) (fun a _ => Nat.zero_le _) (Finset.mem_univ l)
  unfold controlSize
  omega

theorem stack_growth (tm : Turing.FinTM2) (n : ℕ) (a b : tm.Cfg)
    (run : (flip bind tm.step)^[n] (some a) = some b) (k : tm.K) :
    (b.stk k).length ≤ (a.stk k).length + n * controlSize tm := by
  induction n generalizing a b with
  | zero =>
    simp_all
  | succ n ih =>
    rw [Function.iterate_succ_apply'] at run
    cases last : (flip bind tm.step)^[n] (some a) with
    | none => rw [last] at run; contradiction
    | some mid =>
      rw [last] at run
      obtain ⟨label, v, S⟩ := mid
      cases label with
      | none => contradiction
      | some l =>
        have stepEq : some (Turing.TM2.stepAux (tm.m l) v S) = some b := run
        cases stepEq
        have h₁ := ih _ _ last
        have h₂ := stack_write_bound tm (tm.m l) v S k
        have h₃ := statementSize_le_control tm l
        simp only [Nat.succ_mul]
        change (S k).length ≤ _ at h₁
        omega

theorem outputs_length_le (tm : Turing.FinTM2) {input output} {n : ℕ}
    (run : Turing.TM2OutputsInTime tm input (some output) n) :
    output.length ≤ input.length + n * controlSize tm := by
  have h := stack_growth tm run.steps _ _ run.evals_in_steps tm.k₁
  have hin : ((Turing.initList tm input).stk tm.k₁).length ≤ input.length := by
    generalize tm.k₁ = k
    unfold Turing.initList
    dsimp only
    split <;> rename_i h
    · subst k
      rfl
    · exact Nat.zero_le _
  have hout : ((Turing.haltList tm output).stk tm.k₁).length = output.length := by
    simp [Turing.haltList]
  rw [hout] at h
  exact h.trans (Nat.add_le_add hin (Nat.mul_le_mul_right _ run.steps_le_m))

open Turing in
theorem binary_output_length_le (M : TM2ComputableAux (Option Bool) Bool)
    {input output} {n : ℕ} (run : TM2OutputsInTime M.tm input (some output) n) :
    output.length ≤ n * controlSize M.tm := by
  have distinct : M.tm.k₁ ≠ M.tm.k₀ := by
    intro eqn
    have card := congrArg (fun k => Nat.card (M.tm.Γ k)) eqn
    rw [Nat.card_congr M.inputAlphabet, Nat.card_congr M.outputAlphabet] at card
    simp at card
  have h := stack_growth M.tm run.steps _ _ run.evals_in_steps M.tm.k₁
  simpa [initList, haltList, distinct, Ne.symm distinct] using
    (h.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ run.steps_le_m) _))

end ProtogaLattice.Protocols.IVC
