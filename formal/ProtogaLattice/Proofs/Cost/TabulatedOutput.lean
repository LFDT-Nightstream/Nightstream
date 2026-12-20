import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import ProtogaLattice.Implementation.Machines.Bytecode.TabulatedControl

/-! # Output capacity of total machines with tabulated control -/

namespace ProtogaLattice.Protocols.IVC.TabulatedControl
open Turing

private theorem writes (tm : FinTM2) (hs : 2 ≤ Nat.card tm.σ) (q : tm.Stmt) (v : tm.σ)
    (S : ∀ k, List (tm.Γ k)) (k : tm.K) (hk : Nat.card (tm.Γ k) = 2) :
    3 * ((TM2.stepAux q v S).stk k).length + 1 ≤
      3 * (S k).length + statementSize tm q + statementBits tm q := by
  induction q generalizing v S with
  | push j f rest ih =>
    have h := ih v (Function.update S j (f v :: S j))
    by_cases hj : k = j
    · subst j
      have cost : 2 ≤ tableBits (Nat.card tm.σ) (Nat.card (tm.Γ k)) := by
        rw [tableBits, hk, show Nat.clog 2 2 = 1 by decide, Nat.mul_one]
        exact hs
      simp only [TM2.stepAux, statementSize, statementBits, Function.update_self, List.length_cons] at h ⊢
      omega
    · simp only [TM2.stepAux, statementSize, statementBits, Function.update_of_ne hj] at h ⊢
      omega
  | pop j f rest ih =>
    have h := ih (f v (S j).head?) (Function.update S j (S j).tail)
    by_cases hj : k = j
    · subst j
      simp only [TM2.stepAux, statementSize, statementBits, Function.update_self, List.length_tail] at h ⊢
      omega
    · simp only [TM2.stepAux, statementSize, statementBits, Function.update_of_ne hj] at h ⊢
      omega
  | peek j f rest ih =>
    have h := ih (f v (S j).head?) S
    simp only [TM2.stepAux, statementSize, statementBits]
    omega
  | load f rest ih =>
    have h := ih (f v) S
    simp only [TM2.stepAux, statementSize, statementBits]
    omega
  | branch f r s ihr ihs =>
    have hr := ihr v S
    have hs := ihs v S
    cases hf : f v <;> simp [TM2.stepAux, hf, statementSize, statementBits] <;> omega
  | goto f => simp [TM2.stepAux, statementSize, statementBits]
  | halt => simp [TM2.stepAux, statementSize, statementBits]

variable (M : TM2ComputableAux (Option Bool) Bool)

private theorem distinct : M.tm.k₁ ≠ M.tm.k₀ := by
  intro eqn
  have card := congrArg (fun k => Nat.card (M.tm.Γ k)) eqn
  rw [Nat.card_congr M.inputAlphabet, Nat.card_congr M.outputAlphabet] at card
  simp at card

private theorem overhead (hs : 2 ≤ Nat.card M.tm.σ) (l : M.tm.Λ) :
    statementSize M.tm (M.tm.m l) + statementBits M.tm (M.tm.m l) + 18 ≤ size M.tm := by
  let := M.tm.kFin
  let := M.tm.ΛFin
  let : Nonempty M.tm.Λ := ⟨l⟩
  have labels : 0 < Nat.card M.tm.Λ := Nat.card_pos
  have stackCount := Finset.card_le_univ ({M.tm.k₁, M.tm.k₀} : Finset M.tm.K)
  rw [← Nat.card_eq_fintype_card] at stackCount
  have alph := Finset.sum_le_sum_of_subset_of_nonneg
    (f := fun k => Nat.card (M.tm.Γ k)) (Finset.subset_univ {M.tm.k₁, M.tm.k₀})
    (fun _ _ _ => Nat.zero_le _)
  simp [distinct M, Nat.card_congr M.inputAlphabet, Nat.card_congr M.outputAlphabet] at alph stackCount
  rw [← Nat.card_eq_fintype_card] at stackCount
  have syntaxCost := Finset.single_le_sum (s := Finset.univ)
    (f := fun j => statementSize M.tm (M.tm.m j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  have tables := Finset.single_le_sum (s := Finset.univ)
    (f := fun j => statementBits M.tm (M.tm.m j)) (fun _ _ => Nat.zero_le _) (Finset.mem_univ l)
  unfold size controlSize
  omega

def outputRate (control : ℕ) := (control - 19) / 3

private theorem growth (hs : 2 ≤ Nat.card M.tm.σ) (n : ℕ) (a b : M.tm.Cfg)
    (run : (flip bind M.tm.step)^[n] (some a) = some b) :
    (b.stk M.tm.k₁).length ≤ (a.stk M.tm.k₁).length + n * outputRate (size M.tm) := by
  induction n generalizing a b with
  | zero => simp_all
  | succ n ih =>
    rw [Function.iterate_succ_apply'] at run
    cases last : (flip bind M.tm.step)^[n] (some a) with
    | none => rw [last] at run; contradiction
    | some mid =>
      rw [last] at run
      obtain ⟨label, v, S⟩ := mid
      cases label with
      | none => contradiction
      | some l =>
        have stepEq : some (TM2.stepAux (M.tm.m l) v S) = some b := run
        cases stepEq
        have h := ih _ _ last
        change (S M.tm.k₁).length ≤ _ at h
        have cost := overhead M hs l
        have push := writes M.tm hs (M.tm.m l) v S M.tm.k₁ (by rw [Nat.card_congr M.outputAlphabet]; simp)
        rw [Nat.succ_mul]
        unfold outputRate at *
        omega

theorem output_length_le (hs : 2 ≤ Nat.card M.tm.σ) {input output} {n : ℕ}
    (run : TM2OutputsInTime M.tm input (some output) n) :
    output.length ≤ n * outputRate (size M.tm) := by
  have h := growth M hs run.steps _ _ run.evals_in_steps
  simpa [initList, haltList, distinct M, Ne.symm (distinct M)] using
    (h.trans (Nat.add_le_add_left (Nat.mul_le_mul_right _ run.steps_le_m) _))

private theorem pop_bound (tm : Turing.FinTM2) (q : tm.Stmt) (v : tm.σ)
    (S : ∀ k, List (tm.Γ k)) (k : tm.K) :
    (S k).length ≤ ((Turing.TM2.stepAux q v S).stk k).length + statementSize tm q := by
  induction q generalizing v S with
  | push j f rest ih =>
    have h := ih v (Function.update S j (f v :: S j))
    by_cases hj : k = j
    · subst k
      simp [Turing.TM2.stepAux, statementSize, Function.update_self] at h ⊢
      omega
    · simp [TM2.stepAux, statementSize, hj] at h ⊢
      omega
  | pop j f rest ih =>
    have h := ih (f v (S j).head?) (Function.update S j (S j).tail)
    by_cases hj : k = j
    · subst k
      simp [Turing.TM2.stepAux, statementSize] at h ⊢
      omega
    · simp [TM2.stepAux, statementSize, hj] at h ⊢
      omega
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

private theorem shrink (tm : Turing.FinTM2) (n : ℕ) (a b : tm.Cfg)
    (run : (flip bind tm.step)^[n] (some a) = some b) (k : tm.K) :
    (a.stk k).length ≤ (b.stk k).length + n * controlSize tm := by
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
        have h₂ := pop_bound tm (tm.m l) v S k
        have h₃ := statementSize_le_control tm l
        simp only [Nat.succ_mul]
        change _ ≤ (S k).length + _ at h₁
        omega

private theorem fixed (tm : FinTM2) [Subsingleton tm.σ] (q : tm.Stmt) (v w : tm.σ)
    (S T : ∀ k, List (tm.Γ k)) :
    (TM2.stepAux q v S).l = (TM2.stepAux q w T).l := by
  induction q generalizing v w S T with
  | push j f rest ih | pop j f rest ih | peek j f rest ih | load f rest ih =>
    simp only [TM2.stepAux]
    apply ih
  | branch f r s ihr ihs =>
    rw [Subsingleton.elim v w]
    cases hf : f w <;> simp [TM2.stepAux, hf] <;> first | apply ihr | apply ihs
  | goto f => rw [Subsingleton.elim v w]; rfl
  | halt => rfl
private theorem same_halt (tm : FinTM2) [Subsingleton tm.σ] (n : ℕ) (a b : tm.Cfg)
    (run : (flip bind tm.step)^[n] (some a) = some b) (halt : b.l = none)
    (c : tm.Cfg) (same : a.l = c.l) :
    ∃ d : tm.Cfg, (flip bind tm.step)^[n] (some c) = some d ∧ d.l = none := by
  induction n generalizing a c with
  | zero =>
    simp at run
    subst a
    exact ⟨c, rfl, same.symm.trans halt⟩
  | succ n ih =>
    rw [Function.iterate_succ_apply] at run ⊢
    obtain ⟨l,v,S⟩ := a
    obtain ⟨l',w,T⟩ := c
    change l = l' at same
    subst l'
    cases l with
    | none =>
      change (flip bind tm.step)^[n] none = some b at run
      rw [Function.iterate_fixed (show flip bind tm.step none = none by rfl)] at run
      contradiction
    | some l =>
      exact ih (TM2.stepAux (tm.m l) v S) run (TM2.stepAux (tm.m l) w T) (fixed tm _ _ _ _ _)

private theorem halt_max (tm : FinTM2) {n m : ℕ} {a b c : tm.Cfg}
    (r : (flip bind tm.step)^[n] (some a) = some b) (halt : b.l = none)
    (s : (flip bind tm.step)^[m] (some a) = some c) : m ≤ n := by
  by_contra! h
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le (show n + 1 ≤ m by omega)
  rw [Nat.add_comm, Function.iterate_add_apply, Function.iterate_succ_apply', r] at s
  obtain ⟨l,v,S⟩ := b
  change l = none at halt
  subst l
  change (flip bind tm.step)^[k] none = some c at s
  rw [Function.iterate_fixed (show flip bind tm.step none = none by rfl)] at s
  contradiction

theorem states_ge_two {budget bits run} (cert : ExpectedTime budget bits run) :
    2 ≤ Nat.card cert.machine.tm.σ := by
  by_contra! h
  let := cert.machine.tm.σFin
  rw [Nat.card_eq_fintype_card] at h
  let : Subsingleton cert.machine.tm.σ := Fintype.card_le_one_iff_subsingleton.mp (by omega)
  obtain ⟨short⟩ := cert.computes [] (fun _ => false)
  let x := List.replicate (short.steps * controlSize cert.machine.tm) false
  obtain ⟨long⟩ := cert.computes x (fun _ => false)
  obtain ⟨d,rd,hd⟩ := same_halt cert.machine.tm short.steps _ _ short.evals_in_steps rfl
    (initList cert.machine.tm ((machineInput x (List.ofFn (fun _ : Fin (bits x.length) => false))).map
      cert.machine.inputAlphabet.symm)) rfl
  have limit := halt_max cert.machine.tm rd hd long.evals_in_steps
  have len := shrink cert.machine.tm long.steps _ _ long.evals_in_steps cert.machine.tm.k₀
  simp [initList, haltList, Ne.symm (distinct cert.machine), machineInput, x] at len
  have := Nat.mul_le_mul_right (controlSize cert.machine.tm) limit
  omega

theorem expected_output_le {p : MachineProfile} {bits run} (h : Admits p bits run) (x : List Bool) :
    ∑ r, (run x r).length ≤ p.time.eval x.length * 2 ^ bits x.length * outputRate p.control := by
  obtain ⟨_, cert, cost⟩ := h
  refine le_trans ?_ (Nat.mul_le_mul_right _ (cert.expected x))
  rw [Finset.sum_mul]
  refine Finset.sum_le_sum fun r _ => ?_
  obtain ⟨exec⟩ := cert.computes x r
  have bound := output_length_le cert.machine (states_ge_two cert) exec
  rw [List.length_map] at bound
  exact bound.trans (Nat.mul_le_mul_left _ (by unfold outputRate; omega))

end ProtogaLattice.Protocols.IVC.TabulatedControl
