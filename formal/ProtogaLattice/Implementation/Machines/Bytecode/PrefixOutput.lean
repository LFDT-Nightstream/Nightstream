import ProtogaLattice.Implementation.Machines.Bytecode.OutputStatus

/-! # Charging a fixed binary prefix on a machine's canonical output -/

namespace ProtogaLattice.Protocols.IVC.PrefixOutput
open Turing BytePipeline.BlockMap
attribute [local instance] FinTM2.kDecidableEq FinTM2.kFin FinTM2.ΛFin FinTM2.σFin
variable (m : FinTM2)

private def call : TypedSubroutine.Call m.K m.Γ m.Λ m.σ (Option m.Λ) m.σ :=
  ⟨id,some,none,id,id,fun _ => rfl⟩

private def memory : (call m).Memory := ⟨id,fun _ _ => rfl,fun _ _ _ => rfl⟩

private abbrev Code := TM2.Stmt m.Γ (Option m.Λ) m.σ

private def push : List (m.Γ m.k₁) → Code m
  | [] => .halt
  | a::xs => .push m.k₁ (fun _ => a) (push xs)

def machine (header : List (m.Γ m.k₁)) : FinTM2 :=
  {m with Λ := Option m.Λ, ΛFin := inferInstance, main := some m.main, m := fun
    | some l => (call m).code (m.m l)
    | none => push m header.reverse}

private theorem push_nodes (xs : List (m.Γ m.k₁)) : TypedSubroutine.nodes (push m xs) = xs.length+1 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [push,TypedSubroutine.nodes,ih]; omega

theorem control (header : List (m.Γ m.k₁)) : controlSize (machine m header) = controlSize m + header.length + 2 := by
  let tm := machine m header
  have code (l : m.Λ) : statementSize tm (tm.m (some l)) = statementSize m (m.m l) :=
    (TypedSubroutine.nodes_eq tm _).trans (((call m).nodes_code _).trans (TypedSubroutine.nodes_eq m _).symm)
  have last : statementSize tm (tm.m none) = header.length + 1 := by
    erw [TypedSubroutine.nodes_eq]; exact (push_nodes m _).trans (by simp)
  unfold controlSize
  change Nat.card m.σ + Nat.card (Option m.Λ) + Nat.card m.K + _ + (∑ l : Option m.Λ, statementSize tm (tm.m l)) = _
  rw [Fintype.sum_option]
  simp only [code,last,Nat.card_eq_fintype_card,Fintype.card_option]
  change _ + _ + _ + (∑ k, Nat.card (m.Γ k)) + _ = _
  omega

private theorem finish (xs out : List (m.Γ m.k₁)) :
    TM2.stepAux (push m xs) m.initialState (haltList m out).stk =
      ⟨none,m.initialState,(haltList m (xs.reverse++out)).stk⟩ := by
  induction xs generalizing out with
  | nil => rfl
  | cons a xs ih =>
    have put : Function.update (haltList m out).stk m.k₁ (a::(haltList m out).stk m.k₁) = (haltList m (a::out)).stk := by
      funext k
      by_cases h : k=m.k₁
      · subst k; simp [haltList]
      · simp [haltList,h]
    simpa only [push,TM2.stepAux,put,List.reverse_cons,List.append_assoc,List.singleton_append] using ih (a::out)

theorem outputs (header input out) {time : ℕ} (h : TM2OutputsInTime m input (some out) time) :
    Nonempty (TM2OutputsInTime (machine m header) input (some (header++out)) (time+1)) := by
  let tm := machine m header
  have body := (call m).run (memory m) m.m tm.m (fun _ => rfl) h.steps h.evals_in_steps
  have last : Runs tm ((call m).config (memory m) (haltList m out)) (haltList tm (header++out)) 1 := by
    apply congrArg some
    exact (finish m header.reverse out).trans (by rw [List.reverse_reverse]; rfl)
  exact ⟨{steps := h.steps+1, evals_in_steps := runs_join body last, steps_le_m := Nat.succ_le_succ h.steps_le_m}⟩

noncomputable def profile (p : MachineProfile) (width : ℕ) : MachineProfile :=
  {p with control := p.control+width+2, time := p.time+1}

theorem admits {p : MachineProfile} {bits : ℕ → ℕ} {A : (x : List Bool) → (Fin (bits x.length) → Bool) → List Bool}
    (h : p.Admits bits A) (header : List Bool) :
    (profile p header.length).Admits bits (fun x r => header ++ A x r) := by
  obtain ⟨tape,S,size⟩ := h
  let M := S.machine
  let xs := header.map M.outputAlphabet.symm
  let B : TM2ComputableAux (Option Bool) Bool := ⟨machine M.tm xs,M.inputAlphabet,M.outputAlphabet⟩
  refine ⟨tape,⟨{machine := B, finiteAlphabet := S.finiteAlphabet, steps := fun x r => S.steps x r+1,
                 computes := ?_, expected := ?_},?_⟩⟩
  · intro x r
    obtain ⟨run⟩ := S.computes x r
    change Nonempty (TM2OutputsInTime (machine M.tm xs) _ (some ((header++A x r).map M.outputAlphabet.symm)) _)
    erw [List.map_append (f := M.outputAlphabet.symm) (l₁ := header)]
    exact outputs M.tm xs _ _ run
  · intro x
    have := S.expected x
    simp only [Finset.sum_add_distrib,Finset.sum_const,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,
      Fintype.card_fin,smul_eq_mul,mul_one,profile,Polynomial.eval_add,Polynomial.eval_one,Nat.add_mul,one_mul]
    omega
  · change controlSize (machine M.tm xs) ≤ p.control+header.length+2
    simp only [control,xs,M,List.length_map]
    omega
end ProtogaLattice.Protocols.IVC.PrefixOutput
