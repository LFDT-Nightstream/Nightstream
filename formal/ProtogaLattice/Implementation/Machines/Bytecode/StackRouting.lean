import ProtogaLattice.Implementation.Machines.Bytecode.TypedSubroutine

/-! # Executing a TM2 subroutine on renamed physical stacks -/

namespace ProtogaLattice.Protocols.IVC.TypedSubroutine

open Turing

variable {K L V K' L' V' : Type} {Γ : K' → Type} (c : Call K Γ L V L' V')
variable [DecidableEq K] [DecidableEq K']

noncomputable def Call.emptyMemory (inj : Function.Injective c.stack) : c.Memory := by
  classical
  let extend (mem : ∀ k, List (Γ (c.stack k))) (j : K') : List (Γ j) :=
    if h : ∃ i, c.stack i = j then h.choose_spec ▸ mem h.choose else []
  have at_slot (mem k) : extend mem (c.stack k) = mem k := by
    let h : ∃ i, c.stack i = c.stack k := ⟨k,rfl⟩
    simp only [extend,dite_eq_left h]
    have align (i : K) (e : c.stack i = c.stack k) : e ▸ mem i = mem k := by
      obtain rfl := inj e
      rfl
    exact align _ h.choose_spec
  refine ⟨extend,at_slot,?_⟩
  intro mem k w
  funext j
  by_cases h : ∃ i, c.stack i = j
  · obtain ⟨i,rfl⟩ := h
    rw [at_slot]
    by_cases e : i=k
    · subst i; simp
    · rw [Function.update_of_ne (fun eqn => e (inj eqn)),at_slot,Function.update_of_ne e]
  · have ne : j ≠ c.stack k := fun e => h ⟨k,e.symm⟩
    rw [Function.update_of_ne ne]
    simp [extend,h]

theorem Call.emptyMemory_outside (inj : Function.Injective c.stack) (mem) (j)
    (outside : ¬ ∃ i, c.stack i = j) : (c.emptyMemory inj).extend mem j = [] := by
  classical
  simp [emptyMemory,outside]

def Call.reindex {A : K → Type} (h : A = Γ ∘ c.stack) (cfg : TM2.Cfg A L V) : c.SourceConfig :=
  cast (congrArg (fun g => TM2.Cfg g L V) h) cfg

omit [DecidableEq K] [DecidableEq K'] in
theorem Call.reindex_cfg {A : K → Type} (h : A = Γ ∘ c.stack) (l : Option L) (v : V) (st : ∀ k, List (A k)) :
    c.reindex h ⟨l,v,st⟩ = ⟨l,v,cast (congrArg (fun a : K → Type => ∀ k, List (a k)) h) st⟩ := by cases h; rfl

theorem Call.config_on {A : K → Type} (h : A = Γ ∘ c.stack) (mem : c.Memory) (cfg : TM2.Cfg A L V) (i : K) :
    (c.config mem (c.reindex h cfg)).stk (c.stack i) = cast (congrArg List (congrFun h i)) (cfg.stk i) := by
  cases h
  exact mem.stack_eq _ _

theorem Call.run_reindexed {A : K → Type} (h : A = Γ ∘ c.stack) (memory : c.Memory)
    (localCode : L → TM2.Stmt A L V) (caller : L' → TM2.Stmt Γ L' V')
    (linked : ∀ l, caller (c.label l) = c.code (cast (congrArg (fun a => TM2.Stmt a L V) h) (localCode l)))
    (n : ℕ) {a b : TM2.Cfg A L V} (ran : (flip bind (TM2.step localCode))^[n] (some a) = some b) :
    (flip bind (TM2.step caller))^[n] (some (c.config memory (c.reindex h a))) =
      some (c.config memory (c.reindex h b)) := by
  cases h
  exact c.run memory localCode caller linked n ran

end ProtogaLattice.Protocols.IVC.TypedSubroutine
