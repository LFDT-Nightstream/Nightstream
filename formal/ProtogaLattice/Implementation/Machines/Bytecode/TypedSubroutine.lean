import Mathlib.Computability.TuringMachine.Computable

/-!
# Calling a TM2 computation with dependent stack alphabets
-/

namespace ProtogaLattice.Protocols.IVC.TypedSubroutine

open Turing

variable {K L V K' L' V' : Type} {Γ : K' → Type}

structure Call (K : Type) (Γ : K' → Type) (L V L' V' : Type) where
  stack : K → K'
  label : L → L'
  resume : L'
  state : V → V'
  localState : V' → V
  local_state : ∀ v, localState (state v) = v

variable (c : Call K Γ L V L' V')

abbrev Call.SourceCode := TM2.Stmt (Γ ∘ c.stack) L V
abbrev Call.SourceConfig := TM2.Cfg (Γ ∘ c.stack) L V

def Call.code (c : Call K Γ L V L' V') : c.SourceCode → TM2.Stmt Γ L' V'
  | .push k f q => .push (c.stack k) (fun v => f (c.localState v)) (c.code q)
  | .pop k f q => .pop (c.stack k) (fun v x => c.state (f (c.localState v) x)) (c.code q)
  | .peek k f q => .peek (c.stack k) (fun v x => c.state (f (c.localState v) x)) (c.code q)
  | .load f q => .load (fun v => c.state (f (c.localState v))) (c.code q)
  | .branch f p q => .branch (fun v => f (c.localState v)) (c.code p) (c.code q)
  | .goto l => .goto (fun v => c.label (l (c.localState v)))
  | .halt => .goto (fun _ => c.resume)

variable [DecidableEq K] [DecidableEq K']

structure Call.Memory where
  extend : (∀ k, List (Γ (c.stack k))) → (∀ j, List (Γ j))
  stack_eq : ∀ mem k, extend mem (c.stack k) = mem k
  update_eq : ∀ mem k w, Function.update (extend mem) (c.stack k) w =
    extend (Function.update mem k w)

def Call.config (memory : c.Memory) (x : c.SourceConfig) : TM2.Cfg Γ L' V' :=
  ⟨some (x.l.elim c.resume c.label), c.state x.var, memory.extend x.stk⟩

theorem Call.step_statement (memory : c.Memory)
    (q : c.SourceCode) (v : V) (s : ∀ k, List (Γ (c.stack k))) :
    TM2.stepAux (c.code q) (c.state v) (memory.extend s) = c.config memory (TM2.stepAux q v s) := by
  induction q generalizing s v with
  | push k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, memory.stack_eq, memory.update_eq, ih]
  | peek k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, memory.stack_eq, ih]
  | pop k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, memory.stack_eq, memory.update_eq, ih]
  | load f q ih => simp only [Call.code, TM2.stepAux, c.local_state, ih]
  | branch f p q ihp ihq => cases h : f v <;> simp [Call.code, c.local_state, h, ihp, ihq]
  | goto f => simp [Call.code, Call.config, c.local_state]
  | halt => rfl

/-- Transplanting all instructions changes a halt into a jump to the caller, preserves its
other stacks, and costs exactly as many transitions as the original terminating run. -/
theorem Call.run (memory : c.Memory)
    (localCode : L → c.SourceCode) (caller : L' → TM2.Stmt Γ L' V')
    (linked : ∀ l, caller (c.label l) = c.code (localCode l)) (n : ℕ) {a b : c.SourceConfig}
    (ran : (flip bind (TM2.step localCode))^[n] (some a) = some b) :
    (flip bind (TM2.step caller))^[n] (some (c.config memory a)) = some (c.config memory b) := by
  induction n generalizing a with
  | zero => cases Option.some.inj ran; rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply] at ran ⊢
    rcases a with ⟨_ | l,v,s⟩
    · have none_stays : (flip bind (TM2.step localCode))^[n] none = none :=
        Function.iterate_fixed (f := flip bind (TM2.step localCode)) rfl n
      change (flip bind (TM2.step localCode))^[n] none = some b at ran
      rw [none_stays] at ran
      contradiction
    · change (flip bind (TM2.step localCode))^[n] (some (TM2.stepAux (localCode l) v s)) = _ at ran
      change (flip bind (TM2.step caller))^[n]
        (some (TM2.stepAux (caller (c.label l)) (c.state v) (memory.extend s))) = _
      rw [linked, c.step_statement]
      exact ih ran

end ProtogaLattice.Protocols.IVC.TypedSubroutine
