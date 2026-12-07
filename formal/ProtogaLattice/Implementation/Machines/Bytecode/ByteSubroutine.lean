import Mathlib.Computability.TuringMachine.Computable

/-!
# Calling a finite byte-stack machine inside another TM2 computation
-/

namespace ProtogaLattice.Protocols.IVC.ByteSubroutine

open Turing

abbrev Code (K L V : Type) := TM2.Stmt (fun _ : K => UInt8) L V
abbrev Config (K L V : Type) := TM2.Cfg (fun _ : K => UInt8) L V

structure Call (K L V K' L' V' : Type) where
  stack : K → K'
  localStack : K' → Option K
  local_iff : ∀ k' k, localStack k' = some k ↔ k' = stack k
  label : L → L'
  resume : L'
  state : V → V'
  localState : V' → V
  local_state : ∀ v, localState (state v) = v

variable {K L V K' L' V' : Type}

def Call.code (c : Call K L V K' L' V') : Code K L V → Code K' L' V'
  | .push k f q => .push (c.stack k) (fun v => f (c.localState v)) (c.code q)
  | .pop k f q => .pop (c.stack k) (fun v x => c.state (f (c.localState v) x)) (c.code q)
  | .peek k f q => .peek (c.stack k) (fun v x => c.state (f (c.localState v) x)) (c.code q)
  | .load f q => .load (fun v => c.state (f (c.localState v))) (c.code q)
  | .branch f p q => .branch (fun v => f (c.localState v)) (c.code p) (c.code q)
  | .goto l => .goto (fun v => c.label (l (c.localState v)))
  | .halt => .goto (fun _ => c.resume)

def Call.memory (c : Call K L V K' L' V') (saved : K' → List UInt8)
    (localMem : K → List UInt8) (k : K') : List UInt8 :=
  (c.localStack k).elim (saved k) localMem

def Call.config (c : Call K L V K' L' V') (saved : K' → List UInt8) (x : Config K L V) : Config K' L' V' :=
  ⟨some (x.l.elim c.resume c.label), c.state x.var, c.memory saved x.stk⟩

theorem Call.memory_stack (c : Call K L V K' L' V') (saved : K' → List UInt8)
    (mem : K → List UInt8) (k : K) : c.memory saved mem (c.stack k) = mem k := by
  simp [Call.memory, (c.local_iff (c.stack k) k).mpr rfl]

variable [DecidableEq K] [DecidableEq K']

theorem Call.memory_update (c : Call K L V K' L' V') (saved : K' → List UInt8)
    (mem : K → List UInt8) (k : K) (w : List UInt8) :
    Function.update (c.memory saved mem) (c.stack k) w = c.memory saved (Function.update mem k w) := by
  funext j
  by_cases h : j = c.stack k
  · subst j; rw [Function.update_self, c.memory_stack, Function.update_self]
  · rw [Function.update_of_ne h]
    unfold Call.memory
    cases hj : c.localStack j with
    | none => rfl
    | some i =>
      have ne : i ≠ k := fun eq => h ((c.local_iff j k).mp (eq ▸ hj))
      exact (Function.update_of_ne ne _ _).symm

theorem Call.step_statement (c : Call K L V K' L' V') (saved : K' → List UInt8)
    (q : Code K L V) (v : V) (s : K → List UInt8) :
    TM2.stepAux (c.code q) (c.state v) (c.memory saved s) = c.config saved (TM2.stepAux q v s) := by
  induction q generalizing s v with
  | push k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, c.memory_stack, c.memory_update, ih]
  | peek k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, c.memory_stack, ih]
  | pop k f q ih => simp only [Call.code, TM2.stepAux, c.local_state, c.memory_stack, c.memory_update, ih]
  | load f q ih => simp only [Call.code, TM2.stepAux, c.local_state, ih]
  | branch f p q ihp ihq => cases h : f v <;> simp [Call.code, c.local_state, h, ihp, ihq]
  | goto f => simp [Call.code, Call.config, c.local_state]
  | halt => rfl

/-- Transplanting all instructions changes a halt into a jump to the caller, preserves its
other stacks, and costs exactly as many transitions as the original terminating run. -/
theorem Call.run (c : Call K L V K' L' V') (saved : K' → List UInt8)
    (localCode : L → Code K L V) (caller : L' → Code K' L' V')
    (linked : ∀ l, caller (c.label l) = c.code (localCode l)) (n : ℕ) {a b : Config K L V}
    (ran : (flip bind (TM2.step localCode))^[n] (some a) = some b) :
    (flip bind (TM2.step caller))^[n] (some (c.config saved a)) = some (c.config saved b) := by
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
        (some (TM2.stepAux (caller (c.label l)) (c.state v) (c.memory saved s))) = _
      rw [linked, c.step_statement]
      exact ih ran

end ProtogaLattice.Protocols.IVC.ByteSubroutine
