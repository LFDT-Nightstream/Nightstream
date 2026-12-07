import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Choosing between two finite byte machines using a leading flag byte
-/

namespace ProtogaLattice.Protocols.IVC.ByteChoice

open Turing ByteSubroutine BytePipeline

variable {K L V K' L' V' : Type} [DecidableEq K] [DecidableEq K']

def left (a : Program K L V) (b : Program K' L' V') :=
  { leftCall a b with resume := .inr (.inr true) }

def program (a : Program K L V) (b : Program K' L' V') : Program (Stacks K b.io) (Labels L L') (V⊕V') where
  io := .inl a.io
  main := .inr (.inr false)
  init := .inl a.init
  code
    | .inl l => (left a b).code (a.code l)
    | .inr (.inl l) => (rightCall a b).code (b.code l)
    | .inr (.inr false) => .pop (.inl a.io) (fun _ c => if c == some 1 then .inr b.init else .inl a.init)
      (.goto (Sum.elim (fun _ => .inl a.main) (fun _ => .inr (.inl b.main))))
    | .inr (.inr true) => .load (fun _ => .inl a.init) .halt

variable [Fintype K] [Fintype L] [Fintype V] [Fintype K'] [Fintype L'] [Fintype V']
variable (a : Program K L V) (b : Program K' L' V')

theorem init (xs : List UInt8) : initList (program a b).tm xs =
    (⟨some (.inr (.inr false)),.inl a.init,memory a b xs⟩ : (program a b).tm.Cfg) := by
  unfold initList
  congr 1; funext i; cases i with
  | inl k => by_cases h : k=a.io <;> simp [memory,program,Program.tm,h]; rfl
  | inr k => rfl

theorem left_entry (xs : List UInt8) : (program a b).tm.step (initList (program a b).tm ((0 : UInt8)::xs)) =
    some ((left a b).config (fun _ => []) (initList a.tm xs)) := by
  erw [init a b]
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,memory]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k=a.io <;> simp [Call.memory,left,leftCall,initList,memory,Function.update,h]
  | inr k => rfl

theorem right_entry (xs : List UInt8) : (program a b).tm.step (initList (program a b).tm ((1 : UInt8)::xs)) =
    some ((rightCall a b).config (fun _ => []) (initList b.tm xs)) := by
  rw [right_start a b xs]
  erw [init a b]
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,memory]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k=a.io <;> simp [memory,Function.update,h]
  | inr k => rfl

def endCfg (v : V⊕V') (xs : List UInt8) : (program a b).tm.Cfg := ⟨some (.inr (.inr true)),v,memory a b xs⟩

theorem left_end (xs : List UInt8) : (left a b).config (fun _ => []) (haltList a.tm xs) = endCfg a b (.inl a.init) xs := by
  unfold Call.config haltList endCfg
  congr 1; funext k; cases k with
  | inl k => by_cases h : k=a.io <;> simp [left,leftCall,Program.tm,Call.memory,memory,h]; rfl
  | inr k => rfl

theorem exit (v : V⊕V') (xs : List UInt8) :
    (program a b).tm.step (endCfg a b v xs) = some (haltList (program a b).tm xs) := by
  simp [program,Program.tm,TM2.step,TM2.stepAux,endCfg,haltList]
  congr 2; funext k; cases k with
  | inl k => by_cases h : k=a.io <;> simp [memory,h]; rfl
  | inr k => rfl

theorem wrap {xs output : List UInt8} {t s : ℕ} {start stop : (program a b).tm.Cfg}
    (entry : (program a b).tm.step (initList (program a b).tm xs) = some start)
    (run : (flip bind (program a b).tm.step)^[s] (some start) = some stop) (le : s≤t)
    (done : (program a b).tm.step stop = some (haltList (program a b).tm output)) :
    Nonempty (TM2OutputsInTime (program a b).tm xs (some output) (t+2)) := by
  let f := flip bind (program a b).tm.step
  refine ⟨{steps := (1+s)+1,steps_le_m := by omega,evals_in_steps := ?_}⟩
  change f^[(1+s)+1] (some (initList (program a b).tm xs)) = some (haltList (program a b).tm output)
  rw [Function.iterate_succ_apply]
  change f^[1+s] ((program a b).tm.step (initList (program a b).tm xs)) = _
  rw [entry,Function.iterate_add_apply]
  change f^[s] (some start) = some stop at run
  rw [run]
  exact done

theorem choose_left (xs out : List UInt8) (t : ℕ) (h : Nonempty (TM2OutputsInTime a.tm xs (some out) t)) :
    Nonempty (TM2OutputsInTime (program a b).tm ((0 : UInt8)::xs) (some out) (t+2)) := by
  obtain ⟨r⟩ := h
  have run := (left a b).run (fun _ => []) a.code (program a b).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [left_end] at run
  exact wrap a b (left_entry a b xs) run r.steps_le_m (exit a b _ _)

theorem choose_right (xs out : List UInt8) (t : ℕ) (h : Nonempty (TM2OutputsInTime b.tm xs (some out) t)) :
    Nonempty (TM2OutputsInTime (program a b).tm ((1 : UInt8)::xs) (some out) (t+2)) := by
  obtain ⟨r⟩ := h
  have run := (rightCall a b).run (fun _ => []) b.code (program a b).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [right_end] at run
  exact wrap a b (right_entry a b xs) run r.steps_le_m (exit a b _ _)

end ProtogaLattice.Protocols.IVC.ByteChoice
