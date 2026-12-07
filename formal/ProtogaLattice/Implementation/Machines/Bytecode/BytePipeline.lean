import ProtogaLattice.Implementation.Machines.Bytecode.ByteSubroutine
import ProtogaLattice.Implementation.Machines.Bytecode.MachineOutput
import Mathlib.Data.FinEnum

/-!
# Sequential composition of finite machines sharing their byte input and output stack
-/

namespace ProtogaLattice.Protocols.IVC.BytePipeline

open Turing ByteSubroutine

structure Program (K L V : Type) where
  io : K
  main : L
  init : V
  code : L → Code K L V

variable {K L V K' L' V' : Type}

def Program.tm [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : Program K L V) : FinTM2 where
  K := K
  k₀ := p.io
  k₁ := p.io
  Γ _ := UInt8
  Λ := L
  main := p.main
  σ := V
  initialState := p.init
  m := p.code

abbrev Stacks (K : Type) {K' : Type} (io : K') := K ⊕ {k : K' // k ≠ io}
abbrev Labels (L R : Type) := L ⊕ R ⊕ Bool

def leftCall (a : Program K L V) (b : Program K' L' V') :
    Call K L V (Stacks K b.io) (Labels L L') (V ⊕ V') where
  stack := Sum.inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := Sum.inl
  resume := .inr (.inr false)
  state := Sum.inl
  localState := Sum.elim id (fun _ => a.init)
  local_state := fun _ => rfl

variable [DecidableEq K] [DecidableEq K']

def rightCall (a : Program K L V) (b : Program K' L' V') :
    Call K' L' V' (Stacks K b.io) (Labels L L') (V ⊕ V') where
  stack k := if h : k = b.io then Sum.inl a.io else .inr ⟨k,h⟩
  localStack
    | .inl k => if k = a.io then some b.io else none
    | .inr k => some k.val
  local_iff := by
    intro j k
    cases j with
    | inl i => by_cases hi : i = a.io <;> by_cases hk : k = b.io <;> simp [hi,hk,eq_comm]
    | inr i => by_cases hk : k = b.io
               · simp [hk,i.property]
               · simp [hk,Subtype.ext_iff]
  label := fun l => .inr (.inl l)
  resume := .inr (.inr true)
  state := Sum.inr
  localState := Sum.elim (fun _ => b.init) id
  local_state := fun _ => rfl

def thenRun (a : Program K L V) (b : Program K' L' V') :
    Program (Stacks K b.io) (Labels L L') (V ⊕ V') where
  io := .inl a.io
  main := .inl a.main
  init := .inl a.init
  code
    | .inl l => (leftCall a b).code (a.code l)
    | .inr (.inl l) => (rightCall a b).code (b.code l)
    | .inr (.inr false) => .load (fun _ => .inr b.init) (.goto fun _ => .inr (.inl b.main))
    | .inr (.inr true) => .load (fun _ => .inl a.init) .halt

variable [Fintype K] [Fintype L] [Fintype V] [Fintype K'] [Fintype L'] [Fintype V']

def memory (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) : Stacks K b.io → List UInt8
  | .inl k => if k = a.io then xs else []
  | .inr _ => []

theorem left_start (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (leftCall a b).config (fun _ => []) (initList a.tm xs) = initList (thenRun a b).tm xs := by
  unfold Call.config initList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k = a.io <;> simp [leftCall, Program.tm, Call.memory, thenRun, h]
  | inr k => simp [leftCall, Program.tm, Call.memory, thenRun]

theorem left_end (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (leftCall a b).config (fun _ => []) (haltList a.tm xs) =
      (⟨some (.inr (.inr false)),.inl a.init,memory a b xs⟩ : (thenRun a b).tm.Cfg) := by
  unfold Call.config haltList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k = a.io <;> simp [leftCall, Program.tm, Call.memory, memory, h]; rfl
  | inr k => rfl

theorem right_start (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (rightCall a b).config (fun _ => []) (initList b.tm xs) =
      (⟨some (.inr (.inl b.main)),.inr b.init,memory a b xs⟩ : (thenRun a b).tm.Cfg) := by
  unfold Call.config initList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k = a.io <;> simp [rightCall, Program.tm, Call.memory, memory, h]; rfl
  | inr k => simp [rightCall, Program.tm, Call.memory, memory, k.property]

theorem right_end (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (rightCall a b).config (fun _ => []) (haltList b.tm xs) =
      (⟨some (.inr (.inr true)),.inr b.init,memory a b xs⟩ : (thenRun a b).tm.Cfg) := by
  unfold Call.config haltList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k = a.io <;> simp [rightCall, Program.tm, Call.memory, memory, h]; rfl
  | inr k => simp [rightCall, Program.tm, Call.memory, memory, k.property]

theorem start_right (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (thenRun a b).tm.step ((leftCall a b).config (fun _ => []) (haltList a.tm xs)) =
      some ((rightCall a b).config (fun _ => []) (initList b.tm xs)) := by
  rw [left_end,right_start]
  rfl

theorem halt_right (a : Program K L V) (b : Program K' L' V') (xs : List UInt8) :
    (thenRun a b).tm.step ((rightCall a b).config (fun _ => []) (haltList b.tm xs)) =
      some (haltList (thenRun a b).tm xs) := by
  rw [right_end]
  simp [Program.tm, thenRun, TM2.step, TM2.stepAux, haltList]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k = a.io <;> simp [memory,h]; rfl
  | inr k => rfl

/-- The first and second programs share one byte stack and have disjoint scratch space.
Entering the second program and halting the combined machine cost one transition each. -/
theorem thenRun_time (a : Program K L V) (b : Program K' L' V') (xs mid out : List UInt8) (p q : ℕ)
    (first : Nonempty (TM2OutputsInTime a.tm xs (some mid) p))
    (second : Nonempty (TM2OutputsInTime b.tm mid (some out) q)) :
    Nonempty (TM2OutputsInTime (thenRun a b).tm xs (some out) (p+q+2)) := by
  obtain ⟨r⟩ := first
  obtain ⟨s⟩ := second
  have ra := (leftCall a b).run (fun _ => []) a.code (thenRun a b).code (fun _ => rfl) r.steps r.evals_in_steps
  have rb := (rightCall a b).run (fun _ => []) b.code (thenRun a b).code (fun _ => rfl) s.steps s.evals_in_steps
  erw [left_start] at ra
  let P := (thenRun a b).tm
  let F := flip bind P.step
  change F^[r.steps] (some (initList P xs)) = _ at ra
  change F^[s.steps] _ = _ at rb
  refine ⟨{ steps := (1+s.steps)+(1+r.steps)
            steps_le_m := by have := r.steps_le_m; have := s.steps_le_m; omega
            evals_in_steps := ?_ }⟩
  change F^[(1+s.steps)+(1+r.steps)] (some (initList P xs)) = some (haltList P out)
  rw [Function.iterate_add_apply, Function.iterate_add_apply F 1 r.steps, ra]
  rw [Function.iterate_one]
  change F^[1+s.steps] (P.step ((leftCall a b).config (fun _ => []) (haltList a.tm mid))) = _
  erw [start_right a b mid, Function.iterate_add_apply, rb]
  exact halt_right a b out

def Program.Computes {α : Type} (a : Program K L V) (input output : α → List UInt8) : Prop :=
  ∃ p : Polynomial ℕ, ∀ x, Nonempty (TM2OutputsInTime a.tm (input x) (some (output x)) (p.eval (input x).length))

theorem monotone_eval (p : Polynomial ℕ) : Monotone p.eval := by
  intro n m h
  induction p using Polynomial.induction_on' with
  | add p q hp hq => simpa only [Polynomial.eval_add] using Nat.add_le_add hp hq
  | monomial k c => simp only [Polynomial.eval_monomial]; gcongr

theorem Program.Computes.thenRun {α : Type} (a : Program K L V) (b : Program K' L' V')
    {input intermediate output : α → List UInt8}
    (first : a.Computes input intermediate) (second : b.Computes intermediate output) :
    (thenRun a b).Computes input output := by
  obtain ⟨p, hp⟩ := first
  obtain ⟨q, hq⟩ := second
  refine ⟨p + q.comp (Polynomial.X + p * Polynomial.C (controlSize a.tm)) + Polynomial.C 2, fun x => ?_⟩
  obtain ⟨r⟩ := hp x
  have size := monotone_eval q (outputs_length_le a.tm r)
  obtain ⟨both⟩ := thenRun_time a b (input x) (intermediate x) (output x) _ _ ⟨r⟩ (hq x)
  refine ⟨{ steps := both.steps, evals_in_steps := both.evals_in_steps, steps_le_m := both.steps_le_m.trans ?_ }⟩
  simp only [Polynomial.eval_add,Polynomial.eval_comp,Polynomial.eval_C,Polynomial.eval_mul,Polynomial.eval_X]
  exact Nat.add_le_add_right (Nat.add_le_add_left size _) _

end ProtogaLattice.Protocols.IVC.BytePipeline
