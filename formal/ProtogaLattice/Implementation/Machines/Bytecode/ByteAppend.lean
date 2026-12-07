import ProtogaLattice.Implementation.Machines.Cost.BytePipelineCost

/-!
# Concatenating the outputs of two finite byte programs on a common input
-/

namespace ProtogaLattice.Protocols.IVC.ByteAppend

open Turing ByteSubroutine BytePipeline

variable {K L V K' L' V' : Type}
abbrev Stack (K K' : Type) := K ⊕ K' ⊕ Unit
abbrev Label (L L' : Type) := L ⊕ L' ⊕ Fin 5
abbrev Reg (V V' : Type) := V ⊕ V' ⊕ Option UInt8

def left (a : Program K L V) : Call K L V (Stack K K') (Label L L') (Reg V V') where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .inl
  resume := .inr (.inr 2)
  state := .inl
  localState := Sum.elim id (fun _ => a.init)
  local_state := fun _ => rfl

def right (b : Program K' L' V') : Call K' L' V' (Stack K K') (Label L L') (Reg V V') where
  stack := fun j => .inr (.inl j)
  localStack := Sum.elim (fun _ => none) (Sum.elim some (fun _ => none))
  local_iff := by intro j k; rcases j with j | (j | j) <;> simp
  label := fun l => .inr (.inl l)
  resume := .inr (.inr 3)
  state := fun v => .inr (.inl v)
  localState := Sum.elim (fun _ => b.init) (Sum.elim id (fun _ => b.init))
  local_state := fun _ => rfl

abbrev tmp : Stack K K' := .inr (.inr ())
def byte : Reg V V' → Option UInt8 := Sum.elim (fun _ => none) (Sum.elim (fun _ => none) id)
def recv (_ : Reg V V') (v : Option UInt8) : Reg V V' := .inr (.inr v)
def jump (i : Fin 5) : Code (Stack K K') (Label L L') (Reg V V') :=
  .load (fun _ => .inr (.inr none)) (.goto fun _ => .inr (.inr i))

def program (a : Program K L V) (b : Program K' L' V') : Program (Stack K K') (Label L L') (Reg V V') where
  io := .inr (.inl b.io)
  main := .inr (.inr 0)
  init := .inr (.inr none)
  code
    | .inl l => (left a).code (a.code l)
    | .inr (.inl l) => (right b).code (b.code l)
    | .inr (.inr 0) => .pop (.inr (.inl b.io)) recv <| .branch (fun v => (byte v).isSome)
      (.push tmp (fun v => (byte v).getD 0) (jump 0)) (jump 1)
    | .inr (.inr 1) => .pop tmp recv <| .branch (fun v => (byte v).isSome)
      (.push (.inl a.io) (fun v => (byte v).getD 0) <|
        .push (.inr (.inl b.io)) (fun v => (byte v).getD 0) (jump 1))
      (.load (fun _ => .inl a.init) (.goto fun _ => .inl a.main))
    | .inr (.inr 2) => .load (fun _ => .inr (.inl b.init)) (.goto fun _ => .inr (.inl b.main))
    | .inr (.inr 3) => .pop (.inl a.io) recv <| .branch (fun v => (byte v).isSome)
      (.push tmp (fun v => (byte v).getD 0) (jump 3)) (jump 4)
    | .inr (.inr 4) => .pop tmp recv <| .branch (fun v => (byte v).isSome)
      (.push (.inr (.inl b.io)) (fun v => (byte v).getD 0) (jump 4))
      (.load (fun _ => .inr (.inr none)) .halt)

variable [DecidableEq K] [Fintype K] [Fintype L] [Fintype V]
variable [DecidableEq K'] [Fintype K'] [Fintype L'] [Fintype V']
variable (a : Program K L V) (b : Program K' L' V')

def mem (x y z : List UInt8) : Stack K K' → List UInt8
  | .inl k => if k = a.io then x else []
  | .inr (.inl k) => if k = b.io then y else []
  | .inr (.inr _) => z

def cfg (l : Fin 5) (x y z : List UInt8) (v : Reg V V' := .inr (.inr none)) : (program a b).tm.Cfg :=
  ⟨some (.inr (.inr l)),v,mem a b x y z⟩

abbrev Steps (n : ℕ) (s t : (program a b).tm.Cfg) :=
  (flip bind (program a b).tm.step)^[n] (some s) = some t

theorem step_then {n : ℕ} {s t u : (program a b).tm.Cfg} (step : (program a b).tm.step s = some t)
    (run : Steps a b n t u) : Steps a b (n+1) s u := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (program a b).tm.step)^[n]) step) run

theorem append_steps {m n : ℕ} {s t u : (program a b).tm.Cfg} (h : Steps a b m s t) (j : Steps a b n t u) :
    Steps a b (m+n) s u := by
  unfold Steps at *
  rw [Nat.add_comm, Function.iterate_add_apply, h, j]

macro "append_io" : tactic => `(tactic|
  (funext k; rcases k with k | (k | k)
   · by_cases h : k = a.io <;> simp [Function.update,mem,h]
   · by_cases h : k = b.io <;> simp [Function.update,mem,h]
   · rfl))

macro "append_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,recv,tmp,jump, *]
   <;> congr 2 <;> append_io))

theorem reverse_input (ys rev : List UInt8) :
    Steps a b (ys.length+1) (cfg a b 0 [] ys rev) (cfg a b 1 [] [] (ys.reverse ++ rev)) := by
  induction ys generalizing rev with
  | nil => apply step_then a b (run := (rfl : Steps a b 0 _ _)); append_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then a b (run := ih (x::rev)); append_step

theorem enter (input : List UInt8) : (program a b).tm.step (cfg a b 1 input input []) =
    some ((left a).config (mem a b [] input []) (initList a.tm input)) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,recv,byte,Call.config,left,tmp]
  congr 2; funext k; rcases k with k | (k | k)
  · by_cases h : k=a.io <;> simp [Call.memory,initList,Function.update,mem,h]
  · rfl
  · rfl

theorem duplicate (rev input : List UInt8) :
    Steps a b (rev.length+1) (cfg a b 1 input input rev)
      ((left a).config (mem a b [] (rev.reverse++input) []) (initList a.tm (rev.reverse++input))) := by
  induction rev generalizing input with
  | nil => apply step_then a b (run := (rfl : Steps a b 0 _ _)); exact enter a b input
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then a b (run := ih (x::input)); append_step

theorem between (x y : List UInt8) : (program a b).tm.step
    ((left a).config (mem a b [] y []) (haltList a.tm x)) =
      some ((right b).config (mem a b x [] []) (initList b.tm y)) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,Call.config,left,right,haltList]
  congr 2; funext k; rcases k with k | (k | k)
  · by_cases h : k=a.io <;> simp [Call.memory,initList,mem,h]; rfl
  · by_cases h : k=b.io <;> simp [Call.memory,initList,mem,h]
  · rfl

theorem exit (x y : List UInt8) : (right b).config (mem a b x [] []) (haltList b.tm y) =
      cfg a b 3 x y [] (.inr (.inl b.init)) := by
  unfold Call.config cfg
  congr 1; funext k; rcases k with k | (k | k)
  · rfl
  · by_cases h : k=b.io <;> simp [right,Call.memory,haltList,Program.tm,mem,h]; rfl
  · rfl

theorem reverse_left (xs ys rev : List UInt8) (v : Reg V V') :
    Steps a b (xs.length+1) (cfg a b 3 xs ys rev v) (cfg a b 4 [] ys (xs.reverse++rev)) := by
  induction xs generalizing rev v with
  | nil => apply step_then a b (run := (rfl : Steps a b 0 _ _)); append_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then a b (run := ih (x::rev) (.inr (.inr none))); append_step

theorem prepend (rev ys : List UInt8) :
    Steps a b (rev.length+1) (cfg a b 4 [] ys rev) (haltList (program a b).tm (rev.reverse++ys)) := by
  induction rev generalizing ys with
  | nil =>
    apply step_then a b (run := (rfl : Steps a b 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,recv,byte,tmp,haltList]
    congr 2; funext k; rcases k with k | (k | k)
    · simp [mem,Function.update]
    · by_cases h : k=b.io <;> simp [mem,Function.update,h]; rfl
    · rfl
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply step_then a b (run := ih (x::ys)); append_step

theorem run (xs ys zs : List UInt8) (m n : ℕ)
    (h : Nonempty (TM2OutputsInTime a.tm xs (some ys) m))
    (j : Nonempty (TM2OutputsInTime b.tm xs (some zs) n)) :
    Nonempty (TM2OutputsInTime (program a b).tm xs (some (ys++zs)) (m+n+2*xs.length+2*ys.length+5)) := by
  obtain ⟨f⟩ := h
  obtain ⟨g⟩ := j
  have copy := reverse_input a b xs []
  have share := duplicate a b xs.reverse []
  have first := (left a).run (mem a b [] xs []) a.code (program a b).code (fun _ => rfl) f.steps f.evals_in_steps
  have second := (right b).run (mem a b ys [] []) b.code (program a b).code (fun _ => rfl) g.steps g.evals_in_steps
  erw [exit] at second
  have both := step_then a b (between a b ys xs) second
  simp only [List.reverse_reverse, List.append_nil, List.length_reverse] at copy share
  have rev := reverse_left a b ys zs [] (.inr (.inl b.init))
  have emit := prepend a b ys.reverse zs
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at rev emit
  have all := append_steps a b (append_steps a b (append_steps a b (append_steps a b
    (append_steps a b copy share) first) both) rev) emit
  have init : initList (program a b).tm xs = cfg a b 0 [] xs [] := by
    unfold initList cfg
    congr 1; funext k; rcases k with k | (k | k)
    · simp [Program.tm,program,mem]
    · by_cases h : k=b.io <;> simp [Program.tm,program,mem,h]; rfl
    · rfl
  refine ⟨{ steps := (xs.length+1)+(xs.length+1)+f.steps+(g.steps+1)+(ys.length+1)+(ys.length+1)
            evals_in_steps := ?_
            steps_le_m := ?_ }⟩
  · erw [init]
    exact all
  · have := f.steps_le_m
    have := g.steps_le_m
    omega

theorem computes {α : Type} {input leftOut rightOut : α → List UInt8} (f : a.Computes input leftOut)
    (g : b.Computes input rightOut) : (program a b).Computes input (fun x => leftOut x ++ rightOut x) := by
  obtain ⟨u,hu⟩ := f
  obtain ⟨v,hv⟩ := g
  refine ⟨u+v+Polynomial.C 4*Polynomial.X+Polynomial.C 2*u*Polynomial.C (controlSize a.tm)+5,fun x => ?_⟩
  obtain ⟨r⟩ := hu x
  have out := outputs_length_le a.tm r
  obtain ⟨combined⟩ := run a b _ _ _ _ _ ⟨r⟩ (hv x)
  refine ⟨{ steps := combined.steps, evals_in_steps := combined.evals_in_steps, steps_le_m := combined.steps_le_m.trans ?_ }⟩
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_C,Polynomial.eval_X,Polynomial.eval_ofNat]
  change (leftOut x).length ≤ (input x).length + u.eval (input x).length * controlSize a.tm at out
  rw [Nat.mul_assoc 2]
  omega

end ProtogaLattice.Protocols.IVC.ByteAppend
