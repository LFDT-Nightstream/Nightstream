import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-! # Time bounds for finite transducers that emit byte lists -/

namespace ProtogaLattice.Protocols.IVC.ByteTransducer

open Turing BytePipeline ByteSubroutine BlockMap

variable {S : Type} [Fintype S]

abbrev Label (S : Type) := S ⊕ ((S × UInt8) ⊕ Unit)
def read (s : S) : Label S := .inl s
def write (s : S) (b : UInt8) : Label S := .inr (.inl (s,b))
def emit : Label S := .inr (.inr ())

abbrev Action (S : Type) := S → UInt8 → Option S × List UInt8

def push (xs : List UInt8) (tail : Code Bool (Label S) (Option UInt8)) : Code Bool (Label S) (Option UInt8) :=
  match xs with
  | [] => tail
  | b :: bs => .push true (fun _ => b) (push bs tail)

def next (s : Option S) : Label S := s.elim emit read

def program (act : Action S) (initial : S) : Program Bool (Label S) (Option UInt8) where
  io := false
  main := read initial
  init := none
  code
    | .inl s => .pop false (fun _ b => b) (.goto fun b => write s (b.getD 0))
    | .inr (.inl (s,b)) => push (act s b).2 (.load (fun _ => none) (.goto fun _ => next (act s b).1))
    | .inr (.inr _) => .pop true (fun _ b => b) (.branch Option.isSome
        (.push false (·.getD 0) (.load (fun _ => none) (.goto fun _ => emit)))
        (.load (fun _ => none) .halt))

variable (act : Action S) (initial : S)

def cfg (l : Label S) (v : Option UInt8) (io out : List UInt8) : (program act initial).tm.Cfg :=
  ⟨some l,v,fun k => bif k then out else io⟩

def mem (io out : List UInt8) (k : Bool) := bif k then out else io

omit [Fintype S] in
theorem push_aux (xs : List UInt8) (tail : Code Bool (Label S) (Option UInt8)) (v : Option UInt8) (io out : List UInt8) :
    TM2.stepAux (push xs tail) v (mem io out) = TM2.stepAux tail v (mem io (xs.reverse ++ out)) := by
  induction xs generalizing out with
  | nil => rfl
  | cons b bs ih =>
    have update : Function.update (mem io out) true (b :: mem io out true) = mem io (b::out) := by
      funext k; cases k <;> rfl
    simp only [push,TM2.stepAux,update,ih,List.reverse_cons,List.append_assoc,List.singleton_append]

theorem pair_step (s : S) (b : UInt8) (tail out : List UInt8) :
    Runs (program act initial).tm (cfg act initial (read s) none (b::tail) out)
      (cfg act initial (next (act s b).1) none tail ((act s b).2.reverse ++ out)) 2 := by
  have a : (program act initial).tm.step (cfg act initial (read s) none (b::tail) out) =
      some (cfg act initial (write s b) (some b) tail out) := by
    apply congrArg some
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  have c : (program act initial).tm.step (cfg act initial (write s b) (some b) tail out) =
      some (cfg act initial (next (act s b).1) none tail ((act s b).2.reverse ++ out)) := by
    change some (TM2.stepAux (push _ _) _ (mem tail out)) = _
    rw [push_aux]; rfl
  exact runs_join (runs_step a) (runs_step c)

inductive Stream (act : Action S) : S → List UInt8 → Option S → List UInt8 → Prop
  | empty (s : S) : Stream act s [] (some s) []
  | stop (s : S) (b : UInt8) (out : List UInt8) (h : act s b = (none,out)) : Stream act s [b] none out
  | cons (s s' : S) (b : UInt8) (head bs out : List UInt8) (last : Option S)
      (h : act s b = (some s',head)) (more : Stream act s' bs last out) :
      Stream act s (b::bs) last (head ++ out)

theorem feed {s : S} {xs ys : List UInt8} {last : Option S} (h : Stream act s xs last ys)
    (tail out : List UInt8) :
    Runs (program act initial).tm (cfg act initial (read s) none (xs ++ tail) out)
      (cfg act initial (next last) none tail (ys.reverse ++ out)) (2*xs.length) := by
  induction h generalizing out with
  | empty s => rfl
  | stop s b ys eq => simpa only [eq,List.singleton_append,List.length_singleton,Nat.mul_one] using pair_step act initial s b tail out
  | cons s s' b head bs ys last eq more ih =>
    have a := pair_step act initial s b (bs ++ tail) out
    simp only [eq] at a
    have joined := runs_join a (ih (head.reverse ++ out))
    simpa only [List.cons_append,List.length_cons,Nat.mul_add,Nat.mul_one,Nat.add_comm 2,
      List.reverse_append,List.append_assoc] using joined

omit [Fintype S] in
theorem join {s mid : S} {last : Option S} {xs a ys b : List UInt8}
    (first : Stream act s xs (some mid) a) (rest : Stream act mid ys last b) :
    Stream act s (xs ++ ys) last (a ++ b) := by
  generalize h : some mid = r at first
  induction first generalizing mid with
  | empty v => cases h; exact rest
  | stop => cases h
  | cons v v' c head cs out r action more ih =>
    simpa only [List.cons_append,List.append_assoc] using
      Stream.cons v v' c head (cs++ys) (out++b) last action (ih rest h)

theorem flush (out tail : List UInt8) :
    Runs (program act initial).tm (cfg act initial emit none tail out)
      (haltList (program act initial).tm (out.reverse ++ tail)) (out.length+1) := by
  induction out generalizing tail with
  | nil =>
    apply runs_step
    apply congrArg some
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  | cons b bs ih =>
    have step : (program act initial).tm.step (cfg act initial emit none tail (b::bs)) =
        some (cfg act initial emit none (b::tail) bs) := by
      apply congrArg some
      apply congrArg (TM2.Cfg.mk _ _)
      funext k; cases k <;> rfl
    simpa [List.append_assoc,Nat.one_add] using runs_join (runs_step step) (ih (b::tail))

theorem time (xs ys tail : List UInt8) (stream : Stream act initial xs none ys) :
    Nonempty (TM2OutputsInTime (program act initial).tm (xs ++ tail) (some (ys ++ tail))
      (2*xs.length+ys.length+1)) := by
  have read := feed act initial stream tail []
  simp only [List.append_nil] at read
  have endRun := flush act initial ys.reverse tail
  simp only [List.reverse_reverse,List.length_reverse] at endRun
  have start : initList (program act initial).tm (xs ++ tail) = cfg act initial (ByteTransducer.read initial) none (xs ++ tail) [] := by
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  refine ⟨{steps := 2*xs.length+(ys.length+1),steps_le_m := by omega,evals_in_steps := ?_}⟩
  rw [start]
  exact runs_join read endRun

end ProtogaLattice.Protocols.IVC.ByteTransducer
