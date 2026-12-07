import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Mapping the prefix of a delimited byte tape and preserving the entire suffix
-/

namespace ProtogaLattice.Protocols.IVC.MapBytePrefix

open Turing ByteSubroutine BytePipeline

variable {K L V : Type}

abbrev Stack (K : Type) := K ⊕ Bool
abbrev Label (L : Type) := L ⊕ (Bool × Bool)
abbrev Reg (V : Type) := V ⊕ Option UInt8

def call (p : Program K L V) : Call K L V (Stack K) (Label L) (Reg V) where
  stack := Sum.inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro x y; cases x <;> simp
  label := Sum.inl
  resume := .inr (true,false)
  state := Sum.inl
  localState := Sum.elim id (fun _ => p.init)
  local_state := fun _ => rfl

def next (l : Bool × Bool) : Code (Stack K) (Label L) (Reg V) :=
  .load (fun _ => .inr none) (.goto fun _ => .inr l)

def byte : Reg V → Option UInt8 := Sum.elim (fun _ => none) id

def program (p : Program K L V) (separator : UInt8) : Program (Stack K) (Label L) (Reg V) where
  io := .inr false
  main := .inr (false,false)
  init := .inr none
  code
    | .inl l => (call p).code (p.code l)
    | .inr (false,false) => .pop (.inr false) (fun _ c => .inr c) <| .branch (fun v => byte v == some separator)
      (.push (.inr false) (fun _ => separator) (next (false,true)))
      (.push (.inr true) (fun v => (byte v).getD 0) (next (false,false)))
    | .inr (false,true) => .pop (.inr true) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inl p.io) (fun v => (byte v).getD 0) (next (false,true)))
      (.load (fun _ => .inl p.init) (.goto fun _ => .inl p.main))
    | .inr (true,false) => .pop (.inl p.io) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inr true) (fun v => (byte v).getD 0) (next (true,false))) (next (true,true))
    | .inr (true,true) => .pop (.inr true) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inr false) (fun v => (byte v).getD 0) (next (true,true)))
      (.load (fun _ => .inr none) .halt)

variable [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : Program K L V) (sep : UInt8)

def mem (source xs rev : List UInt8) : Stack K → List UInt8
  | .inl k => if k = p.io then source else []
  | .inr false => xs
  | .inr true => rev

def cfg (l : Bool × Bool) (source xs rev : List UInt8) (v : Reg V := .inr none) : (program p sep).tm.Cfg :=
  ⟨some (.inr l),v,mem p source xs rev⟩

abbrev Steps (n : ℕ) (a b : (program p sep).tm.Cfg) :=
  (flip bind (program p sep).tm.step)^[n] (some a) = some b

theorem cons {n : ℕ} {a b c : (program p sep).tm.Cfg} (h : (program p sep).tm.step a = some b)
    (run : Steps p sep n b c) : Steps p sep (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (program p sep).tm.step)^[n]) h) run

theorem trans {n m : ℕ} {a b c : (program p sep).tm.Cfg} (h : Steps p sep n a b) (g : Steps p sep m b c) :
    Steps p sep (m+n) a c := by
  unfold Steps at *
  rw [Function.iterate_add_apply,h,g]

macro "prefix_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,next, *]
   <;> congr 2 <;> funext k <;> cases k with
   | inl k => by_cases h : k = p.io <;> simp [Function.update,mem,h]
   | inr b => cases b <;> rfl))

theorem split (pre tail rev : List UInt8) (h : sep ∉ pre) :
    Steps p sep (pre.length+1) (cfg p sep (false,false) [] (pre ++ sep::tail) rev)
      (cfg p sep (false,true) [] (sep::tail) (pre.reverse ++ rev)) := by
  induction pre generalizing rev with
  | nil => apply cons p sep (run := (rfl : Steps p sep 0 _ _)); prefix_step
  | cons x xs ih =>
    have ne : x ≠ sep := by aesop
    have safe : sep ∉ xs := by aesop
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep (run := ih (x::rev) safe); prefix_step

def saved (tail : List UInt8) : Stack K → List UInt8
  | .inr false => tail
  | _ => []

theorem enter (src tail : List UInt8) :
    (program p sep).tm.step (cfg p sep (false,true) src tail []) =
      some ((call p).config (saved tail) (initList p.tm src)) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,Call.config,call]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,initList,Function.update,mem,h]
  | inr b => cases b <;> rfl

theorem restore (rev src tail : List UInt8) :
    Steps p sep (rev.length+1) (cfg p sep (false,true) src tail rev)
      ((call p).config (saved tail) (initList p.tm (rev.reverse ++ src))) := by
  induction rev generalizing src with
  | nil => apply cons p sep (run := (rfl : Steps p sep 0 _ _)); exact enter p sep src tail
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep (run := ih (x::src)); prefix_step

theorem exit (out tail : List UInt8) :
    (call p).config (saved tail) (haltList p.tm out) = cfg p sep (true,false) out tail [] (.inl p.init) := by
  unfold Call.config cfg haltList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,call,mem,Program.tm,h]; rfl
  | inr b => cases b <;> rfl

theorem collect (out tail rev : List UInt8) (v : Reg V) :
    Steps p sep (out.length+1) (cfg p sep (true,false) out tail rev v)
      (cfg p sep (true,true) [] tail (out.reverse ++ rev)) := by
  induction out generalizing rev v with
  | nil => apply cons p sep (run := (rfl : Steps p sep 0 _ _)); prefix_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep (run := ih (x::rev) (.inr none)); prefix_step

theorem finish (rev tail : List UInt8) :
    Steps p sep (rev.length+1) (cfg p sep (true,true) [] tail rev) (haltList (program p sep).tm (rev.reverse ++ tail)) := by
  induction rev generalizing tail with
  | nil =>
    apply cons p sep (run := (rfl : Steps p sep 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,haltList]
    congr 2
    funext k
    cases k with
    | inl k => simp [Function.update,mem]
    | inr b => cases b <;> rfl
  | cons x rev ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep (run := ih (x::tail)); prefix_step

/-- The suffix, including its separator, is preserved exactly for every input and output
prefix. Stream copying adds two transitions per byte in the two prefixes and four more. -/
theorem map_time (pre out tail : List UInt8) (safe : sep ∉ pre) (n : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm pre (some out) n)) :
    Nonempty (TM2OutputsInTime (program p sep).tm (pre ++ sep::tail) (some (out ++ sep::tail))
        (n+2*pre.length+2*out.length+4)) := by
  obtain ⟨r⟩ := run
  have first := split p sep pre tail [] safe
  have back := restore p sep pre.reverse [] (sep::tail)
  have base := (call p).run (saved (sep::tail)) p.code (program p sep).code (fun _ => rfl) r.steps r.evals_in_steps
  have thenOut := collect p sep out (sep::tail) [] (.inl p.init)
  have close := finish p sep out.reverse (sep::tail)
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at first back thenOut close
  erw [exit] at base
  have all := trans p sep (trans p sep (trans p sep (trans p sep first back) base) thenOut) close
  have init : initList (program p sep).tm (pre ++ sep::tail) = cfg p sep (false,false) [] (pre ++ sep::tail) [] := by
    unfold initList cfg
    congr 1
    funext k
    cases k with
    | inl k => simp [mem,Program.tm,program]
    | inr b => cases b <;> rfl
  refine ⟨{ steps := (out.length+1)+(out.length+1+(r.steps+(pre.length+1+(pre.length+1))))
            evals_in_steps := ?_
            steps_le_m := ?_ }⟩
  · erw [init]; exact all
  · have := r.steps_le_m; omega

end ProtogaLattice.Protocols.IVC.MapBytePrefix
