import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Preserving a delimited byte prefix through a finite machine call
-/

namespace ProtogaLattice.Protocols.IVC.KeepHeader

open Turing ByteSubroutine BytePipeline

variable {K L V : Type}

inductive Stage | copy (second : Bool) | restore | prepend deriving DecidableEq

instance : Fintype Stage := ⟨{.copy false,.copy true,.restore,.prepend}, by
  intro l; cases l with
  | copy b => cases b <;> decide
  | restore | prepend => decide⟩

abbrev Stack (K : Type) := K ⊕ Bool
abbrev Label (L : Type) := L ⊕ Stage
abbrev Reg (V : Type) := V ⊕ Option UInt8

def call (p : Program K L V) : Call K L V (Stack K) (Label L) (Reg V) where
  stack := Sum.inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro x y; cases x <;> simp
  label := Sum.inl
  resume := .inr .prepend
  state := Sum.inl
  localState := Sum.elim id (fun _ => p.init)
  local_state := fun _ => rfl

def next (l : Stage) : Code (Stack K) (Label L) (Reg V) :=
  .load (fun _ => .inr none) (.goto fun _ => .inr l)

def byte : Reg V → Option UInt8 := Sum.elim (fun _ => none) id

def keep (p : Program K L V) (sep : UInt8) (last : Bool) : Program (Stack K) (Label L) (Reg V) where
  io := .inl p.io
  main := .inr (.copy last)
  init := .inr none
  code
    | .inl l => (call p).code (p.code l)
    | .inr (.copy b) => .pop (.inl p.io) (fun _ c => .inr c)
      (.push (.inr false) (fun v => (byte v).getD 0)
      (.push (.inr true) (fun v => (byte v).getD 0)
      (.branch (fun v => byte v == some sep) (next (if b then .restore else .copy true)) (next (.copy b)))))
    | .inr .restore => .pop (.inr false) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inl p.io) (fun v => (byte v).getD 0) (next .restore))
      (.load (fun _ => .inl p.init) (.goto fun _ => .inl p.main))
    | .inr .prepend => .pop (.inr true) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inl p.io) (fun v => (byte v).getD 0) (next .prepend))
      (.load (fun _ => .inr none) .halt)

abbrev program (p : Program K L V) := keep p 44 false

variable [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : Program K L V) (sep : UInt8) (last : Bool)

def mem (xs tmp saved : List UInt8) : Stack K → List UInt8
  | .inl k => if k = p.io then xs else []
  | .inr false => tmp
  | .inr true => saved

def cfg (l : Stage) (xs tmp saved : List UInt8) (v : Reg V := .inr none) : (keep p sep last).tm.Cfg :=
  ⟨some (.inr l),v,mem p xs tmp saved⟩

abbrev Steps (n : ℕ) (a b : (keep p sep last).tm.Cfg) :=
  (flip bind (keep p sep last).tm.step)^[n] (some a) = some b

theorem cons {n : ℕ} {a b c : (keep p sep last).tm.Cfg} (h : (keep p sep last).tm.step a = some b)
    (run : Steps p sep last n b c) : Steps p sep last (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (keep p sep last).tm.step)^[n]) h) run

theorem trans {n m : ℕ} {a b c : (keep p sep last).tm.Cfg} (h : Steps p sep last n a b) (g : Steps p sep last m b c) :
    Steps p sep last (m+n) a c := by
  unfold Steps at *
  rw [Function.iterate_add_apply,h,g]

macro "header_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,keep,cfg,mem,byte,next, *]
   <;> congr 2
   <;> funext k
   <;> cases k with
   | inl k => by_cases h : k = p.io <;> simp [Function.update,mem,h]
   | inr b => cases b <;> rfl))

theorem copy_field (b : Bool) (field tail saved : List UInt8) (safe : sep ∉ field) :
    Steps p sep last (field.length+1) (cfg p sep last (.copy b) (field ++ sep::tail) saved saved)
      (cfg p sep last (if b then .restore else .copy true) tail (sep::field.reverse ++ saved) (sep::field.reverse ++ saved)) := by
  induction field generalizing saved with
  | nil =>
    apply cons p sep last (run := (rfl : Steps p sep last 0 _ _))
    header_step
  | cons x xs ih =>
    have ne : x ≠ sep := by aesop
    have safe' : sep ∉ xs := by aesop
    have rest := ih (x::saved) safe'
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    apply cons p sep last (run := rest)
    header_step

def savedMem (saved : List UInt8) : Stack K → List UInt8
  | .inr true => saved
  | _ => []

theorem enter (xs saved : List UInt8) :
    (keep p sep last).tm.step (cfg p sep last .restore xs [] saved) =
      some ((call p).config (savedMem saved) (initList p.tm xs)) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,keep,cfg,mem,byte,Call.config,call]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,initList,Function.update,mem,h]
  | inr b => cases b <;> rfl

theorem restore_words (tmp xs saved : List UInt8) :
    Steps p sep last (tmp.length+1) (cfg p sep last .restore xs tmp saved)
      ((call p).config (savedMem saved) (initList p.tm (tmp.reverse ++ xs))) := by
  induction tmp generalizing xs with
  | nil =>
    apply cons p sep last (run := (rfl : Steps p sep last 0 _ _))
    exact enter p sep last xs saved
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep last (run := ih (x::xs))
    header_step

theorem exit (out saved : List UInt8) :
    (call p).config (savedMem saved) (haltList p.tm out) = cfg p sep last .prepend out [] saved (.inl p.init) := by
  unfold Call.config cfg haltList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,call,mem,Program.tm,h]; rfl
  | inr b => cases b <;> rfl

theorem prepend_words (saved out : List UInt8) (v : Reg V) :
    Steps p sep last (saved.length+1) (cfg p sep last .prepend out [] saved v) (haltList (keep p sep last).tm (saved.reverse ++ out)) := by
  induction saved generalizing v out with
  | nil =>
    apply cons p sep last (run := (rfl : Steps p sep last 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,keep,cfg,mem,byte,haltList]
    congr 2
    funext k
    cases k with
    | inl k => by_cases h : k=p.io <;> simp [Function.update,mem,h]; rfl
    | inr b => cases b <;> rfl
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p sep last (run := ih (x::out) (.inr none))
    header_step

def header (a b : List UInt8) := a ++ 44 :: b ++ [44]

theorem keep_time (a b tail out : List UInt8) (ha : 44 ∉ a) (hb : 44 ∉ b) (n : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm (header a b ++ tail) (some out) n)) :
    Nonempty (TM2OutputsInTime (program p).tm (header a b ++ tail) (some (header a b ++ out))
      (n + 3*(header a b).length + 2)) := by
  obtain ⟨r⟩ := run
  let pre := header a b
  have first := copy_field p 44 false false a (b ++ 44::tail) [] ha
  have second := copy_field p 44 false true b tail (44::a.reverse) hb
  simp only [Bool.false_eq_true,ite_false,ite_true,List.append_nil] at first second
  have copied := trans p 44 false first second
  have saved : pre.reverse = 44 :: b.reverse ++ 44 :: a.reverse := by
    simp [pre,header,List.reverse_append,List.append_assoc]
  have head : pre ++ tail = a ++ 44 :: (b ++ 44::tail) := by
    simp [pre,header,List.append_assoc]
  rw [← saved, ← head] at copied
  have enterRun := restore_words p 44 false pre.reverse tail pre.reverse
  simp only [List.reverse_reverse] at enterRun
  have base := (call p).run (savedMem pre.reverse) p.code (program p).code (fun _ => rfl) r.steps r.evals_in_steps
  have finish := prepend_words p 44 false pre.reverse out (.inl p.init)
  simp only [List.reverse_reverse] at finish
  erw [exit] at base
  have all := trans p 44 false (trans p 44 false (trans p 44 false copied enterRun) base) finish
  have eq : initList (program p).tm (pre ++ tail) = cfg p 44 false (.copy false) (pre ++ tail) [] [] := by
    unfold initList cfg
    congr 1
    funext k
    cases k with
    | inl k => by_cases h : k=p.io <;> simp [mem,Program.tm,program,keep,h]; rfl
    | inr b => cases b <;> rfl
  refine ⟨{ steps := pre.reverse.length + 1 + (r.steps + (pre.reverse.length + 1 + (b.length + 1 + (a.length + 1)))), evals_in_steps := ?_, steps_le_m := ?_ }⟩
  · erw [eq]
    exact all
  · simp only [List.length_reverse,pre,header,List.length_append,List.length_cons,List.length_nil]
    have := r.steps_le_m
    omega

/-- Run a child on the complete input and prepend the first delimited field, including its
separator, to the result. The remaining input and every output byte are unrestricted. -/
theorem keep_delimited (pre tail out : List UInt8) (safe : sep ∉ pre) (n : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm (pre ++ sep::tail) (some out) n)) :
    Nonempty (TM2OutputsInTime (keep p sep true).tm (pre ++ sep::tail) (some (pre ++ sep::out))
      (n+3*pre.length+5)) := by
  obtain ⟨r⟩ := run
  let field := pre ++ [sep]
  have rev : field.reverse = sep :: pre.reverse := by simp [field]
  have copied := copy_field p sep true true pre tail [] safe
  simp only [ite_true, List.append_nil] at copied
  rw [← rev] at copied
  have enterRun := restore_words p sep true field.reverse tail field.reverse
  simp only [List.reverse_reverse,field,List.append_assoc,List.singleton_append] at enterRun
  have base := (call p).run (savedMem field.reverse) p.code (keep p sep true).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [exit] at base
  have finish := prepend_words p sep true field.reverse out (.inl p.init)
  simp only [List.reverse_reverse,field,List.append_assoc,List.singleton_append] at finish
  have all := trans p sep true (trans p sep true (trans p sep true copied enterRun) base) finish
  have start : initList (keep p sep true).tm (pre ++ sep::tail) = cfg p sep true (.copy true) (pre ++ sep::tail) [] [] := by
    unfold initList cfg
    congr 1; funext k
    cases k with
    | inl k => by_cases h : k=p.io <;> simp [mem,Program.tm,keep,h]; rfl
    | inr b => cases b <;> rfl
  refine ⟨{ steps := field.reverse.length + 1 + (r.steps + (field.reverse.length + 1 + (pre.length + 1)))
            steps_le_m := ?_
            evals_in_steps := ?_ }⟩
  · erw [start]
    exact all
  · simp only [field, List.length_reverse, List.length_append, List.length_singleton]
    have := r.steps_le_m
    omega

end ProtogaLattice.Protocols.IVC.KeepHeader
