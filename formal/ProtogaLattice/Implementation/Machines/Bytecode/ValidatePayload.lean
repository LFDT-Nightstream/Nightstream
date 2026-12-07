import ProtogaLattice.Implementation.Machines.Bytecode.KeepHeader

/-!
# Returning the original payload when the byte validator accepts
-/

namespace ProtogaLattice.Protocols.IVC.ValidatePayload

open Turing ByteSubroutine BytePipeline

variable {K L V : Type}

inductive Stage | copy (second : Bool) | payload | restore | select | emit (ok : Bool) deriving DecidableEq

instance : Fintype Stage := ⟨{.copy false,.copy true,.payload,.restore,.select,.emit false,.emit true}, by
  intro l; cases l with
  | copy b | emit b => cases b <;> decide
  | payload | restore | select => decide⟩

abbrev Stack (K : Type) := K ⊕ Bool
abbrev Label (L : Type) := L ⊕ Stage
abbrev Reg (V : Type) := V ⊕ Option UInt8

def call (p : Program K L V) : Call K L V (Stack K) (Label L) (Reg V) where
  stack := Sum.inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro x y; cases x <;> simp
  label := Sum.inl
  resume := .inr .select
  state := Sum.inl
  localState := Sum.elim id (fun _ => p.init)
  local_state := fun _ => rfl

def next (l : Stage) : Code (Stack K) (Label L) (Reg V) :=
  .load (fun _ => .inr none) (.goto fun _ => .inr l)

def byte : Reg V → Option UInt8 := Sum.elim (fun _ => none) id

def program (p : Program K L V) : Program (Stack K) (Label L) (Reg V) where
  io := .inl p.io
  main := .inr (.copy false)
  init := .inr none
  code
    | .inl l => (call p).code (p.code l)
    | .inr (.copy b) => .pop (.inl p.io) (fun _ c => .inr c)
      (.push (.inr false) (fun v => (byte v).getD 0)
      (.branch (fun v => byte v == some 44) (next (if b then .payload else .copy true)) (next (.copy b))))
    | .inr .payload => .pop (.inl p.io) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inr false) (fun v => (byte v).getD 0)
      (.push (.inr true) (fun v => (byte v).getD 0) (next .payload))) (next .restore)
    | .inr .restore => .pop (.inr false) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (.push (.inl p.io) (fun v => (byte v).getD 0) (next .restore))
      (.load (fun _ => .inl p.init) (.goto fun _ => .inl p.main))
    | .inr .select => .pop (.inl p.io) (fun _ c => .inr c) (.branch (fun v => byte v == some 1)
      (next (.emit true)) (next (.emit false)))
    | .inr (.emit ok) => .pop (.inr true) (fun _ c => .inr c) <| .branch (fun v => (byte v).isSome)
      (if ok then .push (.inl p.io) (fun v => (byte v).getD 0) (next (.emit true)) else next (.emit false))
      (.push (.inl p.io) (fun _ => if ok then (1 : UInt8) else (0 : UInt8)) (.load (fun _ => .inr none) .halt))

variable [DecidableEq K] [Fintype K] [Fintype L] [Fintype V] (p : Program K L V)

def mem (xs tmp saved : List UInt8) : Stack K → List UInt8
  | .inl k => if k = p.io then xs else []
  | .inr false => tmp
  | .inr true => saved

def cfg (l : Stage) (xs tmp saved : List UInt8) (v : Reg V := .inr none) : (program p).tm.Cfg :=
  ⟨some (.inr l),v,mem p xs tmp saved⟩

abbrev Steps (n : ℕ) (a b : (program p).tm.Cfg) :=
  (flip bind (program p).tm.step)^[n] (some a) = some b

theorem cons {n : ℕ} {a b c : (program p).tm.Cfg} (h : (program p).tm.step a = some b)
    (run : Steps p n b c) : Steps p (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  exact Eq.trans (congrArg ((flip bind (program p).tm.step)^[n]) h) run

theorem trans {n m : ℕ} {a b c : (program p).tm.Cfg} (h : Steps p n a b) (g : Steps p m b c) :
    Steps p (m+n) a c := by
  unfold Steps at *
  rw [Function.iterate_add_apply,h,g]

macro "header_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,next, *]
   <;> congr 2
   <;> funext k
   <;> cases k with
   | inl k => by_cases h : k = p.io <;> simp [Function.update,mem,h]
   | inr b => cases b <;> rfl))

theorem skip_field (b : Bool) (field tail tmp : List UInt8) (safe : 44 ∉ field) :
    Steps p (field.length+1) (cfg p (.copy b) (field ++ 44::tail) tmp [])
      (cfg p (if b then .payload else .copy true) tail (44::field.reverse ++ tmp) []) := by
  induction field generalizing tmp with
  | nil =>
    apply cons p (run := (rfl : Steps p 0 _ _))
    header_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe' : 44 ∉ xs := by aesop
    have rest := ih (x::tmp) safe'
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    apply cons p (run := rest)
    header_step

theorem save_payload (payload tmp saved : List UInt8) :
    Steps p (payload.length+1) (cfg p .payload payload tmp saved)
      (cfg p .restore [] (payload.reverse ++ tmp) (payload.reverse ++ saved)) := by
  induction payload generalizing tmp saved with
  | nil =>
    apply cons p (run := (rfl : Steps p 0 _ _))
    header_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p (run := ih (x::tmp) (x::saved))
    header_step

def savedMem (saved : List UInt8) : Stack K → List UInt8
  | .inr true => saved
  | _ => []

theorem enter (xs saved : List UInt8) :
    (program p).tm.step (cfg p .restore xs [] saved) =
      some ((call p).config (savedMem saved) (initList p.tm xs)) := by
  simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,Call.config,call]
  congr 2
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,initList,Function.update,mem,h]
  | inr b => cases b <;> rfl

theorem restore_words (tmp xs saved : List UInt8) :
    Steps p (tmp.length+1) (cfg p .restore xs tmp saved)
      ((call p).config (savedMem saved) (initList p.tm (tmp.reverse ++ xs))) := by
  induction tmp generalizing xs with
  | nil =>
    apply cons p (run := (rfl : Steps p 0 _ _))
    exact enter p xs saved
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons p (run := ih (x::xs))
    header_step

theorem exit (out saved : List UInt8) :
    (call p).config (savedMem saved) (haltList p.tm out) = cfg p .select out [] saved (.inl p.init) := by
  unfold Call.config cfg haltList
  congr 1
  funext k
  cases k with
  | inl k => by_cases h : k=p.io <;> simp [Call.memory,call,mem,Program.tm,h]; rfl
  | inr b => cases b <;> rfl

def answer (ok : Bool) (payload : List UInt8) : List UInt8 :=
  if ok then 1 :: payload else [0]

theorem emit_bytes (ok : Bool) (saved out : List UInt8) :
    Steps p (saved.length+1) (cfg p (.emit ok) out [] saved)
      (haltList (program p).tm ((if ok then (1 : UInt8) else (0 : UInt8)) :: ((if ok then saved.reverse else []) ++ out))) := by
  induction saved generalizing out with
  | nil =>
    apply cons p (run := (rfl : Steps p 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,mem,byte,haltList]
    congr 2
    funext k
    cases k with
    | inl k => by_cases h : k=p.io <;> simp [Function.update,mem,h]; rfl
    | inr b => cases b <;> rfl
  | cons x tmp ih =>
    cases ok with
    | false =>
      apply cons p (run := ih out)
      header_step
    | true =>
      simp only [ite_true,List.reverse_cons,List.append_assoc,List.singleton_append]
      apply cons p (run := ih (x::out))
      header_step

theorem branch_answer (ok : Bool) (saved : List UInt8) :
    (program p).tm.step (cfg p .select [if ok then (1 : UInt8) else (0 : UInt8)] [] saved (.inl p.init)) =
      some (cfg p (.emit ok) [] [] saved) := by
  cases ok <;> header_step

/-- Run the validator on the entire input. A one-byte acceptance returns the original
payload after its two header fields. A one-byte rejection erases the saved payload. -/
theorem validate_time (a b payload : List UInt8) (ha : 44 ∉ a) (hb : 44 ∉ b) (ok : Bool) (n : ℕ)
    (run : Nonempty (TM2OutputsInTime p.tm (KeepHeader.header a b ++ payload) (some [if ok then (1 : UInt8) else (0 : UInt8)]) n)) :
    Nonempty (TM2OutputsInTime (program p).tm (KeepHeader.header a b ++ payload) (some (answer ok payload))
      (n + 3 * (KeepHeader.header a b ++ payload).length + 4)) := by
  obtain ⟨r⟩ := run
  let head := KeepHeader.header a b
  let input := head ++ payload
  have first := skip_field p false a (b ++ 44::payload) [] ha
  have second := skip_field p true b payload (44::a.reverse) hb
  simp only [Bool.false_eq_true,ite_false,ite_true,List.append_nil] at first second
  have prefixRun := trans p first second
  have saved : head.reverse = 44 :: b.reverse ++ 44 :: a.reverse := by
    simp [head,KeepHeader.header,List.reverse_append,List.append_assoc]
  have inputEq : input = a ++ 44 :: (b ++ 44::payload) := by
    simp [head,input,KeepHeader.header,List.append_assoc]
  rw [← saved, ← inputEq] at prefixRun
  have payloadRun := save_payload p payload head.reverse []
  have reverseInput : input.reverse = payload.reverse ++ head.reverse := List.reverse_append
  rw [← reverseInput,List.append_nil] at payloadRun
  have enterRun := restore_words p input.reverse [] payload.reverse
  simp only [List.reverse_reverse,List.append_nil] at enterRun
  have base := (call p).run (savedMem payload.reverse) p.code (program p).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [exit] at base
  have leave := branch_answer p ok payload.reverse
  have finish := emit_bytes p ok payload.reverse []
  have answerEq : ((if ok then (1 : UInt8) else (0 : UInt8)) :: ((if ok then payload.reverse.reverse else []) ++ [])) = answer ok payload := by
    cases ok <;> simp [answer]
  erw [answerEq] at finish
  have all := trans p (trans p (trans p (trans p prefixRun payloadRun) enterRun) base) (cons p leave finish)
  have eq : initList (program p).tm input = cfg p (.copy false) input [] [] := by
    unfold initList cfg
    congr 1
    funext k
    cases k with
    | inl k => by_cases h : k=p.io <;> simp [mem,Program.tm,program,h]; rfl
    | inr b => cases b <;> rfl
  refine ⟨{ steps := (payload.reverse.length+1+1) +
                (r.steps + (input.reverse.length + 1 + (payload.length + 1 + (b.length + 1 + (a.length + 1)))))
            evals_in_steps := ?_
            steps_le_m := ?_ }⟩
  · erw [eq]
    exact all
  · simp only [List.length_reverse,input,head,KeepHeader.header,List.length_append,List.length_cons,List.length_nil]
    have := r.steps_le_m
    omega

end ProtogaLattice.Protocols.IVC.ValidatePayload
