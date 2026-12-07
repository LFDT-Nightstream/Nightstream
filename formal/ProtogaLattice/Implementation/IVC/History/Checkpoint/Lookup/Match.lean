import ProtogaLattice.Implementation.IVC.History.Checkpoint.Lookup.RawRoute
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap
import ProtogaLattice.Implementation.Machines.Bytecode.ByteChoice

/-! # Fixed-checkpoint transcript comparison and reply selection -/

namespace ProtogaLattice.Exec.IVC.HistoryRouteMatch
open Turing Protocols.IVC BytePipeline ByteSubroutine BlockMap

abbrev Label := Unit ⊕ (Bool ⊕ Bool)
def collect : Label := .inl ()
def compare (good : Bool) : Label := .inr (.inl good)
def finish (good : Bool) : Label := .inr (.inr good)
def flag (yes : Bool) : UInt8 := if yes then 1 else 0

def program : Program Bool Label (Option UInt8) where
  io := false
  main := collect
  init := none
  code
    | .inl _ => .pop false (fun _ b => b) <| .branch (· == some 1)
        (.pop false (fun _ b => b) (.push true (fun b => b.getD 0) (.load (fun _ => none) (.goto fun _ => collect))))
        (.load (fun _ => none) (.goto fun _ => compare true))
    | .inr (.inl good) => .pop false (fun _ b => b) <| .branch (· == some 1)
        (.pop false (fun _ b => b) (.pop true (fun b expected => some (flag (good && b == expected)))
          (.branch (· == some 1) (.load (fun _ => none) (.goto fun _ => compare true))
            (.load (fun _ => none) (.goto fun _ => compare false)))))
        (.load (fun _ => none) (.goto fun _ => finish good))
    | .inr (.inr good) => .pop true (fun _ b => b) <| .branch Option.isSome
        (.load (fun _ => none) (.goto fun _ => finish false))
        (.push false (fun _ => flag good) (.load (fun _ => none) .halt))

def record : List UInt8 → List UInt8
  | [] => [0]
  | b :: bs => 1 :: b :: record bs

def cfg (l : Label) (xs stack : List UInt8) : program.tm.Cfg :=
  ⟨some l,none,fun k => bif k then stack else xs⟩

macro "match_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,program,cfg,collect,compare,finish,record,flag,
    Function.update,haltList,beq_eq_false_iff_ne, *]
   try (congr 2; funext b; cases b <;> rfl)))

theorem stored (xs stack tail : List UInt8) :
    Runs program.tm (cfg collect (record xs ++ tail) stack)
      (cfg (compare true) tail (xs.reverse ++ stack)) (xs.length+1) := by
  induction xs generalizing stack with
  | nil => apply runs_step; match_step
  | cons b xs ih =>
    have step : program.tm.step (cfg collect (record (b::xs) ++ tail) stack) =
        some (cfg collect (record xs ++ tail) (b::stack)) := by match_step
    simpa only [List.length_cons,List.reverse_cons,List.append_assoc,List.singleton_append,Nat.one_add] using
      runs_join (runs_step step) (ih (b::stack))

theorem cleared (good : Bool) (tail stack : List UInt8) :
    Runs program.tm (cfg (finish good) tail stack)
      (haltList program.tm (flag (good && stack.isEmpty)::tail)) (stack.length+1) := by
  induction stack generalizing good with
  | nil => apply runs_step; match_step
  | cons b bs ih =>
    have step : program.tm.step (cfg (finish good) tail (b::bs)) = some (cfg (finish false) tail bs) := by match_step
    simpa only [List.length_cons,Nat.one_add,Bool.false_and,List.isEmpty_cons,Bool.and_false] using
      runs_join (runs_step step) (ih false)

theorem compared (good : Bool) (stack xs tail : List UInt8) :
    Runs program.tm (cfg (compare good) (record xs ++ tail) stack)
      (cfg (finish (good && (xs == stack.take xs.length))) tail (stack.drop xs.length)) (xs.length+1) := by
  induction xs generalizing stack good with
  | nil => apply runs_step; match_step
  | cons b xs ih =>
    have step : program.tm.step (cfg (compare good) (record (b::xs) ++ tail) stack) =
        some (cfg (compare (good && some b == stack.head?)) (record xs ++ tail) stack.tail) := by
      cases stack with
      | nil => cases good <;> match_step
      | cons c cs =>
        by_cases eq : b = c
        · subst c; cases good <;> match_step
        · have no : (b == c) = false := beq_eq_false_iff_ne.mpr eq
          cases good <;> match_step
    have h := runs_join (runs_step step) (ih (good && some b == stack.head?) stack.tail)
    cases stack with
    | nil => simpa [Nat.one_add] using h
    | cons c cs => simpa [Nat.one_add,Bool.and_assoc] using h

theorem equal_flag (xs ys : List UInt8) :
    ((ys == xs.take ys.length) && (xs.drop ys.length).isEmpty) = (xs == ys) := by
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true,beq_iff_eq,List.isEmpty_iff]
  constructor
  · rintro ⟨h,empty⟩
    have both := List.take_append_drop ys.length xs
    simpa only [← h,empty,List.append_nil] using both.symm
  · rintro rfl
    simp

theorem time (xs ys tail : List UInt8) : Nonempty (TM2OutputsInTime program.tm
    (record xs.reverse ++ record ys ++ tail) (some (flag (xs == ys)::tail)) (2*xs.length+ys.length+3)) := by
  have push := stored xs.reverse [] (record ys ++ tail)
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at push
  have scan := compared true xs ys tail
  simp only [Bool.true_and] at scan
  have done := cleared (ys == xs.take ys.length) tail (xs.drop ys.length)
  rw [equal_flag] at done
  have execute := runs_join push (runs_join scan done)
  have beginEq : initList program.tm (record xs.reverse ++ record ys ++ tail) =
      cfg collect (record xs.reverse ++ (record ys ++ tail)) [] := by
    rw [List.append_assoc]
    apply congrArg (TM2.Cfg.mk _ _)
    funext k; cases k <;> rfl
  refine ⟨{steps := xs.length+1+(ys.length+1+((xs.drop ys.length).length+1)),steps_le_m := ?_,evals_in_steps := ?_}⟩
  · rw [beginEq]
    exact execute
  · rw [List.length_drop]; omega

theorem record_split {xs ys left right : List UInt8} (h : record xs ++ left = record ys ++ right) :
    xs = ys ∧ left = right := by
  induction xs generalizing ys with
  | nil => cases ys with
    | nil => simpa [record] using h
    | cons => simp [record] at h
  | cons b xs ih =>
    cases ys with
    | nil => simp [record] at h
    | cons c ys =>
      simp only [record,List.cons_append,List.cons.injEq,true_and] at h
      obtain ⟨rfl,rest⟩ := h
      obtain ⟨rfl,rfl⟩ := ih rest
      exact ⟨rfl,rfl⟩

def key : Transcript → List UInt8
  | [] => []
  | op :: more => op.kind.code :: (record op.label ++ record op.payload ++ key more)

theorem key_injective : Function.Injective key := by
  intro x
  induction x with
  | nil => intro y; cases y <;> simp [key]
  | cons op x ih =>
    intro y eq
    cases y with
    | nil => simp [key] at eq
    | cons p y =>
      simp only [key,List.cons.injEq,List.append_assoc] at eq
      obtain ⟨kind,more⟩ := eq
      obtain ⟨label,more⟩ := record_split more
      obtain ⟨payload,rest⟩ := record_split more
      have same : op = p := by
        cases op with | mk k l v =>
          cases p with | mk j m w =>
            cases k <;> cases j <;> simp_all [OpKind.code]
      simp [same,ih rest]

theorem compare_key (query candidate : Transcript) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime program.tm (record (key query).reverse ++ record (key candidate) ++ tail)
      (some (flag (decide (query = candidate)) :: tail)) (2*(key query).length+(key candidate).length+3)) := by
  have eq : (key query == key candidate) = decide (query = candidate) := by
    apply Bool.eq_iff_iff.mpr
    simp only [beq_iff_eq,decide_eq_true_eq,key_injective.eq_iff]
  rw [← eq]
  exact time _ _ _

open LaneCost HistoryRawPayload HistoryRawRoute AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile

set_option maxRecDepth 16000 in
def discard : Program (ByteProgram.StackId 1121) Unit UInt8 := ⟨ByteProgram.io,(),0,(ByteProgram.machine ([] : List (ByteProgram.Expr 1121))).m⟩
def dispatch := ByteChoice.program discard HistoryRawRow.program

set_option maxRecDepth 16000 in
theorem discard_time (xs : List UInt8) (len : xs.length = 1121) :
    Nonempty (TM2OutputsInTime discard.tm xs (some []) 1) := by
  let r := ByteProgram.registers xs len
  have h := ByteProgram.steps ([] : List (ByteProgram.Expr 1121)) r []
  rw [ByteProgram.registers_bytes,List.append_nil] at h
  exact ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := h}⟩

structure Request where
  query : Transcript
  candidate : Transcript
  index : Fin 33
  payload : HistoryRawPayload.Input

def tape (p : Request) :=
  HistoryRawRow.indexByte p.index :: (HistoryRawPath.rows p.payload.1 p.payload.2).flatten

def outcome (p : Request) :=
  if p.query = p.candidate then (HistoryRawPath.rows p.payload.1 p.payload.2).getD p.index.val [] else []

theorem dispatch_time (p : Request) : Nonempty (TM2OutputsInTime dispatch.tm
    (flag (decide (p.query = p.candidate)) :: tape p) (some (outcome p)) 3) := by
  have len : (HistoryRawPath.rows p.payload.1 p.payload.2).flatten.length = 1120 := by
    rw [flatten,Circuit.length_bytesOfElems,count]
  by_cases h : p.query = p.candidate
  · simp only [h,decide_true,flag,ite_true,outcome]
    have run := HistoryRawRow.run p.index _ len
    have copied := run.trans (congrArg (fun bs : List UInt8 => some (haltList HistoryRawRow.program.tm bs)) (row_window p.payload p.index))
    apply ByteChoice.choose_right discard HistoryRawRow.program _ _ 1
    exact ⟨{steps := 1,steps_le_m := le_rfl,evals_in_steps := copied}⟩
  · simp only [outcome,h,decide_false,flag,Bool.false_eq_true,ite_false]
    exact ByteChoice.choose_left discard HistoryRawRow.program _ _ 1 (discard_time _ (by simp [tape,len]))

def input (p : Request) := record (key p.query).reverse ++ record (key p.candidate) ++ tape p

noncomputable def control := controlSize program.tm + controlSize dispatch.tm + 6

set_option maxRecDepth 16000 in
theorem read : ByteTime.Timed (controlSize program.tm + controlSize dispatch.tm + 6) (fun p => 2*(key p.query).length+(key p.candidate).length+8) input outcome := by
  let middle (p : Request) := flag (decide (p.query = p.candidate)) :: tape p
  have compareTime : ByteTime.Timed (controlSize program.tm) (fun p => 2*(key p.query).length+(key p.candidate).length+3)
      input middle := ⟨⟨program⟩,le_rfl,fun p => compare_key p.query p.candidate _⟩
  have dispatchTime : ByteTime.Timed (controlSize dispatch.tm) (fun _ => 3) middle outcome :=
    ⟨⟨dispatch⟩,le_rfl,dispatch_time⟩
  exact compareTime.thenRun dispatchTime

theorem routed (a : Application) (seed : List UInt8) (f : File a seed) (p : Request)
    (index : p.index.val = ((HistoryChallengeSchedule.offsets 25).map (base a seed f + ·)).idxOf p.query.length)
    (candidate : (addresses a seed f)[p.index.val]? = some p.candidate) :
    outcome p = (lookup a seed f p.payload p.query).getD [] := by
  unfold outcome lookup route locate
  rw [← index]
  dsimp only
  rw [candidate]
  by_cases eq : p.query = p.candidate
  · simp [eq]
  · simp [eq,Ne.symm eq]

end ProtogaLattice.Exec.IVC.HistoryRouteMatch
