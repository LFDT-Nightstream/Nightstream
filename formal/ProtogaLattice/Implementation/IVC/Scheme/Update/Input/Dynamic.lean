import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Prior
import ProtogaLattice.Proofs.Cost.Update.Suffix
import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout

/-!
# Removing the counted span list from an update request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput

open Turing Protocols.IVC BytePipeline ByteSubroutine CompilerModel.CompilerCCS
open CompilerModel (Update bits fieldWords)
open BlockMap (Runs runs_step runs_join)
open CellReader (Byte digits)
open MatrixReader (word)

namespace Spans

theorem count_digits (ds : List Byte) (safe : 44 ∉ ds) (a : ℕ) (tail : List Byte) :
    let n := ds.foldl RecordCount.advance a
    ∃ m ≤ 3*(n-a)+4*ds.length+n+2, RecordCount.Steps m (RecordCount.cfg (false,false) (ds++44::tail) a 0)
      (haltList RecordCount.machine (List.replicate n 0 ++ 1::tail)) := by
  induction ds generalizing a with
  | nil => simpa only [List.foldl_nil,Nat.sub_self,Nat.mul_zero,List.length_nil,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
      using RecordCount.run_digits [] safe a tail
  | cons b bs ih =>
    obtain ⟨k,first,enter⟩ := RecordCount.count_digit b (fun e => safe (by simp [e])) (bs++44::tail) a
    obtain ⟨m,last,done⟩ := ih (fun h => safe (.tail b h)) (RecordCount.advance a b)
    refine ⟨k+m,?_,RecordCount.steps_add enter done⟩
    have grow : 2*a ≤ RecordCount.advance a b := Nat.le_add_right ..
    have cap := RecordCount.value_le bs (RecordCount.advance a b)
    simp only [List.foldl_cons,List.length_cons] at *
    omega

def unary (n : ℕ) (xs : List Byte) := List.replicate n (0 : Byte) ++ 1 :: xs

theorem counted (n : ℕ) (tail : List Byte) : Nonempty (TM2OutputsInTime KeyInputLayout.count.tm
    (word n ++ tail) (some (unary n tail)) (4*n+4*(digits n).length+2)) := by
  obtain ⟨m,bound,run⟩ := count_digits (digits n) (CellReader.comma_not_mem n) 0 tail
  have value : (digits n).foldl RecordCount.advance 0 = n := binaryValue_digits n
  rw [value] at run bound
  have input : initList RecordCount.machine (word n++tail) = RecordCount.cfg (false,false) (digits n++44::tail) 0 0 := by
    unfold initList RecordCount.cfg; congr 1; funext k
    cases k with
    | none => change word n++tail=digits n++44::tail; simp [word,List.append_assoc]
    | some b => cases b <;> rfl
  refine ⟨{steps:=m,steps_le_m:=by omega,evals_in_steps:=?_}⟩
  change RecordCount.Steps m (initList RecordCount.machine _) _
  rw [input]; exact run

def slice : Program Bool Bool (Option Byte) where
  io := false
  main := false
  init := none
  code
    | false => .pop false (fun _ b => b) <| .branch (· == some 0)
        (.push true (fun _ => 0) (.load (fun _ => none) (.goto fun _ => false)))
        (.load (fun _ => none) (.goto fun _ => true))
    | true => .pop true (fun _ b => b) <| .branch Option.isSome
        (.pop false (fun _ _ => none) (.pop false (fun _ _ => none) (.goto fun _ => true))) .halt

def cfg (l : Bool) (xs : List Byte) (n : ℕ) : slice.tm.Cfg :=
  ⟨some l,none,fun b => bif b then List.replicate n (0 : Byte) else xs⟩

macro "span_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Program.tm,slice,cfg,Function.update,haltList,List.replicate_succ, *]
   try (congr 2; funext b; cases b <;> rfl)))

theorem collect (n c : ℕ) (xs : List Byte) : Runs slice.tm (cfg false (unary n xs) c) (cfg true xs (n+c)) (n+1) := by
  induction n generalizing c with
  | zero => apply runs_step; simp only [unary,List.replicate_zero,List.nil_append]; span_step
  | succ n ih =>
    have step : slice.tm.step (cfg false (unary (n+1) xs) c) = some (cfg false (unary n xs) (c+1)) := by
      simp only [unary,List.replicate_succ,List.cons_append]; span_step
    simpa only [Nat.one_add,Nat.add_assoc,Nat.add_comm 1] using runs_join (runs_step step) (ih (c+1))

theorem skip (ss : List Span) (tail : List Byte) :
    Runs slice.tm (cfg true (bits (ss.map Span.word)++tail) ss.length) (haltList slice.tm tail) (ss.length+1) := by
  induction ss with
  | nil => apply runs_step; change slice.tm.step (cfg true tail 0) = _; span_step
  | cons s ss ih =>
    have step : slice.tm.step (cfg true (bits ((s::ss).map Span.word)++tail) (s::ss).length) =
        some (cfg true (bits (ss.map Span.word)++tail) ss.length) := by
      cases s <;> change slice.tm.step (cfg true (_ :: 44 :: (bits (ss.map Span.word)++tail)) (ss.length+1)) = _ <;> span_step
    simpa only [List.length_cons,Nat.one_add] using runs_join (runs_step step) ih

def tape (ss : List Span) (tail : List Byte) := word ss.length ++ (bits (ss.map Span.word) ++ tail)

def program := thenRun KeyInputLayout.count slice

theorem width (ss : List Span) : (bits (ss.map Span.word)).length=2*ss.length := by
  induction ss with
  | nil => rfl
  | cons x xs ih =>
    rw [List.map_cons,ShapeMatrix.bits_cons,List.length_append,ih,List.length_cons]
    cases x <;> change 2+2*xs.length=2*(xs.length+1) <;> omega

theorem time (ss : List Span) (tail : List Byte) :
    Nonempty (TM2OutputsInTime program.tm (tape ss tail) (some tail) (6*(tape ss tail).length+6)) := by
  let n := ss.length
  let data := bits (ss.map Span.word)
  let tail' := data++tail
  have read := counted n tail'
  have gathered := collect n 0 tail'
  rw [Nat.add_zero] at gathered
  have joined := runs_join gathered (skip ss tail)
  have init : initList slice.tm (unary n tail') = cfg false (unary n tail') 0 := by
    apply congrArg (TM2.Cfg.mk _ _); funext b; cases b <;> rfl
  have go : Nonempty (TM2OutputsInTime slice.tm (unary n tail') (some tail) (2*n+2)) :=
    ⟨{steps:=_,evals_in_steps:=init ▸ joined,steps_le_m:=by omega}⟩
  obtain ⟨r⟩ := thenRun_time KeyInputLayout.count slice (tape ss tail) (unary n tail') tail _ _ read go
  have input : (tape ss tail).length = (digits n).length+1+2*n+tail.length := by
    simp only [tape,List.length_append,MatrixReader.word_length,width,n]; omega
  exact ⟨{r with steps_le_m:=r.steps_le_m.trans (by rw [input]; omega)}⟩

end Spans

def dynamic (u : Update) := bits ([u.2.i] ++ fieldWords u.2.z0 ++ fieldWords u.2.zi ++ fieldWords u.2.advice) ++ prior u

theorem span_tape (u : Update) : Spans.tape u.1.spans (dynamic u) = UpdateCount.suffix u := by
  simp only [Spans.tape,dynamic,prior,UpdateCount.suffix,List.cons_append,List.nil_append,ShapeMatrix.bits_cons,ShapeMatrix.bits_append,List.append_assoc]

def dynamicProgram := thenRun UpdateCount.suffixProgram Spans.program

theorem dynamic_time (u : Update) (accepted : u.Accepted) :
    Nonempty (TM2OutputsInTime dynamicProgram.tm u.inputBytes (some (dynamic u)) (26*u.inputBytes.length+16)) := by
  have first := UpdateCount.suffix_time u accepted
  have second := Spans.time u.1.spans (dynamic u)
  rw [span_tape] at second
  obtain ⟨r⟩ := thenRun_time UpdateCount.suffixProgram Spans.program u.inputBytes (UpdateCount.suffix u) (dynamic u) _ _ first second
  have bound : (UpdateCount.suffix u).length ≤ u.inputBytes.length := by
    rw [UpdateCount.input,UpdateCount.record]
    simp only [List.length_append]; omega
  exact ⟨{r with steps_le_m:=r.steps_le_m.trans (by omega)}⟩

/-- From an accepted update, extract the index, both public states, the advice, and the entire
optional prior proof in their original order. -/
theorem dynamic_affine : ByteTime.Timed (controlSize dynamicProgram.tm)
    (fun u : {u : Update // u.Accepted} => 26*u.val.inputBytes.length+16) (fun u => u.val.inputBytes) (fun u => dynamic u.val) :=
  ⟨⟨dynamicProgram⟩,le_rfl,fun u => dynamic_time u.val u.property⟩

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput
