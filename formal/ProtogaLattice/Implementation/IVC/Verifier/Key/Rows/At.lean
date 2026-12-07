import ProtogaLattice.Implementation.IVC.Verifier.Key.Rows.Parser
import ProtogaLattice.Proofs.Compiler.Trace.Payload

/-!
# Selecting a fixed row or the zero form from a serialized v1 setup request
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyRowParser

open Circuit CompilerModel CompilerCCS
open Protocols.IVC BytePipeline ByteSubroutine Turing
open CellReader (Byte)
open MatrixReader (word)
open BlockMap (Runs runs_step runs_join)

def rowFormAt (l : Fin 4) (i : ℕ) (s : KeyInput) : Lin Params.v1Modulus :=
  ((s.app.block.rows[i]?).map (KeyCCSAssembly.select l)).getD 0

namespace Pick

abbrev Cursor (i : ℕ) := Fin (i+1)
abbrev Label (i : ℕ) := Cursor i ⊕ Fin 3

def capture (i : ℕ) : Label i := .inr 0
def discard (i : ℕ) : Label i := .inr 1
def flush (i : ℕ) : Label i := .inr 2

def prev {i : ℕ} (j : Cursor i) : Cursor i := ⟨j.val-1, (Nat.sub_le ..).trans_lt j.isLt⟩

def jump {i : ℕ} (l : Label i) : Code Bool (Label i) (Option Byte) := .load (fun _ => none) (.goto fun _ => l)
def pop {i : ℕ} (s : Bool) : Code Bool (Label i) (Option Byte) → Code Bool (Label i) (Option Byte) :=
  .pop s (fun _ b => b)
def push {i : ℕ} (s : Bool) : Code Bool (Label i) (Option Byte) → Code Bool (Label i) (Option Byte) :=
  .push s (fun v => v.getD 0)

def emptyForm : List Byte := formBytes 0

def defaultResult {i : ℕ} : Code Bool (Label i) (Option Byte) :=
  .push false (fun _ => 44) (.push false (fun _ => 48) (.push false (fun _ => 44)
    (.push false (fun _ => 48) (.load (fun _ => none) .halt))))

def program (i : ℕ) : BytePipeline.Program Bool (Label i) (Option Byte) where
  io := false
  main := .inl (Fin.last i)
  init := none
  code
    | .inl j => pop false (.branch Option.isSome (.branch (· == some 255)
      (jump (if j.val=0 then capture i else .inl (prev j))) (jump (.inl j))) defaultResult)
    | .inr 0 => pop false (.branch (fun b => b.isNone || b == some 255) (jump (discard i))
      (push true (jump (capture i))))
    | .inr 1 => pop false (.branch Option.isSome (jump (discard i)) (jump (flush i)))
    | .inr 2 => pop true (.branch Option.isSome (push false (jump (flush i))) (.load (fun _ => none) .halt))

def mem (xs out : List Byte) (s : Bool) := bif s then out else xs

def cfg (i : ℕ) (l : Label i) (xs out : List Byte) : (program i).tm.Cfg :=
  ⟨some l,none,mem xs out⟩

abbrev Steps (i : ℕ) (n : ℕ) (a b : (program i).tm.Cfg) := Runs (program i).tm a b n

theorem cons {i n : ℕ} {a b c : (program i).tm.Cfg} (first : (program i).tm.step a=some b)
    (rest : Steps i n b c) : Steps i (n+1) a c := by
  simpa only [Nat.one_add] using runs_join (runs_step first) rest

macro "pick_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,mem,
    jump,pop,push,capture,discard,flush,Function.update,haltList,defaultResult,emptyForm, *]
   <;> congr 2 <;> funext b <;> cases b <;> rfl))

theorem seek_marker {i : ℕ} (j : Cursor i) (xs tail : List Byte) (safe : 255 ∉ xs) :
    Steps i (xs.length+1) (cfg i (.inl j) (xs++255::tail) [])
      (cfg i (if j.val=0 then capture i else .inl (prev j)) tail []) := by
  induction xs with
  | nil => apply runs_step; pick_step
  | cons x xs ih =>
    have ne : x≠255 := fun h => safe (by simp [h])
    apply cons (rest := ih (fun h => safe (.tail x h)))
    pick_step

theorem seek_empty {i : ℕ} (j : Cursor i) (xs : List Byte) (safe : 255 ∉ xs) :
    Steps i (xs.length+1) (cfg i (.inl j) xs []) (haltList (program i).tm emptyForm) := by
  induction xs with
  | nil => apply runs_step; pick_step
  | cons x xs ih =>
    have ne : x≠255 := fun h => safe (by simp [h])
    apply cons (rest := ih (fun h => safe (.tail x h)))
    pick_step

def suffix (tail : Option (List Byte)) : List Byte := tail.elim [] (fun ys => 255::ys)

theorem take_bytes (i : ℕ) (xs out : List Byte) (tail : Option (List Byte)) (safe : 255 ∉ xs) :
    Steps i (xs.length+1) (cfg i (capture i) (xs++suffix tail) out)
      (cfg i (discard i) (tail.getD []) (xs.reverse++out)) := by
  induction xs generalizing out with
  | nil => cases tail <;> apply runs_step <;> simp only [suffix] <;> pick_step
  | cons x xs ih =>
    have ne : x≠255 := fun h => safe (by simp [h])
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons]
    apply cons (rest := ih (x::out) (fun h => safe (.tail x h)))
    pick_step

theorem discard_bytes (i : ℕ) (xs out : List Byte) :
    Steps i (xs.length+1) (cfg i (discard i) xs out) (cfg i (flush i) [] out) := by
  induction xs with
  | nil => apply runs_step; pick_step
  | cons x xs ih => apply cons (rest := ih); pick_step

theorem flush_bytes (i : ℕ) (out xs : List Byte) :
    Steps i (out.length+1) (cfg i (flush i) xs out)
      (haltList (program i).tm (out.reverse++xs)) := by
  induction out generalizing xs with
  | nil => apply runs_step; pick_step
  | cons x out ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append,List.length_cons]
    apply cons (rest := ih (x::xs))
    pick_step

theorem take_form (i : ℕ) (xs : List Byte) (tail : Option (List Byte)) (safe : 255 ∉ xs) :
    Steps i (2*xs.length+(tail.getD []).length+3) (cfg i (capture i) (xs++suffix tail) [])
      (haltList (program i).tm xs) := by
  have a := take_bytes i xs [] tail safe
  rw [List.append_nil] at a
  have b := discard_bytes i (tail.getD []) xs.reverse
  have c := flush_bytes i xs.reverse []
  rw [List.reverse_reverse,List.append_nil,List.length_reverse] at c
  have h := runs_join a (runs_join b c)
  convert h using 1; omega

theorem chunk (l : Fin 4) (rs : List (Row Params.v1Modulus)) :
    ∃ tail : Option (List Byte), selected true l rs = suffix tail ∧ (tail.getD []).length ≤ (selected true l rs).length := by
  cases rs with
  | nil => exact ⟨none,rfl,by simp⟩
  | cons r rs =>
    let t := formBytes (KeyCCSAssembly.select l r) ++ selected true l rs
    refine ⟨some t,rfl,?_⟩
    change t.length ≤ t.length+1
    omega

theorem form_safe (f : Lin Params.v1Modulus) : 255 ∉ formBytes f := TracePayload.separator_absent _

theorem run {i : ℕ} (l : Fin 4) (j : Cursor i) (rs : List (Row Params.v1Modulus))
    (head : List Byte) (safe : 255 ∉ head) :
    ∃ t ≤ 2*(head++selected true l rs).length+4,
      Steps i t (cfg i (.inl j) (head++selected true l rs) [])
        (haltList (program i).tm (formBytes ((rs[j.val]?).map (KeyCCSAssembly.select l) |>.getD 0))) := by
  induction rs generalizing j head with
  | nil =>
    have h := seek_empty j head safe
    refine ⟨head.length+1,?_,?_⟩
    · simp only [selected,List.flatMap_nil,List.append_nil]; omega
    · simpa [selected,emptyForm] using h
  | cons r rs ih =>
    let form := formBytes (KeyCCSAssembly.select l r)
    let rem := selected true l rs
    have src : head++selected true l (r::rs) = head++255::(form++rem) := rfl
    have first := seek_marker j head (form++rem) safe
    rw [src]
    by_cases hit : j.val=0
    · rw [ite_eq_left hit] at first
      obtain ⟨tail,eq,len⟩ := chunk l rs
      have last := take_form i form tail (form_safe _)
      rw [← eq] at last
      rw [hit]
      have h := runs_join first last
      refine ⟨_,?_,h⟩
      simp only [List.length_append,List.length_cons]
      change (tail.getD []).length ≤ rem.length at len
      omega
    · rw [ite_eq_right hit] at first
      obtain ⟨t,ht,last⟩ := ih (prev j) form (form_safe _)
      have ix : j.val = (prev j).val+1 := by change j.val = (j.val-1)+1; omega
      have eq :
          (r::rs)[j.val]? = rs[(prev j).val]? := by rw [ix,List.getElem?_cons_succ]
      rw [eq]
      refine ⟨head.length+1+t,?_,runs_join first last⟩
      change t ≤ 2*(form++rem).length+4 at ht
      simp only [List.length_append,List.length_cons] at ht ⊢
      omega

theorem time (l : Fin 4) (i : ℕ) (s : KeyInput) :
    Nonempty (TM2OutputsInTime (program i).tm (resultFor true l s)
      (some (formBytes (rowFormAt l i s))) (2*(resultFor true l s).length+4)) := by
  have safe : 255 ∉ word s.app.block.rows.length := by
    simpa only [ShapeMatrix.bits_cons,show bits [] = [] from rfl,List.append_nil]
      using TracePayload.separator_absent [s.app.block.rows.length]
  obtain ⟨t,ht,run⟩ := run l (Fin.last i) s.app.block.rows (word s.app.block.rows.length) safe
  have start : initList (program i).tm (resultFor true l s) =
      cfg i (.inl (Fin.last i)) (resultFor true l s) [] := by
    unfold initList cfg
    congr 1
    funext b; cases b <;> rfl
  refine ⟨{steps:=t,steps_le_m:=ht,evals_in_steps:=?_}⟩
  rw [start]
  exact run

theorem computes (l : Fin 4) (i : ℕ) : (program i).Computes (resultFor true l)
    (fun s => formBytes (rowFormAt l i s)) := by
  refine ⟨Polynomial.C 2*Polynomial.X+Polynomial.C 4,fun s => ?_⟩
  simpa only [Polynomial.eval_mul,Polynomial.eval_add,Polynomial.eval_C,Polynomial.eval_X] using time l i s

end Pick

def atProgram (l : Fin 4) (i : ℕ) := thenRun (parser true l) (Pick.program i)

theorem at_computes (l : Fin 4) (i : ℕ) :
    (atProgram l i).Computes KeyInput.bytes (fun s => bits (linWords (rowFormAt l i s))) :=
  Program.Computes.thenRun (parser true l) (Pick.program i) (computesFor true l) (Pick.computes l i)

end ProtogaLattice.Exec.IVC.LaneCost.KeyRowParser
