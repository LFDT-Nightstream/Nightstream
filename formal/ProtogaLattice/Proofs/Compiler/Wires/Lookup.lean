import ProtogaLattice.Implementation.IVC.Compiler.Shape.Matrix
import ProtogaLattice.Proofs.Compiler.Rows.Sparse
import ProtogaLattice.Implementation.Machines.Bytecode.BytePipeline

/-!
# Indexed wire lookup on the canonical field-word tape

An in-range binary index is consumed. The selected word is returned before the original wire
table, so subsequent gate operands can refer to the same or earlier wires.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WireLookup

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Stack | main | workA | workB | counter | undo | kept deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.workA,.workB,.counter,.undo,.kept},by intro i; cases i <;> decide⟩
inductive Label | count (l : RecordCount.Lab) | save | job | skip | take | restore | output deriving DecidableEq, Fintype

def countCall : Call (Option Bool) RecordCount.Lab (Option Byte) Stack Label (Option Byte) where
  stack
    | none => .main | some false => .workA | some true => .workB
  localStack
    | .main => some none | .workA => some (some false) | .workB => some (some true) | _ => none
  local_iff := by intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .count
  resume := .save
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) where
  io := .main
  main := .count (false,false)
  init := none
  code
    | .count l => countCall.code (RecordCount.machine.m l)
    | .save => .pop .main (fun _ b => b) <| .branch (· == some 1) (jump .job) (.push .counter (fun _ => 0) (jump .save))
    | .job => .pop .counter (fun _ b => b) <| .branch Option.isSome (jump .skip) (jump .take)
    | .skip => .pop .main (fun _ b => b) <| .push .undo (fun v => v.getD 0) <| .branch (· == some 44) (jump .job) (jump .skip)
    | .take => .pop .main (fun _ b => b) <| .push .undo (fun v => v.getD 0) <| .push .kept (fun v => v.getD 0) <|
      .branch (· == some 44) (jump .restore) (jump .take)
    | .restore => .pop .undo (fun _ b => b) <| .branch Option.isSome (.push .main (fun v => v.getD 0) (jump .restore)) (jump .output)
    | .output => .pop .kept (fun _ b => b) <| .branch Option.isSome (.push .main (fun v => v.getD 0) (jump .output)) .halt

def mem (xs : List Byte) (n : ℕ) (undo kept : List Byte) : Stack → List Byte
  | .main => xs | .counter => List.replicate n 0 | .undo => undo | .kept => kept | _ => []

def cfg (l : Label) (xs : List Byte) (n : ℕ) (undo kept : List Byte) : program.tm.Cfg := ⟨some l,none,mem xs n undo kept⟩

abbrev Steps (n : ℕ) (a b : program.tm.Cfg) := (flip bind program.tm.step)^[n] (some a) = some b

def Within (n : ℕ) (a b : program.tm.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem cons {a b c : program.tm.Cfg} {n : ℕ} (h : program.tm.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind program.tm.step)^[n] (program.tm.step a) = _
  rwa [h]

theorem Steps.within {a b : program.tm.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

theorem Within.add {a b c : program.tm.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  refine ⟨i+j,by omega,?_⟩
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,hi',hj']

macro "lookup_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,Protocols.IVC.BytePipeline.Program.tm,program,cfg,mem,jump,
    Function.update,List.replicate_succ,haltList, *]
   <;> congr 2 <;> funext k <;> cases k <;> rfl))

theorem expand (n : ℕ) (tail : List Byte) :
    Within ((digits n).length*(3*n+4)+n+2) (cfg (.count (false,false)) (word n ++ tail) 0 [] [])
      (cfg .save (List.replicate n 0 ++ 1::tail) 0 [] []) := by
  obtain ⟨run⟩ := RecordCount.read_count n tail
  have start (xs : List Byte) : countCall.config (mem [] 0 [] []) (initList RecordCount.machine xs) =
      cfg (.count (false,false)) xs 0 [] [] := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have stop (xs : List Byte) : countCall.config (mem [] 0 [] []) (haltList RecordCount.machine xs) =
      cfg .save xs 0 [] [] := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have ran := countCall.run (mem [] 0 [] []) RecordCount.machine.m program.code (fun _ => rfl) run.steps run.evals_in_steps
  erw [start,stop] at ran
  have eq : bits [n] = word n := List.append_nil _
  rw [← eq]
  exact ⟨_,run.steps_le_m,ran⟩

theorem save (n i : ℕ) (tail : List Byte) :
    Steps (n+1) (cfg .save (List.replicate n 0 ++ 1::tail) i [] []) (cfg .job tail (i+n) [] []) := by
  induction n generalizing i with
  | zero => apply cons (j := (rfl : Steps 0 _ _)); lookup_step
  | succ n ih => rw [show i+(n+1)=(i+1)+n by omega]; apply cons (j := ih (i+1)); lookup_step

theorem field (take : Bool) (xs tail undo kept : List Byte) (n : ℕ) (h : 44 ∉ xs) :
    Steps (xs.length+1) (cfg (if take then .take else .skip) (xs ++ 44::tail) n undo kept)
      (cfg (if take then .restore else .job) tail n (44::xs.reverse ++ undo)
        (if take then 44::xs.reverse ++ kept else kept)) := by
  induction xs generalizing undo kept with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); cases take <;> lookup_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    cases take with
    | false => apply cons (j := ih (x::undo) kept safe); lookup_step
    | true => apply cons (j := ih (x::undo) (x::kept) safe); lookup_step

theorem skips (xs : List ℕ) (tail undo : List Byte) :
    Within ((bits xs).length+xs.length) (cfg .job (bits xs ++ tail) xs.length undo [])
      (cfg .job tail 0 ((bits xs).reverse ++ undo) []) := by
  induction xs generalizing undo with
  | nil => exact ⟨0,by simp [bits],rfl⟩
  | cons x xs ih =>
    have start : Steps 1 (cfg .job (word x ++ (bits xs ++ tail)) (xs.length+1) undo [])
        (cfg .skip (word x ++ (bits xs ++ tail)) xs.length undo []) := by
      apply cons (j := (rfl : Steps 0 _ _)); lookup_step
    have step := field false (digits x) (bits xs ++ tail) undo [] xs.length (CellReader.comma_not_mem _)
    have ran : Steps (word x).length (cfg .skip (word x ++ (bits xs ++ tail)) xs.length undo [])
        (cfg .job (bits xs ++ tail) xs.length ((word x).reverse ++ undo) []) := by
      simpa [word,List.reverse_append,List.append_assoc] using step
    obtain ⟨m,le,r⟩ := (start.within.add ran.within).add (ih ((word x).reverse ++ undo))
    refine ⟨m,?_,?_⟩
    · simp only [ShapeMatrix.bits_cons,List.length_append,List.length_cons]; omega
    · simpa [ShapeMatrix.bits_cons,List.reverse_append,List.append_assoc] using r

theorem restore (xs undo kept : List Byte) :
    Steps (undo.length+1) (cfg .restore xs 0 undo kept) (cfg .output (undo.reverse ++ xs) 0 [] kept) := by
  induction undo generalizing xs with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); lookup_step
  | cons x undo ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); lookup_step

theorem emit (xs kept : List Byte) :
    Steps (kept.length+1) (cfg .output xs 0 [] kept) (haltList program.tm (kept.reverse ++ xs)) := by
  induction kept generalizing xs with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); lookup_step
  | cons x kept ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); lookup_step

theorem lookup_time (pre : List ℕ) (x : ℕ) (tail : List Byte) :
    let table := bits pre ++ (word x ++ tail)
    let input := word pre.length ++ table
    Nonempty (TM2OutputsInTime program.tm input (some (word x ++ table)) (3*input.length^2+15*input.length+10)) := by
  let data := word x ++ tail
  let table := bits pre ++ data
  let input := word pre.length ++ table
  have exp := expand pre.length table
  have cnt := save pre.length 0 table
  simp only [Nat.zero_add] at cnt
  have rows := skips pre data []
  simp only [List.append_nil] at rows
  have start : Steps 1 (cfg .job data 0 (bits pre).reverse []) (cfg .take data 0 (bits pre).reverse []) := by
    apply cons (j := (rfl : Steps 0 _ _)); lookup_step
  let undo := (word x).reverse ++ (bits pre).reverse
  have step := field true (digits x) tail (bits pre).reverse [] 0 (CellReader.comma_not_mem _)
  have ran : Steps (word x).length (cfg .take data 0 (bits pre).reverse []) (cfg .restore tail 0 undo (word x).reverse) := by
    simpa [data,undo,word,List.reverse_append,List.append_assoc] using step
  have restoreRun := restore tail undo (word x).reverse
  have eq : undo.reverse ++ tail = table := by simp [undo,table,data,List.reverse_append,List.append_assoc]
  rw [eq] at restoreRun
  have done := emit table (word x).reverse
  simp only [List.reverse_reverse,List.length_reverse] at done
  obtain ⟨k,le,r⟩ := ((((((exp.add cnt.within).add rows).add start.within).add ran.within).add restoreRun.within).add done.within)
  have init : initList program.tm input = cfg (.count (false,false)) input 0 [] [] := by
    unfold initList cfg; congr 1; funext j; cases j <;> rfl
  refine ⟨{steps := k,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init]; exact r
  · let N := input.length
    have size : N = (word pre.length).length+(bits pre).length+(word x).length+tail.length := by
      simp only [N,input,table,data,List.length_append]; omega
    have bound := words_le_bits pre
    have d : (digits pre.length).length ≤ N := by simp only [word_length] at size; omega
    have coef : pre.length ≤ N := by omega
    have product := Nat.mul_le_mul d (Nat.mul_le_mul_left 3 coef)
    simp only [undo,List.length_append,List.length_reverse] at le
    change k ≤ 3*N^2+15*N+10
    nlinarith

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WireLookup
