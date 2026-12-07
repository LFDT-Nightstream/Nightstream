import ProtogaLattice.Proofs.Compiler.Trace.Payload
import ProtogaLattice.Proofs.Compiler.Metadata.HeadedMetadata

/-!
# Locating the eight public and all assignment coordinates at the end of an encoded trace
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceSplit

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Stack | main | workA | workB | reverse | tmp | jobs deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.workA,.workB,.reverse,.tmp,.jobs},by intro i; cases i <;> decide⟩

inductive Label | rows | cols | restore | count (l : RecordCount.Lab) | save | reverse | jobs | start | digits | finish
  deriving DecidableEq, Fintype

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

def eight : ℕ → Code Stack Label (Option Byte) → Code Stack Label (Option Byte)
  | 0,k => k
  | n+1,k => .push .jobs (fun _ => 0) (eight n k)

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .rows
  σ := Option Byte
  initialState := none
  m
    | .rows => .pop .main (fun _ c => c) <| .push .reverse (fun c => c.getD 0) <|
      .branch (· == some 44) (jump .cols) (jump .rows)
    | .cols => .pop .main (fun _ c => c) <| .push .reverse (fun c => c.getD 0) <|
      .push .tmp (fun c => c.getD 0) <| .branch (· == some 44) (jump .restore) (jump .cols)
    | .restore => .pop .tmp (fun _ c => c) <| .branch Option.isSome
      (.push .main (fun c => c.getD 0) (jump .restore)) (jump (.count (false,false)))
    | .count l => countCall.code (RecordCount.machine.m l)
    | .save => .pop .main (fun _ c => c) <| .branch (· == some 1) (eight 8 (jump .reverse))
      (.push .jobs (fun _ => 0) (jump .save))
    | .reverse => .pop .main (fun _ c => c) <| .branch Option.isSome
      (.push .reverse (fun c => c.getD 0) (jump .reverse)) (jump .jobs)
    | .jobs => .pop .jobs (fun _ c => c) <| .branch Option.isSome (jump .start)
      (.push .main (fun _ => 255) (jump .finish))
    | .start => .pop .reverse (fun _ c => c) <| .push .main (fun c => c.getD 0) (jump .digits)
    | .digits => .peek .reverse (fun _ c => c) <| .branch (· == some 44) (jump .jobs)
      (.pop .reverse (fun _ c => c) (.push .main (fun c => c.getD 0) (jump .digits)))
    | .finish => .pop .reverse (fun _ c => c) <| .branch Option.isSome
      (.push .main (fun c => c.getD 0) (jump .finish)) .halt

def mem (xs rev tmp : List Byte) (n : ℕ) : Stack → List Byte
  | .main => xs | .reverse => rev | .tmp => tmp | .jobs => List.replicate n 0 | .workA | .workB => []

def cfg (l : Label) (xs rev tmp : List Byte) (n : ℕ) : machine.Cfg := ⟨some l,none,mem xs rev tmp n⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem cons {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [h]

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  refine ⟨i+j,by omega,?_⟩
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,hi',hj']

macro "split_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,cfg,mem,jump,eight,Function.update,List.replicate_succ,haltList, *]
   <;> congr 2 <;> funext k <;> cases k <;> rfl))

theorem field (cols : Bool) (xs tail rev tmp : List Byte) (h : 44 ∉ xs) :
    Steps (xs.length+1) (cfg (if cols then .cols else .rows) (xs ++ 44::tail) rev tmp 0)
      (cfg (if cols then .restore else .cols) tail (44::xs.reverse ++ rev)
        (if cols then 44::xs.reverse ++ tmp else tmp) 0) := by
  induction xs generalizing rev tmp with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); cases cols <;> split_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    cases cols with
    | false => apply cons (j := ih (x::rev) tmp safe); split_step
    | true => apply cons (j := ih (x::rev) (x::tmp) safe); split_step

theorem restore (tmp xs rev : List Byte) :
    Steps (tmp.length+1) (cfg .restore xs rev tmp 0) (cfg (.count (false,false)) (tmp.reverse ++ xs) rev [] 0) := by
  induction tmp generalizing xs with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); split_step
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); split_step

theorem expand (n : ℕ) (tail rev : List Byte) :
    Within ((digits n).length*(3*n+4)+n+2) (cfg (.count (false,false)) (word n ++ tail) rev [] 0)
      (cfg .save (List.replicate n 0 ++ 1::tail) rev [] 0) := by
  obtain ⟨run⟩ := RecordCount.read_count n tail
  have start (xs : List Byte) : countCall.config (mem [] rev [] 0) (initList RecordCount.machine xs) =
      cfg (.count (false,false)) xs rev [] 0 := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have stop (xs : List Byte) : countCall.config (mem [] rev [] 0) (haltList RecordCount.machine xs) =
      cfg .save xs rev [] 0 := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have ran := countCall.run (mem [] rev [] 0) RecordCount.machine.m machine.m (fun _ => rfl) run.steps run.evals_in_steps
  erw [start,stop] at ran
  have eq : bits [n]=word n := List.append_nil _
  rw [← eq]
  exact ⟨_,run.steps_le_m,ran⟩

theorem save (n a : ℕ) (tail rev : List Byte) :
    Steps (n+1) (cfg .save (List.replicate n 0 ++ 1::tail) rev [] a) (cfg .reverse tail rev [] (8+(a+n))) := by
  induction n generalizing a with
  | zero => rw [show 8+(a+0)=a+8 by omega]; apply cons (j := (rfl : Steps 0 _ _)); split_step
  | succ n ih =>
    rw [show a+(n+1)=(a+1)+n by omega]
    apply cons (j := ih (a+1)); split_step

theorem reverse (xs rev : List Byte) (n : ℕ) :
    Steps (xs.length+1) (cfg .reverse xs rev [] n) (cfg .jobs [] (xs.reverse ++ rev) [] n) := by
  induction xs generalizing rev with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); split_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::rev)); split_step

theorem move_digits (xs rev tail : List Byte) (n : ℕ) (h : 44 ∉ xs) :
    Steps (xs.length+1) (cfg .digits tail (xs ++ 44::rev) [] n) (cfg .jobs (xs.reverse ++ tail) (44::rev) [] n) := by
  induction xs generalizing tail with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); split_step
  | cons x xs ih =>
    have ne : x ≠ 44 := by aesop
    have safe : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::tail) safe); split_step

theorem finish (rev xs : List Byte) :
    Steps (rev.length+1) (cfg .finish xs rev [] 0) (haltList machine (rev.reverse ++ xs)) := by
  induction rev generalizing xs with
  | nil => apply cons (j := (rfl : Steps 0 _ _)); split_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons (j := ih (x::xs)); split_step

def reversedFields (xs : List ℕ) := xs.flatMap fun n => (word n).reverse

theorem reverse_bits (xs : List ℕ) : (bits xs).reverse = reversedFields xs.reverse := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp [ShapeMatrix.bits_cons,List.reverse_append,ih,reversedFields]

theorem marker (xs : List ℕ) (rev : List Byte) : ∃ r, reversedFields xs ++ 44::rev = 44::r := by
  cases xs with
  | nil => exact ⟨rev,rfl⟩
  | cons x xs => simp [reversedFields,word,List.reverse_append]

theorem move_fields (xs : List ℕ) (rev tail : List Byte) :
    Within ((reversedFields xs).length+2*xs.length)
      (cfg .jobs tail (reversedFields xs ++ 44::rev) [] xs.length)
      (cfg .jobs ((reversedFields xs).reverse ++ tail) (44::rev) [] 0) := by
  induction xs generalizing tail with
  | nil => exact ⟨0,by simp [reversedFields],rfl⟩
  | cons x xs ih =>
    let cut := reversedFields xs ++ 44::rev
    obtain ⟨r,hr⟩ := marker xs rev
    have first : Steps 1 (cfg .jobs tail ((word x).reverse ++ cut) [] (xs.length+1))
        (cfg .start tail ((word x).reverse ++ cut) [] xs.length) := by
      apply cons (j := (rfl : Steps 0 _ _)); split_step
    have second : Steps 1 (cfg .start tail ((word x).reverse ++ cut) [] xs.length)
        (cfg .digits (44::tail) ((digits x).reverse ++ cut) [] xs.length) := by
      apply cons (j := (rfl : Steps 0 _ _))
      simp only [word,List.reverse_append,List.reverse_singleton,List.cons_append,List.nil_append]
      split_step
    have run := move_digits (digits x).reverse r (44::tail) xs.length (by simpa using CellReader.comma_not_mem x)
    rw [← hr] at run
    simp only [List.reverse_reverse,List.length_reverse] at run
    have rest := ih (word x ++ tail)
    have eq : (digits x) ++ 44::tail = word x ++ tail := by simp [word,List.append_assoc]
    rw [eq] at run
    obtain ⟨i,le,ran⟩ := ((first.within.add second.within).add run.within).add rest
    refine ⟨i,?_,?_⟩
    · simp [reversedFields,List.flatMap_cons,word_length] at le ⊢
      omega
    · simpa [cut,reversedFields,List.flatMap_cons,List.append_assoc,List.reverse_append] using ran

theorem split_time (m n : ℕ) (body suffix : List ℕ) (count : suffix.length=8+n) :
    let shape := bits (m::n::body)
    let tape := shape ++ bits suffix
    Nonempty (TM2OutputsInTime machine tape (some (shape ++ 255::bits suffix))
      (3*tape.length^2+18*tape.length+24)) := by
  let shape := bits (m::n::body)
  let data := bits suffix
  let tail := bits body ++ data
  let saveRow := (word m).reverse
  let hdr := (word n).reverse ++ saveRow
  let tape := shape ++ data
  have row : Steps (word m).length (cfg .rows tape [] [] 0) (cfg .cols (word n ++ tail) saveRow [] 0) := by
    simpa [tape,shape,ShapeMatrix.bits_cons,saveRow,word,tail,List.append_assoc,List.reverse_append] using
      field false (digits m) (word n ++ tail) [] [] (CellReader.comma_not_mem m)
  have col : Steps (word n).length (cfg .cols (word n ++ tail) saveRow [] 0) (cfg .restore tail hdr (word n).reverse 0) := by
    simpa [hdr,word,List.append_assoc,List.reverse_append] using field true (digits n) tail saveRow [] (CellReader.comma_not_mem n)
  have back := restore (word n).reverse tail hdr
  simp only [List.reverse_reverse,List.length_reverse] at back
  have exp := expand n tail hdr
  have sz := save n 0 tail hdr
  simp only [Nat.zero_add] at sz
  have reversed := reverse tail hdr (8+n)
  have total : tail.reverse ++ hdr = data.reverse ++ shape.reverse := by
    simp [tail,shape,hdr,saveRow,ShapeMatrix.bits_cons,List.reverse_append,List.append_assoc]
  rw [total] at reversed
  have ends : ∃ r, shape.reverse = 44::r := by
    rw [show shape = bits (m::n::body) from rfl,reverse_bits]
    cases eq : (m::n::body).reverse with
    | nil => simp at eq
    | cons x xs => simp [reversedFields,word,List.reverse_append]
  obtain ⟨r,hr⟩ := ends
  have moved := move_fields suffix.reverse r []
  have dataEq : data.reverse = reversedFields suffix.reverse := reverse_bits suffix
  rw [← dataEq,← hr] at moved
  simp only [List.length_reverse,List.reverse_reverse,List.append_nil,count] at moved
  have mark : Steps 1 (cfg .jobs data shape.reverse [] 0) (cfg .finish (255::data) shape.reverse [] 0) := by
    apply cons (j := (rfl : Steps 0 _ _)); split_step
  have done := finish shape.reverse (255::data)
  simp only [List.reverse_reverse,List.length_reverse] at done
  have extraction := ((((row.within.add col.within).add back.within).add exp).add sz.within).add reversed.within
  obtain ⟨k,le,run⟩ := ((extraction.add moved).add mark.within).add done.within
  have init : initList machine tape = cfg .rows tape [] [] 0 := by
    unfold initList cfg; congr 1; funext i; cases i <;> rfl
  refine ⟨{steps := k,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init]; exact run
  · let N := tape.length
    have plen : N = (word m).length + (word n).length + (bits body).length + data.length := by
      simp [N,tape,shape,ShapeMatrix.bits_cons]; omega
    have cstep := words_le_bits suffix
    change suffix.length ≤ data.length at cstep
    rw [count] at cstep
    have small : n ≤ N := by omega
    have dn : (digits n).length ≤ N := by simp only [word_length] at plen; omega
    have product := Nat.mul_le_mul dn (Nat.mul_le_mul_left 3 small)
    simp only [tail,shape,ShapeMatrix.bits_cons,List.length_append] at le
    change k ≤ 3*N^2+18*N+24
    nlinarith

def tape (e : Encoded) := shapeBytes e.shape ++ 255::bits (fieldWords e.instanceWords ++ fieldWords e.assignment)

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) := ⟨.main,.rows,none,machine.m⟩

theorem program_run : program.Computes encodedBytes tape := by
  refine ⟨Polynomial.C 3 * Polynomial.X^2 + Polynomial.C 18 * Polynomial.X + Polynomial.C 24,fun e => ?_⟩
  obtain ⟨run⟩ := split_time e.shape.rows e.shape.cols (ccsWords e.shape.ccs).tail.tail
    (fieldWords e.instanceWords ++ fieldWords e.assignment) (by simp [fieldWords]; omega)
  refine ⟨{steps := run.steps,evals_in_steps := run.evals_in_steps,steps_le_m := ?_}⟩
  simp only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X]
  exact run.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.TraceSplit
