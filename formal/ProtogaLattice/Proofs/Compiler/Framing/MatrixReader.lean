import ProtogaLattice.Implementation.IVC.Compiler.Rows.Compare
import ProtogaLattice.Implementation.Machines.Bytecode.ByteSubroutine
import Mathlib.Tactic.DeriveFintype

/-!
# Selecting the complete matrix-A source metadata on a finite byte-stack machine

HyperNova Definition 12. Rows, columns and coefficients are comma-terminated binary words.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MatrixReader

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)

inductive Stack | main | workA | workB | cutoff | tmp | output
  deriving DecidableEq

instance : Fintype Stack := ⟨{.main,.workA,.workB,.cutoff,.tmp,.output}, by intro k; cases k <;> decide⟩

inductive Label
  | limit | next | copy | restore | selected | skipCol | skipVal | emit | clear | finish
  | compare (l : Option Bool)
  | cell (l : Bool × Bool)
  deriving DecidableEq, Fintype

abbrev Reg := RowCompare.Register

def comparator : Call (Option Bool) (Option Bool) Reg Stack Label Reg where
  stack
    | none => .main
    | some false => .workA
    | some true => .workB
  localStack
    | .main => some none
    | .workA => some (some false)
    | .workB => some (some true)
    | _ => none
  local_iff := by
    intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .compare
  resume := .selected
  state := id
  localState := id
  local_state := fun _ => rfl

def reader : Call Bool (Bool × Bool) (Option Byte) Stack Label Reg where
  stack b := if b then .workA else .main
  localStack
    | .main => some false
    | .workA => some true
    | _ => none
  local_iff := by intro j b; cases j <;> cases b <;> decide
  label := .cell
  resume := .emit
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)

def readField (save : Option Stack) (again after : Label) : Code Stack Label Reg :=
  let next : Code Stack Label Reg := .branch (fun v => v.1 == some 44) (jump after) (jump again)
  .pop .main (fun s c => (c,s.2)) <| match save with
    | none => next
    | some k => .push k (fun v => v.1.getD 0) next

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .limit
  σ := Reg
  initialState := RowCompare.init
  m
    | .limit => readField (some .cutoff) .limit .next
    | .next => .peek .main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isNone) (jump .clear) (jump .copy)
    | .copy => .pop .cutoff (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .main (fun s => s.1.getD 0) (.push .tmp (fun s => s.1.getD 0) (jump .copy))) (jump .restore)
    | .restore => .pop .tmp (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .cutoff (fun s => s.1.getD 0) (jump .restore)) (jump (.compare (some false)))
    | .selected => .pop .main (fun s c => (c,s.2)) <| .branch (fun s => s.1 == some 1)
      (jump (.cell (false,false))) (jump .skipCol)
    | .skipCol => readField none .skipCol .skipVal
    | .skipVal => readField none .skipVal .next
    | .emit => readField (some .output) .emit .next
    | .clear => .pop .cutoff (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome) (jump .clear) (jump .finish)
    | .finish => .pop .output (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .main (fun s => s.1.getD 0) (jump .finish)) (.load (fun _ => RowCompare.init) .halt)
    | .compare l => comparator.code (RowCompare.machine.m l)
    | .cell l => reader.code (CellReader.machine.m l)

def memory (main cutoff tmp out : List Byte) : Stack → List Byte
  | .main => main
  | .workA | .workB => []
  | .cutoff => cutoff
  | .tmp => tmp
  | .output => out

def cfg (l : Label) (main cutoff tmp out : List Byte) : machine.Cfg :=
  ⟨some l, RowCompare.init, memory main cutoff tmp out⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) :=
  (flip bind machine.step)^[n] (some a) = some b

def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b)
    (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [h]

theorem steps_add {a b c : machine.Cfg} {m n : ℕ} (h : Steps m a b) (j : Steps n b c) :
    Steps (m+n) a c := by
  unfold Steps at *
  rw [Nat.add_comm, Function.iterate_add_apply, h, j]

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  exact ⟨i+j,by omega,steps_add hi' hj'⟩

theorem compare_start (xs cut temp out : List Byte) :
    comparator.config (memory [] cut temp out) (initList RowCompare.machine xs) =
      cfg (.compare (some false)) xs cut temp out := by
  unfold Call.config cfg
  congr 1
  funext k
  cases k <;> rfl

theorem compare_end (xs cut temp out : List Byte) :
    comparator.config (memory [] cut temp out) (haltList RowCompare.machine xs) =
      cfg .selected xs cut temp out := by
  unfold Call.config cfg
  congr 1
  funext k
  cases k <;> rfl

theorem reader_start (xs cut temp out : List Byte) :
    reader.config (memory [] cut temp out) (initList CellReader.machine xs) =
      cfg (.cell (false,false)) xs cut temp out := by
  unfold Call.config cfg
  congr 1
  funext k
  cases k <;> rfl

theorem reader_end (xs cut temp out : List Byte) :
    reader.config (memory [] cut temp out) (haltList CellReader.machine xs) =
      cfg .emit xs cut temp out := by
  unfold Call.config cfg
  congr 1
  funext k
  cases k <;> rfl

theorem compare_run (lo row : ℕ) (tail cut temp out : List Byte) :
    Within (RowCompare.compareSteps lo row)
      (cfg (.compare (some false)) (bits [lo,row] ++ tail) cut temp out)
      (cfg .selected ((if lo ≤ row then 1 else 0) :: tail) cut temp out) := by
  obtain ⟨run⟩ := RowCompare.compare_words lo row tail
  refine ⟨run.steps, run.steps_le_m, ?_⟩
  have call := comparator.run (memory [] cut temp out) RowCompare.machine.m machine.m (fun _ => rfl)
    run.steps run.evals_in_steps
  erw [compare_start, compare_end] at call
  exact call

theorem reader_run {n M : ℕ} (c : FqCell Params.v1Modulus n M) (tail cut temp out : List Byte) :
    Within (2 * (digits c.col.val).length + 4)
      (cfg (.cell (false,false)) (bits [c.col.val,c.val.val] ++ tail) cut temp out)
      (cfg .emit (bits [readWord c] ++ tail) cut temp out) := by
  obtain ⟨run⟩ := CellReader.read_word c tail
  refine ⟨run.steps, run.steps_le_m, ?_⟩
  have call := reader.run (memory [] cut temp out) CellReader.machine.m machine.m (fun _ => rfl)
    run.steps run.evals_in_steps
  erw [reader_start, reader_end] at call
  exact call

inductive Field | limit | col | coeff | output
  deriving DecidableEq

def Field.start : Field → Label
  | .limit => .limit | .col => .skipCol | .coeff => .skipVal | .output => .emit

def Field.done : Field → Label
  | .col => .skipVal | _ => .next

macro "matrix_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, readField, jump, cfg, memory,
      Field.start, Field.done, Function.update, RowCompare.init, haltList, *]
   try (congr 2; funext k; cases k <;> rfl)))

theorem field (f : Field) (ds tail cut temp out : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg f.start (ds ++ 44 :: tail) cut temp out)
      (cfg f.done tail (if f = .limit then 44 :: ds.reverse ++ cut else cut) temp
        (if f = .output then 44 :: ds.reverse ++ out else out)) := by
  induction ds generalizing cut out with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases f <;> matrix_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun h => safe (List.mem_cons_of_mem d h)
    apply step_then (b := cfg f.start (ds ++ 44 :: tail)
      (if f = .limit then d::cut else cut) temp (if f = .output then d::out else out))
    · cases f <;> matrix_step
    · cases f <;> simpa [List.append_assoc] using ih _ _ hs

theorem copy_cut (xs cut temp out : List Byte) :
    Steps (cut.length+1) (cfg .copy xs cut temp out)
      (cfg .restore (cut.reverse ++ xs) [] (cut.reverse ++ temp) out) := by
  induction cut generalizing xs temp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); matrix_step
  | cons x cut ih =>
    apply step_then (b := cfg .copy (x::xs) cut (x::temp) out)
    · matrix_step
    · simpa [List.append_assoc] using ih (x::xs) (x::temp)

theorem restore_cut (xs cut temp out : List Byte) :
    Steps (temp.length+1) (cfg .restore xs cut temp out)
      (cfg (.compare (some false)) xs (temp.reverse ++ cut) [] out) := by
  induction temp generalizing cut with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); matrix_step
  | cons x temp ih =>
    apply step_then (b := cfg .restore xs (x::cut) temp out)
    · matrix_step
    · simpa [List.append_assoc] using ih (x::cut)

theorem clear_cut (cut out : List Byte) : Steps (cut.length + 1) (cfg .clear [] cut [] out)
    (cfg .finish [] [] [] out) := by
  induction cut with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); matrix_step
  | cons x cut ih => exact step_then (by matrix_step) ih

theorem output_bytes (xs out : List Byte) :
    Steps (out.length + 1) (cfg .finish xs [] [] out) (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); matrix_step
  | cons x out ih =>
    apply step_then (b := cfg .finish (x::xs) [] [] out)
    · matrix_step
    · simpa [List.append_assoc] using ih (x::xs)

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (run : Within m a b) (h : m ≤ n) : Within n a b := by
  obtain ⟨k,hk,hb⟩ := run
  exact ⟨k,hk.trans h,hb⟩

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

def word (n : ℕ) := digits n ++ [44]

theorem word_length (n : ℕ) : (word n).length = (digits n).length + 1 := by simp [word]

theorem bits_two (x y : ℕ) : bits [x,y] = word x ++ word y := by
  simp [word, bits, CellReader.digits]

def cellBytes {n M : ℕ} (c : FqCell Params.v1Modulus n M) :=
  word c.row.val ++ word c.col.val ++ word c.val.val

theorem field_word (f : Field) (n : ℕ) (tail cut out : List Byte) :
    Within (word n).length (cfg f.start (word n ++ tail) cut [] out)
      (cfg f.done tail (if f = .limit then (word n).reverse ++ cut else cut) []
        (if f = .output then (word n).reverse ++ out else out)) := by
  simpa [word,List.append_assoc] using (field f (digits n) tail cut [] out (CellReader.comma_not_mem n)).within

theorem prepare_compare (lo row : ℕ) (payload out : List Byte) :
    Within (2*(word lo).length + 3)
      (cfg .next (word row ++ payload) (word lo).reverse [] out)
      (cfg (.compare (some false)) (bits [lo,row] ++ payload) (word lo).reverse [] out) := by
  have nonempty : word row ++ payload ≠ [] := by simp [word]
  have enter : Steps 1 (cfg .next (word row ++ payload) (word lo).reverse [] out)
      (cfg .copy (word row ++ payload) (word lo).reverse [] out) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    cases h : word row ++ payload with
    | nil => contradiction
    | cons d ds => matrix_step; rfl
  have copy := copy_cut (word row ++ payload) (word lo).reverse [] out
  simp only [List.reverse_reverse, List.append_nil] at copy
  have restore := restore_cut (word lo ++ (word row ++ payload)) [] (word lo) out
  simp only [List.append_nil] at restore
  rw [bits_two, List.append_assoc]
  exact ((steps_add (steps_add enter copy) restore).within).mono (by simp; omega)

theorem choose_cell (b : Bool) (tail cut out : List Byte) :
    Within 1 (cfg .selected ((if b then 1 else 0)::tail) cut [] out)
      (cfg (if b then .cell (false,false) else .skipCol) tail cut [] out) := by
  apply Steps.within
  apply step_then (j := (rfl : Steps 0 _ _))
  cases b <;> matrix_step

def selected {n M : ℕ} (lo : ℕ) (c : FqCell Params.v1Modulus n M) : List Byte :=
  if lo ≤ c.row.val then word (readWord c) else []

theorem selected_length {n M : ℕ} (lo : ℕ) (c : FqCell Params.v1Modulus n M) :
    (selected lo c).length ≤ (cellBytes c).length := by
  unfold selected readWord cellBytes
  split_ifs <;> simp <;> omega

theorem consume_cell {n M : ℕ} (lo : ℕ) (c : FqCell Params.v1Modulus n M) (tail out : List Byte) :
    Within (5*(word lo).length + 5*(cellBytes c).length + 16)
      (cfg .next (cellBytes c ++ tail) (word lo).reverse [] out)
      (cfg .next tail (word lo).reverse [] ((selected lo c).reverse ++ out)) := by
  let cut := (word lo).reverse
  let vals := bits [c.col.val, c.val.val] ++ tail
  have prepare := prepare_compare lo c.row.val vals out
  have compare := compare_run lo c.row.val vals cut [] out
  have branch := choose_cell (decide (lo ≤ c.row.val)) vals cut out
  simp only [decide_eq_true_eq] at branch
  have front := (prepare.add compare).add branch
  have start : word c.row.val ++ vals = cellBytes c ++ tail := by simp [cellBytes,vals,bits_two,List.append_assoc]
  rw [start] at front
  by_cases kept : lo ≤ c.row.val
  · rw [ite_eq_left kept] at front
    have read := reader_run c tail cut [] out
    have emit := field_word .output (readWord c) tail cut out
    simp only [Field.start, Field.done, reduceCtorEq, ite_false, ite_true] at emit
    have eq : bits [readWord c] = word (readWord c) := List.append_nil _
    rw [eq] at read
    have run := ((front.add read).add emit)
    simp only [selected,ite_eq_left kept]
    refine run.mono ?_
    have small : (word (readWord c)).length ≤ (cellBytes c).length := by
      simpa [selected,kept] using selected_length lo c
    simp only [RowCompare.compareSteps, cellBytes, List.length_append, word_length] at *
    omega
  · rw [ite_eq_right kept] at front
    have skip := field_word .col c.col.val (word c.val.val ++ tail) cut out
    have skip' := field_word .coeff c.val.val tail cut out
    simp only [Field.start, Field.done, reduceCtorEq, ite_false] at skip skip'
    have hvals : vals = word c.col.val ++ (word c.val.val ++ tail) := by simp [vals,bits_two,List.append_assoc]
    rw [hvals] at front
    simp only [selected,ite_eq_right kept,List.reverse_nil,List.nil_append]
    apply (((front.add skip).add skip')).mono
    simp only [RowCompare.compareSteps, cellBytes, List.length_append, word_length]
    omega

theorem scan {n M : ℕ} (lo : ℕ) (cells : List (FqCell Params.v1Modulus n M)) (out : List Byte) :
    Within (cells.length * (5*(word lo).length + 16) + 5*(cells.flatMap cellBytes).length)
      (cfg .next (cells.flatMap cellBytes) (word lo).reverse [] out)
      (cfg .next [] (word lo).reverse [] ((cells.flatMap (selected lo)).reverse ++ out)) := by
  induction cells generalizing out with
  | nil =>
    exact ⟨0,by simp,rfl⟩
  | cons c cells ih =>
    have run := (consume_cell lo c (cells.flatMap cellBytes) out).add (ih ((selected lo c).reverse ++ out))
    simp only [List.length_cons, List.flatMap_cons, List.length_append, List.reverse_append, List.append_assoc]
    refine run.mono ?_
    exact le_of_eq (by ring)

theorem cell_count_le {n M : ℕ} (cs : List (FqCell Params.v1Modulus n M)) :
    cs.length ≤ (cs.flatMap cellBytes).length := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons, cellBytes, word_length]
    omega

theorem output_length_le {n M : ℕ} (lo : ℕ) (cs : List (FqCell Params.v1Modulus n M)) :
    (cs.flatMap (selected lo)).length ≤ (cs.flatMap cellBytes).length := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.flatMap_cons,List.length_append]
    exact Nat.add_le_add (selected_length lo c) ih

theorem output_eq {n M : ℕ} (lo : ℕ) (cs : List (FqCell Params.v1Modulus n M)) :
    cs.flatMap (selected lo) = bits ((cs.filter fun c => lo ≤ c.row.val).map readWord) := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    by_cases keep : lo ≤ c.row.val <;>
      simp [word,bits,CellReader.digits,selected,keep,List.append_assoc] at ih ⊢ <;> rw [ih]

/-- Read a complete matrix, including any repeated or unordered cells. The input consists
of the cutoff followed by the matrix's row, column and coefficient triples. -/
theorem table_time {n M : ℕ} (lo : ℕ) (cells : List (FqCell Params.v1Modulus n M)) :
    let tape := word lo ++ cells.flatMap cellBytes
    Nonempty (TM2OutputsInTime machine tape
      (some (bits ((cells.filter fun c => lo ≤ c.row.val).map readWord)))
      (5 * tape.length^2 + 25*tape.length + 3)) := by
  dsimp only
  let tape := cells.flatMap cellBytes
  let out := cells.flatMap (selected lo)
  let cut := (word lo).reverse
  have first := field_word .limit lo tape [] []
  simp only [Field.start,Field.done,ite_true,reduceCtorEq,ite_false,List.append_nil] at first
  have scanned := scan lo cells []
  simp only [List.append_nil] at scanned
  have stop : Steps 1 (cfg .next [] cut [] out.reverse) (cfg .clear [] cut [] out.reverse) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    matrix_step
    rfl
  have close := (clear_cut cut out.reverse).within.add (output_bytes [] out.reverse).within
  simp only [List.reverse_reverse,List.append_nil] at close
  have all := (((first.add scanned).add stop.within).add close)
  obtain ⟨m, low, runs⟩ := all
  have bound : m ≤ 5 * ((word lo ++ tape).length)^2 + 25*(word lo ++ tape).length + 3 := by
    have count : cells.length ≤ tape.length := cell_count_le cells
    have short : out.length ≤ tape.length := output_length_le lo cells
    simp only [List.length_reverse,cut] at low
    change m ≤ (word lo).length + (cells.length * (5*(word lo).length + 16) + 5*tape.length) + 1 +
        ((word lo).length + 1 + (out.length + 1)) at low
    have mul := Nat.mul_le_mul_right (5*(word lo).length+16) count
    rw [List.length_append]
    nlinarith
  refine ⟨{ steps := m, steps_le_m := bound, evals_in_steps := ?_ }⟩
  have start : initList machine (word lo ++ tape) = cfg .limit (word lo ++ tape) [] [] [] := by
    unfold initList cfg
    congr 1
    funext k
    cases k <;> rfl
  rw [start]
  change Steps m _ (haltList machine (bits _))
  rw [← output_eq lo cells]
  exact runs

def matrixTape (S : Shape) : List Byte :=
  word ((S.rows - 10) / 4 + 4) ++ (S.ccs.mats 0).flatMap cellBytes

/-- The metadata extraction from the isolated first matrix and cutoff is polynomial-time,
uniformly over every input CCS structure. -/
theorem shapeWords_polytime : polytime matrixTape bits shapeWords := by
  refine ⟨{ tm := machine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := Polynomial.C 5 * Polynomial.X^2 + Polynomial.C 25 * Polynomial.X + Polynomial.C 3
            outputsFun := fun S => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (table_time ((S.rows - 10) / 4 + 4) (S.ccs.mats 0))
  refine { steps := run.steps, evals_in_steps := ?_, steps_le_m := ?_ }
  · change (flip bind machine.step)^[run.steps] (some (initList machine ((matrixTape S).map id))) =
      some (haltList machine ((bits (shapeWords S)).map id))
    erw [List.map_id, List.map_id]
    exact run.evals_in_steps
  · simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_pow,
      Polynomial.eval_C, Polynomial.eval_X]
    exact run.steps_le_m

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MatrixReader
