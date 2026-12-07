import ProtogaLattice.Implementation.IVC.Compiler.Cells.Writer
import ProtogaLattice.Proofs.Compiler.Gates.Scan

/-!
# Serializing the metadata matrix in source order
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MetadataWriter

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Work | cols | row | tmp | out deriving DecidableEq
instance : Fintype Work := ⟨{.cols,.row,.tmp,.out},by intro k; cases k <;> decide⟩
abbrev Stack := CellWriter.Stack ⊕ Work
abbrev Reg := RowCompare.Register

inductive Label
  | cols | row | next | rowRev | rowEmit | colCopy | colBack | fields (l : CellWriter.Label)
  | emit (first : Bool) | addRow (l : CompilerCutoff.Label) | rowBack | clearCols | clearRow | finish
  deriving DecidableEq, Fintype

def main : Stack := .inl .main

def writer : Call CellWriter.Stack CellWriter.Label Reg Stack Label Reg where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j i; cases j <;> simp
  label := .fields
  resume := .emit true
  state := id
  localState := id
  local_state := fun _ => rfl

def increment : Call Bool CompilerCutoff.Label (Option Byte) Stack Label Reg where
  stack b := .inr (if b then .row else .tmp)
  localStack
    | .inr .tmp => some false | .inr .row => some true | _ => none
  local_iff := by intro j i; cases j with
                  | inl j => cases i <;> simp
                  | inr j => cases i <;> cases j <;> decide
  label := .addRow
  resume := .rowBack
  state := fun v => (v,none,true)
  localState := Prod.fst
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)
def pop (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .pop k (fun s c => (c,s.2))
def push (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .push k (fun s => s.1.getD 0)
def empty (k : Stack) (again finish : Code Stack Label Reg) : Code Stack Label Reg :=
  pop k (.branch (fun s => s.1.isSome) again finish)

def machine : FinTM2 where
  K := Stack
  k₀ := main
  k₁ := main
  Γ _ := Byte
  Λ := Label
  main := .cols
  σ := Reg
  initialState := RowCompare.init
  m
    | .cols => pop main <| push (.inr .cols) <| .branch (fun s => s.1 == some 44) (jump .row) (jump .cols)
    | .row => pop main <| .branch (fun s => s.1 == some 44) (jump .next) (push (.inr .row) (jump .row))
    | .next => .peek main (fun s c => (c,s.2)) <| .branch (fun s => s.1.isSome) (jump .rowRev) (jump .clearCols)
    | .rowRev => empty (.inr .row) (push (.inr .tmp) (jump .rowRev)) (jump .rowEmit)
    | .rowEmit => empty (.inr .tmp) (push (.inr .row) (push (.inr .out) (jump .rowEmit)))
      (.push (.inr .out) (fun _ => 44) (jump .colCopy))
    | .colCopy => empty (.inr .cols) (push main (push (.inr .tmp) (jump .colCopy))) (jump .colBack)
    | .colBack => empty (.inr .tmp) (push (.inr .cols) (jump .colBack)) (jump (.fields (.field false)))
    | .fields l => writer.code (CellWriter.machine.m l)
    | .emit first => pop main <| push (.inr .out) <| .branch (fun s => s.1 == some 44)
      (jump (if first then .emit false else .addRow (CompilerCutoff.carry 1))) (jump (.emit first))
    | .addRow l => increment.code (CompilerCutoff.machine.m l)
    | .rowBack => empty (.inr .tmp) (push (.inr .row) (jump .rowBack)) (jump .next)
    | .clearCols => empty (.inr .cols) (jump .clearCols) (jump .clearRow)
    | .clearRow => empty (.inr .row) (jump .clearRow) (jump .finish)
    | .finish => empty (.inr .out) (push main (jump .finish)) (.load (fun _ => RowCompare.init) .halt)

def mem (xs cols row tmp out : List Byte) : Stack → List Byte
  | .inl .main => xs | .inl _ => []
  | .inr .cols => cols | .inr .row => row | .inr .tmp => tmp | .inr .out => out
def cfg (l : Label) (xs cols row tmp out : List Byte) : machine.Cfg := ⟨some l,RowCompare.init,mem xs cols row tmp out⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ m ≤ n, Steps m a b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) :
    Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,p⟩ := h; obtain ⟨k,hk,q⟩ := j
  refine ⟨i+k,by omega,?_⟩
  unfold Steps; rw [Nat.add_comm,Function.iterate_add_apply,p,q]

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h; exact ⟨i,hi.trans hn,run⟩

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

macro "table_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,pop,push,empty,cfg,mem,Function.update,main,
      RowCompare.init,haltList, *]
   try rfl
   try (congr 2; funext k; cases k with
                       | inl k => cases k <;> rfl
                       | inr k => cases k <;> rfl)))

inductive Field | cols | row | first | second deriving DecidableEq
def Field.start : Field → Label | .cols => .cols | .row => .row | .first => .emit true | .second => .emit false
def Field.after : Field → Label
  | .cols => .row | .row => .next | .first => .emit false | .second => .addRow (CompilerCutoff.carry 1)

theorem field (f : Field) (ds tail cols row out : List Byte) (h : 44 ∉ ds) :
    Steps (ds.length+1) (cfg f.start (ds ++ 44::tail) cols row [] out)
      (cfg f.after tail (if f = .cols then 44::ds.reverse ++ cols else cols)
       (if f = .row then ds.reverse ++ row else row) []
       (if f = .first ∨ f = .second then 44::ds.reverse ++ out else out)) := by
  induction ds generalizing cols row out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases f <;> simp only [Field.start,Field.after] <;> table_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => h (by simp [eq]))
    have hh : 44 ∉ ds := fun hd => h (List.mem_cons_of_mem d hd)
    apply step_then (b := cfg f.start (ds ++ 44::tail) (if f = .cols then d::cols else cols)
      (if f = .row then d::row else row) [] (if f = .first ∨ f = .second then d::out else out))
    · cases f <;> simp only [Field.start] <;> table_step
    · cases f <;> simpa [List.append_assoc] using ih _ _ _ hh

theorem field_word (f : Field) (n : ℕ) (tail cols row out : List Byte) :
    Steps (word n).length (cfg f.start (word n ++ tail) cols row [] out)
      (cfg f.after tail (if f = .cols then (word n).reverse ++ cols else cols)
       (if f = .row then (digits n).reverse ++ row else row) []
       (if f = .first ∨ f = .second then (word n).reverse ++ out else out)) := by
  simpa [word,List.append_assoc] using field f (digits n) tail cols row out (CellReader.comma_not_mem n)

theorem rowRev (xs cols row tmp out : List Byte) :
    Steps (row.length+1) (cfg .rowRev xs cols row tmp out)
      (cfg .rowEmit xs cols [] (row.reverse ++ tmp) out) := by
  induction row generalizing tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d row ih =>
    apply step_then (b := cfg .rowRev xs cols row (d::tmp) out)
    · table_step
    · simpa [List.append_assoc] using ih (d::tmp)

theorem rowEmit (xs cols row tmp out : List Byte) :
    Steps (tmp.length+1) (cfg .rowEmit xs cols row tmp out)
      (cfg .colCopy xs cols (tmp.reverse ++ row) [] (44 :: (tmp.reverse ++ out))) := by
  induction tmp generalizing row out with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d tmp ih =>
    apply step_then (b := cfg .rowEmit xs cols (d::row) tmp (d::out))
    · table_step
    · simpa [List.append_assoc] using ih (d::row) (d::out)

theorem colCopy (xs cols row tmp out : List Byte) :
    Steps (cols.length+1) (cfg .colCopy xs cols row tmp out)
      (cfg .colBack (cols.reverse ++ xs) [] row (cols.reverse ++ tmp) out) := by
  induction cols generalizing xs tmp with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d cols ih =>
    apply step_then (b := cfg .colCopy (d::xs) cols row (d::tmp) out)
    · table_step
    · simpa [List.append_assoc] using ih (d::xs) (d::tmp)

theorem colBack (xs cols row tmp out : List Byte) :
    Steps (tmp.length+1) (cfg .colBack xs cols row tmp out)
      (cfg (.fields (.field false)) xs (tmp.reverse ++ cols) row [] out) := by
  induction tmp generalizing cols with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d tmp ih =>
    apply step_then (b := cfg .colBack xs (d::cols) row tmp out)
    · table_step
    · simpa [List.append_assoc] using ih (d::cols)

theorem rowBack (xs cols row tmp out : List Byte) :
    Steps (tmp.length+1) (cfg .rowBack xs cols row tmp out)
      (cfg .next xs cols (tmp.reverse ++ row) [] out) := by
  induction tmp generalizing row with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d tmp ih =>
    apply step_then (b := cfg .rowBack xs cols (d::row) tmp out)
    · table_step
    · simpa [List.append_assoc] using ih (d::row)

theorem clearCols (xs cols row tmp out : List Byte) :
    Steps (cols.length+1) (cfg .clearCols xs cols row tmp out)
      (cfg .clearRow xs [] row tmp out) := by
  induction cols with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d cols ih =>
    apply step_then (b := cfg .clearCols xs cols row tmp out)
    · table_step
    · exact ih

theorem clearRow (xs cols row tmp out : List Byte) :
    Steps (row.length+1) (cfg .clearRow xs cols row tmp out)
      (cfg .finish xs cols [] tmp out) := by
  induction row with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d row ih =>
    apply step_then (b := cfg .clearRow xs cols row tmp out)
    · table_step
    · exact ih

theorem flush (xs out : List Byte) : Steps (out.length+1) (cfg .finish xs [] [] [] out)
    (haltList machine (out.reverse ++ xs)) := by
  induction out generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); table_step
  | cons d out ih =>
    apply step_then (b := cfg .finish (d::xs) [] [] [] out)
    · table_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem fields (cols x : ℕ) (tail cut row out : List Byte) :
    Within (4*(word cols).length+4*(word x).length+4)
      (cfg (.fields (.field false)) (bits [cols,x] ++ tail) cut row [] out)
      (cfg (.emit true) (bits (CellWriter.fields cols x) ++ tail) cut row [] out) := by
  obtain ⟨run⟩ := CellWriter.fields_time cols x tail
  refine ⟨run.steps,run.steps_le_m,?_⟩
  have first (xs : List Byte) : writer.config (mem [] cut row [] out) (initList CellWriter.machine xs) =
      cfg (.fields (.field false)) xs cut row [] out := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have last (xs : List Byte) : writer.config (mem [] cut row [] out) (haltList CellWriter.machine xs) =
      cfg (.emit true) xs cut row [] out := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have call := writer.run (mem [] cut row [] out) CellWriter.machine.m machine.m (fun _ => rfl)
    run.steps run.evals_in_steps
  erw [first,last] at call
  exact call

theorem bump (row : ℕ) (xs cut out : List Byte) :
    Within ((digits row).length+(digits (row+1)).length+2)
      (cfg (.addRow (CompilerCutoff.carry 1)) xs cut (digits row).reverse [] out)
      (cfg .next xs cut (digits (row+1)).reverse [] out) := by
  have sub := CompilerCutoff.carry_steps (digits row).reverse [] 1 none
  rw [CompilerCutoff.add_bits_digits,List.append_nil] at sub
  have run := increment.run (mem xs cut [] [] out) CompilerCutoff.machine.m machine.m (fun _ => rfl) _ sub
  have first : increment.config (mem xs cut [] [] out)
      (CompilerCutoff.cfg (CompilerCutoff.carry 1) none [] (digits row).reverse) =
      cfg (.addRow (CompilerCutoff.carry 1)) xs cut (digits row).reverse [] out := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  have stop : increment.config (mem xs cut [] [] out)
      (haltList CompilerCutoff.machine (digits (row+1))) = cfg .rowBack xs cut [] (digits (row+1)) out := by
    unfold Call.config cfg; congr 1; funext j; cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  erw [first,stop] at run
  have back := rowBack xs cut [] (digits (row+1)) out
  simp only [List.append_nil] at back
  exact ((Steps.within run).add back.within).mono (by simp; omega)

theorem prepare (cols row x : ℕ) (tail out : List Byte) :
    Within (2*(word cols).length+2*(digits row).length+5)
      (cfg .next (word x ++ tail) (word cols).reverse (digits row).reverse [] out)
      (cfg (.fields (.field false)) (bits [cols,x] ++ tail) (word cols).reverse (digits row).reverse []
        ((word row).reverse ++ out)) := by
  let xs := word x ++ tail
  let cut := (word cols).reverse
  let ds := digits row
  have enter : Steps 1 (cfg .next xs cut ds.reverse [] out) (cfg .rowRev xs cut ds.reverse [] out) := by
    have nonempty : xs ≠ [] := by simp [xs,word]
    apply step_then (j := (rfl : Steps 0 _ _))
    cases h : xs with
    | nil => contradiction
    | cons d ds => table_step
  have a := rowRev xs cut ds.reverse [] out
  have b := rowEmit xs cut [] ds out
  simp only [List.reverse_reverse,List.append_nil] at a b
  have outset : (word row).reverse ++ out = 44::ds.reverse ++ out := by simp [word,ds]
  rw [outset]
  have c := colCopy xs (word cols).reverse ds.reverse [] (44::ds.reverse ++ out)
  simp only [List.reverse_reverse,List.append_nil] at c
  have d := colBack (word cols ++ xs) [] ds.reverse (word cols) (44::ds.reverse ++ out)
  simp only [List.append_nil] at d
  rw [MatrixReader.bits_two,List.append_assoc]
  apply ((((enter.within.add a.within).add b.within).add c.within).add d.within).mono
  simp [ds]; omega

theorem emit_fields (a b : ℕ) (xs cut row out : List Byte) :
    Steps (bits [a,b]).length (cfg (.emit true) (bits [a,b] ++ xs) cut row [] out)
      (cfg (.addRow (CompilerCutoff.carry 1)) xs cut row [] ((bits [a,b]).reverse ++ out)) := by
  have one := field_word .first a (word b ++ xs) cut row out
  have two := field_word .second b xs cut row ((word a).reverse ++ out)
  simp only [Field.start,Field.after,reduceCtorEq,ite_false,ite_true,true_or,or_true] at one two
  rw [MatrixReader.bits_two,List.length_append,List.reverse_append,List.append_assoc,List.append_assoc]
  unfold Steps at one two ⊢
  rw [Nat.add_comm,Function.iterate_add_apply,one,two]

def item (cols row x : ℕ) := word row ++ bits (CellWriter.fields cols x)

theorem one (cols row x : ℕ) (tail out : List Byte) :
    Within (12*((word cols).length+(word row).length+(word x).length)+30)
      (cfg .next (word x ++ tail) (word cols).reverse (digits row).reverse [] out)
      (cfg .next tail (word cols).reverse (digits (row+1)).reverse [] ((item cols row x).reverse ++ out)) := by
  have front := prepare cols row x tail out
  have body := fields cols x tail (word cols).reverse (digits row).reverse ((word row).reverse ++ out)
  have pair : ∃ a b, CellWriter.fields cols x = [a,b] ∧
      (bits [a,b]).length = (word x).length + 2 := by
    by_cases h : x < cols
    · exact ⟨x,1,by simp [CellWriter.fields,h],by rw [MatrixReader.bits_two,List.length_append]; rfl⟩
    · exact ⟨0,x,by simp [CellWriter.fields,h],by rw [MatrixReader.bits_two,List.length_append,Nat.add_comm]; rfl⟩
  obtain ⟨a,b,eq,sz⟩ := pair
  rw [eq] at body
  have emit := emit_fields a b tail (word cols).reverse (digits row).reverse ((word row).reverse ++ out)
  have inc := bump row tail (word cols).reverse ((bits [a,b]).reverse ++ ((word row).reverse ++ out))
  simp only [item,eq,List.reverse_append,List.append_assoc]
  apply (((front.add body).add emit.within).add inc).mono
  have next := GateScan.digits_succ_length row
  rw [sz]; simp only [word_length]; omega

def table (cols row : ℕ) : List ℕ → List Byte
  | [] => []
  | x::ws => item cols row x ++ table cols (row+1) ws

theorem item_length (cols row x : ℕ) : (item cols row x).length = (word row).length + (word x).length + 2 := by
  have a : (word 0).length = 2 := rfl
  have b : (word 1).length = 2 := rfl
  by_cases h : x < cols <;> simp [item,CellWriter.fields,h,MatrixReader.bits_two,a,b] <;> omega

theorem scan (cols row : ℕ) (ws : List ℕ) (out : List Byte) (N : ℕ)
    (width : (word cols).length+(word row).length+(bits ws).length ≤ N) :
    Within (ws.length*(12*N+30)) (cfg .next (bits ws) (word cols).reverse (digits row).reverse [] out)
      (cfg .next [] (word cols).reverse (digits (row+ws.length)).reverse [] ((table cols row ws).reverse ++ out)) ∧
    (table cols row ws).length ≤ ws.length*(N+2) ∧ (digits (row+ws.length)).length ≤ N := by
  induction ws generalizing row out with
  | nil => exact ⟨⟨0,by simp,by rfl⟩,by simp [table],by simpa using (show (digits row).length ≤ N by simp [word_length] at width; omega)⟩
  | cons x ws ih =>
    have eq : bits (x::ws) = word x ++ bits ws := rfl
    rw [eq,List.length_append] at width
    have next := GateScan.digits_succ_length row
    have width' : (word cols).length+(word (row+1)).length+(bits ws).length ≤ N := by
      simp only [word_length] at width ⊢; omega
    obtain ⟨tail,len,endRow⟩ := ih (row+1) ((item cols row x).reverse ++ out) width'
    have head := one cols row x (bits ws) out
    have run := head.add tail
    have add : row+(x::ws).length = row+1+ws.length := by simp; omega
    rw [eq,add]
    simp only [table,List.reverse_append,List.append_assoc,List.length_cons,List.length_append,Nat.add_mul,Nat.one_mul]
    refine ⟨run.mono (by omega),?_,endRow⟩
    rw [item_length]; omega

theorem table_time (cols row : ℕ) (ws : List ℕ) :
    let tape := bits (cols::row::ws)
    Nonempty (TM2OutputsInTime machine tape (some (table cols row ws)) (15*tape.length^2+40*tape.length+6)) := by
  let tape := bits (cols::row::ws)
  have eq : tape = word cols ++ (word row ++ bits ws) := rfl
  have first := field_word .cols cols (word row ++ bits ws) [] [] []
  have second := field_word .row row (bits ws) (word cols).reverse [] []
  simp only [Field.start,Field.after,reduceCtorEq,ite_true,ite_false,or_false,List.append_nil] at first second
  have width : (word cols).length+(word row).length+(bits ws).length ≤ tape.length := by rw [eq]; simp; omega
  obtain ⟨run,bound,last⟩ := scan cols row ws [] tape.length width
  simp only [List.append_nil] at run
  let colRev := (word cols).reverse
  let lastRev := (digits (row+ws.length)).reverse
  let outRev := (table cols row ws).reverse
  have exit : Steps 1 (cfg .next [] colRev lastRev [] outRev) (cfg .clearCols [] colRev lastRev [] outRev) := by
    apply step_then (j := (rfl : Steps 0 _ _)); table_step
  have close := (clearCols [] colRev lastRev [] outRev).within.add (clearRow [] [] lastRev [] outRev).within
  have flush := flush [] outRev
  simp only [outRev,List.reverse_reverse,List.append_nil] at flush
  have done := (((((first.within.add second.within).add run).add exit.within).add close).add flush.within)
  obtain ⟨m,hi,steps⟩ := done
  have init : initList machine tape = cfg .cols (word cols ++ (word row ++ bits ws)) [] [] [] [] := by
    rw [eq]; unfold initList cfg; congr 1; funext k; cases k with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  refine ⟨{steps := m,evals_in_steps := init ▸ steps,steps_le_m := ?_}⟩
  change m ≤ 15*tape.length^2+40*tape.length+6
  have count : ws.length ≤ tape.length := (ShapeMatrix.count_le_bits ws).trans (by omega)
  have mul := Nat.mul_le_mul_right (12*tape.length+30) count
  have mul' := Nat.mul_le_mul_right (tape.length+2) count
  simp only [colRev,lastRev,List.length_reverse] at hi
  nlinarith

theorem table_indexed (cols row : ℕ) (ws : List ℕ) :
    table cols row ws = (List.ofFn (fun i : Fin ws.length => item cols (row+i.val) ws[i])).flatten := by
  induction ws generalizing row with
  | nil => rfl
  | cons x ws ih =>
    simp [table,List.ofFn_succ,ih,Nat.add_right_comm,Nat.add_assoc]

theorem table_source (p : Source) :
    table (columns p.val) (start p.val) p.val.words =
      (List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes := by
  rw [table_indexed,List.flatMap_def,List.map_ofFn]
  congr 2
  funext i
  rw [item,CellWriter.source_fields,MatrixReader.bits_two]
  simp [MatrixReader.cellBytes,wordCell,List.append_assoc]

/-- Starting with the column dimension, first metadata row and the source program’s original
words, emit all sparse entries appended to matrix A in the canonical structure encoding. -/
theorem metadata_time (p : Source) :
    let tape := bits (columns p.val :: start p.val :: p.val.words)
    Nonempty (TM2OutputsInTime machine tape (some ((List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes))
      (15*tape.length^2+40*tape.length+6)) := by
  exact table_source p ▸ table_time (columns p.val) (start p.val) p.val.words

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.MetadataWriter
