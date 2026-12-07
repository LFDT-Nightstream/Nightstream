import ProtogaLattice.Proofs.Compiler.Metadata.Writer
import ProtogaLattice.Proofs.Compiler.Rows.Sparse

/-!
# Deriving metadata dimensions and rows from a serialized source program
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WriterHeader

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Work | cols | row | tmp | saved deriving DecidableEq
instance : Fintype Work := ⟨{.cols,.row,.tmp,.saved},by intro k; cases k <;> decide⟩
abbrev Stack := Option Bool ⊕ Work
def main : Stack := .inl none

inductive Stage | column | rowFirst | rowSecond deriving DecidableEq
instance : Fintype Stage := ⟨{.column,.rowFirst,.rowSecond},by intro k; cases k <;> decide⟩
def Stage.target : Stage → Work | .column => .cols | _ => .row
def Stage.amount : Stage → Fin 3 | .column => 1 | _ => 2

inductive Label
  | advice | count | restoreCount | unary (l : RecordCount.Lab) | nine | loop
  | increment (s : Stage) (l : CompilerCutoff.Label) | restore (s : Stage)
  | source | prependRow | prependCols
  deriving DecidableEq, Fintype

def Stage.begin (s : Stage) : Label := .increment s (CompilerCutoff.carry s.amount)
def Stage.after : Stage → Label | .column => .loop | .rowFirst => Stage.rowSecond.begin | .rowSecond => .source

def inc (s : Stage) : Call Bool CompilerCutoff.Label (Option Byte) Stack Label (Option Byte) where
  stack b := .inr (if b then s.target else .tmp)
  localStack
    | .inr .tmp => some false
    | .inr k => if k = s.target then some true else none
    | _ => none
  local_iff := by intro j i; cases j with
                  | inl j => cases i <;> simp
                  | inr j => cases s <;> cases i <;> cases j <;> decide
  label := .increment s
  resume := .restore s
  state := id
  localState := id
  local_state := fun _ => rfl

def counter : Call (Option Bool) RecordCount.Lab (Option Byte) Stack Label (Option Byte) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .unary
  resume := .nine
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label (Option Byte) := .load (fun _ => none) (.goto fun _ => l)
def push (k : Stack) : Code Stack Label (Option Byte) → Code Stack Label (Option Byte) := .push k (·.getD 0)
def move (k : Stack) (again stop : Code Stack Label (Option Byte)) : Code Stack Label (Option Byte) :=
  .pop k (fun _ x => x) (.branch Option.isSome again stop)

def zeros : ℕ → Code Stack Label (Option Byte) → Code Stack Label (Option Byte)
  | 0, next => next
  | n+1, next => .push main (fun _ => 0) (zeros n next)

def machine : FinTM2 where
  K := Stack
  k₀ := main
  k₁ := main
  Γ _ := Byte
  Λ := Label
  main := .advice
  σ := Option Byte
  initialState := none
  m
    | .advice => .pop main (fun _ x => x) <| push (.inr .saved) <| .branch (· == some 44)
      (jump .count) (push (.inr .cols) (jump .advice))
    | .count => .pop main (fun _ x => x) <| push (.inr .saved) <| push (.inr .tmp) <| .branch (· == some 44)
      (jump .restoreCount) (push (.inr .row) (jump .count))
    | .restoreCount => move (.inr .tmp) (push main (jump .restoreCount)) (jump (.unary (false,false)))
    | .unary l => counter.code (RecordCount.machine.m l)
    | .nine => zeros 9 (jump .loop)
    | .loop => .pop main (fun _ x => x) (.branch (· == some 1) (jump Stage.rowFirst.begin) (jump Stage.column.begin))
    | .increment s l => (inc s).code (CompilerCutoff.machine.m l)
    | .restore s => move (.inr .tmp) (push (.inr s.target) (jump (.restore s))) (jump s.after)
    | .source => move (.inr .saved) (push main (jump .source)) (.push main (fun _ => 44) (jump .prependRow))
    | .prependRow => move (.inr .row) (push main (jump .prependRow)) (.push main (fun _ => 44) (jump .prependCols))
    | .prependCols => move (.inr .cols) (push main (jump .prependCols)) (.load (fun _ => none) .halt)

def mem (xs col row tmp saved : List Byte) : Stack → List Byte
  | .inl none => xs | .inl (some _) => []
  | .inr .cols => col | .inr .row => row | .inr .tmp => tmp | .inr .saved => saved
def cfg (l : Label) (xs col row tmp saved : List Byte) : machine.Cfg := ⟨some l,none,mem xs col row tmp saved⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : machine.Cfg) : Prop := ∃ k ≤ n, Steps k a b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) :
    Steps (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]

theorem Within.add {a b c : machine.Cfg} {m n : ℕ} (h : Within m a b) (j : Within n b c) :
    Within (m+n) a c := by
  obtain ⟨i,hi,p⟩ := h; obtain ⟨k,hk,q⟩ := j
  refine ⟨i+k,by omega,?_⟩; unfold Steps; rw [Nat.add_comm,Function.iterate_add_apply,p,q]

theorem Within.mono {a b : machine.Cfg} {m n : ℕ} (h : Within m a b) (hn : m ≤ n) : Within n a b := by
  obtain ⟨i,hi,run⟩ := h; exact ⟨i,hi.trans hn,run⟩

theorem Steps.within {a b : machine.Cfg} {n : ℕ} (h : Steps n a b) : Within n a b := ⟨n,le_rfl,h⟩

macro "header_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,push,move,zeros,cfg,mem,Function.update,main,
      Stage.target,haltList, *]
   try rfl
   try (congr 2; funext k; cases k with
                       | inl k => cases k <;> rfl
                       | inr k => cases k <;> rfl)))

theorem field (count : Bool) (ds tail col row tmp saved : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (if count then .count else .advice) (ds ++ 44::tail) col row tmp saved)
      (cfg (if count then .restoreCount else .count) tail
        (if count then col else ds.reverse ++ col) (if count then ds.reverse ++ row else row)
        (if count then 44::ds.reverse ++ tmp else tmp) (44::ds.reverse ++ saved)) := by
  induction ds generalizing col row tmp saved with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases count <;> header_step
  | cons d ds ih =>
    have hd : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun h => safe (List.mem_cons_of_mem d h)
    apply step_then (b := cfg (if count then .count else .advice) (ds ++ 44::tail)
      (if count then col else d::col) (if count then d::row else row) (if count then d::tmp else tmp) (d::saved))
    · cases count <;> header_step
    · cases count <;> simpa [List.append_assoc] using ih _ _ _ _ hs

theorem restore_count (xs col row tmp saved : List Byte) :
    Steps (tmp.length+1) (cfg .restoreCount xs col row tmp saved) (cfg (.unary (false,false)) (tmp.reverse ++ xs) col row [] saved) := by
  induction tmp generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); header_step
  | cons d tmp ih =>
    apply step_then (b := cfg .restoreCount (d::xs) col row tmp saved)
    · header_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem counted (count : ℕ) (tail col row saved : List Byte) :
    Within ((digits count).length*(3*count+4)+count+2) (cfg (.unary (false,false)) (word count ++ tail) col row [] saved)
      (cfg .nine (List.replicate count 0 ++ 1::tail) col row [] saved) := by
  obtain ⟨r⟩ := RecordCount.read_count count tail
  refine ⟨r.steps,r.steps_le_m,?_⟩
  have start (xs : List Byte) : counter.config (mem [] col row [] saved) (initList RecordCount.machine xs) =
      cfg (.unary (false,false)) xs col row [] saved := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have last (xs : List Byte) : counter.config (mem [] col row [] saved) (haltList RecordCount.machine xs) =
      cfg .nine xs col row [] saved := by
    unfold Call.config cfg; congr 1; funext k; cases k with
    | inl j => cases j <;> rfl
    | inr j => cases j <;> rfl
  have call := counter.run (mem [] col row [] saved) RecordCount.machine.m machine.m (fun _ => rfl) _ r.evals_in_steps
  erw [start,last] at call
  have eq : bits [count] = word count := List.append_nil _
  rw [← eq]; exact call

theorem restore (s : Stage) (xs col row tmp saved : List Byte) :
    Steps (tmp.length+1) (cfg (.restore s) xs col row tmp saved)
      (cfg s.after xs (if s = .column then tmp.reverse ++ col else col)
        (if s = .column then row else tmp.reverse ++ row) [] saved) := by
  induction tmp generalizing col row with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases s <;> header_step
  | cons d tmp ih =>
    apply step_then (b := cfg (.restore s) xs (if s = .column then d::col else col)
      (if s = .column then row else d::row) tmp saved)
    · cases s <;> header_step
    · cases s <;> simpa [List.append_assoc] using ih _ _

theorem increment (s : Stage) (n : ℕ) (xs other saved : List Byte) :
    Within ((digits n).length+(digits (n+s.amount.val)).length+2)
      (cfg s.begin xs (if s = .column then (digits n).reverse else other)
        (if s = .column then other else (digits n).reverse) [] saved)
      (cfg s.after xs (if s = .column then (digits (n+s.amount.val)).reverse else other)
        (if s = .column then other else (digits (n+s.amount.val)).reverse) [] saved) := by
  have sub := CompilerCutoff.carry_steps (digits n).reverse [] s.amount none
  rw [CompilerCutoff.add_bits_digits,List.append_nil] at sub
  let col := if s = .column then [] else other
  let row := if s = .column then other else []
  have run := (inc s).run (mem xs col row [] saved) CompilerCutoff.machine.m machine.m (fun _ => rfl) _ sub
  have first : (inc s).config (mem xs col row [] saved)
      (CompilerCutoff.cfg (CompilerCutoff.carry s.amount) none [] (digits n).reverse) =
      cfg s.begin xs (if s = .column then (digits n).reverse else other)
        (if s = .column then other else (digits n).reverse) [] saved := by
    cases s <;> unfold Call.config cfg <;> congr 1 <;> funext j <;> cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  have stop : (inc s).config (mem xs col row [] saved) (haltList CompilerCutoff.machine (digits (n+s.amount.val))) =
      cfg (.restore s) xs col row (digits (n+s.amount.val)) saved := by
    cases s <;> unfold Call.config cfg <;> congr 1 <;> funext j <;> cases j with
    | inl i => cases i <;> rfl
    | inr i => cases i <;> rfl
  erw [first,stop] at run
  have back := restore s xs col row (digits (n+s.amount.val)) saved
  cases s <;> simp only [col,row,ite_true,ite_false,reduceCtorEq,List.append_nil] at back ⊢ <;>
    exact ((Steps.within run).add back.within).mono (by simp; omega)

theorem scan (n advice : ℕ) (tail row saved : List Byte) (N : ℕ) (width : (digits advice).length+n ≤ N) :
    Within (n*(2*N+3)+1) (cfg .loop (List.replicate n 0 ++ 1::tail) (digits advice).reverse row [] saved)
      (cfg Stage.rowFirst.begin tail (digits (advice+n)).reverse row [] saved) := by
  induction n generalizing advice with
  | zero =>
    simp only [Nat.zero_mul,Nat.zero_add,Nat.add_zero,List.replicate_zero,List.nil_append]
    apply Steps.within
    apply step_then (j := (rfl : Steps 0 _ _)); header_step
  | succ n ih =>
    let rest := List.replicate n (0 : Byte) ++ 1::tail
    have enter : Steps 1 (cfg .loop (List.replicate (n+1) 0 ++ 1::tail) (digits advice).reverse row [] saved)
        (cfg Stage.column.begin rest (digits advice).reverse row [] saved) := by
      apply step_then (j := (rfl : Steps 0 _ _)); simp only [List.replicate_succ,List.cons_append,rest]; header_step
    have inc := increment .column advice rest row saved
    have ds := GateScan.digits_succ_length advice
    have recur := ih (advice+1) (by omega)
    simp only [Stage.after,Stage.amount,ite_true,Fin.val_one] at inc
    have eq : advice+(n+1) = advice+1+n := by omega
    rw [eq]
    apply ((enter.within.add inc).add recur).mono
    rw [Nat.add_mul]; omega

theorem source (xs col row saved : List Byte) :
    Steps (saved.length+1) (cfg .source xs col row [] saved) (cfg .prependRow (44::saved.reverse ++ xs) col row [] []) := by
  induction saved generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); header_step
  | cons d saved ih =>
    apply step_then (b := cfg .source (d::xs) col row [] saved)
    · header_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem prepend_row (xs col row : List Byte) :
    Steps (row.length+1) (cfg .prependRow xs col row [] []) (cfg .prependCols (44::row.reverse ++ xs) col [] [] []) := by
  induction row generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); header_step
  | cons d row ih =>
    apply step_then (b := cfg .prependRow (d::xs) col row [] [])
    · header_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem prepend_cols (xs col : List Byte) :
    Steps (col.length+1) (cfg .prependCols xs col [] [] []) (haltList machine (col.reverse ++ xs)) := by
  induction col generalizing xs with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); header_step
  | cons d col ih =>
    apply step_then (b := cfg .prependCols (d::xs) col [] [] [])
    · header_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem digits_add_length (n k : ℕ) : (digits (n+k)).length ≤ (digits n).length+k := by
  induction k with
  | zero => simp
  | succ k ih =>
    have h := GateScan.digits_succ_length (n+k)
    rw [← Nat.add_assoc]; omega

/-- The gate count costs at most the source size on the canonical encoder domain. Advice
and the derived dimensions remain binary even when the declared advice count is large. -/
theorem header_time (adv count : ℕ) (tail : List Byte)
    (bounded : count ≤ (word adv ++ (word count ++ tail)).length) :
    let tape := word adv ++ (word count ++ tail)
    Nonempty (TM2OutputsInTime machine tape
      (some (word (9+(adv+count)) ++ (word (count+4) ++ tape))) (20*tape.length^2+200*tape.length+400)) := by
  let tape := word adv ++ (word count ++ tail)
  let saved := (word count).reverse ++ (word adv).reverse
  let col := (digits adv).reverse
  let row := (digits count).reverse
  let finalCol := (digits (adv+(count+9))).reverse
  let finalRow := (digits (count+4)).reverse
  have a : Steps (word adv).length (cfg .advice tape [] [] [] [])
      (cfg .count (word count ++ tail) col [] [] (word adv).reverse) := by
    simpa [tape,word,col,List.append_assoc] using field false (digits adv) (word count ++ tail) [] [] [] []
      (CellReader.comma_not_mem adv)
  have b : Steps (word count).length (cfg .count (word count ++ tail) col [] [] (word adv).reverse)
      (cfg .restoreCount tail col row (word count).reverse saved) := by
    simpa [word,row,saved,List.append_assoc] using field true (digits count) tail col [] [] (word adv).reverse
      (CellReader.comma_not_mem count)
  have c := restore_count tail col row (word count).reverse saved
  simp only [List.reverse_reverse] at c
  have d := counted count tail col row saved
  have nine : Steps 1 (cfg .nine (List.replicate count 0 ++ 1::tail) col row [] saved)
      (cfg .loop (List.replicate (count+9) 0 ++ 1::tail) col row [] saved) := by
    apply step_then (j := (rfl : Steps 0 _ _)); rw [Nat.add_comm count 9,List.replicate_add,List.append_assoc]
    header_step
  have advLen : (digits adv).length ≤ tape.length := by simp [tape,word_length]; omega
  have cntLen : (digits count).length ≤ tape.length := by simp [tape,word_length]; omega
  change count ≤ tape.length at bounded
  have walk := scan (count+9) adv tail row saved (2*tape.length+9) (by omega)
  have r₁ := increment .rowFirst count tail finalCol saved
  have r₂ := increment .rowSecond (count+2) tail finalCol saved
  simp only [Stage.after,Stage.amount,reduceCtorEq,ite_false] at r₁ r₂
  change Within _ (cfg Stage.rowSecond.begin tail finalCol (digits (count+2)).reverse [] saved)
    (cfg .source tail finalCol finalRow [] saved) at r₂
  have start := ((((((a.within.add b.within).add c.within).add d).add nine.within).add walk).add r₁).add r₂
  have last := source tail finalCol finalRow saved
  have back : saved.reverse ++ tail = tape := by simp [saved,tape,List.append_assoc]
  simp only [List.cons_append,back] at last
  have rowBack := prepend_row (44::tape) finalCol finalRow
  have colBack := prepend_cols (44 :: (digits (count+4) ++ 44::tape)) finalCol
  simp only [finalRow,List.reverse_reverse,List.cons_append] at rowBack
  simp only [finalCol,List.reverse_reverse] at colBack
  obtain ⟨m,hi,run⟩ := (((start.add last.within).add rowBack.within).add colBack.within)
  have init : initList machine tape = cfg .advice tape [] [] [] [] := by
    unfold initList cfg; congr 1; funext k; cases k with
    | inl k => cases k <;> rfl
    | inr k => cases k <;> rfl
  refine ⟨{steps := m,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · rw [init]
    change Steps m _ (haltList machine (word (9+(adv+count)) ++ (word (count+4) ++ tape)))
    simpa [word,List.append_assoc,show adv+(count+9) = 9+(adv+count) by omega] using run
  · have finalColLen := digits_add_length adv (count+9)
    have r₂len := digits_add_length count 2
    have r₄len := digits_add_length count 4
    have size := Nat.mul_le_mul cntLen (show 3*count+4 ≤ 3*tape.length+4 by omega)
    have walkSize := Nat.mul_le_mul_right (2*(2*tape.length+9)+3) (show count+9 ≤ tape.length+9 by omega)
    change m ≤ 20*tape.length^2+200*tape.length+400
    change m ≤
      (word adv).length + (word count).length + ((word count).reverse.length+1) +
      ((digits count).length*(3*count+4)+count+2) + 1 + ((count+9)*(2*(2*tape.length+9)+3)+1) +
      ((digits count).length+(digits (count+2)).length+2) +
      ((digits (count+2)).length+(digits (count+4)).length+2) + (saved.length+1) +
      (finalRow.length+1) + (finalCol.length+1) at hi
    simp only [saved,finalRow,finalCol,List.length_reverse,List.length_append,word_length] at hi
    nlinarith

def program : Protocols.IVC.BytePipeline.Program Stack Label (Option Byte) := ⟨main,.advice,none,machine.m⟩

theorem header_run : program.Computes (fun p : Source => bits p.val.words)
    (fun p => bits (columns p.val :: start p.val :: p.val.words)) := by
  refine ⟨Polynomial.C 20*Polynomial.X^2+Polynomial.C 200*Polynomial.X+Polynomial.C 400,fun p => ?_⟩
  let tail := bits (p.val.gates.flatMap Gate.words ++ List.ofFn p.val.outputs)
  have inp : bits p.val.words = word p.val.advice ++ (word p.val.gates.length ++ tail) := rfl
  have fit := (gates_le_words p.val).trans (words_le_bits p.val.words)
  rw [inp] at fit
  obtain ⟨r⟩ := header_time p.val.advice p.val.gates.length tail fit
  refine ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := ?_}⟩
  simpa only [inp,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X] using r.steps_le_m

def tableProgram : Protocols.IVC.BytePipeline.Program MetadataWriter.Stack MetadataWriter.Label MetadataWriter.Reg :=
  ⟨MetadataWriter.main,.cols,RowCompare.init,MetadataWriter.machine.m⟩

theorem table_run : tableProgram.Computes (fun p : Source => bits (columns p.val :: start p.val :: p.val.words))
    (fun p => (List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes) := by
  refine ⟨Polynomial.C 15*Polynomial.X^2+Polynomial.C 40*Polynomial.X+Polynomial.C 6,fun p => ?_⟩
  obtain ⟨r⟩ := MetadataWriter.metadata_time p
  refine ⟨{steps := r.steps,evals_in_steps := r.evals_in_steps,steps_le_m := ?_}⟩
  simpa only [Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_pow,Polynomial.eval_C,Polynomial.eval_X] using r.steps_le_m

def metadata := Protocols.IVC.BytePipeline.thenRun program tableProgram

/-- The canonical source representation suffices to construct every metadata cell in matrix A,
including the first row index, the column dimension, and all column/coefficient choices. -/
theorem metadata_run : metadata.Computes (fun p : Source => bits p.val.words)
    (fun p => (List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes) :=
  header_run.thenRun _ _ table_run

theorem metadata_polytime : polytime (fun p : Source => bits p.val.words) id
    (fun p => (List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes) := by
  obtain ⟨bound,runs⟩ := metadata_run
  refine ⟨{ tm := metadata.tm
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := bound
            outputsFun := fun p => ?_ }, fun _ => (inferInstance : Finite Byte)⟩
  let run := Classical.choice (runs p)
  refine {steps := run.steps,steps_le_m := run.steps_le_m,evals_in_steps := ?_}
  change (flip bind metadata.tm.step)^[run.steps]
    (some (initList metadata.tm ((bits p.val.words).map id))) =
    some (haltList metadata.tm (((List.ofFn (wordCell p.val)).flatMap MatrixReader.cellBytes).map id))
  erw [List.map_id,List.map_id]
  exact run.evals_in_steps

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.WriterHeader
