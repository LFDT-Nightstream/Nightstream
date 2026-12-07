import ProtogaLattice.Proofs.Compiler.Framing.MatrixReader

/-!
# Writing the binary column and coefficient of one recovered metadata cell
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.CellWriter

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)
open MatrixReader (word)

inductive Stack | main | left | right | payload deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.left,.right,.payload},by intro k; cases k <;> decide⟩
inductive Label | field (value : Bool) | compare (l : Option Bool) | select | emit (large : Bool)
  deriving DecidableEq, Fintype

abbrev Reg := RowCompare.Register

def cmp : Call (Option Bool) (Option Bool) Reg Stack Label Reg where
  stack
    | none => .main | some false => .left | some true => .right
  localStack
    | .main => some none | .left => some (some false) | .right => some (some true) | .payload => none
  local_iff := by intro j k; cases j <;> cases k <;> first | decide | (rename_i b; cases b <;> decide)
  label := .compare
  resume := .select
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)

def wordConst (n : Byte) (next : Code Stack Label Reg) : Code Stack Label Reg :=
  .push .main (fun _ => 44) (.push .main (fun _ => n) next)

def machine : FinTM2 where
  K := Stack
  k₀ := .main
  k₁ := .main
  Γ _ := Byte
  Λ := Label
  main := .field false
  σ := Reg
  initialState := RowCompare.init
  m
    | .field value => .pop .main (fun s x => (x,s.2)) <| .branch (fun s => s.1 == some 44)
      (jump (if value then .compare none else .field true))
      (if value then .push .right (fun s => s.1.getD 0) (.push .payload (fun s => s.1.getD 0) (jump (.field true)))
       else .push .left (fun s => s.1.getD 0) (jump (.field false)))
    | .compare l => cmp.code (RowCompare.machine.m l)
    | .select => .pop .main (fun s x => (x,s.2)) <| .branch (fun s => s.1 == some 1)
      (.push .main (fun _ => 44) (jump (.emit true)))
      (wordConst 49 (.push .main (fun _ => 44) (jump (.emit false))))
    | .emit large => .pop .payload (fun s x => (x,s.2)) <| .branch (fun s => s.1.isSome)
      (.push .main (fun s => s.1.getD 0) (jump (.emit large)))
      (if large then wordConst 48 (.load (fun _ => RowCompare.init) .halt) else .load (fun _ => RowCompare.init) .halt)

def mem (xs a b payload : List Byte) : Stack → List Byte
  | .main => xs | .left => a | .right => b | .payload => payload
def cfg (l : Label) (xs a b payload : List Byte) : machine.Cfg := ⟨some l,RowCompare.init,mem xs a b payload⟩
abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b

theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b)
    (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]

theorem add {a b c : machine.Cfg} {m n : ℕ} (h : Steps m a b) (j : Steps n b c) : Steps (m+n) a c := by
  unfold Steps at *; rw [Nat.add_comm,Function.iterate_add_apply,h,j]

macro "writer_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,wordConst,cfg,mem,Function.update,RowCompare.init,haltList, *]
   try rfl
   try (congr 2; funext k; cases k <;> rfl)))

theorem field (value : Bool) (ds tail a b payload : List Byte) (safe : 44 ∉ ds) :
    Steps (ds.length+1) (cfg (.field value) (ds ++ 44::tail) a b payload)
      (cfg (if value then .compare none else .field true) tail (if value then a else ds.reverse ++ a)
        (if value then ds.reverse ++ b else b) (if value then ds.reverse ++ payload else payload)) := by
  induction ds generalizing a b payload with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases value <;> writer_step
  | cons d ds ih =>
    have h : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    apply step_then (b := cfg (.field value) (ds ++ 44::tail) (if value then a else d::a)
      (if value then d::b else b) (if value then d::payload else payload))
    · cases value <;> writer_step
    · cases value <;> simpa [List.append_assoc] using ih _ _ _ hs

theorem compare_run (cols x : ℕ) (tail payload : List Byte) :
    Steps (max (digits cols).length (digits x).length+1)
      (cfg (.compare none) tail (digits cols).reverse (digits x).reverse payload)
      (cfg .select ((if cols ≤ x then 1 else 0)::tail) [] [] payload) := by
  have run := RowCompare.compare_rev (digits cols).reverse (digits x).reverse tail RowCompare.init
  have start : cmp.config (mem [] [] [] payload)
      (RowCompare.cfg none RowCompare.init tail (digits cols).reverse (digits x).reverse) =
      cfg (.compare none) tail (digits cols).reverse (digits x).reverse payload := by
    unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have stop (xs : List Byte) : cmp.config (mem [] [] [] payload) (haltList RowCompare.machine xs) =
      cfg .select xs [] [] payload := by unfold Call.config cfg; congr 1; funext k; cases k <;> rfl
  have order : RowCompare.precedes (RowCompare.lowValue (digits cols).reverse)
      (RowCompare.lowValue (digits x).reverse) RowCompare.init.2.2 = decide (cols ≤ x) := by
    rw [RowCompare.lowValue_reverse,RowCompare.lowValue_reverse,binaryValue_digits,binaryValue_digits]
    by_cases h : cols = x <;> simp [RowCompare.precedes,RowCompare.init,h,show cols ≠ x → (cols < x ↔ cols ≤ x) by omega]
  rw [order] at run
  have r := cmp.run (mem [] [] [] payload) RowCompare.machine.m machine.m (fun _ => rfl) _ run
  erw [start,stop] at r
  simp only [List.length_reverse,decide_eq_true_eq] at r
  exact r

theorem emit (large : Bool) (tail payload : List Byte) :
    Steps (payload.length+1) (cfg (.emit large) tail [] [] payload)
      (haltList machine ((if large then word 0 else []) ++ (payload.reverse ++ tail))) := by
  induction payload generalizing tail with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases large <;> writer_step
  | cons d ds ih =>
    apply step_then (b := cfg (.emit large) (d::tail) [] [] ds)
    · writer_step
    · simpa [List.append_assoc] using ih (d::tail)

def fields (cols x : ℕ) : List ℕ := if x < cols then [x,1] else [0,x]

/-- Construct one metadata cell’s column and coefficient from the dimension and a source
word. The suffix can contain subsequent records. -/
theorem fields_time (cols x : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime machine (bits [cols,x] ++ tail) (some (bits (fields cols x) ++ tail))
      (4*(word cols).length+4*(word x).length+4)) := by
  have left := field false (digits cols) (word x ++ tail) [] [] [] (CellReader.comma_not_mem cols)
  have right := field true (digits x) tail (digits cols).reverse [] [] (CellReader.comma_not_mem x)
  simp [word,List.append_assoc] at left right
  have test := compare_run cols x tail (digits x).reverse
  have front := add (add left right) test
  have start : initList machine (bits [cols,x] ++ tail) =
      cfg (.field false) (digits cols ++ 44 :: (digits x ++ 44 :: tail)) [] [] [] := by
    rw [MatrixReader.bits_two]; unfold initList cfg; simp [word,List.append_assoc]
    congr 1; funext k; cases k <;> rfl
  by_cases small : x < cols
  · rw [ite_eq_right (Nat.not_le.mpr small)] at front
    have pick : Steps 1 (cfg .select (0::tail) [] [] (digits x).reverse)
        (cfg (.emit false) (44 :: (word 1 ++ tail)) [] [] (digits x).reverse) := by
      apply step_then (j := (rfl : Steps 0 _ _)); writer_step
    have finish := emit false (44::(word 1 ++ tail)) (digits x).reverse
    simp only [Bool.false_eq_true,ite_false,List.nil_append,List.reverse_reverse] at finish
    have run := add (add front pick) finish
    refine ⟨{steps := (digits cols).length+1+((digits x).length+1)+(max (digits cols).length (digits x).length+1)+1+((digits x).reverse.length+1),evals_in_steps := ?_,steps_le_m := ?_}⟩
    · rw [start]; change Steps _ _ (haltList machine (bits (fields cols x) ++ tail))
      simpa [fields,small,MatrixReader.bits_two,word,List.append_assoc] using run
    · simp [MatrixReader.word_length]; omega
  · rw [ite_eq_left (Nat.le_of_not_gt small)] at front
    have pick : Steps 1 (cfg .select (1::tail) [] [] (digits x).reverse)
        (cfg (.emit true) (44::tail) [] [] (digits x).reverse) := by
      apply step_then (j := (rfl : Steps 0 _ _)); writer_step
    have finish := emit true (44::tail) (digits x).reverse
    simp only [ite_true,List.reverse_reverse] at finish
    have run := add (add front pick) finish
    refine ⟨{steps := (digits cols).length+1+((digits x).length+1)+(max (digits cols).length (digits x).length+1)+1+((digits x).reverse.length+1),evals_in_steps := ?_,steps_le_m := ?_}⟩
    · rw [start]; change Steps _ _ (haltList machine (bits (fields cols x) ++ tail))
      simpa [fields,small,MatrixReader.bits_two,word,List.append_assoc] using run
    · simp [MatrixReader.word_length]; omega

theorem source_fields (p : Source) (i : Fin p.val.words.length) :
    let c := wordCell p.val i
    fields (columns p.val) p.val.words[i] = [c.col.val,c.val.val] := by
  dsimp only
  by_cases fit : p.val.words[i.val] < columns p.val
  · simp [fields,wordCell,fit,Nat.mod_eq_of_lt (show 1 < Params.v1Modulus by decide)]
  · have small := (word_bound p (List.getElem_mem i.isLt)).resolve_left fit
    simp [fields,wordCell,fit,Nat.mod_eq_of_lt small]

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.CellWriter
