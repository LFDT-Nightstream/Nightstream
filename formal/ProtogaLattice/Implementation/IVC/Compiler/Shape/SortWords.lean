import ProtogaLattice.Implementation.IVC.Compiler.Cells.Writer

/-!
# Sorting binary word operands with an equality tag
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.SortWords

open Turing Protocols.IVC.ByteSubroutine
open CellReader (digits Byte)
open MatrixReader (word word_length)
abbrev Reg := RowCompare.Register

inductive Stack | main | a1 | b1 | a2 | b2 | a | b deriving DecidableEq
instance : Fintype Stack := ⟨{.main,.a1,.b1,.a2,.b2,.a,.b},by intro k; cases k <;> decide⟩
inductive Label | field (second : Bool) | cmp (second : Bool) (l : Option Bool) | select
  | emit (last swap equal : Bool) deriving DecidableEq, Fintype

def cmp (second : Bool) : Call (Option Bool) (Option Bool) Reg Stack Label Reg where
  stack
    | none => .main | some false => if second then .b2 else .a1 | some true => if second then .a2 else .b1
  localStack
    | .main => some none
    | .a1 => if second then none else some (some false)
    | .b1 => if second then none else some (some true)
    | .a2 => if second then some (some true) else none
    | .b2 => if second then some (some false) else none
    | _ => none
  local_iff := by intro j i; cases second <;> cases j <;> cases i <;> first | decide | (rename_i b; cases b <;> decide)
  label := .cmp second
  resume := if second then .select else .cmp true none
  state := id
  localState := id
  local_state := fun _ => rfl

def jump (l : Label) : Code Stack Label Reg := .load (fun _ => RowCompare.init) (.goto fun _ => l)
def put (k : Stack) : Code Stack Label Reg → Code Stack Label Reg := .push k (fun s => s.1.getD 0)
def selectStack (last swap : Bool) : Stack := if last == swap then .b else .a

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
    | .field second => .pop .main (fun s x => (x,s.2)) <| .branch (fun s => s.1 == some 44)
      (jump (if second then .cmp false none else .field true))
      (if second then put .b1 (put .b2 (put .b (jump (.field true)))) else put .a1 (put .a2 (put .a (jump (.field false)))))
    | .cmp second l => (cmp second).code (RowCompare.machine.m l)
    | .select => .pop .main (fun s x => (x,s.2)) <| .pop .main (fun s x => (s.1,x,s.2.2)) <|
      .push .main (fun _ => 44) <| .branch (fun s => s.2.1 == some 1)
        (.branch (fun s => s.1 == some 1) (jump (.emit false false true)) (jump (.emit false false false)))
        (jump (.emit false true false))
    | .emit last swap equal => .pop (selectStack last swap) (fun s x => (x,s.2)) <| .branch (fun s => s.1.isSome)
      (put .main (jump (.emit last swap equal)))
      (if last then .push .main (fun _ => if equal then 1 else 0) (.load (fun _ => RowCompare.init) .halt)
       else .push .main (fun _ => 44) (jump (.emit true swap equal)))

def mem (xs a1 b1 a2 b2 a b : List Byte) : Stack → List Byte
  | .main => xs | .a1 => a1 | .b1 => b1 | .a2 => a2 | .b2 => b2 | .a => a | .b => b
def cfg (l : Label) (xs a1 b1 a2 b2 a b : List Byte) : machine.Cfg :=
  ⟨some l,RowCompare.init,mem xs a1 b1 a2 b2 a b⟩
abbrev Steps (n : ℕ) (a b : machine.Cfg) := (flip bind machine.step)^[n] (some a) = some b
theorem step_then {a b c : machine.Cfg} {n : ℕ} (h : machine.step a = some b) (j : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *; rw [Function.iterate_succ_apply]; change (flip bind machine.step)^[n] (machine.step a) = _; rwa [h]
theorem add {a b c : machine.Cfg} {m n : ℕ} (h : Steps m a b) (j : Steps n b c) : Steps (m+n) a c := by
  unfold Steps at *; rw [Nat.add_comm,Function.iterate_add_apply,h,j]

macro "sort_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,machine,jump,put,cfg,mem,Function.update,selectStack,RowCompare.init,haltList, *]
   try rfl
   try (congr 2; funext k; cases k <;> rfl)))

theorem field (second : Bool) (ds tail a b : List Byte) (safe : 44 ∉ ds) :
    let a' := if second then a else ds.reverse ++ a
    let b' := if second then ds.reverse ++ b else b
    Steps (ds.length+1) (cfg (.field second) (ds ++ 44::tail) a b a b a b)
      (cfg (if second then .cmp false none else .field true) tail a' b' a' b' a' b') := by
  dsimp only
  induction ds generalizing a b with
  | nil => apply step_then (j := (rfl : Steps 0 _ _)); cases second <;> sort_step
  | cons d ds ih =>
    have ne : (d == 44) = false := beq_eq_false_iff_ne.mpr (fun eq => safe (by simp [eq]))
    have hs : 44 ∉ ds := fun hd => safe (List.mem_cons_of_mem d hd)
    cases second
    · apply step_then (b := cfg (.field false) (ds ++ 44::tail) (d::a) b (d::a) b (d::a) b)
      · sort_step
      · simpa [List.append_assoc] using ih (d::a) b hs
    · apply step_then (b := cfg (.field true) (ds ++ 44::tail) a (d::b) a (d::b) a (d::b))
      · sort_step
      · simpa [List.append_assoc] using ih a (d::b) hs

def cmpStart (second : Bool) (xs u v a b : List Byte) : machine.Cfg :=
  if second then cfg (.cmp true none) xs [] [] v u a b else cfg (.cmp false none) xs u v a b a b

def cmpStop (second : Bool) (xs a b : List Byte) : machine.Cfg :=
  if second then cfg .select xs [] [] [] [] a b else cfg (.cmp true none) xs [] [] a b a b

theorem compare_run (second : Bool) (x y : ℕ) (tail a b : List Byte) :
    Steps (max (digits x).length (digits y).length+1)
      (cmpStart second tail (digits x).reverse (digits y).reverse a b)
      (cmpStop second ((if x ≤ y then 1 else 0)::tail) a b) := by
  let saved := if second then mem [] [] [] [] [] a b else mem [] [] [] a b a b
  have start : (cmp second).config saved (RowCompare.cfg none RowCompare.init tail (digits x).reverse (digits y).reverse) =
      cmpStart second tail (digits x).reverse (digits y).reverse a b := by
    cases second <;> unfold Call.config cmpStart cfg <;> congr 1 <;> funext k <;> cases k <;> rfl
  have stop (xs : List Byte) : (cmp second).config saved (haltList RowCompare.machine xs) = cmpStop second xs a b := by
    cases second <;> unfold Call.config cmpStop cfg <;> congr 1 <;> funext k <;> cases k <;> rfl
  have run := RowCompare.compare_rev (digits x).reverse (digits y).reverse tail RowCompare.init
  have val : RowCompare.precedes (RowCompare.lowValue (digits x).reverse) (RowCompare.lowValue (digits y).reverse)
      RowCompare.init.2.2 = decide (x ≤ y) := by
    rw [RowCompare.lowValue_reverse,RowCompare.lowValue_reverse,binaryValue_digits,binaryValue_digits]
    by_cases eq : x=y <;> simp [RowCompare.precedes,RowCompare.init,eq,show x ≠ y → (x<y ↔ x≤y) by omega]
  rw [val] at run
  have r := (cmp second).run saved RowCompare.machine.m machine.m (fun _ => rfl) _ run
  erw [start,stop] at r; simp only [List.length_reverse,decide_eq_true_eq] at r; exact r

theorem emit (last swap equal : Bool) (xs ds other : List Byte) (empty : last = true → other = []) :
    let writeA := !(last == swap)
    Steps (ds.length+1) (cfg (.emit last swap equal) xs [] [] [] [] (if writeA then ds else other) (if writeA then other else ds))
      (if last then haltList machine ((if equal then (1 : Byte) else (0 : Byte)) :: ds.reverse ++ xs)
       else cfg (.emit true swap equal) (44::ds.reverse ++ xs) [] [] [] []
         (if writeA then [] else other) (if writeA then other else [])) := by
  dsimp only
  induction ds generalizing xs with
  | nil =>
    apply step_then (j := (rfl : Steps 0 _ _))
    cases last
    · cases swap <;> sort_step
    · have e := empty rfl; subst other; cases swap <;> sort_step
  | cons d ds ih =>
    apply step_then (b := cfg (.emit last swap equal) (d::xs) [] [] [] []
      (if !(last == swap) then ds else other) (if !(last == swap) then other else ds))
    · cases last <;> cases swap <;> sort_step
    · simpa [List.append_assoc] using ih (d::xs)

theorem select (x y : ℕ) (xs : List Byte) :
    Steps 1 (cfg .select ((if y ≤ x then 1 else 0)::(if x ≤ y then 1 else 0)::xs) [] [] [] [] (digits x).reverse (digits y).reverse)
      (cfg (.emit false (decide (y<x)) (decide (x=y))) (44::xs) [] [] [] [] (digits x).reverse (digits y).reverse) := by
  apply step_then (j := (rfl : Steps 0 _ _))
  rcases lt_trichotomy x y with h | h | h
  · have a := h.le; have b := h.not_ge; have c := h.ne; have d := h.asymm; sort_step
  · subst y; sort_step
  · have a := h.le; have b := h.not_ge; have c := h.ne'; sort_step

theorem output (swap equal : Bool) (x y : ℕ) (xs : List Byte) :
    Steps ((digits x).length+(digits y).length+2)
      (cfg (.emit false swap equal) (44::xs) [] [] [] [] (digits x).reverse (digits y).reverse)
      (haltList machine ((if equal then (1 : Byte) else (0 : Byte)) ::
        (bits (if swap then [y,x] else [x,y]) ++ xs))) := by
  cases swap
  · have a := emit false false equal (44::xs) (digits y).reverse (digits x).reverse (by simp)
    have b := emit true false equal (44::digits y ++ 44::xs) (digits x).reverse [] (by simp)
    simp at a b
    have run := add a b
    convert run using 1
    · omega
    · simp [MatrixReader.bits_two,word,List.append_assoc]; rfl
  · have a := emit false true equal (44::xs) (digits x).reverse (digits y).reverse (by simp)
    have b := emit true true equal (44::digits x ++ 44::xs) (digits y).reverse [] (by simp)
    simp at a b
    have run := add a b
    convert run using 1
    · omega
    · simp [MatrixReader.bits_two,word,List.append_assoc]; rfl

/-- Sort two canonical binary words and report their equality before the sorted pair.
The tail is carried unchanged into the sparse row encoder. -/
theorem sort_time (x y : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime machine (bits [x,y] ++ tail)
      (some ((if x=y then (1 : Byte) else (0 : Byte)) :: (bits [min x y,max x y] ++ tail)))
      (5*((word x).length+(word y).length)+5)) := by
  have a := field false (digits x) (word y ++ tail) [] [] (CellReader.comma_not_mem x)
  have b := field true (digits y) tail (digits x).reverse [] (CellReader.comma_not_mem y)
  simp [word,List.append_assoc] at a b
  let tag : Byte := if x ≤ y then 1 else 0
  have c := compare_run false x y tail (digits x).reverse (digits y).reverse
  have d := compare_run true y x (tag::tail) (digits x).reverse (digits y).reverse
  have chosen := select x y tail
  have flush := output (decide (y<x)) (decide (x=y)) x y tail
  have run := add (add (add (add (add a b) c) d) chosen) flush
  have init : initList machine (bits [x,y] ++ tail) = cfg (.field false) (digits x ++ 44::(digits y ++ 44::tail)) [] [] [] [] [] [] := by
    rw [MatrixReader.bits_two]; unfold initList cfg; simp [word,List.append_assoc]; congr 1; funext k; cases k <;> rfl
  have order : (if decide (y<x) then [y,x] else [x,y]) = [min x y,max x y] := by
    by_cases h : y<x
    · simp [h,Nat.min_eq_right h.le,Nat.max_eq_left h.le]
    · simp [h,Nat.min_eq_left (Nat.le_of_not_gt h),Nat.max_eq_right (Nat.le_of_not_gt h)]
  rw [order] at run
  let n := (digits x).length+1+((digits y).length+1)+(max (digits x).length (digits y).length+1)+
        (max (digits y).length (digits x).length+1)+1+((digits x).length+(digits y).length+2)
  refine ⟨{steps := n,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · rw [init]; simp only [decide_eq_true_eq] at run; exact run
  · simp only [n,word_length]; omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.SortWords
