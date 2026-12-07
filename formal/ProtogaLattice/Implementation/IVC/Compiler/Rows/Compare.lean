import ProtogaLattice.Proofs.Compiler.Shape.Bytes

/-!
# Comparing binary row indices for the source metadata of HyperNova Definition 12
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RowCompare

open Turing
open CellReader (Byte digits)

def bit (x : Byte) : ℕ := if x = 49 then 1 else 0

def lowValue : List Byte → ℕ
  | [] => 0
  | x :: xs => 2 * lowValue xs + bit x

theorem lowValue_reverse (xs : List Byte) : lowValue xs.reverse = binaryValue xs := by
  induction xs using List.reverseRecOn with
  | nil => rfl
  | append_singleton xs x ih =>
    simp only [List.reverse_append, List.reverse_singleton, List.singleton_append, lowValue, ih]
    simp [binaryValue, List.foldl_append, bit]

def tieBit (a b : Option Byte) (tie : Bool) : Bool :=
  let x := a.getD 48 == 49
  let y := b.getD 48 == 49
  if x == y then tie else y

def precedes (a b : ℕ) (tie : Bool) : Bool := if a = b then tie else decide (a < b)

theorem precedes_low (a b : ℕ) (x y : Option Byte) (tie : Bool) :
    precedes (2*a + bit (x.getD 48)) (2*b + bit (y.getD 48)) tie =
      precedes a b (tieBit x y tie) := by
  unfold precedes bit tieBit
  by_cases hx : x.getD 48 = 49 <;> by_cases hy : y.getD 48 = 49 <;>
    simp [hx, hy] <;> split_ifs <;> grind

abbrev Register := Option Byte × Option Byte × Bool

def init : Register := (none,none,true)

def stackContents (left x y : List Byte) : Option Bool → List Byte
  | none => left
  | some false => x
  | some true => y

def machine : FinTM2 where
  K := Option Bool
  k₀ := none
  k₁ := none
  Γ _ := Byte
  Λ := Option Bool
  main := some false
  σ := Register
  initialState := init
  m
    | some j => .pop none (fun s c => (c,s.2)) <| .branch (fun s => s.1 == some 44)
      (.goto (fun _ => if j then none else some true))
      (.push (some j) (fun s => s.1.getD 0) (.goto fun _ => some j))
    | none => .pop (some false) (fun s c => (c,s.2)) <| .pop (some true) (fun s c => (s.1,c,s.2.2))
      <| .branch (fun s => s.1.isNone && s.2.1.isNone)
        (.push none (fun s => if s.2.2 then 1 else 0) (.load (fun _ => init) .halt))
        (.load (fun s => (none,none,tieBit s.1 s.2.1 s.2.2)) (.goto fun _ => none))

def cfg (label : Option Bool) (v : Register) (left a b : List Byte) : machine.Cfg :=
  ⟨some label,v,stackContents left a b⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) :=
  (flip bind machine.step)^[n] (some a) = some b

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

macro "compare_stack_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, stackContents, haltList, init, Function.update]
   congr 2
   funext k
   cases k with
   | none => rfl
   | some j => cases j <;> rfl))

theorem collect (j : Bool) (ds tail a b : List Byte) (v : Register) (h : 44 ∉ ds) :
    Steps (ds.length + 1) (cfg (some j) v (ds ++ 44 :: tail) a b)
      (cfg (if j then none else some true) (some 44, v.2) tail
        (if j then a else ds.reverse ++ a) (if j then ds.reverse ++ b else b)) := by
  induction ds generalizing a b v with
  | nil =>
    apply step_then (b := _) (j := (rfl : Steps 0 _ _))
    cases j <;> compare_stack_step
  | cons d ds ih =>
    have ne : d ≠ 44 := by intro eq; exact h (by simp [eq])
    have safe := fun hm => h (List.mem_cons_of_mem d hm)
    cases j
    · apply step_then (b := cfg (some false) (some d,v.2) (ds ++ 44 :: tail) (d::a) b)
      · simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, stackContents, beq_eq_false_iff_ne.mpr ne]
        congr 2
        funext k
        cases k with
        | none => rfl
        | some j => cases j <;> rfl
      · simpa [List.append_assoc] using ih (d::a) b (some d,v.2) safe
    · apply step_then (b := cfg (some true) (some d,v.2) (ds ++ 44 :: tail) a (d::b))
      · simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, stackContents, beq_eq_false_iff_ne.mpr ne]
        congr 2
        funext k
        cases k with
        | none => rfl
        | some j => cases j <;> rfl
      · simpa [List.append_assoc] using ih a (d::b) (some d,v.2) safe

theorem compare_rev (a b tail : List Byte) (v : Register) :
    Steps (max a.length b.length + 1) (cfg none v tail a b)
      (haltList machine ((if precedes (lowValue a) (lowValue b) v.2.2 then (1 : Byte) else (0 : Byte))::tail)) := by
  induction a generalizing b v with
  | nil =>
    induction b generalizing v with
    | nil =>
      apply step_then (b := _) (j := (rfl : Steps 0 _ _))
      simp only [lowValue, precedes, ite_true]
      compare_stack_step
    | cons y ys ih =>
      let t := tieBit none (some y) v.2.2
      apply step_then (b := cfg none (none,none,t) tail [] ys)
      · compare_stack_step
      · have eq := precedes_low 0 (lowValue ys) none (some y) v.2.2
        change precedes 0 (2 * lowValue ys + bit y) v.2.2 = _ at eq
        rw [show max ([] : List Byte).length (y :: ys).length = max ([] : List Byte).length ys.length + 1 by simp]
        change Steps _ _ (haltList machine ((if precedes 0 (2 * lowValue ys + bit y) v.2.2 then (1 : Byte) else (0 : Byte)) :: tail))
        rw [eq]
        exact ih (none,none,t)
  | cons x xs ih =>
    cases b with
    | nil =>
      let t := tieBit (some x) none v.2.2
      apply step_then (b := cfg none (none,none,t) tail xs [])
      · compare_stack_step
      · have eq := precedes_low (lowValue xs) 0 (some x) none v.2.2
        change precedes (2 * lowValue xs + bit x) 0 v.2.2 = _ at eq
        rw [show max (x :: xs).length ([] : List Byte).length = max xs.length ([] : List Byte).length + 1 by simp]
        change Steps _ _ (haltList machine ((if precedes (2 * lowValue xs + bit x) 0 v.2.2 then (1 : Byte) else (0 : Byte)) :: tail))
        rw [eq]
        exact ih [] (none,none,t)
    | cons y ys =>
      let t := tieBit (some x) (some y) v.2.2
      rw [List.length_cons, List.length_cons, Nat.succ_max_succ]
      apply step_then (b := cfg none (none,none,t) tail xs ys)
      · compare_stack_step
      · have eq := precedes_low (lowValue xs) (lowValue ys) (some x) (some y) v.2.2
        change precedes (2 * lowValue xs + bit x) (2 * lowValue ys + bit y) v.2.2 = _ at eq
        simpa only [lowValue, eq, t] using ih ys (none,none,t)

def compareSteps (lo row : ℕ) : ℕ :=
  (digits lo).length + (digits row).length + max (digits lo).length (digits row).length + 3

/-- The finite machine compares the metadata cutoff and row as comma-terminated numerals
and preserves the bytes following the two words, including the column and coefficient. -/
theorem compare_words (lo row : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime machine (bits [lo,row] ++ tail)
      (some ((if lo ≤ row then (1 : Byte) else (0 : Byte)) :: tail)) (compareSteps lo row)) := by
  let x := digits lo
  let y := digits row
  let seen : Register := (some 44,none,true)
  have start : initList machine (bits [lo,row] ++ tail) =
      cfg (some false) init (x ++ 44 :: (y ++ 44 :: tail)) [] [] := by
    simp only [initList, cfg, bits, init, x, y, digits, List.flatMap_cons, List.flatMap_nil,
      List.append_assoc, List.nil_append, List.cons_append]
    congr 1
    funext k
    cases k with
    | none => rfl
    | some b => cases b <;> rfl
  have first := collect false x (y ++ 44 :: tail) [] [] init (CellReader.comma_not_mem _)
  have second := collect true y tail x.reverse [] seen (CellReader.comma_not_mem _)
  have last := compare_rev x.reverse y.reverse tail seen
  have order : precedes (lowValue x.reverse) (lowValue y.reverse) seen.2.2 = decide (lo ≤ row) := by
    rw [lowValue_reverse, lowValue_reverse, binaryValue_digits, binaryValue_digits]
    unfold precedes
    by_cases h : lo = row
    · simp [h, seen]
    · simp [h, (show (lo < row) ↔ lo ≤ row by omega)]
  simp only [Bool.false_eq_true, ite_false, ite_true, List.append_nil] at first second
  rw [order] at last
  have run := steps_add (steps_add first second) last
  have time : (x.length + 1 + (y.length + 1)) + (max x.reverse.length y.reverse.length + 1) = compareSteps lo row := by
    simp [compareSteps, x, y]; omega
  rw [time] at run
  refine ⟨{ steps := compareSteps lo row, steps_le_m := le_rfl, evals_in_steps := ?_ }⟩
  rw [start]
  change Steps _ _ (haltList machine ((if lo ≤ row then (1 : Byte) else (0 : Byte)) :: tail))
  convert run using 1
  by_cases h : lo ≤ row <;> simp [h]

/-- On an arbitrary encoded shape the predicate returned by the comparison is exactly the
filter used to select source metadata in matrix A. -/
theorem metadata_row (S : Shape) (c : FqCell Params.v1Modulus S.rows S.cols) (tail : List Byte) :
    let lo := (S.rows - 10) / 4 + 4
    Nonempty (TM2OutputsInTime machine (bits [lo,c.row.val] ++ tail)
      (some ((if lo ≤ c.row.val then (1 : Byte) else (0 : Byte)) :: tail)) (compareSteps lo c.row.val)) :=
  compare_words _ _ tail

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RowCompare
