import ProtogaLattice.Proofs.Compiler.Shape.Bytes
import ProtogaLattice.Implementation.Machines.Bytecode.ByteSubroutine

/-!
# Reading binary record counts in the CCS structure tape
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RecordCount

open Turing Protocols.IVC.ByteSubroutine
open CellReader (Byte digits)

abbrev Lab := Bool × Bool

def jump (l : Lab) : Code (Option Bool) Lab (Option Byte) :=
  .load (fun _ => none) (.goto fun _ => l)

def machine : FinTM2 where
  K := Option Bool
  k₀ := none
  k₁ := none
  Γ _ := Byte
  Λ := Lab
  main := (false,false)
  σ := Option Byte
  initialState := none
  m
    | (false,false) => .pop none (fun _ c => c) <| .branch (· == some 44)
      (.push none (fun _ => 1) (jump (true,true)))
      (.branch (· == some 49) (.push (some true) (fun _ => 0) (jump (false,true))) (jump (false,true)))
    | (false,true) => .pop (some false) (fun _ c => c) <| .branch Option.isSome
      (.push (some true) (fun _ => 0) (.push (some true) (fun _ => 0) (jump (false,true))))
      (jump (true,false))
    | (true,false) => .pop (some true) (fun _ c => c) <| .branch Option.isSome
      (.push (some false) (fun _ => 0) (jump (true,false))) (jump (false,false))
    | (true,true) => .pop (some false) (fun _ c => c) <| .branch Option.isSome
      (.push none (fun _ => 0) (jump (true,true))) .halt

def cfg (label : Lab) (xs : List Byte) (a b : ℕ) : machine.Cfg :=
  ⟨some label, none, fun
    | none => xs
    | some false => List.replicate a (0 : Byte)
    | some true => List.replicate b (0 : Byte)⟩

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

macro "count_step" : tactic => `(tactic|
  (simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, jump, haltList, Function.update, List.replicate_succ, *]
   try (congr 2; funext k; cases k with | none => rfl | some j => cases j <;> rfl)
   try rfl))

theorem double_count (xs : List Byte) (a b : ℕ) :
    Steps (a+1) (cfg (false,true) xs a b) (cfg (true,false) xs 0 (2*a+b)) := by
  induction a generalizing b with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); count_step
  | succ a ih =>
    apply step_then (b := cfg (false,true) xs a (b+2))
    · count_step
    · simpa only [show 2*(a+1)+b = 2*a+(b+2) by omega] using ih (b+2)

theorem restore_count (xs : List Byte) (a b : ℕ) :
    Steps (b+1) (cfg (true,false) xs a b) (cfg (false,false) xs (a+b) 0) := by
  induction b generalizing a with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); count_step
  | succ b ih =>
    apply step_then (b := cfg (true,false) xs (a+1) b)
    · count_step
    · simpa only [show a + (b+1) = (a+1)+b by omega] using ih (a+1)

theorem flush_count (xs : List Byte) (a : ℕ) :
    Steps (a+1) (cfg (true,true) xs a 0) (haltList machine (List.replicate a 0 ++ xs)) := by
  induction a generalizing xs with
  | zero => apply step_then (j := (rfl : Steps 0 _ _)); count_step
  | succ a ih =>
    apply step_then (b := cfg (true,true) (0::xs) a 0)
    · count_step
    · erw [List.replicate_succ', List.append_assoc]
      exact ih (0::xs)

def advance (n : ℕ) (b : Byte) := 2*n + if b = 49 then 1 else 0

theorem value_le (ds : List Byte) (n : ℕ) : n ≤ ds.foldl advance n := by
  induction ds generalizing n with
  | nil => rfl
  | cons x xs ih =>
    apply le_trans _ (ih (advance n x))
    unfold advance
    omega

theorem count_digit (d : Byte) (hd : d ≠ 44) (tail : List Byte) (a : ℕ) :
    ∃ m ≤ 3*a + 4, Steps m (cfg (false,false) (d::tail) a 0)
      (cfg (false,false) tail (advance a d) 0) := by
  let digit := if d = 49 then 1 else 0
  have neq := beq_eq_false_iff_ne.mpr hd
  have first : Steps 1 (cfg (false,false) (d::tail) a 0) (cfg (false,true) tail a digit) := by
    apply step_then (j := (rfl : Steps 0 _ _))
    by_cases h : d = 49
    · subst d; simp only [digit,ite_true]; count_step
    · have ne := beq_eq_false_iff_ne.mpr h
      simp only [digit,ite_eq_right h]
      count_step
  have h := steps_add (steps_add first (double_count tail a digit)) (restore_count tail 0 (2*a+digit))
  refine ⟨1 + (a + 1) + (2*a + digit + 1), ?_, ?_⟩
  · unfold digit; split <;> omega
  · simpa only [Nat.zero_add, advance, digit] using h

theorem run_digits (ds : List Byte) (h : 44 ∉ ds) (p : ℕ) (tail : List Byte) :
    let total := ds.foldl advance p
    ∃ m ≤ ds.length*(3*total+4) + total + 2,
      Steps m (cfg (false,false) (ds ++ 44 :: tail) p 0)
        (haltList machine (List.replicate total 0 ++ 1 :: tail)) := by
  induction ds generalizing p with
  | nil =>
    have first : Steps 1 (cfg (false,false) (44::tail) p 0) (cfg (true,true) (1::tail) p 0) := by
      apply step_then (j := (rfl : Steps 0 _ _))
      count_step
    exact ⟨_,by simp; omega, steps_add first (flush_count _ _)⟩
  | cons x xs ih =>
    have hx : x ≠ 44 := fun e => h (by simp [e])
    have hxs : 44 ∉ xs := fun w => h (List.mem_cons_of_mem _ w)
    obtain ⟨i, hi, pre⟩ := count_digit x hx (xs ++ 44 :: tail) p
    obtain ⟨m, hm, post⟩ := ih hxs (advance p x)
    refine ⟨i+m, ?_, steps_add pre post⟩
    have le := value_le (x::xs) p
    simp only [List.foldl_cons] at le ⊢
    rw [List.length_cons, Nat.succ_mul]
    omega

/-- A zero byte represents one record. A single one byte separates the resulting counter from the suffix. -/
theorem read_count (n : ℕ) (tail : List Byte) :
    Nonempty (TM2OutputsInTime machine (bits [n] ++ tail)
      (some (List.replicate n (0 : Byte) ++ 1 :: tail)) ((digits n).length*(3*n+4) + n + 2)) := by
  obtain ⟨m,hm,h⟩ := run_digits (digits n) (CellReader.comma_not_mem n) 0 tail
  have total : (digits n).foldl advance 0 = n := binaryValue_digits n
  rw [total] at h hm
  have start : initList machine (bits [n] ++ tail) = cfg (false,false) (digits n ++ 44 :: tail) 0 0 := by
    unfold cfg initList
    simp only [bits, CellReader.digits, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.append_assoc, List.singleton_append]
    congr 1
    funext k
    cases k with
    | none => rfl
    | some b => cases b <;> rfl
  exact ⟨{ steps := m, steps_le_m := hm, evals_in_steps := start ▸ h }⟩

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.RecordCount
