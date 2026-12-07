import ProtogaLattice.Spec.IVC.Compiler.CCS
import Mathlib.Data.FinEnum

/-!
# Reading a source word from a sparse CCS cell on a finite machine

HyperNova Definition 12. After consuming the row index, the decoder reads the column and value
of a cell. A unit coefficient denotes a column index; other coefficients carry a field word.
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.CellReader

open Turing

abbrev Byte := UInt8

def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := Byte
  Λ := Bool × Bool
  main := (false, false)
  σ := Option Byte
  initialState := none
  m
    | (false, false) =>
      .pop false (fun _ c => c) <| .push true (fun c => c.getD 0) <|
        .goto (fun c => (false, c == some 44))
    | (false, true) =>
      .pop false (fun _ c => c) <| .branch (· == some 49)
        (.peek false (fun _ c => c) <| .branch (· == some 44)
          (.pop false (fun _ c => c) (.goto fun _ => (true, true)))
          (.push false (fun _ => 49) (.goto fun _ => (true, false))))
        (.push false (fun c => c.getD 0) (.goto fun _ => (true, false)))
    | (true, restore) =>
      .pop true (fun _ c => c) <| .branch Option.isSome
        (if restore then .push false (fun c => c.getD 0) (.goto fun _ => (true, true))
         else .goto fun _ => (true, false)) .halt

def cfg (l : Bool × Bool) (v : Option Byte) (left saved : List Byte) : machine.Cfg :=
  ⟨some l, v, fun b => bif b then saved else left⟩

abbrev Steps (n : ℕ) (a b : machine.Cfg) :=
  (flip bind machine.step)^[n] (some a) = some b

theorem steps_cons {a b c : machine.Cfg} {n : ℕ} (first : machine.step a = some b)
    (rest : Steps n b c) : Steps (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind machine.step)^[n] (machine.step a) = _
  rwa [first]

theorem steps_trans {a b c : machine.Cfg} {m n : ℕ} (h : Steps m a b) (j : Steps n b c) :
    Steps (m+n) a c := by
  unfold Steps at *
  rw [Nat.add_comm, Function.iterate_add_apply, h, j]

theorem finish (restore : Bool) (v : Option Byte) (left saved : List Byte) :
    Steps (saved.length+1) (cfg (true, restore) v left saved)
      (haltList machine (if restore then saved.reverse ++ left else left)) := by
  induction saved generalizing left v with
  | nil =>
    apply steps_cons (b := _) (rest := (rfl : Steps 0 _ _))
    cases restore <;> simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine, haltList]
    all_goals congr 2; funext b; cases b <;> rfl
  | cons x saved ih =>
    cases restore
    · apply steps_cons (b := cfg (true, false) (some x) left saved)
      · simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine]
        congr 2
        funext b
        cases b <;> rfl
      · exact ih _ _
    · apply steps_cons (b := cfg (true, true) (some x) (x::left) saved)
      · simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine]
        congr 2
        funext b
        cases b <;> rfl
      · simpa [List.append_assoc] using ih _ (x::left)

theorem read_column (digits : List Byte) (safe : 44 ∉ digits) (rest saved : List Byte) (v : Option Byte) :
    Steps (digits.length+1) (cfg (false,false) v (digits ++ 44 :: rest) saved)
      (cfg (false,true) (some 44) rest (44 :: digits.reverse ++ saved)) := by
  induction digits generalizing saved v with
  | nil =>
    apply steps_cons (b := _) (rest := (rfl : Steps 0 _ _))
    simp [cfg, machine, FinTM2.step, TM2.step, TM2.stepAux]
    congr 2
    funext b
    cases b <;> rfl
  | cons x xs ih =>
    have ne : x ≠ 44 := by intro e; exact safe (by simp [e])
    have hxs : 44 ∉ xs := fun h => safe (List.mem_cons_of_mem _ h)
    apply steps_cons (b := cfg (false, false) (some x) (xs ++ 44 :: rest) (x::saved))
    · simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine, beq_eq_false_iff_ne.mpr ne]
      congr 2
      funext b
      cases b <;> rfl
    · simpa [List.append_assoc] using ih hxs (x::saved) (some x)

def digits (n : ℕ) := (Nat.toDigits 2 n).map fun c => c.toNat.toUInt8

theorem comma_not_mem (n : ℕ) : (44 : Byte) ∉ digits n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> decide
    · have ihdigits := ih (n / 2) (Nat.div_lt_self (by omega) (by decide))
      unfold digits at *
      rw [Nat.toDigits_of_base_le (by decide) large, List.map_append]
      have hd := Nat.mod_lt n (by decide : 0 < 2)
      rw [List.mem_append, not_or]
      refine ⟨ihdigits, ?_⟩
      rcases (show n % 2 = 0 ∨ n % 2 = 1 by omega) with hz | ho
      · rw [hz]; decide
      · rw [ho]; decide

theorem choose_unit (tail saved : List Byte) :
    machine.step (cfg (false,true) (some 44) (49 :: 44 :: tail) saved) =
      some (cfg (true,true) (some 44) tail saved) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine]
  congr 2
  funext b
  cases b <;> rfl

theorem choose_short (x : Byte) (hx : x ≠ 49) (tail saved : List Byte) :
    machine.step (cfg (false,true) (some 44) (x :: tail) saved) =
      some (cfg (true,false) (some x) (x :: tail) saved) := by
  simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine, beq_eq_false_iff_ne.mpr hx]
  congr 2
  funext b
  cases b <;> rfl

theorem choose_long (x y : Byte) (hy : y ≠ 44) (tail saved : List Byte) :
    ∃ v, machine.step (cfg (false,true) (some 44) (x :: y :: tail) saved) =
      some (cfg (true,false) v (x :: y :: tail) saved) := by
  by_cases hx : x = 49
  · subst x
    refine ⟨some y, ?_⟩
    simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine, beq_eq_false_iff_ne.mpr hy]
    congr 2
    funext b
    cases b <;> rfl
  · exact ⟨_, choose_short _ hx _ _⟩

theorem choose_value (n : ℕ) (tail saved : List Byte) :
    let input := digits n ++ 44 :: tail
    ∃ v, machine.step (cfg (false,true) (some 44) input saved) =
      some (cfg (true, decide (n = 1)) v (if n = 1 then tail else input) saved) := by
  dsimp only
  rcases lt_or_ge n 2 with small | large
  · interval_cases n
    · exact ⟨_, choose_short 48 (by decide) _ _⟩
    · exact ⟨_, choose_unit _ _⟩
  · have len : 2 ≤ (digits n).length := by
      rw [digits, List.length_map]
      have := (Nat.length_toDigits_le_iff (n := n) (by decide : 1 < 2) (by decide : 0 < 1)).not.mpr
        (by simpa using (Nat.not_lt.mpr large))
      omega
    have safe := comma_not_mem n
    cases h : digits n with
    | nil => simp [h] at len
    | cons x xs =>
      cases xs with
      | nil => simp [h] at len
      | cons y ys =>
        have hy : y ≠ 44 := by intro e; exact safe (by simp [h,e])
        simp only [show n ≠ 1 by omega, decide_false, ite_false, List.cons_append]
        exact choose_long x y hy _ _

set_option maxRecDepth 4096 in
/-- One TM2 rewrites the column and value of any sparse cell to its decoded source word.
It preserves the following bytes and runs in twice the column's binary length plus four steps. -/
theorem read_word {n M : ℕ} (c : FqCell Params.v1Modulus n M) (tail : List Byte) :
    Nonempty (TM2OutputsInTime machine (bits [c.col.val, c.val.val] ++ tail)
      (some (bits [readWord c] ++ tail)) (2 * (digits c.col.val).length + 4)) := by
  let col := digits c.col.val
  let value := digits c.val.val ++ 44 :: tail
  let saved := 44 :: col.reverse
  have start : initList machine (bits [c.col.val, c.val.val] ++ tail) =
      cfg (false,false) none (col ++ 44 :: value) [] := by
    simp only [initList, bits, cfg, col, value, digits, List.flatMap_cons, List.flatMap_nil,
      List.append_assoc, List.nil_append, List.cons_append]
    congr 1
    funext b
    cases b <;> rfl
  have first : Steps (col.length+1) (cfg (false,false) none (col ++ 44 :: value) [])
      (cfg (false,true) (some 44) value saved) := by
    simpa only [List.append_nil] using read_column col (comma_not_mem _) value [] none
  obtain ⟨v, choose⟩ := choose_value c.val.val tail saved
  have last := finish (decide (c.val.val = 1)) v (if c.val.val = 1 then tail else value) saved
  have done := steps_trans first (steps_cons choose last)
  have size : col.length + 1 + (saved.length + 1 + 1) = 2 * col.length + 4 := by
    simp [saved]; omega
  have valOne : c.val = 1 ↔ c.val.val = 1 := Fin.ext_iff
  have bytes : (if decide (c.val.val = 1) then
      saved.reverse ++ (if c.val.val = 1 then tail else value) else
      (if c.val.val = 1 then tail else value)) = bits [readWord c] ++ tail := by
    by_cases h : c.val.val = 1 <;> simp [readWord, valOne, h, bits, col, saved, value, digits, List.append_assoc]
  refine ⟨{ steps := 2 * col.length + 4, steps_le_m := le_rfl, evals_in_steps := ?_ }⟩
  rw [start]
  rw [size] at done
  rw [← bytes]
  exact done

/-- The same finite machine works for cells of every accepted matrix shape and every tape suffix. -/
theorem read_word_polytime {n M : ℕ} :
    polytime (fun x : FqCell Params.v1Modulus n M × List Byte => bits [x.1.col.val, x.1.val.val] ++ x.2)
      (fun y : ℕ × List Byte => bits [y.1] ++ y.2)
      (fun x => (readWord x.1, x.2)) := by
  refine ⟨{ tm := machine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := Polynomial.C 2 * Polynomial.X + Polynomial.C 4
            outputsFun := fun ⟨c, tail⟩ => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (read_word c tail)
  refine { steps := run.steps, evals_in_steps := ?_, steps_le_m := run.steps_le_m.trans ?_ }
  · change (flip bind machine.step)^[run.steps] (some (initList machine ((bits [_, _] ++ tail).map id))) =
      some (haltList machine ((bits [readWord c] ++ tail).map id))
    erw [List.map_id, List.map_id]
    exact run.evals_in_steps
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X,
    bits, digits, List.flatMap_cons, List.flatMap_nil, List.length_append]
  omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.CellReader
