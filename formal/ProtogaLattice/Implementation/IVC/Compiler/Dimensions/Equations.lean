import ProtogaLattice.Implementation.IVC.Compiler.Rows.Compare

/-!
# Checking the binary row and column equations of the reversible CCS compiler
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Dimensions

open CellReader (Byte digits)
open RowCompare (lowValue)

inductive Field | rows | cols | advice | count
  deriving DecidableEq

instance : Fintype Field := ⟨{.rows, .cols, .advice, .count}, by intro f; cases f <;> decide⟩

structure Carry where
  rows : Fin 11
  cols : Fin 10
  matched : Bool
  deriving DecidableEq, Fintype

def initial : Carry := ⟨10, 9, true⟩

def accepts (c : Carry) (v : Field → ℕ) : Prop :=
  c.matched = true ∧ 4 * v .count + c.rows.val = v .rows ∧
    v .advice + v .count + c.cols.val = v .cols

instance (c : Carry) (v : Field → ℕ) : Decidable (accepts c v) := by unfold accepts; infer_instance

def next (c : Carry) (b : Field → Fin 2) : Carry :=
  let r := 4 * (b .count).val + c.rows.val
  let k := (b .advice).val + (b .count).val + c.cols.val
  ⟨⟨r / 2, by dsimp [r]; omega⟩, ⟨k / 2, by dsimp [k]; omega⟩,
    c.matched && decide (r % 2 = (b .rows).val ∧ k % 2 = (b .cols).val)⟩

theorem accepts_next (c : Carry) (b : Field → Fin 2) (v : Field → ℕ) :
    accepts (next c b) v ↔ accepts c (fun i => 2 * v i + (b i).val) := by
  simp only [accepts, next, Bool.and_eq_true, decide_eq_true_eq]
  have := (b .rows).isLt
  have := (b .cols).isLt
  constructor
  · rintro ⟨⟨ok, rmod, kmod⟩, rdiv, kdiv⟩
    exact ⟨ok, by omega, by omega⟩
  · rintro ⟨ok, rows, cols⟩
    refine ⟨⟨ok, ?_, ?_⟩, ?_, ?_⟩ <;> omega

def headBit (xs : List Byte) : Fin 2 :=
  if xs.head? = some 49 then 1 else 0

theorem lowValue_split (xs : List Byte) : lowValue xs = 2 * lowValue xs.tail + (headBit xs).val := by
  cases xs with
  | nil => rfl
  | cons x xs => by_cases h : x = 49 <;> simp [RowCompare.lowValue, RowCompare.bit, headBit, h]

def width (xs : Field → List Byte) : ℕ :=
  (xs .rows).length + (xs .cols).length + (xs .advice).length + (xs .count).length

theorem zero_iff (xs : Field → List Byte) : width xs = 0 ↔ ∀ i, xs i = [] := by
  simp only [width, Nat.add_eq_zero_iff, List.length_eq_zero_iff]
  constructor
  · rintro ⟨⟨⟨r, k⟩, a⟩, n⟩ i
    cases i <;> assumption
  · intro h
    exact ⟨⟨⟨h _, h _⟩, h _⟩, h _⟩

theorem tail_width (xs : Field → List Byte) (h : width xs ≠ 0) :
    width (fun i => (xs i).tail) < width xs := by
  simp only [width, List.length_tail] at *
  omega

open Turing

abbrev Reg := Field → Option Bool

def heads (xs : Field → List Byte) : Reg := fun i => (xs i).head?.map (· == 49)

def bitsOf (s : Reg) (i : Field) : Fin 2 := if s i = some true then 1 else 0

def empty (s : Reg) : Bool := decide (∀ i, s i = none)

def memory (xs : Field → List Byte) (tail : List Byte) : Option Field → List Byte
  | none => tail
  | some i => xs i

abbrev Code := TM2.Stmt (fun _ : Option Field => Byte) Carry Reg

def read (i : Field) (k : Code) : Code :=
  .pop (some i) (fun s h => Function.update s i (h.map (· == 49))) k

def machine : FinTM2 where
  K := Option Field
  k₀ := none
  k₁ := none
  Γ _ := Byte
  Λ := Carry
  main := initial
  σ := Reg
  initialState := fun _ => none
  m c := read .rows <| read .cols <| read .advice <| read .count <|
    .branch empty
      (.push none (fun _ => if c.matched && c.rows = 0 && c.cols = 0 then 1 else 0)
        (.load (fun _ _ => none) .halt))
      (.goto fun s => next c (bitsOf s))

def cfg (c : Carry) (s : Reg) (xs : Field → List Byte) (tail : List Byte) : machine.Cfg :=
  ⟨some c, s, memory xs tail⟩

theorem read_all (s : Reg) (xs : Field → List Byte) (tail : List Byte) (k : Code) :
    TM2.stepAux (read .rows (read .cols (read .advice (read .count k)))) s (memory xs tail) =
      TM2.stepAux k (heads xs) (memory (fun i => (xs i).tail) tail) := by
  simp only [read, TM2.stepAux, Function.update_of_ne (by decide : (some Field.cols) ≠ some .rows),
    Function.update_of_ne (by decide : (some Field.advice) ≠ some .cols),
    Function.update_of_ne (by decide : (some Field.advice) ≠ some .rows),
    Function.update_of_ne (by decide : (some Field.count) ≠ some .rows),
    Function.update_of_ne (by decide : (some Field.count) ≠ some .cols),
    Function.update_of_ne (by decide : (some Field.count) ≠ some .advice)]
  congr 1
  · funext i; cases i <;> rfl
  · funext i; rcases i with _ | i
    · rfl
    · cases i <;> rfl

theorem empty_heads (xs : Field → List Byte) : empty (heads xs) = true ↔ width xs = 0 := by
  simp only [empty, decide_eq_true_eq, heads, Option.map_eq_none_iff, zero_iff, List.head?_eq_none_iff]

theorem bitsOf_heads (xs : Field → List Byte) : bitsOf (heads xs) = fun i => headBit (xs i) := by
  funext i
  cases eq : (xs i).head? with
  | none => simp [bitsOf, heads, headBit, eq]
  | some b => by_cases one : b = 49 <;> simp [bitsOf, heads, headBit, eq, one]

theorem checked (c : Carry) (s : Reg) (xs : Field → List Byte) (tail : List Byte) :
    ∃ n ≤ width xs + 1,
      (flip bind machine.step)^[n] (some (cfg c s xs tail)) =
        some (haltList machine ((if accepts c (fun i => lowValue (xs i)) then (1 : Byte) else (0 : Byte)) :: tail)) := by
  classical
  by_cases done : width xs = 0
  · have allEmpty := (zero_iff xs).mp done
    refine ⟨1, by omega, ?_⟩
    change some (TM2.stepAux _ _ _) = _
    unfold machine
    rw [read_all]
    simp only [TM2.stepAux, (empty_heads xs).mpr done, Bool.cond_true]
    have pred : accepts c (fun i => lowValue (xs i)) ↔ c.matched = true ∧ c.rows = 0 ∧ c.cols = 0 := by
      simp [accepts, allEmpty, lowValue]
    simp only [pred, Bool.and_eq_true, decide_eq_true_eq, and_assoc]
    congr 2
    funext i
    cases i <;> simp [memory, allEmpty]
  · let ys := fun i => (xs i).tail
    let c' := next c (fun i => headBit (xs i))
    obtain ⟨n, limit, recurse⟩ := checked c' (heads xs) ys tail
    refine ⟨n+1, by have h : width ys < width xs := tail_width xs done; omega, ?_⟩
    rw [Function.iterate_succ_apply]
    have step : machine.step (cfg c s xs tail) = some (cfg c' (heads xs) ys tail) := by
      change some (TM2.stepAux (machine.m c) _ _) = _
      unfold machine
      rw [read_all]
      simp only [TM2.stepAux, Bool.eq_false_iff.mpr (fun h => done ((empty_heads xs).mp h)),
        Bool.cond_false, bitsOf_heads]
      rfl
    change (flip bind machine.step)^[n] (machine.step (cfg c s xs tail)) = _
    rw [step, recurse]
    have pred : accepts c' (fun i => lowValue (ys i)) ↔ accepts c (fun i => lowValue (xs i)) := by
      rw [show c' = _ from rfl, accepts_next]
      apply Iff.of_eq
      congr 1
      funext i
      exact (lowValue_split (xs i)).symm
    simp only [pred]
termination_by width xs
decreasing_by exact tail_width xs done

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.Dimensions
