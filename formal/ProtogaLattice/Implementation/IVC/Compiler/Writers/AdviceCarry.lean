import ProtogaLattice.Implementation.IVC.Compiler.Cutoff

/-!
# Adding the four state wires to the source advice count
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AdviceCarry

open Turing
open CellReader (Byte digits)
open CompilerCutoff (bit digit digits_split)

def prepend (xs : List Byte) (c : ℕ) (tail : List Byte) : List Byte :=
  match xs with
  | [] => if c = 0 then tail else digits c ++ tail
  | b :: bs => prepend bs ((bit b + c) / 2) (digit (bit b + c) :: tail)

theorem single (n : ℕ) (tail : List Byte) :
    (if n / 2 = 0 then digit n :: tail else digits (n / 2) ++ digit n :: tail) = digits n ++ tail := by
  let b : Fin 2 := ⟨n % 2, Nat.mod_lt _ (by decide)⟩
  by_cases small : n / 2 = 0
  · have : n = 0 ∨ n = 1 := by omega
    rcases this with rfl | rfl <;> rfl
  · have eqn : 2 * (n / 2) + b.val = n := by dsimp [b]; omega
    have ds := digits_split (by omega : 0 < n / 2) b
    rw [eqn] at ds
    simp [small, ds, b, digit]

theorem prepend_digits (n c : ℕ) (tail : List Byte) :
    prepend (digits n).reverse c tail = digits (n + c) ++ tail := by
  induction n using Nat.strong_induction_on generalizing c tail with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n
      · change (if (0 + c) / 2 = 0 then _ else _) = _
        exact single (0 + c) tail
      · change (if (1 + c) / 2 = 0 then _ else _) = _
        exact single (1 + c) tail
    · let q := n / 2
      let b : Fin 2 := ⟨n % 2, Nat.mod_lt _ (by decide)⟩
      have pos : 0 < q := by dsimp [q]; omega
      have eqn : 2*q + b.val = n := by dsimp [b,q]; omega
      have ds := digits_split pos b
      rw [eqn] at ds
      have hd (d : Fin 2) : bit (digit d.val) = d.val := by fin_cases d <;> rfl
      rw [ds, List.reverse_append]
      change prepend (digits q).reverse ((bit (digit b.val) + c)/2) (digit (bit (digit b.val)+c)::tail) = _
      rw [hd, ih q (Nat.div_lt_self (by omega) (by decide))]
      let d : Fin 2 := ⟨(b.val + c) % 2, Nat.mod_lt _ (by decide)⟩
      have result := digits_split (by omega : 0 < q + (b.val+c)/2) d
      rw [show 2*(q+(b.val+c)/2) + d.val = n+c by dsimp [d]; omega] at result
      simp [result, d, digit]

abbrev Code := TM2.Stmt (fun _ : Bool => Byte) (Fin 5) (Option Byte)

def pushBytes (bs : List Byte) (k : Code) : Code :=
  bs.foldl (fun q b => .push false (fun _ => b) q) k

def mem (main saved : List Byte) (i : Bool) := bif i then saved else main

theorem pushBytes_run (bs : List Byte) (k : Code) (v : Option Byte) (s t : List Byte) :
    TM2.stepAux (pushBytes bs k) v (mem s t) = TM2.stepAux k v (mem (bs ++ s) t) := by
  induction bs generalizing k s with
  | nil => rfl
  | cons b bs ih =>
    rw [show pushBytes (b :: bs) k = pushBytes bs (.push false (fun _ => b) k) from rfl, ih]
    change TM2.stepAux k v (Function.update (mem (bs ++ s) t) false (b::(bs++s))) = _
    congr 1
    funext i
    cases i <;> rfl

def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := Byte
  Λ := Fin 5
  main := 4
  σ := Option Byte
  initialState := none
  m c := .pop true (fun _ b => b) <| .branch Option.isSome
    (.push false (fun b => digit (bit (b.getD 0) + c.val)) <|
      .goto fun b => ⟨(bit (b.getD 0) + c.val)/2, by unfold bit; split <;> omega⟩)
    (if c.val = 0 then .halt else pushBytes (digits c.val) .halt)

def cfg (c : Fin 5) (v : Option Byte) (s t : List Byte) : machine.Cfg := ⟨some c,v,mem s t⟩

theorem run (t : List Byte) (c : Fin 5) (v : Option Byte) (s : List Byte) :
    (flip bind machine.step)^[t.length+1] (some (cfg c v s t)) = some (haltList machine (prepend t c.val s)) := by
  induction t generalizing c v s with
  | nil =>
    change some (TM2.stepAux (machine.m c) v (mem s [])) = _
    have reset : Function.update (mem s []) true [] = mem s [] := by funext i; cases i <;> rfl
    by_cases zero : c.val = 0
    · simp [machine, TM2.stepAux, mem, zero, prepend, haltList]
      congr 2; funext i; cases i <;> rfl
    · simp only [machine, TM2.stepAux, mem, Bool.cond_true, List.head?_nil, List.tail_nil,
        Option.isSome_none, Bool.cond_false, ite_eq_right zero, prepend]
      erw [reset, pushBytes_run]
      simp only [TM2.stepAux, haltList]
      congr 2; funext i; cases i <;> rfl
  | cons b bs ih =>
    rw [List.length_cons, Function.iterate_succ_apply]
    let carry : Fin 5 := ⟨(bit b + c.val)/2, by unfold bit; split <;> omega⟩
    have step : machine.step (cfg c v s (b::bs)) =
        some (cfg carry (some b) (digit (bit b+c.val)::s) bs) := by
      simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, machine, mem]
      congr 2; funext i; cases i <;> rfl
    change (flip bind machine.step)^[bs.length+1] (machine.step (cfg c v s (b::bs))) = _
    rw [step]
    exact ih _ _ _

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AdviceCarry
