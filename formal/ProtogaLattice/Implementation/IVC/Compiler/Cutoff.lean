import ProtogaLattice.Proofs.Compiler.Cells.Reader

/-!
# Computing the metadata row cutoff from the binary CCS row count
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCutoff

open Turing
open CompilerCCS.CellReader (digits comma_not_mem)

def cutoff (n : ℕ) := (n - 10) / 4 + 4

def bit (b : UInt8) : ℕ := if b = 49 then 1 else 0

def digit (n : ℕ) : UInt8 := if n % 2 = 0 then 48 else 49

def bounded (n : ℕ) : Fin 17 := ⟨min 16 n, by omega⟩

def scanValue (s : Fin 17) (bs : List UInt8) : Fin 17 :=
  bs.foldl (fun v b => bounded (2 * v.val + bit b)) s

theorem bounded_step (n b : ℕ) : bounded (2 * (bounded n).val + b) = bounded (2 * n + b) := by
  apply Fin.ext
  simp only [bounded]
  omega

theorem scan_digits (n : ℕ) : scanValue (bounded 0) (digits n) = bounded n := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> rfl
    · have prev := ih (n / 2) (Nat.div_lt_self (by omega) (by decide))
      unfold scanValue digits at *
      rw [Nat.toDigits_of_base_le (by decide) large, List.map_append, List.foldl_append, prev]
      rcases (show n % 2 = 0 ∨ n % 2 = 1 by omega) with hz | ho
      · rw [hz]
        change bounded (2 * (bounded (n / 2)).val + 0) = _
        rw [bounded_step, show 2 * (n / 2) + 0 = n by omega]
      · rw [ho]
        change bounded (2 * (bounded (n / 2)).val + 1) = _
        rw [bounded_step, show 2 * (n / 2) + 1 = n by omega]

def addBits : List UInt8 → ℕ → List UInt8 → List UInt8
  | [], c, tail => if c = 0 then tail else 49 :: tail
  | b :: bs, c, tail => addBits bs ((bit b + c) / 2) (digit (bit b + c) :: tail)

theorem digits_split {q : ℕ} (pos : 0 < q) (b : Fin 2) :
    digits (2 * q + b.val) = digits q ++ [digit b.val] := by
  unfold digits
  rw [← Nat.toDigits_append_toDigits (by decide) pos b.isLt, List.map_append]
  fin_cases b <;> rfl

theorem add_bits_digits (n : ℕ) (c : Fin 3) (tail : List UInt8) :
    addBits (digits n).reverse c.val tail = digits (n+c.val) ++ tail := by
  induction n using Nat.strong_induction_on generalizing c tail with
  | ind n ih =>
    rcases lt_or_ge n 2 with small | large
    · interval_cases n <;> fin_cases c <;> rfl
    · let q := n / 2
      let b : Fin 2 := ⟨n % 2, Nat.mod_lt _ (by decide)⟩
      have pos : 0 < q := by dsimp [q]; omega
      have eqn : n = 2 * q + b.val := by dsimp [q, b]; omega
      let carry : Fin 3 := ⟨(b.val + c.val) / 2, by omega⟩
      let last : Fin 2 := ⟨(b.val + c.val) % 2, Nat.mod_lt _ (by decide)⟩
      have bit_digit (i : Fin 2) : bit (digit i.val) = i.val := by fin_cases i <;> rfl
      have digit_last : digit (b.val + c.val) = digit last.val := by simp [last, digit]
      rw [show digits n = _ from eqn ▸ digits_split pos b, List.reverse_append]
      change addBits (digits q).reverse ((bit (digit b.val) + c.val) / 2)
        (digit (bit (digit b.val) + c.val) :: tail) = _
      rw [bit_digit, digit_last, ih q (Nat.div_lt_self (by omega) (by decide)) carry]
      have out : n + c.val = 2 * (q + carry.val) + last.val := by dsimp [carry,last]; omega
      rw [out, digits_split (by omega) last, List.append_assoc]
      rfl

theorem long_digits {n : ℕ} (h : 16 ≤ n) :
    ∃ lo hi : Fin 2, (digits n).reverse =
      digit lo.val :: digit hi.val :: (digits (n / 4)).reverse ∧
      cutoff n = n / 4 + (1 + hi.val) := by
  let a : Fin 2 := ⟨n % 2, Nat.mod_lt _ (by decide)⟩
  let b : Fin 2 := ⟨(n / 2) % 2, Nat.mod_lt _ (by decide)⟩
  refine ⟨a,b, ?_, ?_⟩
  · have high : n / 2 = 2 * (n / 4) + b.val := by dsimp [b]; omega
    have low : n = 2 * (n / 2) + a.val := by dsimp [a]; omega
    have eq₁ : digits n = digits (n / 2) ++ [digit a.val] := by
      exact (congrArg digits low).trans (digits_split (by omega) a)
    have eq₂ : digits (n / 2) = digits (n / 4) ++ [digit b.val] :=
      (congrArg digits high).trans (digits_split (by omega) b)
    simp [eq₁, eq₂]
  · dsimp [cutoff, b]
    omega

abbrev Label := Fin 17 ⊕ (Bool ⊕ Option (Fin 3))

def scan (n : Fin 17) : Label := .inl n
def small (five : Bool) : Label := .inr (.inl five)
def skipLow : Label := .inr (.inr none)
def carry (c : Fin 3) : Label := .inr (.inr (some c))

def nextCarry (b : UInt8) (c : Fin 3) : Fin 3 :=
  ⟨(bit b + c.val) / 2, by unfold bit; split <;> omega⟩

def machine : FinTM2 where
  K := Bool
  k₀ := false
  k₁ := false
  Γ _ := UInt8
  Λ := Label
  main := scan (bounded 0)
  σ := Option UInt8
  initialState := none
  m
    | .inl n =>
      .peek false (fun _ c => c) <| .branch (· == some 44)
        (.goto fun _ => if n.val = 16 then skipLow else small (14 ≤ n.val))
        (.pop false (fun _ c => c) <| .push true (·.getD 0) <|
          .goto fun c => scan (bounded (2*n.val + bit (c.getD 0))))
    | .inr (.inl five) =>
      .pop true (fun _ c => c) <| .branch Option.isSome (.goto fun _ => small five)
        (.push false (fun _ => if five then 49 else 48) <|
          .push false (fun _ => 48) <| .push false (fun _ => 49) .halt)
    | .inr (.inr none) =>
      .pop true (fun _ c => c) <| .pop true (fun _ c => c) <|
        .goto fun c => carry (if c == some 49 then 2 else 1)
    | .inr (.inr (some c)) =>
      .pop true (fun _ b => b) <| .branch Option.isSome
        (.push false (fun b => digit (bit (b.getD 0) + c.val)) <|
          .goto fun b => carry (nextCarry (b.getD 0) c))
        (if c.val = 0 then .halt else .push false (fun _ => 49) .halt)

def mem (left saved : List UInt8) (k : Bool) := bif k then saved else left

def cfg (l : Label) (v : Option UInt8) (left saved : List UInt8) : machine.Cfg :=
  ⟨some l, v, mem left saved⟩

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

theorem scan_steps (xs : List UInt8) (safe : 44 ∉ xs) (n : Fin 17) (v : Option UInt8)
    (saved tail : List UInt8) :
    let f := scanValue n xs
    Steps (xs.length + 1) (cfg (scan n) v (xs ++ 44 :: tail) saved)
      (cfg (if f.val = 16 then skipLow else small (14 ≤ f.val)) (some 44) (44 :: tail)
        (xs.reverse ++ saved)) := by
  induction xs generalizing n v saved with
  | nil =>
    apply steps_cons (rest := (rfl : Steps 0 _ _))
    rfl
  | cons b bs ih =>
    have neq : b ≠ 44 := fun eq => safe (by simp [eq])
    have h := ih (fun h => safe (List.mem_cons_of_mem _ h)) (bounded (2*n.val + bit b)) (some b) (b::saved)
    apply steps_cons (b := cfg (scan (bounded (2*n.val + bit b))) (some b) (bs ++ 44 :: tail) (b::saved))
    ·
      simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, scan, mem, beq_eq_false_iff_ne.mpr neq]
      congr 2
      funext k
      cases k <;> rfl
    · rw [List.reverse_cons, List.append_assoc]
      exact h

theorem carry_steps (saved left : List UInt8) (c : Fin 3) (v : Option UInt8) :
    Steps (saved.length + 1) (cfg (carry c) v left saved)
      (haltList machine (addBits saved c.val left)) := by
  induction saved generalizing left c v with
  | nil =>
    apply steps_cons (rest := (rfl : Steps 0 _ _))
    by_cases h : c.val = 0 <;>
      simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, carry, addBits, h, haltList, mem]
    all_goals congr 2; funext k; cases k <;> rfl
  | cons b bs ih =>
    apply steps_cons (b := cfg (carry (nextCarry b c)) (some b) (digit (bit b + c.val)::left) bs)
    · simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, carry, mem]
      congr 2
      funext k
      cases k <;> rfl
    · exact ih _ _ _

theorem short_steps (saved left : List UInt8) (five : Bool) (v : Option UInt8) :
    Steps (saved.length + 1) (cfg (small five) v left saved)
      (haltList machine ((49 : UInt8) :: (48 : UInt8) :: (if five then (49 : UInt8) else (48 : UInt8)) :: left)) := by
  induction saved generalizing v with
  | nil =>
    apply steps_cons (rest := (rfl : Steps 0 _ _))
    simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, small, haltList, mem]
    congr 2
    funext k
    cases k <;> rfl
  | cons b bs ih =>
    apply steps_cons (b := cfg (small five) (some b) left bs)
    · simp [FinTM2.step, TM2.step, TM2.stepAux, machine, cfg, small, mem]
      congr 2
      funext k
      cases k <;> rfl
    · exact ih _

theorem skip_steps (lo hi : Fin 2) (left saved : List UInt8) (v : Option UInt8) :
    let c : Fin 3 := ⟨1 + hi.val, by omega⟩
    machine.step (cfg skipLow v left (digit lo.val :: digit hi.val :: saved)) =
      some (cfg (carry c) (some (digit hi.val)) left saved) := by
  fin_cases hi <;> simp [FinTM2.step, TM2.step, TM2.stepAux, cfg, skipLow, carry, machine, digit, mem]
  all_goals congr 2; funext k; cases k <;> rfl

theorem short_digits {n : ℕ} (h : n < 16) :
    digits (cutoff n) = [49,48, if 14 ≤ n then 49 else 48] := by
  interval_cases n <;> rfl

/-- Replace the first delimited numeral by its metadata cutoff and preserve every following byte. -/
theorem cutoff_time (n : ℕ) (tail : List UInt8) :
    Nonempty (TM2OutputsInTime machine (bits [n] ++ tail) (some (bits [cutoff n] ++ tail))
      (2 * (digits n).length + 2)) := by
  have start : initList machine (bits [n] ++ tail) =
      cfg (scan (bounded 0)) none (digits n ++ 44 :: tail) [] := by
    unfold cfg initList mem
    congr 1
    funext k
    cases k <;> simp [bits, CompilerCCS.CellReader.digits, List.append_assoc, machine]
    rfl
  have output : bits [cutoff n] ++ tail = digits (cutoff n) ++ 44 :: tail := by
    simp [bits, CompilerCCS.CellReader.digits, List.append_assoc]
  have first := scan_steps (digits n) (comma_not_mem n) (bounded 0) none [] tail
  simp only [scan_digits, List.append_nil] at first
  unfold TM2OutputsInTime
  rw [start, output]
  by_cases long : 16 ≤ n
  · obtain ⟨lo, hi, saved, val⟩ := long_digits long
    let c : Fin 3 := ⟨1 + hi.val, by omega⟩
    have rest := carry_steps (digits (n/4)).reverse (44::tail) c (some (digit hi.val))
    rw [add_bits_digits, ← val] at rest
    have first' : Steps ((digits n).length + 1) (cfg (scan (bounded 0)) none (digits n ++ 44::tail) [])
        (cfg skipLow (some 44) (44::tail) (digit lo.val :: digit hi.val :: (digits (n/4)).reverse)) := by
      simpa only [bounded, Nat.min_eq_left long, ite_true, saved] using first
    have run := steps_trans first' (steps_cons (skip_steps lo hi _ _ _) rest)
    have sizes := congrArg List.length saved
    simp only [List.length_reverse, List.length_cons] at sizes
    exact ⟨{steps := _, evals_in_steps := run, steps_le_m := by simp only [List.length_reverse]; omega}⟩
  · have h : n < 16 := by omega
    have first' := first
    simp only [bounded, Nat.min_eq_right h.le, ite_eq_right (Nat.ne_of_lt h)] at first'
    have rest := short_steps (digits n).reverse (44 :: tail) (decide (14 ≤ n)) (some 44)
    have run := steps_trans first' rest
    have out : digits (cutoff n) ++ 44 :: tail = 49 :: 48 ::
        (if decide (14 ≤ n) then (49 : UInt8) else 48) :: 44 :: tail := by
      by_cases eq : 14 ≤ n <;> simp [short_digits h, eq]
    rw [out]
    exact ⟨{steps := _, evals_in_steps := run, steps_le_m := by simp only [List.length_reverse]; omega}⟩

theorem cutoff_polytime :
    polytime (fun x : ℕ × List UInt8 => bits [x.1] ++ x.2)
      (fun x : ℕ × List UInt8 => bits [x.1] ++ x.2) (fun x => (cutoff x.1, x.2)) := by
  refine ⟨{ tm := machine
            inputAlphabet := Equiv.refl _
            outputAlphabet := Equiv.refl _
            time := Polynomial.C 2 * Polynomial.X + 2
            outputsFun := fun ⟨n, tail⟩ => ?_ }, fun _ => (inferInstance : Finite UInt8)⟩
  let run := Classical.choice (cutoff_time n tail)
  refine { steps := run.steps, evals_in_steps := ?_, steps_le_m := run.steps_le_m.trans ?_ }
  · change (flip bind machine.step)^[run.steps]
      (some (initList machine ((bits [n] ++ tail).map (id : UInt8 → UInt8)))) =
        some (haltList machine ((bits [cutoff n] ++ tail).map (id : UInt8 → UInt8)))
    erw [List.map_id, List.map_id]
    exact run.evals_in_steps
  · simp [CompilerCCS.CellReader.digits, bits, Polynomial.eval_add, Polynomial.eval_mul]

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCutoff
