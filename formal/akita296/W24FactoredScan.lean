import W24FactoredRound

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Factored
open Polynomial ProtogaLattice.Compression.Lib Early.Transcript

variable {K : Type} [Field K] {n d m : ℕ}

structure Row (K : Type) [Field K] (d : ℕ) where
  challenge : K
  coeff : K → Fin (d + 1) → K
  advance : K → K
  valid : ∀ v, coeff v 0 + (List.ofFn (coeff v)).sum = v
  step : ∀ v, horner (List.ofFn (coeff v)) challenge = advance v

def freshRow (α x : K) (tail : Fin m → K) : Row K (m + 1) where
  challenge := x
  coeff v := unpack α v tail
  advance v := (1 - α + (α - (1 - α)) * x) *
    (v - α * (List.ofFn tail).sum + x * horner (List.ofFn tail) x)
  valid v := fresh_valid α v tail
  step v := by
    rw [horner_eval, unpack, full_poly, horner_eval]
    simp only [factoredRound, eval_add, eval_mul, eval_C, eval_X]
    ring

def scalarRow (x : K) (pair : Fin 2 → K) : Row K 2 where
  challenge := x
  coeff v := scalar v pair
  advance v := (pair 1 * x + (v - (pair 0 + pair 0) - pair 1)) * x + pair 0
  valid v := scalar_valid v pair
  step v := by simp [horner, scalar, List.ofFn_succ]

def scan : {n : ℕ} → (Fin n → Row K d) → K → (Fin n → Fin (d + 1) → K) × K
  | 0, _, v => (fun i => i.elim0, v)
  | n + 1, rows, v =>
    let rest := scan (n := n) (fun i => rows i.succ) ((rows 0).advance v)
    (Fin.cons ((rows 0).coeff v) rest.1, rest.2)

variable [DecidableEq K] (rows : Fin n → Row K d) (v : K)

theorem scan_check :
    check (List.ofFn fun i => ((scan rows v).1 i, (rows i).challenge)) v =
      some (scan rows v).2 := by
  induction n generalizing v with
  | zero => simp [scan, check]
  | succ n ih =>
    rw [List.ofFn_succ, check]
    simp only [scan, Fin.cons_zero, Fin.cons_succ, Row.valid, ite_true, Row.step]
    exact ih _ _

theorem scan_wire (h : d ≤ m) :
    checkWire (List.ofFn fun i => (⟨d, h, (scan rows v).1 i, (rows i).challenge⟩ :
      WireRound K m)) v = some (scan rows v).2 := by
  induction n generalizing v with
  | zero => simp [scan, checkWire]
  | succ n ih =>
    rw [List.ofFn_succ, checkWire]
    simp only [scan, WireRound.raw, Fin.cons_zero, Fin.cons_succ, Row.valid, ite_true, Row.step]
    exact ih _ _

theorem scan_restore (fullRows : Fin n → Fin (d + 1) → K) (last : K)
    (restore : ∀ i y, fullRows i 0 + (List.ofFn (fullRows i)).sum = y →
      (rows i).coeff y = fullRows i)
    (accepted : check (List.ofFn fun i => (fullRows i, (rows i).challenge)) v = some last) :
    scan rows v = (fullRows, last) := by
  induction n generalizing v with
  | zero =>
    simp [check] at accepted
    exact Prod.ext (funext fun i => i.elim0) accepted
  | succ n ih =>
    rw [List.ofFn_succ, check] at accepted
    split at accepted
    · rename_i valid
      have eq := restore 0 v valid
      have next := (rows 0).step v
      rw [eq] at next
      rw [next] at accepted
      rw [scan]
      simp only [eq, ih (fun i => rows i.succ) _ (fun i => fullRows i.succ)
        (fun i => restore i.succ) accepted]
      exact Prod.ext (Fin.cons_self_tail fullRows) rfl
    · cases accepted

theorem fresh_scan_restore (α x q₀ : Fin n → K) (tails : Fin n → Fin m → K) (last : K)
    (accepted : check (List.ofFn fun i => (full (α i) (q₀ i) (tails i), x i)) v = some last) :
    scan (fun i => freshRow (α i) (x i) (tails i)) v =
      (fun i => full (α i) (q₀ i) (tails i), last) :=
  scan_restore _ _ _ _ (fun i y => fresh_restore (α i) (q₀ i) y (tails i)) accepted

theorem scalar_scan_restore (x : Fin n → K) (coeff : Fin n → Fin 3 → K) (last : K)
    (accepted : check (List.ofFn fun i => (coeff i, x i)) v = some last) :
    scan (fun i => scalarRow (x i) ![coeff i 0, coeff i 2]) v = (coeff, last) :=
  scan_restore _ _ _ _ (fun i y => scalar_restore y (coeff i)) accepted

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.fresh_scan_restore
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scalar_scan_restore
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scan_check
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scan_wire
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.scan_restore

end ProtogaLattice.Akita.Fresh24.Factored
