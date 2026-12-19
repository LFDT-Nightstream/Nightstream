import ProtogaLattice.Implementation.Compression.Akita.Registered.KeyCheck

/-! # Tabulating the registered 25-variable row weights -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument Compression.Lib Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1

def withRowWeights {α : Type} (r : Fin 25 → E) (k : (ℕ → E) → α) : α :=
  let point := List.ofFn r
  let lo := point.take 12
  let hi := point.drop 12
  withTab (fun j : Fin (2^12) => eqAt lo j) fun low =>
  withTab (fun j : Fin (2^13) => eqAt hi j) fun high =>
  k fun i => low (Fin.ofNat (2^12) i) * high (Fin.ofNat (2^13) (i / 2^12))

def rowWeights (r : Fin 25 → E) : ℕ → E := withRowWeights r id

theorem withRowWeights_eq {α : Type} (r : Fin 25 → E) (k : (ℕ → E) → α) :
    withRowWeights r k = k (rowWeights r) := rfl

theorem rowWeights_eq (r : Fin 25 → E) (i : ℕ) : rowWeights r i = eqAt (List.ofFn r) i := by
  have len : ((List.ofFn r).drop 12).length ≤ 13 := by simp
  have high := eqAt_split 13 ((List.ofFn r).drop 12) (i / 2^12)
  rw [List.take_of_length_le len, List.drop_eq_nil_of_le len, eqAt, mul_one] at high
  change eqAt ((List.ofFn r).take 12) (i % 2^12) *
    eqAt ((List.ofFn r).drop 12) (i / 2^12 % 2^13) = _
  rw [high, eqAt_split]

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
