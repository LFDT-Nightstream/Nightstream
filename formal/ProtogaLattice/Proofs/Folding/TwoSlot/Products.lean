import ProtogaLattice.Proofs.Folding.TwoSlot.Work

/-! # Fixed-width budget for v1 ring products and list traversal -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params

def powerProducts : ℕ → ℕ → ℕ
  | 0, _ => 0
  | bits + 1, n => powerProducts bits (n / 2) + 1 + n % 2

theorem powerProducts_le (bits n : ℕ) : powerProducts bits n ≤ 2 * bits := by
  induction bits generalizing n with
  | zero => simp [powerProducts]
  | succ bits ih =>
    rw [powerProducts]
    have := ih (n / 2)
    omega

def inverseProducts (c : Word) : ℕ :=
  if c = 1 then 0 else powerProducts 2048 (v1Modulus^32 - 2)

theorem inverseProducts_le (c : Word) : inverseProducts c ≤ 4096 := by
  unfold inverseProducts
  split
  · exact Nat.zero_le _
  · exact powerProducts_le _ _

def ringPrices (κ m : ℕ) : Prices κ m where
  frame _ f _ :=
    let reset := match f.mode with | .light => 0 | .refresh _ => 10 * m
    2 * κ * m + m + reset + inverseProducts f.challenge
  terminal _ := 2 * κ * m

theorem ring_budget {κ m : ℕ} (cap : ℕ) (A : Key κ m) (fs : List (Frame κ))
    (os : List (Block m)) :
    work cap (ringPrices κ m) A (initial m) fs os ≤
      fs.length * (2 * κ * m + 11 * m + 4098) + (2 * κ * m + 1) := by
  have upper (s : Cursor m) (rows : List (Frame κ)) (mixed : List (Block m)) :
      work cap (ringPrices κ m) A s rows mixed ≤
        rows.length * (2 * κ * m + 11 * m + 4098) + (2 * κ * m + 1) := by
    induction rows generalizing s mixed with
    | nil =>
      cases mixed <;> simp only [work, ringPrices, List.length_nil, zero_mul] <;> omega
    | cons f rows ih =>
      cases mixed with
      | nil => simp only [work]; omega
      | cons out mixed =>
        have tail := ih (s.next cap out) mixed
        have charge : (ringPrices κ m).frame s f out ≤ 2 * κ * m + 11 * m + 4096 := by
          have := inverseProducts_le f.challenge
          simp only [ringPrices]
          cases f.mode <;> simp only <;> omega
        simp only [work, List.length_cons, Nat.succ_mul rows.length]
        split <;> omega
  exact upper _ fs os

end ProtogaLattice.Exec.TwoSlot
