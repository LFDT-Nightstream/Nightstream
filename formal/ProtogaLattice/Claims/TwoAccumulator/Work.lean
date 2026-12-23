import ProtogaLattice.Proofs.Folding.TwoSlot.Bound
import ProtogaLattice.Proofs.Folding.TwoSlot.Products

/-! # Two-slot reader and recorder: linear work bounds -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Exec ProtogaLattice.Exec.TwoSlot ProtogaLattice.Protocols.TwoSlot

/-- At a cap of at most 64 and for valid inputs, the reader recovers the recorded run of `n`
folds, spends exactly `2n + 1` control units at unit prices, and ends at the schedule after `n`
folds. -/
theorem recovered_history {m κ : ℕ} (A : Key κ m) {depth : ℕ} (fits : depth ≤ 64)
    (xs : List (Input m)) (valid : ∀ x ∈ xs, x.Valid) :
    let t := record A depth (initial m) xs
    extract A depth t.last t.frames t.mixed = some (xs.map Input.fresh) ∧
    work depth (unitPrices κ m) A (initial m) t.frames t.mixed = 2 * xs.length + 1 ∧
    t.last.schedule = afterFolds depth xs.length :=
  Exec.TwoSlot.recovered_history A fits xs valid

/-- For fixed dimensions, cap and local prices there is a constant `c` such that the reader's
work on any frames and mixed openings, accepted or not, is at most `n (c + 2) + c + 1` for `n`
frames. -/
theorem extraction_linear {m κ : ℕ} (cap : ℕ) (p : Prices κ m) (A : Key κ m) :
    ∃ c, ∀ fs : List (Frame κ), ∀ os : List (Block m),
      work cap p A (initial m) fs os ≤ fs.length * (c + 2) + (c + 1) :=
  Exec.TwoSlot.extraction_linear cap p A

/-- At the ring-product prices for width `m` and rank `κ`, the reader's work on `n` frames is at
most `n (2κm + 11m + 4098) + 2κm + 1`. -/
theorem ring_budget {κ m : ℕ} (cap : ℕ) (A : Key κ m) (fs : List (Frame κ))
    (os : List (Block m)) :
    work cap (ringPrices κ m) A (initial m) fs os ≤
      fs.length * (2 * κ * m + 11 * m + 4098) + (2 * κ * m + 1) :=
  Exec.TwoSlot.ring_budget cap A fs os

/-- For fixed dimensions, cap and local prices there is a constant `c` such that recording `n`
inputs and reading the recorded run together cost at most `(n + 1) c`. -/
theorem record_and_extract_linear {m κ : ℕ} (cap : ℕ) (emit : Cursor m → Input m → ℕ)
    (finish : Cursor m → ℕ) (p : Prices κ m) (A : Key κ m) :
    ∃ c, ∀ xs : List (Input m),
      let t := record A cap (initial m) xs
      recordWork cap emit finish (initial m) xs + work cap p A (initial m) t.frames t.mixed ≤
        (xs.length + 1) * c :=
  Exec.TwoSlot.record_and_extract_linear cap emit finish p A

end ProtogaLattice.Claims.TwoAccumulator
