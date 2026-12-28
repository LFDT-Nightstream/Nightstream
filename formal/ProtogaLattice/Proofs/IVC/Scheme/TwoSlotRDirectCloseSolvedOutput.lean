import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSplitOutput

/-!
# Variant R past the first refresh: the count without each word's value less its `µ`

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. The
register `hiddenSolved` sends the messages of `hiddenSplit` without the two coordinates of
each accumulator's word less its `µ`, which its last check is affine in. This file counts its
messages with `SplitShape`.

* `solvedPointsShape`, `solvedPointsShape_elements`: **the count**, `429 + 40 a` elements.
* `solvedPoints_against_limit`: the totals as functions of Akita's part, and the largest
  Akita's part within 80,000 bytes.
* `solvedPoints_at_measurement`, `solvedPoints_at_wider_table`, `solvedPoints_other_shapes`,
  `solvedPoints_format_bound`: the totals at the measured ranges of Akita's part and at the
  format's bound.
* `solvedPoints_designs`: what the reductions that are not constructed would add, by count.

Every total is a count of messages beside a measurement of Akita's part on synthetic tables.
No theorem bounds an honest proof's bytes: the format admits a larger opening
(`solvedPoints_format_bound`).
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

/-- **The messages of the register with the points committed that leaves out each word's value
less its `µ`** (`hiddenSolved`), for `a` hash accumulators: the messages of `splitPointsShape`
with two named values fewer for each accumulator. -/
def solvedPointsShape (a : ℕ) : SplitShape :=
  ⟨4, 2, a, 4, 26, 4, 7, 3, 14 + 8 * a + 3 + 2 * a + 2 * 4 + 2 * 4 * a, 29⟩

/-- **The count**: `429 + 40 a` elements of `ℤ_q`, which is `4 a` fewer than `hiddenSplit`
sends and `12 + 8 a` fewer than with each `D` named once alone: 469 with one accumulator and
509 with both, 3,752 B and 4,072 B. The `4 a` are the two coordinates of each word's value
less its `µ`'s, 32 B an accumulator. -/
theorem solvedPointsShape_elements (a : ℕ) :
    (solvedPointsShape a).elements = 429 + 40 * a ∧
      (solvedPointsShape a).elements + 4 * a = (splitPointsShape a).elements ∧
      (solvedPointsShape a).elements + (12 + 8 * a) = (sharedPointsShape a).elements ∧
      (solvedPointsShape 1).elements = 469 ∧ (solvedPointsShape 2).elements = 509 ∧
      (solvedPointsShape 1).elements * 8 = 3752 ∧ (solvedPointsShape 2).elements * 8 = 4072 ∧
      2 * 2 * 8 = 32 := by
  refine ⟨?_, ?_, ?_, by decide, by decide, by decide, by decide, by decide⟩ <;>
    simp only [SplitShape.elements, solvedPointsShape, splitPointsShape, CompactShape.elements,
      sharedPointsShape] <;> ring

/-- **The totals on the wire, as functions of Akita's part.** The bytes outside Akita's part
are 3,805 with one accumulator and 4,125 with both, 160 and 224 fewer than `sharedPointsShape`
counts, and the total is at most 80,000 exactly when `akita` is at most 76,195 and 75,875. -/
theorem solvedPoints_against_limit (akita : ℕ) :
    ((solvedPointsShape 1).wireBytes + akita = 3805 + akita ∧
        ((solvedPointsShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 76195)) ∧
      ((solvedPointsShape 2).wireBytes + akita = 4125 + akita ∧
        ((solvedPointsShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 75875)) ∧
      (solvedPointsShape 1).wireBytes + 160 = (sharedPointsShape 1).wireBytes ∧
      (solvedPointsShape 2).wireBytes + 224 = (sharedPointsShape 2).wireBytes := by
  have one : (solvedPointsShape 1).wireBytes = 3805 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4125 := by decide
  have sharedOne : (sharedPointsShape 1).wireBytes = 3965 := by decide
  have sharedTwo : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [one, two, sharedOne, sharedTwo]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^25` cells**,
75,396 to 75,528 bytes with median 75,465 (`pastRefresh_measured`): 79,201 to 79,333 bytes
with one accumulator and 79,521 to 79,653 with both, which leaves 347 to 479 bytes under
80,000; 79,590 with both at the median. They are counts beside a measurement of synthetic
tables. -/
theorem solvedPoints_at_measurement (akita : ℕ) (lo : 75396 ≤ akita) (hi : akita ≤ 75528) :
    (79201 ≤ (solvedPointsShape 1).wireBytes + akita ∧
        (solvedPointsShape 1).wireBytes + akita ≤ 79333) ∧
      (79521 ≤ (solvedPointsShape 2).wireBytes + akita ∧
        (solvedPointsShape 2).wireBytes + akita ≤ 79653) ∧
      347 ≤ 80000 - ((solvedPointsShape 2).wireBytes + akita) ∧
      80000 - ((solvedPointsShape 2).wireBytes + akita) ≤ 479 ∧
      (solvedPointsShape 2).wireBytes + 75465 = 79590 := by
  have one : (solvedPointsShape 1).wireBytes = 3805 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4125 := by decide
  rw [one, two]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^26` cells**,
75,612 to 75,741 bytes with median 75,675, the shape that holds the `2^25 + 664` cells of the
register's first message: 79,417 to 79,546 bytes with one accumulator and 79,737 to 79,866
with both, which leaves 134 to 263 bytes under 80,000; 79,800 with both at the median. They
are counts beside a measurement of synthetic tables. -/
theorem solvedPoints_at_wider_table (akita : ℕ) (lo : 75612 ≤ akita) (hi : akita ≤ 75741) :
    (79417 ≤ (solvedPointsShape 1).wireBytes + akita ∧
        (solvedPointsShape 1).wireBytes + akita ≤ 79546) ∧
      (79737 ≤ (solvedPointsShape 2).wireBytes + akita ∧
        (solvedPointsShape 2).wireBytes + akita ≤ 79866) ∧
      134 ≤ 80000 - ((solvedPointsShape 2).wireBytes + akita) ∧
      80000 - ((solvedPointsShape 2).wireBytes + akita) ≤ 263 ∧
      (solvedPointsShape 2).wireBytes + 75675 = 79800 := by
  have one : (solvedPointsShape 1).wireBytes = 3805 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4125 := by decide
  rw [one, two]
  omega

/-- **The other measured shapes of the precommitted group.** With one group of two tables of
`2^25` cells, 75,585 to 75,704 bytes and 16 bytes more of frame, the total with both
accumulators is 79,726 to 79,845 bytes. With a second group of `2^11` cells, 75,898 to 76,000
bytes and 16 bytes more of frame, it is over 80,000 bytes at every sample, and at most 80,000
with one accumulator. -/
theorem solvedPoints_other_shapes :
    (∀ akita, 75585 ≤ akita → akita ≤ 75704 →
        79726 ≤ (solvedPointsShape 2).wireBytes + 16 + akita ∧
          (solvedPointsShape 2).wireBytes + 16 + akita ≤ 79845) ∧
      (∀ akita, 75898 ≤ akita → akita ≤ 76000 →
        80000 < (solvedPointsShape 2).wireBytes + 16 + akita ∧
          (solvedPointsShape 1).wireBytes + 16 + akita ≤ 80000) := by
  have one : (solvedPointsShape 1).wireBytes = 3805 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4125 := by decide
  rw [one, two]
  exact ⟨fun akita lo hi => by omega, fun akita lo hi => by omega⟩

/-- **The format does not keep the total under 80,000 bytes.** With the largest opening that
the verifier accepts on the baseline row, 77,479 bytes (`pastRefresh_format_bound`), Akita's
part is 78,437 bytes and the total with both accumulators is 82,562. -/
theorem solvedPoints_format_bound :
    (solvedPointsShape 2).wireBytes + 78437 = 82562 ∧
      80000 < (solvedPointsShape 1).wireBytes + 78437 := by
  decide

/-- **What the reductions that are not constructed would add, by count.** With `η` committed,
48 bytes with both accumulators and 16 with one, the bytes outside Akita's part would be 4,077
and 3,789. Leaving out the other values that the last check may be affine in, the first and
third matrix's two coordinates for each accumulator, the first and third matrix's value of
each of the three lanes and the two values of the linear claims, would save at most
`(4 a + 8) · 16` bytes more: 192 with one accumulator and 256 with both. -/
theorem solvedPoints_designs :
    (solvedPointsShape 2).wireBytes - 48 = 4077 ∧ (solvedPointsShape 1).wireBytes - 16 = 3789 ∧
      (4 * 1 + 8) * 16 = 192 ∧ (4 * 2 + 8) * 16 = 256 ∧ 4077 - 256 = 3821 := by
  decide

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
