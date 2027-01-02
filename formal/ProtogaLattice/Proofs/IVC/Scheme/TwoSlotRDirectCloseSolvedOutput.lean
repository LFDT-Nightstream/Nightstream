import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSplitOutput

/-!
# Variant R past the first refresh: the count without two values of each accumulator

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. The
register `hiddenSolved` sends the messages of `hiddenSplit` without the two coordinates of
each accumulator's first leaf value of `τ` and of its word less its `µ`, which its last check
is affine in. This file counts its messages with `SplitShape`.

* `solvedPointsShape`, `solvedPointsShape_elements`: **the count**, `429 + 36 a` elements.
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

/-- **The messages of the register with the points committed that leaves out two values of
each kind** (`hiddenSolved`), for `a` hash accumulators: the messages of `splitPointsShape`
with four named elements of the opening field fewer for each accumulator. -/
def solvedPointsShape (a : ℕ) : SplitShape :=
  ⟨4, 2, a, 4, 26, 4, 7, 3, 14 + 8 * a + 3 + 2 * a + 2 * 4 + (2 + 4) * a, 29⟩

/-- **The count**: `429 + 36 a` elements of `ℤ_q`, which is `8 a` fewer than `hiddenSplit`
sends and `12 + 12 a` fewer than with each `D` named once alone: 465 with one accumulator and
501 with both, 3,720 B and 4,008 B. The `8 a` are the two coordinates of each accumulator's
first leaf value of `τ` and of its word's value less its `µ`'s, 64 B an accumulator. -/
theorem solvedPointsShape_elements (a : ℕ) :
    (solvedPointsShape a).elements = 429 + 36 * a ∧
      (solvedPointsShape a).elements + 8 * a = (splitPointsShape a).elements ∧
      (solvedPointsShape a).elements + (12 + 12 * a) = (sharedPointsShape a).elements ∧
      (solvedPointsShape 1).elements = 465 ∧ (solvedPointsShape 2).elements = 501 ∧
      (solvedPointsShape 1).elements * 8 = 3720 ∧ (solvedPointsShape 2).elements * 8 = 4008 ∧
      (2 + 2) * 2 * 8 = 64 := by
  refine ⟨?_, ?_, ?_, by decide, by decide, by decide, by decide, by decide⟩ <;>
    simp only [SplitShape.elements, solvedPointsShape, splitPointsShape, CompactShape.elements,
      sharedPointsShape] <;> ring

/-- **The totals on the wire, as functions of Akita's part.** The bytes outside Akita's part
are 3,773 with one accumulator and 4,061 with both, 192 and 288 fewer than `sharedPointsShape`
counts, and the total is at most 80,000 exactly when `akita` is at most 76,227 and 75,939. -/
theorem solvedPoints_against_limit (akita : ℕ) :
    ((solvedPointsShape 1).wireBytes + akita = 3773 + akita ∧
        ((solvedPointsShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 76227)) ∧
      ((solvedPointsShape 2).wireBytes + akita = 4061 + akita ∧
        ((solvedPointsShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 75939)) ∧
      (solvedPointsShape 1).wireBytes + 192 = (sharedPointsShape 1).wireBytes ∧
      (solvedPointsShape 2).wireBytes + 288 = (sharedPointsShape 2).wireBytes := by
  have one : (solvedPointsShape 1).wireBytes = 3773 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4061 := by decide
  have sharedOne : (sharedPointsShape 1).wireBytes = 3965 := by decide
  have sharedTwo : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [one, two, sharedOne, sharedTwo]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^25` cells**,
75,396 to 75,528 bytes with median 75,465 (`pastRefresh_measured`): 79,169 to 79,301 bytes
with one accumulator and 79,457 to 79,589 with both, which leaves 411 to 543 bytes under
80,000; 79,526 with both at the median. They are counts beside a measurement of synthetic
tables. -/
theorem solvedPoints_at_measurement (akita : ℕ) (lo : 75396 ≤ akita) (hi : akita ≤ 75528) :
    (79169 ≤ (solvedPointsShape 1).wireBytes + akita ∧
        (solvedPointsShape 1).wireBytes + akita ≤ 79301) ∧
      (79457 ≤ (solvedPointsShape 2).wireBytes + akita ∧
        (solvedPointsShape 2).wireBytes + akita ≤ 79589) ∧
      411 ≤ 80000 - ((solvedPointsShape 2).wireBytes + akita) ∧
      80000 - ((solvedPointsShape 2).wireBytes + akita) ≤ 543 ∧
      (solvedPointsShape 2).wireBytes + 75465 = 79526 := by
  have one : (solvedPointsShape 1).wireBytes = 3773 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4061 := by decide
  rw [one, two]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^26` cells**,
75,612 to 75,741 bytes with median 75,675, the shape that holds the `2^25 + 664` cells of the
register's first message: 79,385 to 79,514 bytes with one accumulator and 79,673 to 79,802
with both, which leaves 198 to 327 bytes under 80,000; 79,736 with both at the median. They
are counts beside a measurement of synthetic tables. -/
theorem solvedPoints_at_wider_table (akita : ℕ) (lo : 75612 ≤ akita) (hi : akita ≤ 75741) :
    (79385 ≤ (solvedPointsShape 1).wireBytes + akita ∧
        (solvedPointsShape 1).wireBytes + akita ≤ 79514) ∧
      (79673 ≤ (solvedPointsShape 2).wireBytes + akita ∧
        (solvedPointsShape 2).wireBytes + akita ≤ 79802) ∧
      198 ≤ 80000 - ((solvedPointsShape 2).wireBytes + akita) ∧
      80000 - ((solvedPointsShape 2).wireBytes + akita) ≤ 327 ∧
      (solvedPointsShape 2).wireBytes + 75675 = 79736 := by
  have one : (solvedPointsShape 1).wireBytes = 3773 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4061 := by decide
  rw [one, two]
  omega

/-- **The other measured shapes of the precommitted group.** With one group of two tables of
`2^25` cells, 75,585 to 75,704 bytes and 16 bytes more of frame, the total with both
accumulators is 79,662 to 79,781 bytes. With a second group of `2^11` cells, 75,898 to 76,000
bytes and 16 bytes more of frame, it is 79,975 to 80,077 bytes: at most 80,000 exactly for an
Akita's part of at most 75,923, so over at the largest sample. With one accumulator it is at
most 80,000 at every sample. -/
theorem solvedPoints_other_shapes :
    (∀ akita, 75585 ≤ akita → akita ≤ 75704 →
        79662 ≤ (solvedPointsShape 2).wireBytes + 16 + akita ∧
          (solvedPointsShape 2).wireBytes + 16 + akita ≤ 79781) ∧
      (∀ akita, 75898 ≤ akita → akita ≤ 76000 →
        79975 ≤ (solvedPointsShape 2).wireBytes + 16 + akita ∧
          (solvedPointsShape 2).wireBytes + 16 + akita ≤ 80077 ∧
          ((solvedPointsShape 2).wireBytes + 16 + akita ≤ 80000 ↔ akita ≤ 75923) ∧
          (solvedPointsShape 1).wireBytes + 16 + akita ≤ 80000) := by
  have one : (solvedPointsShape 1).wireBytes = 3773 := by decide
  have two : (solvedPointsShape 2).wireBytes = 4061 := by decide
  rw [one, two]
  exact ⟨fun akita lo hi => by omega, fun akita lo hi => by omega⟩

/-- **The format does not keep the total under 80,000 bytes.** With the largest opening that
the verifier accepts on the baseline row, 77,479 bytes (`pastRefresh_format_bound`), Akita's
part is 78,437 bytes and the total with both accumulators is 82,498. -/
theorem solvedPoints_format_bound :
    (solvedPointsShape 2).wireBytes + 78437 = 82498 ∧
      80000 < (solvedPointsShape 1).wireBytes + 78437 := by
  decide

/-- **What the reductions that are not constructed would add, by count.** With `η` committed,
48 bytes with both accumulators and 16 with one, the bytes outside Akita's part would be 4,013
and 3,757. If the deployed CCS's combination is affine in the first and third matrix's values,
leaving out their two coordinates for each accumulator in place of the leaf value of `τ`, and
the first and third matrix's value of each of the three lanes and the two values of the linear
claims, would save at most `(2 a + 8) · 16` bytes more: 160 with one accumulator and 192 with
both. -/
theorem solvedPoints_designs :
    (solvedPointsShape 2).wireBytes - 48 = 4013 ∧ (solvedPointsShape 1).wireBytes - 16 = 3757 ∧
      (2 * 1 + 8) * 16 = 160 ∧ (2 * 2 + 8) * 16 = 192 ∧ 4013 - 192 = 3821 := by
  decide

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
