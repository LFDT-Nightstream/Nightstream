import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePastRefreshOutput
import ProtogaLattice.Proofs.Compression.Game.CodedSumCheck

/-!
# The final output past the first refresh: further reductions of the counted part

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.

`sharedPointsShape` counts the messages of the register that keeps the points committed and
names each accumulator's `D` once (`hiddenShared`, at variant R's sizes
`tests/V1R/TwoSlotRDirectCloseHiddenShared.lean`, `rHiddenShared_shape`): `441 + 48 a`
elements of `ℤ_q`, `4 a` fewer than `hiddenPointsShape`.

The other statements are arithmetic on reductions that are designs and not constructed.

* `sharedPointsShape`, `sharedPointsShape_elements`: **the constructed count.**
* `sharedPoints_against_limit`, `sharedPoints_at_measurement`: **its totals on the wire** as
  functions of Akita's part and at the measurement.
* `threeElements_lose`, `degreeFour_same_start`: three elements cannot encode a round
  polynomial of degree 4 with a given sum.
* `degreeTwo_rows_overflow`: rows of degree 2 need more cube cells than the table has, by
  the recorded bound.
* `furtherReductions_count`: the sum of the reductions found is under 600 bytes.
* `sharedPoints_other_shapes`, `furtherReductions_at_shapes`: the measured shapes of the
  precommitted group at which the total with both accumulators is at most 80,000 bytes.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Polynomial

/-- **The messages of the register with the points committed and each `D` named once**
(`hiddenShared`), for `a` hash accumulators: the named values are those of
`hiddenPointsShape` less two for each accumulator, the tower lane's two coordinates of `D`. -/
def sharedPointsShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 4, 33, 4, 14 + 8 * a + 3 + 2 * a + 2 * 4 + 3 * 4 * a, 29⟩

/-- **The count with each `D` named once**: `441 + 48 a` elements of `ℤ_q`, `4 a` fewer than
with the points committed alone: 489 with one accumulator and 537 with both, 3,912 B and
4,296 B. -/
theorem sharedPointsShape_elements (a : ℕ) :
    (sharedPointsShape a).elements = 441 + 48 * a ∧
      (sharedPointsShape a).elements + 4 * a = (hiddenPointsShape a).elements ∧
      (sharedPointsShape 1).elements = 489 ∧ (sharedPointsShape 2).elements = 537 ∧
      (sharedPointsShape 1).elements * 8 = 3912 ∧
      (sharedPointsShape 2).elements * 8 = 4296 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
    simp only [CompactShape.elements, sharedPointsShape, hiddenPointsShape] <;> ring

/-- **The totals on the wire with each `D` named once, as functions of Akita's part.** The
bytes outside Akita's part are 3,965 with one accumulator and 4,349 with both, and the total
is at most 80,000 exactly when `akita` is at most 76,035 and 75,651. -/
theorem sharedPoints_against_limit (akita : ℕ) :
    ((sharedPointsShape 1).wireBytes + akita = 3965 + akita ∧
        ((sharedPointsShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 76035)) ∧
      ((sharedPointsShape 2).wireBytes + akita = 4349 + akita ∧
        ((sharedPointsShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 75651)) := by
  have one : (sharedPointsShape 1).wireBytes = 3965 := by decide
  have two : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [one, two]
  omega

/-- **The totals at the measured Akita's part**, 75,396 to 75,528 bytes with median 75,465
(`pastRefresh_measured`): 79,361 to 79,493 bytes with one accumulator and 79,745 to 79,877
with both, which leaves 123 to 255 bytes under 80,000; 79,814 with both at the median. They
are counts beside a measurement of synthetic tables with a precommitted table of `2^25`
cells. -/
theorem sharedPoints_at_measurement (akita : ℕ) (lo : 75396 ≤ akita) (hi : akita ≤ 75528) :
    (79361 ≤ (sharedPointsShape 1).wireBytes + akita ∧
        (sharedPointsShape 1).wireBytes + akita ≤ 79493) ∧
      (79745 ≤ (sharedPointsShape 2).wireBytes + akita ∧
        (sharedPointsShape 2).wireBytes + akita ≤ 79877) ∧
      123 ≤ 80000 - ((sharedPointsShape 2).wireBytes + akita) ∧
      80000 - ((sharedPointsShape 2).wireBytes + akita) ≤ 255 ∧
      (sharedPointsShape 2).wireBytes + 75465 = 79814 := by
  have one : (sharedPointsShape 1).wireBytes = 3965 := by decide
  have two : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [one, two]
  omega

/-- **With each `D` named once the other measured shapes are still over at their medians.**
With both accumulators the total is over 80,000 bytes at the median Akita's part of 75,675
bytes with a precommitted table of `2^26` cells, at the median 75,664 with one group of two
tables of `2^25` and 16 bytes more of frame, and at every sample of 75,898 or more with a
second group of `2^11`. -/
theorem sharedPoints_other_shapes :
    80000 < (sharedPointsShape 2).wireBytes + 75675 ∧
      80000 < (sharedPointsShape 2).wireBytes + 16 + 75664 ∧
      ∀ akita, 75898 ≤ akita → 80000 < (sharedPointsShape 2).wireBytes + 16 + akita := by
  have two : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [two]
  refine ⟨by norm_num, by norm_num, fun akita lo => by omega⟩

/-- **Three elements cannot hold four.** No map from four elements of a field with more than
one element to three is injective. The round polynomials of degree at most 4 with a given sum
are the messages of four elements (`RoundCodec.derived 3`), so no encoding in three elements
has a message for each. -/
theorem threeElements_lose {E : Type} [Fintype E] (big : 1 < Fintype.card E) :
    ¬∃ f : (Fin 4 → E) → (Fin 3 → E), Function.Injective f := by
  classical
  rintro ⟨f, injective⟩
  have le := Fintype.card_le_of_injective f injective
  simp only [Fintype.card_fun, Fintype.card_fin] at le
  exact absurd le (not_le.mpr (Nat.pow_lt_pow_right big (by norm_num)))

/-- **Two round polynomials of degree 4 with the same sum and the same first three
coefficients**: `X^3 − X^4` and zero. -/
theorem degreeFour_same_start {E : Type} [Field E] :
    (X ^ 3 - X ^ 4 : E[X]) ≠ 0 ∧ (X ^ 3 - X ^ 4 : E[X]).natDegree ≤ 4 ∧
      (X ^ 3 - X ^ 4 : E[X]).eval 0 + (X ^ 3 - X ^ 4 : E[X]).eval 1 = 0 ∧
      (X ^ 3 - X ^ 4 : E[X]).coeff 0 = 0 ∧ (X ^ 3 - X ^ 4 : E[X]).coeff 1 = 0 ∧
      (X ^ 3 - X ^ 4 : E[X]).coeff 2 = 0 := by
  refine ⟨fun zero => ?_, ?_, by simp, by simp [coeff_X_pow], by simp [coeff_X_pow],
    by simp [coeff_X_pow]⟩
  · have third := congrArg (fun p : E[X] => p.coeff 3) zero
    simp [coeff_X_pow] at third
  · exact (natDegree_sub_le _ _).trans
      (max_le ((natDegree_X_pow_le 3).trans (by norm_num)) (natDegree_X_pow_le 4))

/-- **Rows of degree 2 need more cube cells than the table has, by the recorded bound.** A
seventh power with rows of degree 2 takes three committed cells where it takes one. With both
accumulators the recorded bound on the cube cells of an empty block is 103,974,891
(`rAccCubes_both`), and three times as many are more than the 225,968,128 cells after the
trees. The bound counts every row as a row with a seventh power. -/
theorem degreeTwo_rows_overflow :
    2 ^ 29 - 310902784 = 225968128 ∧ 225968128 < 3 * 103974891 := by
  norm_num

/-- **The reductions found in the counted part add to less than 600 bytes.** In bytes, with
both accumulators and then with one: 96 for the index rounds; 64 and 32 for each `D` named
once, the only one that is constructed; 64 and 32 for `µ` with the coefficient form; 48 and 16
for `η` committed; at most 80 for the values that enter linearly. That is 352 and 256. With
14 for the depths as bytes and 32 for the counts and lengths that the shape fixes it is 398,
and 470 if the statement's 72 are not counted. With all of them the bytes outside Akita's part
with both accumulators would be 4,015. -/
theorem furtherReductions_count :
    (7 * 2 - 2) * 8 = 96 ∧ 2 * (2 * 2 * 8) = 64 ∧ 2 * 4 * 8 - 2 * 8 = 48 ∧
      1 * 4 * 8 - 2 * 8 = 16 ∧ 5 * 2 * 8 = 80 ∧ 96 + 64 + 64 + 48 + 80 = 352 ∧
      96 + 32 + 32 + 16 + 80 = 256 ∧ 352 + 14 + 32 = 398 ∧ 398 + 72 = 470 ∧ 470 < 600 ∧
      (hiddenPointsShape 2).wireBytes - 398 = 4015 ∧ 80000 - 4015 = 75985 := by
  decide

/-- **What the reductions of the protocol would reach, by count.** With the 352 bytes of the
reductions of the protocol, of which 64 are constructed, the bytes outside Akita's part with
both accumulators would be 4,061. The total would then be at most 79,589 at the baseline
shape, at most 79,802 with a precommitted table of `2^26` cells and at most 79,781 with one
group of two tables of `2^25`, and over 80,000 at the largest sample with a second group of
`2^11`, 76,000 bytes. -/
theorem furtherReductions_at_shapes :
    (hiddenPointsShape 2).wireBytes - 352 = 4061 ∧ 4061 + 75528 = 79589 ∧
      4061 + 75741 = 79802 ∧ 4061 + 16 + 75704 = 79781 ∧ 80000 < 4061 + 16 + 76000 ∧
      4061 + 16 + 75898 ≤ 80000 := by
  decide

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
