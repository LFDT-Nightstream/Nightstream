import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseWireOutput

/-!
# Variant R: the count of the final output with cube members

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 1 and 5. The
compact game's one sum-check has degree 8 (`TwoSlotRDirectCloseCompactOutput.lean`). With cube
members its degree is 4. Here are the shapes of the output with cube members and their counts.

The shapes before the first refresh are those of a constructed register
(`tests/V1R/TwoSlotRDirectCloseCubed.lean`). The shape past the first refresh is a count of a
design: no register is constructed for it.

* `compactCubedBeforeRefresh`, `compactCubedBothKinds`: no hash accumulator: a round of 3
  elements, and one named value more for each of the three cube lanes.
* `compactCubedPastRefresh`: with hash accumulators: a round of 4 elements, the three cube
  lanes' values and one value of `K` for each accumulator's cube.
* `compactCubed_elements`: **the counts**, as functions of the sizes and at v1's.
* `compactCubed_bytes`: **the counts in bytes** at v1's sizes.
* `compactCubed_saving`: the count against the compact game's.
* `compactCubed_against_limit`: **the totals on the wire as functions of Akita's part**, and
  the largest Akita's part for which each is at most 80,000 bytes.
* `compactCubed_at_measurement`: the totals before the first refresh at the measured Akita's
  part.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

/-- **A run before its first refresh, with cube members**: the light kind alone. The one
sum-check has `26 + index` rounds of 3 elements, and the named values are two lanes' four and
the three cube lanes' one. -/
def compactCubedBeforeRefresh (index main : ℕ) : CompactShape :=
  ⟨4, 2, 0, 208, 26 + index, 3, 2 * 4 + 3, main⟩

/-- **Both kinds with no hash accumulator, with cube members**: three lanes' four named values
and the three cube lanes' one. -/
def compactCubedBothKinds (index main : ℕ) : CompactShape :=
  ⟨4, 2, 0, 208, 26 + index, 3, 3 * 4 + 3, main⟩

/-- **A run past its first refresh with `accumulators` hash accumulators, with cube members**:
the sum-check of 33 rounds carries the bundled claims at degree 4 and sends 4 elements a
round. The named values are three lanes' four, the three cube lanes' one, and for each
accumulator four values of `K` and the cube's one. -/
def compactCubedPastRefresh (accumulators : ℕ) : CompactShape :=
  ⟨4, 2, accumulators, 208, 33, 4, 3 * 4 + 3 + (4 + 1) * 2 * accumulators, 29⟩

/-- **The counts with cube members**, in elements of `ℤ_q` outside the commitments and the
opening: `189 + 6 index + 4 main` for the light kind alone, 8 more with both kinds, and
`421 + 228 a` past the first refresh. -/
theorem compactCubed_elements (index main a : ℕ) :
    (compactCubedBeforeRefresh index main).elements = 189 + 6 * index + 4 * main ∧
      (compactCubedBothKinds index main).elements = 197 + 6 * index + 4 * main ∧
      (compactCubedPastRefresh a).elements = 421 + 228 * a ∧
      (compactCubedBeforeRefresh index main).commitments = 1 ∧
      (compactCubedBothKinds index main).commitments = 1 ∧
      (0 < a → (compactCubedPastRefresh a).commitments = 2) := by
  refine ⟨?_, ?_, ?_, rfl, rfl, fun pos => ?_⟩
  · simp only [CompactShape.elements, compactCubedBeforeRefresh]
    ring
  · simp only [CompactShape.elements, compactCubedBothKinds]
    ring
  · simp only [CompactShape.elements, compactCubedPastRefresh]
    ring
  · have nonzero : a ≠ 0 := by omega
    simp [CompactShape.commitments, compactCubedPastRefresh, nonzero]

/-- **The counts in bytes at v1's sizes**, 8 bytes an element: 2,216 for one step, 2,424 up to
7 steps, 2,744 before the first refresh at `2^28` cells and 2,776 at `2^29`; past the first
refresh 5,192 with one accumulator and 7,016 with both, the largest. -/
theorem compactCubed_bytes :
    (compactCubedBeforeRefresh 0 22).elements * 8 = 2216 ∧
      (compactCubedBeforeRefresh 3 24).elements * 8 = 2424 ∧
      (compactCubedBeforeRefresh 7 28).elements * 8 = 2744 ∧
      (compactCubedBeforeRefresh 7 29).elements * 8 = 2776 ∧
      (compactCubedPastRefresh 1).elements * 8 = 5192 ∧
      (compactCubedPastRefresh 2).elements * 8 = 7016 := by
  decide

/-- **The parts of the count past the first refresh with both accumulators and cube members**,
in bytes: 72 for the statement, 16 for the depths, 3,328 for the shown parts of two instances,
2,112 for the one sum-check, 560 for the named values and 928 for the main sum-check. -/
theorem compactCubed_breakdown :
    (1 + 2 * 4) * 8 = 72 ∧ 2 * 8 = 16 ∧ 2 * 208 * 8 = 3328 ∧ 2 * (33 * 4) * 8 = 2112 ∧
      2 * (3 * 4 + 3 + (4 + 1) * 2 * 2) * 8 = 560 ∧ 2 * (29 * 2) * 8 = 928 ∧
      72 + 16 + 3328 + 2112 + 560 + 928 = (compactCubedPastRefresh 2).elements * 8 := by
  decide

/-- **The count against the compact game's**: `202 + 8 index` elements fewer before the first
refresh, and with `a` accumulators `258 − 4 a` fewer than the compact count and `262 − 4 a`
fewer than the constructed setup's `683 + 224 a`. -/
theorem compactCubed_saving (index main a : ℕ) :
    (compactCubedBeforeRefresh index main).elements + (202 + 8 * index) =
        (compactBeforeRefresh index main).elements ∧
      (compactCubedPastRefresh a).elements + 258 = (compactPastRefresh a).elements + 4 * a ∧
      (compactCubedPastRefresh a).elements + 262 = 683 + 224 * a + 4 * a := by
  refine ⟨?_, ?_, ?_⟩ <;>
    simp only [CompactShape.elements, compactCubedBeforeRefresh, compactBeforeRefresh,
      compactCubedPastRefresh, compactPastRefresh] <;> ring

/-- **The totals on the wire as functions of Akita's part, against 80,000 bytes.** `akita` is
the bytes of the commitments with their lengths and of the opening, a measurement and a
parameter here. The bytes outside it are the count's and the frame's (`CompactShape.wireBytes`):
2,781 before the first refresh at `2^28` cells and 2,813 at `2^29`, and for the design past the
first refresh 5,245 with one accumulator and 7,069 with both. Each total is at most 80,000
exactly when `akita` is at most 77,219, 77,187, 74,755 and 72,931. -/
theorem compactCubed_against_limit (akita : ℕ) :
    ((compactCubedBeforeRefresh 7 28).wireBytes + akita = 2781 + akita ∧
        ((compactCubedBeforeRefresh 7 28).wireBytes + akita ≤ 80000 ↔ akita ≤ 77219)) ∧
      ((compactCubedBeforeRefresh 7 29).wireBytes + akita = 2813 + akita ∧
        ((compactCubedBeforeRefresh 7 29).wireBytes + akita ≤ 80000 ↔ akita ≤ 77187)) ∧
      ((compactCubedPastRefresh 1).wireBytes + akita = 5245 + akita ∧
        ((compactCubedPastRefresh 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 74755)) ∧
      ((compactCubedPastRefresh 2).wireBytes + akita = 7069 + akita ∧
        ((compactCubedPastRefresh 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 72931)) := by
  have early : (compactCubedBeforeRefresh 7 28).wireBytes = 2781 := by decide
  have late : (compactCubedBeforeRefresh 7 29).wireBytes = 2813 := by decide
  have one : (compactCubedPastRefresh 1).wireBytes = 5245 := by decide
  have two : (compactCubedPastRefresh 2).wireBytes = 7069 := by decide
  rw [early, late, one, two]
  omega

/-- **The totals before the first refresh at the measured Akita's part.** The size probe at
commit a4b07cc8 (`direct_close_size_probe.md`, section B) measured, on synthetic dense tables
with one committed group, an opening of 75,273 and 75,284 bytes at `2^28` cells and of 74,373
and 74,429 at `2^29`, and a commitment of 471 bytes, sent with its length of 8. Akita's part is
then 75,752 to 75,763 bytes and 74,852 to 74,908. The totals are 78,533 to 78,544 bytes at
`2^28` cells and 77,665 to 77,721 at `2^29`. -/
theorem compactCubed_at_measurement :
    75273 + (471 + 8) = 75752 ∧ 75284 + (471 + 8) = 75763 ∧
      74373 + (471 + 8) = 74852 ∧ 74429 + (471 + 8) = 74908 ∧
      (∀ akita, 75752 ≤ akita → akita ≤ 75763 →
        78533 ≤ (compactCubedBeforeRefresh 7 28).wireBytes + akita ∧
          (compactCubedBeforeRefresh 7 28).wireBytes + akita ≤ 78544) ∧
      ∀ akita, 74852 ≤ akita → akita ≤ 74908 →
        77665 ≤ (compactCubedBeforeRefresh 7 29).wireBytes + akita ∧
          (compactCubedBeforeRefresh 7 29).wireBytes + akita ≤ 77721 := by
  have early : (compactCubedBeforeRefresh 7 28).wireBytes = 2781 := by decide
  have late : (compactCubedBeforeRefresh 7 29).wireBytes = 2813 := by decide
  rw [early, late]
  refine ⟨by norm_num, by norm_num, by norm_num, by norm_num, fun akita lo hi => by omega,
    fun akita lo hi => by omega⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
