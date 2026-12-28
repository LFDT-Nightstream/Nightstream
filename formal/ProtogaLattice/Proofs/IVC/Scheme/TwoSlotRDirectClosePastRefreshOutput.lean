import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCubedOutput

/-!
# The final output past the first refresh: the constructed count and the count with hidden points

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 8 and 9.

`accCubedRegisterShape` counts the messages of the constructed second register past the first
refresh (`accReduced`): `425 + 232 a` elements of `ℤ_q` for `a` hash accumulators. With the
measured opening of 75,400 bytes the total is over 80,000 bytes for one accumulator and for
both.

`hiddenPointsShape` counts a design, which no register here constructs: each accumulator's
points `α` and `τ` stay committed, the bundled sum and the evaluation claim read them through
committed half tables of `eq`, and tie rows bind the half tables to the committed points.

* `accCubedRegisterShape`, `accCubedRegisterShape_elements`: the constructed count.
* `hiddenPointsShape`, `hiddenPointsShape_elements`, `hiddenPointsShape_breakdown`: the
  design's count, `441 + 52 a`.
* `pastRefresh_against_limit`: **each count with the opening against 80,000 bytes.**
* `pastRefresh_room`: with both points of an accumulator in the clear, no count of this family
  fits beside the measured opening with both accumulators.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

/-- **The messages of the constructed second register past the first refresh** outside its two
tables, for `a` hosted kinds: 33 rounds of 4 elements, and the named values of the setup's
eight lanes, the three cube lanes' one and each hosted kind's tower member's four. -/
def accCubedRegisterShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 208, 33, 4, 14 + 8 * a + 3 + 4 * a, 29⟩

/-- **The constructed count**: `425 + 232 a` elements of `ℤ_q`, `4 + 4 a` more than the
design `compactCubedPastRefresh a`: 657 with one accumulator and 889 with both, 5,256 B and
7,112 B at 8 B an element. -/
theorem accCubedRegisterShape_elements (a : ℕ) :
    (accCubedRegisterShape a).elements = 425 + 232 * a ∧
      (accCubedRegisterShape a).elements = (compactCubedPastRefresh a).elements + 4 + 4 * a ∧
      (accCubedRegisterShape 1).elements = 657 ∧ (accCubedRegisterShape 2).elements = 889 ∧
      (accCubedRegisterShape 1).elements * 8 = 5256 ∧
      (accCubedRegisterShape 2).elements * 8 = 7112 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
    simp only [CompactShape.elements, accCubedRegisterShape, compactCubedPastRefresh] <;> ring

/-- **The design with hidden points**, for `a` hash accumulators: of each accumulator's
instance only `η` is shown, 4 elements. The named values are the constructed register's
`17 + 12 a`, one shared tie member's two lanes of four, and for each accumulator the four half
tables of `eq` at the point, the codeword's coefficient form and `μ`, each a value of `K`. -/
def hiddenPointsShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 4, 33, 4, 17 + 12 * a + 2 * 4 + (4 + 1 + 1) * 2 * a, 29⟩

/-- **The design's count**: `441 + 52 a` elements of `ℤ_q`, which is the constructed count
less `180 a − 16`: 493 with one accumulator and 545 with both, 3,944 B and 4,360 B. -/
theorem hiddenPointsShape_elements (a : ℕ) :
    (hiddenPointsShape a).elements = 441 + 52 * a ∧
      (hiddenPointsShape a).elements + 180 * a = (accCubedRegisterShape a).elements + 16 ∧
      (hiddenPointsShape 1).elements = 493 ∧ (hiddenPointsShape 2).elements = 545 ∧
      (hiddenPointsShape 1).elements * 8 = 3944 ∧ (hiddenPointsShape 2).elements * 8 = 4360 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
    simp only [CompactShape.elements, hiddenPointsShape, accCubedRegisterShape] <;> ring

/-- **The parts of the design's count with both accumulators**, in bytes: 72 for the
statement, 16 for the depths, 64 for the two `η`, 2,112 for the one sum-check, 1,168 for the
named values and 928 for the main sum-check. -/
theorem hiddenPointsShape_breakdown :
    (1 + 2 * 4) * 8 = 72 ∧ 2 * 8 = 16 ∧ 2 * 4 * 8 = 64 ∧ 2 * (33 * 4) * 8 = 2112 ∧
      2 * (17 + 12 * 2 + 2 * 4 + (4 + 1 + 1) * 2 * 2) * 8 = 1168 ∧ 2 * (29 * 2) * 8 = 928 ∧
      72 + 16 + 64 + 2112 + 1168 + 928 = (hiddenPointsShape 2).elements * 8 := by
  decide

/-- **Each count past the first refresh with the opening against 80,000 bytes.** The opening
`akita` is a measurement on synthetic tables, a parameter here (DR-045, section 9: 75,400
bytes at `2^29` cells). The constructed register's totals at 75,400 bytes are 80,656 with one
accumulator and 82,512 with both, over the limit. The design with hidden points is at most
79,344 and 79,760 for every opening of at most 75,400 bytes, and it fits for every opening of
at most 75,640 bytes. -/
theorem pastRefresh_against_limit (akita : ℕ) :
    (accCubedRegisterShape 1).elements * 8 + 75400 = 80656 ∧
      (accCubedRegisterShape 2).elements * 8 + 75400 = 82512 ∧
      (akita ≤ 75400 → (hiddenPointsShape 1).elements * 8 + akita ≤ 79344) ∧
      (akita ≤ 75400 → (hiddenPointsShape 2).elements * 8 + akita ≤ 79760) ∧
      (akita ≤ 75640 → ∀ a ≤ 2, (hiddenPointsShape a).elements * 8 + akita ≤ 80000) := by
  have one : (hiddenPointsShape 1).elements * 8 = 3944 := by decide
  have two : (hiddenPointsShape 2).elements * 8 = 4360 := by decide
  refine ⟨by decide, by decide, fun le => by omega, fun le => by omega, fun le a few => ?_⟩
  rw [(hiddenPointsShape_elements a).1]
  omega

/-- **With an accumulator's two points in the clear the count with both accumulators cannot
fit.** Beside an opening of 75,400 bytes there is room for 575 elements. The statement, the
depths, two accumulators' points of 204 elements each and the main sum-check's 116 are
already 535, so the one sum-check and the named values would have 40 elements, and 33 rounds
of one element of `E` are 66. With `τ` alone hidden the same parts are 335, and with the 264
elements of 33 rounds of degree 4 they are over 575 before any named value. -/
theorem pastRefresh_room :
    (80000 - 75400) / 8 = 575 ∧ 1 + 2 * 4 + 2 + 2 * 204 + 2 * (29 * 2) = 535 ∧
      575 - 535 < 2 * 33 ∧ 1 + 2 * 4 + 2 + 2 * 104 + 2 * (29 * 2) = 335 ∧
      575 < 335 + 2 * (33 * 4) := by
  decide

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
