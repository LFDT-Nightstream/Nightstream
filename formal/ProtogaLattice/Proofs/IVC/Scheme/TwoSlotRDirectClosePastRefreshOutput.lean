import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCubedOutput

/-!
# The final output past the first refresh: the two constructed counts

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 8 to 10.

`accCubedRegisterShape` counts the messages of the constructed second register past the first
refresh (`accReduced`): `425 + 232 a` elements of `ℤ_q` for `a` hash accumulators. Its total on
the wire is over 80,000 bytes at the measured Akita's part, for one accumulator and for both.

`hiddenPointsShape` counts the messages of the register that keeps each accumulator's points
`α` and `τ` committed (`hiddenRegister`, at variant R's sizes
`tests/V1R/TwoSlotRDirectCloseHidden.lean`, `rHidden_shape`): the bundled sum and the
evaluation claim read the points through committed half tables of `eq`, and tie rows bind the
half tables to the committed points.

* `accCubedRegisterShape`, `accCubedRegisterShape_elements`: the constructed count.
* `hiddenPointsShape`, `hiddenPointsShape_elements`, `hiddenPointsShape_breakdown`: the
  count with the points committed, `441 + 52 a`.
* `hiddenPointsShape_fields`: the count field by field. No field is a wire item of the frame.
* `pastRefresh_against_limit`: **each total on the wire as a function of Akita's part**, and
  the largest Akita's part for which it is at most 80,000 bytes.
* `pastRefresh_measured`: the measured Akita's part at the baseline shape, 75,396 to 75,528
  bytes with median 75,465. The 75,400 bytes of earlier versions are below its median.
* `pastRefresh_at_measurement`, `pastRefresh_at_median`: **the totals at the measurement.**
* `pastRefresh_other_shapes`: at the other measured shapes of the precommitted group the total
  with both accumulators is over 80,000 bytes.
* `pastRefresh_format_bound`: the verifier accepts openings with which the total is over
  80,000 bytes.
* `pastRefresh_room`: with both points of an accumulator in the clear, no count of this family
  fits beside an Akita's part of 75,396 bytes or more with both accumulators.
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

/-- **The messages of the register with the points committed** (`hiddenRegister`), for `a`
hash accumulators: of each accumulator's instance only `η` is shown, 4 elements. The named
values are the register with shown points' `17 + 12 a`, the two tie lanes' four each, and for
each accumulator its three leaf lanes' four each. -/
def hiddenPointsShape (a : ℕ) : CompactShape :=
  ⟨4, 2, a, 4, 33, 4, 17 + 12 * a + 2 * 4 + 3 * 4 * a, 29⟩

/-- **The count with the points committed**: `441 + 52 a` elements of `ℤ_q`, which is the
count with shown points less `180 a − 16`: 493 with one accumulator and 545 with both, 3,944 B
and 4,360 B. -/
theorem hiddenPointsShape_elements (a : ℕ) :
    (hiddenPointsShape a).elements = 441 + 52 * a ∧
      (hiddenPointsShape a).elements + 180 * a = (accCubedRegisterShape a).elements + 16 ∧
      (hiddenPointsShape 1).elements = 493 ∧ (hiddenPointsShape 2).elements = 545 ∧
      (hiddenPointsShape 1).elements * 8 = 3944 ∧
      (hiddenPointsShape 2).elements * 8 = 4360 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide⟩ <;>
    simp only [CompactShape.elements, hiddenPointsShape, accCubedRegisterShape] <;> ring

/-- **The parts of the count with the points committed, with both accumulators**, in bytes:
72 for the statement, 16 for the depths, 64 for the two `η`, 2,112 for the one sum-check,
1,168 for the named values and 928 for the main sum-check. -/
theorem hiddenPointsShape_breakdown :
    (1 + 2 * 4) * 8 = 72 ∧ 2 * 8 = 16 ∧ 2 * 4 * 8 = 64 ∧ 2 * (33 * 4) * 8 = 2112 ∧
      2 * (17 + 12 * 2 + 2 * 4 + 3 * 4 * 2) * 8 = 1168 ∧ 2 * (29 * 2) * 8 = 928 ∧
      72 + 16 + 64 + 2112 + 1168 + 928 = (hiddenPointsShape 2).elements * 8 := by
  decide

/-- **The count with the points committed, field by field**, in elements of `ℤ_q`: 9 of
statement, 2 depths, 4 for each `η`, `33 · 4` elements of `E` of rounds, `25 + 24 a` named
values of `E`, and `29 · 2` of the main rounds. No field is the header, a committed table's
value at the main sum-check's point, the opening's length or the main rounds' count: those are
the frame (`CompactFrame`). -/
theorem hiddenPointsShape_fields (a : ℕ) :
    (hiddenPointsShape a).elements =
      (1 + 2 * 4) + 2 + a * 4 + 2 * (33 * 4) + 2 * (25 + 24 * a) + 2 * (29 * 2) := by
  rw [(hiddenPointsShape_elements a).1]
  ring

/-- **Each total on the wire past the first refresh as a function of Akita's part, against
80,000 bytes.** `akita` is the bytes of the two commitments with their lengths and of the
opening, a measurement on synthetic tables and a parameter here. The bytes outside it are the
count's and the frame's 53 (`CompactShape.wireBytes`). For the register with shown points they
are 5,309 with one accumulator and 7,165 with both, and the total is at most 80,000 exactly
when `akita` is at most 74,691 and 72,835. For the register with the points committed they are
3,997 and 4,413, and the total is at most 80,000 exactly when `akita` is at most 76,003 and
75,587. -/
theorem pastRefresh_against_limit (akita : ℕ) :
    ((accCubedRegisterShape 1).wireBytes + akita = 5309 + akita ∧
        ((accCubedRegisterShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 74691)) ∧
      ((accCubedRegisterShape 2).wireBytes + akita = 7165 + akita ∧
        ((accCubedRegisterShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 72835)) ∧
      ((hiddenPointsShape 1).wireBytes + akita = 3997 + akita ∧
        ((hiddenPointsShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 76003)) ∧
      ((hiddenPointsShape 2).wireBytes + akita = 4413 + akita ∧
        ((hiddenPointsShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 75587)) := by
  have shownOne : (accCubedRegisterShape 1).wireBytes = 5309 := by decide
  have shownTwo : (accCubedRegisterShape 2).wireBytes = 7165 := by decide
  have one : (hiddenPointsShape 1).wireBytes = 3997 := by decide
  have two : (hiddenPointsShape 2).wireBytes = 4413 := by decide
  rw [shownOne, shownTwo, one, two]
  omega

/-- **The measured Akita's part past the first refresh.** The size probe at commit d82969ba
(`size-measure/REPORT.md`, "Results at a final table of `2^29` cells", rows 1 and 5a to 5d)
measured, on synthetic tables at a final table of `2^29` cells with one precommitted table of
`2^25`, 110 openings of 74,438 to 74,570 bytes with median 74,507, and two commitments of 471
bytes, each sent with its length of 8. Akita's part is 75,396 to 75,528 bytes with median
75,465. The 60 dense samples are 75,402 to 75,512. The 75,400 bytes of earlier versions are
below the median and below every dense sample. -/
theorem pastRefresh_measured :
    74438 + 2 * (471 + 8) = 75396 ∧ 74507 + 2 * (471 + 8) = 75465 ∧
      74570 + 2 * (471 + 8) = 75528 ∧ 74444 + 2 * (471 + 8) = 75402 ∧
      74554 + 2 * (471 + 8) = 75512 ∧ 75400 < 75402 ∧ 75400 < 75465 := by
  norm_num

/-- **The totals on the wire at the measured Akita's part**, 75,396 to 75,528 bytes
(`pastRefresh_measured`). With the points committed the total is 79,393 to 79,525 bytes with
one accumulator and 79,809 to 79,941 with both, which leaves 59 to 191 bytes under 80,000.
With shown points the total is over 80,000 bytes. The measurement is of synthetic tables with
a precommitted table of `2^25` cells, so these are counts beside a measurement and no measured
argument. -/
theorem pastRefresh_at_measurement (akita : ℕ) (lo : 75396 ≤ akita) (hi : akita ≤ 75528) :
    (79393 ≤ (hiddenPointsShape 1).wireBytes + akita ∧
        (hiddenPointsShape 1).wireBytes + akita ≤ 79525) ∧
      (79809 ≤ (hiddenPointsShape 2).wireBytes + akita ∧
        (hiddenPointsShape 2).wireBytes + akita ≤ 79941) ∧
      (59 ≤ 80000 - ((hiddenPointsShape 2).wireBytes + akita) ∧
        80000 - ((hiddenPointsShape 2).wireBytes + akita) ≤ 191) ∧
      80000 < (accCubedRegisterShape 1).wireBytes + akita ∧
      80000 < (accCubedRegisterShape 2).wireBytes + akita := by
  have shownOne : (accCubedRegisterShape 1).wireBytes = 5309 := by decide
  have shownTwo : (accCubedRegisterShape 2).wireBytes = 7165 := by decide
  have one : (hiddenPointsShape 1).wireBytes = 3997 := by decide
  have two : (hiddenPointsShape 2).wireBytes = 4413 := by decide
  rw [shownOne, shownTwo, one, two]
  omega

/-- **The totals at the median of the measured Akita's part**, 75,465 bytes: 79,462 with one
accumulator and 79,878 with both. -/
theorem pastRefresh_at_median :
    (hiddenPointsShape 1).wireBytes + 75465 = 79462 ∧
      (hiddenPointsShape 2).wireBytes + 75465 = 79878 := by
  decide

/-- **At the other measured shapes the total with both accumulators is over 80,000 bytes.**
The same probe measured Akita's part at 75,612 to 75,741 bytes with a precommitted table of
`2^26` cells; at 75,585 to 75,704 with one precommitted group of two tables of `2^25`, where a
third table's value adds 16 bytes to the frame; and at 75,898 to 76,000 with a second
precommitted group of `2^11`, with the same 16. With both accumulators every such total is over
80,000 bytes. With one accumulator the first two are at most 79,738 and 79,717, and the third
is over at its largest. -/
theorem pastRefresh_other_shapes :
    (∀ akita, 75612 ≤ akita → akita ≤ 75741 →
        80000 < (hiddenPointsShape 2).wireBytes + akita ∧
          (hiddenPointsShape 1).wireBytes + akita ≤ 79738) ∧
      (∀ akita, 75585 ≤ akita → akita ≤ 75704 →
        80000 < (hiddenPointsShape 2).wireBytes + 16 + akita ∧
          (hiddenPointsShape 1).wireBytes + 16 + akita ≤ 79717) ∧
      (∀ akita, 75898 ≤ akita → akita ≤ 76000 →
        80000 < (hiddenPointsShape 2).wireBytes + 16 + akita) ∧
      80000 < (hiddenPointsShape 1).wireBytes + 16 + 76000 := by
  have one : (hiddenPointsShape 1).wireBytes = 3997 := by decide
  have two : (hiddenPointsShape 2).wireBytes = 4413 := by decide
  rw [one, two]
  refine ⟨fun akita lo hi => by omega, fun akita lo hi => by omega,
    fun akita lo hi => by omega, by norm_num⟩

/-- **The format does not keep the total under 80,000 bytes.** On the baseline row the verifier
accepts an opening of up to 77,479 bytes (the same report, computed from the schedule row).
With two commitments that is an Akita's part of 78,437 bytes and a total of 82,850 with both
accumulators. The totals at the measurement are of honest proofs. -/
theorem pastRefresh_format_bound :
    77479 + 2 * (471 + 8) = 78437 ∧ (hiddenPointsShape 2).wireBytes + 78437 = 82850 ∧
      80000 < (hiddenPointsShape 1).wireBytes + 78437 := by
  decide

/-- **With an accumulator's two points in the clear the count with both accumulators cannot
fit.** Beside an Akita's part of 75,396 bytes or more there is room for at most 575 elements,
before the frame. The statement, the depths, two accumulators' points of 204 elements each and
the main sum-check's 116 are already 535, so the one sum-check and the named values would
have 40 elements, and 33 rounds of one element of `E` are 66. With `τ` alone hidden the same
parts are 335, and with the 264 elements of 33 rounds of degree 4 they are over 575 before
any named value. -/
theorem pastRefresh_room (akita : ℕ) (measured : 75396 ≤ akita) :
    (80000 - akita) / 8 ≤ 575 ∧ 1 + 2 * 4 + 2 + 2 * 204 + 2 * (29 * 2) = 535 ∧
      575 - 535 < 2 * 33 ∧ 1 + 2 * 4 + 2 + 2 * 104 + 2 * (29 * 2) = 335 ∧
      575 < 335 + 2 * (33 * 4) := by
  refine ⟨by omega, by decide, by decide, by decide, by decide⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
