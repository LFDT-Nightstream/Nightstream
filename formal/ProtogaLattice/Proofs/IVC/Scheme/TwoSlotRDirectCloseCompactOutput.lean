import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseOutput

/-!
# The final output of the compact compressed direct close, and its size outside the opening

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9. The game is
`VariantR.DirectCloseCompact.game` of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact`. This file
counts the elements of `ℤ_q` of its final output outside the commitments and the opening.

* `CompactShape`: the sizes of a game: the state's width, the values shown in the clear, the
  kinds with a hash accumulator, the shown part of an instance, the one sum-check's rounds and
  the elements of a round's message, the named values, and the rounds of the main sum-check.
* `CompactOutside`, `CompactOutput`: **the final output**, and its part outside the
  commitments and the opening.
* `CompactShape.elements`, `CompactOutside.card`: **the count.**
* `compactOneStep`, `compactBeforeRefresh`, `compactPastRefresh`: the three cases at variant R's
  sizes, and `compactOneStep_elements`, `compactBeforeRefresh_elements`,
  `compactPastRefresh_elements`, `compactOutput_bytes`, `compactOutput_cases`: their counts.
* `compactOutput_breakdown`: the parts of the count past the first refresh.
* `compactOutput_saving`: the count against the game as first sent.
* `compactSlots`: 65 uncertified steps of a kind fit `2^7` slots of a shared lane.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- **The sizes of a compact compression game of the direct close.** -/
structure CompactShape where
  state : ℕ
  shown : ℕ
  accumulators : ℕ
  accShown : ℕ
  sumRounds : ℕ
  roundElements : ℕ
  named : ℕ
  mainRounds : ℕ

/-- The groups that the prover commits: the main table, and before it one group of everything
committed before the challenges when a kind has a hash accumulator. -/
def CompactShape.commitments (s : CompactShape) : ℕ :=
  if s.accumulators = 0 then 1 else 2

/-- **The final output outside the commitments and the opening**, over the base field `Z` and
the opening field `E`: the step count, `z_0` and `z_n`; the values shown in the clear; the
shown part of each accumulator's instance; the messages of the one sum-check's rounds; the
named values; and the messages of the scalar main sum-check's rounds, two elements each. -/
structure CompactOutside (Z E : Type) (s : CompactShape) where
  steps : Z
  z0 : Fin s.state → Z
  zn : Fin s.state → Z
  shown : Fin s.shown → Z
  accs : Fin s.accumulators → Fin s.accShown → Z
  sumRounds : Fin s.sumRounds → Fin s.roundElements → E
  named : Fin s.named → E
  mainRounds : Fin s.mainRounds → Fin 2 → E

/-- **The final output of the compact compressed direct close**: the part outside the opening,
the groups' commitments and the one Akita opening. -/
structure CompactOutput (Z E Commitment Opening : Type) (s : CompactShape) where
  outside : CompactOutside Z E s
  commitments : Fin s.commitments → Commitment
  opening : Opening

/-- **The elements of `ℤ_q` outside the commitments and the opening**, with 2 for an element of
the opening field. -/
def CompactShape.elements (s : CompactShape) : ℕ :=
  1 + 2 * s.state + s.shown + s.accumulators * s.accShown +
    2 * (s.sumRounds * s.roundElements + s.named + s.mainRounds * 2)

/-- The output outside the opening as a product of its fields. -/
def CompactOutside.fields {Z E : Type} {s : CompactShape} :
    CompactOutside Z E s ≃
      Z × (Fin s.state → Z) × (Fin s.state → Z) × (Fin s.shown → Z) ×
        (Fin s.accumulators → Fin s.accShown → Z) ×
        (Fin s.sumRounds → Fin s.roundElements → E) × (Fin s.named → E) ×
        (Fin s.mainRounds → Fin 2 → E) where
  toFun o := (o.steps, o.z0, o.zn, o.shown, o.accs, o.sumRounds, o.named, o.mainRounds)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1,
    p.2.2.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance {Z E : Type} [Fintype Z] [Fintype E] (s : CompactShape) :
    Fintype (CompactOutside Z E s) := by
  classical
  exact Fintype.ofEquiv _ CompactOutside.fields.symm

/-- **The count.** With an opening field of `|Z|^2` elements, the outputs outside the opening
number `|Z|` to the power `elements`. -/
theorem CompactOutside.card {Z E : Type} [Fintype Z] [Fintype E] (s : CompactShape)
    (hE : Fintype.card E = Fintype.card Z ^ 2) :
    Fintype.card (CompactOutside Z E s) = Fintype.card Z ^ s.elements := by
  classical
  rw [Fintype.card_congr CompactOutside.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, hE, CompactShape.elements]
  ring

/-- **A run of one step**, which has no hash accumulator: both slot depths shown, one sum-check
of 26 rounds for the step lane and the closing lane with 7 elements a round, two lanes of 4
named values, and a main sum-check over `2^22` cells. -/
def compactOneStep : CompactShape :=
  ⟨4, 2, 0, 208, 26, 7, 8, 22⟩

/-- **A run before its first refresh**: the uncertified steps are one shared lane of `2^index`
slots, so the sum-check has `26 + index` rounds whatever their number, and the main sum-check
runs over `2^main` cells. -/
def compactBeforeRefresh (index main : ℕ) : CompactShape :=
  ⟨4, 2, 0, 208, 26 + index, 7, 8, main⟩

/-- **A run past its first refresh** with `accumulators` hash accumulators: each kind's
uncertified steps are one shared lane of `2^7` slots, the sum-check of 33 rounds carries the
bundled claims and sends 8 elements a round, three lanes have 4 named values each and each
accumulator's bundled claim has 4 named values of `K`, and the main sum-check runs over `2^29`
cells. -/
def compactPastRefresh (accumulators : ℕ) : CompactShape :=
  ⟨4, 2, accumulators, 208, 33, 8, 12 + 8 * accumulators, 29⟩

/-- A run of one step sends 479 elements outside the opening, and one commitment. -/
theorem compactOneStep_elements :
    compactOneStep.elements = 479 ∧ compactOneStep.commitments = 1 := by
  decide

/-- A run before its first refresh sends `391 + 14 index + 4 main` elements outside the opening
and one commitment, whatever the number of uncertified steps: 601 at `2^7` slots and `2^28`
cells, and 605 at `2^29` cells. -/
theorem compactBeforeRefresh_elements (index main : ℕ) :
    (compactBeforeRefresh index main).elements = 391 + 14 * index + 4 * main ∧
      (compactBeforeRefresh index main).commitments = 1 ∧
      (compactBeforeRefresh 7 28).elements = 601 ∧ (compactBeforeRefresh 7 29).elements = 605 := by
  refine ⟨?_, rfl, by decide, by decide⟩
  simp only [CompactShape.elements, compactBeforeRefresh]
  ring

/-- A run past its first refresh sends `679 + 224 a` elements outside the opening for `a`
accumulators, whatever the number of uncertified steps, and two commitments: 903 with one
accumulator and 1,127 with both. -/
theorem compactPastRefresh_elements (a : ℕ) :
    (compactPastRefresh a).elements = 679 + 224 * a ∧
      (0 < a → (compactPastRefresh a).commitments = 2) ∧
      (compactPastRefresh 1).elements = 903 ∧ (compactPastRefresh 2).elements = 1127 := by
  refine ⟨?_, fun pos => ?_, by decide, by decide⟩
  · simp only [CompactShape.elements, compactPastRefresh]
    ring
  · have nonzero : a ≠ 0 := by omega
    simp [CompactShape.commitments, compactPastRefresh, nonzero]

/-- **The counts in bytes** at 8 bytes an element: 3,832 for one step; 4,808 before the first
refresh at `2^28` cells and 4,840 at `2^29`; 7,224 past it with one accumulator and 9,016 with
both. -/
theorem compactOutput_bytes :
    compactOneStep.elements * 8 = 3832 ∧ (compactBeforeRefresh 7 28).elements * 8 = 4808 ∧
      (compactBeforeRefresh 7 29).elements * 8 = 4840 ∧
      (compactPastRefresh 1).elements * 8 = 7224 ∧ (compactPastRefresh 2).elements * 8 = 9016 := by
  decide

/-- **The parts of the count past the first refresh with both accumulators**, in bytes: 72 for
the statement, 16 for the depths, 3,328 for the shown parts of two instances, 4,224 for the
one sum-check, 448 for the named values and 928 for the main sum-check. -/
theorem compactOutput_breakdown :
    (1 + 2 * 4) * 8 = 72 ∧ 2 * 8 = 16 ∧ 2 * 208 * 8 = 3328 ∧ 2 * (33 * 8) * 8 = 4224 ∧
      2 * (12 + 8 * 2) * 8 = 448 ∧ 2 * (29 * 2) * 8 = 928 ∧
      72 + 16 + 3328 + 4224 + 448 + 928 = (compactPastRefresh 2).elements * 8 := by
  decide

/-- **The three cases together.** -/
theorem compactOutput_cases (index main a : ℕ) :
    (compactOneStep.elements = 479 ∧ compactOneStep.commitments = 1) ∧
      ((compactBeforeRefresh index main).elements = 391 + 14 * index + 4 * main ∧
        (compactBeforeRefresh index main).commitments = 1 ∧
        (compactBeforeRefresh 7 28).elements = 601 ∧
        (compactBeforeRefresh 7 29).elements = 605) ∧
      ((compactPastRefresh a).elements = 679 + 224 * a ∧
        (0 < a → (compactPastRefresh a).commitments = 2) ∧
        (compactPastRefresh 1).elements = 903 ∧ (compactPastRefresh 2).elements = 1127) ∧
      (compactOneStep.elements * 8 = 3832 ∧ (compactBeforeRefresh 7 28).elements * 8 = 4808 ∧
        (compactBeforeRefresh 7 29).elements * 8 = 4840 ∧
        (compactPastRefresh 1).elements * 8 = 7224 ∧
        (compactPastRefresh 2).elements * 8 = 9016) :=
  ⟨compactOneStep_elements, compactBeforeRefresh_elements index main,
    compactPastRefresh_elements a, compactOutput_bytes⟩

/-- **The count against the game as first sent**, in elements: 479 against 985 for one step,
601 against 1,533 at 65 uncertified steps before the first refresh, and 1,127 against 4,499
past it with both accumulators and 129 uncertified steps. -/
theorem compactOutput_saving :
    compactOneStep.elements + 506 = oneStep.elements ∧
      (compactBeforeRefresh 7 28).elements + 932 = (beforeRefresh 65).elements ∧
      (compactPastRefresh 2).elements + 3372 = (pastRefresh 2 129).elements := by
  decide

/-- **The uncertified steps of a kind fit the slots of a shared lane**: at most 64 pending steps
and the last step are 65, within `2^7`, and within `2^6` without the last step. -/
theorem compactSlots : 64 + 1 ≤ 2 ^ 7 ∧ 64 ≤ 2 ^ 6 ∧ 4 * (25 + 26 + 1) = 208 := by
  decide

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
