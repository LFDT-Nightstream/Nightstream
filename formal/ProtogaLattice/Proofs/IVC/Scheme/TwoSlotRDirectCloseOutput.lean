import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
# The final output of the compressed direct close, and its size outside the opening

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 6. The game is
`VariantR.DirectCloseCompression.game` of
`Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression`. Its final output is every message of the
prover with the two tables replaced by their commitments and one opening. This file counts the
elements of `ℤ_q` of that output outside the commitments and the opening, as the game sends
them: every round polynomial with all its coefficients.

* `CloseShape`: the sizes of a game: the state's width, the kinds with a hash accumulator, an
  instance's elements, the bundled sum-check, the two fresh batches, the register's lanes and
  named values, and the rounds of the scalar main sum-check.
* `CloseOutside`, `CloseOutput`: **the final output**, and its part outside the commitments
  and the opening.
* `CloseShape.elements`, `CloseOutside.card`: **the count.** The outputs outside the opening
  number `|ℤ_q|` to the power `elements`, for an opening field of `q^2` elements and an
  accumulator field of `q^4`.
* `oneStep`, `beforeRefresh`, `pastRefresh`: the shapes of the three cases at variant R's
  sizes, and `oneStep_elements`, `beforeRefresh_elements`, `pastRefresh_elements`,
  `closeOutput_bytes`, `closeOutput_cases`: their counts.
* `closeTable_cells`: the two tables fit the cells that the three shapes' main sum-checks run
  over.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- **The sizes of a compression game of the direct close.** -/
structure CloseShape where
  state : ℕ
  accumulators : ℕ
  inst : ℕ
  bundleRounds : ℕ
  bundleDegree : ℕ
  named : ℕ
  stepRounds : ℕ
  stepDegree : ℕ
  closeRounds : ℕ
  closeDegree : ℕ
  lanes : ℕ
  values : ℕ
  mainRounds : ℕ

/-- The tables that the prover commits: the main table, and the first table when a kind has a
hash accumulator. -/
def CloseShape.commitments (s : CloseShape) : ℕ :=
  if s.accumulators = 0 then 1 else 2

/-- **The final output outside the commitments and the opening**, over the base field `Z`, the
opening field `E` and the accumulators' field `K`: the step count, `z_0` and `z_n`; each
accumulator's instance; each bundled sum-check's round polynomials and named values; the round
polynomials of the step lanes' batch and of the closing lane's batch; the register's named
values; and the round polynomials of the scalar main sum-check. -/
structure CloseOutside (Z E K : Type) (s : CloseShape) where
  steps : Z
  z0 : Fin s.state → Z
  zn : Fin s.state → Z
  instances : Fin s.accumulators → Fin s.inst → Z
  bundleRounds : Fin s.accumulators → Fin s.bundleRounds → Fin (s.bundleDegree + 1) → K
  bundleNamed : Fin s.accumulators → Fin s.named → K
  stepRounds : Fin s.stepRounds → Fin (s.stepDegree + 1) → E
  closeRounds : Fin s.closeRounds → Fin (s.closeDegree + 1) → E
  laneValues : Fin s.lanes → Fin s.values → E
  mainRounds : Fin s.mainRounds → Fin 3 → E

/-- **The final output of the compressed direct close**: the part outside the opening, the
tables' commitments and the one Akita opening. -/
structure CloseOutput (Z E K Commitment Opening : Type) (s : CloseShape) where
  outside : CloseOutside Z E K s
  commitments : Fin s.commitments → Commitment
  opening : Opening

/-- **The elements of `ℤ_q` outside the commitments and the opening**, with 2 for an element of
the opening field and 4 for one of the accumulators' field. -/
def CloseShape.elements (s : CloseShape) : ℕ :=
  1 + 2 * s.state + s.accumulators * s.inst +
    4 * (s.accumulators * (s.bundleRounds * (s.bundleDegree + 1) + s.named)) +
    2 * (s.stepRounds * (s.stepDegree + 1) + s.closeRounds * (s.closeDegree + 1) +
      s.lanes * s.values + s.mainRounds * 3)

/-- The output outside the opening as a product of its fields. -/
def CloseOutside.fields {Z E K : Type} {s : CloseShape} :
    CloseOutside Z E K s ≃
      Z × (Fin s.state → Z) × (Fin s.state → Z) × (Fin s.accumulators → Fin s.inst → Z) ×
        (Fin s.accumulators → Fin s.bundleRounds → Fin (s.bundleDegree + 1) → K) ×
        (Fin s.accumulators → Fin s.named → K) ×
        (Fin s.stepRounds → Fin (s.stepDegree + 1) → E) ×
        (Fin s.closeRounds → Fin (s.closeDegree + 1) → E) ×
        (Fin s.lanes → Fin s.values → E) × (Fin s.mainRounds → Fin 3 → E) where
  toFun o := (o.steps, o.z0, o.zn, o.instances, o.bundleRounds, o.bundleNamed, o.stepRounds,
    o.closeRounds, o.laneValues, o.mainRounds)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1,
    p.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance {Z E K : Type} [Fintype Z] [Fintype E] [Fintype K] (s : CloseShape) :
    Fintype (CloseOutside Z E K s) := by
  classical
  exact Fintype.ofEquiv _ CloseOutside.fields.symm

/-- **The count.** With an opening field of `|Z|^2` elements and an accumulator field of
`|Z|^4`, the outputs outside the opening number `|Z|` to the power `elements`: the output
outside the opening is `elements` elements of the base field. -/
theorem CloseOutside.card {Z E K : Type} [Fintype Z] [Fintype E] [Fintype K] (s : CloseShape)
    (hE : Fintype.card E = Fintype.card Z ^ 2) (hK : Fintype.card K = Fintype.card Z ^ 4) :
    Fintype.card (CloseOutside Z E K s) = Fintype.card Z ^ s.elements := by
  classical
  rw [Fintype.card_congr CloseOutside.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, hE, hK, CloseShape.elements]
  ring

/-- **A run of one step**, which has no hash accumulator: the step lane of `2^26` rows and
degree 8, the closing lane of `2^20` rows and degree 8, two lanes of 4 named values, and a
main sum-check over `2^22` cells. -/
def oneStep : CloseShape :=
  ⟨4, 0, 248, 26, 8, 4, 26, 8, 20, 8, 2, 4, 22⟩

/-- **A run before its first refresh** with `uncertified` uncertified steps, at most 65: one
batch for the step lanes, the closing lane, and a main sum-check over `2^28` cells. -/
def beforeRefresh (uncertified : ℕ) : CloseShape :=
  ⟨4, 0, 248, 26, 8, 4, 26, 8, 20, 8, uncertified + 1, 4, 28⟩

/-- **A run past its first refresh** with `accumulators` hash accumulators and `uncertified`
uncertified steps, at most 129: three lanes of linear claims for each accumulator beside the
step lanes and the closing lane, and a main sum-check over `2^29` cells. -/
def pastRefresh (accumulators uncertified : ℕ) : CloseShape :=
  ⟨4, accumulators, 248, 26, 8, 4, 26, 8, 20, 8, uncertified + 1 + 3 * accumulators, 4, 29⟩

/-- A run of one step sends 985 elements outside the opening, and one commitment. -/
theorem oneStep_elements : oneStep.elements = 985 ∧ oneStep.commitments = 1 := by
  decide

/-- A run before its first refresh sends `1013 + 8 m` elements outside the opening for `m`
uncertified steps, and one commitment: 1,533 at 65. -/
theorem beforeRefresh_elements (m : ℕ) :
    (beforeRefresh m).elements = 1013 + 8 * m ∧ (beforeRefresh m).commitments = 1 ∧
      (beforeRefresh 65).elements = 1533 := by
  refine ⟨?_, rfl, by decide⟩
  simp only [CloseShape.elements, beforeRefresh]
  ring

/-- A run past its first refresh sends `1019 + 1224 a + 8 m` elements outside the opening for
`a` accumulators and `m` uncertified steps, and two commitments: 4,499 with both accumulators
and 129 steps. -/
theorem pastRefresh_elements (a m : ℕ) :
    (pastRefresh a m).elements = 1019 + 1224 * a + 8 * m ∧
      (0 < a → (pastRefresh a m).commitments = 2) ∧ (pastRefresh 2 129).elements = 4499 := by
  refine ⟨?_, fun pos => ?_, by decide⟩
  · simp only [CloseShape.elements, pastRefresh]
    ring
  · have nonzero : a ≠ 0 := by omega
    simp [CloseShape.commitments, pastRefresh, nonzero]

/-- **The three counts in bytes** at 8 bytes an element: 7,880 for one step, 12,264 at 65
uncertified steps before the first refresh, and 35,992 past it with both accumulators and 129
uncertified steps. -/
theorem closeOutput_bytes :
    oneStep.elements * 8 = 7880 ∧ (beforeRefresh 65).elements * 8 = 12264 ∧
      (pastRefresh 2 129).elements * 8 = 35992 := by
  decide

/-- **The three cases together**, for `a` accumulators and `m` uncertified steps. -/
theorem closeOutput_cases (a m : ℕ) :
    (oneStep.elements = 985 ∧ oneStep.commitments = 1) ∧
      ((beforeRefresh m).elements = 1013 + 8 * m ∧ (beforeRefresh m).commitments = 1 ∧
        (beforeRefresh 65).elements = 1533) ∧
      ((pastRefresh a m).elements = 1019 + 1224 * a + 8 * m ∧
        (0 < a → (pastRefresh a m).commitments = 2) ∧ (pastRefresh 2 129).elements = 4499) ∧
      (oneStep.elements * 8 = 7880 ∧ (beforeRefresh 65).elements * 8 = 12264 ∧
        (pastRefresh 2 129).elements * 8 = 35992) :=
  ⟨oneStep_elements, beforeRefresh_elements m, pastRefresh_elements a m, closeOutput_bytes⟩

/-- **The two tables fit the main sum-checks' cells.** With an assignment of `2^21` cells for
each uncertified step, `2^20` for the closing lane and `2^24` base cells for an accumulator's
message and coefficients: one step fits `2^22` cells, 65 steps fit `2^28`, and 129 steps with
both accumulators fit `2^29`. -/
theorem closeTable_cells :
    2 ^ 21 + 2 ^ 20 ≤ 2 ^ 22 ∧ 65 * 2 ^ 21 + 2 ^ 20 ≤ 2 ^ 28 ∧
      129 * 2 ^ 21 + 2 ^ 20 + 2 * 2 ^ 24 ≤ 2 ^ 29 := by
  norm_num

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
