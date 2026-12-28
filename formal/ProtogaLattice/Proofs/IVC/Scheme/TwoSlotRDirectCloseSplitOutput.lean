import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSharedOutput

/-!
# The final output past the first refresh, with two encodings of the one sum-check's rounds

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.

`CompactShape` counts a sum-check whose rounds all send the same number of elements. The
register `hiddenSplit` (at variant R's sizes `tests/V1R/TwoSlotRDirectCloseHiddenSplit.lean`,
`rHiddenSplit_shape`) sends 4 elements in each of the 26 rounds of its sums, then one element,
then 3 elements in each of the 7 later rounds, and names the two coordinates of each word's
value less its `µ`'s where `hiddenShared` names four values.

* `SplitShape`, `SplitOutside`, `SplitWire`: the output outside Akita's part, as types.
* `SplitShape.elements`, `SplitShape.wireBytes`, `SplitOutside.card`, `SplitWire.card_le`:
  **the count**, and that the output outside Akita's part fits `wireBytes` bytes.
* `splitPointsShape`, `splitPointsShape_elements`: **the constructed count**, `429 + 44 a`
  elements of `ℤ_q`.
* `splitPoints_against_limit`: **its totals on the wire** as functions of Akita's part, and
  the largest Akita's part with which the total is at most 80,000 bytes.
* `splitPoints_at_measurement`, `splitPoints_at_wider_table`, `splitPoints_other_shapes`:
  the totals at the measured ranges of Akita's part.
* `splitPoints_format_bound`: the format does not keep the total under 80,000 bytes.
* `splitPoints_designs`: what the reductions that are not constructed would add.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- **The shape of the output with two encodings of the one sum-check's rounds**: the fields of
`CompactShape`, with `headRounds` rounds of `headElements` elements, one element between the
phases, and `tailRounds` rounds of `tailElements` elements. -/
structure SplitShape where
  state : ℕ
  shown : ℕ
  accumulators : ℕ
  accShown : ℕ
  headRounds : ℕ
  headElements : ℕ
  tailRounds : ℕ
  tailElements : ℕ
  named : ℕ
  mainRounds : ℕ

/-- The groups that the prover commits, as `CompactShape.commitments`. -/
def SplitShape.commitments (s : SplitShape) : ℕ :=
  if s.accumulators = 0 then 1 else 2

/-- **The game's messages outside the two tables**, over the base field `Z` and the opening
field `E`: those of `CompactOutside`, with the one sum-check's messages in two phases and the
element between them. -/
structure SplitOutside (Z E : Type) (s : SplitShape) where
  steps : Z
  z0 : Fin s.state → Z
  zn : Fin s.state → Z
  shown : Fin s.shown → Z
  accs : Fin s.accumulators → Fin s.accShown → Z
  headRounds : Fin s.headRounds → Fin s.headElements → E
  hint : E
  tailRounds : Fin s.tailRounds → Fin s.tailElements → E
  named : Fin s.named → E
  mainRounds : Fin s.mainRounds → Fin 2 → E

/-- **The output outside Akita's part**: the frame's items of `CompactFrame` and the game's
messages. -/
structure SplitWire (Z E : Type) (s : SplitShape) where
  header : Fin 5 → Fin 256
  values : Fin s.commitments → E
  openingLength : Fin 8 → Fin 256
  mainCount : Fin 8 → Fin 256
  outside : SplitOutside Z E s

/-- **The elements of `ℤ_q` of the game's messages outside the two tables**, with 2 for an
element of the opening field. -/
def SplitShape.elements (s : SplitShape) : ℕ :=
  1 + 2 * s.state + s.shown + s.accumulators * s.accShown +
    2 * (s.headRounds * s.headElements + 1 + s.tailRounds * s.tailElements + s.named +
      s.mainRounds * 2)

/-- **The bytes outside Akita's part**: 8 for each counted element, and the frame's 21 bytes
and 16 for each committed table's value. -/
def SplitShape.wireBytes (s : SplitShape) : ℕ :=
  s.elements * 8 + (5 + 16 * s.commitments + 8 + 8)

/-- The game's messages as a product of their fields. -/
def SplitOutside.fields {Z E : Type} {s : SplitShape} :
    SplitOutside Z E s ≃
      Z × (Fin s.state → Z) × (Fin s.state → Z) × (Fin s.shown → Z) ×
        (Fin s.accumulators → Fin s.accShown → Z) ×
        (Fin s.headRounds → Fin s.headElements → E) × E ×
        (Fin s.tailRounds → Fin s.tailElements → E) × (Fin s.named → E) ×
        (Fin s.mainRounds → Fin 2 → E) where
  toFun o := (o.steps, o.z0, o.zn, o.shown, o.accs, o.headRounds, o.hint, o.tailRounds, o.named,
    o.mainRounds)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2.1, p.2.2.2.2.2.1, p.2.2.2.2.2.2.1,
    p.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.1, p.2.2.2.2.2.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The output outside Akita's part as a product of its fields. -/
def SplitWire.fields {Z E : Type} {s : SplitShape} :
    SplitWire Z E s ≃
      (Fin 5 → Fin 256) × (Fin s.commitments → E) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256) ×
        SplitOutside Z E s where
  toFun o := (o.header, o.values, o.openingLength, o.mainCount, o.outside)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape) :
    Fintype (SplitOutside Z E s) := by
  classical
  exact Fintype.ofEquiv _ SplitOutside.fields.symm

noncomputable instance {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape) :
    Fintype (SplitWire Z E s) := by
  classical
  exact Fintype.ofEquiv _ SplitWire.fields.symm

/-- **The count.** With an opening field of `|Z|^2` elements, the game's messages outside the
two tables number `|Z|` to the power `elements`. -/
theorem SplitOutside.card {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape)
    (hE : Fintype.card E = Fintype.card Z ^ 2) :
    Fintype.card (SplitOutside Z E s) = Fintype.card Z ^ s.elements := by
  classical
  rw [Fintype.card_congr SplitOutside.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, hE, SplitShape.elements]
  ring

/-- **The output outside Akita's part fits `wireBytes` bytes**: with an opening field of
`|Z|^2` elements and a base field of at most `2^64`, the outputs number at most
`256 ^ wireBytes`. -/
theorem SplitWire.card_le {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape)
    (hE : Fintype.card E = Fintype.card Z ^ 2) (hZ : Fintype.card Z ≤ 256 ^ 8) :
    Fintype.card (SplitWire Z E s) ≤ 256 ^ s.wireBytes := by
  classical
  rw [Fintype.card_congr SplitWire.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, SplitOutside.card s hE, hE]
  have frame : (Fintype.card Z ^ 2) ^ s.commitments ≤ 256 ^ (16 * s.commitments) :=
    calc (Fintype.card Z ^ 2) ^ s.commitments = Fintype.card Z ^ (2 * s.commitments) :=
          (pow_mul _ _ _).symm
      _ ≤ (256 ^ 8) ^ (2 * s.commitments) := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (16 * s.commitments) := by rw [← pow_mul, ← mul_assoc]; rfl
  have outside : Fintype.card Z ^ s.elements ≤ 256 ^ (s.elements * 8) :=
    calc Fintype.card Z ^ s.elements ≤ (256 ^ 8) ^ s.elements := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (s.elements * 8) := by rw [← pow_mul, mul_comm]
  calc 256 ^ 5 * ((Fintype.card Z ^ 2) ^ s.commitments *
        (256 ^ 8 * (256 ^ 8 * Fintype.card Z ^ s.elements)))
      ≤ 256 ^ 5 * (256 ^ (16 * s.commitments) * (256 ^ 8 * (256 ^ 8 * 256 ^ (s.elements * 8)))) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul frame
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ outside)))
    _ = 256 ^ s.wireBytes := by
        rw [← pow_add, ← pow_add, ← pow_add, ← pow_add]
        congr 1
        simp only [SplitShape.wireBytes]
        ring

namespace VariantR

/-- **The messages of the register with the points committed, each `D` named once, each `µ`
named with its word and the shorter encoding of the later rounds** (`hiddenSplit`), for `a`
hash accumulators: 26 rounds of 4 elements, one element, 7 rounds of 3 elements, and the
named values of `sharedPointsShape` less two for each accumulator. -/
def splitPointsShape (a : ℕ) : SplitShape :=
  ⟨4, 2, a, 4, 26, 4, 7, 3, 14 + 8 * a + 3 + 2 * a + 2 * 4 + (2 * 4 + 2) * a, 29⟩

/-- **The count**: `429 + 44 a` elements of `ℤ_q`, which is `12 + 4 a` fewer than with each
`D` named once alone: 473 with one accumulator and 517 with both, 3,784 B and 4,136 B. The 12
are the 6 elements of the opening field that the later rounds save, 96 B, and the `4 a` are
the two coordinates of each `µ`, 32 B an accumulator. -/
theorem splitPointsShape_elements (a : ℕ) :
    (splitPointsShape a).elements = 429 + 44 * a ∧
      (splitPointsShape a).elements + (12 + 4 * a) = (sharedPointsShape a).elements ∧
      (splitPointsShape 1).elements = 473 ∧ (splitPointsShape 2).elements = 517 ∧
      (splitPointsShape 1).elements * 8 = 3784 ∧ (splitPointsShape 2).elements * 8 = 4136 ∧
      (33 * 4 - (26 * 4 + 1 + 7 * 3)) * 2 * 8 = 96 ∧ 2 * 2 * 8 = 32 := by
  refine ⟨?_, ?_, by decide, by decide, by decide, by decide, by decide, by decide⟩ <;>
    simp only [SplitShape.elements, splitPointsShape, CompactShape.elements,
      sharedPointsShape] <;> ring

/-- **The totals on the wire, as functions of Akita's part.** The bytes outside Akita's part
are 3,837 with one accumulator and 4,189 with both, 128 and 160 fewer than `sharedPointsShape`
counts, and the total is at most 80,000 exactly when `akita` is at most 76,163 and 75,811. -/
theorem splitPoints_against_limit (akita : ℕ) :
    ((splitPointsShape 1).wireBytes + akita = 3837 + akita ∧
        ((splitPointsShape 1).wireBytes + akita ≤ 80000 ↔ akita ≤ 76163)) ∧
      ((splitPointsShape 2).wireBytes + akita = 4189 + akita ∧
        ((splitPointsShape 2).wireBytes + akita ≤ 80000 ↔ akita ≤ 75811)) ∧
      (splitPointsShape 1).wireBytes + 128 = (sharedPointsShape 1).wireBytes ∧
      (splitPointsShape 2).wireBytes + 160 = (sharedPointsShape 2).wireBytes := by
  have one : (splitPointsShape 1).wireBytes = 3837 := by decide
  have two : (splitPointsShape 2).wireBytes = 4189 := by decide
  have sharedOne : (sharedPointsShape 1).wireBytes = 3965 := by decide
  have sharedTwo : (sharedPointsShape 2).wireBytes = 4349 := by decide
  rw [one, two, sharedOne, sharedTwo]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^25` cells**,
75,396 to 75,528 bytes with median 75,465 (`pastRefresh_measured`): 79,233 to 79,365 bytes
with one accumulator and 79,585 to 79,717 with both, which leaves 283 to 415 bytes under
80,000; 79,654 with both at the median. They are counts beside a measurement of synthetic
tables. -/
theorem splitPoints_at_measurement (akita : ℕ) (lo : 75396 ≤ akita) (hi : akita ≤ 75528) :
    (79233 ≤ (splitPointsShape 1).wireBytes + akita ∧
        (splitPointsShape 1).wireBytes + akita ≤ 79365) ∧
      (79585 ≤ (splitPointsShape 2).wireBytes + akita ∧
        (splitPointsShape 2).wireBytes + akita ≤ 79717) ∧
      283 ≤ 80000 - ((splitPointsShape 2).wireBytes + akita) ∧
      80000 - ((splitPointsShape 2).wireBytes + akita) ≤ 415 ∧
      (splitPointsShape 2).wireBytes + 75465 = 79654 := by
  have one : (splitPointsShape 1).wireBytes = 3837 := by decide
  have two : (splitPointsShape 2).wireBytes = 4189 := by decide
  rw [one, two]
  omega

/-- **The totals at the measured Akita's part with a precommitted table of `2^26` cells**,
75,612 to 75,741 bytes with median 75,675, the shape that holds the `2^25 + 664` cells of the
register's first message: 79,449 to 79,578 bytes with one accumulator and 79,801 to 79,930
with both, which leaves 70 to 199 bytes under 80,000; 79,864 with both at the median. They are
counts beside a measurement of synthetic tables. -/
theorem splitPoints_at_wider_table (akita : ℕ) (lo : 75612 ≤ akita) (hi : akita ≤ 75741) :
    (79449 ≤ (splitPointsShape 1).wireBytes + akita ∧
        (splitPointsShape 1).wireBytes + akita ≤ 79578) ∧
      (79801 ≤ (splitPointsShape 2).wireBytes + akita ∧
        (splitPointsShape 2).wireBytes + akita ≤ 79930) ∧
      70 ≤ 80000 - ((splitPointsShape 2).wireBytes + akita) ∧
      80000 - ((splitPointsShape 2).wireBytes + akita) ≤ 199 ∧
      (splitPointsShape 2).wireBytes + 75675 = 79864 := by
  have one : (splitPointsShape 1).wireBytes = 3837 := by decide
  have two : (splitPointsShape 2).wireBytes = 4189 := by decide
  rw [one, two]
  omega

/-- **The other measured shapes of the precommitted group.** With one group of two tables of
`2^25` cells, 75,585 to 75,704 bytes and 16 bytes more of frame, the total with both
accumulators is 79,790 to 79,909 bytes. With a second group of `2^11` cells, 75,898 to 76,000
bytes and 16 bytes more of frame, it is over 80,000 bytes at every sample, and at most 80,000
with one accumulator. -/
theorem splitPoints_other_shapes :
    (∀ akita, 75585 ≤ akita → akita ≤ 75704 →
        79790 ≤ (splitPointsShape 2).wireBytes + 16 + akita ∧
          (splitPointsShape 2).wireBytes + 16 + akita ≤ 79909) ∧
      (∀ akita, 75898 ≤ akita → akita ≤ 76000 →
        80000 < (splitPointsShape 2).wireBytes + 16 + akita ∧
          (splitPointsShape 1).wireBytes + 16 + akita ≤ 80000) := by
  have one : (splitPointsShape 1).wireBytes = 3837 := by decide
  have two : (splitPointsShape 2).wireBytes = 4189 := by decide
  rw [one, two]
  exact ⟨fun akita lo hi => by omega, fun akita lo hi => by omega⟩

/-- **The format does not keep the total under 80,000 bytes.** With the largest opening that
the verifier accepts on the baseline row, 77,479 bytes (`pastRefresh_format_bound`), Akita's
part is 78,437 bytes and the total with both accumulators is 82,626. -/
theorem splitPoints_format_bound :
    (splitPointsShape 2).wireBytes + 78437 = 82626 ∧
      80000 < (splitPointsShape 1).wireBytes + 78437 := by
  decide

/-- **What the reductions that are not constructed would add, by count.** With `η` committed,
48 bytes with both accumulators and 16 with one, the bytes outside Akita's part would be 4,141
and 3,821, and the total at most 80,000 for an Akita's part of at most 75,859 with both. The
values that enter the last check linearly would save at most 80 more. -/
theorem splitPoints_designs :
    (splitPointsShape 2).wireBytes - 48 = 4141 ∧ (splitPointsShape 1).wireBytes - 16 = 3821 ∧
      80000 - 4141 = 75859 ∧ 4141 - 80 = 4061 := by
  decide

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
