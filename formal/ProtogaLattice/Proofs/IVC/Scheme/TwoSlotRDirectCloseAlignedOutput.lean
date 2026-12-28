import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedOutput

/-!
# Variant R past the first refresh: the count of the register with every reduction of its
message, on each aligned map

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 16. The
register `rAlignedSolved` (`tests/V1R/TwoSlotRDirectCloseAlignedSolved.lean`) sends the
messages that `solvedPointsShape` counts on each of the three aligned maps of section 15. The
maps differ in the tables that the opening argument commits: the main table and one table
committed before the challenges, or the main table and two. The frame holds one value of the
opening field for each committed table, so it is 53 bytes with two tables and 69 with three.

* `AlignedWire`, `alignedWireBytes`, `AlignedWire.card_le`: **the output outside Akita's part
  with `tables` committed tables**, as a type, and that it fits `alignedWireBytes` bytes.
* `alignedWireBytes_frame`: the frame is 53 bytes with two tables and 69 with three, and with
  the tables that `SplitShape.commitments` counts the bytes are `SplitShape.wireBytes`.
* `alignedSolved_against_limit`: **the totals on the wire as functions of Akita's part** on
  each map, and the largest Akita's part within 80,000 bytes.
* `alignedSolved_at_measurement`: **the totals at the measured ranges of Akita's part.**

Every total is a count of messages beside a measurement of Akita's part on synthetic tables.
That the opening argument takes a map's block as the tables counted here is not a Lean fact:
the opening's group is no object of this model. No theorem bounds an honest proof's bytes: the
format admits a larger opening (`solvedPoints_format_bound`).
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- **The output outside Akita's part with `tables` committed tables**: the items of
`SplitWire`, with one value of the opening field for each committed table. -/
structure AlignedWire (Z E : Type) (s : SplitShape) (tables : ℕ) where
  header : Fin 5 → Fin 256
  values : Fin tables → E
  openingLength : Fin 8 → Fin 256
  mainCount : Fin 8 → Fin 256
  outside : SplitOutside Z E s

/-- **The bytes outside Akita's part with `tables` committed tables**: 8 for each counted
element, and the frame's 21 bytes and 16 for each committed table's value. -/
def alignedWireBytes (s : SplitShape) (tables : ℕ) : ℕ :=
  s.elements * 8 + (5 + 16 * tables + 8 + 8)

/-- The output outside Akita's part as a product of its fields. -/
def AlignedWire.fields {Z E : Type} {s : SplitShape} {tables : ℕ} :
    AlignedWire Z E s tables ≃
      (Fin 5 → Fin 256) × (Fin tables → E) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256) ×
        SplitOutside Z E s where
  toFun o := (o.header, o.values, o.openingLength, o.mainCount, o.outside)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2.1, p.2.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape) (tables : ℕ) :
    Fintype (AlignedWire Z E s tables) := by
  classical
  exact Fintype.ofEquiv _ AlignedWire.fields.symm

/-- **The output outside Akita's part fits `alignedWireBytes` bytes**: with an opening field
of `|Z|^2` elements and a base field of at most `2^64`, the outputs number at most
`256 ^ alignedWireBytes`. -/
theorem AlignedWire.card_le {Z E : Type} [Fintype Z] [Fintype E] (s : SplitShape) (tables : ℕ)
    (hE : Fintype.card E = Fintype.card Z ^ 2) (hZ : Fintype.card Z ≤ 256 ^ 8) :
    Fintype.card (AlignedWire Z E s tables) ≤ 256 ^ alignedWireBytes s tables := by
  classical
  rw [Fintype.card_congr AlignedWire.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin, SplitOutside.card s hE, hE]
  have frame : (Fintype.card Z ^ 2) ^ tables ≤ 256 ^ (16 * tables) :=
    calc (Fintype.card Z ^ 2) ^ tables = Fintype.card Z ^ (2 * tables) := (pow_mul _ _ _).symm
      _ ≤ (256 ^ 8) ^ (2 * tables) := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (16 * tables) := by rw [← pow_mul, ← mul_assoc]; rfl
  have outside : Fintype.card Z ^ s.elements ≤ 256 ^ (s.elements * 8) :=
    calc Fintype.card Z ^ s.elements ≤ (256 ^ 8) ^ s.elements := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (s.elements * 8) := by rw [← pow_mul, mul_comm]
  calc 256 ^ 5 * ((Fintype.card Z ^ 2) ^ tables *
        (256 ^ 8 * (256 ^ 8 * Fintype.card Z ^ s.elements)))
      ≤ 256 ^ 5 * (256 ^ (16 * tables) * (256 ^ 8 * (256 ^ 8 * 256 ^ (s.elements * 8)))) :=
        Nat.mul_le_mul_left _ (Nat.mul_le_mul frame
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ outside)))
    _ = 256 ^ alignedWireBytes s tables := by
        rw [← pow_add, ← pow_add, ← pow_add, ← pow_add]
        congr 1
        simp only [alignedWireBytes]
        ring

/-- **The frame is 53 bytes with two committed tables and 69 with three**, and with the tables
that `SplitShape.commitments` counts the bytes are those of `SplitShape.wireBytes`. -/
theorem alignedWireBytes_frame (s : SplitShape) :
    alignedWireBytes s 2 = s.elements * 8 + 53 ∧ alignedWireBytes s 3 = s.elements * 8 + 69 ∧
      alignedWireBytes s s.commitments = s.wireBytes ∧
      (s.accumulators ≠ 0 → alignedWireBytes s 2 = s.wireBytes ∧
        alignedWireBytes s 3 = s.wireBytes + 16) := by
  refine ⟨rfl, rfl, rfl, fun some => ?_⟩
  simp [alignedWireBytes, SplitShape.wireBytes, SplitShape.commitments, some]

namespace VariantR

/-- **The totals on the wire of the register with every reduction of its message, on each
aligned map, as functions of Akita's part.**

* Both accumulators, one aligned block of `2^26` cells: two committed tables, 4,061 bytes
  outside Akita's part, at most 80,000 in all exactly when `akita` is at most 75,939.
* Both accumulators, two aligned blocks of `2^25` cells in one group: three committed tables,
  4,077 bytes, at most 80,000 exactly when `akita` is at most 75,923.
* One accumulator, one aligned block of `2^25` cells: two committed tables, 3,773 bytes, at
  most 80,000 exactly when `akita` is at most 76,227. -/
theorem alignedSolved_against_limit (akita : ℕ) :
    (alignedWireBytes (solvedPointsShape 2) 2 + akita = 4061 + akita ∧
        (alignedWireBytes (solvedPointsShape 2) 2 + akita ≤ 80000 ↔ akita ≤ 75939)) ∧
      (alignedWireBytes (solvedPointsShape 2) 3 + akita = 4077 + akita ∧
        (alignedWireBytes (solvedPointsShape 2) 3 + akita ≤ 80000 ↔ akita ≤ 75923)) ∧
      (alignedWireBytes (solvedPointsShape 1) 2 + akita = 3773 + akita ∧
        (alignedWireBytes (solvedPointsShape 1) 2 + akita ≤ 80000 ↔ akita ≤ 76227)) := by
  have block : alignedWireBytes (solvedPointsShape 2) 2 = 4061 := by decide
  have tables : alignedWireBytes (solvedPointsShape 2) 3 = 4077 := by decide
  have one : alignedWireBytes (solvedPointsShape 1) 2 = 3773 := by decide
  rw [block, tables, one]
  omega

/-- **The totals at the measured ranges of Akita's part.** The ranges are measurements of the
opening on synthetic tables of each shape, no Lean facts.

* Both accumulators, one table of `2^26` cells committed before the challenges, 75,612 to
  75,741 bytes: 79,673 to 79,802 bytes in all, 198 to 327 under 80,000.
* Both accumulators, two tables of `2^25` cells in one group, 75,585 to 75,704 bytes, with the
  frame of 69 bytes: 79,662 to 79,781 bytes in all, 219 to 338 under 80,000.
* One accumulator, one table of `2^25` cells, 75,396 to 75,528 bytes: 79,169 to 79,301 bytes
  in all, 699 to 831 under 80,000.

Each range of totals is attained at the ends of the measured range. -/
theorem alignedSolved_at_measurement :
    (∀ akita, 75612 ≤ akita → akita ≤ 75741 →
        79673 ≤ alignedWireBytes (solvedPointsShape 2) 2 + akita ∧
          alignedWireBytes (solvedPointsShape 2) 2 + akita ≤ 79802 ∧
          198 ≤ 80000 - (alignedWireBytes (solvedPointsShape 2) 2 + akita) ∧
          80000 - (alignedWireBytes (solvedPointsShape 2) 2 + akita) ≤ 327) ∧
      (∀ akita, 75585 ≤ akita → akita ≤ 75704 →
        79662 ≤ alignedWireBytes (solvedPointsShape 2) 3 + akita ∧
          alignedWireBytes (solvedPointsShape 2) 3 + akita ≤ 79781 ∧
          219 ≤ 80000 - (alignedWireBytes (solvedPointsShape 2) 3 + akita) ∧
          80000 - (alignedWireBytes (solvedPointsShape 2) 3 + akita) ≤ 338) ∧
      (∀ akita, 75396 ≤ akita → akita ≤ 75528 →
        79169 ≤ alignedWireBytes (solvedPointsShape 1) 2 + akita ∧
          alignedWireBytes (solvedPointsShape 1) 2 + akita ≤ 79301 ∧
          699 ≤ 80000 - (alignedWireBytes (solvedPointsShape 1) 2 + akita) ∧
          80000 - (alignedWireBytes (solvedPointsShape 1) 2 + akita) ≤ 831) ∧
      alignedWireBytes (solvedPointsShape 2) 2 + 75612 = 79673 ∧
      alignedWireBytes (solvedPointsShape 2) 2 + 75741 = 79802 ∧
      alignedWireBytes (solvedPointsShape 2) 3 + 75585 = 79662 ∧
      alignedWireBytes (solvedPointsShape 2) 3 + 75704 = 79781 ∧
      alignedWireBytes (solvedPointsShape 1) 2 + 75396 = 79169 ∧
      alignedWireBytes (solvedPointsShape 1) 2 + 75528 = 79301 := by
  have block : alignedWireBytes (solvedPointsShape 2) 2 = 4061 := by decide
  have tables : alignedWireBytes (solvedPointsShape 2) 3 = 4077 := by decide
  have one : alignedWireBytes (solvedPointsShape 1) 2 = 3773 := by decide
  rw [block, tables, one]
  exact ⟨fun akita lo hi => by omega, fun akita lo hi => by omega, fun akita lo hi => by omega,
    rfl, rfl, rfl, rfl, rfl, rfl⟩

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
