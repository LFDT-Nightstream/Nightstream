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

* `AlignedMap`, `AlignedMap.fbase`, `AlignedMap.tbase`, `AlignedMap.blockVars`,
  `AlignedMap.blockCount`, `AlignedMap.blockAt`, `AlignedMap.committed`, `AlignedMap.most`:
  **the three maps and the committed tables of each**: the main table and one table for each
  aligned block of the cells committed before the challenges. The number is a definition.
* `AlignedMap.blockAt_apart`, `AlignedMap.blocks_hold`, `AlignedMap.committed_eq`: the blocks
  are apart, they are the cells from `fbase` to `tbase`, and the tables are 2, 3 and 2.
* `AlignedMap.bytes`, `AlignedMap.bytes_eq`, `AlignedMap.measured`,
  `alignedMap_at_measurement`: **the totals of each map at its own number of tables.**
* `AlignedMap.admitted`, `alignedMap_format_bound`: **the format does not keep any map's
  total under 80,000 bytes.**

Every total is a count of messages beside a measurement of Akita's part on synthetic tables.
No final proof object exists, and no theorem bounds an honest proof's bytes: the format admits
a larger opening on each map (`alignedMap_format_bound`), 82,723 bytes with a table of `2^26`
cells, 82,739 with two tables of `2^25` and 82,210 with one accumulator. The bound 82,498 of
`solvedPoints_format_bound` is the baseline row's, with one table of `2^25` cells and both
accumulators, which is none of these maps. The opening argument is no object of this model:
`tests/V1R/TwoSlotRDirectCloseAlignedGroups.lean` has the tables that the game reads and the
values that its last check takes of them.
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

/-- **The three aligned cell maps** of DR-051 section 15: both accumulators with the cells
committed before the challenges in one aligned block of `2^26` cells, both accumulators with
them in two aligned blocks of `2^25`, and one accumulator with them in one block of `2^25`. -/
inductive AlignedMap where
  | oneBlock
  | twoTables
  | oneAccumulator
  deriving DecidableEq

namespace AlignedMap

/-- The first cell of the first table. -/
def fbase : AlignedMap → ℕ
  | oneBlock => 160 * 2 ^ 21
  | twoTables => 144 * 2 ^ 21
  | oneAccumulator => 144 * 2 ^ 21

/-- The first cell of the trees. -/
def tbase : AlignedMap → ℕ
  | oneBlock => 192 * 2 ^ 21
  | twoTables => 176 * 2 ^ 21
  | oneAccumulator => 160 * 2 ^ 21

/-- The variables of one aligned block. -/
def blockVars : AlignedMap → ℕ
  | oneBlock => 26
  | twoTables => 25
  | oneAccumulator => 25

/-- The aligned blocks that hold the cells committed before the challenges. -/
def blockCount : AlignedMap → ℕ
  | oneBlock => 1
  | twoTables => 2
  | oneAccumulator => 1

/-- The most accumulators that the map hosts. -/
def most : AlignedMap → ℕ
  | oneBlock => 2
  | twoTables => 2
  | oneAccumulator => 1

/-- **The number of a block among the blocks of `2^blockVars` cells of the table.** -/
def blockAt (μ : AlignedMap) (i : Fin μ.blockCount) : ℕ :=
  μ.fbase / 2 ^ μ.blockVars + i

/-- **The committed tables of a map**: the main table, and one table for each aligned block of
the cells committed before the challenges. -/
def committed (μ : AlignedMap) : ℕ :=
  μ.blockCount + 1

theorem blockAt_apart (μ : AlignedMap) : Function.Injective μ.blockAt := fun _ _ same =>
  Fin.ext (Nat.add_left_cancel same)

/-- **The blocks are the cells from `fbase` to `tbase`**: `fbase` is a multiple of the block's
size, and a cell is in one of the blocks exactly when it is from `fbase` and before `tbase`. -/
theorem blocks_hold (μ : AlignedMap) (x : ℕ) :
    μ.fbase % 2 ^ μ.blockVars = 0 ∧ μ.fbase + μ.blockCount * 2 ^ μ.blockVars = μ.tbase ∧
      ((∃ i, x / 2 ^ μ.blockVars = μ.blockAt i) ↔ μ.fbase ≤ x ∧ x < μ.tbase) := by
  have split : ∀ (n c b : ℕ), (∃ i : Fin c, x / 2 ^ n = b + i) ↔
      b * 2 ^ n ≤ x ∧ x < (b + c) * 2 ^ n := fun n c b => by
    rw [← Nat.div_lt_iff_lt_mul (Nat.two_pow_pos n), ← Nat.le_div_iff_mul_le (Nat.two_pow_pos n)]
    exact ⟨fun ⟨i, at'⟩ => ⟨by omega, by omega⟩,
      fun ⟨lo, hi⟩ => ⟨⟨x / 2 ^ n - b, by omega⟩, by simp only; omega⟩⟩
  cases μ
  · exact ⟨by decide, by decide, split 26 1 5⟩
  · exact ⟨by decide, by decide, split 25 2 9⟩
  · exact ⟨by decide, by decide, split 25 1 9⟩

/-- **The committed tables are 2, 3 and 2.** -/
theorem committed_eq :
    oneBlock.committed = 2 ∧ twoTables.committed = 3 ∧ oneAccumulator.committed = 2 :=
  ⟨rfl, rfl, rfl⟩

/-- **The bytes outside Akita's part with `a` accumulators on a map**, at the map's number of
committed tables. -/
def bytes (μ : AlignedMap) (a : ℕ) : ℕ :=
  alignedWireBytes (solvedPointsShape a) μ.committed

/-- **The bytes are `(429 + 36 a) · 8 + 21 + 16 · committed`**: 4,061, 4,077 and 3,773 at the
most accumulators of each map. -/
theorem bytes_eq (μ : AlignedMap) (a : ℕ) :
    μ.bytes a = (429 + 36 * a) * 8 + (21 + 16 * μ.committed) ∧
      oneBlock.bytes oneBlock.most = 4061 ∧ twoTables.bytes twoTables.most = 4077 ∧
      oneAccumulator.bytes oneAccumulator.most = 3773 := by
  refine ⟨?_, by decide, by decide, by decide⟩
  rw [bytes, alignedWireBytes, (solvedPointsShape_elements a).1]
  omega

/-- **The measured range of Akita's part on synthetic tables of a map's shape**, in bytes. The
numbers are measurements and no Lean facts. -/
def measured : AlignedMap → ℕ × ℕ
  | oneBlock => (75612, 75741)
  | twoTables => (75585, 75704)
  | oneAccumulator => (75396, 75528)

/-- **The largest Akita's part that the format admits on a map's row of the measurement**: the
verifier's bound on the opening, 77,704 bytes with a table of `2^26` cells or two of `2^25`
and 77,479 with one of `2^25`, and 958 bytes of commitments with their lengths. The numbers
are the measurement report's and no Lean facts. -/
def admitted : AlignedMap → ℕ
  | oneBlock => 77704 + 958
  | twoTables => 77704 + 958
  | oneAccumulator => 77479 + 958

end AlignedMap

/-- **The totals of each map at its own number of committed tables, at the measured range of
Akita's part.** With the most accumulators that the map hosts, a count of the game's messages
and of the frame beside a measured opening is

* 79,673 to 79,802 bytes with one block of `2^26` cells, 198 to 327 under 80,000;
* 79,662 to 79,781 bytes with two blocks of `2^25`, 219 to 338 under 80,000;
* 79,169 to 79,301 bytes with one accumulator, 699 to 831 under 80,000.

The count is at most 80,000 exactly when Akita's part is at most 75,939, 75,923 and 76,227. -/
theorem alignedMap_at_measurement (μ : AlignedMap) (akita : ℕ) (lo : μ.measured.1 ≤ akita)
    (hi : akita ≤ μ.measured.2) :
    μ.bytes μ.most + akita ≤ 80000 ∧
      (μ = .oneBlock → 79673 ≤ μ.bytes μ.most + akita ∧ μ.bytes μ.most + akita ≤ 79802 ∧
        198 ≤ 80000 - (μ.bytes μ.most + akita)) ∧
      (μ = .twoTables → 79662 ≤ μ.bytes μ.most + akita ∧ μ.bytes μ.most + akita ≤ 79781 ∧
        219 ≤ 80000 - (μ.bytes μ.most + akita)) ∧
      (μ = .oneAccumulator → 79169 ≤ μ.bytes μ.most + akita ∧ μ.bytes μ.most + akita ≤ 79301 ∧
        699 ≤ 80000 - (μ.bytes μ.most + akita)) ∧
      (AlignedMap.oneBlock.bytes 2 + akita ≤ 80000 ↔ akita ≤ 75939) ∧
      (AlignedMap.twoTables.bytes 2 + akita ≤ 80000 ↔ akita ≤ 75923) ∧
      (AlignedMap.oneAccumulator.bytes 1 + akita ≤ 80000 ↔ akita ≤ 76227) := by
  have one : AlignedMap.oneBlock.bytes 2 = 4061 := by decide
  have two : AlignedMap.twoTables.bytes 2 = 4077 := by decide
  have three : AlignedMap.oneAccumulator.bytes 1 = 3773 := by decide
  cases μ <;> simp only [AlignedMap.measured, AlignedMap.most] at lo hi ⊢ <;>
    rw [one, two, three] <;> simp <;> omega

/-- **The format does not keep any map's total under 80,000 bytes.** With the largest opening
that the verifier accepts on each map's row, the total is 82,723 bytes with one block of
`2^26` cells, 82,739 with two blocks of `2^25`, and 82,210 with one accumulator. -/
theorem alignedMap_format_bound :
    AlignedMap.oneBlock.bytes 2 + AlignedMap.oneBlock.admitted = 82723 ∧
      AlignedMap.twoTables.bytes 2 + AlignedMap.twoTables.admitted = 82739 ∧
      AlignedMap.oneAccumulator.bytes 1 + AlignedMap.oneAccumulator.admitted = 82210 ∧
      ∀ μ : AlignedMap, 80000 < μ.bytes μ.most + μ.admitted := by
  refine ⟨by decide, by decide, by decide, fun μ => ?_⟩
  cases μ <;> decide

end VariantR

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
