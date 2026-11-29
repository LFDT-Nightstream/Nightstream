import NightstreamFPrime.Spec.Compression.Akita.Shapes
import NightstreamFPrime.Spec.Compression.Akita.Extract.Tower

/-! The numbers of the schedule file `crates/ns-compress/artifacts/key20.aks` for the tower of
`Extract/Tower.lean`: the root with three opening groups, the packing level 1, the trace levels 2
to 5 and the terminal (Akita, ePrint 2026/1983, revision of 2026-11-23, (28), (53), (55), (69),
(75), (76), (84) and Section 9.3). `tests/AkitaSchedules.lean` compares each number that the file
holds with the file.

- `root` is the fold of the key polynomial, `W` and `V`. `level₁` to `level₅` are the levels
  after it, and `terminal` is the shape of the terminal. `norm₃`, `norm₄`, `norm₅` and
  `normTerminal` have `Γ`, `S_max` and `ν_norm` of the Euclidean route.
- The file has the live blocks of a level in `live_blocks`, and `Shape.blocks` is this number.
- These numbers are not in the file. They are fixed in the Akita code (revision `d50f700f`). The
  compression maps have the ring degrees 64 and 32, the rank 1 and one position for each of the
  64 binary digits of each coefficient of their image
  (`crates/akita-params/src/compression.rs`). A quotient has `quotientDigits = ⌈64/3⌉` digits
  (`crates/akita-params/src/witness/tail.rs`). `Γ` is 13 in `R_{q,128}` and 18 in `R_{q,64}`
  (`crates/akita-challenges/src/config.rs`). The extension degree `k` is 2.
- These numbers are choices of this file. `Level.batch` and `rootBatch` are the least `s_rel` with
  a place for each row over `E`, which are the numbers of the pinned code
  (`relation_row_index_num_vars` in `crates/akita-params/src/layout/params.rs`). `level₅.vars` is
  the least `μ` with a place for each cell of the flat witness. The opening shape of a trace level
  has `k·h_car = 1`, because its fold challenges are in `R_{q,d_A}`. The fields of `terminal` for
  `B` are those of `level₅`, and the terminal does not read them.
- `root_degrees` gives the sum of the degrees of the ring rows of the root. The end
  `Batch.quotientRoom = cells + δ_quot·Σ_r d_r` of the witness of the model is the end of the
  witness of the Akita code, and the file has it with the last alignment of the code in
  `output_witness_len` (`tests/AkitaSchedules.lean`).
- `live_cells`: the live blocks of each level after the root and of the terminal have each cell
  that the flat witness of the level before it can use (Akita Section 4.5, (40) to (42)). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

/-- The input of each compression map has a position for each of 64 binary digits of its
image. -/
theorem pathFits_of {d n : ℕ} {c : ChainShape} (first : n * d * 64 ≤ c.firstWidth * c.firstDegree)
    (second : c.firstRank * c.firstDegree * 64 ≤ c.secondWidth * c.secondDegree) :
    PathFits d n (some c) :=
  ⟨(Nat.mul_le_mul_left _ binaryDigits_le).trans first,
    (Nat.mul_le_mul_left _ binaryDigits_le).trans second⟩

/-- `U_dir` of a trace level is `N_A·(Σ_{a<δ_f} b_z^a·b⋆/2)²` for `N_A = M·δ_com·d_A`. -/
theorem Shape.directLimit_eq (S : Shape) (fold : Descriptor) :
    S.directLimit fold = S.blockLength * S.sourceDigits * S.innerDegree *
      (∑ a : Fin fold.responseDigits, fold.responseBase ^ (a : ℕ) * (S.certifiedBase / 2)) ^ 2 := by
  rw [Shape.directLimit, directBound, Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]

namespace Key20

/-- The compression maps of an image of `width` coefficients (Akita Section 4.5). -/
def maps (width : ℕ) : ChainShape where
  firstDegree := 64
  firstRank := 1
  firstWidth := width
  secondDegree := 32
  secondRank := 1
  secondWidth := 128

/-- The commitment shape of `W`: a table of `2^16` cells in 16 blocks of 8 elements of
`R_{q,512}`. -/
def shapeW : Shape where
  innerDegree := 512
  outerDegree := 128
  divides := ⟨4, rfl⟩
  blocks := 16
  blockLength := 8
  sourceBase := 2 ^ 10
  sourceDigits := 7
  innerRank := 2
  openingBase := 8
  openingDigits := 22
  certifiedBase := 8
  outerRank := 1
  slices := 8
  chain := some (maps 1024)

/-- The commitment shape of `V`: a table of `2^16` cells in 8 blocks of 8 elements of
`R_{q,1024}`. -/
def shapeV : Shape where
  innerDegree := 1024
  outerDegree := 128
  divides := ⟨8, rfl⟩
  blocks := 8
  blockLength := 8
  sourceBase := 2 ^ 10
  sourceDigits := 7
  innerRank := 1
  openingBase := 8
  openingDigits := 22
  certifiedBase := 8
  outerRank := 1
  slices := 1
  chain := some (maps 128)

/-- The root fold: the groups of the key polynomial, `W` and `V` in this order, with the shared
matrix `D` of rank 1 over `R_{q,128}` and its compression maps. -/
def root : Batch (Fin 3) where
  shape := ![Shape.key20, shapeW, shapeV]
  carrierDegree := ![128, 64, 64]
  carrierPositive g := ⟨by revert g; decide⟩
  planes _ := 2
  packing := ![4, 4, 8]
  tower := by decide
  fold := ![Descriptor.key20, ⟨51, 8, 6⟩, ⟨51, 8, 6⟩]
  openDegree := 128
  openDivides := by decide
  openRank := 1
  chain := some (maps 128)

/-- `μ` of the root: the count of variables of the table of level 1. -/
def rootVars : ℕ := 22

/-- `s_rel` of the root. -/
def rootBatch : ℕ := 5

/-- `δ_quot` of the root and of level 1, in the base 8. -/
def quotientDigits : ℕ := 22

/-- The numbers of a level after the root: the commitment shape of its source, the shape of its
opening, its opening descriptor, the count `μ` of variables of its flat witness and `s_rel`. -/
structure Level where
  shape : Shape
  opening : OpeningShape shape
  fold : Descriptor
  vars : ℕ
  batch : ℕ

/-- `ν` of the tensor reduction after the checks of a level: the final point has `μ`
coordinates. -/
def Level.tail (L : Level) : ℕ := L.vars - 1

/-- The numbers of the Euclidean route of a level: `Γ`, `S_max` and `ν_norm`, for a response of
`2^ν_norm` coordinates. -/
structure Squared where
  operator : ℕ
  limit : ℕ
  vars : ℕ

/-- Level 1, with coefficient packing in the subring of degree 64. -/
def level₁ : Level where
  shape := {
    innerDegree := 1024, outerDegree := 128, divides := ⟨8, rfl⟩, blocks := 28
    blockLength := 128, sourceBase := 8, sourceDigits := 1, innerRank := 1, openingBase := 8
    openingDigits := 22, certifiedBase := 8, outerRank := 1, slices := 8
    chain := some (maps 1024) }
  opening := {
    carrierDegree := 64, planes := 2, packing := 8, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨51, 8, 4⟩
  vars := 21
  batch := 4

/-- Level 2, with evaluation trace and the coefficient norm. -/
def level₂ : Level where
  shape := {
    innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩, blocks := 21
    blockLength := 512, sourceBase := 8, sourceDigits := 1, innerRank := 4, openingBase := 32
    openingDigits := 13, certifiedBase := 32, outerRank := 1, slices := 1
    chain := some (maps 128) }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 32, 2⟩
  vars := 19
  batch := 4

/-- Level 3, with evaluation trace and the Euclidean norm. -/
def level₃ : Level where
  shape := {
    innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩, blocks := 11
    blockLength := 256, sourceBase := 32, sourceDigits := 1, innerRank := 4, openingBase := 32
    openingDigits := 13, certifiedBase := 32, outerRank := 1, slices := 1
    chain := some (maps 128) }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 32, 3⟩
  vars := 18
  batch := 4

/-- Level 4, with evaluation trace, the Euclidean norm and no compression maps. -/
def level₄ : Level where
  shape := {
    innerDegree := 64, outerDegree := 64, divides := ⟨1, rfl⟩, blocks := 7
    blockLength := 512, sourceBase := 32, sourceDigits := 1, innerRank := 8, openingBase := 64
    openingDigits := 11, certifiedBase := 64, outerRank := 3, slices := 1, chain := none }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := none }
  fold := ⟨53, 64, 2⟩
  vars := 17
  batch := 4

/-- Level 5, with evaluation trace, the Euclidean norm and no compression maps. -/
def level₅ : Level where
  shape := {
    innerDegree := 64, outerDegree := 64, divides := ⟨1, rfl⟩, blocks := 7
    blockLength := 256, sourceBase := 64, sourceDigits := 1, innerRank := 8, openingBase := 64
    openingDigits := 11, certifiedBase := 64, outerRank := 3, slices := 1, chain := none }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := none }
  fold := ⟨53, 64, 2⟩
  vars := 17
  batch := 4

/-- The shape of the terminal: 5 blocks of 256 elements of `R_{q,64}` under `A_term` of rank 8. -/
def terminal : Shape := { level₅.shape with blocks := 5 }

def norm₃ : Squared := ⟨13, 990011035, 15⟩

def norm₄ : Squared := ⟨18, 1325539644, 15⟩

def norm₅ : Squared := ⟨18, 3029804899, 14⟩

def normTerminal : Squared := ⟨18, 2417093711, 14⟩

end Key20

end NightstreamFPrime.Spec.Compression.Akita
