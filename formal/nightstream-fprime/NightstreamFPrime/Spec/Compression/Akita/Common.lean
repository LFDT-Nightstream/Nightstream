import NightstreamFPrime.Spec.Compression.Akita.Shapes
import NightstreamFPrime.Spec.Compression.Akita.Extract.Tower

/-! The level type of the tower of `Extract/Tower.lean`, and the numbers of the levels 2 to 5 and
of the terminal of the test schedule file `crates/ns-compress/artifacts/key20.aks` (Akita, ePrint
2026/1983, revision of 2026-11-23, (28), (53), (55), (69), (75), (76), (84) and Section 9.3).
`tests/AkitaSchedules.lean` compares each number that the file holds with the file.

- `Level` has the numbers of a level after the root, `Squared` has `Γ`, `S_max` and `ν_norm` of
  the Euclidean route of a level, and `maps` has the compression maps of an image. `Key30.lean`
  uses the three for `key30.aks`.
- `level₄`, `level₅`, `terminal`, `norm₅` and `normTerminal` are also the numbers of the levels 5
  and 6 and of the terminal of `key30.aks` (`Key30.level₅`, `Key30.level₆`, `Key30.terminal`,
  `Key30.norm₆`, `Key30.normTerminal`).
- `shapeW`, `shapeV`, `level₂` and `level₃` are numbers of `key20.aks` only. `Key20.lean` has the
  root and the level 1 of `key20.aks`.
- The file has the live blocks of a level in `live_blocks`, and `Shape.blocks` is this number.
- These numbers are not in the file. They are fixed in the Akita code (revision `d50f700f`). The
  compression maps have the ring degrees 64 and 32, the rank 1 and one position for each of the
  64 binary digits of each coefficient of their image
  (`crates/akita-params/src/compression.rs`). `Γ` is 13 in `R_{q,128}` and 18 in `R_{q,64}`
  (`crates/akita-challenges/src/config.rs`). The extension degree `k` is 2.
- These numbers are choices of this file. `Level.batch` is the least `s_rel` with a place for
  each row over `E`, which is the number of the pinned code (`relation_row_index_num_vars` in
  `crates/akita-params/src/layout/params.rs`). `level₅.vars` is the least `μ` with a place for
  each cell of the flat witness. The opening shape of a trace level has `k·h_car = 1`, because
  its fold challenges are in `R_{q,d_A}`. The fields of `terminal` for `B` are those of
  `level₅`, and the terminal does not read them. -/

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

namespace Common

/-- The compression maps of an image of `width` coefficients (Akita Section 4.5). -/
def maps (width : ℕ) : ChainShape where
  firstDegree := 64
  firstRank := 1
  firstWidth := width
  secondDegree := 32
  secondRank := 1
  secondWidth := 128

/-- The commitment shape of `W` of `key20.aks`: a table of `2^16` cells in 16 blocks of 8 elements of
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

/-- The commitment shape of `V` of `key20.aks`: a table of `2^16` cells in 8 blocks of 8 elements of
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

/-- Level 2 of `key20.aks`, with evaluation trace and the coefficient norm. -/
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

/-- Level 3 of `key20.aks`, with evaluation trace and the Euclidean norm. -/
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

/-- Level 4 of `key20.aks` and level 5 of `key30.aks`, with evaluation trace, the Euclidean norm and no compression maps. -/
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

/-- Level 5 of `key20.aks` and level 6 of `key30.aks`, with evaluation trace, the Euclidean norm and no compression maps. -/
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

/-- The shape of the terminal of the two schedule files: 5 blocks of 256 elements of `R_{q,64}` under `A_term` of rank 8. -/
def terminal : Shape := { level₅.shape with blocks := 5 }

def norm₅ : Squared := ⟨18, 3029804899, 14⟩

def normTerminal : Squared := ⟨18, 2417093711, 14⟩

end Common

end NightstreamFPrime.Spec.Compression.Akita
