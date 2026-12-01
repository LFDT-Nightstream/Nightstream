import NightstreamFPrime.Spec.Compression.Akita.Common
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules

/-! The numbers of the test schedule file `crates/ns-compress/artifacts/key20.aks` that
`key30.aks` does not have: the root with three opening groups and the packing level 1 (Akita,
ePrint 2026/1983, revision of 2026-11-23, (28), (53), (55) and Section 9.3). `Common.lean` has the
levels 2 to 5 and the terminal. `tests/AkitaSchedules.lean` compares each number that the file
holds with the file. No claim reads a declaration of this file.

- `root` is the fold of the key polynomial, `W` and `V`. `level₁` is the level after it. `norm₃`
  and `norm₄` have `Γ`, `S_max` and `ν_norm` of the Euclidean route of the levels 3 and 4.
- These numbers are not in the file. They are fixed in the Akita code (revision `d50f700f`). A
  quotient has `quotientDigits = ⌈64/3⌉` digits (`crates/akita-params/src/witness/tail.rs`).
  `rootBatch` is the least `s_rel` with a place for each row over `E`, which is the number of the
  pinned code (`relation_row_index_num_vars` in `crates/akita-params/src/layout/params.rs`).
- `families` has the pair `(n₁, n₂)` of the challenge family of each group of each level.
- `Replay.root20` and `Replay.layout20` are the statement shape and the layout of the replay for
  the row of `key20.aks` (`Replay/Statement.lean`, `Replay/Schedules.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key20

/-- The root fold: the groups of the key polynomial, `W` and `V` in this order, with the shared
matrix `D` of rank 1 over `R_{q,128}` and its compression maps. -/
def root : Batch (Fin 3) where
  shape := ![Shape.key20, Common.shapeW, Common.shapeV]
  carrierDegree := ![128, 64, 64]
  carrierPositive g := ⟨by revert g; decide⟩
  planes _ := 2
  packing := ![4, 4, 8]
  tower := by decide
  fold := ![Descriptor.key20, ⟨51, 8, 6⟩, ⟨51, 8, 6⟩]
  openDegree := 128
  openDivides := by decide
  openRank := 1
  chain := some (Common.maps 128)

/-- `μ` of the root: the count of variables of the table of level 1. -/
def rootVars : ℕ := 22

/-- `s_rel` of the root. -/
def rootBatch : ℕ := 5

/-- `δ_quot` of the root and of level 1, in the base 8. -/
def quotientDigits : ℕ := 22

/-- Level 1, with coefficient packing in the subring of degree 64. -/
def level₁ : Common.Level where
  shape := {
    innerDegree := 1024, outerDegree := 128, divides := ⟨8, rfl⟩, blocks := 28
    blockLength := 128, sourceBase := 8, sourceDigits := 1, innerRank := 1, openingBase := 8
    openingDigits := 22, certifiedBase := 8, outerRank := 1, slices := 8
    chain := some (Common.maps 1024) }
  opening := {
    carrierDegree := 64, planes := 2, packing := 8, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (Common.maps 128) }
  fold := ⟨51, 8, 4⟩
  vars := 21
  batch := 4

def norm₃ : Common.Squared := ⟨13, 990011035, 15⟩

def norm₄ : Common.Squared := ⟨18, 1325539644, 15⟩

/-- The pair `(n₁, n₂)` of the challenge family of each group of each level of `key20.aks`, and
then of the terminal: the fields `count_pm1` and `count_pm2` of the file. -/
def families : List (List (ℕ × ℕ)) :=
  [[(31, 0), (31, 10), (31, 10)], [(31, 10)], [(31, 0)], [(31, 0)], [(31, 11)], [(31, 11)],
    [(31, 11)]]

/-- The pair of `families` for a group of a level. -/
def family (level group : ℕ) : ℕ × ℕ := (families.getD level []).getD group (0, 0)

end NightstreamFPrime.Spec.Compression.Akita.Key20

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

/-- The shape of the statement of the row of `key20.aks`. -/
def root20 : Array RootGroup := rootGroups Key20.root

def layout20With (order : ∀ n, Equiv.Perm (Fin n)) (zMax rice : ℕ) : Layout :=
  open Key20 Common in
  let R := rowLevel Akita.key20
  assemble [ofBatch (order 3) root (R 0) (family 0) rootVars rootBatch (root.shape 0).openingBase true
        quotientDigits,
      ofLevel level₁ (R 1) (family 1 0) (digits := quotientDigits), ofLevel level₂ (R 2) (family 2 0),
      ofLevel level₃ (R 3) (family 3 0) norm₃, ofLevel level₄ (R 4) (family 4 0) norm₄,
      ofLevel level₅ (R 5) (family 5 0) norm₅]
    0 terminal (family 6 0) normTerminal.limit zMax rice

/-- The layout of `key20.aks`. -/
def layout20 (zMax rice : ℕ) : Layout := layout20With groupOrder zMax rice

/-- The group of level 1 of `layout20`: 28 blocks, the subring of degree 64 in `A` of degree
1024, the family `(31, 10)`, no filter. -/
abbrev level₁Group : FoldGroup :=
  ⟨Key20.level₁.shape.blocks, Key20.level₁.shape.innerDegree,
    Key20.level₁.opening.carrierDegree, 31, 10, false⟩

end NightstreamFPrime.Spec.Compression.Akita.Replay
