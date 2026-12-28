import WRoot

/-! Adapted from SuperNeo #296 at 68b0b0d, Akita/Key20.lean.
The geometry and bounds are from adapter/src/support/joint-19-21-21.json. -/

namespace Whiteout.WLevels

open NightstreamFPrime.Spec (fieldModulus)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Key20 (maps Squared)

run_cmd do
  let ns := Lean.mkPrivateNameCore `WRoot `Whiteout.WRoot
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def level₁ : Key20.Level where
  shape := {
    innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩, blocks := 42
    blockLength := 512, sourceBase := 8, sourceDigits := 1, innerRank := 5, openingBase := 16
    openingDigits := 16, certifiedBase := 16, outerRank := 1, slices := 2
    chain := some (maps 256) }
  opening := {
    carrierDegree := 64, planes := 2, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨51, 16, 3⟩
  vars := 20
  batch := 4

private def level₂ : Key20.Level where
  shape := { Key20.level₂.shape with blocks := 12, sourceBase := 16 }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 32, 2⟩
  vars := 18
  batch := 4

private def level₃ : Key20.Level where
  shape := { Key20.level₄.shape with blocks := 8, chain := some (maps 192) }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := some (maps 128) }
  fold := ⟨53, 64, 2⟩
  vars := 18
  batch := 5

private def level₄ : Key20.Level where
  shape := { Key20.level₅.shape with blocks := 5, blockLength := 512, outerRank := 2 }
  opening := {
    carrierDegree := 64, planes := 1, packing := 1, tower := rfl, openDegree := 64
    openDivides := ⟨1, rfl⟩, openRank := 2, chain := none }
  fold := ⟨53, 64, 2⟩
  vars := 17
  batch := 4

private def terminal : Shape := { Key20.terminal with blocks := 6 }

private def norm₃ : Squared := ⟨18, 1709782253, 15⟩
private def norm₄ : Squared := ⟨18, 3285939594, 15⟩
private def normTerminal : Squared := ⟨18, 2613109367, 14⟩

private theorem root_sized : root.cells ≤ 2 ^ 22 ∧ root.rowCount + 1 ≤ 2 ^ 5 ∧
    (∀ g, 2 ≤ (root.fold g).responseBase) ∧ (∀ g, (root.shape g).certifiedBase = 8) ∧
    8 < fieldModulus := by decide

private theorem root_room : root.quotientRoom 22 ≤ 2 ^ 22 := by decide

private theorem level₁_sized : level₁.opening.cells level₁.fold ≤ 2 ^ level₁.vars ∧
    level₁.opening.quotientRoom level₁.fold 16 ≤ 2 ^ level₁.vars ∧
    level₁.opening.rowCount + 1 ≤ 2 ^ level₁.batch ∧ 2 ≤ level₁.fold.responseBase ∧
    level₁.shape.certifiedBase < fieldModulus := by decide

private theorem sized₂ : level₂.opening.cells level₂.fold ≤ 2 ^ level₂.vars ∧
    level₂.opening.traceRowCount + 1 ≤ 2 ^ level₂.batch ∧ 2 ≤ level₂.fold.responseBase ∧
    level₂.shape.certifiedBase < fieldModulus := by decide

private theorem sized₃ : level₃.opening.cells level₃.fold ≤ 2 ^ level₃.vars ∧
    level₃.opening.traceRowCount + 1 ≤ 2 ^ level₃.batch ∧ 2 ≤ level₃.fold.responseBase ∧
    level₃.shape.certifiedBase < fieldModulus := by decide

private theorem sized₄ : level₄.opening.cells level₄.fold ≤ 2 ^ level₄.vars ∧
    level₄.opening.traceRowCount + 1 ≤ 2 ^ level₄.batch ∧ 2 ≤ level₄.fold.responseBase ∧
    level₄.shape.certifiedBase < fieldModulus := by decide

private theorem norms_sized : ∀ entry ∈ [(level₃, norm₃), (level₄, norm₄)],
    entry.1.shape.blockLength * entry.1.shape.sourceDigits * entry.1.shape.innerDegree ≤
        2 ^ entry.1.vars ∧
      max (entry.1.shape.directLimit entry.1.fold) entry.2.limit < fieldModulus := by
  simp only [Shape.directLimit_eq]
  decide

-- akita-params/src/witness/tail.rs, final alignment is 1024 cells at the root.
private theorem extents :
    root.quotientRoom 22 + 320 = 2739200 ∧ level₁.opening.quotientRoom level₁.fold 16 = 766976 ∧
    level₂.opening.cells level₂.fold = 255488 ∧ level₃.opening.cells level₃.fold = 144896 ∧
    level₄.opening.cells level₄.fold = 97216 ∧ 97216 = 1519 * terminal.innerDegree ∧
    1519 ≤ terminal.blockLength * terminal.blocks := by decide

private theorem rows :
    root.rowCount = 16 ∧ level₁.opening.rowCount = 13 ∧ level₂.opening.traceRowCount = 11 ∧
    level₃.opening.traceRowCount = 18 ∧ level₄.opening.traceRowCount = 13 := by decide

end Whiteout.WLevels
