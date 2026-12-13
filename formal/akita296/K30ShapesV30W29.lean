-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Key30.lean.
import NightstreamFPrime.Spec.Compression.Akita.Key30Opening

import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace NightstreamFPrime.Spec.Compression.Akita.K30V30W29

open Key20 (maps Squared)

def shapeW : Shape :=
  { innerDegree := 2048, outerDegree := 128, divides := ⟨16, rfl⟩
    blocks := 512, blockLength := 512, sourceBase := 65536, sourceDigits := 4
    innerRank := 1, openingBase := 8, openingDigits := 22, certifiedBase := 8
    outerRank := 1, slices := 8, chain := some (maps 1024) }

def shapeV : Shape :=
  { innerDegree := 512, outerDegree := 256, divides := ⟨2, rfl⟩
    blocks := 1024, blockLength := 2048, sourceBase := 8192, sourceDigits := 5
    innerRank := 3, openingBase := 8, openingDigits := 22, certifiedBase := 8
    outerRank := 1, slices := 4, chain := some (maps 1024) }

def root : Batch (Fin 3) where
  shape := ![Shape.key30, shapeW, shapeV]
  carrierDegree _ := 128
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing := ![8, 8, 2]
  tower g := by fin_cases g <;> rfl
  fold := ![⟨31, 8, 9⟩, ⟨31, 8, 9⟩, ⟨31, 8, 8⟩]
  openDegree := 256
  openDivides _ := ⟨1, rfl⟩
  openRank := 1
  chain := some (maps 256)

def shapeS : Shape :=
  { innerDegree := 512, outerDegree := 256, divides := ⟨2, rfl⟩
    blocks := 128, blockLength := 256, sourceBase := 256, sourceDigits := 8
    innerRank := 2, openingBase := 16, openingDigits := 16, certifiedBase := 16
    outerRank := 1, slices := 1, chain := some (maps 256) }

def shapeW₁ : Shape :=
  { innerDegree := 512, outerDegree := 256, divides := ⟨2, rfl⟩
    blocks := 237, blockLength := 2048, sourceBase := 8, sourceDigits := 1
    innerRank := 2, openingBase := 16, openingDigits := 16, certifiedBase := 16
    outerRank := 1, slices := 2, chain := some (maps 512) }

def level₁ : Batch (Fin 2) where
  shape := ![shapeS, shapeW₁]
  carrierDegree _ := 128
  carrierPositive _ := ⟨by decide⟩
  planes _ := 2
  packing := ![2, 2]
  tower g := by fin_cases g <;> rfl
  fold := ![⟨31, 16, 4⟩, ⟨31, 16, 3⟩]
  openDegree := 256
  openDivides _ := ⟨1, rfl⟩
  openRank := 1
  chain := some (maps 256)

def level₂ : Key20.Level where
  shape :=
  { innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩
    blocks := 58, blockLength := 2048, sourceBase := 16, sourceDigits := 1
    innerRank := 6, openingBase := 16, openingDigits := 16, certifiedBase := 16
    outerRank := 1, slices := 1, chain := some (maps 128) }
  opening := {
    carrierDegree := 64, planes := 2, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨51, 16, 3⟩
  vars := 21
  batch := 4

def level₃ : Key20.Level where
  shape :=
  { innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩
    blocks := 26, blockLength := 512, sourceBase := 16, sourceDigits := 1
    innerRank := 4, openingBase := 16, openingDigits := 16, certifiedBase := 16
    outerRank := 1, slices := 1, chain := some (maps 128) }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 16, 3⟩
  vars := 19
  batch := 4

def norm₃ : Squared := ⟨13, 1488202348, 16⟩

def level₄ : Key20.Level where
  shape :=
  { innerDegree := 128, outerDegree := 128, divides := ⟨1, rfl⟩
    blocks := 15, blockLength := 256, sourceBase := 16, sourceDigits := 1
    innerRank := 4, openingBase := 32, openingDigits := 13, certifiedBase := 32
    outerRank := 1, slices := 1, chain := some (maps 128) }
  opening := {
    carrierDegree := 128, planes := 1, packing := 1, tower := rfl, openDegree := 128
    openDivides := ⟨1, rfl⟩, openRank := 1, chain := some (maps 128) }
  fold := ⟨31, 32, 2⟩
  vars := 18
  batch := 4

def level₅ := Key30.level₅
def norm₅ : Squared := ⟨18, 1592951730, 15⟩

def level₆ := Key30.level₆
def norm₆ : Squared := ⟨18, 3050574770, 14⟩

def terminal := Key30.terminal
def normTerminal := Key30.normTerminal
def rootVars : ℕ := 28
def rootBatch : ℕ := 6
def quotientDigits₀ : ℕ := 22
def vars₁ : ℕ := 24
def batch₁ : ℕ := 5
def quotientDigits : ℕ := 16
def setupVars : ℕ := 24

theorem root_sized : root.cells ≤ 2 ^ rootVars ∧
    root.quotientRoom quotientDigits₀ ≤ 2 ^ rootVars ∧
    root.rowCount + 1 ≤ 2 ^ rootBatch ∧ (∀ g, 2 ≤ (root.fold g).responseBase) ∧
    (∀ g, (root.shape g).certifiedBase = 8) ∧ 8 < fieldModulus := by decide

theorem level₁_sized : level₁.cells ≤ 2 ^ vars₁ ∧
    level₁.quotientRoom quotientDigits ≤ 2 ^ vars₁ ∧
    level₁.rowCount + 1 ≤ 2 ^ batch₁ ∧ (∀ g, 2 ≤ (level₁.fold g).responseBase) ∧
    (∀ g, (level₁.shape g).certifiedBase = 16) ∧ 16 < fieldModulus := by decide

theorem level₂_sized :
    level₂.opening.cells level₂.fold ≤ 2 ^ level₂.vars ∧
    level₂.opening.quotientRoom level₂.fold quotientDigits ≤ 2 ^ level₂.vars ∧
    level₂.opening.rowCount + 1 ≤ 2 ^ level₂.batch ∧
    2 ≤ level₂.fold.responseBase ∧ level₂.shape.certifiedBase < fieldModulus := by decide

theorem level₃_sized : level₃.opening.cells level₃.fold ≤ 2 ^ level₃.vars ∧
    level₃.opening.traceRowCount + 1 ≤ 2 ^ level₃.batch ∧ 2 ≤ level₃.fold.responseBase ∧
    level₃.shape.certifiedBase < fieldModulus := by decide

theorem norm₃_sized :
    level₃.shape.blockLength * level₃.shape.sourceDigits * level₃.shape.innerDegree ≤ 2 ^ level₃.vars ∧
    max (level₃.shape.directLimit level₃.fold) norm₃.limit < fieldModulus ∧
    level₃.shape.blockLength * level₃.shape.sourceDigits * level₃.shape.innerDegree = 2 ^ norm₃.vars := by
  simp only [Shape.directLimit_eq]
  decide

theorem quarter₃ : 4 * 32 = level₃.shape.innerDegree := by decide

theorem level₄_sized : level₄.opening.cells level₄.fold ≤ 2 ^ level₄.vars ∧
    level₄.opening.traceRowCount + 1 ≤ 2 ^ level₄.batch ∧ 2 ≤ level₄.fold.responseBase ∧
    level₄.shape.certifiedBase < fieldModulus := by decide

theorem quarter₄ : 4 * 32 = level₄.shape.innerDegree := by decide

theorem level₅_sized : level₅.opening.cells level₅.fold ≤ 2 ^ level₅.vars ∧
    level₅.opening.traceRowCount + 1 ≤ 2 ^ level₅.batch ∧ 2 ≤ level₅.fold.responseBase ∧
    level₅.shape.certifiedBase < fieldModulus := by decide

theorem norm₅_sized :
    level₅.shape.blockLength * level₅.shape.sourceDigits * level₅.shape.innerDegree ≤ 2 ^ level₅.vars ∧
    max (level₅.shape.directLimit level₅.fold) norm₅.limit < fieldModulus ∧
    level₅.shape.blockLength * level₅.shape.sourceDigits * level₅.shape.innerDegree = 2 ^ norm₅.vars := by
  simp only [Shape.directLimit_eq]
  decide

theorem quarter₅ : 4 * 16 = level₅.shape.innerDegree := by decide

theorem level₆_sized : level₆.opening.cells level₆.fold ≤ 2 ^ level₆.vars ∧
    level₆.opening.traceRowCount + 1 ≤ 2 ^ level₆.batch ∧ 2 ≤ level₆.fold.responseBase ∧
    level₆.shape.certifiedBase < fieldModulus := by decide

theorem norm₆_sized :
    level₆.shape.blockLength * level₆.shape.sourceDigits * level₆.shape.innerDegree ≤ 2 ^ level₆.vars ∧
    max (level₆.shape.directLimit level₆.fold) norm₆.limit < fieldModulus ∧
    level₆.shape.blockLength * level₆.shape.sourceDigits * level₆.shape.innerDegree = 2 ^ norm₆.vars := by
  simp only [Shape.directLimit_eq]
  decide

theorem quarter₆ : 4 * 16 = level₆.shape.innerDegree := by decide

theorem quarter₇ : 4 * 16 = terminal.innerDegree := by decide

theorem root_points : ∀ g, (root.shape g).blocks = 2 ^ ![9, 9, 10] g ∧
    (root.shape g).blockLength = 2 ^ ![10, 9, 11] g ∧
    (root.opening g).stride = 2 ^ ![4, 4, 2] g ∧ root.carrierDegree g = 2 ^ 7 ∧
    ![4, 4, 2] g + (7 + (![10, 9, 11] g + ![9, 9, 10] g)) = ![30, 29, 30] g := by decide

theorem level₁_points : ∀ g, (level₁.shape g).blocks ≤ 2 ^ ![7, 8] g ∧
    (level₁.shape g).blockLength = 2 ^ ![8, 11] g ∧
    (level₁.opening g).stride = 2 ^ ![2, 2] g ∧ level₁.carrierDegree g = 2 ^ 7 ∧
    ![2, 2] g + (7 + (![8, 11] g + ![7, 8] g)) = ![24, 28] g := by decide

theorem points :
    (level₂.opening.stride = 2 ^ 1 ∧ level₂.opening.carrierDegree = 2 ^ 6 ∧
      level₂.shape.blockLength = 2 ^ 11 ∧ level₂.shape.blocks ≤ 2 ^ 6 ∧
      7 + (11 + 6) = vars₁) ∧
    (2 * 32 = 2 ^ 6 ∧
      level₃.shape.blockLength = 2 ^ 9 ∧ level₃.shape.blocks ≤ 2 ^ 5 ∧
      7 + (9 + 5) = level₂.vars) ∧
    (2 * 32 = 2 ^ 6 ∧
      level₄.shape.blockLength = 2 ^ 8 ∧ level₄.shape.blocks ≤ 2 ^ 4 ∧
      7 + (8 + 4) = level₃.vars) ∧
    (2 * 16 = 2 ^ 5 ∧
      level₅.shape.blockLength = 2 ^ 9 ∧ level₅.shape.blocks ≤ 2 ^ 3 ∧
      6 + (9 + 3) = level₄.vars) ∧
    (2 * 16 = 2 ^ 5 ∧
      level₆.shape.blockLength = 2 ^ 8 ∧ level₆.shape.blocks ≤ 2 ^ 3 ∧
      6 + (8 + 3) = level₅.vars) ∧
    (2 * 16 = 2 ^ 5 ∧
      terminal.blockLength = 2 ^ 8 ∧ terminal.blocks ≤ 2 ^ 3 ∧
      6 + (8 + 3) = level₆.vars) := by decide

theorem honest : (∀ g, (root.shape g).Honest) ∧ shapeS.Honest := by
  refine ⟨?_, ⟨⟨by decide, by decide, by decide, by decide⟩,
      ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
      pathFits_of (by decide) (by decide)⟩⟩
  intro g
  fin_cases g
  · exact Shape.key30_honest
  · exact ⟨⟨by decide, by decide, by decide, by decide⟩,
      ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
      pathFits_of (by decide) (by decide)⟩
  · exact ⟨⟨by decide, by decide, by decide, by decide⟩,
      ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
      pathFits_of (by decide) (by decide)⟩

theorem live_cells :
    (root.quotientRoom quotientDigits₀ ≤
          shapeW₁.blocks * (shapeW₁.blockLength * shapeW₁.innerDegree) ∧
        level₁.quotientRoom quotientDigits ≤
          level₂.shape.blocks * (level₂.shape.blockLength * level₂.shape.innerDegree) ∧
        level₂.opening.quotientRoom level₂.fold quotientDigits ≤
          level₃.shape.blocks * (level₃.shape.blockLength * level₃.shape.innerDegree)) ∧
    level₃.opening.cells level₃.fold ≤
        level₄.shape.blocks * (level₄.shape.blockLength * level₄.shape.innerDegree) ∧
      level₄.opening.cells level₄.fold ≤
        level₅.shape.blocks * (level₅.shape.blockLength * level₅.shape.innerDegree) ∧
      level₅.opening.cells level₅.fold ≤
        level₆.shape.blocks * (level₆.shape.blockLength * level₆.shape.innerDegree) ∧
      level₆.opening.cells level₆.fold ≤
        terminal.blocks * (terminal.blockLength * terminal.innerDegree) := by decide

theorem covers : (Radix 8 ∧ fieldModulus ≤ 8 ^ quotientDigits₀) ∧
    Radix 16 ∧ fieldModulus ≤ 16 ^ quotientDigits :=
  ⟨⟨⟨by decide, by decide, by decide⟩, by decide⟩, ⟨by decide, by decide, by decide⟩, by decide⟩

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.root_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₁_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₂_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₃_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.norm₃_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.quarter₃
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₄_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.quarter₄
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₅_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.norm₅_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.quarter₅
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₆_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.norm₆_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.quarter₆
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.quarter₇
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.root_points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.level₁_points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.honest
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.live_cells
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V30W29.covers

end NightstreamFPrime.Spec.Compression.Akita.K30V30W29
