-- SuperNeo #296, 68b0b0d, formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Akita/Key30.lean.
import NightstreamFPrime.Spec.Compression.Akita.Key30Opening

import tests.Meta.AxiomAudit

set_option autoImplicit false
set_option maxHeartbeats 1500000
set_option maxRecDepth 8192

namespace NightstreamFPrime.Spec.Compression.Akita.K30V27

open Key20 (maps Squared)

def shapeW := Key30.shapeW Key30.w26

def shapeV : Shape := { Key30.shapeV with
  innerDegree := 256, innerPositive := ⟨by decide⟩, divides := ⟨1, rfl⟩,
  sourceBase := 2 ^ 11, sourceDigits := 6, innerRank := 5,
  blocks := 512, blockLength := 1024 }

def root : Batch (Fin 3) := { Key30.root Key30.w26 with
  shape := ![Shape.key30, shapeW, shapeV]
  packing := ![8, 8, 1]
  fold := ![Descriptor.key30, ⟨31, 8, 9⟩, ⟨31, 8, 7⟩]
  tower := by intro g; fin_cases g <;> rfl }

def shapeS : Shape := { Key30.shapeS with
  innerDegree := 256, innerPositive := ⟨by decide⟩, divides := ⟨1, rfl⟩,
  innerRank := 4, blockLength := 256 }

def shapeW₁ : Shape := { Key30.shapeW₁ Key30.w27 with
  innerDegree := 256, innerPositive := ⟨by decide⟩, divides := ⟨1, rfl⟩,
  innerRank := 3, blocks := 292 }

def level₁ : Batch (Fin 2) := { Key30.level₁ Key30.w27 with
  shape := ![shapeS, shapeW₁]
  packing := fun _ => 1
  tower := by intro g; fin_cases g <;> rfl }

def level₂ := Key30.level₂ Key30.w27
def level₃ := Key30.level₃ Key30.w27
def level₄ := Key30.level₄
def level₅ := Key30.level₅
def level₆ := Key30.level₆
def terminal := Key30.terminal
def norm₅ := Key30.norm₅ Key30.w27
def norm₆ := Key30.norm₆
def normTerminal := Key30.normTerminal

def rootVars : ℕ := 28

def rootBatch : ℕ := 6

def quotientDigits₀ : ℕ := 22

def vars₁ : ℕ := 24

def batch₁ : ℕ := 5

def quotientDigits : ℕ := 16

def setupVars : ℕ := 23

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
    level₃.opening.quotientRoom level₃.fold quotientDigits ≤ 2 ^ level₃.vars ∧
    level₃.opening.rowCount + 1 ≤ 2 ^ level₃.batch ∧ 2 ≤ level₃.fold.responseBase ∧
    level₃.shape.certifiedBase < fieldModulus := by decide

theorem level₄_sized : level₄.opening.cells level₄.fold ≤ 2 ^ level₄.vars ∧
    level₄.opening.traceRowCount + 1 ≤ 2 ^ level₄.batch ∧ 2 ≤ level₄.fold.responseBase ∧
    level₄.shape.certifiedBase < fieldModulus := by decide

theorem tails_sized : ∀ L ∈ [level₅, level₆], L.opening.cells L.fold ≤ 2 ^ L.vars ∧
    L.opening.traceRowCount + 1 ≤ 2 ^ L.batch ∧ 2 ≤ L.fold.responseBase ∧
    L.shape.certifiedBase < fieldModulus := by decide

theorem norms_sized : ∀ entry ∈ [(level₅, norm₅), (level₆, norm₆)],
    entry.1.shape.blockLength * entry.1.shape.sourceDigits * entry.1.shape.innerDegree ≤
        2 ^ entry.1.vars ∧
      max (entry.1.shape.directLimit entry.1.fold) entry.2.limit < fieldModulus := by
  simp only [Shape.directLimit_eq]
  decide

theorem norms_response : ∀ entry ∈ [(level₅, norm₅), (level₆, norm₆)],
    entry.1.shape.blockLength * entry.1.shape.sourceDigits * entry.1.shape.innerDegree =
      2 ^ entry.2.vars := by decide

theorem quarters : 4 * 32 = level₄.shape.innerDegree ∧ 4 * 16 = level₅.shape.innerDegree ∧
    4 * 16 = level₆.shape.innerDegree ∧ 4 * 16 = terminal.innerDegree := by decide

theorem root_points : ∀ g, (root.shape g).blocks = 2 ^ ![9, 8, 9] g ∧
    (root.shape g).blockLength = 2 ^ ![10, 7, 10] g ∧
    (root.opening g).stride = 2 ^ ![4, 4, 1] g ∧ root.carrierDegree g = 2 ^ 7 ∧
    ![4, 4, 1] g + (7 + (![10, 7, 10] g + ![9, 8, 9] g)) = ![30, 26, 27] g := by
  decide

theorem level₁_points : ∀ g, (level₁.shape g).blocks ≤ 2 ^ ![7, 9] g ∧
    (level₁.shape g).blockLength = 2 ^ ![8, 11] g ∧ (level₁.opening g).stride = 2 ^ 1 ∧
    level₁.carrierDegree g = 2 ^ 7 ∧
    1 + (7 + (![8, 11] g + ![7, 9] g)) = ![setupVars, rootVars] g := by
  decide

theorem points : (level₂.opening.stride = 2 ^ 1 ∧
      level₂.opening.carrierDegree = 2 ^ 6 ∧ level₂.shape.blockLength = 2 ^ 11 ∧
      level₂.shape.blocks ≤ 2 ^ 6 ∧ 1 + (6 + (11 + 6)) = vars₁ ∧
      1 + (6 + (9 + 5)) = level₂.vars) ∧
    (level₃.opening.stride = 2 ^ 1 ∧ level₃.opening.carrierDegree = 2 ^ 6 ∧
      level₃.shape.blockLength = 2 ^ 9 ∧ level₃.shape.blocks ≤ 2 ^ 5) ∧
    (2 * 32 = 2 ^ 6 ∧ level₄.shape.blockLength = 2 ^ 9 ∧ level₄.shape.blocks ≤ 2 ^ 3 ∧
      6 + (9 + 3) = level₃.tail) ∧
    (2 * 16 = 2 ^ 5 ∧ level₅.shape.blockLength = 2 ^ 9 ∧ level₅.shape.blocks ≤ 2 ^ 3 ∧
      5 + (9 + 3) = level₄.tail) ∧
    (level₆.shape.blockLength = 2 ^ 8 ∧ level₆.shape.blocks ≤ 2 ^ 3 ∧
      5 + (8 + 3) = level₅.tail) ∧
    (terminal.blockLength = 2 ^ 8 ∧ terminal.blocks ≤ 2 ^ 3 ∧ 5 + (8 + 3) = level₆.tail) := by
  decide

theorem honest : (∀ g, (root.shape g).Honest) ∧ shapeS.Honest := by
  refine ⟨?_, ⟨⟨by decide, by decide, by decide, by decide⟩,
      ⟨by decide, by decide, by decide, by decide⟩, le_rfl, by decide,
      pathFits_of (by decide) (by decide)⟩⟩
  intro g
  fin_cases g
  · exact Shape.key30_honest
  · exact Key30.honest.1 Key30.w26 (by simp [Key30.rows]) 1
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
    level₃.opening.quotientRoom level₃.fold quotientDigits ≤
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

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.root_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.level₁_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.level₂_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.level₃_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.level₄_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.tails_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.norms_sized
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.norms_response
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.quarters
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.root_points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.level₁_points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.points
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.honest
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.live_cells
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30V27.covers

end NightstreamFPrime.Spec.Compression.Akita.K30V27
