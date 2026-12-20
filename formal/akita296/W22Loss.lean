import W22Shapes

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.W22

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec (fieldModulus)

section Stages

variable (E : Type) [Fintype E] [Nonempty E]

local notation "open128" => Replay.CodeSlot.open (E := E) Key20.open128 Key20.open128_fits
local notation "open64" => Replay.CodeSlot.open (E := E) Key20.open64 Key20.open64_fits
local notation "kept64" => Replay.CodeSlot.kept64 (E := E)

noncomputable def rootError : ℝ :=
  1 / 2 ^ foldWorkBits (Fintype.card root.Block) root.familyBits *
    (∑ _ : root.Block, slotChance open64) +
  (credit (foldCosts E (2 * root.largestDegree - 1) 23 4 8 root.compressed)
    ((foldLosses (2 * root.innerMax - 1) 23 4 8 root.compressed).map workBits)).sum

noncomputable def firstError : ℝ :=
  1 / 2 ^ foldWorkBits level₁.shape.blocks (setBits false level₁.opening.carrierDegree) *
    (∑ _ : Fin level₁.shape.blocks, slotChance open128) +
  (credit (foldCosts E (2 * level₁.opening.largestDegree - 1) level₁.vars level₁.batch
      level₁.shape.certifiedBase (level₁.opening.compressed level₁.fold))
    ((foldLosses (2 * level₁.shape.innerDegree - 1) level₁.vars level₁.batch
      level₁.shape.certifiedBase (level₁.opening.compressed level₁.fold)).map workBits)).sum

noncomputable def packingError : ℝ :=
  1 / 2 ^ foldWorkBits level₂.shape.blocks (setBits false level₂.opening.carrierDegree) *
    (∑ _ : Fin level₂.shape.blocks, slotChance open64) +
  (credit (foldCosts E (2 * level₂.opening.largestDegree - 1) level₂.vars level₂.batch
      level₂.shape.certifiedBase (level₂.opening.compressed level₂.fold) ++ tensorCosts E level₂.tail)
    ((foldLosses (2 * level₂.shape.innerDegree - 1) level₂.vars level₂.batch
      level₂.shape.certifiedBase (level₂.opening.compressed level₂.fold)).map workBits ++
        (tensorLosses level₂.tail).map workBits)).sum

noncomputable def traceError (level : Key20.Level) : ℝ :=
  1 / 2 ^ foldWorkBits level.shape.blocks (setBits true level.shape.innerDegree) *
    (∑ _ : Fin level.shape.blocks, slotChance kept64) +
  (credit (foldCostsSq E (level.opening.largestDegree - 1) level.vars level.batch
      level.shape.certifiedBase (level.opening.compressed level.fold) ++ tensorCosts E level.tail)
    ((foldLossesSq (2 * level.shape.innerDegree - 1) level.vars level.batch
      level.shape.certifiedBase (level.opening.compressed level.fold)).map workBits ++
        (tensorLosses level.tail).map workBits)).sum

noncomputable def towerError : ℝ :=
  rootError E + (firstError E + (packingError E + (traceError E trace₃ +
    (traceError E trace₄ + (traceError E trace₅ +
      1 / 2 ^ foldWorkBits terminal.blocks (setBits true terminal.innerDegree) *
        (terminal.blocks * slotChance kept64))))))

end Stages
end ProtogaLattice.Akita.W22

#audit_axioms ProtogaLattice.Akita.W22.towerError
