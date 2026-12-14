import K30ChangeOpeningLevel

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V29W29
open Key20 (open64 open64_fits)
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)

def tier₀ :=
  let o := tower s read data
  offBatch o.β o.key o.openKey o.claim rootVars (And.left root_sized) 8 quotientDigits₀
    (And.left (And.right root_sized)) rootBatch
    (And.left (And.right (And.right root_sized))) o.block (rootDecode E) read mass
    166 setupVars o.flat (Tower.scan (shared s read data))

def tier₁ :=
  let o := tower s read data
  Tier.pinned (liftBatch o.β₁ o.key₁ o.openKey₁ o.claim₁ vars₁ (And.left level₁_sized)
    8 quotientDigits (And.left (And.right level₁_sized)) batch₁
    (And.left (And.right (And.right level₁_sized))) o.block₁ (decode₁ E) read mass₁
    252) (Batch.Pinned 0 o.registry o.flat)
    (fun ω _ => Batch.pinBreak o.key₁ o.openKey₁ _ 0 o.reference ω)

def tier₂ :=
  let o := tower s read data
  Tier.tensored (liftFold o.β₂ o.key₂ o.openKey₂ o.claim₂ (Key20.Level.vars level₂)
    (And.left level₂_sized) quotientDigits
    (And.left (And.right level₂_sized)) (Key20.Level.batch level₂)
    (And.left (And.right (And.right level₂_sized))) o.block₂ (Replay.CodeSlot.open open64 open64_fits : Replay.CodeSlot E → Option (Rq level₂.opening.carrierDegree)) read 51
    308) level₂.tail

def tier₃ :=
  let o := tower s read data
  Tier.tensored (committedTraceSq (fold := level₃.fold) o.key₃ o.openKey₃ o.claim₃ level₃.vars
    (And.left level₃_sized) level₃.batch (And.left (And.right level₃_sized)) o.block₃ (Replay.CodeSlot.kept128 : Replay.CodeSlot E → Option (Rq level₃.shape.innerDegree)) read
    31 norm₃.operator norm₃.limit 380) level₃.tail

def tier₄ :=
  let o := tower s read data
  Tier.tensored (committedTraceSq (fold := level₄.fold) o.key₄ o.openKey₄ o.claim₄ level₄.vars
    (And.left level₄_sized) level₄.batch (And.left (And.right level₄_sized)) o.block₄ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₄.shape.innerDegree)) read
    53 norm₄.operator norm₄.limit 465) level₄.tail

def tier₅ :=
  let o := tower s read data
  Tier.tensored (committedTraceSq (fold := level₅.fold) o.key₅ o.openKey₅ o.claim₅ level₅.vars
    (And.left level₅_sized) level₅.batch (And.left (And.right level₅_sized)) o.block₅ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₅.shape.innerDegree)) read
    53 norm₅.operator norm₅.limit 546) level₅.tail

def tier₆ :=
  let o := tower s read data
  Tier.tensored (committedTraceSq (fold := level₆.fold) o.key₆ o.openKey₆ o.claim₆ level₆.vars
    (And.left level₆_sized) level₆.batch (And.left (And.right level₆_sized)) o.block₆ (Replay.CodeSlot.kept64 : Replay.CodeSlot E → Option (Rq level₆.shape.innerDegree)) read
    53 norm₆.operator norm₆.limit 640) level₆.tail

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₀
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₁
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₂
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₃
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₄
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₅
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tier₆
