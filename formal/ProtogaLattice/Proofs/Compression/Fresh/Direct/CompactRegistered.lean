import ProtogaLattice.Spec.Parameters.Memory
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactDirect
import ProtogaLattice.Proofs.Compression.Heterogeneous.FrameCreate
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactAssembly

/-!
# Compact and v1 witnesses for a registered lane

* `compactLane`, `compactRead`, `LaneFits`, `compactSound`: one lane spec's compact circuit, its
  layout, where that circuit fits, and `F'`'s soundness there.
* `compactStep`, `v1Step`: compact and v1 one-step evidence certify the same block step.
-/

namespace ProtogaLattice.Exec.IVC.CompactLane.Direct

open ProtogaLattice.Exec.IVC.HeterogeneousFresh ProtogaLattice.Exec.Memory
  ProtogaLattice.Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
open Fin.CommRing
local notation "Q" => fieldModulus

/-- One lane spec's circuit, assembled on the compact verifier. -/
noncomputable def compactLane (seed : List UInt8) (S : LaneSpec) :
    LaneIVC Q 2 64 64 17 6 19 S.cols 4 3 1 :=
  Circuit.CompactLane.assembled (Circuit.CompactLane.base S.colFits seed S.block S.spans) S.colFits

/-- `F'`'s layout on that circuit. -/
noncomputable def compactRead (seed : List UInt8) (S : LaneSpec) :
    Layout (compactLane seed S) :=
  Circuit.CompactLane.layout (Circuit.CompactLane.base S.colFits seed S.block S.spans) S.colFits

/-- The lane's block and spans fit the compact circuit's rows, columns and span elements. -/
def LaneFits (S : LaneSpec) : Prop := Circuit.CompactLane.Fits (ℓz := S.cols) S.block S.spans

theorem compactSound (seed : List UInt8) (S : LaneSpec) (fits : LaneFits S) :
    FPrimeSound (compactLane seed S) (compactRead seed S) :=
  Circuit.CompactLane.sound S.colFits seed S.block S.spans fits

/-- One-step evidence on the compact circuit is a step of the lane's block. -/
theorem compactStep (seed : List UInt8) (S : LaneSpec) (z0 zn : Fin 4 → Fin Q)
    (w : Fin (4 + S.block.k) → Fin Q) :
    evidenceValid (compactScheme (compactLane seed S)) z0 zn (.inl w)
      ↔ (S.block.valid z0 w ∧ S.block.step z0 w = zn) := Iff.rfl

/-- One-step evidence on `F'`'s own circuit is the same step of the same block. -/
theorem v1Step (seed : List UInt8) (S : LaneSpec) (z0 zn : Fin 4 → Fin Q)
    (w : Fin (4 + S.block.k) → Fin Q) :
    evidenceValid (Exec.IVC.v1LaneIVC S.colFits seed S.block S.spans).scheme z0 zn (.inl w)
      ↔ (S.block.valid z0 w ∧ S.block.step z0 w = zn) := Iff.rfl

end ProtogaLattice.Exec.IVC.CompactLane.Direct
