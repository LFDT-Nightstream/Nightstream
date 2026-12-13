import Fresh24Replay
import NightstreamFPrime.Spec.Compression.Akita.Replay.PlanBits
import NightstreamFPrime.Spec.Compression.Akita.Extract.Offload
import NightstreamFPrime.Spec.Compression.Akita.Extract.TraceNorm
import NightstreamFPrime.Spec.Compression.Akita.Extract.TraceLink

/-! Compare the native W24 grinding planner with the work charged by each extraction tier.
The tier formulae are `Extract.offBatch`, `liftBatch`, `liftFold`, `committedTrace`,
`committedTraceSq`, `Tier.tensored` and `Terminal.foldBits` in SuperNeo #296 (`68b0b0d`). -/

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Extract

private def traceWork (L : Key20.Level) (euclidean : Bool) : List ℕ :=
  let losses := if euclidean then foldLossesSq else foldLosses
  foldWorkBits L.shape.blocks (setBits euclidean L.shape.innerDegree) ::
    (losses (2 * L.shape.innerDegree - 1) L.vars L.batch L.shape.certifiedBase (L.opening.compressed L.fold) ++
      tensorLosses L.tail).map workBits

def tierWork : List (List ℕ) :=
  [foldWorkBits (Fintype.card root.Block) root.familyBits ::
    (foldLosses (2 * root.innerMax - 1) 24 4 8 root.compressed ++ setupLosses 20).map workBits,
   [Root.rootBits 2],
   foldWorkBits (Fintype.card offload.Block) offload.familyBits ::
    (foldLosses (2 * offload.innerMax - 1) 22 5 16 offload.compressed).map workBits,
   foldWorkBits packing.shape.blocks (setBits false packing.opening.carrierDegree) ::
    (foldLosses (2 * packing.shape.innerDegree - 1) packing.vars packing.batch packing.shape.certifiedBase
      (packing.opening.compressed packing.fold) ++ tensorLosses packing.tail).map workBits,
   traceWork trace₃ true, traceWork trace₄ false, traceWork trace₅ true,
   [foldWorkBits terminal.blocks (setBits true terminal.innerDegree)]]

private theorem matched : planBits (layout24 0 0) = tierWork.flatten := by decide +kernel

theorem grindingMatchesTierWork {zMax rice : ℕ} {plan : Array Run} {ops : Array Op}
    (scripted : script (layout24 zMax rice) plan = .ok ops) : ops.toList.flatMap Op.bits = tierWork.flatten :=
  (script_bits scripted).trans matched

theorem workCounts : tierWork.map List.length = [74, 1, 73, 87, 85, 78, 94, 1] := by decide +kernel

#audit_axioms ProtogaLattice.Akita.Fresh24.grindingMatchesTierWork
#audit_axioms ProtogaLattice.Akita.Fresh24.workCounts

end ProtogaLattice.Akita.Fresh24
