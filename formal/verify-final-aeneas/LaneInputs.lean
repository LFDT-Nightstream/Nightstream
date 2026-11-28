import NightstreamFPrime.Export.BoundedDepth.ReferencePlan

open NightstreamFPrime.Circuit NightstreamFPrime.Export.Package NightstreamFPrime.Export.Generic

namespace Nightstream.LaneInputs

def Match (forms : List SparseCombination) (lanes : List Expr) : Prop :=
  List.Forall₂ (fun form lane => Pieces.linear? lane = some form) forms lanes

end Nightstream.LaneInputs
