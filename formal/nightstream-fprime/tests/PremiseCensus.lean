import tests.PremiseAudit
import NightstreamFPrime

#premise_census "artifacts/nightstream-fprime-premises-v1.tsv" "NightstreamFPrime" "Claims"

open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle NightstreamFPrime.Export.BoundedDepth
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint NightstreamFPrime.Spec.Compression.Akita

example : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth (2 ^ 26) :=
  StepRelation.keyPublicFits

example (schedule : Schedule) (file : schedule.row = key20) :
    schedule.Admissible ↔ schedule.Rest :=
  schedule.admissible_key20_iff file

example (schedule : Schedule) (file : schedule.row = key30W27 ∨ schedule.row = key30W26) :
    schedule.Admissible ↔ schedule.Rest :=
  schedule.admissible_key30_iff file
