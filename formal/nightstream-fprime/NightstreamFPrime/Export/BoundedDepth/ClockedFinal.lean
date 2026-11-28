import NightstreamFPrime.Export.BoundedDepth.PublicReverseFinal
import NightstreamFPrime.Export.BoundedDepth.PublicReverseProgram

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.ClockedFinal

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Compression.Game NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.Nebula
open NightstreamFPrime.Lifecycle.BoundedDepth NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.RandomOracle.Test (Answer)
open FinalVerifier StepRelation TerminalBridge NebulaSecurity
open PublicReverseFinal (probability)

noncomputable def withCoins {R Coin : Type} (original : PMF R) (coins : R → PMF Coin) : PMF (R × Coin) :=
  original.bind fun r => (coins r).map (r, ·)

variable {lw tries : Nat}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (setup : Setup .light lw fits) {p : Plan} (app : PortApp p.toGeometry)
  {relation : ProductionKey.LogicalRelation lw fits} {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2 ^ cubeVariables}
  (exports : Exports relation setup.ajtai setup.circuitKeys step cubeFits)

theorem falseMemory_le (widths : Fin 2 → Nat) (premises : Premises setup widths)
    (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (programEq : exports.program = MemoryApp.program p.toGeometry app)
    (prover : Strategy (Option (Option (Outcome lw fits)))) (queries : Nat)
    {Coin : Type} (coins : Option (Option (Outcome lw fits)) → PMF Coin)
    (seed : Coin → PublicReverseProgram.Seed app.width lw fits)
    (tables : Coin → LightReverseClock.Draw lw fits tries → Answer) (eta : Coin → EtaOracle.Oracle) :
    let μ := withCoins (law prover (restore setup.game queries [])) coins
    let base := fun k => (seed k).run (Joint.answers (fun pt => tables k (none, pt)) (eta k))
    let walk := fun (t : _ × Coin) d =>
      (PublicReverseProgram.program setup.ajtai setup.circuitKeys exports (seed t.2) d (fun _ => none)).run
        (Joint.answers (tables t.2) (eta t.2))
    probability μ (fun t => NebulaFinal.FalseMemory setup app exports t.1 (walk t (p.sMax * p.n))) ≤
      queries * finalError + probability μ (fun t => (base t.2).2 ≠ FinalHistory.outputOf setup t.1) +
      PublicReverseFinal.firstCharge setup app exports μ Prod.fst walk := by
  intro μ base walk
  have bound := PublicReverseFinal.falseMemory_first_le_of_mismatch setup app exports widths premises valid
    keysShaped programEq prover queries μ Prod.fst (map_fst_bind _ coins) (fun t => base t.2) walk
    (fun t _ => PublicReverseProgram.path setup.ajtai setup.circuitKeys exports (seed t.2)
      (tables t.2) (eta t.2) (fun _ => none))
  unfold PublicReverseFinal.firstCharge
  dsimp only at bound ⊢
  linarith

end NightstreamFPrime.Export.BoundedDepth.ClockedFinal
