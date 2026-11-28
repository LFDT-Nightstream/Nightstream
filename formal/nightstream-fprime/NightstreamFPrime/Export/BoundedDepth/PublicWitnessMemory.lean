import NightstreamFPrime.Export.BoundedDepth.PublicFoldOracle
import NightstreamFPrime.Export.BoundedDepth.NebulaFinal

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicWitnessMemory

open NightstreamFPrime.Spec NightstreamFPrime.Spec.Nebula
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.Nebula NightstreamFPrime.Lifecycle.Nebula.EndToEnd
open StepRelation TerminalBridge FinalVerifier PublicFoldOracle IvcWalk NebulaSecurity

variable {lw : Nat} {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  (setup : Setup .light lw fits) {p : Plan} (app : PortApp p.toGeometry)
  {relation : ProductionKey.LogicalRelation lw fits} {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2 ^ cubeVariables}
  (exports : Exports relation setup.ajtai setup.circuitKeys step cubeFits)

noncomputable def sample (o : Outcome lw fits) (claim : MemoryStatement app.width) (tape : List (FreshWitness lw fits)) :
    Sample app.width lw fits :=
  let start := initial (o.1, setup.proofOf o)
  (claim, start, witnessAnswers setup.ajtai setup.circuitKeys exports start tape)

theorem falseMemory_cover (valid : p.Valid) (keysShaped : ∀ k, (setup.circuitKeys k).digest.length = 4)
    (programEq : exports.program = MemoryApp.program p.toGeometry app)
    (o : Outcome lw fits) (claim : MemoryStatement app.width) (tape : List (FreshWitness lw fits))
    (accepted : Terminal.HoldsFor setup.ajtai setup.circuitKeys step (fun _ _ => 0) o.1 (setup.proofOf o))
    (depth : o.1.iteration ≤ tape.length + 1)
    (checked : WitnessChecksFrom setup.ajtai setup.circuitKeys exports (initial (o.1, setup.proofOf o)) tape) :
    let s := sample setup app exports o claim tape
    let x := experiment app setup.ajtai setup.circuitKeys exports
    NebulaFinal.FalseMemory setup app exports (some (some o)) s →
      (∃ j ≤ tape.length, j < o.1.iteration ∧ WalkCollision setup.ajtai setup.circuitKeys exports
        (HyperNova.ReverseStages.visitAfter (back setup.ajtai setup.circuitKeys exports) s.2.1 (s.2.2.take j))) ∨
      x.StateLinkCollision app s ∨ x.ChainCollision app s ∨ x.Unbalanced app s := by
  intro s x bad
  obtain ⟨out, eq, checks, misses⟩ := bad
  obtain rfl : o = out := Option.some.inj (Option.some.inj eq)
  rcases checked_light_trail setup.ajtai setup.circuitKeys exports keysShaped (fun _ _ => 0)
      (o.1, setup.proofOf o) accepted tape depth checked with leads | collision
  · have history : History (MemoryApp.program p.toGeometry app) (x.statement s) (x.states s) (x.witness s) := by
      rw [← programEq]
      exact history_of_leads _ _ _ leads
    rcases history_outcome valid s history checks with attests | fault
    · exact (misses ⟨history, attests⟩).elim
    · exact Or.inr fault
  · exact Or.inl collision

end NightstreamFPrime.Export.BoundedDepth.PublicWitnessMemory
