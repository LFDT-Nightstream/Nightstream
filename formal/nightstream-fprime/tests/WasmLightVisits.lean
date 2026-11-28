import NightstreamFPrime.Export.BoundedDepth.FirstBadFold
import NightstreamFPrime.Lifecycle.Nebula.EndToEnd
import NightstreamFPrime.Spec.Nebula.SegmentGate

namespace WasmLightVisits

open NightstreamFPrime.Spec
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper (TerminalStatement)
open NightstreamFPrime.Lifecycle (AppState)
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd

private def liveLimit : Nebula.WasmSize → ℕ
  | .micro => 29
  | .small | .medium | .large => 23

private theorem stages (size : Nebula.WasmSize) :
    size.geometry.sMax * size.geometry.n = liveLimit size + 1 := by cases size <;> decide

private theorem live_bound (size : Nebula.WasmSize) (plan : Nebula.Plan) (geometry : plan.toGeometry = size.geometry)
    {width : ℕ} {statement : TerminalStatement AppState} {m : MemoryStatement width}
    (checked : VerifierChecks plan statement m) :
    statement.iteration - 1 ≤ liveLimit size := by
  have bound := checked.iteration_le
  change statement.iteration ≤ plan.toGeometry.sMax * plan.toGeometry.n at bound
  rw [geometry] at bound
  rw [stages] at bound
  omega


open NightstreamFPrime.Export.BoundedDepth NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint

private def kernelLimit : Nebula.WasmSize → Nat
  | .micro => 40192
  | .small | .medium | .large => 38656

example (size : Nebula.WasmSize) (plan : Nebula.Plan) (geometry : plan.toGeometry = size.geometry)
    {lw w : Nat} {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
    {relation : ProductionKey.LogicalRelation lw fits} {ajtai : PaperAlgebra.AjtaiKey (logicalWidth := lw) (publicFits := fits)}
    {keys : Fin 2 → CircuitKey lw fits} {step : AppState → AppWitness → AppState}
    {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables} (exports : TerminalBridge.Exports relation ajtai keys step cubeFits)
    {input : MemoryStatement w × IvcSecurity.Output lw fits} {s : Nat → NebulaSecurity.Sample w lw fits}
    (path : PublicReverseHistory.Path input s) (checked : VerifierChecks plan input.2.1 input.1)
    {j : Nat} (active : j < input.2.1.iteration - 1) {a b : IvcWalk.WalkAttempt lw fits}
    (hit : PublicReverseHistory.target ajtai keys exports (s j) = some a) (matched : b.bound ≤ a.bound) :
    (a.bound + 128) + (b.bound + 128) ≤ kernelLimit size := by
  have limit := live_bound size plan geometry checked
  have priced := FirstBadFold.matched_kernel_bound ajtai keys exports input path hit (active.trans_le limit) matched
  have cap : 2 * (16384 + liveLimit size * 128) = kernelLimit size := by cases size <;> decide
  exact priced.trans_eq cap

open NightstreamFPrime.Lifecycle (cubeVariables)

-- PublicFoldOracle.public_stage_loss_floor and PublicFoldOracle.joint_reachable_le.
example (size : Nebula.WasmSize) :
    let m := liveLimit size
    let den := cubeVariables.factorial * (fieldModulus ^ 2) ^ cubeVariables
    m * 2^93 * (2^128+cubeVariables)^cubeVariables < den ∧
    m * 2^121 * (2^127+cubeVariables)^cubeVariables < den ∧
    den < m * 2^94 * (2^128)^cubeVariables ∧
    den < m * 2^122 * (2^127)^cubeVariables := by
  cases size <;> decide +kernel

end WasmLightVisits
