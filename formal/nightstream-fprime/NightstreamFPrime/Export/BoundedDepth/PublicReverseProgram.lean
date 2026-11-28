import NightstreamFPrime.Export.BoundedDepth.ReverseMemorySampler
import NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle.LightReverseProgram

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.PublicReverseProgram

open NightstreamFPrime.Spec NightstreamFPrime.Spec.RandomOracle
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.BoundedDepth.RandomOracle
open NightstreamFPrime.Lifecycle.Nebula.EtaOracle
open NightstreamFPrime.Lifecycle.Nebula.EndToEnd (MemoryStatement)
open NightstreamFPrime.Lifecycle.RandomOracle.Test (Answer)
open PublicReverseHistory StepRelation TerminalBridge

variable {w lw tries : Nat}
  {fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw}
  {relation : ProductionKey.LogicalRelation lw fits}
  (ajtai : PaperAlgebra.AjtaiKey (logicalWidth := lw) (publicFits := fits))
  (keys : Fin 2 → CircuitKey lw fits) {step : AppState → AppWitness → AppState}
  {cubeFits : RingCarrierLayout.carrierWidth lw ≤ 2^cubeVariables}
  (exports : Exports relation ajtai keys step cubeFits)

abbrev Seed (w lw : Nat)
    (fits : ringDegree * PaperAlgebra.publicRingColumns ≤ RingCarrierLayout.carrierWidth lw) :=
  Joint.Program (RomModel.Point lw fits) Answer Point (K × K) (MemoryStatement w × IvcSecurity.Output lw fits)

def route (source : LightReverseProgram.Source lw fits tries) :
    RomModel.Point lw fits ⊕ Point → LightReverseClock.Draw lw fits tries ⊕ Point :=
  Sum.map (fun p => (source p, p)) id

def seedProgram (seed : Seed w lw fits) (source : LightReverseProgram.Source lw fits tries) :
    ReverseMemorySampler.Program (LightReverseClock.Draw lw fits tries) Answer w lw fits :=
  (seed.interpret (fun p => .query (route source p) OracleComp.done)).map start

def readFold (t : LightReverseClock.TableId tries) (p : RomModel.Point lw fits) :
    Joint.Program (LightReverseClock.Draw lw fits tries) Answer Point (K × K) Answer :=
  .query (.inl (t,p)) fun a => .done (a.getLeft?.getD (fun _ => 0))

noncomputable def program (seed : Seed w lw fits) (d : ℕ) (s : LightReverseProgram.Source lw fits tries) :
    ReverseMemorySampler.Program (LightReverseClock.Draw lw fits tries) Answer w lw fits :=
  LightReverseProgram.guardedHistory ajtai (keys 0) readFold (seedProgram seed)
    (fun _ => target ajtai keys exports) (fun _ => record) d s

theorem program_bound (seed : Seed w lw fits) {q : ℕ} (bound : seed.QueryBound q)
    (d : ℕ) (s : LightReverseProgram.Source lw fits tries) :
    (program ajtai keys exports seed d s).QueryBound (LightReverseClock.nestedFreshCap d tries q) := by
  apply LightReverseProgram.guardedHistory_bound
  · exact fun _ _ => .query _ _ 0 fun _ => .done _ 0
  · intro source
    apply OracleComp.QueryBound.map
    simpa only [Nat.zero_add, Nat.mul_one] using bound.interpret (fun p => OracleComp.QueryBound.query
      (route source p) OracleComp.done 0 fun _ => .done _ 0)

theorem path (seed : Seed w lw fits) (tables : LightReverseClock.Draw lw fits tries → Answer)
    (eta : Oracle) (s : LightReverseProgram.Source lw fits tries) :
    Path (seed.run (Joint.answers (fun p => tables (s p,p)) eta))
      (fun d => (program ajtai keys exports seed d s).run (Joint.answers tables eta)) := by
  simp only [program, LightReverseProgram.guardedHistory_run]
  constructor
  · change ((seedProgram seed s).run _) = _
    rw [seedProgram, OracleComp.run_map, OracleComp.run_interpret]
    congr 2
    funext p
    cases p <;> rfl
  · intro d
    change Extends _ ((LightReverseProgram.stage _ _ _ _ _ _ _ _).run _)
    obtain ⟨answer, eq⟩ := LightReverseProgram.stage_advances ajtai (keys 0) readFold
      (LightReverseProgram.history ajtai (keys 0) readFold (seedProgram seed)
        (fun _ => target ajtai keys exports) (fun _ => record) d) (target ajtai keys exports) record d s (Joint.answers tables eta)
    exact ⟨answer.getD (0, 0), eq⟩

theorem same_history (seed : Seed w lw fits) (d : ℕ) (s : LightReverseProgram.Source lw fits tries)
    (tables : LightReverseClock.Draw lw fits tries → Answer) (eta : Oracle) :
    (Joint.leftProgram eta (program ajtai keys exports seed d s)).run tables =
      (Joint.rightProgram tables (program ajtai keys exports seed d s)).run eta := by simp

private theorem right_seed (seed : Seed w lw fits) (tables : LightReverseClock.Draw lw fits tries → Answer)
    (s : LightReverseProgram.Source lw fits tries) :
    Joint.rightProgram tables (seedProgram seed s) =
      (Joint.rightProgram (fun p => tables (s p,p)) seed).map start := by
  simp only [Joint.rightProgram, seedProgram, OracleComp.interpret_map, OracleComp.interpret_interpret]
  congr 2
  funext p
  cases p <;> rfl

theorem eta_bound (seed : Seed w lw fits) {q : ℕ}
    (bounded : ∀ f, (Joint.rightProgram f seed).QueryBound q)
    (d : ℕ) (tables : LightReverseClock.Draw lw fits tries → Answer)
    (source : LightReverseProgram.Source lw fits tries) :
    (Joint.rightProgram tables (program ajtai keys exports seed d source)).QueryBound ((tries+1)^d*q) := by
  rw [Joint.rightProgram, program, LightReverseProgram.guardedHistory_interpret]
  apply LightReverseProgram.guardedHistory_aux_bound
  · intro t p
    exact .done _ 0
  · intro s
    change (Joint.rightProgram tables (seedProgram seed s)).QueryBound q
    rw [right_seed]
    exact (bounded _).map _

theorem history_value (seed : Seed w lw fits) (tables : LightReverseClock.Draw lw fits tries → Answer)
    (eta : Oracle) (dummy : IvcWalk.WalkAttempt lw fits) (d : Nat) (s : LightReverseProgram.Source lw fits tries) :
    (program ajtai keys exports seed d s).run (Joint.answers tables eta) =
      LightReverseProgram.historyValue ajtai (keys 0) dummy
        (fun o => start (seed.run (Joint.answers (RomModel.answers o) eta))) (fun _ => target ajtai keys exports)
        (fun _ => record) (LightReverseClock.tapeAt fun t p => tables (t,p)) d
        (LightReverseClock.oracleAt (fun t p => tables (t,p)) s) := by
  rw [program, LightReverseProgram.guardedHistory_run]
  apply LightReverseProgram.history_run
  · intro t p
    rfl
  · intro source
    rw [seedProgram, OracleComp.run_map, OracleComp.run_interpret]
    congr 2
    funext p
    cases p with
    | inl p => cases p <;> rfl
    | inr _ => rfl

end NightstreamFPrime.Export.BoundedDepth.PublicReverseProgram
