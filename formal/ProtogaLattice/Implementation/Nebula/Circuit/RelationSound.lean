import ProtogaLattice.Implementation.Nebula.Circuit.StepInvoke
import ProtogaLattice.Implementation.Nebula.Circuit.MemoryRelation
import ProtogaLattice.Proofs.Nebula.Memory.Link

/-!
# The memory step relation refines the model

Decision record: `paper/decisions/DR-029-starstream-prover.md`, unit S3. SuperNeo proves this of
its circuit (`Lifecycle/Nebula/ProgramSoundness.lean` at `4630ccf`, through `RunLink.lean`); here it
is a fact of the step relation that the circuit proves (`MemoryApp.valid`, `MemoryApp.step`), and
the run-level link takes it in the form of `Protocols.Memory.Refines`.

* `MemoryApp.binding`: the state digest of the application words and the 42 carry words, which
  decode to a carry.
* `MemoryApp.read`: what a witness value list reads as, its decoded input words, its one
  invocation and its output words.
* `MemoryApp.refines`: on a plan whose geometry fits the field, the relation refines the
  application from the reachable carries. A valid witness opens its input state, and on a
  reachable input carry the model's `invoke` maps it to its output carry, the application steps
  on its ports, and the step function is the output state's digest.
-/

namespace ProtogaLattice.Exec.Memory.MemoryApp

open ProtogaLattice.Protocols.Memory
open Fin.CommRing

variable (p : Geometry) (app : PortApp p)

/-- The state digest of a memory application's state and carry words. -/
def binding : StateBinding (Fin 3 → F) Digest (Fin app.width → F) (Fin 42 → F) (List F) :=
  ⟨fun s c => stateWords (List.ofFn s) (List.ofFn c), decodeCarry⟩

/-- What a witness value list reads as: one invocation. -/
def read (witness : List F) : MemoryStep (Fin app.width → F) (Fin 42 → F) Digest :=
  let w := decode p app witness
  ⟨w.appIn, w.carryIn, [⟨w.proposals, w.records, w.appOut⟩], w.appOut, w.carryOut⟩

theorem ports_records {a : AppShape} (w : StepWitness p a) {σ : Type} (next : σ) :
    (⟨w.proposals, w.records, next⟩ : Invocation σ Digest).ports =
      List.ofFn fun j => (w.ops j).decode.port := by
  simp [Invocation.ports, StepWitness.records_ops, List.map_ofFn, Function.comp_def]

theorem step_eq (input witness : List F) :
    step p app input witness = (binding p app).digest (read p app witness).appOut
      (read p app witness).carryOut := rfl

/-- The step relation refines the memory application from the reachable carries, one invocation
a witness. -/
theorem refines (plan : Plan) (app : PortApp plan.toGeometry) (valid : plan.toGeometry.FieldValid) :
    Refines (context plan) app.model (binding plan.toGeometry app) 1
      (MemoryApp.valid plan.toGeometry app) (step plan.toGeometry app) (read plan.toGeometry app)
      (Reach plan.toGeometry) where
  start := reach_startCarry
  opens := fun _ _ holds => holds.1.stateIn.symm
  holds := by
    intro z ω holds reach
    obtain ⟨rows, appRows, -⟩ := holds
    have invoked := rows.invoke valid reach (decode plan.toGeometry app ω).appOut
    refine ⟨⟨step_eq plan.toGeometry app z ω, rfl, ?_, ?_⟩, invoked.2⟩
    · show continueRun _ _ [_] = _
      rw [continueRun_cons]
      exact (congrArg (fun o => Option.bind o fun c' => continueRun (context plan).setup c' [])
        invoked.1).trans rfl
    · show app.model.Step _ (Invocation.ports ⟨_, _, _⟩) _ ∧ _ = _
      refine ⟨?_, rfl⟩
      rw [ports_records]
      exact app.sound valid _ (fun j => StepWitness.PolyRows.wellFormed _ rows.toPolyRows j) appRows
end ProtogaLattice.Exec.Memory.MemoryApp
