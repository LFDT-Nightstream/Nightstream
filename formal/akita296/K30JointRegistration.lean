import K30JointDeployment
import ProtogaLattice.Proofs.Compression.History.Joint

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.K30.Joint

open Exec Exec.IVC Exec.IVC.Lane JointHistory
open Protocols.Memory
open Fresh24.Transaction (Create)
attribute [local instance] Circuit.fact_nonSquare_v1

variable {e k : ℕ}

structure RegisteredProgram (K : CompressedOneStepLoss.Registry e k) (c : Fin k) where
  program : Memory.Joint.Program
  claim : Unified.Statement program.width
  registered : ∃ project, JointHistory.Registration K c claim project
  bounds : Unified.GeometryBounds claim.geometry
  compiled : K.blocks c = Memory.Joint.block claim.geometry program
    (initialRom claim.geometry claim.memory claim.initialBound)
  width : claim.aux = program.inputWidth
  transition : claim.app = program.step claim.geometry
  rom : ∀ i : Fin claim.geometry.romSize,
    claim.values (Fin.castAdd claim.geometry.ramSize i) = (claim.memory.memory i.val).value

namespace RegisteredProgram

variable {K : CompressedOneStepLoss.Registry e k} {c : Fin k} (x : RegisteredProgram K c)

noncomputable def run : RunSpec e where
  geometry := x.claim.geometry
  program := x.program
  initial := x.claim.initial
  memory := x.claim.memory
  bounded := x.claim.initialBound
  bounds := x.bounds
  packing := x.registered.choose_spec.packing
  spans := K.spans c
  room := K.h8
  fits := x.compiled ▸ x.registered.choose_spec.fits
  sized := x.compiled ▸ x.registered.choose_spec.spans

noncomputable def output : x.run.Output :=
  ⟨x.claim.final, fun i => ⟨x.claim.values (Fin.natAdd x.claim.geometry.romSize i),
    x.claim.finalBound _⟩⟩

theorem values : (fun i => (x.run.values x.output i).val) = x.claim.values := by
  funext i
  change Fin (x.run.geometry.romSize + x.run.geometry.ramSize) at i
  induction i using Fin.addCases with
  | left j =>
    unfold RunSpec.values
    rw [Fin.append_left]
    exact (x.rom j).symm
  | right j =>
    unfold RunSpec.values
    rw [Fin.append_right]
    rfl

theorem statement : x.run.statement (K.statements c).steps x.output = x.claim := by
  unfold RunSpec.statement
  rw [x.registered.choose_spec.steps]
  have eq := x.values
  have width := x.width
  have app := x.transition
  change Unified.Statement.mk x.claim.geometry x.program.inputWidth
    (x.program.step x.claim.geometry) x.claim.steps x.claim.initial x.claim.memory
    x.claim.initialBound x.claim.final _ _ = x.claim
  rw [← width, ← app]
  congr 1

theorem lane (seed : List UInt8) :
    x.run.app.lane seed = v1LaneIVC K.h8 seed (K.blocks c) (K.spans c) := by
  rw [x.compiled]
  rfl

end RegisteredProgram

namespace Deployment

variable (K : CompressedOneStepLoss.Registry e 3) (runs : ∀ c, RegisteredProgram K c) (tx : Create)
  (legal : ∀ c, 0 < (K.statements c).steps ∧ (K.statements c).steps ≤ 64)

noncomputable def ofRegistry : Deployment where
  seed := K.seed
  tx := tx
  cols := e
  run c := (runs c).run
  prior c := (K.statements c).steps - 1
  depth c := by have := legal c; omega

theorem ofRegistry_spec (c : Fin 3) :
    let d := ofRegistry K runs tx legal
    d.lane c = v1LaneIVC K.h8 K.seed (K.blocks c) (K.spans c) ∧
    (d.run c).statement (d.steps c) (runs c).output = (runs c).claim := by
  refine ⟨(runs c).lane K.seed, ?_⟩
  change (runs c).run.statement ((K.statements c).steps - 1 + 1) (runs c).output = _
  rw [Nat.sub_add_cancel (legal c).1]
  exact (runs c).statement

end Deployment
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.run
#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.output
#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.values
#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.statement
#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.lane
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.ofRegistry
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.ofRegistry_spec
