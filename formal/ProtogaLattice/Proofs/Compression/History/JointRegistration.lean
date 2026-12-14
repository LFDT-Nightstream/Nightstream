import ProtogaLattice.Proofs.Compression.History.JointKnowledge
import ProtogaLattice.Proofs.Compression.History.JointRun

/-!
# Registration of the DR-038 circuit at the compressed verifier

Each registered presentation decodes its own rows against the program and
the ROM in the initial memory.
-/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  CompressedOneStepLoss Compression.Game Memory.Joint

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

structure Instance where
  geometry : Geometry
  program : Memory.Joint.Program
  steps : ℕ
  initial : Fin program.width → Fin Q
  memory : Machine
  final : Fin program.width → Fin Q
  values : Unified.Image geometry
  initialBound : Unified.Bounded geometry memory
  finalBound : ∀ i, values i < 2^32
  presentation : Presentation geometry program (initialRom geometry memory initialBound) :=
    Presentation.reference _ _ _

namespace Instance

variable (j : Instance)

def statement : Unified.Statement j.program.width :=
  ⟨j.geometry, j.program.inputWidth, j.program.step j.geometry, j.steps,
    j.initial, j.memory, j.initialBound, j.final, j.values, j.finalBound⟩

def publicInputs : CompressedPrefix.Statement :=
  ⟨j.steps, j.statement.start, j.statement.finish⟩

def rom : Rom j.geometry := initialRom j.geometry j.memory j.initialBound

def circuit := j.presentation.block

end Instance

structure Batch (e k : ℕ) where
  h8 : 4 + 4 < 2 ^ e
  seed : List UInt8
  jobs : Fin k → Instance
  spans : Fin k → List Span
  setup : CompressSetup (v1Runs h8 seed (fun i => (jobs i).circuit) spans)
  four : setup.lookups = 4
  span : (setup.layout (fun i => (jobs i).steps)).spanVars =
    CompressedTranscript.tableSpan (List.ofFn fun i => (jobs i).steps)
  two : (setup.vf (fun i => (jobs i).steps)).columnVars = 2
  key : CompressedTranscript.Key
  verifyOpening : VerifyOpening

namespace Batch

variable {e k : ℕ} (b : Batch e k)

def registry : Registry e k :=
  ⟨b.h8, b.seed, fun i => (b.jobs i).circuit, b.spans, fun i => (b.jobs i).publicInputs,
    b.setup, b.four, b.span, b.two, b.key, b.verifyOpening⟩

def frame : Frame e k where
  registry := b.registry
  width i := (b.jobs i).program.width
  statement i := (b.jobs i).statement
  project i := (b.jobs i).presentation.read

theorem project_rom (i : Fin k) (ω) (r : Fin (b.jobs i).geometry.romSize) :
    ((b.frame.project i ω).before.memory r.val).value = ((b.jobs i).memory.memory r.val).value :=
  (b.jobs i).presentation.block_matches ω r

def counts (i : Fin k) := (b.jobs i).steps

structure Fits : Prop where
  bounds : ∀ i, Unified.GeometryBounds (b.jobs i).geometry
  packing : ∀ i, (b.jobs i).geometry.FitsWord Q
  layout : ∀ i, V1LaneFits b.h8 (b.jobs i).circuit (b.spans i)
  wf : Compression.Verifier.WellFormed (b.setup.argParams b.counts)
  small : ∀ i, 2 ^ ((b.setup.layout b.counts).witness i).vars < Q
  size : ∀ i, ((b.setup.layout b.counts).witness i).vars - 6 ≤ (b.setup.layout b.counts).keyBlockVars

theorem registered (h : b.Fits) : b.frame.Registered := by
  intro i
  exact ⟨⟨h.layout i, h.packing i, rfl, rfl, rfl, h.wf, h.small, h.size⟩,
    (b.jobs i).presentation.refines b.h8 b.seed (b.spans i) (h.bounds i)⟩

end Batch

end ProtogaLattice.Exec.IVC.Lane.JointHistory
