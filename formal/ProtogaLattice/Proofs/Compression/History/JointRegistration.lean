import ProtogaLattice.Proofs.Compression.History.JointKnowledge

/-!
# Registration of the DR-041 circuit at the compressed verifier

The verifier derives the circuit and witness decoder from the program and
the ROM shared by the trusted execution starts. Batch.Fits supplies geometry, packing, span
and compression layout bounds.
-/

namespace ProtogaLattice.Exec.IVC.Lane.JointHistory

open Circuit Protocols.IVC Protocols.Memory CompressedArgument CompressedVerifiedFile
  CompressedOneStepLoss Compression.Game Memory.Joint

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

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
  statement := b.jobs
  compiled _ := rfl

theorem project_rom (i : Fin k) (ω : (b.jobs i).Witness) :
    Matches (b.jobs i).rom (Ordered.read (b.jobs i).program (b.jobs i).rom ω).before :=
  Committed.matches_rom (Ordered.unpack (b.jobs i).program (b.jobs i).rom ω)

def counts (i : Fin k) := (b.jobs i).steps

structure Fits : Prop where
  bounds : ∀ i, Unified.GeometryBounds (b.jobs i).geometry
  packing : ∀ i, (b.jobs i).geometry.FitsWord Q
  layout : ∀ i, V1LaneFits b.h8 (b.jobs i).circuit (b.spans i)
  spans : ∀ i, (b.jobs i).circuit.FitsSpans (b.spans i)
  wf : Compression.Verifier.WellFormed (b.setup.argParams b.counts)
  small : ∀ i, 2 ^ ((b.setup.layout b.counts).witness i).vars < Q
  size : ∀ i, ((b.setup.layout b.counts).witness i).vars - 6 ≤ (b.setup.layout b.counts).keyBlockVars

theorem registered (h : b.Fits) : b.frame.Registered := by
  intro i
  exact ⟨h.layout i, h.spans i, h.bounds i, h.packing i, rfl, rfl, rfl, h.wf, h.small, h.size⟩

end Batch

end ProtogaLattice.Exec.IVC.Lane.JointHistory
