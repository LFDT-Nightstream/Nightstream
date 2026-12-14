import W22Dispatch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Compiled

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.JointHistory
open Exec.IVC.DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable {e : ℕ} (run : Fin 3 → RunSpec e)

def initial (c : Fin 3) : JointHistory.Instance where
  geometry := (run c).geometry
  program := (run c).program
  steps := 1
  initial := (run c).initial
  memory := (run c).memory
  final := (run c).initial
  values i := ((run c).memory.memory i.val).value
  initialBound := (run c).bounded
  finalBound i := (run c).bounded _ i.isLt
  presentation := (run c).presentation

variable (a : Seed)

theorem layout_span (counts : Fin 3 → ℕ) :
    ((K30.Layout.setup (run 0).room (List.ofFn a) (fun c => (run c).block)
      (fun c => (run c).spans)).layout counts).spanVars =
      CompressedTranscript.tableSpan (List.ofFn counts) := rfl

def batch : Batch e 3 where
  h8 := (run 0).room
  seed := List.ofFn a
  jobs := initial run
  spans c := (run c).spans
  setup := K30.Layout.setup (run 0).room (List.ofFn a) (fun c => (run c).block) (fun c => (run c).spans)
  four := rfl
  span := layout_span run a (fun c => (initial run c).steps)
  two := rfl
  key := ⟨⟨0, [], rfl⟩, ⟨0, [], rfl⟩⟩
  verifyOpening _ _ _ _ _ := false

theorem fits : (batch run a).Fits where
  bounds c := (run c).bounds
  packing c := (run c).packing
  layout c := (run c).fits
  wf := K30.Layout.well_formed (run 0).room (List.ofFn a) (fun c => (run c).block)
    (fun c => (run c).spans) (fun _ => 1)
  small _ := by change 2^25 < Params.v1Modulus; decide
  size _ := by change 25 - 6 ≤ (19 : ℕ); decide

def circuits : RegisteredLanes 3 :=
  ⟨fun _ => e, fun c => (run c).app.lane (List.ofFn a)⟩

theorem batch_circuits :
    DirectFresh.Joint.lanes (batch run a) (fits run a) = circuits run a := rfl

theorem single (c : Fin 3) : (batch run a).counts c = 1 := rfl

end
end ProtogaLattice.Akita.Automatic.Compiled

#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.initial
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.layout_span
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.batch
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.fits
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.circuits
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.batch_circuits
#audit_axioms ProtogaLattice.Akita.Automatic.Compiled.single
