import K30JointRegistration
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Joint.RegisteredProgram

open Exec.IVC.Lane.JointHistory

noncomputable def ofBatch {e k : ℕ} (b : Batch e k) (fits : b.Fits) (c : Fin k)
    (rom : ∀ i : Fin (b.jobs c).geometry.romSize,
      (b.jobs c).values (Fin.castAdd (b.jobs c).geometry.ramSize i) =
        ((b.jobs c).memory.memory i.val).value) : RegisteredProgram b.frame.registry c where
  program := (b.jobs c).program
  claim := (b.jobs c).statement
  data := (b.registered fits c).toRegistrationData
  bounds := fits.bounds c
  presentation := (b.jobs c).presentation
  compiled := rfl
  width := rfl
  transition := rfl
  rom := rom

end ProtogaLattice.Akita.K30.Joint.RegisteredProgram

#audit_axioms ProtogaLattice.Akita.K30.Joint.RegisteredProgram.ofBatch
