import K30Experiment
import K30Readers

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open Exec.Compress Exec.Compress.Lane
open Exec.IVC.AdaptiveFoldGame (V1Lane)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30Schedule (Registered)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
noncomputable section

structure Decoder {e k : ℕ} (X : Fin k → V1Lane e) (r : Registered) (Wire : Type) where
  names : Wire → Runs (ℓ₀ := 6) X
  read : Reader Wire
  data : Wire → Readers.Message r E

namespace Decoder

variable {e k : ℕ} {X : Fin k → V1Lane e} {r : Registered}
  {Wire : Type} (d : Decoder X r Wire) (s : Supply) (m : Manifest X r)

def format : Format X r Wire where
  names := d.names
  payload g w := (d.data w).commit g
  read := d.read
  tower := Readers.tower r s (27*k+1 + (r.wVars+25+2)) d.read d.data

theorem start :
    ((d.format s).track m).root = 27*k+1 + (r.wVars+25+2) := by
  rw [Track.root_eq]
  change 27*k+1 + ((m.setup.argParams m.steps).witnessVars +
    ((m.setup.argParams m.steps).laneVars + (m.setup.argParams m.steps).keyBlockVars) + 2) = _
  rw [m.witness, m.rounds]

theorem pinned :
    Readers.registered r s ((d.format s).track m).root (d.format s).tower =
      (d.format s).tower := by
  rw [d.start s m]
  exact Readers.pinned _ _ _ _ _

theorem submitted (w : Wire) :
    let root := ((d.format s).packet m).root s
    root.commit w = (d.data w).commit ∧
      root.value w = (fun g => ((d.data w).row g).value) ∧
      root.place w = fun g => ((d.data w).row g).coords := by
  let start := ((d.format s).track m).root
  have room : start + stages r ≤ maxStages := ((d.format s).packet m).room
  have eq : (d.format s).tower = Readers.tower r s start d.read d.data := by
    rw [show start = _ from d.start s m]
    rfl
  change let root := opening r s start (d.format s).tower d.read room
         root.commit w = _ ∧ root.value w = _ ∧ root.place w = _
  rw [eq]
  exact Readers.submitted r s _ _ _ room w

end Decoder
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Decoder.start
#audit_axioms ProtogaLattice.Akita.K30.Decoder.pinned
#audit_axioms ProtogaLattice.Akita.K30.Decoder.submitted
