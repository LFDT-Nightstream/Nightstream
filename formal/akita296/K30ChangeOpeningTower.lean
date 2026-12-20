import K30ChangeOpening
import K30ChangeVisible

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open K30V29W29
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)

def indexed := V29W29.indexed (Readers.tower (total := maxStages) .v29w29 s 165 read data) 165
def tower := V29W29.pin (supply .v29w29 s) (indexed s read data)
theorem shared : (tower s read data).Shared := V29W29.shared (supply .v29w29 s) (indexed s read data)

theorem tower_eq : tower s read data =
    Readers.tower (total := maxStages) .v29w29 s 165 read data :=
  Readers.pinned (total := maxStages) .v29w29 s 165 read data

variable (d : Deployment) {Body : Type} (parse : Reader Body)

theorem start : (packet d parse s).track.root = 165 :=
  (decoder d parse).start s d.plan

theorem registered (p : Path E (Word d Body) maxStages) :
    ((packet d parse s).root s).accept p ↔
      (tower s (decoder d parse).read (decoder d parse).data).links
        (shared s (decoder d parse).read (decoder d parse).data) (decoder d parse).read 165 p := by
  have aux (n : ℕ) (room : n + stages .v29w29 ≤ maxStages) (eq : n = 165) :
      (K30.opening .v29w29 s n (packet d parse s).tower (packet d parse s).track.read room).accept p ↔
      (tower s (decoder d parse).read (decoder d parse).data).links
        (shared s (decoder d parse).read (decoder d parse).data) (decoder d parse).read 165 p := by
    subst n
    rfl
  exact aux _ (packet d parse s).room (start s d parse)

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.indexed
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tower
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.shared
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.tower_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.start
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.registered
