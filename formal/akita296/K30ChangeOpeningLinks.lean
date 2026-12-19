import K30ChangeOpeningTrace

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

variable {W : Type} (s : Supply) (read : Reader W) (data : W → Msg)
    {x : ℕ → Page} {m : Msg} {answers : Replies} {p : Path E W maxStages}

theorem links (a : PresentedAt read data p x m answers) (ok : Controlled s x m answers)
    (terminal : (tower s read data).terminal.Passed p) :
    (tower s read data).links (shared s read data) read 165 p :=
  ⟨batch₀ s read data a ok, carry₀ s read data a ok, batch₁ s read data a ok,
    carry₁ s read data a ok, carry₂ s read data a ok, carry₃ s read data a ok,
    carry₄ s read data a ok, carry₅ s read data a ok, carry₆ s read data a ok, terminal⟩

theorem checked (d : Deployment) {Body : Type} (parse : Reader Body)
    {point : Path E (Word d Body) maxStages}
    (a : PresentedAt (decoder d parse).read (decoder d parse).data point x m answers)
    (ok : Controlled s x m answers)
    (terminal : (tower s (decoder d parse).read (decoder d parse).data).terminal.Passed point) :
    ((packet d parse s).root s).accept point :=
  (registered s d parse point).mpr (links s _ _ a ok terminal)

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.links
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.checked
