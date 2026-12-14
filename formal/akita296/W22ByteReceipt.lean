import W22ByteAcceptance
import W22SubmittedRecovery

/-! # W22 recovered histories and the endpoints of the submitted transaction bytes -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Ledger W22
open W22.BodyCodec (reader)
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Authorized.Setup) {Tape : Type} (p : Producers d Tape)
    (pad : Padding (registry d) BodyCodec.width) (test : Test)
    (a : Seed) (s : W22.Supply) (t : ∀ a, Submitted.Coins d Tape Short.Block a)
    (b : Bank (registry d) a BodyCodec.width)

local notation "reg" => registry d

def recoveredTrace : Ledger.Histories reg :=
  let q := arm reg (family d p pad) pad a b none s t
  directTrace reg a (W22.Public.histories ((reg).direct a) ((reg).shape a) reader s q (b none))

theorem receipt
    (got : Submitted.recovered d (run d p) (project d) (present d pad) (observed d test) pad a s t b) :
    let fs := Submitted.simulated d (run d p) (project d) a s (t a).1 (t a).2.1
      (oracle reg a b none) (t a).2.2
    let w := recoveredTrace d p pad a s t b
    ∃ v, (run d p a s (t a).1).eval fs (t a).2.1 = some v ∧
      ((p a s (t a).1).eval fs (t a).2.1).data.toList = Transaction.encode v.reading.packet.source.packet.encode ∧
      Accepted d a s v ∧ test a s v ∧
      Realizes reg schedule (directOutput reg a (DirectReplay.output d a v.reading.packet.source.packet.output)) w ∧
      (∀ c, (w c).length = 1) ∧
      Ledger.endpoints reg (directOutput reg a (DirectReplay.output d a v.reading.packet.source.packet.output)) =
        Authorized.endpoints v.reading.packet.source.packet.output ∧
      Fresh24.Transaction.check tx (Authorized.endpoints v.reading.packet.source.packet.output) = true := by
  intro fs w
  obtain ⟨v, found, accepted, passed⟩ := got.1.2
  have bytes := (ROM.original d p a s (t a).1 fs (t a).2.1 (v := v) found).1
  have eval : Submitted.evaluation d (run d p) (project d) a s t b = some v := found
  have runs := got.2.1.2
  rw [got.2.2, eval] at runs
  have bound : Ledger.endpoints reg
      (directOutput reg a (DirectReplay.output d a v.reading.packet.source.packet.output)) =
      Authorized.endpoints v.reading.packet.source.packet.output :=
    (direct_endpoints reg a _).trans (original_outputs d _)
  refine ⟨v, found, bytes, accepted, passed, runs, ?_, bound, ?_⟩
  · intro c
    exact (transfer_length ((reg).programs a c) _).trans (got.2.1.1.2.1 c).2.2.1
  · rw [← bound]
    exact (Fresh24.Transaction.check_iff ..).mpr runs.2.2

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.receipt
