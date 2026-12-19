import ProtogaLattice.Claims.Compression.Nightstream.JointCreate
import tests.Meta.AxiomAudit

/-! # DR-043 serialized create controls, release times and failure bound -/

namespace ProtogaLattice.Tests.AuthorizedBytes

open Akita Akita.Automatic Akita.Automatic.Authorized
open W22 W22.Native
open W22.BodyCodec (reader)
open Exec
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Claims.Nightstream (authorized_bytes_ten)

set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 800000
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

/-- DR-043. For an authorized create with registered matrices, two query caps and two
primitive bounds, accepted observations split into recovered executions and joint
failure of mass below 1/1024. The reader, both proof shapes and padding are fixed. -/
def V1AuthorizedBytesTen : Prop :=
  ∀ {Tape : Type} [Fintype Tape] [Nonempty Tape] (d : Authorized.Setup)
    (p : ∀ a, W22.Supply → Tape →
      Short.Experiment ((registry d).direct a) Short.Block ByteArray),
    (∀ a s z, (p a s z).Bound 1048576 1048576) →
    directAdvantage (registry d) reader (ROM.family d p (ROM.padding d)) (ROM.padding d) ≤ 1 / 4096 →
    chance (registry d) (Ledger.directCollision (registry d) reader
      (ROM.family d p (ROM.padding d)) (ROM.padding d)) ≤ 1 / 8192 →
    (∀ filter : Seed → W22.Supply → ROM.Result → Prop,
      ROM.probability d p filter =
        chance (registry d) (ROM.recovered d p (ROM.padding d) filter) +
          ROM.failure d p (ROM.padding d) filter) ∧
    ROM.probability d p (ROM.falseOutput d) ≤ ROM.failure d p (ROM.padding d) ROM.allResults ∧
    ROM.failure d p (ROM.padding d) ROM.allResults ≤ 1 / 2^200 + 1 / 2^35 + 1 / 4096 + 1 / 8192 ∧
    (1 : ℝ) / 2^200 + 1 / 2^35 + 1 / 4096 + 1 / 8192 < 1 / 1024 ∧
    Ledger.Work (registry d) reader (ROM.family d p (ROM.padding d)) (ROM.padding d) none

theorem v1AuthorizedBytesTen : V1AuthorizedBytesTen := by
  intro Tape _ _ d p budget msis collision
  have h := authorized_bytes_ten d p budget
    (by norm_num; exact msis) (by norm_num; exact collision)
  norm_num at h ⊢
  exact h

variable (d : Authorized.Setup) (a : Seed) (s : W22.Supply)

example (raw : ByteArray) :
    (Authorized.Transaction.verify d a raw.data.toList).isSome = true ↔
      ∃ x draws, ROM.parse d a raw = some x ∧ Decoded.draws x.trace = some draws ∧
        ROM.Checks d a x draws #[] Duplex.empty Keccak.sha3_256 :=
  ROM.native_iff d a raw

example (v : ROM.Result) :
    ROM.Accepted d a s v ↔ ROM.Checks d a v.reading.packet
      (PrefixLaw.decode v.reading.fields) (SetupRows.fromSupply s)
      (Timeline.sponge v.reading.opening) (ROM.replies v) :=
  ROM.accepted_iff d a s v

example (v : ROM.Result) :
    (ROM.pub s v).session = ⟨v.reading.packet.trace.session.toArray⟩ := rfl

example (raw : ByteArray) (missing : ROM.parse d a raw = none)
    (fs : Short.Oracle ((registry d).direct a)) (h : Short.Hash) :
    (Authorized.Transaction.verify d a raw.data.toList).isSome = false ∧
    (Short.verify (ROM.config d a s) raw).eval fs h = none := by
  refine ⟨by simp [← Bool.not_eq_true, ROM.native_iff, missing], ?_⟩
  rw [Short.verify, show (ROM.config d a s).parse raw = none from missing]
  rfl

example (x : ROM.Packet) (u : PrefixLaw.Y) (i : Timeline.Stage) (y : Coupling.Y) :
    let address := ROM.suffix d a s x u i y
    (address.tagT.isSome = true ↔ 342 ≤ i.val) ∧
    (address.tagE.isSome = true ↔ i.val = 435) := by
  have hi : Timeline.stage i ≤ 507 := by unfold Timeline.stage; omega
  simp only [ROM.suffix, Short.masked, Fresh24.Factored.Small.Ideal.Pages.rank _ hi]
  split_ifs <;> simp [Timeline.stage] at * <;> omega

end ProtogaLattice.Tests.AuthorizedBytes

#audit_axioms ProtogaLattice.Tests.AuthorizedBytes.v1AuthorizedBytesTen
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.receipt
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.native_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.accepted_iff
