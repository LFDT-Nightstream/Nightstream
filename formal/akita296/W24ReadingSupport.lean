import W24NativeExperiment
import W24OriginalSmall
import W24OriginalMedium
import W24ByteSupport

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 850000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Factored.Small.Ideal
open Starstream.Work.Bytes (play probability probability_pos possible)
open Short (encoding)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

namespace Original

variable {l : Ledger} {Seed : Type} [Fintype Seed]
  (r : Registration l) (a : Producer l Seed) (s : W24.SetupVector)

theorem support (v : Short.Result r.protocol) :
    (0 < probability encoding a (verify r) (fun out => out = some v) s) ↔
      ∃ seed fs hash, (play encoding a (verify r) s seed).eval fs hash = some v := by
  constructor
  · intro h
    rw [result_law, possible] at h
    obtain ⟨x, found⟩ := h
    exact ⟨x.1.1.1.1, challenges r a s x, digest r a x, found⟩
  · rintro ⟨seed, fs, hash, h⟩
    exact probability_pos fs _ encoding a (verify r) s seed hash h

theorem supported_result (v : Short.Result r.protocol) (seed : Seed)
    (fs : Short.Oracle (Entry l)) (hash : ByteArray → Short.DigestValue)
    (ok : (play encoding a (verify r) s seed).eval fs hash = some v) :
    ∃ x, result r a s x = some v ∧
      checked l (submission r a s x) = some ⟨v.reading.packet.entry, v.reading.packet.raw⟩ := by
  have h := (support r a s v).mpr ⟨seed, fs, hash, ok⟩
  rw [result_law, possible] at h
  obtain ⟨x, found⟩ := h
  exact ⟨x, found, selected r a s x v found⟩

/-- For each accepting native computation the identical reading has positive
mass under the ideal tables. There is no quantitative lower bound here. -/
theorem native_support (seed : Seed)
    (ok : Native.Accepts r ((a.run s seed).eval (Native.fixedOracle r) fixedDigest)) :
    let cfg := Native.bindSession r
    ∃ v, (play encoding a (verify cfg) s seed).eval (Native.fixedOracle r) fixedDigest = some v ∧
      v.Accepted ∧ 0 < probability encoding a (verify cfg) (fun out => out = some v) s := by
  intro cfg
  obtain ⟨packet, selectedPacket, reads⟩ := (Native.accepts_iff_fixed r _).mp ok
  have accepted :
      ∃ v, (play encoding a (verify cfg) s seed).eval (Native.fixedOracle r) fixedDigest = some v ∧
        v.Accepted := by
    rw [← play_eq, Short.byte_accept_iff, (original cfg a s seed _ _).1]
    unfold Wire.packet
    rw [selectedPacket]
    exact reads
  obtain ⟨v, found, valid⟩ := accepted
  exact ⟨v, found, valid, (support cfg a s v).mpr ⟨_, _, _, found⟩⟩

end Original

namespace Medium.Original

variable {l : Ledger} {Seed : Type} [Fintype Seed]
  (r : Registration l) (a : Producer l Seed) (s : W24.SetupVector)

theorem support (v : Pieces.V2.Linked.Verifier.Result r.protocol) :
    (0 < probability encoding a (verify r) (fun out => out = some v) s) ↔
      ∃ seed fs hash, (play encoding a (verify r) s seed).eval fs hash = some v := by
  constructor
  · intro h
    rw [result_law, possible] at h
    obtain ⟨x, found⟩ := h
    exact ⟨x.1.1.1.1, challenges r a s x, digest r a x, found⟩
  · rintro ⟨seed, fs, hash, h⟩
    exact probability_pos fs _ encoding a (verify r) s seed hash h

theorem supported_result (v : Pieces.V2.Linked.Verifier.Result r.protocol) (seed : Seed)
    (fs : Pieces.V2.Linked.Verifier.Oracle (Entry l)) (hash : ByteArray → Short.DigestValue)
    (ok : (play encoding a (verify r) s seed).eval fs hash = some v) :
    ∃ x, result r a s x = some v ∧
      checked l (submission r a s x) = some ⟨v.reading.packet.entry, v.reading.packet.raw⟩ := by
  have h := (support r a s v).mpr ⟨seed, fs, hash, ok⟩
  rw [result_law, possible] at h
  obtain ⟨x, found⟩ := h
  exact ⟨x, found, selected r a s x v found⟩

/-- For each accepting native computation the identical reading has positive
mass under the ideal tables. There is no quantitative lower bound here. -/
theorem native_support (seed : Seed)
    (ok : Native.Accepts r ((a.run s seed).eval (Native.fixedOracle r) fixedDigest)) :
    let cfg := Native.bindSession r
    ∃ v, (play encoding a (verify cfg) s seed).eval (Native.fixedOracle r) fixedDigest = some v ∧
      v.Accepted ∧ 0 < probability encoding a (verify cfg) (fun out => out = some v) s := by
  intro cfg
  obtain ⟨packet, selectedPacket, reads⟩ := (Native.accepts_iff_fixed r _).mp ok
  have accepted :
      ∃ v, (play encoding a (verify cfg) s seed).eval (Native.fixedOracle r) fixedDigest = some v ∧
        v.Accepted := by
    rw [← play_eq, Pieces.V2.Linked.Verifier.byte_accept_iff, (original cfg a s seed _ _).1]
    unfold Wire.Medium.packet
    rw [selectedPacket]
    exact reads
  obtain ⟨v, found, valid⟩ := accepted
  exact ⟨v, found, valid, (support cfg a s v).mpr ⟨_, _, _, found⟩⟩

end Medium.Original
end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Original.support
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Original.supported_result
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Original.native_support
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.support
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.supported_result
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.native_support
