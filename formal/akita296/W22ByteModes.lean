import W22BytePacket

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic

noncomputable section

def controlled (x : Packet) (draws : DirectReplay.Draws) (setup : Array Fq)
    (sponge : Duplex) (digest : ByteArray → ByteArray) : Replay.Public :=
  { x.source.publication x.trace draws with setup, sponge, digest }

def Checks (d : Authorized.Setup) (a : Seed) (x : Packet) (draws : DirectReplay.Draws)
    (setup : Array Fq) (sponge : Duplex) (digest : ByteArray → ByteArray) : Prop :=
  let p := controlled x draws setup sponge digest
  DirectReplay.verify d a x.source.packet.output x.source.file draws x.source.rounds = true ∧
    p.shaped = true ∧ runProof p x.source.opening = .verdict .accept

theorem controlled_native (x : Packet) (draws : DirectReplay.Draws) :
    controlled x draws #[] Duplex.empty Keccak.sha3_256 =
      (x.source.publication x.trace draws).sealed := rfl

theorem controlled_rom (s : W22.Supply) (v : Result) :
    controlled v.reading.packet (PrefixLaw.decode v.reading.fields) (SetupRows.fromSupply s)
      (Timeline.sponge v.reading.opening) (replies v) = pub s v := by
  simp only [controlled, pub, base, Replay.Public.withDigest]

variable (d : Authorized.Setup) (a : Seed)

theorem accepted_iff (s : W22.Supply) (v : Result) :
    Accepted d a s v ↔ Checks d a v.reading.packet (PrefixLaw.decode v.reading.fields)
      (SetupRows.fromSupply s) (Timeline.sponge v.reading.opening) (replies v) := by
  rw [Checks, controlled_rom]
  rfl

theorem native_checks (x : Packet) (draws : DirectReplay.Draws) :
    Checks d a x draws #[] Duplex.empty Keccak.sha3_256 ↔
      DirectReplay.verify d a x.source.packet.output x.source.file draws x.source.rounds = true ∧
      x.source.openingOK x.trace draws = true := by
  rw [Checks, controlled_native, Decoded.opening_iff, verifyProof_accept_iff]
  rfl

theorem native_iff (raw : ByteArray) :
    (Transaction.verify d a raw.data.toList).isSome = true ↔
      ∃ x draws, parse d a raw = some x ∧ Decoded.draws x.trace = some draws ∧
        Checks d a x draws #[] Duplex.empty Keccak.sha3_256 := by
  rw [Option.isSome_iff_exists]
  constructor
  · rintro ⟨b, verified⟩
    obtain ⟨res, ran, verified⟩ := Option.bind_eq_some_iff.mp verified
    obtain ⟨_, pass, verified⟩ := Option.bind_eq_some_iff.mp verified
    obtain ⟨_, opened, _⟩ := Option.bind_eq_some_iff.mp verified
    obtain ⟨s, read, ran⟩ := Option.bind_eq_some_iff.mp ran
    obtain ⟨key, found, ran⟩ := Option.bind_eq_some_iff.mp ran
    obtain ⟨trace, replayed, ran⟩ := Option.bind_eq_some_iff.mp ran
    obtain ⟨draws, decoded, ran⟩ := Option.bind_eq_some_iff.mp ran
    cases Option.some.inj ran
    refine ⟨⟨s, trace⟩, draws, ?_, decoded, (native_checks d a _ _).mpr ?_⟩
    · exact Option.bind_eq_some_iff.mpr ⟨s, read, Option.bind_eq_some_iff.mpr ⟨key, found,
        Option.bind_eq_some_iff.mpr ⟨trace, replayed, rfl⟩⟩⟩
    · exact ⟨by simpa [guard] using pass, by simpa [guard] using opened⟩
  · rintro ⟨x, draws, parsed, decoded, checked⟩
    obtain ⟨s, read, parsed⟩ := Option.bind_eq_some_iff.mp parsed
    obtain ⟨key, found, parsed⟩ := Option.bind_eq_some_iff.mp parsed
    obtain ⟨trace, replayed, parsed⟩ := Option.bind_eq_some_iff.mp parsed
    cases Option.some.inj parsed
    obtain ⟨pass, opened⟩ := (native_checks d a _ _).mp checked
    let b : Transaction.ReplayResult := ⟨s, key, trace, draws⟩
    have ran : Transaction.run (Transaction.parameters d a) raw.data.toList = some b :=
      Option.bind_eq_some_iff.mpr ⟨s, read, Option.bind_eq_some_iff.mpr ⟨key, found,
        Option.bind_eq_some_iff.mpr ⟨trace, replayed, Option.bind_eq_some_iff.mpr ⟨draws, decoded, rfl⟩⟩⟩⟩
    refine ⟨b, Option.bind_eq_some_iff.mpr ⟨b, ran, ?_⟩⟩
    refine Option.bind_eq_some_iff.mpr ⟨(), ?_, Option.bind_eq_some_iff.mpr ⟨(), ?_, rfl⟩⟩
    · simpa [guard, b] using pass
    · simpa [guard, b] using opened

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.controlled_native
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.controlled_rom
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.accepted_iff
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.native_checks
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.native_iff
