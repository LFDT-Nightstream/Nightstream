import W22LastBlocks
import W22AuthorizedReplay
import W22ShortVerifier
import W22OpeningChecks

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.ROM

open Exec Exec.IVC Exec.IVC.Lane
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W22 W22.Native
open Fresh24.W24Terminal (Last)
open Fresh24.Factored.Small.Ideal.Short (tag_array)
local notation "digestTag" => Fresh24.Factored.Small.Ideal.Short.tag
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
local notation "K" => BodyCodec.E
noncomputable section

structure Packet where
  source : Decoded
  trace : DirectFile.Replay

def parse (d : Authorized.Setup) (a : Seed) (raw : ByteArray) : Option Packet := do
  let s ← Transaction.read raw.data.toList
  let k ← CompressedTranscript.Key.read CompressedTranscript.key30Bytes
  let trace ← s.registered d a k
  return ⟨s, trace⟩

theorem parsed {d : Authorized.Setup} {a : Seed} {raw : ByteArray} {x : Packet}
    (ok : parse d a raw = some x) :
    Transaction.read raw.data.toList = some x.source ∧
    ∃ k : CompressedTranscript.Key, k.bytes = CompressedTranscript.key30Bytes ∧
      DirectFile.replay k (fun i => (((registry d).direct a).circuits.lane i).scheme.key)
        x.source.packet.state x.source.file = some x.trace := by
  obtain ⟨s, found, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨k, key, ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨t, ran, ok⟩ := Option.bind_eq_some_iff.mp ok
  cases Option.some.inj ok
  exact ⟨found, k, ((CompressedTranscript.Key.read_iff ..).mp key).symm,
    (s.registered_eq d a k).symm.trans ran⟩

abbrev Result := Short.Result Packet
abbrev Reading := Short.Reading Packet

def base (s : W22.Supply) (x : Packet) (u : PrefixLaw.Y) (y : Coupling.Y) : Replay.Public :=
  { x.source.publication x.trace (PrefixLaw.decode u) with
    setup := SetupRows.fromSupply s
    sponge := Timeline.sponge y }

def blocks (s : W22.Supply) (x : Packet) (u : PrefixLaw.Y) (y : Coupling.Y) :
    Short.Atom × Short.Stripe :=
  let b := Short.hidden (base s x u y) x.source.opening
  (b.e, fun i => b.t i)

def replies (v : Result) (bytes : ByteArray) : ByteArray :=
  Bytes.array (if bytes.size = 544 then v.e else v.t)

def pub (s : W22.Supply) (v : Result) :=
  (base s v.reading.packet v.reading.fields v.reading.opening).withDigest (replies v)

def prefixOK (d : Authorized.Setup) (a : Seed) (r : Reading) :=
  let x := r.packet.source
  DirectReplay.verify d a x.packet.output x.file (PrefixLaw.decode r.fields) x.rounds

def Accepted (d : Authorized.Setup) (a : Seed) (s : W22.Supply) (v : Result) : Prop :=
  prefixOK d a v.reading = true ∧ (pub s v).shaped = true ∧
    runProof (pub s v) v.reading.packet.source.opening = .verdict .accept

theorem group (s : W22.Supply) (v : Result) :
    (pub s v).groups = #[Fresh24.openingGroup
      (v.reading.packet.source.claim (PrefixLaw.decode v.reading.fields)).commitment
      (List.ofFn (PrefixLaw.decode v.reading.fields).main)
      v.reading.packet.source.file.witnessValue] := by
  have point (p : Fin 22 → K) : Array.ofFn (fun i => Decoded.extWord (p i)) =
      ((List.ofFn p).map Fresh24.openingWord).toArray := by
    apply Array.toList_inj.mp
    rw [Array.toList_ofFn, List.toList_toArray, List.map_ofFn]
    rfl
  change #[v.reading.packet.source.claim (PrefixLaw.decode v.reading.fields)] = _
  simp only [Decoded.claim, Fresh24.openingGroup, point]
  rfl

variable {d : Authorized.Setup} {a : Seed} {s : W22.Supply} {v : Result}

theorem evidence (ok : Accepted d a s v) :
    ∃ ms full z b, Checkpoints K (pub s v) v.reading.packet.source.opening ms full z ∧
      Stage.TerminalEvidence K (pub s v) (lastState (pub s v) v.reading.packet.source.opening ms)
        full z b := by
  obtain ⟨ms, full, z, cp⟩ := checkpointsOfRun K (pub s v) _ rfl ok.2.2
  obtain ⟨b, ev⟩ := Stage.terminalEvidence cp.toReplayChecks
  exact ⟨ms, full, z, b, cp, ev⟩

variable {ms : Array Message} {full : Array Fq} {z : Array ℤ} {b : Last}
    (ok : Accepted d a s v)
    (cp : Checkpoints K (pub s v) v.reading.packet.source.opening ms full z)
    (ev : Stage.TerminalEvidence K (pub s v)
      (lastState (pub s v) v.reading.packet.source.opening ms) full z b)

private theorem changeDigest (p : Replay.Public) (digest : ByteArray → ByteArray) (proof : ByteArray)
    (h : (p.withDigest digest).layout = Registered.layout)
    (sc : script (p.withDigest digest).layout (p.withDigest digest).plan =
      .ok (p.withDigest digest).ops) :
    Short.hidden (p.withDigest digest) proof = Short.hidden p proof :=
  Short.hidden_digest (pub := p) h sc digest proof

include ok cp ev in
theorem queried_blocks :
    blocks s v.reading.packet v.reading.fields v.reading.opening = (b.e, fun i : Fin W22.terminal.innerRank => b.t i) := by
  have h := Short.reconstructed ok.2.2 cp ev
  unfold pub at h
  rw [changeDigest _ _ _ cp.layout cp.scripted] at h
  unfold blocks
  rw [h]
  refine Prod.ext rfl (funext fun i => ?_)
  exact ite_eq_left i.isLt

include ev in
theorem digest_tags :
    let t := Replayer.terminalMessagesIn
      (lastState (pub s v) v.reading.packet.source.opening ms) 6
    digestTag t.eDigest = v.e ∧ digestTag t.tDigest = v.t := by
  dsimp only
  rw [← ev.digestE, ← ev.digestT]
  change digestTag (replies v (eInput b.e)) = v.e ∧ digestTag (replies v (tInput W22.terminal b.t)) = v.t
  simp [replies, (Stage.hidden_sizes b).1, (Stage.hidden_sizes b).2, tag_array]

end
end ProtogaLattice.Akita.Automatic.Authorized.ROM

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.parsed
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.group
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.evidence
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.queried_blocks
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.ROM.digest_tags
