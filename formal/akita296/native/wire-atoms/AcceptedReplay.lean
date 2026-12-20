import ReadStream
import Fresh24NativeDrawRun

namespace W24.NativeWire.Pinned
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24
open Replayer

/-- Forward simulation for the registered reader and draw interpreter on a sealed W24 statement.
    The other reads, schedule, sponge transitions and verifier checks use the replay semantics. -/
theorem accepted_replay {pub : Public} {z rice : Nat}
    (shaped : pub.shaped = true) (layout : pub.layout = layout24 z rice)
    (generated : script (layout24 z rice) pub.plan = .ok pub.ops)
    {proof : ByteArray} {flags : Nat → GroupReader} {ms : Array Message}
    (read : readStream pub.ops proof flags = some (ms, 0))
    (ran : (NativeDrawRun.nativeRun pub.sealed proof ms pub.ops.zipIdx.toList
      (channelStart pub.sealed)).1 = .ok ()) :
    decode pub.ops proof = .ok (ms, 0) ∧
    Framing.squeezeAddresses (NativeDrawRun.nativeRun pub.sealed proof ms pub.ops.zipIdx.toList
      (channelStart pub.sealed)).2.sponge.events =
      Framing.squeezeAddresses (runFrom pub.sealed proof ms pub.ops.zipIdx.toList
        (channelStart pub.sealed)).2.sponge.events ∧
    verifyProof pub proof = .verdict .accept := by
  have decoded := readStream_decode generated read
  refine ⟨decoded, NativeDrawRun.squeeze_addresses_eq (pub := pub.sealed) generated proof ms _ ran, ?_⟩
  apply (verifyProof_accept_iff pub proof).mpr
  refine ⟨shaped, ?_⟩
  have scripted : script pub.sealed.layout pub.sealed.plan = .ok pub.ops := layout ▸ generated
  rw [verifyProof_script pub.sealed proof scripted, verifyBytes_verdict _ _ _ _ decoded]
  have verdictEq := NativeDrawRun.verdict_eq (pub := pub.sealed) generated proof ms (fun _ => .accept) ran
  change (NativeDrawRun.nativeRun pub.sealed proof ms pub.sealed.ops.zipIdx.toList
    (channelStart pub.sealed)).1 = .ok () at ran
  rw [ran] at verdictEq
  exact congrArg Outcome.verdict verdictEq.symm

#audit_axioms W24.NativeWire.Pinned.accepted_replay
end W24.NativeWire.Pinned
