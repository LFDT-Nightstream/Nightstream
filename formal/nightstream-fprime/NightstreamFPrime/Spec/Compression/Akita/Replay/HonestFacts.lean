import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Bytes

/-! Small facts of the replay for the bytes of an honest prover (Akita revision `d50f700`;
`Replayer.step` of `Replay/Transcript.lean`, `Keccak.hash` of `Replay/Keccak.lean`, FIPS 202
Section 6.1).

- `step_foldNonce_ok`: the step of a response nonce has no stop on a canonical nonce in the range
  of the operation (`32 ≤ width` or below `2^width`). It is the converse of `Encode.step_nonceOk`
  with this range. `step_foldNonce_stop`: for `width < 32` it stops on each nonce at or above
  `2^width`, so a canonical nonce below `2^32` (`Encode.DataFit`) is not sufficient.
- `step_absorb_ok`: the step of an absorb has no stop.
- `Keccak.size_hash`, `Keccak.size_sha3_256`: the sponge gives `count` bytes, and SHA3-256 gives
  32 bytes for each input, by the structure of the output loop. `digests_sha3`: the digest
  condition of `Fit30` for the default digest `Keccak.sha3_256` of a public input, and
  `fit30_sha3`: `Fit30` with the zero nonces for this digest. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open Replayer

section Steps

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The step of a response nonce has no stop on a message at the counter with a canonical nonce
in the range of the operation. -/
theorem step_foldNonce_ok (i level width : ℕ) (s : Replayer) {m : Message}
    (found : messages[s.next]? = some m) {v : ℕ} (data : m.data = .nonce v true)
    (small : 32 ≤ width ∨ v < 2 ^ width) :
    (((step pub proof messages i (.foldNonce level width)).run).run s).1 = .ok () := by
  simp only [step, run_bind, run_message, found, data]
  split <;> rename_i passes
  · rfl
  · exact absurd (by simp [small]) passes

/-- For `width < 32`, the step of a response nonce stops with `noWork` on a message at the counter
with a nonce at or above `2^width`. -/
theorem step_foldNonce_stop (i level width : ℕ) (s : Replayer) {m : Message}
    (found : messages[s.next]? = some m) {v : ℕ} {canonical : Bool}
    (data : m.data = .nonce v canonical) (narrow : width < 32) (large : 2 ^ width ≤ v) :
    ∃ site, (((step pub proof messages i (.foldNonce level width)).run).run s).1 =
      .error (.noWork i site) := by
  simp only [step, run_bind, run_message, found, data]
  split <;> rename_i passes
  · rcases passes.2 with wide | below <;> omega
  · exact ⟨_, rfl⟩

/-- The step of an absorb has no stop. -/
theorem step_absorb_ok (i : ℕ) (key : Key) (v : Value) (s : Replayer) :
    (((step pub proof messages i (.absorb key v)).run).run s).1 = .ok () := by
  have never : Throws (fun _ => False) (step pub proof messages i (.absorb key v)) := by
    simp only [step]
    replay_throws_step
  rcases found : (((step pub proof messages i (.absorb key v)).run).run s).1 with stop | u
  · exact (never s stop found).elim
  · rfl

end Steps

namespace Keccak

/-- A loop whose body yields and adds one byte to the output adds one byte for each index. -/
theorem size_forIn (G : ℕ → Array UInt64 × ByteArray → Id (ForInStep (Array UInt64 × ByteArray)))
    (grows : ∀ i s, ∃ s', G i s = .yield s' ∧ s'.snd.size = s.snd.size + 1) :
    ∀ (l : List ℕ) (s : Array UInt64 × ByteArray),
      (Id.run (forIn l s G)).snd.size = s.snd.size + l.length
  | [], _ => rfl
  | i :: l, s => by
      obtain ⟨s', yields, grown⟩ := grows i s
      rw [List.forIn_cons, yields]
      show (Id.run (forIn l s' G)).snd.size = _
      rw [size_forIn G grows l s', grown, List.length_cons]
      omega

/-- The sponge gives `count` bytes. -/
theorem size_hash (rate : ℕ) (domain : UInt8) (input : ByteArray) (count : ℕ) :
    (hash rate domain input count).size = count := by
  unfold hash
  simp only [Id.run, Std.Legacy.Range.forIn_eq_forIn_range']
  refine (size_forIn _ (fun i s => ?_) _ _).trans ?_
  · split
    · exact ⟨_, rfl, ByteArray.size_push⟩
    · exact ⟨_, rfl, ByteArray.size_push⟩
  · have zero : (ByteArray.emptyWithCapacity count).size = 0 := rfl
    simp only [Std.Legacy.Range.size, List.length_range', zero]
    omega

/-- SHA3-256 gives 32 bytes for each input. -/
theorem size_sha3_256 (input : ByteArray) : (sha3_256 input).size = 32 :=
  size_hash 136 0x06 input 32

end Keccak

/-- The digest condition of `Fit30` for the default digest `Keccak.sha3_256` of a public input. -/
theorem digests_sha3 {pub : Public} (default : pub.digest = Keccak.sha3_256) (bytes : ByteArray) :
    (pub.digest bytes).size = 32 := by
  rw [default]
  exact Keccak.size_sha3_256 bytes

/-- `Fit30` with the zero nonces for the default digest, when the payload of `z` of the stage of
the `.bounded` operation fits it (`fit30_zero`). -/
theorem fit30_sha3 {E : Type} [Field E] [Algebra Zq E] {r : Key30.Row} {pub : Public}
    (wires : ℕ → Key30.Wire r E) (default : pub.digest = Keccak.sha3_256)
    (payload : ∀ c key most, pub.ops[c]? = some (.bounded key most) →
      (Golomb.encode pub.layout.terminal.params
        (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size ≤ most ∧
      (Golomb.encode pub.layout.terminal.params
        (zOf30 r (wires (stageAt pub.ops.toList c)).data)).size < 2 ^ 32) :
    Fit30 r pub wires (fun _ => 0) (fun _ => 0) :=
  fit30_zero wires (digests_sha3 default) payload

end NightstreamFPrime.Spec.Compression.Akita.Replay
