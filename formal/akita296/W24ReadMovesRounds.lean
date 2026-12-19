import W24ReadMoves

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (state)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {key : Replay.Key} {k n c : ℕ} {full : Array Fq} {z : Array ℤ}
  [Fintype E] [DecidableEq E]
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

local notation "s" => state pub proof messages
local notation "readAt" => readValue E pub proof messages

structure ReadRounds (E : Type) [Field E] [Algebra Zq E] [Degree2 E]
    (pub : Public) (proof : ByteArray) (messages : Array Message)
    (k n : ℕ) (rs : List (List Ext × Ext)) : Prop where
  size : rs.length = n
  values : Scalars E pub proof messages k (rs.map Prod.snd)

def pointKey (a : Replay.Key) : Replay.Key := ⟨a.level, a.site ++ ".point", none⟩

include layout scripted cp

theorem Single.scalar (h : Single k c key 1) :
    readAt k E = some (firstIn (s c) key).into := by
  obtain ⟨decoded, len⟩ := h.record layout scripted cp.replayed
  rw [readValue, decoded, Option.bind_some, value, h.1.1]
  have pos : 0 < (recordedIn (s c) key).size := by omega
  simp [firstIn, getElem!_pos, pos]

theorem Single.vector (h : Single k c key n) (big : n ≠ 1) :
    readAt k (Fin n → E) =
      some (listFn n ((recordedIn (s c) key).toList.map Ext.into)) := by
  obtain ⟨decoded, len⟩ := h.record layout scripted cp.replayed
  rw [readValue, decoded, Option.bind_some, value, h.1.1]
  simp [big, FieldCoupling.vector]

theorem Sequence.rounds (seq : Sequence k (pointKey key) c n)
    {d : ℕ} (at_ : roundsAt (pub.ops.zipIdx.toList.take c) key n d = true) :
    ReadRounds E pub proof messages k n (roundsIn (s c) key) := by
  obtain ⟨e, shape⟩ := roundsAt_sound at_
  obtain ⟨len, _, eq⟩ := rounds_facts pub proof messages (channelStart pub)
    (channelStart_fresh pub) rfl _ key n d e shape
    (aligned_take messages _ c 0 (decode_aligned cp.decoded))
    (before_of_replay pub proof messages cp.replayed c)
  change (roundsIn (s c) key).length = n at len
  change (roundsIn (s c) key).map Prod.snd = (recordedIn (s c) (pointKey key)).toList at eq
  obtain ⟨xs, size, sub, values⟩ := seq.values layout scripted cp.replayed E
  rw [← eq] at sub
  exact ⟨len, sub.eq_of_length (by rw [List.length_map, len, size]) ▸ values⟩


#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Single.scalar
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Single.vector
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.Sequence.rounds

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
