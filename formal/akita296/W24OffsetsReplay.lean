import W24Offsets
import W24EventCountReplay

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24Link.Timeline

open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work.Law (Stage stage)

variable (pub : Public) (proof : ByteArray) (messages : Array Message)
  (empty : pub.sponge.events = []) {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

include empty layout scripted replayed

theorem stateOffset (i : Stage) (d : ℕ) (hd : Valid i d) :
    (Work.state pub proof messages (Work.index (stage i) + d)).sponge.ideal = pub.sponge.ideal ∧
    count (Work.state pub proof messages (Work.index (stage i) + d)).sponge.events = offset i + d := by
  obtain ⟨kept, eq⟩ := stateCount pub proof messages empty replayed (workPositive layout scripted)
    (Work.index (stage i) + d)
  exact ⟨kept, eq.trans (squeezeOffset layout scripted i d hd)⟩

theorem stateTotal :
    count (Work.state pub proof messages pub.ops.size).sponge.events = 987 := by
  have eq := (stateCount pub proof messages empty replayed (workPositive layout scripted) pub.ops.size).2
  rw [eq, List.take_of_length_le (by simp)]
  exact squeezeCount layout scripted

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.stateOffset
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Timeline.stateTotal

end ProtogaLattice.Akita.Fresh24.W24Link.Timeline
