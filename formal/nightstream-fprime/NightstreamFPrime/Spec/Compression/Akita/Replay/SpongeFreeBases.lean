import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeFree

/-! Each squeeze inside the key of a stage of `key20.aks` is a squeeze of an earlier stage (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Appendix E.1: the stage input
`T^J(k)` reads the table at the keys of earlier stages). Each theorem is the theorem of
`Replay/SoundFree.lean` for the instance `table20` of `Replay/VerifierRun20.lean`.

- `quiet20_of`, `start20_of`: on a script of `layout20`, no operation after the draws of a stage
  and before the next work, and no operation before the first work, is a work or a draw.
- `eventsAt20_zero_parts`, `eventsAt20_succ_parts`, `squeeze_stage20`: the events before a
  squeeze inside `eventsAt20 … k` are squeezes and `eventsAt20 … j` of a stage `j < k`.
- `agreeOn_stages`, `agreeOn_tables`: two answer functions (two tables) with the same answers at
  the squeezes (at the bases) of the stages `j < k` agree on `eventsAt20 … k`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (split answerOf)
open Replayer

section Skeleton

variable {pub : Public}

/-- On a script of `layout20`, the draws of the stage `k` end before the work of the stage
`k + 1`, and no operation after them and before this work is a work or a draw. -/
theorem quiet20_of (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) {k : ℕ}
    (inside : k + 1 < 473) :
    stageIndex20 pub k + 1 + drawCount20 k ≤ stageIndex20 pub (k + 1) ∧
      ∀ x ∈ (pub.ops.zipIdx.toList.take (stageIndex20 pub (k + 1))).drop
        (stageIndex20 pub k + 1 + drawCount20 k), isWork x.1 = false ∧ isDraw x.1 = false :=
  table20.quiet_of erased inside

/-- On a script of `layout20`, no operation before the first work is a work or a draw. -/
theorem start20_of (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) :
    ∀ x ∈ pub.ops.zipIdx.toList.take (stageIndex20 pub 0),
      isWork x.1 = false ∧ isDraw x.1 = false :=
  table20.start_of erased

end Skeleton

section Events

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a : List Duplex.Event → ℕ → ByteArray}

variable (proof messages) in
/-- On a script of `layout20`, the events before the squeeze of the first work are absorbs and
the events of the sponge of the public input. -/
theorem eventsAt20_zero_parts (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) :
    ∃ new : List ByteArray, eventsAt20 pub proof messages 0 =
      new.map Duplex.Event.absorb ++ pub.sponge.events :=
  table20.eventsAt_zero_parts proof messages erased

/-- On a script of `layout20` with the work bits of the model and an ideal sponge, the events
before the squeeze of the work of the stage `k + 1` of a run with no stop before this work are
absorbs, the squeezes of the draws and of the work of the stage `k`, and the events before the
squeeze of the work of the stage `k`. -/
theorem eventsAt20_succ_parts (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k + 1 < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub (k + 1)))
      (channelStart pub)).1 = .ok ()) :
    ∃ (new : List ByteArray) (counts : List ℕ), eventsAt20 pub proof messages (k + 1) =
      new.map Duplex.Event.absorb ++
        (counts.map Duplex.Event.squeeze ++ eventsAt20 pub proof messages k) :=
  table20.eventsAt_succ_parts erased bits ideal inside ran

/-- On a script of `layout20` with the work bits of the model and an ideal sponge with no event
before the channel: the events before a squeeze inside the events before the squeeze of the
work of the stage `k` are squeezes and the events before the squeeze of the work of a stage
`j < k`. -/
theorem squeeze_stage20 (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = []) :
    ∀ (k : ℕ), k < 473 →
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
        (channelStart pub)).1 = .ok () →
      ∀ {before : List Duplex.Event} {count : ℕ},
        (Duplex.Event.squeeze count :: before) <:+ eventsAt20 pub proof messages k →
        ∃ j, j < k ∧ ∃ counts : List ℕ,
          before = counts.map Duplex.Event.squeeze ++ eventsAt20 pub proof messages j :=
  table20.squeeze_stage erased bits ideal fresh

/-- Two answer functions with the same answers at the squeezes of the stages `j < k` agree on
the events before the squeeze of the work of the stage `k`. -/
theorem agreeOn_stages (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {k : ℕ} (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    {a' : List Duplex.Event → ℕ → ByteArray}
    (same : ∀ j, j < k → ∀ (counts : List ℕ) (count : ℕ),
      a (counts.map Duplex.Event.squeeze ++ eventsAt20 pub proof messages j) count =
        a' (counts.map Duplex.Event.squeeze ++ eventsAt20 pub proof messages j) count) :
    AgreeOn (eventsAt20 pub proof messages k) a a' :=
  table20.agreeOn_stages erased bits ideal fresh inside ran same

/-- Two tables of the sponge with the same answers at the base of each stage `j < k` give answer
functions that agree on the events before the squeeze of the work of the stage `k`. -/
theorem agreeOn_tables {L B C S : ℕ} {fs fs' : Sponge.Base L B C → Sponge.Y S C}
    (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) (bits : Bits20 pub)
    (ideal : pub.sponge.ideal = some (answerOf fs)) (fresh : pub.sponge.events = []) {k : ℕ}
    (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    (same : ∀ j, j < k → ∀ base : Sponge.Base L B C,
      base.events = eventsAt20 pub proof messages j → fs base = fs' base) :
    AgreeOn (eventsAt20 pub proof messages k) (answerOf fs) (answerOf fs') :=
  table20.agreeOn_tables erased bits ideal fresh inside ran same

end Events

end NightstreamFPrime.Spec.Compression.Akita.Replay
