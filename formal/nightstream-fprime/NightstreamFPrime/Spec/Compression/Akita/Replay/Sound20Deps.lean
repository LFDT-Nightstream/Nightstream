import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeFreeBases
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundDeps

/-! The `key20.aks` instance of the recording prover of Akita (ePrint 2026/1983, revision of
2026-11-23, Lemma 10.47 and Appendix E.1, (F1)): the stage map and the address of a sponge key
(`docs/akita-work/w21/design.md`, sections 7 and 8). Each theorem is the theorem of
`Replay/SoundDeps.lean` for the instances `table20`, `pages20` and `model20` of
`Replay/VerifierRun20.lean`.

- `stageOf_base`: a base with the events `eventsAt20 … k` of a run with an ideal sponge has the
  stage `k`.
- `phiAt … base` is the stage map `phi20 … (stageOf base)`, with the fibres `card_phiAt`.
- `resolveAt total pub fs record base` is `resolveWith20` with the answers of the table `fs`.
  `resolveAt_local` is `Simulate.DepsLocal`, and `resolveAt_back` gives the hypothesis
  `resolves` of `Simulate.simulateDeps_law` with `backAt`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf)
open Replayer

section Count

variable {pub : Public} {proof : ByteArray} {messages : Array Message}
  {a : List Duplex.Event → ℕ → ByteArray}

/-- `eventsAt20_succ_parts` with one squeeze or more: the squeeze of the work of the stage `k`
is in the events before the squeeze of the work of the stage `k + 1`. -/
theorem eventsAt20_succ_squeezes (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) {k : ℕ} (inside : k + 1 < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub (k + 1)))
      (channelStart pub)).1 = .ok ()) :
    ∃ (new : List ByteArray) (counts : List ℕ), counts ≠ [] ∧
      eventsAt20 pub proof messages (k + 1) = new.map Duplex.Event.absorb ++
        (counts.map Duplex.Event.squeeze ++ eventsAt20 pub proof messages k) :=
  table20.eventsAt_succ_squeezes erased bits ideal inside ran

/-- On a script of `layout20` with the work bits of the model and an ideal sponge with no event
before the channel: the events before the squeeze of the work of the stage `k` of a run with no
stop before this work have `k` squeezes directly after an absorb. -/
theorem stageCount_eventsAt20 (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = []) :
    ∀ (k : ℕ), k < 473 →
      (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
        (channelStart pub)).1 = .ok () →
      stageCount (eventsAt20 pub proof messages k) = k :=
  table20.stageCount_eventsAt erased bits ideal fresh

variable {L B C : ℕ}

/-- A base with the events before the squeeze of the work of the stage `k` has the stage `k`. -/
theorem stageOf_base (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {k : ℕ} (inside : k < 473)
    (ran : (runFrom pub proof messages (pub.ops.zipIdx.toList.take (stageIndex20 pub k))
      (channelStart pub)).1 = .ok ())
    {base : Sponge.Base L B C} (events : base.events = eventsAt20 pub proof messages k) :
    stageOf base = k :=
  table20.stageOf_base erased bits ideal fresh inside ran events

end Count

section Maps

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

/-- The map `φ` of the recording prover at the key `base`: the stage map of the stage of the
key. -/
noncomputable def phiAt (base : Sponge.Base L B C) : Reply × Sponge.Y S C → Sponge.Y S C :=
  phi20 block block₁ block₂ block₃ block₄ block₅ blockL (stageOf base)

/-- Each fibre of `phiAt` has `|Reply|` elements. -/
theorem card_phiAt (base : Sponge.Base L B C) (value : Sponge.Y S C) :
    Nat.card {x : Reply × Sponge.Y S C //
        phiAt block block₁ block₂ block₃ block₄ block₅ blockL base x = value} =
      Fintype.card Reply :=
  model20.card_phiAt ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ base value

end Maps

section Resolve

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {L B C S D : ℕ} {pub : Public}

/-- `resolve` of the recording prover for `key20.aks`: the address of the key `base` with the
answers of the table `fs` of the sponge and the last blocks of the record. -/
noncomputable def resolveAt (total : ℕ) (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (record : List (Sponge.Str D × Bytes 32)) (base : Sponge.Base L B C) :
    Option (Address (Key20.Wire E) total) :=
  resolveWith20 total pub (answerOf fs) (recordOf record) base.events

/-- `resolveAt` reads the table of the sponge only at the keys of `deps20`. -/
theorem resolveAt_local (bits : Bits20 pub) (total : ℕ) :
    Simulate.DepsLocal (resolveAt (E := E) (S := S) (D := D) total pub)
      (deps20 (L := L) (B := B) (C := C) S) :=
  (pages20 E).resolveAt_local bits total

open Classical in
/-- The key of an address for the table `fs`: the base with the events `back20`, and the empty
base when no base has these events. -/
noncomputable def backAt {total : ℕ} (pub : Public) (fs : Sponge.Base L B C → Sponge.Y S C)
    (address : Address (Key20.Wire E) total) : Sponge.Base L B C :=
  if found : ∃ base : Sponge.Base L B C,
      base.events = back20 (pub.reideal (some (answerOf fs))) address then
    Classical.choose found
  else Sponge.Base.empty

/-- On a script of `layout20`, for each table and each record: an address that `resolveAt` gives
for a key is the address of this key only. -/
theorem resolveAt_back (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    {total : ℕ} (long : 472 ≤ total) (fs : Sponge.Base L B C → Sponge.Y S C)
    (record : List (Sponge.Str D × Bytes 32)) (point : Sponge.Base L B C)
    (address : Address (Key20.Wire E) total)
    (resolved : resolveAt total pub fs record point = some address) :
    backAt pub fs address = point :=
  (pages20 E).resolveAt_back erased long fs record point address resolved

end Resolve

end NightstreamFPrime.Spec.Compression.Akita.Replay
