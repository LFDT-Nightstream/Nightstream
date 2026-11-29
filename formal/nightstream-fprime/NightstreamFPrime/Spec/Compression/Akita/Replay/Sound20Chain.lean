import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Positions
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundChain

/-! The keys of one chain of `key20.aks`: the keys that one sponge query settles on a closed run
(Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47 and Appendix E.1, (F1);
`docs/akita-work/w22/design.md`, the section "Item 2"). Each theorem is the theorem of
`Replay/SoundChain.lean` for the instances `table20` and `pages20` of
`Replay/VerifierRun20.lean`.

- `stage20_base`, `stage20_dep`, `stage20_nested`: the base of a squeeze inside the events of a
  stage `k` of a proof has the events of a stage `j < k` of the same proof.
- `recordAddress20_trim`, `resolveAt_chain`: the addresses of two keys of one chain have the same
  key of each stage that the two have.
- `stageDigests20_subset`, `positions20_chain`: the keys of one chain have at most 2 different
  strings in their digest positions. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf)
open Replayer

section Stages

variable {L B C S : ℕ} {pub : Public} {proof proof' : ByteArray}
  {messages messages' : Array Message} {a : List Duplex.Event → ℕ → ByteArray}

/-- On a script of `layout20` with the work bits of the model and an ideal sponge with no event
before the channel: the base of a squeeze inside the events of the stage `k` of a proof has the
events of a stage `j < k` of the same proof. -/
theorem stage20_base (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {events : List Duplex.Event} {k : ℕ} (stage : Stage20 pub events k proof messages)
    {before : List Duplex.Event} {count : ℕ}
    (inner : (Duplex.Event.squeeze count :: before) <:+ events) {base : Sponge.Base L B C}
    {sub : Sponge.Sub S C} (found : split before count = some (base, sub)) :
    ∃ j, j < k ∧ Stage20 pub base.events j proof messages :=
  table20.stage_base erased bits ideal fresh stage inner found

/-- A key that the key of the stage `k` of a proof names has the events of a stage `j < k` of the
same proof. -/
theorem stage20_dep (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {big small : Sponge.Base L B C} {k : ℕ} (stage : Stage20 pub big.events k proof messages)
    (named : small ∈ deps20 S big) :
    ∃ j, j < k ∧ Stage20 pub small.events j proof messages :=
  table20.stage_dep erased bits ideal fresh stage named

/-- A key with a stage `j` of a proof, that the key of the stage `k` of a second proof names:
`j < k`, and the key has the events of the stage `j` of the second proof. -/
theorem stage20_nested (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (ideal : pub.sponge.ideal = some a) (fresh : pub.sponge.events = [])
    {big small : Sponge.Base L B C} {k j : ℕ} (stage : Stage20 pub big.events k proof messages)
    (named : small ∈ deps20 S big) (own : Stage20 pub small.events j proof' messages') :
    j < k ∧ small.events = eventsAt20 pub proof messages j ∧
      Stage20 pub small.events j proof messages :=
  table20.stage_nested erased bits ideal fresh stage named own

end Stages

section Addresses

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {L B C S D : ℕ} {pub : Public}

/-- `resolve20` gives a key only for the events of a stage of a proof. -/
theorem stage20_of_resolved {total : ℕ} {record : List (ByteArray × ByteArray)}
    {events : List Duplex.Event} {address : Address (Key20.Wire E) total}
    (resolved : resolve20 total pub record events = some address) :
    ∃ (k : ℕ) (proof : ByteArray) (messages : Array Message),
      Stage20 pub events k proof messages :=
  (pages20 E).stage_of_resolved resolved

/-- On a script of `layout20`, the keys of two stages `j ≤ k` of one proof with the last blocks
of one record have the same key of each stage `level` that the two have: the page `level` reads
the last block of `t` only for `379 ≤ level`, and the digest of this block is the same before
the work of each stage from 379; the same for the last block of `e` and 472. -/
theorem recordAddress20_trim (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    {j k : ℕ} (le : j ≤ k) (record : List (ByteArray × ByteArray)) (total : ℕ)
    (proof : ByteArray) (messages : Array Message) {level : ℕ}
    {u v : Address (Key20.Wire E) total}
    (trimmed : (recordAddress20 pub record total j proof messages).trim level = some u)
    (trimmed' : (recordAddress20 pub record total k proof messages).trim level = some v) :
    u = v :=
  (pages20 E).recordAddress_trim erased le record total proof messages trimmed trimmed'

/-- The addresses of a key and of a key that it names have the same key of each stage that the
two have. -/
theorem resolveAt_dep (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (fresh : pub.sponge.events = []) (total : ℕ)
    (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    {small big : Sponge.Base L B C} (named : small ∈ deps20 S big)
    {x y : Address (Key20.Wire E) total}
    (resolved : resolveAt total pub fs record small = some x)
    (resolved' : resolveAt total pub fs record big = some y) {level : ℕ}
    {u v : Address (Key20.Wire E) total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v :=
  (pages20 E).resolveAt_dep erased bits fresh total fs record named resolved resolved' trimmed
    trimmed'

/-- The addresses of the keys of one chain are coherent: for one table and one record, the
addresses of two keys of the chain `deps20 S point ++ [point]` have the same key of each stage
`level` that the two have (Akita Appendix E.1, (F1): one sponge query settles a chain of nested
stage inputs of one proof). -/
theorem resolveAt_chain (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (fresh : pub.sponge.events = []) (total : ℕ)
    (fs : Sponge.Base L B C → Sponge.Y S C) (record : List (Sponge.Str D × Bytes 32))
    (point : Sponge.Base L B C) {a b : Sponge.Base L B C}
    (first : a ∈ deps20 S point ++ [point]) (second : b ∈ deps20 S point ++ [point])
    {x y : Address (Key20.Wire E) total} (resolved : resolveAt total pub fs record a = some x)
    (resolved' : resolveAt total pub fs record b = some y) {level : ℕ}
    {u v : Address (Key20.Wire E) total} (trimmed : x.trim level = some u)
    (trimmed' : y.trim level = some v) : u = v :=
  (pages20 E).resolveAt_chain erased bits fresh total fs record point first second resolved
    resolved' trimmed trimmed'

end Addresses

section Positions

variable {L B C S D : ℕ} {pub : Public}

/-- On a script of `layout20`, the strings in the digest positions of the key of a stage `j` of
a proof are strings of the key of each later stage `k` of this proof. -/
theorem stageDigests20_subset (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    {j k : ℕ} (le : j ≤ k) (proof : ByteArray) (messages : Array Message) :
    stageDigests20 pub proof messages j ⊆ stageDigests20 pub proof messages k :=
  table20.stageDigests_subset erased le proof messages

/-- The digest positions of a key that a second key names have only strings of the second key,
or the second key has no string. -/
theorem positions20_dep (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (fresh : pub.sponge.events = [])
    (fs : Sponge.Base L B C → Sponge.Y S C) {small big : Sponge.Base L B C}
    (named : small ∈ deps20 S big) :
    positions20 (D := D) pub fs (.inl small) ⊆ positions20 (D := D) pub fs (.inl big) ∨
      positions20 (D := D) pub fs (.inl big) = [] :=
  table20.positions_dep erased bits fresh fs named

/-- The keys of one chain have at most 2 different strings in their digest positions, for each
table of the sponge (Akita Lemma 10.47, `V_o = 2` in (213), for the keys that one sponge query
settles). -/
theorem positions20_chain [DecidableEq (Bytes 32)]
    (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0)) (bits : Bits20 pub)
    (fresh : pub.sponge.events = []) (fs : Sponge.Base L B C → Sponge.Y S C)
    (point : Sponge.Base L B C) :
    ((deps20 S point ++ [point]).flatMap fun key =>
      positions20 (D := D) pub fs (.inl key)).toFinset.card ≤ 2 :=
  table20.positions_chain erased bits fresh fs point

end Positions

end NightstreamFPrime.Spec.Compression.Akita.Replay
