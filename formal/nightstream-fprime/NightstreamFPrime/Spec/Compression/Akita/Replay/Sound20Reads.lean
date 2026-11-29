import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Positions
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Wire
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageMapsReadings
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Chain
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundReads

/-! The recording prover of `key20.aks` on the experiment "adversary, then verifier" (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the paragraphs
"Simulation" and "Acceptance"; `docs/akita-work/w22/design.md`). Each theorem is the theorem of
`Replay/SoundReads.lean` for the instance `model20` of `Replay/VerifierRun20.lean`.

- `entry20_of_fresh`: for an accepted proof and a run with the queries of the verifier and no
  bad event, the table of the sponge at the base of each stage is the stage map of the answer of
  the table at the key of the stage.
- `seen20`: the table of the sponge that the algorithm sees in the recording prover on the closed
  run of the experiment. `accepted20`: the verifier accepts the bytes of the adversary with this
  table. `accepted20_iff`, `closedGame20_law`: this is the result of the simulation, and it has
  the probability of the experiment with a uniform sponge and a uniform digest function.
  `bad20`: a bad event of Lemma 10.47 on the closed run. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

attribute [local instance low] Classical.propDecidable

section Entry

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

/-- The table of the sponge at the base of a stage is the stage map of the answer of the model
at the key of the stage. For an accepted proof of `layout20` with the tables `fs` and `hash` and
last blocks `Last20`, a run with the queries of the verifier and no bad event for `positions20`,
and a table `fs` whose answer at each key with a query is the answer of the recording prover
with the address `resolveAt` of the digest queries before a query of the key: the answer of `fs`
at the base of the stage `k < 473` is `phi20 … k` of the answer of `table` at the key
`addressAt20 … k` of the pages of the proof. -/
theorem entry20_of_fresh {Output : Type} {pubV : Public} {zMax rice : ℕ}
    (layout : pubV.layout = layout20 zMax rice)
    {fs : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32} {proof : ByteArray}
    (accepted : verifyProof (pubV.withOracles fs hash) proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ}
    (decoded : decode (pubV.withOracles fs hash).sealed.ops proof = .ok (messages, rest))
    (fits : 4128 ≤ D) {tLast : ℕ → Rq Key20.terminal.innerDegree}
    {eLast : Rq Key20.terminal.innerDegree}
    (last : Last20 (E := E) (pubV.withOracles fs hash).sealed proof messages tLast eLast)
    {run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output}
    (unique : ¬ Digest.Run.Collided fs hash run)
    (fresh : ¬ Digest.Run.Guessed fs (positions20 (pubV.withSponge Duplex.empty).sealed fs)
      hash run)
    (queried : ∀ query ∈ (verifierRun pubV proof).trace fs hash, query ∈ run.trace fs hash)
    (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (entries : ∀ base, Sum.inl base ∈ run.trace fs hash →
      ∃ pre post, run.trace fs hash = pre ++ Sum.inl base :: post ∧
        fs base = Simulate.answer (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table
          aux base (resolveAt total (pubV.withSponge Duplex.empty).sealed fs
            (Simulate.recorded hash pre) base))
    {k : ℕ} (inside : k < 473) {base : Sponge.Base L B C}
    (events : base.events = eventsAt20 (pubV.withOracles fs hash).sealed proof messages k) :
    fs base = phi20 block block₁ block₂ block₃ block₄ block₅ blockL k
      (table (addressAt20 (pubV.withOracles fs hash).sealed proof messages tLast eLast total k),
        aux base) :=
  model20.entry_of_fresh ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ ⟨zMax, rice,
    layout⟩ accepted decoded fits last unique fresh queried table aux entries inside events

variable (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

/-- The table of the sponge that the algorithm sees in the recording prover of `key20.aks` on
the closed run of the experiment, from the empty cache and the empty record. -/
noncomputable def seen20 (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) : Sponge.Base L B C → Sponge.Y S C :=
  Simulate.oracleDeps (resolveAt total (pubV.withSponge Duplex.empty).sealed) (deps20 S)
    (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux hash
    ((game20 pubV adversary).closed (deps20 S)) []

/-- The verifier accepts the bytes of the adversary in the recording prover: `verifyProof` with
the table `seen20` of the sponge and the digest function `hash` accepts the bytes that the
adversary gives with these two oracles. -/
def accepted20 (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) : Prop :=
  verifyProof
    (pubV.withOracles (seen20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary
      table aux hash) hash)
    (adversary.eval (seen20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary
      table aux hash) hash) = .verdict .accept

local notation "seen" => seen20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary

/-- `accepted20` is the result of the verifier in the simulation of the closed run of the
experiment. -/
theorem accepted20_iff (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) :
    accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux hash ↔
      (Simulate.simulateDeps (resolveAt total (pubV.withSponge Duplex.empty).sealed) (deps20 S)
        (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux hash
        ((game20 pubV adversary).closed (deps20 S)) (fun _ => none) []).1.2 =
          .verdict .accept :=
  model20.accepted_iff ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ pubV adversary table
    aux hash

/-- The answer of `seen20` at each key with a query of the closed run is the answer of the
recording prover with the address `resolveAt` of the digest queries before a query of the
key. -/
theorem seen20_entry (bits : Bits20 (pubV.withSponge Duplex.empty).sealed)
    (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) (base : Sponge.Base L B C)
    (asked : Sum.inl base ∈
      ((game20 pubV adversary).closed (deps20 S)).trace (seen table aux hash) hash) :
    ∃ pre post,
      ((game20 pubV adversary).closed (deps20 S)).trace (seen table aux hash) hash =
          pre ++ Sum.inl base :: post ∧
        seen table aux hash base =
          Simulate.answer (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux base
            (resolveAt total (pubV.withSponge Duplex.empty).sealed (seen table aux hash)
              (Simulate.recorded hash pre) base) :=
  model20.seen_entry ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ pubV adversary bits
    table aux hash base asked

/-- The verifier accepts the bytes of the adversary in the recording prover on the closed run
with the probability of the experiment with a uniform table of the sponge and a uniform digest
function (Akita Lemma 10.47, the paragraph "Simulation"). -/
theorem closedGame20_law {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    (long : 472 ≤ total) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
          hash then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  model20.closedGame_law ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ pubV adversary
    ⟨zMax, rice, layout⟩ long

/-- A bad event of Akita Lemma 10.47 on the closed run of the experiment with the table
`seen20`: two digest queries with one answer, or the answer of a digest query in a digest
position `positions20` of this query or of an earlier query. -/
def bad20 (table : Addr → Reply) (aux : Sponge.Base L B C → Sponge.Y S C)
    (hash : Sponge.Str D → Bytes 32) : Prop :=
  Digest.Run.Collided (seen table aux hash) hash ((game20 pubV adversary).closed (deps20 S)) ∨
    Digest.Run.Guessed (seen table aux hash)
      (positions20 (pubV.withSponge Duplex.empty).sealed (seen table aux hash)) hash
      ((game20 pubV adversary).closed (deps20 S))

end Entry

end NightstreamFPrime.Spec.Compression.Akita.Replay
