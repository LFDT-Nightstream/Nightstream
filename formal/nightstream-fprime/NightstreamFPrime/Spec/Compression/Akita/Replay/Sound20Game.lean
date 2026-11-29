import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Deps
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundGame

/-! The law of the run "adversary, then verifier" of the experiment of the `key20.aks` claims in
the recording prover (Akita, ePrint 2026/1983, revision of 2026-11-23, Lemma 10.47, the
paragraphs "Simulation" and "Acceptance", with (213); `docs/akita-work/w21/design.md`, sections 2
and 8). Each theorem is the theorem of `Replay/SoundGame.lean` for the instances `table20` and
`model20` of `Replay/VerifierRun20.lean`.

- `game20_bound`: the run `game20` has at most `Q + 473` sponge queries and `Q_dig + 2` digest
  queries.
- `simulate20_law`, `game20_law`, `oracle20_law`: for a uniform table, a uniform `aux` and a
  uniform digest function, the output of a run in the recording prover of `key20.aks` has the
  law of its output with a uniform sponge. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open Sponge (split answerOf spongeOf)
open Replayer

attribute [local instance low] Classical.propDecidable

section Game

variable {L B C S D : ℕ} {pub : Public}
  {adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray}

/-- The run of the experiment has at most `Q + 473` sponge queries and `Q_dig + 2` digest
queries, for an adversary with at most `Q` and `Q_dig`. -/
theorem game20_bound {zMax rice : ℕ} (layout : pub.layout = layout20 zMax rice)
    {queries digests : ℕ} (bounded : adversary.Bound queries digests) :
    (game20 pub adversary).Bound (queries + 473) (digests + 2) :=
  table20.game_bound ⟨zMax, rice, layout⟩ bounded

end Game

section Law

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord) {pub : Public} {Output : Type}

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

/-- The recording prover of `key20.aks` gives the algorithm a uniform sponge: for a uniform
`table`, a uniform `aux` and a uniform digest function, the output of `run` in the simulation
has the law of its output with a uniform table of the sponge. `pub` is the public input of
`resolveAt`, a script of `layout20` with the work bits of the model. -/
theorem simulate20_law (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (long : 472 ≤ total)
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output)
    (F : (Sponge.Str D → Bytes 32) → Output → ℝ) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        F hash (Simulate.simulateDeps (resolveAt total pub) (deps20 S)
          (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux hash run
          (fun _ => none) []).1 =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        F hash (run.eval fs hash) :=
  model20.simulate_law ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ erased bits long run
    F

/-- The verifier accepts the bytes of the adversary in the recording prover with the
probability of the run with a uniform sponge and a uniform digest function. -/
theorem game20_law (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (long : 472 ≤ total) (pubV : Public)
    (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32)
      ByteArray) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if (Simulate.simulateDeps (resolveAt total pub) (deps20 S)
          (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux hash
          (game20 pubV adversary) (fun _ => none) []).1.2 = .verdict .accept
          then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  model20.game_law ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ erased bits long pubV
    adversary

/-- The table of the sponge that the algorithm sees in the recording prover of `key20.aks` has
the law of a uniform table, for each value that reads the table through the answered queries of
the run only. -/
theorem oracle20_law (erased : pub.ops.toList.map Op.erase = skeleton (layout20 0 0))
    (bits : Bits20 pub) (long : 472 ≤ total) (hash : Sponge.Str D → Bytes 32)
    (run : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Output)
    (value : (Sponge.Base L B C → Sponge.Y S C) → ℝ)
    (factors : ∀ fs other, run.answered fs hash = run.answered other hash →
      value fs = value other) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        value (Simulate.oracleDeps (resolveAt total pub) (deps20 S)
          (phiAt block block₁ block₂ block₃ block₄ block₅ blockL) table aux hash run []) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, value fs :=
  model20.oracle_law ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ erased bits long hash
    run value factors

end Law

end NightstreamFPrime.Spec.Compression.Akita.Replay
