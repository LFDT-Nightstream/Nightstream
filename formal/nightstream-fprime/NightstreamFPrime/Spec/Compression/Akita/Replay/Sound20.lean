import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Chain
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Count
import NightstreamFPrime.Spec.Compression.Akita.Replay.Sound20Reads
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundBound

/-! The soundness bound of the claims for `key20.aks` on the byte verifier `verifyProof`, under
the ideal sponge and the ideal digest only (Akita revision `d50f700`; ePrint 2026/1983, revision
of 2026-11-23, Theorem 10.17, Lemma 10.47 with (213), and Section 10.3;
`docs/akita-work/w22/design.md`; `SECURITY_MODEL.md`, `[KECCAK]`; `Replay/SoundBound.lean` has
the bound for each schedule, and `Replay/VerifierRun20.lean` has the instance `model20`).

- `scripted20`, `bad20_closed_le`: a bad event of the experiment has probability at most
  `(C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/|Bytes 32|`.
- `verifyProof_sound20`: for each adversary with at most `Q` sponge queries and `Q_dig` digest
  queries, the probability that the verifier accepts and the extractor returns no output is at
  most `(Q + 474)·(317479/(1024·|E|) + 135/q²) + (Q + 474)·142/budget
  + (C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/|Bytes 32|`.
- `verifyProof_sound20_real`: the same for the experiment with a uniform sponge.
- `sealed_setupFor`, `sound20_guard`: the hypotheses of the bound hold for a set of values. -/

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

section Rare

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

/-- For a public input of `layout20` whose layout takes its plan, the public input of `resolveAt`
in the assembly has the script of `layout20` and the work bits of the model. -/
theorem scripted20 {pubV : Public} {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) :
    (pubV.withSponge Duplex.empty).sealed.ops.toList.map Op.erase = skeleton (layout20 0 0) ∧
      Bits20 (pubV.withSponge Duplex.empty).sealed :=
  table20.assembly ⟨zMax, rice, layout⟩ scripted

/-- The bound `ε_dig` of Akita (213) for the experiment, with the count `Q + 473` of the run
before `closed`: for a uniform `table`, a uniform `aux` and a uniform digest function, a bad
event `bad20` has probability at most `(C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/|Bytes 32|`,
for an adversary with at most `Q` sponge queries and `Q_dig` digest queries. -/
theorem bad20_closed_le {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    (scripted : script pubV.layout pubV.plan = .ok pubV.ops) (long : 472 ≤ total)
    {queries digests : ℕ} (bounded : adversary.Bound queries digests) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if bad20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux hash
          then (1 : ℝ) else 0) ≤
      (((digests + 2).choose 2 + 2 * (queries + 473) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Bytes 32) :=
  model20.bad_closed_le ⟨block, block₁, block₂, block₃, block₄, block₅, blockL⟩ pubV adversary
    ⟨zMax, rice, layout⟩
    scripted long bounded

end Rare

section Sound

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ}
  (block : Key20.root.Block → Coord) (block₁ : Fin Key20.level₁.shape.blocks → Coord)
  (block₂ : Fin Key20.level₂.shape.blocks → Coord) (block₃ : Fin Key20.level₃.shape.blocks → Coord)
  (block₄ : Fin Key20.level₄.shape.blocks → Coord) (block₅ : Fin Key20.level₅.shape.blocks → Coord)
  (blockL : Fin Key20.terminal.blocks → Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key20.Wire E) total

variable [Nonempty Coord]

/-- The soundness bound of the claims for `key20.aks` on the byte verifier, under the ideal
sponge and the ideal digest (Akita Theorem 10.17 with Lemma 10.47 and (213)). For `layout20`,
the statement shape `root20`, the setup facts of the seed, and each adversary with at most `Q`
queries to the sponge and `Q_dig` queries to the digest oracle: in the recording prover with a
uniform `table`, a uniform `aux` and a uniform digest function, the probability that the
verifier accepts the bytes of the adversary and the extractor of `Key20.Tower.body` returns no
output from `closedProver20` is at most
`(Q + 474)·(317479/(1024·|E|) + 135/q²) + (Q + 474)·142/budget +
(C(Q_dig + 2, 2) + 2·(Q + 473)·(Q_dig + 2))/|Bytes 32|`. The cap `L` of the events of a sponge
key is in no number of the bound. No hypothesis is about the prover, the transcript, the readings
or the work bits. -/
theorem verifyProof_sound20 {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 6, (pubV.sealed.setupFor (fold20 ℓ).setupCount).isSome)
    (root : pubV.root = root20)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injectiveL : Function.Injective blockL) (slots : 22 ≤ Fintype.card Coord)
    (inside : 472 < total) (kept : Key20.Kept) (sizes : drawBytes20 ≤ C) (three : 3 ≤ S)
    (fits : 4128 ≤ D) {queries digests : ℕ} (bounded : adversary.Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget
          (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.stages,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
            hash ∧
          Checkpoint.extract
            (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
              472).body
            (closedProver20 block block₁ block₂ block₃ block₄ block₅ blockL
              (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 473 : ℕ) + 1) *
          (317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 473 : ℕ) + 1) * (142 : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 473) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
  have core := (model20 (E := E) (Coord := Coord)).sound (total := total) ⟨block, block₁, block₂,
    block₃, block₄, block₅, blockL⟩
    pubV adversary ⟨zMax, rice, layout⟩
    ⟨⟨full, terminalSetup⟩, expanded, root, injective, injective₁, injective₂, injective₃, injective₄,
      injective₅, injectiveL, slots, inside, kept⟩
    sizes three fits bounded positive
  rw [closedProver20_model] at core
  exact core

/-- `verifyProof_sound20` for the experiment with a uniform table of the sponge and a uniform
digest function: the probability that `verifyProof` accepts the bytes of the adversary is at most
the probability, in the recording prover, that the verifier accepts and the extractor of
`Key20.Tower.body` returns an output from `closedProver20`, plus the bound of
`verifyProof_sound20`. -/
theorem verifyProof_sound20_real {zMax rice : ℕ} (layout : pubV.layout = layout20 zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 6, (pubV.sealed.setupFor (fold20 ℓ).setupCount).isSome)
    (root : pubV.root = root20)
    (injective : Function.Injective block) (injective₁ : Function.Injective block₁)
    (injective₂ : Function.Injective block₂) (injective₃ : Function.Injective block₃)
    (injective₄ : Function.Injective block₄) (injective₅ : Function.Injective block₅)
    (injectiveL : Function.Injective blockL) (slots : 22 ≤ Fintype.card Coord)
    (inside : 472 < total) (kept : Key20.Kept) (sizes : drawBytes20 ≤ C) (three : 3 ≤ S)
    (fits : 4128 ≤ D) {queries digests : ℕ} (bounded : adversary.Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget
          (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
            472).body.protocol.stages,
        (if accepted20 block block₁ block₂ block₃ block₄ block₅ blockL pubV adversary table aux
            hash ∧
          Checkpoint.extract
            (tower20 (E := E) pubV.sealed block block₁ block₂ block₃ block₄ block₅ blockL total
              472).body
            (closedProver20 block block₁ block₂ block₃ block₄ block₅ blockL
              (pubV.withSponge Duplex.empty).sealed aux hash (game20 pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 473 : ℕ) + 1) *
            (317479 / (1024 * Fintype.card E) + 135 * (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 473 : ℕ) + 1) * (142 : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 473) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) := by
  have core := (model20 (E := E) (Coord := Coord)).sound_real (total := total) ⟨block, block₁,
    block₂, block₃, block₄, block₅, blockL⟩
    pubV adversary ⟨zMax, rice, layout⟩
    ⟨⟨full, terminalSetup⟩, expanded, root, injective, injective₁, injective₂, injective₃, injective₄,
      injective₅, injectiveL, slots, inside, kept⟩
    sizes three fits bounded positive
  rw [closedProver20_model] at core
  exact core

end Sound

section Guard

/-- The hypotheses `terminalSetup` and `expanded` of `verifyProof_sound20` are facts of the seed:
the public input without the setup prefix of the caller has the prefix that `Setup.expand` gives
from the seed. -/
theorem sealed_setupFor (pub : Public) {count : ℕ} {full : Array Fq}
    (expanded : Setup.expand pub.seed count = some full) (positive : 0 < count) :
    pub.sealed.setupFor count = some full := by
  unfold Public.setupFor
  exact (ite_eq_right (Nat.not_le.mpr positive)).trans expanded

/-- A type of coordinates for the answers of the model: one coordinate for each fold block of
the root, of the levels 1 to 5 and of the terminal of `key20.aks`, and 22 more coordinates. -/
abbrev Coord20 : Type :=
  (Key20.root.Block ⊕ Fin Key20.level₁.shape.blocks ⊕ Fin Key20.level₂.shape.blocks ⊕
    Fin Key20.level₃.shape.blocks ⊕ Fin Key20.level₄.shape.blocks ⊕
    Fin Key20.level₅.shape.blocks ⊕ Fin Key20.terminal.blocks) ⊕ Fin 22

/-- The hypotheses of `verifyProof_sound20` on the block maps, on the coordinates, on the stages
and on the sizes of the oracles hold for `Coord20` with its injections, 473 stages, squeezes of
5608 bytes, 3 squeezes after an absorb and digest inputs of 4128 bytes; and the adversary that
gives fixed bytes has no query: the guard against a vacuous statement. -/
theorem sound20_guard {L B C S D : ℕ} :
    Function.Injective (fun b : Key20.root.Block => (.inl (.inl b) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.level₁.shape.blocks => (.inl (.inr (.inl b)) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.level₂.shape.blocks => (.inl (.inr (.inr (.inl b))) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.level₃.shape.blocks =>
          (.inl (.inr (.inr (.inr (.inl b)))) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.level₄.shape.blocks =>
          (.inl (.inr (.inr (.inr (.inr (.inl b))))) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.level₅.shape.blocks =>
          (.inl (.inr (.inr (.inr (.inr (.inr (.inl b)))))) : Coord20)) ∧
      Function.Injective
        (fun b : Fin Key20.terminal.blocks =>
          (.inl (.inr (.inr (.inr (.inr (.inr (.inr b)))))) : Coord20)) ∧
      22 ≤ Fintype.card Coord20 ∧ 472 < 473 ∧ drawBytes20 ≤ 5608 ∧ 3 ≤ 3 ∧ 4128 ≤ 4128 ∧
      ∀ proof : ByteArray,
        (Digest.Run.done proof : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D)
          (Bytes 32) ByteArray).Bound 0 0 := by
  refine ⟨fun _ _ same => Sum.inl.inj (Sum.inl.inj same),
    fun _ _ same => Sum.inl.inj (Sum.inr.inj (Sum.inl.inj same)),
    fun _ _ same => Sum.inl.inj (Sum.inr.inj (Sum.inr.inj (Sum.inl.inj same))),
    fun _ _ same => Sum.inl.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inl.inj same)))),
    fun _ _ same =>
      Sum.inl.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inl.inj same))))),
    fun _ _ same =>
      Sum.inl.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj
        (Sum.inl.inj same)))))),
    fun _ _ same =>
      Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj (Sum.inr.inj
        (Sum.inl.inj same)))))),
    ?_, Nat.lt_succ_self 472, Nat.le_refl 5608, Nat.le_refl 3, Nat.le_refl 4128,
    fun proof => .done proof 0 0⟩
  rw [Fintype.card_sum, Fintype.card_fin]
  exact Nat.le_add_left 22 _

end Guard

end NightstreamFPrime.Spec.Compression.Akita.Replay
