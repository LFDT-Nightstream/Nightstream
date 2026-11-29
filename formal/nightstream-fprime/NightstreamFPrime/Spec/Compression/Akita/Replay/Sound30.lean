import NightstreamFPrime.Spec.Compression.Akita.Replay.Model30
import NightstreamFPrime.Spec.Compression.Akita.Replay.SoundBound

/-! The soundness bound of the byte verifier `verifyOpen` for a row of `key30.aks`, the shipped
key, under the ideal sponge and the ideal digest only (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Theorem 10.17, Lemma 9.1, Lemma 10.47 with (213), and
Section 10.3; `SECURITY_MODEL.md`, `[KECCAK]`;
`Replay/SoundBound.lean` has the bound for each schedule, and `Replay/Model30.lean` has the
instance `model30`).

- `verifyOpen` reads the setup array of the public input. Each statement for `verifyOpen` gives
  the statement for `verifyProof`, which reads its setup from the seed only, at `Public.sealed`:
  `closedGame30_law`, `verifyProof_sound30`, `verifyProof_sound30_real`.
- `openGame30_law`: the verifier accepts the bytes of the adversary in the recording prover
  with the probability of the experiment with a uniform sponge and a uniform digest function.
- `verifyOpen_sound30`: for each adversary with at most `Q` sponge queries and `Q_dig` digest
  queries, the probability that the verifier accepts and the extractor of `Key30.Tower.body`
  returns no output is at most
  `(Q + 588)·(1622923/(4096·|E|) + (1179 + B)/q²) + (Q + 588)·(1188 + B)/budget +
  (C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/|Bytes 32|`, with `B = B_1 + B_2 + B_3` the block
  counts of the row.
- `verifyOpen_sound30_real`: the same for the experiment with a uniform sponge.
- `Coord30`, `guardBlocks30`, `sound30_guard`: the hypotheses of the bound on the block maps, on
  the stages and on the sizes of the oracles hold for a set of values. -/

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

section Law

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The verifier `verifyOpen`, which reads the setup array of the public input, accepts the bytes
of the adversary in the recording prover of a row of `key30.aks` on the closed run with the
probability of the experiment with a uniform table of the sponge and a uniform digest function
(Akita Lemma 10.47, the paragraph "Simulation"). -/
theorem openGame30_law {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    (long : 586 ≤ total) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if (model30 (E := E) member).openAccepted blocks pubV adversary table aux hash
          then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  (model30 (E := E) (Coord := Coord) member).closedGame_law (total := total) blocks pubV adversary
    ⟨zMax, rice, layout⟩ long

/-- `openGame30_law` for the verifier `verifyProof`, which reads its setup from the seed only. -/
theorem closedGame30_law {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    (long : 586 ≤ total) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash
          then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) :=
  openGame30_law (E := E) (total := total) member blocks pubV.sealed adversary layout long

end Law

section Sound

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The soundness bound of the byte verifier `verifyOpen`, which reads the setup array of the
public input, for a row of `key30.aks`, under the ideal sponge and the ideal digest (Akita
Theorem 10.17 with Lemma 9.1, Lemma 10.47 and (213)). For `layout30 r`, the statement shape
`root30 r`, the setup facts of the public input, the premise `Registered30` of Akita Lemma 9.1
and `Common.Kept`, and each adversary with at most `Q` queries to the sponge and `Q_dig`
queries to the digest oracle: in the recording prover with a uniform `table`, a uniform `aux`
and a uniform digest function, the probability that the verifier accepts the bytes of the
adversary and the extractor of `Key30.Tower.body` returns no output from the recording prover
`Model.closedProver` of `model30` is at most
`(Q + 588)·(1622923/(4096·|E|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 588)·(1188 + B_1 + B_2 + B_3)/budget +
(C(Q_dig + 2, 2) + 2·(Q + 587)·(Q_dig + 2))/|Bytes 32|`. The cap `L` of the events of a sponge
key is in no number of the bound. No hypothesis is about the prover, the transcript, the readings
or the work bits. -/
theorem verifyOpen_sound30 {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV) (inside : 586 < total) (kept : Common.Kept)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).openAccepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
              aux hash (openGame pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  exact (model30 (E := E) (Coord := Coord) member).sound (total := total) blocks pubV adversary
    ⟨zMax, rice, layout⟩
    ⟨⟨full, terminalSetup⟩, expanded, root, apart, registered, inside, kept⟩ sizes three fits
    bounded positive

/-- `verifyOpen_sound30` for the experiment with a uniform table of the sponge and a uniform
digest function: the probability that `verifyOpen` accepts the bytes of the adversary is at most
the probability, in the recording prover, that the verifier accepts and the extractor of
`Key30.Tower.body` returns an output from the recording prover, plus the bound of
`verifyOpen_sound30`. -/
theorem verifyOpen_sound30_real {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV) (inside : 586 < total) (kept : Common.Kept)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).openAccepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
              aux hash (openGame pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  exact (model30 (E := E) (Coord := Coord) member).sound_real (total := total) blocks pubV
    adversary ⟨zMax, rice, layout⟩
    ⟨⟨full, terminalSetup⟩, expanded, root, apart, registered, inside, kept⟩ sizes three fits
    bounded positive

/-- `verifyOpen_sound30` for the verifier `verifyProof`, which reads its setup from the seed only:
the setup facts are facts of the seed (`Public.sealed`). -/
theorem verifyProof_sound30 {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed) (inside : 586 < total) (kept : Common.Kept)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) :=
  verifyOpen_sound30 (E := E) (total := total) member blocks pubV.sealed adversary layout
    terminalSetup expanded root apart registered inside kept sizes three fits bounded positive

/-- `verifyOpen_sound30_real` for the verifier `verifyProof`, which reads its setup from the seed
only. -/
theorem verifyProof_sound30_real {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed) (inside : 586 < total) (kept : Common.Kept)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : adversary.Bound queries digests) {budget : ℕ} (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyProof (pubV.withOracles fs hash) (adversary.eval fs hash) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).accepted blocks pubV adversary table aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) :=
  verifyOpen_sound30_real (E := E) (total := total) member blocks pubV.sealed adversary layout
    terminalSetup expanded root apart registered inside kept sizes three fits bounded positive

end Sound

section Guard

/-- A type of coordinates for the answers of the model of the row `r`: 28 coordinates, and one
coordinate for each fold block of the root, of the levels 1 to 6 and of the terminal. -/
abbrev Coord30 (r : Key30.Row) : Type :=
  Fin 28 ⊕ (Key30.root r).Block ⊕ (Key30.level₁ r).Block ⊕ Fin (Key30.level₂ r).shape.blocks ⊕
    Fin (Key30.level₃ r).shape.blocks ⊕ Fin Key30.level₄.shape.blocks ⊕
    Fin Key30.level₅.shape.blocks ⊕ Fin Key30.level₆.shape.blocks ⊕ Fin Key30.terminal.blocks

/-- The block maps of the row `r` into `Coord30 r`: the injections of the sum. -/
def guardBlocks30 (r : Key30.Row) : Blocks30 r (Coord30 r) :=
  ⟨fun b => .inr (.inl b), fun b => .inr (.inr (.inl b)),
    fun b => .inr (.inr (.inr (.inl b))), fun b => .inr (.inr (.inr (.inr (.inl b)))),
    fun b => .inr (.inr (.inr (.inr (.inr (.inl b))))),
    fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inl b)))))),
    fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inl b))))))),
    fun b => .inr (.inr (.inr (.inr (.inr (.inr (.inr (.inr b)))))))⟩

/-- The hypotheses of `verifyOpen_sound30` on the block maps, on the coordinates, on the stages
and on the sizes of the oracles hold for each row `r`: `Blocks30.Apart` for `guardBlocks30 r`,
587 stages, squeezes of `drawBytes30` bytes, 3 squeezes after an absorb and digest inputs of 4128
bytes; and the adversary that gives fixed bytes has no query: the guard against a vacuous
statement. The hypotheses `terminalSetup`, `expanded`, `registered` and `kept` have no instance
here. -/
theorem sound30_guard (r : Key30.Row) {L B C S D : ℕ} :
    (guardBlocks30 r).Apart ∧ 586 < 587 ∧ drawBytes30 ≤ 8256 ∧ 3 ≤ 3 ∧ 4128 ≤ 4128 ∧
      ∀ proof : ByteArray,
        (Digest.Run.done proof : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D)
          (Bytes 32) ByteArray).Bound 0 0 := by
  refine ⟨⟨fun _ _ same => by cases same; rfl, fun _ _ same => by cases same; rfl,
      fun _ _ same => by cases same; rfl, fun _ _ same => by cases same; rfl,
      fun _ _ same => by cases same; rfl, fun _ _ same => by cases same; rfl,
      fun _ _ same => by cases same; rfl, fun _ _ same => by cases same; rfl, ?_⟩,
    Nat.lt_succ_self 586, Nat.le_refl 8256, Nat.le_refl 3, Nat.le_refl 4128,
    fun proof => .done proof 0 0⟩
  rw [Fintype.card_sum, Fintype.card_fin]
  exact Nat.le_add_right _ _

end Guard

end NightstreamFPrime.Spec.Compression.Akita.Replay
