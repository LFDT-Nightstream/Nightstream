import NightstreamFPrime.Spec.Compression.Akita.Replay.Stage30Page
import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30Last

/-! The instance of the interface `Model` of the game layer for a row of `key30.aks` (Akita
revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.17, Lemma 9.1,
Lemma 10.47 and Section 10.3; `docs/akita-work/w22/key30-plan.md`, phase P6;
`Replay/SoundModel.lean`, `Replay/Page30Last.lean`, `Replay/Readings30.lean`,
`Replay/Stage30Page.lean`; `Replay/VerifierRun20.lean` has the instance `model20` for
`key20.aks`).

- `Blocks30.tower`, `Blocks30.accepts`, `Blocks30.body`: the tower `tower30` of the block maps
  with the fold challenge of the terminal at the stage 586, its verifier `Key30.Tower.accepts`
  and its checkpoint structure `Key30.Tower.body`. `tower30_protocol`: the protocol of the
  structure is the protocol of the stage inputs `Prefix` with this verifier.
- `verifyProof_bound30_guarded`: the bound of the extraction of `tower30` with a guard in the
  event, for a prover with at most `Q` different queried keys of each stage.
- `Hyp30`: the hypotheses of the bound on the public input, on the block maps and on the count of
  the stages of the model. `last30_of_verify`, `bound30_field`: the fields `last_of_accepted` and
  `bound` of the instance. `model30`: the instance of `Model`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address wireAddress)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Sponge (split answerOf spongeOf)
open Replayer

section Tower

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row}

/-- The tower `tower30` of the block maps `blocks` for the replay of `pub`, with `total` stages
and the fold challenge of the terminal at the stage 586. -/
noncomputable abbrev Blocks30.tower (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows)
    (pub : Public) (total : ℕ) : Key30.Tower r member E (Key30.Wire r E) Coord total :=
  tower30 member pub blocks.root blocks.level₁ blocks.level₂ blocks.level₃ blocks.level₄
    blocks.level₅ blocks.level₆ blocks.terminal total 586

/-- The verifier `Key30.Tower.accepts` of the tower of the block maps `blocks`, on the wire
messages `Extract.Page`. -/
abbrev Blocks30.accepts (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows) (pub : Public)
    (total : ℕ) : Prefix (Key30.Wire r E) (Option Coord → CodeSlot E) total → Prop :=
  (blocks.tower member pub total).accepts (tower30_shared member pub) Extract.Page.read

omit [Fintype Coord] [DecidableEq Coord] in
/-- The block maps give a coordinate. -/
theorem Blocks30.inhabited (blocks : Blocks30 r Coord) : Nonempty Coord :=
  ⟨blocks.terminal ⟨0, by decide⟩⟩

/-- The checkpoint structure `Key30.Tower.body` of the tower of the block maps `blocks`, with the
batching root at the stage 0 and the verifier `Blocks30.accepts`. -/
noncomputable abbrev Blocks30.body (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows)
    (pub : Public) (total : ℕ) :=
  haveI : Nonempty Coord := blocks.inhabited
  (blocks.tower (E := E) member pub total).body (tower30_shared member pub) Extract.Page.read 0
    (blocks.accepts member pub total)

/-- The protocol of the checkpoint structure of the tower is the protocol of the stage inputs
`Prefix` with the verifier of the tower. -/
theorem tower30_protocol (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows) (pub : Public)
    (total : ℕ) :
    Structure.protocol (blocks.body (E := E) member pub total) =
      Extract.transcript total (blocks.accepts member pub total) :=
  rfl

end Tower

section Bound

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

attribute [local instance low] Classical.propDecidable

/-- The bound of the extraction of `tower30` on the byte verifier, with a guard and with a hash
for each table: the verifier runs with the sponge `sponge table` and the hash `digest table`, the
event has the property `good` of the table, and `reads` is a hypothesis only for a table with
this property. `reads`: when `verifyProof` accepts the bytes of the table, the sponge of the
table is ideal, the transcript of `prover` has the 587 stages, its wire message `k ≤ 587` is the
page `stagePage30 … k` of the bytes for last blocks `Last30` of the code, and its answers have
the readings of the code on the answers of the sponge (`Readings30`). The probability that
`verifyProof` accepts, the table is good and the extractor returns no output is at most
`(Q + 1)·(1622923/(4096·|E|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 1)·(1188 + B_1 + B_2 + B_3)/budget`, for a prover with at most `Q` different queried keys of each stage
(`Checkpoint.Protocol.Spread`). `registered`: the premise of Akita Lemma 9.1. -/
theorem verifyProof_bound30_guarded (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pub.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pub.sealed) (inside : 586 < total) (kept : Key20.Kept)
    (sponge : (Addr → Reply) → Duplex) (digest : (Addr → Reply) → ByteArray → ByteArray)
    (bytes : (Addr → Reply) → ByteArray)
    (prover : OracleComp Addr Reply (ℕ → Key30.Wire r E)) {queries : ℕ}
    (spread : (Extract.transcript total (blocks.accepts (E := E) member pub.sealed total)).Spread
      prover queries) {budget : ℕ} (positive : 0 < budget)
    (good : (Addr → Reply) → Prop)
    (reads : ∀ table,
      verifyProof ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key30.terminal.innerDegree)
        (eLast : Rq Key30.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode pub.ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        Last30 (E := E) ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
          (bytes table) messages tLast eLast ∧
        587 ≤ ((Extract.transcript total (blocks.accepts (E := E) member pub.sealed total)).final
          prover table).rest.length ∧
        (∀ k ≤ 587, ((Extract.transcript total
            (blocks.accepts (E := E) member pub.sealed total)).final prover table).wire k =
          stagePage30 r ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
            (bytes table) messages tLast eLast k) ∧
        Readings30 r ((pub.withSponge (sponge table)).withDigest (digest table)).sealed
          (bytes table) messages answer blocks
          ((Extract.transcript total (blocks.accepts (E := E) member pub.sealed total)).final
            prover table)) :
    𝔼 table, 𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if verifyProof ((pub.withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          Checkpoint.extract (blocks.body (E := E) member pub.sealed total) prover budget table
            tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget := by
  have inhabited : Nonempty Coord := blocks.inhabited
  refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun tape _ => ?_)
    (Key30.Tower.extraction_spread_le
      (tower30_drawn member pub.sealed apart.root apart.level₁ apart.level₂ apart.level₃
        apart.level₄ apart.level₅ apart.level₆ apart.terminal inside kept) apart.slots prover
      spread positive)
  by_cases event :
      verifyProof ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept ∧
      good table ∧
      Checkpoint.extract (blocks.body (E := E) member pub.sealed total) prover budget table
        tape = none
  · obtain ⟨messages, rest, tLast, eLast, answer, decoded, ideal, last, long, wires, readings⟩ :=
      reads table event.1 event.2.1
    obtain ⟨points, values, -⟩ := shaped30 (pub := pub.withSponge (sponge table)) member root
      ((verifyProof_accept_iff _ _).mp event.1).1
    have ran := ((verifyProof_accept_iff _ _).mp event.1).2
    have accepts := accepts30_of_reads_staged member
      ((pub.withSponge (sponge table)).withDigest (digest table)).sealed (bytes table) messages
      tLast eLast layout ran terminalSetup expanded decoded points values registered last ideal
      long wires readings
    have model : blocks.accepts (E := E) member pub.sealed total
        ((Extract.transcript total (blocks.accepts (E := E) member pub.sealed total)).final prover
          table) ∧
        Checkpoint.extract (blocks.body (E := E) member pub.sealed total) prover budget table
          tape = none := ⟨accepts, event.2.2⟩
    exact le_of_eq ((ite_eq_left event).trans (ite_eq_left model).symm)
  · rw [ite_eq_right event]
    split_ifs <;> norm_num

end Bound

section Instance

attribute [local instance low] Classical.propDecidable

/-- The hypotheses of the soundness bound for a row of `key30.aks` on the public input, on the
block maps and on the count of the stages of the model. `terminalSetup` and `expanded`: the
setup prefixes of the terminal and of the folds, facts of the seed. `root`: the shape of the
public statement. `apart`: injective block maps and 28 coordinates or more. `registered`: the
premise of Akita Lemma 9.1 ("correct preprocessing"). `inside`: the model has the 587 stages.
`kept`: the count of the filtered challenge families (Akita Table 12). -/
structure Hyp30 {Coord : Type} [Fintype Coord] (r : Key30.Row) (pub : Public)
    (blocks : Blocks30 r Coord) (total : ℕ) : Prop where
  terminalSetup : ∃ full, pub.sealed.setupFor pub.layout.terminal.setupCount = some full
  expanded : ∀ ℓ : Fin 7, (pub.sealed.setupFor (fold30 r ℓ).setupCount).isSome
  root : pub.root = root30 r
  apart : blocks.Apart
  registered : Registered30 r pub.sealed
  inside : 586 < total
  kept : Key20.Kept

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)

/-- The field `last_of_accepted` of `Model` for a row of `key30.aks`: an accepted proof has last
blocks `Last30` of the terminal of the code. -/
theorem last30_of_verify {pub : Public} (fit : (table30 r member).Fits pub.layout)
    {full : Array Fq}
    (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full)
    (sponge : Duplex) (digest : ByteArray → ByteArray) {proof : ByteArray}
    {messages : Array Message} {rest : ℕ}
    (accepted : verifyProof ((pub.withSponge sponge).withDigest digest) proof = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, rest)) :
    ∃ (tLast : ℕ → Rq Key20.terminal.innerDegree) (eLast : Rq Key20.terminal.innerDegree),
      Last30 (E := E) ((pub.withSponge sponge).withDigest digest).sealed proof messages tLast
        eLast := by
  classical
  obtain ⟨zMax, rice, layout⟩ := fit
  exact last30_of_accept (E := E) member
    (pub := ((pub.withSponge sponge).withDigest digest).sealed) layout
    ((verifyProof_accept_iff _ _).mp accepted).2 terminalSetup decoded

/-- The instance of the interface of the game layer for the row `r` of `key30.aks`: the pages
`stagePage30`, the last blocks `Last30`, the stage maps `phi30`, the readings `Readings30` and
the tower `tower30` with 587 stages. -/
noncomputable def model30 : Model E Coord :=
  Model.mk (pages30 E member) (finite := inferInstanceAs (Finite (Key30.Wire r E)))
    (Blocks := Blocks30 r Coord)
    (phi := fun blocks k => blocks.phi k)
    (card_phi := fun blocks k y => blocks.card_phi k y)
    (Readings := fun pub proof messages answer blocks point =>
      Readings30 r pub proof messages answer blocks point)
    (drawBytes := drawBytes30) (squeezes := 3) (Hyp := Hyp30 r)
    (inside := fun hyp => hyp.inside)
    (accepts := fun pub blocks total => blocks.accepts member pub total)
    (Output := fun pub blocks total => outputOf (blocks.body (E := E) member pub total))
    (extract := fun pub blocks total prover budget table tape =>
      Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table tape)
    (eps := 1622923 / (4096 * Fintype.card E) +
      ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))
    (eps_nonneg := by positivity)
    (loss := 1188 + r.blocks₁ + r.blocks₂ + r.blocks₃)
    (last_of_accepted := fun hyp fit sponge digest => fun accepted decoded => by
      obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
      exact last30_of_verify member fit terminalSetup sponge digest accepted decoded)
    (readings_of_coupled := fun hyp fit => fun fs hash => fun accepted decoded sizes three =>
      fun coupled => by
      obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
      exact readings30_field member fit terminalSetup hyp.apart fs hash accepted decoded sizes
        three coupled)
    (bound := fun hyp fit sponge digest bytes prover => fun spread => fun positive good reads => by
      obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
      obtain ⟨zMax, rice, layout⟩ := fit
      exact verifyProof_bound30_guarded member _ _ layout terminalSetup hyp.expanded hyp.root
        hyp.apart hyp.registered hyp.inside hyp.kept sponge digest bytes prover spread positive
        good reads)

end Instance

end NightstreamFPrime.Spec.Compression.Akita.Replay
