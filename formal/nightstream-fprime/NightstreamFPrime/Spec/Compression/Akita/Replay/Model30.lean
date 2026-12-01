import NightstreamFPrime.Spec.Compression.Akita.Replay.Stage30Page
import NightstreamFPrime.Spec.Compression.Akita.Replay.Page30Last

/-! The instance `model30` of `Model` for the two rows of `key30.aks` (Akita revision `d50f700`;
`Replay/SoundModel.lean`).

- `Blocks30.tower`, `Blocks30.accepts`, `Blocks30.body`: the tower `tower30` of the block maps
  with the fold challenge of the terminal at the stage 586, its verifier `Key30.Tower.accepts`
  and its checkpoint structure `Key30.Tower.body`. `tower30_protocol`: the protocol of the
  structure is the protocol of the stage inputs `Prefix` with this verifier.
- `Public.Restates base pub`: `pub` is `base` with another session and other groups of the
  statement. `verifyProof_bound30_restated`: the bound of the extraction of `tower30` with a guard
  in the event, for a prover with at most `Q` different queried keys of each stage, when the
  verifier reads a public input that is a function of the table and restates `pub`;
  `verifyProof_bound30_guarded` is the form for `pub` itself.
- `Hyp30`: the hypotheses of the bound on the public input, on the block maps and on the count of
  the stages of the model. `Hyp30.restated`: they hold for each public input that restates it.
  `last30_of_verify`, `bound30_field`: the fields `last_of_accepted` and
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

/-- The verifier of the tower reads only the setup of the public input: it is the same for the
public input with another session, other groups, a sponge and a hash. -/
theorem Blocks30.accepts_restated (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows)
    (pub : Public) (session : ByteArray) (groups : Array Statement) (sponge : Duplex)
    (digest : ByteArray → ByteArray) (total : ℕ) :
    blocks.accepts (E := E) member
        ((({ pub with session, groups } : Public).withSponge sponge).withDigest digest) total =
      blocks.accepts member pub total :=
  rfl

/-- The protocol of the checkpoint structure of the tower is the protocol of the stage inputs
`Prefix` with the verifier of the tower. -/
theorem tower30_protocol (blocks : Blocks30 r Coord) (member : r ∈ Key30.rows) (pub : Public)
    (total : ℕ) :
    Structure.protocol (blocks.body (E := E) member pub total) =
      Extract.transcript total (blocks.accepts member pub total) :=
  rfl

end Tower

/-- The public input `pub` is `base` with another session and other groups of the statement: the
layout, the plan, the seed, the setup, the setup rows, the root, the descriptor, the slot, the
sponge and the digest are those of `base`. -/
def Public.Restates (base pub : Public) : Prop :=
  ∃ (session : ByteArray) (groups : Array Statement), pub = { base with session, groups }

section Bound

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

attribute [local instance low] Classical.propDecidable

/-- The bound of the extraction of `tower30` on the byte verifier, with a guard, with a hash for
each table and with a public input `pubs table` of the verifier for each table that restates
`pub` in the session and the groups: the verifier runs with the sponge `sponge table` and the hash
`digest table`, the event has the property `good` of the table, and `reads` is a hypothesis only
for a table with this property. `reads`: when `verifyOpen` accepts the bytes of the table, the
sponge of the table is ideal, the transcript of `prover` has the 587 stages, its wire message
`k ≤ 587` is the page `stagePage30 … k` of the bytes for last blocks `Last30` of the code, and its
answers have the readings of the code on the answers of the sponge (`Readings30`). The
probability that `verifyOpen` accepts, the table is good and the extractor of `pub` returns no
output is at most `(Q + 1)·(1622923/(4096·|E|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 1)·(1188 + B_1 + B_2 + B_3)/budget`, for a prover with at most `Q` different queried keys
of each stage (`Checkpoint.Protocol.Spread`). `registered`: the premise of Akita Lemma 9.1. -/
theorem verifyProof_bound30_restated (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pub.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pub) (inside : 586 < total)
    (pubs : (Addr → Reply) → Public) (restated : ∀ table, pub.Restates (pubs table))
    (sponge : (Addr → Reply) → Duplex) (digest : (Addr → Reply) → ByteArray → ByteArray)
    (bytes : (Addr → Reply) → ByteArray)
    (prover : OracleComp Addr Reply (ℕ → Key30.Wire r E)) {queries : ℕ}
    (spread : (Extract.transcript total (blocks.accepts (E := E) member pub total)).Spread
      prover queries) {budget : ℕ} (positive : 0 < budget)
    (good : (Addr → Reply) → Prop)
    (reads : ∀ table,
      verifyOpen (((pubs table).withSponge (sponge table)).withDigest (digest table))
        (bytes table) = .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key30.terminal.innerDegree)
        (eLast : Rq Key30.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode (pubs table).ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        Last30 (E := E) (((pubs table).withSponge (sponge table)).withDigest (digest table))
          (bytes table) messages tLast eLast ∧
        587 ≤ ((Extract.transcript total (blocks.accepts (E := E) member pub total)).final
          prover table).rest.length ∧
        (∀ k ≤ 587, ((Extract.transcript total
            (blocks.accepts (E := E) member pub total)).final prover table).wire k =
          stagePage30 r (((pubs table).withSponge (sponge table)).withDigest (digest table))
            (bytes table) messages tLast eLast k) ∧
        Readings30 r (((pubs table).withSponge (sponge table)).withDigest (digest table))
          (bytes table) messages answer blocks
          ((Extract.transcript total (blocks.accepts (E := E) member pub total)).final
            prover table)) :
    𝔼 table, 𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if verifyOpen (((pubs table).withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table
            tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget := by
  have inhabited : Nonempty Coord := blocks.inhabited
  refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun tape _ => ?_)
    (Key30.Tower.extraction_spread_le
      (tower30_drawn member pub apart.root apart.level₁ apart.level₂ apart.level₃
        apart.level₄ apart.level₅ apart.level₆ apart.terminal inside) apart.slots prover
      spread positive)
  by_cases event :
      verifyOpen (((pubs table).withSponge (sponge table)).withDigest (digest table))
        (bytes table) = .verdict .accept ∧
      good table ∧
      Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table
        tape = none
  · obtain ⟨messages, rest, tLast, eLast, answer, decoded, ideal, last, long, wires, readings⟩ :=
      reads table event.1 event.2.1
    obtain ⟨session, groups, same⟩ := restated table
    have acceptedT := event.1
    generalize pubs table = P at event acceptedT decoded last wires readings same ⊢
    have layoutP : P.layout = layout30 r zMax rice := by
      subst same
      exact layout
    have terminalSetupP : P.setupFor P.layout.terminal.setupCount = some full := by
      subst same
      exact terminalSetup
    have expandedP : ∀ ℓ : Fin 7, (P.setupFor (fold30 r ℓ).setupCount).isSome := by
      subst same
      exact expanded
    have rootP : P.root = root30 r := by
      subst same
      exact root
    have registeredP : Registered30 r P := by
      subst same
      exact registered
    obtain ⟨points, values, -⟩ := shaped30 (pub := P.withSponge (sponge table)) member rootP
      ((verifyOpen_accept_iff _ _).mp acceptedT).1
    have ran := ((verifyOpen_accept_iff _ _).mp acceptedT).2
    have accepts := accepts30_of_reads_staged member
      ((P.withSponge (sponge table)).withDigest (digest table)) (bytes table) messages tLast eLast
      layoutP ran terminalSetupP expandedP decoded points values registeredP last ideal long wires
      readings
    have model : blocks.accepts (E := E) member pub total
        ((Extract.transcript total (blocks.accepts (E := E) member pub total)).final prover
          table) ∧
        Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table
          tape = none := by
      refine ⟨?_, event.2.2⟩
      subst same
      rw [← Blocks30.accepts_restated blocks member pub session groups (sponge table)
        (digest table) total]
      exact accepts
    exact le_of_eq ((ite_eq_left event).trans (ite_eq_left model).symm)
  · rw [ite_eq_right event]
    split_ifs <;> norm_num

/-- The bound of the extraction of `tower30` on the byte verifier, with a guard and with a hash
for each table: the verifier runs with the sponge `sponge table` and the hash `digest table`, the
event has the property `good` of the table, and `reads` is a hypothesis only for a table with
this property. `reads`: when `verifyOpen` accepts the bytes of the table, the sponge of the
table is ideal, the transcript of `prover` has the 587 stages, its wire message `k ≤ 587` is the
page `stagePage30 … k` of the bytes for last blocks `Last30` of the code, and its answers have
the readings of the code on the answers of the sponge (`Readings30`). The probability that
`verifyOpen` accepts, the table is good and the extractor returns no output is at most
`(Q + 1)·(1622923/(4096·|E|) + (1179 + B_1 + B_2 + B_3)/q²) +
(Q + 1)·(1188 + B_1 + B_2 + B_3)/budget`, for a prover with at most `Q` different queried keys of each stage
(`Checkpoint.Protocol.Spread`). `registered`: the premise of Akita Lemma 9.1. -/
theorem verifyProof_bound30_guarded (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pub.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pub) (inside : 586 < total)
    (sponge : (Addr → Reply) → Duplex) (digest : (Addr → Reply) → ByteArray → ByteArray)
    (bytes : (Addr → Reply) → ByteArray)
    (prover : OracleComp Addr Reply (ℕ → Key30.Wire r E)) {queries : ℕ}
    (spread : (Extract.transcript total (blocks.accepts (E := E) member pub total)).Spread
      prover queries) {budget : ℕ} (positive : 0 < budget)
    (good : (Addr → Reply) → Prop)
    (reads : ∀ table,
      verifyOpen ((pub.withSponge (sponge table)).withDigest (digest table)) (bytes table) =
        .verdict .accept → good table →
      ∃ (messages : Array Message) (rest : ℕ) (tLast : ℕ → Rq Key30.terminal.innerDegree)
        (eLast : Rq Key30.terminal.innerDegree) (answer : List Duplex.Event → ℕ → ByteArray),
        decode pub.ops (bytes table) = .ok (messages, rest) ∧
        (sponge table).ideal = some answer ∧
        Last30 (E := E) ((pub.withSponge (sponge table)).withDigest (digest table))
          (bytes table) messages tLast eLast ∧
        587 ≤ ((Extract.transcript total (blocks.accepts (E := E) member pub total)).final
          prover table).rest.length ∧
        (∀ k ≤ 587, ((Extract.transcript total
            (blocks.accepts (E := E) member pub total)).final prover table).wire k =
          stagePage30 r ((pub.withSponge (sponge table)).withDigest (digest table))
            (bytes table) messages tLast eLast k) ∧
        Readings30 r ((pub.withSponge (sponge table)).withDigest (digest table))
          (bytes table) messages answer blocks
          ((Extract.transcript total (blocks.accepts (E := E) member pub total)).final
            prover table)) :
    𝔼 table, 𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if verifyOpen ((pub.withSponge (sponge table)).withDigest (digest table))
            (bytes table) = .verdict .accept ∧
          good table ∧
          Checkpoint.extract (blocks.body (E := E) member pub total) prover budget table
            tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2)) +
        (queries + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget :=
  verifyProof_bound30_restated member blocks pub layout terminalSetup expanded root apart
    registered inside (fun _ => pub) (fun _ => ⟨pub.session, pub.groups, rfl⟩) sponge digest bytes
    prover spread positive good reads

end Bound

section Instance

attribute [local instance low] Classical.propDecidable

/-- The hypotheses of the soundness bound for a row of `key30.aks` on the public input, on the
block maps and on the count of the stages of the model. `terminalSetup` and `expanded`: the
setup prefixes of the terminal and of the folds, facts of the public input. `root`: the shape of the
public statement. `apart`: injective block maps and 28 coordinates or more. `registered`: the
premise of Akita Lemma 9.1 ("correct preprocessing"). `inside`: the model has the 587 stages. -/
structure Hyp30 {Coord : Type} [Fintype Coord] (r : Key30.Row) (pub : Public)
    (blocks : Blocks30 r Coord) (total : ℕ) : Prop where
  terminalSetup : ∃ full, pub.setupFor pub.layout.terminal.setupCount = some full
  expanded : ∀ ℓ : Fin 7, (pub.setupFor (fold30 r ℓ).setupCount).isSome
  root : pub.root = root30 r
  apart : blocks.Apart
  registered : Registered30 r pub
  inside : 586 < total

/-- The hypotheses of the bound hold for each public input that restates the public input. -/
theorem Hyp30.restated {Coord : Type} [Fintype Coord] {r : Key30.Row} {pub pub' : Public}
    {blocks : Blocks30 r Coord} {total : ℕ} (hyp : Hyp30 r pub blocks total)
    (restated : pub.Restates pub') : Hyp30 r pub' blocks total := by
  obtain ⟨session, groups, rfl⟩ := restated
  exact ⟨hyp.terminalSetup, hyp.expanded, hyp.root, hyp.apart, hyp.registered, hyp.inside⟩

variable {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {r : Key30.Row} (member : r ∈ Key30.rows)

/-- The field `last_of_accepted` of `Model` for a row of `key30.aks`: an accepted proof has last
blocks `Last30` of the terminal of the code. -/
theorem last30_of_verify {pub : Public} (fit : (table30 r member).Fits pub.layout)
    {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (sponge : Duplex) (digest : ByteArray → ByteArray) {proof : ByteArray}
    {messages : Array Message} {rest : ℕ}
    (accepted : verifyOpen ((pub.withSponge sponge).withDigest digest) proof = .verdict .accept)
    (decoded : decode pub.ops proof = .ok (messages, rest)) :
    ∃ (tLast : ℕ → Rq Common.terminal.innerDegree) (eLast : Rq Common.terminal.innerDegree),
      Last30 (E := E) ((pub.withSponge sponge).withDigest digest) proof messages tLast
        eLast := by
  classical
  obtain ⟨zMax, rice, layout⟩ := fit
  exact last30_of_accept (E := E) member
    (pub := ((pub.withSponge sponge).withDigest digest)) layout
    ((verifyOpen_accept_iff _ _).mp accepted).2 terminalSetup decoded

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
        hyp.apart hyp.registered hyp.inside sponge digest bytes prover spread positive
        good reads)

end Instance

end NightstreamFPrime.Spec.Compression.Akita.Replay
