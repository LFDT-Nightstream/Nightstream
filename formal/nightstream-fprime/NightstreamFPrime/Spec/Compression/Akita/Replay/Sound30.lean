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
  the stages and on the sizes of the oracles hold for a set of values.
- `bound30_for`: the premise `Model.BoundFor` of `model30` for the public inputs that restate
  the public input (`Public.Restates`).
- `openGame30_lawOf`, `verifyOpen_sound30Of`, `verifyOpen_sound30Of_real`: the law and the bound
  for an adversary that gives an output with a public input and bytes, for the members `fam`
  (`Paged.Members`) of `model30`: each public input of the adversary restates `pubV` in the
  session and the groups, and with a sponge with no event it is a member. The bound is the bound
  of `verifyOpen_sound30`, with no term for the statement. `verifyOpen_sound30` is the form of
  `Paged.Members.const`. -/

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

/-- The premise `Model.BoundFor` of `model30` for the public inputs that restate `pub`: the bound
of the extraction of the tower of `pub` for a verifier whose public input is a function of the
table and restates `pub` (`verifyProof_bound30_restated`). -/
theorem bound30_for (pub : Public) :
    (model30 (E := E) (Coord := Coord) member).BoundFor pub pub.Restates :=
  ⟨by
    intro _ _ blocks total hyp fit pubs restated sponge digest bytes prover queries spread budget
      positive good reads
    obtain ⟨full, terminalSetup⟩ := hyp.terminalSetup
    obtain ⟨zMax, rice, layout⟩ := fit
    exact verifyProof_bound30_restated member blocks pub layout terminalSetup hyp.expanded
      hyp.root hyp.apart hyp.registered hyp.inside pubs restated sponge digest bytes prover spread
      positive good reads⟩

/-- `openGame30_law` for an adversary that gives an output with a public input and bytes: the
verifier `verifyOpen` accepts the bytes of the output with its public input in the recording
prover of the members `fam` of `model30` with the probability of the experiment with a uniform
table of the sponge and a uniform digest function, when the public input of each output, with a
sponge with no event, is a member (Akita Lemma 10.47, the paragraph "Simulation"). -/
theorem openGame30_lawOf {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    (long : 586 ≤ total)
    (fam : (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty))
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (inFamily : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if (model30 (E := E) member).openAcceptedOf blocks fam pubOf proofOf adversaryOf table
          aux hash then (1 : ℝ) else 0) =
      𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen ((pubOf (adversaryOf.eval fs hash)).withOracles fs hash)
            (proofOf (adversaryOf.eval fs hash)) = .verdict .accept
          then (1 : ℝ) else 0) :=
  (model30 (E := E) (Coord := Coord) member).closedGameOf_law (total := total) blocks fam pubOf
    proofOf adversaryOf ⟨zMax, rice, layout⟩ inFamily long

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
  openGame30_lawOf (E := E) (total := total) member blocks pubV layout long
    (Paged.Members.const _ (pubV.withSponge Duplex.empty)) (fun _ => pubV) id (fun _ => rfl)
    adversary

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

/-- The soundness bound of the byte verifier `verifyOpen` for a row of `key30.aks` and an
adversary that gives its statement with its bytes, after its queries (Akita Theorem 10.17 with
Lemma 9.1, Lemma 10.47 and (213), for the adaptive statement of Definition 3.7). The adversary
gives an output `out` with the public input `pubOf out` and the bytes `proofOf out`; each
`pubOf out` is `pubV` with another session and other groups (commitment bytes, points, values),
and with a sponge with no event it is a member of `fam`, whose binding facts (`key_stage`,
`first_page`) are the premises for the statement. With the hypotheses of `verifyOpen_sound30` on
`pubV`: in the recording prover `Model.closedProverOf` of the members, the probability that the
verifier accepts the bytes of the output with its public input and the extractor of
`Key30.Tower.body` of `pubV` returns no output is at most the bound of `verifyOpen_sound30`. The
statement adds no term. -/
theorem verifyOpen_sound30Of {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV) (inside : 586 < total)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fam : (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty))
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (restated : ∀ out, pubV.Restates (pubOf out))
    (inFamily : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    {queries digests : ℕ} (bounded : adversaryOf.Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).openAcceptedOf blocks fam pubOf proofOf adversaryOf table
            aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProverOf blocks fam
              (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
              (openGameOf pubOf proofOf adversaryOf))
            budget table tape = none then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  have hyp : Hyp30 r pubV blocks total :=
    ⟨⟨full, terminalSetup⟩, expanded, root, apart, registered, inside⟩
  exact (model30 (E := E) (Coord := Coord) member).soundOf blocks fam pubOf proofOf adversaryOf
    (bound30_for member pubV) restated hyp ⟨zMax, rice, layout⟩ ⟨zMax, rice, layout⟩ fresh
    inFamily (fun out => hyp.restated (restated out)) sizes three fits bounded positive

/-- `verifyOpen_sound30Of` for the experiment with a uniform table of the sponge and a uniform
digest function: the probability that `verifyOpen` accepts the bytes of the output of the
adversary with its public input is at most the probability, in the recording prover of the
members, that the verifier accepts and the extractor of `Key30.Tower.body` returns an output,
plus the bound of `verifyOpen_sound30`. -/
theorem verifyOpen_sound30Of_real {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV) (inside : 586 < total)
    (sizes : drawBytes30 ≤ C) (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fam : (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty))
    (fresh : ∀ {pub : Public}, fam.member pub → pub.sponge.events = [])
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (restated : ∀ out, pubV.Restates (pubOf out))
    (inFamily : ∀ out, fam.member ((pubOf out).withSponge Duplex.empty))
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    {queries digests : ℕ} (bounded : adversaryOf.Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen ((pubOf (adversaryOf.eval fs hash)).withOracles fs hash)
            (proofOf (adversaryOf.eval fs hash)) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if (model30 (E := E) member).openAcceptedOf blocks fam pubOf proofOf adversaryOf table
            aux hash ∧
          Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProverOf blocks fam
              (fun out => (pubOf out).withSponge Duplex.empty) proofOf aux hash
              (openGameOf pubOf proofOf adversaryOf))
            budget table tape ≠ none then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) := by
  have inhabited : Nonempty Coord := blocks.inhabited
  have hyp : Hyp30 r pubV blocks total :=
    ⟨⟨full, terminalSetup⟩, expanded, root, apart, registered, inside⟩
  exact (model30 (E := E) (Coord := Coord) member).sound_realOf blocks fam pubOf proofOf
    adversaryOf (bound30_for member pubV) restated hyp ⟨zMax, rice, layout⟩ ⟨zMax, rice, layout⟩
    fresh inFamily (fun out => hyp.restated (restated out)) sizes three fits bounded positive

/-- The soundness bound of the byte verifier `verifyOpen`, which reads the setup array of the
public input, for a row of `key30.aks`, under the ideal sponge and the ideal digest (Akita
Theorem 10.17 with Lemma 9.1, Lemma 10.47 and (213)). For `layout30 r`, the statement shape
`root30 r`, the setup facts of the public input and the premise `Registered30` of Akita Lemma
9.1, and each adversary with at most `Q` queries to the sponge and `Q_dig`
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
    (registered : Registered30 r pubV) (inside : 586 < total)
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
          Fintype.card (Bytes 32) :=
  verifyOpen_sound30Of (E := E) (total := total) member blocks pubV layout terminalSetup expanded
    root apart registered inside sizes three fits (Paged.Members.const _ (pubV.withSponge
      Duplex.empty)) (fun same => by rw [same]; rfl) (fun _ => pubV) id
    (fun _ => ⟨pubV.session, pubV.groups, rfl⟩) (fun _ => rfl) adversary bounded positive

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
    (registered : Registered30 r pubV) (inside : 586 < total)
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
            Fintype.card (Bytes 32)) :=
  verifyOpen_sound30Of_real (E := E) (total := total) member blocks pubV layout terminalSetup
    expanded root apart registered inside sizes three fits (Paged.Members.const _
      (pubV.withSponge Duplex.empty)) (fun same => by rw [same]; rfl) (fun _ => pubV) id
    (fun _ => ⟨pubV.session, pubV.groups, rfl⟩) (fun _ => rfl) adversary bounded positive

/-- `verifyOpen_sound30` for the verifier `verifyProof`, which reads its setup from the seed only:
the setup facts are facts of the seed (`Public.sealed`). -/
theorem verifyProof_sound30 {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed) (inside : 586 < total)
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
    terminalSetup expanded root apart registered inside sizes three fits bounded positive

/-- `verifyOpen_sound30_real` for the verifier `verifyProof`, which reads its setup from the seed
only. -/
theorem verifyProof_sound30_real {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
    {full : Array Fq}
    (terminalSetup : pubV.sealed.setupFor pubV.layout.terminal.setupCount = some full)
    (expanded : ∀ ℓ : Fin 7, (pubV.sealed.setupFor (fold30 r ℓ).setupCount).isSome)
    (root : pubV.root = root30 r) (apart : blocks.Apart)
    (registered : Registered30 r pubV.sealed) (inside : 586 < total)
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
    terminalSetup expanded root apart registered inside sizes three fits bounded positive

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
statement. The hypotheses `terminalSetup`, `expanded` and `registered` have no instance here. -/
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
