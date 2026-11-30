import NightstreamFPrime.Spec.Compression.Akita.Replay.Vector30

/-! The one inequality with the Module-SIS term for the byte verifier of a row of `key30.aks`, the
shipped key, in the real experiment: a uniform flat setup vector, a uniform table of the sponge
and a uniform digest function, and the adversary runs with them (Akita revision `d50f700`;
ePrint 2026/1983, revision of 2026-11-23, Theorem 10.46 with (210), Lemma 10.47 with the
paragraph "Simulation", Lemma 9.1 and Lemma 10.20 (i) with (168); `SECURITY_MODEL.md`, `[MSIS]`,
`[KECCAK]`; `Replay/Knowledge30.lean` has `verifyOpen_knowledge30_real`, and
`Replay/Vector30.lean` has `verifyOpen_uniform30` and `verifyOpen_paged30` for the event in the
recording prover).

- `Won30` is the event "`verifyOpen` accepts the bytes of the adversary and the extractor returns
  a first certificate" in the recording prover.
- `broken30_term`: for a uniform flat setup vector, the probability of `Broken30` is the sum over
  the 54 views of the row of `Adv_I(B_I)`.
- `real30_each`: `verifyOpen_knowledge30_real` for the public input of one flat setup vector.
- `verifyOpen_uniform30_real`: the accept probability of the real experiment is at most the
  probability of `Won30`, plus the bound of `verifyOpen_sound30`, plus the sum of `Adv_I(B_I)`.
- `verifyOpen_paged30_real`: the same for the vector of the code of 2048 independent uniform page
  streams, plus 2048 times the chance of a short stream (the term `Δ_setup` of (210)).
- `WonOf30`, `broken30_termOf`, `real30_eachOf`, `verifyOpen_uniform30Of_real`: the same for an
  adversary that gives its statement with its bytes, for members of `model30` for each flat setup
  vector. The forms above are the forms of `Paged.Members.const`.

Lean has no statement on the hardness of an instance and no bound on the running time of an
algorithm. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita

namespace Replay

open scoped BigOperators
open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita.Extract (Prefix Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replayer

attribute [local instance low] Classical.propDecidable

section Experiment

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total N : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : (Fin N → Zq) → Public)
  (adversary : (Fin N → Zq) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The event "`verifyOpen` accepts the bytes of the adversary `adversary flat` for the public
input `(pub flat).withSetup r flat`, and the extractor of `Key30.Tower.body` returns a first
certificate from the recording prover `Model.closedProver` of `model30`", in the experiment of
`Lost30`. `verifyOpen_output30` states what a first certificate is. -/
def Won30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  (model30 (E := E) member).openAccepted blocks ((pub flat).withSetup r flat) (adversary flat)
      table aux hash ∧
    ∃ certificate,
      Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
        ((model30 (E := E) member).closedProver blocks
          (((pub flat).withSetup r flat).withSponge Duplex.empty) aux hash
          (openGame ((pub flat).withSetup r flat) (adversary flat)))
        budget table tape = some (Sum.inl certificate)

section Of

variable (fam : ∀ flat : Fin N → Zq, (model30 (E := E) (Coord := Coord) member).Members
    (((pub flat).withSetup r flat).withSponge Duplex.empty))
  {Out : Type} (pubOf : (Fin N → Zq) → Out → Public) (proofOf : (Fin N → Zq) → Out → ByteArray)
  (adversaryOf : (Fin N → Zq) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)

/-- `Won30` for an adversary that gives its statement with its bytes: the verifier accepts the
bytes of the output of `adversaryOf flat` with its public input in the recording prover of the
members `fam flat`, and the extractor returns a first certificate (`verifyOpen_output30Of`). -/
def WonOf30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  (model30 (E := E) member).openAcceptedOf blocks (fam flat) (pubOf flat) (proofOf flat)
      (adversaryOf flat) table aux hash ∧
    ∃ certificate,
      Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
        ((model30 (E := E) member).closedProverOf blocks (fam flat)
          (fun o => (pubOf flat o).withSponge Duplex.empty) (proofOf flat) aux hash
          (openGameOf (pubOf flat) (proofOf flat) (adversaryOf flat)))
        budget table tape = some (Sum.inl certificate)

/-- `broken30_term` for an adversary that gives its statement with its bytes. -/
theorem broken30_termOf {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice) (apart : blocks.Apart)
    (inside : 586 < total) (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) :
    𝔼 flat : Fin N → Zq, 𝔼 coins : Coins30 E Coord L B C S D total r budget,
        (if BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat
          coins.1 coins.2.1 coins.2.2.1 coins.2.2.2 then (1 : ℝ) else 0) =
      ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
          if (Akita.Setup.embedded (Key30.views_fits member large)
            (openFinderOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf layout apart
              inside large budget) i M coins).isSome then (1 : ℝ) else 0 :=
  Akita.Setup.event_setup (Key30.views r) (Key30.views_fits member large)
    (fun flat (coins : Coins30 E Coord L B C S D total r budget) =>
      BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat coins.1
        coins.2.1 coins.2.2.1 coins.2.2.2)
    fun _ _ broken => broken30_solvedOf layout apart inside large broken

/-- `real30_each` for an adversary that gives its statement with its bytes. -/
theorem real30_eachOf {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fresh : ∀ flat {pub' : Public}, (fam flat).member pub' → pub'.sponge.events = [])
    (restated : ∀ flat out, ((pub flat).withSetup r flat).Restates (pubOf flat out))
    (inFamily : ∀ flat out, (fam flat).member ((pubOf flat out).withSponge Duplex.empty))
    {queries digests : ℕ} (bounded : ∀ flat, (adversaryOf flat).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) (flat : Fin N → Zq) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen ((pubOf flat ((adversaryOf flat).eval fs hash)).withOracles fs hash)
          (proofOf flat ((adversaryOf flat).eval fs hash)) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if WonOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table aux
          hash tape then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
          𝔼 hash : Sponge.Str D → Bytes 32,
          𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
          (if BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat
            table aux hash tape then (1 : ℝ) else 0) := by
  obtain ⟨⟨full, terminalSetup⟩, expanded, registered, -⟩ :=
    withSetup_facts member (pub flat) (layout flat) large flat
  have knowledge := verifyOpen_knowledge30Of_real (E := E) (total := total) member blocks
    ((pub flat).withSetup r flat) (layout flat) terminalSetup expanded (root flat) apart
    registered inside sizes three fits (fam flat) (fresh flat) (pubOf flat) (proofOf flat)
    (restated flat) (inFamily flat) (adversaryOf flat) (bounded flat) positive
  refine knowledge.trans (le_of_eq ?_)
  unfold breakOpen30Of
  refine congrArg₂ (· + ·) (congrArg (· + _) ?_) ?_
  · exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
      Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
        indicator_congr Iff.rfl
  · exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
      Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
        indicator_congr Iff.rfl

/-- `verifyOpen_uniform30_real` for an adversary that gives its statement with its bytes (Akita
Theorem 10.46, (210), with Lemma 10.47, Lemma 9.1 and Lemma 10.20 (i), (168), for the adaptive
statement of Definition 3.7): in the real experiment with a uniform flat setup vector, the
probability that `verifyOpen` accepts the bytes of the output of `adversaryOf flat` with its
public input is at most the probability of `WonOf30`, plus the bound of `verifyOpen_sound30`,
plus the sum over the 54 views `I` of the row of `Adv_I(B_I)` for `openFinderOf30`. The statement
adds no term. -/
theorem verifyOpen_uniform30Of_real {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fresh : ∀ flat {pub' : Public}, (fam flat).member pub' → pub'.sponge.events = [])
    (restated : ∀ flat out, ((pub flat).withSetup r flat).Restates (pubOf flat out))
    (inFamily : ∀ flat out, (fam flat).member ((pubOf flat out).withSponge Duplex.empty))
    {queries digests : ℕ} (bounded : ∀ flat, (adversaryOf flat).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 fs : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen ((pubOf flat ((adversaryOf flat).eval fs hash)).withOracles fs hash)
          (proofOf flat ((adversaryOf flat).eval fs hash)) = .verdict .accept
          then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq, 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if WonOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table aux
          hash tape then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
            if (Akita.Setup.embedded (Key30.views_fits member large)
              (openFinderOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf layout
                apart inside large budget) i M coins).isSome then (1 : ℝ) else 0 := by
  refine le_trans (Finset.expect_le_expect fun flat _ => real30_eachOf (E := E) member blocks pub
    fam pubOf proofOf adversaryOf layout root apart inside large sizes three fits fresh restated
    inFamily bounded positive flat) (le_of_eq ?_)
  rw [Finset.expect_add_distrib, Finset.expect_add_distrib,
    Finset.expect_const Finset.univ_nonempty]
  refine congrArg (_ + ·) (Eq.trans ?_
    (broken30_termOf (E := E) member blocks pub fam pubOf proofOf adversaryOf layout apart inside
      large budget))
  exact Finset.expect_congr rfl fun flat _ => expect_four fun table aux hash tape =>
    if BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table aux
      hash tape then (1 : ℝ) else 0

end Of

/-- The Module-SIS term of Akita Theorem 10.46, (210), for the byte verifier of a row of
`key30.aks` (Akita Lemma 10.20 (i), (168), with equality): for a uniform flat setup vector and
uniform coins that are independent of it, the probability of `Broken30` is the sum over the 54
views `I` of the row of `Adv_I(B_I)`, the probability that `Setup.embedded` of `openFinder30`
returns a solution of Module-SIS for a uniform matrix of the view. -/
theorem broken30_term {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice) (apart : blocks.Apart)
    (inside : 586 < total) (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) :
    𝔼 flat : Fin N → Zq, 𝔼 coins : Coins30 E Coord L B C S D total r budget,
        (if Broken30 (E := E) member blocks pub adversary budget flat coins.1 coins.2.1
          coins.2.2.1 coins.2.2.2 then (1 : ℝ) else 0) =
      ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
          (Rq ((Key30.views r).get i).degree),
        𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
          if (Akita.Setup.embedded (Key30.views_fits member large)
            (openFinder30 (E := E) member blocks pub adversary layout apart inside large
              budget) i M coins).isSome then (1 : ℝ) else 0 :=
  broken30_termOf (E := E) member blocks pub (fun flat => Paged.Members.const _
    (((pub flat).withSetup r flat).withSponge Duplex.empty)) (fun flat _ =>
      (pub flat).withSetup r flat) (fun _ => id) adversary layout apart inside large budget

/-- `verifyOpen_knowledge30_real` for the public input `(pub flat).withSetup r flat` of one flat
setup vector, with the events `Won30` and `Broken30`. -/
theorem real30_each {zMax rice : ℕ} (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) (flat : Fin N → Zq) :
    𝔼 fs : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (((pub flat).withSetup r flat).withOracles fs hash)
          ((adversary flat).eval fs hash) = .verdict .accept then (1 : ℝ) else 0) ≤
      (𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Won30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
          𝔼 hash : Sponge.Str D → Bytes 32,
          𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
          (if Broken30 (E := E) member blocks pub adversary budget flat table aux hash tape
            then (1 : ℝ) else 0) :=
  real30_eachOf (E := E) member blocks pub (fun flat => Paged.Members.const _
    (((pub flat).withSetup r flat).withSponge Duplex.empty)) (fun flat _ =>
      (pub flat).withSetup r flat) (fun _ => id) adversary layout root apart inside large sizes
    three fits (fun _ _ same => by rw [same]; rfl) (fun flat _ => ⟨_, _, rfl⟩)
    (fun _ _ => rfl) bounded positive flat

/-- The one inequality for the byte verifier of a row of `key30.aks` with the Module-SIS term, in
the real experiment with a uniform flat setup vector (Akita Theorem 10.46, (210), with Lemma
10.47, Lemma 9.1 and Lemma 10.20 (i), (168)). The experiment: `flat` is a uniform vector of `N`
cells, `2^23 ≤ N`; the table `fs` of the sponge and the digest function `hash` are uniform and
independent of `flat`; the public input is `(pub flat).withSetup r flat` with the sponge of `fs`
and the digest of `hash`; the adversary `adversary flat` reads the setup and runs with the two
oracles, with at most `Q` queries to the sponge and `Q_dig` queries to the digest oracle. The
probability that `verifyOpen` accepts the bytes of the adversary is at most the probability of
`Won30` (in the recording prover, the verifier accepts and the extractor of `Key30.Tower.body`
returns a first certificate: a certified decommitment, `verifyOpen_output30`), plus the bound of
`verifyOpen_sound30`, plus the sum over the 54 views `I` of the row of `Adv_I(B_I)`.
`openFinder30` is a function with no running time, and Lean has no statement on the hardness of
an instance. -/
theorem verifyOpen_uniform30_real {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 fs : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (((pub flat).withSetup r flat).withOracles fs hash)
          ((adversary flat).eval fs hash) = .verdict .accept then (1 : ℝ) else 0) ≤
      (𝔼 flat : Fin N → Zq, 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Won30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) × Coins30 E Coord L B C S D total r budget,
            if (Akita.Setup.embedded (Key30.views_fits member large)
              (openFinder30 (E := E) member blocks pub adversary layout apart inside large
                budget) i M coins).isSome then (1 : ℝ) else 0 :=
  verifyOpen_uniform30Of_real (E := E) member blocks pub (fun flat => Paged.Members.const _
    (((pub flat).withSetup r flat).withSponge Duplex.empty)) (fun flat _ =>
      (pub flat).withSetup r flat) (fun _ => id) adversary layout root apart inside
    large sizes three fits (fun _ _ same => by rw [same]; rfl) (fun flat _ => ⟨_, _, rfl⟩)
    (fun _ _ => rfl) bounded positive

end Experiment

section Pages

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total count : ℕ}
  {r : Key30.Row} (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord)
  (pub : (Fin (2048 * Setup.pageSize) → Zq) → Public)
  (adversary : (Fin (2048 * Setup.pageSize) → Zq) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- The one inequality for the byte verifier of a row of `key30.aks` with the Module-SIS term and
the term `Δ_setup`, in the real experiment with the page expansion of the code (Akita Theorem
10.46, (210)). The flat setup vector is `paged streams` for 2048 independent uniform streams of
`count ≥ 4096` words of 64 bits, one for each page, with the exact rejection of the code; the
table of the sponge and the digest function are uniform and independent of the streams; the
statement and the adversary are functions of the vector, and the adversary runs with the two
oracles. The probability that `verifyOpen` accepts the bytes of the adversary is at most the
probability of `Won30` at `paged streams`, plus the bound of `verifyOpen_sound30`, plus the sum
over the 54 views of the row of `Adv_I(B_I)` for a uniform vector, plus
`2048·C(count, r)·(59/2^64)^r`, `r = count − 4096 + 1`. The streams are uniform: Lean has no
ideal model of the stream function of the code here. -/
theorem verifyOpen_paged30_real {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (enough : Setup.pageSize ≤ count) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word, 𝔼 fs : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        (if verifyOpen (((pub (paged streams)).withSetup r (paged streams)).withOracles fs hash)
          ((adversary (paged streams)).eval fs hash) = .verdict .accept then (1 : ℝ) else 0) ≤
      (𝔼 streams : Fin 2048 → Fin count → Word, 𝔼 table : Addr → Reply,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Won30 (E := E) member blocks pub adversary budget (paged streams) table aux hash
          tape then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows)
            (Fin ((Key30.views r).get i).cols) (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin (2048 * Setup.pageSize) → Zq) ×
              Coins30 E Coord L B C S D total r budget,
            if (Akita.Setup.embedded (Key30.views_fits member pages30_large)
              (openFinder30 (E := E) member blocks pub adversary layout apart inside
                pages30_large budget) i M coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  have step := paged_expect_le (pages := 2048) (count := count)
    (Aux := Coins30 E Coord L B C S D total r budget) enough
    fun flat coins => Broken30 (E := E) member blocks pub adversary budget flat coins.1 coins.2.1
      coins.2.2.1 coins.2.2.2
  rw [broken30_term (E := E) member blocks pub adversary layout apart inside pages30_large
    budget] at step
  refine le_trans (Finset.expect_le_expect fun streams _ => real30_each (E := E) member blocks
    pub adversary layout root apart inside pages30_large sizes three fits bounded positive
    (paged streams)) ?_
  rw [Finset.expect_add_distrib, Finset.expect_add_distrib,
    Finset.expect_const Finset.univ_nonempty]
  refine le_trans (add_le_add (le_refl _) (le_trans (le_of_eq ?_) step))
    (le_of_eq (add_assoc _ _ _).symm)
  exact Finset.expect_congr rfl fun streams _ => expect_four fun table aux hash tape =>
    if Broken30 (E := E) member blocks pub adversary budget (paged streams) table aux hash tape
      then (1 : ℝ) else 0

end Pages

end Replay

end NightstreamFPrime.Spec.Compression.Akita
