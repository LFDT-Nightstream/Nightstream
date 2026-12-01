import NightstreamFPrime.Spec.Compression.Akita.Replay.Streams30

/-! One inequality with the Module-SIS term for the byte verifier of a row of `key30.aks`, the
shipped key, on a uniform flat setup vector (Akita revision `d50f700`,
`akita-types/src/proof/setup.rs`; ePrint 2026/1983, revision of 2026-11-23, Theorem 10.46 with
(210), Lemma 9.1, Lemma 10.20 (i) with (168), and Section 4.3 with (35) and (36);
`SECURITY_MODEL.md`, `[MSIS]`; `Replay/Knowledge30.lean` has `verifyOpen_knowledge30`,
`Replay/Break30.lean` has `tower30_solved`, and `Replay/Streams30.lean` has `streams_of_each`).

- `wordsOf`, `payloadWords`, `payloadOf_words`: the words of a payload, a right inverse of
  `payloadOf`.
- `setupRows30 r pub` is the commitment rows that the Lean commitment algorithm `commit` gives
  for the setup prefix of `pub`: the honest preprocessing of Akita Lemma 9.1.
  `Public.registered` puts them in the public input, and `registered30` is `Registered30`.
- `Public.withSetup pub r flat` is the public input of the experiment for the flat setup vector
  `flat`: the setup array is `flat`, and the setup rows are `setupRows30`. `withSetup_facts`: the
  setup hypotheses of `verifyOpen_sound30`, `Registered30` and `Coherent30` are theorems for it.
- `Coins30` is the type of the coins of the experiment that are independent of the flat setup
  vector.
- `Lost30` is the event "`verifyOpen` accepts the bytes of the adversary and the extractor
  returns no first certificate", and `Broken30` is the event "the extractor returns a witness of
  `R_bind`". `broken30_solved`: `Broken30` gives a solution of Module-SIS for a view of `flat`.
- `openFinder30` is the algorithm `B` of Akita Lemma 10.20 from the adversary.
- `verifyOpen_uniform30`: for a uniform flat setup vector, the probability of `Lost30` is at most
  the bound of `verifyOpen_sound30` plus the sum over the 54 views of the row of `Adv_I(B_I)`.
- `verifyOpen_paged30`: the same for the vector of the code of 2048 independent uniform page
  streams that the statement and the adversary read, plus 2048 times the chance of a short stream
  (the term `Δ_setup` of (210)). `openStreamsFinder30` is its algorithm `B`.
- `uniform30_guard`: the hypotheses on the public input hold for a public input whose statement
  passes the checks `Public.shaped` of the verifier.
- `LostOf30`, `BrokenOf30`, `broken30_solvedOf`, `openFinderOf30`, `verifyOpen_uniform30Of`: the
  same for an adversary that gives its statement with its bytes, for members of `model30` for
  each flat setup vector (`verifyOpen_sound30Of`). The forms above are the forms of
  `Paged.Members.const`.

Lean has no statement on the hardness of an instance and no bound on the running time of an
algorithm. The flat setup vector is uniform, or the rejection of uniform streams: Lean has no
ideal model of the SHAKE256 page streams of the code here. `Replay/Seed30.lean` has the link to
the seed, and `Replay/Real30.lean` has the real experiment. -/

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

section Words

variable {d count : ℕ} [NeZero d]

/-- The coefficient at the place `i` of the words of the ring elements `rows`: the coefficient
`i % d` of the element `i / d`. -/
noncomputable def wordAt (rows : Fin count → Rq d) (i : ℕ) : Zq :=
  if inside : i / d < count then coeff (rows ⟨i / d, inside⟩) (i % d) else 0

/-- The words of `count` ring elements of degree `d`: the `d` coefficients of each element, in
the order of the elements. -/
noncomputable def wordsOf (rows : Fin count → Rq d) : Array Fq :=
  Array.ofFn fun i : Fin (count * d) => Fq.ofNat (wordAt rows i).val

theorem wordAt_row (rows : Fin count → Rq d) (j : Fin count) {k : ℕ} (small : k < d) :
    wordAt rows (d * j + k) = coeff (rows j) k := by
  have quotient : (d * j + k) / d = j := by
    rw [Nat.mul_add_div (NeZero.pos d), Nat.div_eq_of_lt small, Nat.add_zero]
  have rest : (d * j + k) % d = k := by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt small]
  unfold wordAt
  rw [dite_eq_left (by rw [quotient]; exact j.isLt), rest]
  exact congrArg (fun x => coeff (rows x) k) (Fin.ext quotient)

/-- The ring element `j` of the words of `rows` is `rows j`. -/
theorem ringOf_wordsOf (rows : Fin count → Rq d) (j : Fin count) :
    ringOf d (wordsOf rows) j = rows j := by
  refine ext_coeff fun k small => ?_
  have next : d * ((j : ℕ) + 1) = d * j + d := Nat.mul_add_one _ _
  have step : d * ((j : ℕ) + 1) ≤ count * d :=
    (Nat.mul_le_mul_left d (Nat.succ_le_of_lt j.isLt)).trans_eq (Nat.mul_comm _ _)
  have inside : d * j + k < count * d := by omega
  unfold ringOf
  rw [coeff_ofCoeffs _ small, ← wordAt_row rows j small]
  unfold chunk wordsOf
  simp only [List.getD_eq_getElem?_getD, Array.getElem?_toList, Array.getElem?_extract,
    Array.size_ofFn, Array.getElem?_ofFn]
  rw [ite_eq_left (by omega), dite_eq_left inside, Option.getD_some, Fq.toZq_ofNat,
    ZMod.natCast_zmod_val]

end Words

section Payload

/-- The words of a payload: the coefficients of its ring elements. -/
noncomputable def payloadWords : (chain : Option ChainShape) → (d count : ℕ) → [NeZero d] →
    Payload d count chain → Array Fq
  | none, _, _, _, rows => wordsOf rows
  | some _, _, _, _, rows => wordsOf rows

/-- `payloadWords` is a right inverse of `payloadOf`. -/
theorem payloadOf_words : ∀ (chain : Option ChainShape) (d count : ℕ) [NeZero d]
    (rows : Payload d count chain), payloadOf chain d count (payloadWords chain d count rows) = rows
  | none, _, _, _, rows => funext fun j => ringOf_wordsOf rows j
  | some _, _, _, _, rows => funext fun j => ringOf_wordsOf rows j

end Payload

section Registered

/-- The commitment rows of the verifier setup that the Lean commitment algorithm `commit` gives
for the setup prefix `flat30` of the public input, under the key of the group 0 of level 1 of the
replay: the honest preprocessing of Akita Lemma 9.1. -/
noncomputable def setupRows30 (r : Key30.Row) (pub : Public) : Array Fq :=
  payloadWords ((Key30.level₁ r).shape 0).chain _ _
    (commit (Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape 0)) (flat30 pub)).1

/-- The payload of `setupRows30` is the commitment of the Lean commitment algorithm. -/
theorem payloadOf_setupRows30 (r : Key30.Row) (pub : Public) :
    payloadOf ((Key30.level₁ r).shape 0).chain _ _ (setupRows30 r pub) =
      (commit (Key.ofSetup (flatOf (setup30 r pub 1)) ((Key30.level₁ r).shape 0))
        (flat30 pub)).1 :=
  payloadOf_words _ _ _ _

attribute [irreducible] setupRows30

/-- The public input with the commitment rows `setupRows30` of its setup prefix. -/
noncomputable def Public.registered (pub : Public) (r : Key30.Row) : Public :=
  { pub with setupRows := setupRows30 r pub }

/-- The premise `Registered30` of Akita Lemma 9.1 holds for the public input with the commitment
rows of the Lean commitment algorithm. -/
theorem registered30 (r : Key30.Row) (pub : Public) : Registered30 r (pub.registered r) :=
  payloadOf_setupRows30 r pub

end Registered

section Setup

variable {N : ℕ} {r : Key30.Row}

/-- The public input of the experiment for the flat setup vector `flat`: the setup array is
`flat` (`Public.withVector`), and the commitment rows of the verifier setup are the rows
`setupRows30` of the Lean commitment algorithm for the setup prefix of `flat`
(`Public.registered`). The fields `setup` and `setupRows` of `pub` are not read. For a layout of
the row and `2^23 ≤ N`, the replay does not read the seed of `pub`. -/
noncomputable def Public.withSetup (pub : Public) (r : Key30.Row) (flat : Fin N → Zq) : Public :=
  (pub.withVector flat).registered r

/-- `Public.withSetup` keeps the layout and the statement shape. -/
theorem withSetup_kept {N : ℕ} {r : Key30.Row} (pub : Public) (flat : Fin N → Zq) :
    (pub.withSetup r flat).layout = pub.layout ∧ (pub.withSetup r flat).root = pub.root :=
  ⟨rfl, rfl⟩

/-- The setup hypotheses of `verifyOpen_sound30`, the premise `Registered30` of Akita Lemma 9.1
and `Coherent30` hold for the public input `pub.withSetup r flat` of a layout of the row, for
each flat setup vector of `2^23` cells or more. -/
theorem withSetup_facts (member : r ∈ Key30.rows) (pub : Public) {zMax rice : ℕ}
    (layout : pub.layout = layout30 r zMax rice) (large : 2 ^ Key30.setupVars ≤ N)
    (flat : Fin N → Zq) :
    (∃ full, (pub.withSetup r flat).setupFor (pub.withSetup r flat).layout.terminal.setupCount =
      some full) ∧
      (∀ ℓ : Fin 7, ((pub.withSetup r flat).setupFor (fold30 r ℓ).setupCount).isSome) ∧
      Registered30 r (pub.withSetup r flat) ∧ Coherent30 r (pub.withSetup r flat) := by
  have wide : 2 ^ Key30.setupVars ≤ (pub.withSetup r flat).setup.size :=
    large.trans_eq (size_withVector pub flat).symm
  have last : (pub.withSetup r flat).layout.terminal.setupCount = 131072 := by
    show pub.layout.terminal.setupCount = 131072
    rw [layout, terminal30_reach]
  refine ⟨⟨_, Public.setupFor_of_le _ ?_⟩, fun ℓ => ?_, registered30 r _,
    coherent30_of_setup member (pub.withSetup r flat) layout wide⟩
  · rw [last]
    exact le_trans (by decide) wide
  · rw [Public.setupFor_of_le _
      ((fold30_reach r member ℓ).trans_le ((reach30_le ℓ).trans wide))]
    rfl

end Setup

section Four

variable {T A H P : Type} [Fintype T] [Fintype A] [Fintype H] [Fintype P]

/-- Four expectations are one expectation over the product. -/
theorem expect_four (f : T → A → H → P → ℝ) :
    𝔼 t, 𝔼 a, 𝔼 h, 𝔼 p, f t a h p = 𝔼 x : T × A × H × P, f x.1 x.2.1 x.2.2.1 x.2.2.2 := by
  simp only [← Finset.univ_product_univ, Finset.expect_product]

end Four

section Experiment

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total N : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pub : (Fin N → Zq) → Public)
  (adversary : (Fin N → Zq) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

variable (E Coord L B C S D total r) in
/-- The coins of the experiment that are independent of the flat setup vector: the table of the
recording prover, the function `aux`, the digest function and the tape of the extractor. -/
def Coins30 (budget : ℕ) : Type :=
  (Addr → Reply) × (Sponge.Base L B C → Sponge.Y S C) × (Sponge.Str D → Bytes 32) ×
    Tape Addr (Option Coord) (CodeSlot E) budget total

noncomputable instance (budget : ℕ) : Fintype (Coins30 E Coord L B C S D total r budget) :=
  @instFintypeProd _ _ inferInstance
    (@instFintypeProd _ _ inferInstance (@instFintypeProd _ _ inferInstance inferInstance))

/-- The event of the inequality for the flat setup vector `flat`, in the recording prover with
the table `table`, the function `aux`, the digest function `hash` and the tape `tape`: the
verifier `verifyOpen` accepts the bytes of the adversary `adversary flat` for the public input
`(pub flat).withSetup r flat`, and the extractor of `Key30.Tower.body` returns no first
certificate from the recording prover `Model.closedProver` of `model30`. -/
def Lost30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  (model30 (E := E) member).openAccepted blocks ((pub flat).withSetup r flat) (adversary flat)
      table aux hash ∧
    ¬ ∃ certificate,
      Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
        ((model30 (E := E) member).closedProver blocks
          (((pub flat).withSetup r flat).withSponge Duplex.empty) aux hash
          (openGame ((pub flat).withSetup r flat) (adversary flat)))
        budget table tape = some (Sum.inl certificate)

/-- The event "the extractor of `Key30.Tower.body` returns a witness of `R_bind`" for the flat
setup vector `flat`, in the experiment of `Lost30`. -/
def Broken30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  ∃ broken,
    Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
      ((model30 (E := E) member).closedProver blocks
        (((pub flat).withSetup r flat).withSponge Duplex.empty) aux hash
        (openGame ((pub flat).withSetup r flat) (adversary flat)))
      budget table tape = some (Sum.inr broken)

variable {member blocks pub adversary} in
/-- `Broken30` gives a solution of Module-SIS for the view `M_I(flat)` of the flat setup vector
itself of one of the 54 instances of `Key30.views r` (Akita Lemma 10.20 with (35)). -/
theorem broken30_solved {zMax rice : ℕ} (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) {budget : ℕ} {flat : Fin N → Zq} {table : Addr → Reply}
    {aux : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32}
    {tape : Tape Addr (Option Coord) (CodeSlot E) budget total}
    (broken : Broken30 (E := E) member blocks pub adversary budget flat table aux hash tape) :
    Akita.Setup.Solved (Key30.views r) flat := by
  obtain ⟨witness, result⟩ := broken
  exact Akita.Setup.Solved.congr _
    (fun I listed => Akita.Setup.view_congr I fun _ small =>
      cell_withVector member (pub flat) large flat
        (lt_of_lt_of_le small ((Key30.views_fit r member).1 I listed)))
    (tower30_solved member blocks ((pub flat).withSetup r flat) apart inside
      (withSetup_facts member (pub flat) (layout flat) large flat).2.2.2 _ budget table tape
      result)

/-- The algorithm `B` of Akita Lemma 10.20 for the byte verifier of a row of `key30.aks`, built
from the adversary. Its inputs are the flat setup vector `flat` and the coins of the experiment:
the table, the function `aux`, the digest function and the tape of the extractor. It runs the
extractor of `Key30.Tower.body` on the recording prover of the adversary `adversary flat`. When
the extractor returns a witness of `R_bind` (`Broken30`), it returns an instance of
`Key30.views r` and a solution of Module-SIS for its view of `flat` (`broken30_solved`). It is a
function with no running time. -/
noncomputable def openFinder30 {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice) (apart : blocks.Apart)
    (inside : 586 < total) (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) :
    Akita.Setup.Finder (Key30.views r).get N
      (Coins30 E Coord L B C S D total r budget) :=
  Akita.Setup.finderOf (Key30.views r)
    (fun flat coins => Broken30 (E := E) member blocks pub adversary budget flat coins.1
      coins.2.1 coins.2.2.1 coins.2.2.2)
    fun _ _ broken => broken30_solved layout apart inside large broken

section Of

variable (fam : ∀ flat : Fin N → Zq, (model30 (E := E) (Coord := Coord) member).Members
    (((pub flat).withSetup r flat).withSponge Duplex.empty))
  {Out : Type} (pubOf : (Fin N → Zq) → Out → Public) (proofOf : (Fin N → Zq) → Out → ByteArray)
  (adversaryOf : (Fin N → Zq) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)

/-- `Lost30` for an adversary that gives its statement with its bytes: the verifier `verifyOpen`
accepts the bytes of the output of `adversaryOf flat` with its public input, in the recording
prover `Model.closedProverOf` of the members `fam flat`, and the extractor of `Key30.Tower.body`
of `(pub flat).withSetup r flat` returns no first certificate. -/
def LostOf30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  (model30 (E := E) member).openAcceptedOf blocks (fam flat) (pubOf flat) (proofOf flat)
      (adversaryOf flat) table aux hash ∧
    ¬ ∃ certificate,
      Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
        ((model30 (E := E) member).closedProverOf blocks (fam flat)
          (fun o => (pubOf flat o).withSponge Duplex.empty) (proofOf flat) aux hash
          (openGameOf (pubOf flat) (proofOf flat) (adversaryOf flat)))
        budget table tape = some (Sum.inl certificate)

/-- `Broken30` for an adversary that gives its statement with its bytes. -/
def BrokenOf30 (budget : ℕ) (flat : Fin N → Zq) (table : Addr → Reply)
    (aux : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32)
    (tape : Tape Addr (Option Coord) (CodeSlot E) budget total) : Prop :=
  ∃ broken,
    Checkpoint.extract (blocks.body (E := E) member ((pub flat).withSetup r flat) total)
      ((model30 (E := E) member).closedProverOf blocks (fam flat)
        (fun o => (pubOf flat o).withSponge Duplex.empty) (proofOf flat) aux hash
        (openGameOf (pubOf flat) (proofOf flat) (adversaryOf flat)))
      budget table tape = some (Sum.inr broken)

variable {member blocks pub fam pubOf proofOf adversaryOf} in
/-- `BrokenOf30` gives a solution of Module-SIS for the view `M_I(flat)` of the flat setup vector
itself of one of the 54 instances of `Key30.views r` (Akita Lemma 10.20 with (35)). -/
theorem broken30_solvedOf {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) {budget : ℕ} {flat : Fin N → Zq} {table : Addr → Reply}
    {aux : Sponge.Base L B C → Sponge.Y S C} {hash : Sponge.Str D → Bytes 32}
    {tape : Tape Addr (Option Coord) (CodeSlot E) budget total}
    (broken : BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat
      table aux hash tape) :
    Akita.Setup.Solved (Key30.views r) flat := by
  obtain ⟨witness, result⟩ := broken
  exact Akita.Setup.Solved.congr _
    (fun I listed => Akita.Setup.view_congr I fun _ small =>
      cell_withVector member (pub flat) large flat
        (lt_of_lt_of_le small ((Key30.views_fit r member).1 I listed)))
    (tower30_solved member blocks ((pub flat).withSetup r flat) apart inside
      (withSetup_facts member (pub flat) (layout flat) large flat).2.2.2 _ budget table tape
      result)

/-- `openFinder30` for an adversary that gives its statement with its bytes: the algorithm `B`
of Akita Lemma 10.20 that runs the extractor of `Key30.Tower.body` on the recording prover of the
members. It is a function with no running time. -/
noncomputable def openFinderOf30 {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice) (apart : blocks.Apart)
    (inside : 586 < total) (large : 2 ^ Key30.setupVars ≤ N) (budget : ℕ) :
    Akita.Setup.Finder (Key30.views r).get N
      (Coins30 E Coord L B C S D total r budget) :=
  Akita.Setup.finderOf (Key30.views r)
    (fun flat coins => BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget
      flat coins.1 coins.2.1 coins.2.2.1 coins.2.2.2)
    fun _ _ broken => broken30_solvedOf layout apart inside large broken

/-- The inequality of `verifyOpen_uniform30Of` for one flat setup vector, with the event
`BrokenOf30` in place of the Module-SIS term. -/
theorem lost30_eachOf {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fresh : ∀ flat {pub' : Public}, (fam flat).member pub' → pub'.sponge.events = [])
    (restated : ∀ flat out, ((pub flat).withSetup r flat).Restates (pubOf flat out))
    (inFamily : ∀ flat out, (fam flat).member ((pubOf flat out).withSponge Duplex.empty))
    {queries digests : ℕ} (bounded : ∀ flat, (adversaryOf flat).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) (flat : Fin N → Zq) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
      𝔼 hash : Sponge.Str D → Bytes 32,
      𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
      (if LostOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table
        aux hash tape then (1 : ℝ) else 0) ≤
    ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
        ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
          (1 / (fieldModulus : ℝ) ^ 2)) +
      ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
      (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
        Fintype.card (Bytes 32) +
      𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat
          table aux hash tape then (1 : ℝ) else 0) := by
  obtain ⟨⟨full, terminalSetup⟩, expanded, registered, -⟩ :=
    withSetup_facts member (pub flat) (layout flat) large flat
  have knowledge := verifyOpen_knowledge30Of (E := E) (total := total) member blocks
    ((pub flat).withSetup r flat) (layout flat) terminalSetup expanded (root flat) apart
    registered inside sizes three fits (fam flat) (fresh flat) (pubOf flat) (proofOf flat)
    (restated flat) (inFamily flat) (adversaryOf flat) (bounded flat) positive
  refine le_trans (le_of_eq ?_) (knowledge.trans (le_of_eq (congrArg _ ?_)))
  · exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
      Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
        indicator_congr Iff.rfl
  · unfold breakOpen30Of
    exact Finset.expect_congr rfl fun table _ => Finset.expect_congr rfl fun aux _ =>
      Finset.expect_congr rfl fun hash _ => Finset.expect_congr rfl fun tape _ =>
        indicator_congr Iff.rfl

/-- `verifyOpen_uniform30` for an adversary that gives its statement with its bytes (Akita Theorem
10.46, (210), with Lemma 9.1 and Lemma 10.20 (i), (168), for the adaptive statement of
Definition 3.7). For each flat setup vector `flat`, the adversary `adversaryOf flat` gives an
output with a public input that restates `(pub flat).withSetup r flat` in the session and the
groups and that, with a sponge with no event, is a member of `fam flat`. The probability of
`LostOf30` is at most the bound of `verifyOpen_sound30` plus the sum over the 54 views `I` of the
row of `Adv_I(B_I)` for `openFinderOf30`. The statement adds no term. -/
theorem verifyOpen_uniform30Of {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D)
    (fresh : ∀ flat {pub' : Public}, (fam flat).member pub' → pub'.sponge.events = [])
    (restated : ∀ flat out, ((pub flat).withSetup r flat).Restates (pubOf flat out))
    (inFamily : ∀ flat out, (fam flat).member ((pubOf flat out).withSponge Duplex.empty))
    {queries digests : ℕ} (bounded : ∀ flat, (adversaryOf flat).Bound queries digests)
    {budget : ℕ} (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if LostOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table aux
          hash tape then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) ×
              Coins30 E Coord L B C S D total r budget,
            if (Akita.Setup.embedded (Key30.views_fits member large)
              (openFinderOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf layout apart
                inside large budget) i M coins).isSome then (1 : ℝ) else 0 := by
  have term := Akita.Setup.event_setup (Key30.views r) (Key30.views_fits member large)
    (fun flat (coins : Coins30 E Coord L B C S D total r budget) =>
      BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat coins.1
        coins.2.1 coins.2.2.1 coins.2.2.2)
    fun _ _ broken => broken30_solvedOf layout apart inside large broken
  refine le_trans (Finset.expect_le_expect fun flat _ => lost30_eachOf (E := E) member blocks pub
    fam pubOf proofOf adversaryOf layout root apart inside large sizes three fits fresh restated
    inFamily bounded positive flat) ?_
  rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
  refine add_le_add (le_refl _) (le_of_eq (Eq.trans ?_ term))
  exact Finset.expect_congr rfl fun flat _ => expect_four fun table aux hash tape =>
    if BrokenOf30 (E := E) member blocks pub fam pubOf proofOf adversaryOf budget flat table aux
      hash tape then (1 : ℝ) else 0

end Of

/-- The one inequality for the byte verifier of a row of `key30.aks` with the Module-SIS term,
for a uniform flat setup vector (Akita Theorem 10.46, (210), with Lemma 9.1 and Lemma 10.20 (i),
(168)). The experiment: `flat` is a uniform vector of `N` cells, `2^23 ≤ N`. The public input is
`(pub flat).withSetup r flat`: the verifier `verifyOpen` reads its setup from `flat`, and the
commitment rows of the verifier setup are the rows of the Lean commitment algorithm for the setup
prefix of `flat` (honest preprocessing). The statement `pub flat` and the adversary
`adversary flat` are functions of `flat`: the adversary can read the setup. `pub flat` has the
layout of the row and the statement shape `root30 r`, and `adversary flat` has at most `Q`
queries to the sponge and `Q_dig` queries to the digest oracle. The table, the function `aux`,
the digest function and the tape of the extractor are uniform and independent of `flat`. The
probability of `Lost30` (the verifier accepts and the extractor returns no first certificate) is
at most the bound of `verifyOpen_sound30` plus the sum over the 54 views `I` of the row of
`Adv_I(B_I)`: the probability that `Setup.embedded` of `openFinder30` returns a solution of
Module-SIS for a uniform matrix of the view. `verifyOpen_output30` states what a first
certificate is. `openFinder30` is a function with no running time,
and Lean has no statement on the hardness of an instance. -/
theorem verifyOpen_uniform30 {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 flat : Fin N → Zq, 𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Lost30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        ∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows) (Fin ((Key30.views r).get i).cols)
            (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin N → Zq) ×
              Coins30 E Coord L B C S D total r budget,
            if (Akita.Setup.embedded (Key30.views_fits member large)
              (openFinder30 (E := E) member blocks pub adversary layout apart inside large
                budget) i M coins).isSome then (1 : ℝ) else 0 :=
  verifyOpen_uniform30Of (E := E) member blocks pub (fun flat => Paged.Members.const _
    (((pub flat).withSetup r flat).withSponge Duplex.empty))
    (fun flat _ => (pub flat).withSetup r flat) (fun _ => id) adversary layout root apart inside
    large sizes three fits
    (fun _ _ same => by rw [same]; rfl) (fun flat _ => ⟨_, _, rfl⟩) (fun _ _ => rfl) bounded
    positive

/-- The inequality of `verifyOpen_uniform30` for one flat setup vector, with the event `Broken30` in
place of the Module-SIS term. -/
theorem lost30_each {zMax rice : ℕ}
    (layout : ∀ flat, (pub flat).layout = layout30 r zMax rice)
    (root : ∀ flat, (pub flat).root = root30 r) (apart : blocks.Apart) (inside : 586 < total)
    (large : 2 ^ Key30.setupVars ≤ N) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ flat, (adversary flat).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) (flat : Fin N → Zq) :
    𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
        𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Lost30 (E := E) member blocks pub adversary budget flat table aux hash tape
          then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
          𝔼 hash : Sponge.Str D → Bytes 32,
          𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
          (if Broken30 (E := E) member blocks pub adversary budget flat table aux hash tape
            then (1 : ℝ) else 0) :=
  lost30_eachOf (E := E) member blocks pub (fun flat => Paged.Members.const _
    (((pub flat).withSetup r flat).withSponge Duplex.empty)) (fun flat _ =>
      (pub flat).withSetup r flat) (fun _ => id) adversary layout root apart inside large sizes
    three fits (fun _ _ same => by rw [same]; rfl) (fun flat _ => ⟨_, _, rfl⟩)
    (fun _ _ => rfl) bounded positive flat

end Experiment

section Pages

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total count : ℕ}
  {r : Key30.Row} (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord)
  (pub : (Fin 2048 → Fin count → Word) → Public)
  (adversary : (Fin 2048 → Fin count → Word) →
    Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

/-- `openFinder30` for a statement and an adversary that read the page streams: the algorithm `B` of
Akita Lemma 10.20 for the byte verifier of a row of `key30.aks`. Its coins are an index of the
streams of the vector and the coins of the experiment. It is a function with no running time. -/
noncomputable def openStreamsFinder30 {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice) (apart : blocks.Apart)
    (inside : 586 < total) (budget : ℕ) :
    Akita.Setup.Finder (Key30.views r).get (2048 * Setup.pageSize)
      (StreamIndex count 2048 × Coins30 E Coord L B C S D total r budget) :=
  streamsFinder (Key30.views r)
    (fun streams (coins : Coins30 E Coord L B C S D total r budget) =>
      Broken30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams) budget
        (paged streams) coins.1 coins.2.1 coins.2.2.1 coins.2.2.2)
    fun streams _ broken => broken30_solved (fun _ => layout streams) apart inside pages30_large
      broken

/-- The one inequality for the byte verifier of a row of `key30.aks` with the Module-SIS term and
the term `Δ_setup`, for the page expansion of the code (Akita Theorem 10.46, (210), with the
paragraph "Setup" of the proof of Theorem 10.45). The flat setup vector is `paged streams` for 2048
independent uniform streams of `count ≥ 4096` words of 64 bits, one for each page, with the exact
rejection of the code. The statement `pub` and the adversary are functions of the streams: the
adversary can read each word. The probability of `Lost30` is at most the bound of
`verifyOpen_sound30`, plus the sum over the 54 views of the row of `Adv_I(B_I)` for
`openStreamsFinder30`, plus `2048·C(count, t)·(59/2^64)^t`, `t = count − 4096 + 1`. The streams are
uniform: Lean has no ideal model of the SHAKE256 page streams of the code here. -/
theorem verifyOpen_paged30 {zMax rice : ℕ}
    (layout : ∀ streams, (pub streams).layout = layout30 r zMax rice)
    (root : ∀ streams, (pub streams).root = root30 r) (apart : blocks.Apart)
    (inside : 586 < total) (enough : Setup.pageSize ≤ count) (sizes : drawBytes30 ≤ C)
    (three : 3 ≤ S) (fits : 4128 ≤ D) {queries digests : ℕ}
    (bounded : ∀ streams, (adversary streams).Bound queries digests) {budget : ℕ}
    (positive : 0 < budget) :
    𝔼 streams : Fin 2048 → Fin count → Word, 𝔼 table : Addr → Reply,
        𝔼 aux : Sponge.Base L B C → Sponge.Y S C, 𝔼 hash : Sponge.Str D → Bytes 32,
        𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
        (if Lost30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams) budget
          (paged streams) table aux hash tape then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        (∑ i, 𝔼 M : Matrix (Fin ((Key30.views r).get i).rows)
            (Fin ((Key30.views r).get i).cols) (Rq ((Key30.views r).get i).degree),
          𝔼 coins : (Fin (2048 * Setup.pageSize) → Zq) ×
              (StreamIndex count 2048 × Coins30 E Coord L B C S D total r budget),
            if (Akita.Setup.embedded (Key30.views_fits member pages30_large)
              (openStreamsFinder30 (E := E) member blocks pub adversary layout apart inside
                budget) i M coins).isSome then (1 : ℝ) else 0) +
        (2048 : ℕ) * ((count.choose (count - Setup.pageSize + 1) : ℝ) *
          ((wordCount - fieldModulus : ℕ) : ℝ) ^ (count - Setup.pageSize + 1) /
          (wordCount : ℝ) ^ (count - Setup.pageSize + 1)) := by
  have step := streams_of_each (pages := 2048) (count := count) (Key30.views r) enough
    (Key30.views_fits member pages30_large)
    (fun streams (coins : Coins30 E Coord L B C S D total r budget) =>
      Broken30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams) budget
        (paged streams) coins.1 coins.2.1 coins.2.2.1 coins.2.2.2)
    (fun streams _ broken => broken30_solved (fun _ => layout streams) apart inside pages30_large
      broken) (P := fun _ => 0) fun streams => (lost30_each (E := E) member blocks
        (fun _ => pub streams) (fun _ => adversary streams) (fun _ => layout streams)
        (fun _ => root streams) apart inside pages30_large sizes three fits
        (fun _ => bounded streams) positive (paged streams)).trans (le_of_eq (congrArg₂ (· + ·)
          (zero_add _).symm (expect_four fun table aux hash tape =>
            if Broken30 (E := E) member blocks (fun _ => pub streams) (fun _ => adversary streams)
              budget (paged streams) table aux hash tape then (1 : ℝ) else 0)))
  rw [Finset.expect_const Finset.univ_nonempty, zero_add] at step
  exact step

end Pages

section Guard

/-- The hypotheses `layout` and `root` of `verifyOpen_uniform30` hold for a public input of each
row whose statement passes the checks `Public.shaped` of the verifier: three groups with the
profile headers of the row, points of the lengths 30, `r.vars` and 26, and one value each. The
family of adversaries that give fixed bytes has no query. This is the guard against a vacuous
statement: `verifyOpen` does not reject this public input at the statement. `withSetup_facts`
gives the setup facts and `Registered30`, and `sound30_guard` gives the hypotheses on the block
maps and on the sizes. No theorem gives a proof that `verifyOpen` accepts: the executed run
`tests/AkitaSound30Run.lean` gives two. -/
theorem uniform30_guard {r : Key30.Row} (member : r ∈ Key30.rows) (zMax rice : ℕ)
    {L B C S D : ℕ} :
    ∃ pub : Public, pub.layout = layout30 r zMax rice ∧ pub.root = root30 r ∧
      pub.shaped = true ∧
      (∀ g : Fin 3, ((pub.groups[g.val]?.map (·.point)).getD #[]).size = ![30, r.vars, 26] g) ∧
      (pub.groups.flatMap (·.value)).size = 3 ∧
      ∀ proof : ByteArray,
        (Digest.Run.done proof : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D)
          (Bytes 32) ByteArray).Bound 0 0 := by
  obtain ⟨s₀, shaped₀⟩ := Statement.exists_shaped (rootGroup (Key30.root r) 0)
  obtain ⟨s₁, shaped₁⟩ := Statement.exists_shaped (rootGroup (Key30.root r) 1)
  obtain ⟨s₂, shaped₂⟩ := Statement.exists_shaped (rootGroup (Key30.root r) 2)
  let pub : Public :=
    { layout := layout30 r zMax rice, plan := #[], session := .empty, descriptor := .empty,
      groups := #[s₀, s₁, s₂], slot := .empty, setupRows := #[], seed := .empty,
      root := root30 r }
  have shaped : pub.shaped = true := by
    refine (shaped_groups pub).mpr ⟨rfl, fun i inGroups inRoot => ?_⟩
    have three : i < 3 := inGroups
    interval_cases i
    · exact shaped₀
    · exact shaped₁
    · exact shaped₂
  obtain ⟨points, values, -⟩ := shaped30 (pub := pub) member rfl shaped
  exact ⟨pub, rfl, rfl, shaped, points, values, fun proof => .done proof 0 0⟩

end Guard

end Replay

end NightstreamFPrime.Spec.Compression.Akita
