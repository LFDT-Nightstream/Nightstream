import NightstreamFPrime.Spec.Compression.Akita.Replay.Output30

/-! The knowledge form of the soundness bound of the byte verifier `verifyOpen` for a row of
`key30.aks`, the shipped key, at a fixed public input (Akita revision `d50f700`; ePrint
2026/1983, revision of 2026-11-23, Theorem 10.46 with (210), Theorem 10.17 and Lemma 10.47;
`SECURITY_MODEL.md`, `[MSIS]`, `[KECCAK]`; `Replay/Sound30.lean` has the bound for the event
that the extractor returns no output, and `Replay/Output30.lean` states what an output is).

- `breakOpen30`: the probability, in the experiment of `verifyOpen_sound30`, that the
  extractor of `Key30.Tower.body` returns a witness of `R_bind`.
- `indicator_knowledge`, `indicator_real`: the two inequalities of the events for one outcome.
- `verifyOpen_knowledge30`: the probability that the verifier accepts and the extractor does
  not return a first certificate is at most the bound of `verifyOpen_sound30` plus
  `breakOpen30`. `verifyOpen_output30` states that a first certificate is a certified
  decommitment for the statement of the public input.
- `verifyOpen_knowledge30_real`: the same for the experiment with a uniform sponge.
- `breakChance30`, `verifyProof_knowledge30`, `verifyProof_knowledge30_real`: the same for
  `verifyProof`, which reads its setup from the seed only (`Public.sealed`).
- `breakOpen30Of`, `verifyOpen_knowledge30Of`, `verifyOpen_knowledge30Of_real`: the same for an
  adversary that gives its statement with its bytes and members of `model30`
  (`verifyOpen_sound30Of`); `verifyOpen_output30Of` states that a first certificate is a
  certified decommitment for the statement that the adversary gives. The forms above are the
  forms of `Paged.Members.const`. -/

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

section Events

variable {Cert Break : Type}

/-- For one outcome: "accepts and no first certificate" is "accepts and no output" or "the
output is a witness of `R_bind`". -/
theorem indicator_knowledge (accepted : Prop) (out : Option (Cert ⊕ Break)) :
    (if accepted ∧ ¬ ∃ certificate, out = some (Sum.inl certificate) then (1 : ℝ) else 0) ≤
      (if accepted ∧ out = none then (1 : ℝ) else 0) +
        if ∃ broken, out = some (Sum.inr broken) then (1 : ℝ) else 0 := by
  rcases out with _ | certificate | broken
  · by_cases holds : accepted <;> simp [holds]
  · simp
  · by_cases holds : accepted <;> simp [holds]

/-- For one outcome: "accepts and an output" is "accepts and a first certificate" or "the output
is a witness of `R_bind`". -/
theorem indicator_real (accepted : Prop) (out : Option (Cert ⊕ Break)) :
    (if accepted ∧ out ≠ none then (1 : ℝ) else 0) ≤
      (if accepted ∧ ∃ certificate, out = some (Sum.inl certificate) then (1 : ℝ) else 0) +
        if ∃ broken, out = some (Sum.inr broken) then (1 : ℝ) else 0 := by
  rcases out with _ | certificate | broken
  · simp
  · by_cases holds : accepted <;> simp [holds]
  · by_cases holds : accepted <;> simp [holds]

end Events

section Knowledge

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Coord : Type} [Fintype Coord] [DecidableEq Coord] {L B C S D total : ℕ} {r : Key30.Row}
  (member : r ∈ Key30.rows) (blocks : Blocks30 r Coord) (pubV : Public)
  (adversary : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) ByteArray)

local notation "Reply" => (Option Coord → CodeSlot E)

local notation "Addr" => Address (Key30.Wire r E) total

variable (E total) in
/-- The probability that the extractor of `Key30.Tower.body` returns a witness of `R_bind` from
the recording prover `Model.closedProver` of `model30`, in the experiment of
`verifyOpen_sound30`: a uniform `table`, a uniform `aux`, a uniform digest function and a
uniform tape (the term `breakChance` of Akita Theorem 10.46 at a fixed public input). -/
noncomputable def breakOpen30 (budget : ℕ) : ℝ :=
  𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
    𝔼 hash : Sponge.Str D → Bytes 32,
    𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
    (if ∃ broken, Checkpoint.extract (blocks.body (E := E) member pubV total)
        ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
          aux hash (openGame pubV adversary))
        budget table tape = some (Sum.inr broken) then (1 : ℝ) else 0)

variable (E total) in
/-- `breakOpen30` for an adversary that gives its statement with its bytes and the recording
prover `Model.closedProverOf` of the members `fam` of `model30`. -/
noncomputable def breakOpen30Of
    (fam : (model30 (E := E) (Coord := Coord) member).Members (pubV.withSponge Duplex.empty))
    {Out : Type} (pubOf : Out → Public) (proofOf : Out → ByteArray)
    (adversaryOf : Digest.Run (Sponge.Base L B C) (Sponge.Y S C) (Sponge.Str D) (Bytes 32) Out)
    (budget : ℕ) : ℝ :=
  𝔼 table : Addr → Reply, 𝔼 aux : Sponge.Base L B C → Sponge.Y S C,
    𝔼 hash : Sponge.Str D → Bytes 32,
    𝔼 tape : Tape Addr (Option Coord) (CodeSlot E) budget total,
    (if ∃ broken, Checkpoint.extract (blocks.body (E := E) member pubV total)
        ((model30 (E := E) member).closedProverOf blocks fam
          (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
          (openGameOf pubOf proofOf adversaryOf))
        budget table tape = some (Sum.inr broken) then (1 : ℝ) else 0)

variable (E total) in
/-- `breakOpen30` for the verifier `verifyProof`, which reads its setup from the seed only (the
term `breakChance` of Akita Theorem 10.46 at a fixed seed). -/
noncomputable def breakChance30 (budget : ℕ) : ℝ :=
  breakOpen30 E total member blocks pubV.sealed adversary budget

/-- The knowledge form of `verifyOpen_sound30Of` for an adversary that gives its statement with
its bytes (the form of Akita Theorem 10.46, (210), without the uniform setup, for the adaptive
statement of Definition 3.7). With the hypotheses of `verifyOpen_sound30Of`: the probability that
the verifier accepts the bytes of the output of the adversary with its public input and the
extractor of `Key30.Tower.body` does not return a first certificate is at most the bound of
`verifyOpen_sound30` plus `breakOpen30Of`. `verifyOpen_output30Of` states that a first
certificate has a certified decommitment of each commitment of the public input of the output of
the adversary. -/
theorem verifyOpen_knowledge30Of {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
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
          ¬ ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProverOf blocks fam
              (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
              (openGameOf pubOf proofOf adversaryOf))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        breakOpen30Of E total member blocks pubV fam pubOf proofOf adversaryOf budget := by
  have sound := verifyOpen_sound30Of (E := E) (total := total) member blocks pubV layout
    terminalSetup expanded root apart registered inside sizes three fits fam fresh pubOf proofOf
    restated inFamily adversaryOf bounded positive
  refine le_trans ?_ (add_le_add sound (le_refl _))
  unfold breakOpen30Of
  refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun aux _ =>
    Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun tape _ =>
      indicator_knowledge _ _) (le_of_eq ?_)
  simp only [Finset.expect_add_distrib]

/-- `verifyOpen_knowledge30Of` for the experiment with a uniform table of the sponge and a
uniform digest function: the probability that `verifyOpen` accepts the bytes of the output of the
adversary with its public input is at most the probability, in the recording prover of the
members, that the verifier accepts and the extractor of `Key30.Tower.body` returns a first
certificate, plus the bound of `verifyOpen_sound30`, plus `breakOpen30Of`. -/
theorem verifyOpen_knowledge30Of_real {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice) {full : Array Fq}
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
          ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProverOf blocks fam
              (fun o => (pubOf o).withSponge Duplex.empty) proofOf aux hash
              (openGameOf pubOf proofOf adversaryOf))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        breakOpen30Of E total member blocks pubV fam pubOf proofOf adversaryOf budget := by
  have real := verifyOpen_sound30Of_real (E := E) (total := total) member blocks pubV layout
    terminalSetup expanded root apart registered inside sizes three fits fam fresh pubOf proofOf
    restated inFamily adversaryOf bounded positive
  refine real.trans (le_trans (add_le_add ?_ (le_refl _)) (le_of_eq (add_right_comm _ _ _)))
  unfold breakOpen30Of
  refine le_trans (Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun aux _ =>
    Finset.expect_le_expect fun hash _ => Finset.expect_le_expect fun tape _ =>
      indicator_real _ _) (le_of_eq ?_)
  simp only [Finset.expect_add_distrib]

/-- The knowledge form of `verifyOpen_sound30` at a fixed public input (the form of Akita
Theorem 10.46, (210), without the uniform setup). With the hypotheses of `verifyOpen_sound30`:
the probability that the verifier accepts the bytes of the adversary and the extractor of
`Key30.Tower.body` does not return a first certificate is at most the bound of
`verifyOpen_sound30` plus `breakOpen30`. `verifyOpen_output30` states that a first
certificate has a certified decommitment of each commitment of the public input to a table with
the claimed value at the claimed point, and that each other output is a solution of
Module-SIS. -/
theorem verifyOpen_knowledge30 {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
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
          ¬ ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
              aux hash (openGame pubV adversary))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        breakOpen30 E total member blocks pubV adversary budget :=
  verifyOpen_knowledge30Of (E := E) (total := total) member blocks pubV layout terminalSetup
    expanded root apart registered inside sizes three fits (Paged.Members.const _
      (pubV.withSponge Duplex.empty)) (fun same => by rw [same]; rfl) (fun _ => pubV) id
    (fun _ => ⟨pubV.session, pubV.groups, rfl⟩) (fun _ => rfl) adversary bounded positive

/-- `verifyOpen_knowledge30` for the experiment with a uniform table of the sponge and a uniform
digest function: the probability that `verifyOpen` accepts the bytes of the adversary is at most
the probability, in the recording prover, that the verifier accepts and the extractor of
`Key30.Tower.body` returns a first certificate, plus the bound of `verifyOpen_sound30`, plus
`breakOpen30`. -/
theorem verifyOpen_knowledge30_real {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice) {full : Array Fq}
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
          ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty)
              aux hash (openGame pubV adversary))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        breakOpen30 E total member blocks pubV adversary budget :=
  verifyOpen_knowledge30Of_real (E := E) (total := total) member blocks pubV layout terminalSetup
    expanded root apart registered inside sizes three fits (Paged.Members.const _
      (pubV.withSponge Duplex.empty)) (fun same => by rw [same]; rfl) (fun _ => pubV) id
    (fun _ => ⟨pubV.session, pubV.groups, rfl⟩) (fun _ => rfl) adversary bounded positive

/-- `verifyOpen_knowledge30` for the verifier `verifyProof`, which reads its setup from the seed
only. -/
theorem verifyProof_knowledge30 {zMax rice : ℕ} (layout : pubV.layout = layout30 r zMax rice)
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
          ¬ ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0) ≤
      ((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
          ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
            (1 / (fieldModulus : ℝ) ^ 2)) +
        ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
        (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
          Fintype.card (Bytes 32) +
        breakChance30 E total member blocks pubV adversary budget :=
  verifyOpen_knowledge30 (E := E) (total := total) member blocks pubV.sealed adversary layout
    terminalSetup expanded root apart registered inside sizes three fits bounded positive

/-- `verifyOpen_knowledge30_real` for the verifier `verifyProof`, which reads its setup from the
seed only. -/
theorem verifyProof_knowledge30_real {zMax rice : ℕ}
    (layout : pubV.layout = layout30 r zMax rice) {full : Array Fq}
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
          ∃ certificate, Checkpoint.extract (blocks.body (E := E) member pubV.sealed total)
            ((model30 (E := E) member).closedProver blocks (pubV.withSponge Duplex.empty).sealed
              aux hash (game pubV adversary))
            budget table tape = some (Sum.inl certificate) then (1 : ℝ) else 0)) +
        (((queries + 587 : ℕ) + 1) * (1622923 / (4096 * Fintype.card E) +
            ((1179 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) : ℝ) *
              (1 / (fieldModulus : ℝ) ^ 2)) +
          ((queries + 587 : ℕ) + 1) * (1188 + r.blocks₁ + r.blocks₂ + r.blocks₃ : ℕ) / budget +
          (((digests + 2).choose 2 + 2 * (queries + 587) * (digests + 2) : ℕ) : ℝ) /
            Fintype.card (Bytes 32)) +
        breakChance30 E total member blocks pubV adversary budget :=
  verifyOpen_knowledge30_real (E := E) (total := total) member blocks pubV.sealed adversary
    layout terminalSetup expanded root apart registered inside sizes three fits bounded
    positive

end Knowledge

end NightstreamFPrime.Spec.Compression.Akita.Replay
