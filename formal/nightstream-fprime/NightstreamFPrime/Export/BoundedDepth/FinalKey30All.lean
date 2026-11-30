import NightstreamFPrime.Export.BoundedDepth.FinalKey30
import NightstreamFPrime.Export.BoundedDepth.FinalMemory
import NightstreamFPrime.Export.BoundedDepth.FinalShapes
import NightstreamFPrime.Spec.Compression.Akita.Key30Instances
import NightstreamFPrime.Spec.Compression.Akita.Key30Preprocessed

/-! The final verifier over the Akita opening of the schedule file
`crates/ns-compress/artifacts/key30.aks` for each claim shape and for the proof of zero steps,
with the fold decoders of the pinned Akita code on the slots `Replay.CodeSlot K` (SPEC.md, Algorithm 10;
`SECURITY_MODEL.md`, adversaries 4 and 6; Akita, ePrint 2026/1983, revision of 2026-11-23,
Section 3.2, (23), Section 4.5, Section 9 with Lemma 9.1, Definition 9.2 E1 and Theorem 10.17).

A finite family of claim shapes has one `Opening` for each shape. The row of the file, the layout
of the argument, the zeros of the opening point of `V` and the key polynomial are functions of
the shape. The bound is the sum of the bounds of the shapes.

- `Opening` has the data of the Akita opening for one shape: the row of the file, the
  commitments of `W` and `V`, and the data `Key30.Tower` of the opening. The verifier keys are
  those of the honest preprocessing (Akita Lemma 9.1): the key commitment `Opening.keyCommit` is
  the output of the Lean commitment algorithm `commit` for the key polynomial `keyBase`, and the
  tower of the verifier is `Key30.Tower.preprocessed`, whose commitment of the setup prefix is
  the output of `commit` for the setup prefix. `Opening.honest` is the decommitment of
  `Opening.keyCommit` with the factor 1. The hypothesis `shared` of each definition and theorem
  is `Key30.Tower.Shared`: the matrices of the root are the views of the setup prefix (Akita (35)),
  and then Lean proves the split (132) of the public weight of the root. `Opening.accepts` is
  the verifier for it: the conditions `Compose.Ran` and the verifier `Key30.Tower.links` at the
  stage `Compose.root`, which is `Extract.offAccepts` of `FinalKey30.sound` for the decoders of
  the code. `Opening.body` is its checkpoint structure.
- `Opening.Drawn` has the hypotheses on an opening. It has no hypothesis on units, on `‖c‖_1`,
  on the operator bound or on the slot probability: the filter `TrigTable.codeAccepts` of the
  code accepts only elements with `‖c‖_mul,2 ≤ Γ` (`TrigTable.filtered_code`; Akita Appendix H,
  Theorem H.1). It has no hypothesis on the verifier keys: `Opening.registered` gives the
  certified decommitment of the key commitment to the key polynomial, and
  `Key30.Tower.Staged.drawn` gives the premise of Akita Lemma 9.1. No result compares these keys
  with the bytes of `crates/ns-compress/artifacts/key30.vk`.
- `Opening.proof` is the proof with witnesses that the table `W` of an output of the extractor
  gives, and `Opening.knowledge_spread` bounds the event "the verifier accepts and `Verifies`
  rejects this proof" for a prover with at most `Q` different queried keys of each stage
  (`Protocol.Spread`). `Opening.knowledge` is this bound for a prover with at most `Q` queries.
- `finalAccepts`, `finalProof`, `adversary`, `FalseHistory` and `AdviceFailure` are those of
  `FinalShapes.lean` for the family. `shapesBound` is the sum of the bounds of the shapes.
- `verifier_sound_spread`, `history_sound_spread` and `history_knowledge_spread` are
  `FinalShapes.sound_all`, `FinalShapes.history_sound` and `FinalShapes.history_knowledge` for a
  setup whose rows are the rows of the packages (`FinalRows.premises_of_rows`), and for a prover
  with at most `Q` different queried keys of each stage of the transcript of `finalAccepts`.
- `memory_sound_spread` is `FinalMemory.memory_sound` for such a setup and such a prover
  (SPEC.md Algorithm 8; `SECURITY_MODEL.md`, adversary 5).
- `verifier_sound_drawn`, `history_sound_drawn`, `history_knowledge_drawn` and
  `memory_sound_drawn` are these four theorems for a prover with at most `Q` queries
  (`OracleComp.QueryBound.spread`).
- `Opening.reduced` states that the list `Key30.instances` is complete for the event `Solved` of
  `FinalAkita.breakChance`. `Opening.reduced_shared` states that for matrices that are the views
  of one setup vector `S`, each such output gives a solution for the view of `S` of an instance
  of `Key30.views`. Lean has no statement on the hardness of an instance. -/

set_option autoImplicit false

namespace NightstreamFPrime.Export.BoundedDepth.FinalKey30

open NightstreamFPrime.Spec.Compression.Akita.Replay (CodeSlot)

open scoped BigOperators
open NightstreamFPrime.Spec NightstreamFPrime.Spec.FieldExtensionRing
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint.StrongReduction
open NightstreamFPrime.Spec.HyperNova.Construction2
open NightstreamFPrime.Spec.HyperNova.Construction2.Paper
open NightstreamFPrime.Spec.Compression.Production
open NightstreamFPrime.Spec.Compression.Akita NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.RunCompleteness
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier (Mode Claims Premises)
open NightstreamFPrime.Export.BoundedDepth.FinalAkita
open FinalCommon (laidSetup played played_eq played_first spread_accept)

attribute [local instance low] Classical.propDecidable

attribute [local instance] NightstreamFPrime.Export.BoundedDepth.FinalCommon.instAlgebraZqK
  NightstreamFPrime.Export.BoundedDepth.FinalCommon.instDegree2K

variable {logicalWidth : Nat}
  {publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
    RingCarrierLayout.carrierWidth logicalWidth}
  {mode : Mode}

/-- The data of the Akita opening of `key30.aks` for the final proofs of one claim shape. `row`
is the row of the file, and `shape` has `pc` and the depths. `commitments anchor g` is the
commitment of the group `g + 1`, `W` and then `V`, that a stage input fixes. `tower` has the
keys, the claims, the coordinates of the fold challenges and the readers of the messages of the
root, of the levels 1 to 6 and of the terminal, with the table `flat` of the setup prefix. The
verifier reads the commitment of the setup prefix and its reference decommitment from
`Key30.Tower.preprocessed`, not from the fields `registry` and `reference` of `tower`. -/
structure Opening (logicalWidth : Nat)
    (publicFits : ringDegree * PaperAlgebra.publicRingColumns ≤
      RingCarrierLayout.carrierWidth logicalWidth) (Wire Coord : Type) (total : ℕ) where
  row : Key30.Row
  member : row ∈ Key30.rows
  shape : Claims logicalWidth publicFits
  commitments : Prefix Wire (Option Coord → CodeSlot K) total → (g : Fin 2) →
    ((Key30.root row).shape g.succ).Payload
  tower : Key30.Tower row member K Wire Coord total

variable (setup : FinalVerifier.Setup mode logicalWidth publicFits) (packageWidths : Fin 2 → ℕ)
  (step : AppState → AppWitness → AppState) (control : AppState → AppWitness → Fin 2)
  {Wire Coord : Type} {total : ℕ} (read : Reader Wire)
  (head : Wire → First logicalWidth publicFits)
  [Fintype Coord] [DecidableEq Coord] [Nonempty Coord]

section One

variable (o : Opening logicalWidth publicFits Wire Coord total) (shared : o.tower.Shared)

local notation "S₀" => laidSetup setup o.shape

/-- The key commitment of the honest preprocessing and its decommitment (Akita Lemma 9.1 and
Section 4.5): the output of the Lean commitment algorithm `commit` for the table `keyBase` of the
key polynomial of the setup `laidSetup`, under the key of the group 0 of the root. -/
noncomputable def Opening.keyCommit :
    ((Key30.root o.row).shape 0).Payload × Decommitment ((Key30.root o.row).shape 0) :=
  Compression.Akita.commit (o.tower.key 0) (keyBase (FinalVerifier.Setup.params S₀ o.shape))

/-- The commitments of the groups that a stage input fixes: the key commitment
`Opening.keyCommit` for the key polynomial, and `commitments` for `W` and `V`. -/
noncomputable def Opening.bound (anchor : Prefix Wire (Option Coord → CodeSlot K) total) :
    (g : Fin 3) → ((Key30.root o.row).shape g).Payload :=
  Fin.cases (motive := fun g => ((Key30.root o.row).shape g).Payload) (o.keyCommit setup).1
    (o.commitments anchor)

/-- The decommitment of `Opening.keyCommit` with the factor 1 for each source block. -/
noncomputable def Opening.honest : Certified ((Key30.root o.row).shape 0) :=
  ⟨(o.keyCommit setup).2, fun _ => 1⟩

local notation "C" => compose S₀ packageWidths step control o.shape read head (o.bound setup)

local notation "vf" => FinalVerifier.Setup.verifier S₀ o.shape

/-- The final verifier for the proofs with steps of the shape of `o` (SPEC.md Algorithm 10),
under the setup `laidSetup`: the conditions `Compose.Ran` of the stages before the opening, and
the verifier `Key30.Tower.links` of the opening `Key30.Tower.preprocessed` with the batching root
at the stage `Compose.root`. -/
def Opening.accepts (point : Prefix Wire (Option Coord → CodeSlot K) total) : Prop :=
  Compose.Ran C vf o.tower.commit o.tower.value o.tower.place point ∧
    o.tower.preprocessed.links (o.tower.preprocessed_shared shared) (Compose.read C)
      (Compose.root C vf) point

/-- The checkpoint structure of the Akita opening of `o`: `Key30.Tower.body` of
`Key30.Tower.preprocessed` under the verifier `Opening.accepts`. -/
noncomputable def Opening.body :=
  o.tower.preprocessed.body (o.tower.preprocessed_shared shared) (Compose.read C)
    (Compose.root C vf) (o.accepts setup packageWidths step control read head shared)

local notation "whole" =>
  Compose.chain C vf (Opening.accepts setup packageWidths step control read head o shared)
    (Opening.body setup packageWidths step control read head o shared) o.tower.key
    o.tower.openKey Key30.mass Sum.inl

/-- The hypotheses on the Akita opening of `o`, whose decoders are the decoders of the code of
the sparse challenge families of the Akita code. `laid`: the shape passes the layout of step 5
(SPEC.md Algorithm 10). `row`: `W` has the count of variables of the row of `o`. `early`: the
commitment of `W` is fixed by the first message. `opening`: the hypotheses
`Key30.Tower.Staged` of the opening `Key30.Tower.preprocessed` at the stage `Compose.root`. -/
structure Opening.Drawn : Prop where
  laid : setup.Laid o.shape
  row : (FinalVerifier.Setup.params S₀ o.shape).witnessVars = o.row.vars
  early : ∀ anchor, o.commitments anchor 0 = o.commitments (anchor.take 0) 0
  opening : o.tower.preprocessed.Staged (o.tower.preprocessed_shared shared) (Compose.read C)
    (Compose.root C vf)

/-- The condition `covers` of `FinalAkita.final_extract_sound` holds for each row, the factor
bound 1, the source bound `b/2` of the key group and `ω = 31`: the norm
`β̄_∞ + κ̄_1·b/2 = 136249343` is at most `η_A = 16642998148` (`Descriptor.key30_covers`). -/
theorem covers_one (r : Key30.Row) :
    1 * ((Key30.root r).fold 0).sourceBound ((Key30.root r).shape 0) +
        2 * Key30.mass 0 * (((Key30.root r).shape 0).sourceBase / 2) ≤
      ((Key30.root r).fold 0).innerBound ((Key30.root r).shape 0) := by
  rw [Nat.one_mul]
  exact Descriptor.key30_covers

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] in
/-- The condition `registered` of `FinalAkita.final_extract_sound` for the honest preprocessing:
`Opening.honest` is a certified decommitment of the key commitment `Opening.keyCommit` to the key
polynomial, with the factor bound 1 and the source bound `b/2` (`commit_certified`). The point
of the key polynomial has 30 coordinates under `Use` (`key30_points`), so the table of the key
polynomial is the padded table of the key group (`Key30.pad_keyBase`). -/
theorem Opening.registered (use : Use S₀ o.shape o.row) :
    (o.honest setup).Opens 1 (((Key30.root o.row).shape 0).sourceBase / 2) (o.tower.key 0)
      (o.keyCommit setup).1 (keyBase (FinalVerifier.Setup.params S₀ o.shape)) := by
  obtain ⟨vars, -, -, -⟩ := key30_points S₀ o.shape use
  have opens := commit_certified (Key30.honest.1 o.row o.member 0) (o.tower.key 0)
    (keyBase (FinalVerifier.Setup.params S₀ o.shape)) le_rfl le_rfl
  rw [Key30.pad_keyBase (FinalVerifier.laid_facts S₀ use.laid).2.2.2.1 vars] at opens
  exact opens

variable (prover : OracleComp (Address Wire total) (Option Coord → CodeSlot K) (ℕ → Wire))

/-- The proof with witnesses that the extractor gives for the shape of `o`: the proof
`Setup.envelope` of the table `W` of a certificate, for the statement and the claims of the first
message of the prover. It is the bottom proof when the extractor returns no certificate. -/
noncomputable def Opening.proof (budget : ℕ) (table : Address Wire total → Option
  Coord → CodeSlot K)
    (tape : Tape (Address Wire total) (Option Coord) (CodeSlot K) budget total) :
    Terminal.ProofEnvelope (logicalWidth := logicalWidth) (publicFits := publicFits) :=
  match Checkpoint.extract whole prover budget table tape with
  | some (.inl certificate) =>
      FinalVerifier.Setup.envelope S₀ (head (prover.run table 0)).statement
        ((head (prover.run table 0)).claims o.shape)
        (Batch.tablesOf (Structure.witness whole certificate) 1)
  | _ => .bottom

variable [Finite Wire]

/-- The probability that the extractor for the shape of `o` returns a solution of Module-SIS
(`FinalAkita.breakChance`): for the key commitment, for a matrix of a group, of a level, or for
`A_term`. -/
noncomputable def Opening.breakChance (budget : ℕ) : ℝ :=
  FinalAkita.breakChance S₀ packageWidths step control o.shape read head (o.bound setup)
    (o.accepts setup packageWidths step control read head shared)
    (o.body setup packageWidths step control read head shared) o.tower.key o.tower.openKey
    Key30.mass Sum.inl prover (o.honest setup)
    (((Key30.root o.row).fold 0).innerBound ((Key30.root o.row).shape 0)) budget

/-- The bound of the final verifier for the shape of `o`:
`(Q + 1)·(runCost + 1622923/(4096·|K|) + (1179 + B_1 + B_2 + B_3)/q²) + (Q + 1)·(1190 + B_1 + B_2 +
B_3)/budget +
breakChance`. `B_1`, `B_2` and `B_3` count the live blocks of the witness group at levels 1, 2
and 3 of the row. The count of the retry loops is 2 for the compression argument and
`1188 + B_1 + B_2 + B_3` for the opening: 1402 for `W` of 27 variables and 1391 for `W` of 26
variables. -/
noncomputable def Opening.shapeBound (queries budget : ℕ) : ℝ :=
  (queries + 1) * (FinalVerifier.Setup.runCost S₀ o.shape + (1622923 / (4096 * Fintype.card K) +
      ((1179 + o.row.blocks₁ + o.row.blocks₂ + o.row.blocks₃ : ℕ) : ℝ) * (1 / (fieldModulus : ℝ) ^ 2))) +
    (queries + 1) * (2 + (1188 + o.row.blocks₁ + o.row.blocks₂ + o.row.blocks₃) : ℕ) / budget +
    o.breakChance setup packageWidths step control read head shared prover budget

variable {o shared}

/-- Knowledge soundness of the final verifier for the shape of `o` (Akita Theorem 10.17 in the
form (161), with Lemma 9.1). For each prover with at most `Q` different queried keys of each
stage of the transcript of the verifier `Opening.accepts` (`Protocol.Spread`), the probability
that the verifier accepts and `Verifies` rejects the proof `Opening.proof` of the extractor is at
most `Opening.shapeBound`. The probability is over the table of the oracle and the tape of the
extractor. `blocks`: the key polynomial has `2^19` blocks. `coords`: an answer of the oracle has
40 slots. -/
theorem Opening.knowledge_spread (premises : Premises setup packageWidths)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : o.Drawn setup packageWidths step control read head shared) {queries : ℕ}
    (spread : (transcript total (o.accepts setup packageWidths step control read head
      shared)).Spread prover queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (CodeSlot K) budget total,
        (if o.accepts setup packageWidths step control read head shared
              (played prover table) ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played prover table).first).statement
              (o.proof setup packageWidths step control read head shared prover budget table
                tape)
          then (1 : ℝ) else 0) ≤
      o.shapeBound setup packageWidths step control read head shared prover queries
        budget := by
  have use : Use S₀ o.shape o.row := ⟨drawn.laid, blocks, rfl, drawn.row⟩
  obtain ⟨-, -, span, -⟩ := key30_points S₀ o.shape use
  have slots : 28 ≤ Fintype.card Coord := (by decide : 28 ≤ 40).trans coords
  have lookupsFit : (FinalVerifier.Setup.params S₀ o.shape).lookups ≤ Fintype.card Coord :=
    (by decide : 4 ≤ 40).trans coords
  have cube : CompressionFresh.oneShape.cubeVariables ≤ Fintype.card Coord := slots
  have challengesFit : 4 + ((FinalVerifier.Setup.params S₀ o.shape).lookups +
      ((FinalVerifier.Setup.params S₀ o.shape).claims +
        (FinalVerifier.Setup.params S₀ o.shape).claims +
        (FinalVerifier.Setup.params S₀ o.shape).spanVars)) ≤ Fintype.card Coord := by
    have claims : (FinalVerifier.Setup.params S₀ o.shape).claims ≤ 3 :=
      Nat.succ_le_succ mode.slots_le
    have lookups : (FinalVerifier.Setup.params S₀ o.shape).lookups = 4 := rfl
    omega
  have early : ∀ anchor g, g ≠ 2 → o.bound setup anchor g = o.bound setup (anchor.take 0) g := by
    intro anchor g other
    fin_cases g
    · rfl
    · exact drawn.early anchor
    · exact absurd rfl other
  have opening := drawn.opening.drawn
  have composed := compose_sized S₀ packageWidths step control o.shape read head (o.bound setup)
    ⟨premises.represents, premises.support⟩ use.laid lookupsFit challengesFit cube early
    opening.fits
  obtain ⟨error, later, small⟩ := Key30.Tower.suffix opening slots
    (accept := o.accepts setup packageWidths step control read head shared)
    fun _ accepted => accepted.2
  have later : Tier.Suffix (o.accepts setup packageWidths step control read head shared)
      (Compose.root C vf)
      (OpensAt (Compose.root C vf) o.tower.commit o.tower.value o.tower.place o.tower.key
        Key30.mass)
      (o.body setup packageWidths step control read head shared) error
      (1188 + o.row.blocks₁ + o.row.blocks₂ + o.row.blocks₃)
      (1813708800 * ((129 + o.row.blocks₁) * (o.row.blocks₂ + 1) * (o.row.blocks₃ + 1))) := later
  have suffix := final_suffix S₀ packageWidths step control o.shape read head (o.bound setup)
    (body := o.body setup packageWidths step control read head shared) (key := o.tower.key)
    (openKey := o.tower.openKey) Sum.inl composed (fun _ accepted => accepted.1)
    (fun _ found => found) later
  have missed := final_extraction_spread_le S₀ packageWidths step control o.shape read head
    (o.bound setup) (body := o.body setup packageWidths step control read head shared)
    (key := o.tower.key) (openKey := o.tower.openKey) Sum.inl prover composed
    (fun _ accepted => accepted.1) (fun _ found => found) later spread positive
  refine le_trans ?_ (add_le_add (missed.trans (add_le_add (mul_le_mul_of_nonneg_left
    (add_le_add le_rfl small) (by positivity)) le_rfl)) le_rfl)
  unfold Opening.breakChance FinalAkita.breakChance
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun table _ => Finset.expect_le_expect fun tape _ => ?_
  have same : (Structure.protocol whole).final prover table = played prover table :=
    played_eq (o.accepts setup packageWidths step control read head shared) prover table
  have cases :
      o.accepts setup packageWidths step control read head shared (played prover table) ∧
      ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
        (head (played prover table).first).statement
        (o.proof setup packageWidths step control read head shared prover budget table
          tape) →
      (o.accepts setup packageWidths step control read head shared
          ((Structure.protocol whole).final prover table) ∧
        Checkpoint.extract whole prover budget table tape = none) ∨
      ∃ out, Checkpoint.extract whole prover budget table tape = some out ∧
        Solved (o.body setup packageWidths step control read head shared) o.tower.key
          (o.honest setup) (((Key30.root o.row).fold 0).innerBound ((Key30.root o.row).shape 0))
          out := by
    rintro ⟨accepted, refuted⟩
    rw [played_first] at refuted
    rw [← same] at accepted
    rcases result : Checkpoint.extract whole prover budget table tape with _ | out
    · exact Or.inl ⟨accepted, rfl⟩
    · refine Or.inr ⟨out, rfl, ?_⟩
      obtain ⟨-, extracted⟩ := suffix.extract_sound rfl prover budget table tape out result
      rcases out with certificate | broken
      · rcases Compose.Extracted.relation_or_collision extracted (o.registered setup use)
          (covers_one o.row) with good | collision
        · refine absurd ?_ refuted
          unfold Opening.proof
          rw [result]
          exact good
        · exact collision
      · exact extracted
  split_ifs <;> first
    | exact absurd (cases ‹_›) (not_or.mpr ⟨‹_›, ‹_›⟩)
    | norm_num

/-- `Opening.knowledge_spread` for a prover with at most `Q` queries to the oracle. -/
theorem Opening.knowledge (premises : Premises setup packageWidths)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : o.Drawn setup packageWidths step control read head shared) {queries : ℕ}
    (bounded : prover.QueryBound queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) (CodeSlot K) budget total,
        (if o.accepts setup packageWidths step control read head shared
              (played prover table) ∧
            ¬ Verifies setup.ajtai setup.circuitKeys step packageWidths control
              (head (played prover table).first).statement
              (o.proof setup packageWidths step control read head shared prover budget table
                tape)
          then (1 : ℝ) else 0) ≤
      o.shapeBound setup packageWidths step control read head shared prover queries
        budget :=
  Opening.knowledge_spread setup packageWidths step control read head prover premises blocks
    coords drawn (bounded.spread _) positive

omit [Nonempty Coord] [Finite Wire] in
/-- The list `Key30.instances` is complete for the solutions of Module-SIS of the final verifier
over the Akita opening of `key30.aks` (Akita Lemma 10.20, Table 3 and Lemma 9.1). `out` is an
output of the extractor with `Solved`, the event of `FinalAkita.breakChance`: a solution for the
key commitment from `tableCollision`, or a witness of `R_bind` of the opening. Then a matrix of
the opening has a solution that gives a solution of an instance of the list (`Key30.Reduced`).
The radius of the reduction for the key commitment is `η_A` of the key group. -/
theorem Opening.reduced
    {out : _ ⊕ _}
    (solved : Solved (o.body setup packageWidths step control read head shared) o.tower.key
      (o.honest setup) (((Key30.root o.row).fold 0).innerBound ((Key30.root o.row).shape 0))
      out) :
    Key30.Reduced Key30.instances o.tower.key o.tower.openKey o.tower.key₁ o.tower.openKey₁
      o.tower.key₂ o.tower.openKey₂ o.tower.key₃ o.tower.openKey₃ o.tower.key₄ o.tower.openKey₄
      o.tower.key₅ o.tower.openKey₅ o.tower.key₆ o.tower.openKey₆ o.tower.terminal.matrix := by
  rcases out with certificate | brk
  · obtain ⟨ω, -, found⟩ := solved
    obtain ⟨z, -⟩ := Option.isSome_iff_exists.mp found
    exact Or.inl (Or.inl ⟨0, Key30.reduced_key o.member le_rfl z⟩)
  · exact Key30.reduced o.member brk solved

omit [Nonempty Coord] [Finite Wire] in
/-- `Opening.reduced` for an opening whose matrices are the views of one flat setup vector `S`
(`Key30.Shared`): each output of the extractor with `Solved` gives a solution of Module-SIS for
the view `M_I(S)` of an instance `I` of `Key30.views`, with the width of its matrix and the bound
of the witness of its level (`Setup.Solved`). -/
theorem Opening.reduced_shared {N : ℕ} {S : Fin N → Zq}
    (keys : Key30.Shared S o.tower.key o.tower.openKey o.tower.key₁ o.tower.openKey₁
      o.tower.key₂ o.tower.openKey₂ o.tower.key₃ o.tower.openKey₃ o.tower.key₄ o.tower.openKey₄
      o.tower.key₅ o.tower.openKey₅ o.tower.key₆ o.tower.openKey₆ o.tower.terminal.matrix)
    {out : _ ⊕ _}
    (solved : Solved (o.body setup packageWidths step control read head shared) o.tower.key
      (o.honest setup) (((Key30.root o.row).fold 0).innerBound ((Key30.root o.row).shape 0))
      out) :
    Setup.Solved (Key30.views o.row) S := by
  rcases out with certificate | brk
  · obtain ⟨ω, -, found⟩ := solved
    obtain ⟨z, -⟩ := Option.isSome_iff_exists.mp found
    exact Key30.reduced_key_shared (keys.1.1 0) le_rfl z
  · exact Key30.reduced_shared keys brk solved

end One

section All

variable {ι : Type} [Fintype ι] (kind : Wire → Option ι)
  (family : ι → Opening logicalWidth publicFits Wire Coord total)
  (shared : ∀ index, (family index).tower.Shared)
  (prover : OracleComp (Address Wire total) (Option Coord → CodeSlot K) (ℕ → Wire))

/-- The final verifier over the Akita openings of `key30.aks` (SPEC.md Algorithm 10):
`FinalShapes.finalAccepts` for the verifiers `Opening.accepts` of the family. It accepts a
transcript when the statement of the first message is a statement of zero steps (step 1), or
when the first message names the shape `kind` of the family and the verifier of this shape
accepts. -/
def finalAccepts : Prefix Wire (Option Coord → CodeSlot K) total → Prop :=
  FinalShapes.finalAccepts head kind fun index =>
    (family index).accepts setup packageWidths step control read head (shared index)

variable [Finite Wire]

/-- The bound of the final verifier for the shapes of the family: the sum over the shapes of
`Opening.shapeBound`. The sum is the union bound over the shapes. -/
noncomputable def shapesBound (queries budget : ℕ) : ℝ :=
  ∑ index, (family index).shapeBound setup packageWidths step control read head
    (shared index) prover queries budget

variable {relation : ProductionKey.LogicalRelation logicalWidth publicFits}
  {cubeFits : RingCarrierLayout.carrierWidth logicalWidth ≤ 2 ^ cubeVariables}
  (exports : TerminalBridge.Exports relation setup.ajtai setup.circuitKeys step cubeFits)
  (complete : StepExtend.Complete exports)

local notation "finalSpread" queries:max =>
  Protocol.Spread (transcript total (finalAccepts setup complete.packageWidth step control read
    head kind family shared)) prover queries

/-- Soundness of the final verifier with the Akita openings of `key30.aks`, for all shapes of
the family and for the proof of zero steps, in the form of `Claims.Final.verifier_sound`
(`FinalShapes.sound_all` with `Opening.knowledge_spread`). For each prover with at most `Q`
different queried keys of each stage of the transcript of `finalAccepts` (`spread`,
`Protocol.Spread`), the probability over the table of the oracle that `finalAccepts` accepts and
no proof with witnesses satisfies `Verifies` for the statement of the first message is at most
`shapesBound`. `rows`: the rows of the setup are the rows of the packages
(`FinalRows.premises_of_rows`). `blocks`: the key polynomial has `2^19` blocks. `coords`: an
answer of the oracle has 40 slots. `drawn`: the hypotheses `Opening.Drawn` on the opening of
each shape. -/
theorem verifier_sound_spread
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (spread : finalSpread queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table,
        (if finalAccepts setup complete.packageWidth step control read head kind family shared
              (played prover table) ∧
            ¬ ∃ proof, Verifies setup.ajtai setup.circuitKeys step complete.packageWidth
              control (head (played prover table).first).statement proof
          then (1 : ℝ) else 0) ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
        budget :=
  FinalShapes.sound_all setup complete.packageWidth step control head kind _
    (fun index => (family index).proof setup complete.packageWidth step control read head
      (shared index) prover)
    prover budget fun index =>
      Opening.knowledge_spread setup complete.packageWidth step control read head prover
        (FinalRows.premises_of_rows setup exports complete rows) blocks coords (drawn index)
        (spread_accept spread) positive

/-- `verifier_sound_spread` for a prover with at most `Q` queries to the oracle. -/
theorem verifier_sound_drawn
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (bounded : prover.QueryBound queries) {budget : ℕ} (positive : 0 < budget) :
    𝔼 table,
        (if finalAccepts setup complete.packageWidth step control read head kind family shared
              (played prover table) ∧
            ¬ ∃ proof, Verifies setup.ajtai setup.circuitKeys step complete.packageWidth
              control (head (played prover table).first).statement proof
          then (1 : ℝ) else 0) ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
        budget :=
  verifier_sound_spread setup step control read head kind family shared prover exports complete
    rows blocks coords drawn (bounded.spread _) positive

variable (budget : ℕ)
  {Admitted : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) →
    Prop}
  {StageAdmitted : HyperNova.ReverseStages.Stage (IvcWalk.Visit logicalWidth publicFits)
    (IvcWalk.Answer logicalWidth publicFits) → Prop}
  {Efficient : (adversary :
      HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits)) →
    HyperNova.ReverseStages.NifsExtractor (IvcWalk.Answer logicalWidth publicFits) adversary →
      Prop}
  {error : HyperNova.ReverseStages.NifsAdversary (IvcWalk.WalkAttempt logicalWidth publicFits) → ℝ}
  (assumption : HyperNova.ReverseStages.Assumption1 (IvcWalk.WalkSucceeds setup.ajtai)
    (IvcWalk.WalkExtracted setup.ajtai) Admitted Efficient error)
  (closed : HyperNova.ReverseStages.Closed (IvcWalk.attemptOf setup.ajtai setup.circuitKeys exports)
    (IvcWalk.back setup.ajtai setup.circuitKeys exports) Admitted StageAdmitted Efficient)

/-- The prover of the final verifier over the Akita openings of `key30.aks`, with the extractor
of at most `budget` attempts in each retry loop, as an IVC adversary (`FinalShapes.adversary`).
Its tape is the table of the oracle and the tape of the extractor, with the uniform law. Its
output is the accepted statement with the proof of the extractor. -/
noncomputable def adversary :
    HyperNova.ReverseStages.IvcAdversary (IvcSecurity.Output logicalWidth publicFits) :=
  FinalShapes.adversary head kind
    (fun index => (family index).accepts setup packageWidths step control read head
      (shared index))
    (fun index => (family index).proof setup packageWidths step control read head
      (shared index) prover)
    prover budget

/-- The final verifier accepts `(i, z0, zi)` for the table of the oracle, and no `i` valid steps
of `program` lead from `z0` to `zi` (`FinalShapes.FalseHistory`). -/
def FalseHistory (program : Stage1.Application.Program)
    (table : Address Wire total → Option Coord → CodeSlot K) : Prop :=
  FinalShapes.FalseHistory head kind
    (fun index => (family index).accepts setup packageWidths step control read head
      (shared index))
    prover program table

local notation "ivc" =>
  adversary setup complete.packageWidth step control read head kind family shared prover
    budget

/-- The final verifier with the Akita openings of `key30.aks` against a false history, in the
form of `Claims.Final.history_sound` (`FinalShapes.history_sound` with
`Opening.knowledge_spread`). For each prover with at most `Q` different queried keys of each
stage of the transcript of `finalAccepts` (`spread`), the probability of a false history is at
most `shapesBound` plus `IvcSecurity.walkBound` of the IVC adversary `adversary`. `drawn`: the
hypotheses `Opening.Drawn` on the opening of each shape. `depthBound`: each accepted statement
has at most `depth` steps. -/
theorem history_sound_spread
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (spread : finalSpread queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary ivc))) (depth : ℕ)
    (depthBound : ∀ table,
      finalAccepts setup complete.packageWidth step control read head kind family shared
        (played prover table) → (head (played prover table).first).statement.iteration ≤ depth) :
    ((ivc).tape.toOuterMeasure {sample |
        FalseHistory setup complete.packageWidth step control read head kind family shared
          prover exports.program sample.1}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
          budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed ivc admitted
          depth :=
  FinalShapes.history_sound setup step control head kind _ _ prover budget exports assumption
    closed complete
    (fun index =>
      Opening.knowledge_spread setup complete.packageWidth step control read head prover
        (FinalRows.premises_of_rows setup exports complete rows) blocks coords (drawn index)
        (spread_accept spread) positive)
    keysShaped admitted depth depthBound

/-- `history_sound_spread` for a prover with at most `Q` queries to the oracle. -/
theorem history_sound_drawn
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary ivc))) (depth : ℕ)
    (depthBound : ∀ table,
      finalAccepts setup complete.packageWidth step control read head kind family shared
        (played prover table) → (head (played prover table).first).statement.iteration ≤ depth) :
    ((ivc).tape.toOuterMeasure {sample |
        FalseHistory setup complete.packageWidth step control read head kind family shared
          prover exports.program sample.1}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
          budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed ivc admitted
          depth :=
  history_sound_spread setup step control read head kind family shared prover exports complete
    budget assumption closed rows keysShaped blocks coords drawn (bounded.spread _) positive
    admitted depth depthBound

/-- The final verifier accepted the statement of the table that the stage `depth` of the reverse
extractor reads from its tape, and the witnesses that the extractor decodes from the answers of
the stage are not a history of this statement (`FinalShapes.AdviceFailure`, HyperNova
Definition 11 (ii)). -/
def AdviceFailure
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary ivc))) (depth : ℕ)
    (tape : (HyperNova.ReverseStages.reverseStages assumption closed
      (IvcSecurity.walkAdversary ivc) admitted depth).1.Tape) : Prop :=
  FinalShapes.AdviceFailure setup step head kind
    (fun index => (family index).accepts setup complete.packageWidth step control read head
      (shared index))
    (fun index => (family index).proof setup complete.packageWidth step control read head
      (shared index) prover)
    prover budget exports assumption closed admitted depth tape

/-- The knowledge form of `history_sound_spread`, in the form of
`Claims.Final.history_knowledge` (`FinalShapes.history_knowledge` with
`Opening.knowledge_spread`). The probability that the final verifier accepts and the witnesses
that the reverse extractor returns are not a history of the accepted statement is at most
`shapesBound` plus `IvcSecurity.walkBound`. -/
theorem history_knowledge_spread
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (spread : finalSpread queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary ivc))) (depth : ℕ)
    (depthBound : ∀ table,
      finalAccepts setup complete.packageWidth step control read head kind family shared
        (played prover table) → (head (played prover table).first).statement.iteration ≤ depth) :
    ((HyperNova.ReverseStages.reverseStages assumption closed (IvcSecurity.walkAdversary ivc)
          admitted depth).1.tape.toOuterMeasure {tape |
        AdviceFailure setup step control read head kind family shared prover exports
          complete budget assumption closed admitted depth tape}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
          budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed ivc admitted
          depth :=
  FinalShapes.history_knowledge setup step control head kind _ _ prover budget exports
    assumption closed complete
    (fun index =>
      Opening.knowledge_spread setup complete.packageWidth step control read head prover
        (FinalRows.premises_of_rows setup exports complete rows) blocks coords (drawn index)
        (spread_accept spread) positive)
    keysShaped admitted depth depthBound

/-- `history_knowledge_spread` for a prover with at most `Q` queries to the oracle. -/
theorem history_knowledge_drawn
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary ivc))) (depth : ℕ)
    (depthBound : ∀ table,
      finalAccepts setup complete.packageWidth step control read head kind family shared
        (played prover table) → (head (played prover table).first).statement.iteration ≤ depth) :
    ((HyperNova.ReverseStages.reverseStages assumption closed (IvcSecurity.walkAdversary ivc)
          admitted depth).1.tape.toOuterMeasure {tape |
        AdviceFailure setup step control read head kind family shared prover exports
          complete budget assumption closed admitted depth tape}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover queries
          budget +
        IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed ivc admitted
          depth :=
  history_knowledge_spread setup step control read head kind family shared prover exports
    complete budget assumption closed rows keysShaped blocks coords drawn (bounded.spread _)
    positive admitted depth depthBound

variable {p : Nebula.Plan} (app : Nebula.PortApp p.toGeometry)
  (claim : (Address Wire total → Option Coord → CodeSlot K) →
    PMF (Lifecycle.Nebula.EndToEnd.MemoryStatement app.width))

local notation "verifiers" => fun index =>
  Opening.accepts setup complete.packageWidth step control read head (family index)
    (shared index)

local notation "extracted" => fun index =>
  Opening.proof setup complete.packageWidth step control read head (family index)
    (shared index) prover

local notation "memory" =>
  FinalMemory.adversary head kind verifiers extracted prover budget app claim

local notation:max "claimedAt" admitted:max =>
  FinalMemory.claimed setup step head kind verifiers extracted prover budget app exports assumption
    closed claim admitted (p.sMax * p.n)

/-- The memory verifier with the Akita openings of `key30.aks`, in the form of
`Claims.Final.memory_sound` (`FinalMemory.memory_sound` with `Opening.knowledge_spread`). For
each prover with at most `Q` different queried keys of each stage of the transcript of
`finalAccepts` (`spread`) that names a memory statement with the law `claim` for each table, over
the walk's `S_max · N` stages, the probability that the final verifier accepts `(i, z0, zi)`, the
checks of SPEC.md Algorithm 8 hold, and the decoded history does not attest the memory statement
is at most `shapesBound` plus the terms of `NebulaSecurity.checked_le` for the IVC adversary
`FinalMemory.adversary`. `drawn`: the hypotheses `Opening.Drawn` on the opening of each shape.
The other hypotheses are those of `history_sound_spread` and `NebulaFinal.soundness`. -/
theorem memory_sound_spread
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (spread : finalSpread queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary memory)))
    (valid : p.Valid) (programEq : exports.program = Nebula.MemoryApp.program p.toGeometry app)
    {memoryError : NebulaSecurity.ClaimedStage app (logicalWidth := logicalWidth)
      (publicFits := publicFits) → ℝ}
    (round : NebulaSecurity.MemoryRound app setup.ajtai setup.circuitKeys exports StageAdmitted
      memoryError) :
    ((HyperNova.ReverseStages.reverseStages assumption closed (IvcSecurity.walkAdversary memory)
          admitted (p.sMax * p.n)).1.tape.toOuterMeasure {tape |
        FinalMemory.FalseMemory setup step head kind verifiers prover app exports
          (FinalMemory.tapeOf setup step head kind verifiers extracted prover budget app exports
            assumption closed claim admitted (p.sMax * p.n) tape).1.1
          (FinalMemory.sampleOf setup step head kind verifiers extracted prover budget app exports
            assumption closed claim admitted (p.sMax * p.n) tape)}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover
          queries budget +
        (IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed memory
            admitted (p.sMax * p.n) +
          ((claimedAt admitted).law.toOuterMeasure
            {sample | (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys
              exports).StateLinkCollision app sample}).toReal +
          ((claimedAt admitted).law.toOuterMeasure
            {sample | (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys
              exports).ChainCollision app sample}).toReal +
          memoryError (claimedAt admitted)) :=
  FinalMemory.memory_sound setup step control head kind _ _ prover budget app exports
    assumption closed claim admitted complete
    (fun index =>
      Opening.knowledge_spread setup complete.packageWidth step control read head prover
        (FinalRows.premises_of_rows setup exports complete rows) blocks coords (drawn index)
        (spread_accept spread) positive)
    valid keysShaped programEq round

/-- `memory_sound_spread` for a prover with at most `Q` queries to the oracle. -/
theorem memory_sound_drawn
    (rows : ∀ circuit : Fin 2, (setup.rows circuit).matrices =
      (FinalRows.packageRows exports complete circuit).matrices)
    (keysShaped : ∀ key, (setup.circuitKeys key).digest.length = 4)
    (blocks : setup.keyBlocks = 524288) (coords : 40 ≤ Fintype.card Coord)
    (drawn : ∀ index, (family index).Drawn setup complete.packageWidth step control read head
      (shared index))
    {queries : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget)
    (admitted : StageAdmitted
      (HyperNova.ReverseStages.Stage.start (IvcSecurity.walkAdversary memory)))
    (valid : p.Valid) (programEq : exports.program = Nebula.MemoryApp.program p.toGeometry app)
    {memoryError : NebulaSecurity.ClaimedStage app (logicalWidth := logicalWidth)
      (publicFits := publicFits) → ℝ}
    (round : NebulaSecurity.MemoryRound app setup.ajtai setup.circuitKeys exports StageAdmitted
      memoryError) :
    ((HyperNova.ReverseStages.reverseStages assumption closed (IvcSecurity.walkAdversary memory)
          admitted (p.sMax * p.n)).1.tape.toOuterMeasure {tape |
        FinalMemory.FalseMemory setup step head kind verifiers prover app exports
          (FinalMemory.tapeOf setup step head kind verifiers extracted prover budget app exports
            assumption closed claim admitted (p.sMax * p.n) tape).1.1
          (FinalMemory.sampleOf setup step head kind verifiers extracted prover budget app exports
            assumption closed claim admitted (p.sMax * p.n) tape)}).toReal ≤
      shapesBound setup complete.packageWidth step control read head family shared prover
          queries budget +
        (IvcSecurity.walkBound setup.ajtai setup.circuitKeys exports assumption closed memory
            admitted (p.sMax * p.n) +
          ((claimedAt admitted).law.toOuterMeasure
            {sample | (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys
              exports).StateLinkCollision app sample}).toReal +
          ((claimedAt admitted).law.toOuterMeasure
            {sample | (NebulaSecurity.experiment app setup.ajtai setup.circuitKeys
              exports).ChainCollision app sample}).toReal +
          memoryError (claimedAt admitted)) :=
  memory_sound_spread setup step control read head kind family shared prover exports complete
    budget assumption closed app claim rows keysShaped blocks coords drawn (bounded.spread _)
    positive admitted valid programEq round

end All

end NightstreamFPrime.Export.BoundedDepth.FinalKey30
