import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotAdditiveInstance
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import tests.V1.TwoSlotClosed

/-!
# Long runs of the two-slot IVC at v1 from one additive knowledge assumption on a fold

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5,
`paper/decisions/DR-020-refresh.md`, section 5, and
`paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 6.
`Proofs.IVC.Scheme.TwoSlotLongRun` states `two_slot_additive_fold_knowledge` and proves Lemma 17's
conclusion from it. These targets are its statements on `v1Steps`, where both step circuits are
sound, the cap is `64` and the honest bound fits `K` digits, so the assumption is the one
hypothesis left on the fold. Each `def … : Prop` states one claim, and the `theorem` after it
proves it from the library.

* `V1TwoSlotStepsAdditiveLongRun`: for claims of at most `n < q` steps, `n` extractors leave one
  machine of control `P.control + n * c.control`, random tape `P.tape + n • c.tape` and expected
  time `P.time + n • c.time` that computes the last stage, with at most an `n * ε` share of
  failures.
* `V1TwoSlotStepsAdditiveAssumption1`: the assumption gives `Assumption1` at the same error.
* `V1TwoSlotStepsAdditiveKernel`: v1's key is wide enough that some vector is a break at every
  Module-SIS bound `β ≥ 1`, and every break satisfies the assumption with no error once the
  class is kept and the overhead pays for writing it over each pending fold.
* `V1TwoSlotStepsAdditiveClasses`: the assumption holds at a class that holds the first stage of
  any adversary, and the three consumers of the assumption at that class. Stage encodings exist.
  The class holds through one kernel vector that the extractor writes: the target shows that the
  assumption is satisfiable at a class with stages, and it is not a security statement.
* `unopened_not_additiveStep`, `unopened_additiveStep_empty`: for a scheme with one accepted
  fold claim, no fresh witness and no break, `AdditiveStep` is false at every error below one
  at the class of all stages, and it holds at the empty class.
-/

namespace ProtogaLattice.Tests.TwoSlotLongRun

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotClosed

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- IVC knowledge soundness of the two-slot scheme at v1 with `K` children over its two step
circuits for claims of at most `n` steps at any `n < q`, under any lane layouts, with a cost that
grows by one overhead per step. Hypotheses: the block's rows from `firstRow` end within `2^25`;
`two_slot_additive_fold_knowledge` for the class `inClass` of profiles and stages, the overhead
`c` and the error `ε`; the adversary's first stage is in the class at `P`; and one machine within
`P` computes it. No hypothesis is left on either step circuit, on `Assumption1` or on closure.
Conclusion: some `n` extractors keep the stage after `k` of them within the profile at `k`, the
last stage is in the class at the profile of control `P.control + n * c.control`, random tape
`P.tape + n • c.tape` and expected time `P.time + n • c.time`, one machine within that profile
computes it, and at most an `n * ε` share of the last stage's tapes carry an accepted claim
without the witnesses of a valid run, two preimages with one hash or a Module-SIS solution. The
proof does not read `n < q`: it keeps the claim to runs whose step counter the state hash
holds. -/
def V1TwoSlotStepsAdditiveLongRun (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (wire : StageWire X.types)
      (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
      (c : MachineProfile) (ε : ℝ),
      X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε →
      ∀ (P : MachineProfile) (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ), n < Q →
        inClass P (A.stage X.scheme fun _ _ W => W) →
        stageAdmitted P wire (A.stage X.scheme fun _ _ W => W) →
        (∀ t, (A.claim t).steps ≤ n) →
        ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          ch.Within wire P c 0 ∧
            inClass ⟨P.control + n * c.control, P.tape + n • c.tape, P.time + n • c.time⟩
              ch.last ∧
            stageAdmitted ⟨P.control + n * c.control, P.tape + n • c.tape, P.time + n • c.time⟩
              wire ch.last ∧
            ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
              n * ε * Fintype.card ch.last.Tape

theorem v1TwoSlotStepsAdditiveLongRun :
    V1TwoSlotStepsAdditiveLongRun 9 nine_children 286860 ∧
      V1TwoSlotStepsAdditiveLongRun 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR βf β _ _ _ _ fold P A n _ start hs hn =>
      LaneTwoSlotIVC.knowledgeSound_of_additive_fold
        (v1StepLayout h8 9 nine_children seed circuits B lays words)
        (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_nine βf β fold P A n start hs hn,
    fun h8 seed circuits B lays words hR βf β _ _ _ _ fold P A n _ start hs hn =>
      LaneTwoSlotIVC.knowledgeSound_of_additive_fold
        (v1StepLayout h8 10 ten_children seed circuits B lays words)
        (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_ten βf β fold P A n start hs hn⟩

/-- At v1 with `K` children, `two_slot_additive_fold_knowledge` gives the fold's knowledge
soundness (`Assumption1`) at the same error, for the pending folds of the stages in the class and
the extractors that take such a stage one overhead up. -/
def V1TwoSlotStepsAdditiveAssumption1 (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (wire : StageWire X.types)
      (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
      (c : MachineProfile) (ε : ℝ),
      X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε →
      Assumption1 X.scheme (X.relations βf β lay) (FoldOfStage wire inClass)
        (Prepends X.scheme (X.relations βf β lay) wire inClass c) ε

theorem v1TwoSlotStepsAdditiveAssumption1 :
    V1TwoSlotStepsAdditiveAssumption1 9 nine_children ∧
      V1TwoSlotStepsAdditiveAssumption1 10 ten_children :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ fold => LaneTwoSlotIVC.assumption1_of_additive_fold fold,
    fun _ _ _ _ _ _ _ _ _ _ _ _ fold => LaneTwoSlotIVC.assumption1_of_additive_fold fold⟩

/-- The limit of the assumption at v1 with `K` children. v1's key has more Boolean inputs than
commitments, so at every Module-SIS bound `β ≥ 1` some vector is a break. Every break `v` gives
`two_slot_additive_fold_knowledge` with no error for every class that holds a stage one machine
computes and every overhead that keep the class and within which a machine writes `v` over each
pending fold of a stage of the class. At the empty class the assumption is false
(`additive_fold_false_of_empty`). -/
def V1TwoSlotStepsAdditiveKernel (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ), 1 ≤ β →
      (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
        ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
          ∀ (wire : StageWire X.types)
            (inClass : MachineProfile → Stage X.types (Slots X.shape.AccWitness) → Prop)
            (c : MachineProfile),
            (∃ P st, inClass P st ∧ stageAdmitted P wire st) →
            (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)),
              inClass P st → stageAdmitted P wire st →
              inClass (P.plus c 1)
                  (st.next X.scheme (X.relations βf β lay) (breakReport st v)) ∧
                stageAdmitted (P.plus c 1) wire
                  (st.next X.scheme (X.relations βf β lay) (breakReport st v))) →
            X.two_slot_additive_fold_knowledge βf β lay wire inClass c 0

theorem v1TwoSlotStepsAdditiveKernel :
    V1TwoSlotStepsAdditiveKernel 9 nine_children ∧ V1TwoSlotStepsAdditiveKernel 10 ten_children :=
  ⟨fun h8 seed circuits B lays words βf β hβ =>
      (v1Steps h8 9 nine_children seed circuits B lays words).additive_fold_of_kernel βf β
        (v1StepLayout h8 9 nine_children seed circuits B lays words) hβ
        FixedSetupKernel.commitment_card_lt,
    fun h8 seed circuits B lays words βf β hβ =>
      (v1Steps h8 10 ten_children seed circuits B lays words).additive_fold_of_kernel βf β
        (v1StepLayout h8 10 ten_children seed circuits B lays words) hβ
        FixedSetupKernel.commitment_card_lt⟩

/-- `two_slot_additive_fold_knowledge` at a class with stages, and its three consumers there,
for any two-slot scheme with sound step circuits and a key with more Boolean inputs than
commitments. -/
private theorem classes_of {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
    [Fact (NonSquare q r)] [NeZero N] (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (lay : ∀ kind, X.Layout kind) (sound : ∀ kind, X.StepSound kind (lay kind))
    (hcap : X.cap ≤ Params.TwoSlot.cap)
    (fits : Params.TwoSlot.limit X.K Params.TwoSlot.cap ≤ Params.TwoSlot.digitRange X.K)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (βf β : ℕ) (hβ : 1 ≤ β) (base : StageWire X.types)
    (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ)
    (hn : ∀ t, (A.claim t).steps ≤ n) :
    ∃ bits width,
      X.two_slot_additive_fold_knowledge βf β lay (StageIndexedTape.wire base)
        (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩ 0 ∧
      tableClass X.scheme (X.relations βf β lay) base bits width
        (FiniteStageAdvance.boundedProfile bits width) (A.stage X.scheme fun _ _ W => W) ∧
      stageAdmitted (FiniteStageAdvance.boundedProfile bits width) (StageIndexedTape.wire base)
        (A.stage X.scheme fun _ _ W => W) ∧
      (∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
        tableClass X.scheme (X.relations βf β lay) base bits width
          (FiniteStageAdvance.boundedProfile bits width) ch.last ∧
        stageAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base) ch.last ∧
        ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck = ∅) ∧
      Assumption1 X.scheme (X.relations βf β lay)
        (FoldOfStage (StageIndexedTape.wire base)
          (tableClass X.scheme (X.relations βf β lay) base bits width))
        (Prepends X.scheme (X.relations βf β lay) (StageIndexedTape.wire base)
          (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩) 0 ∧
      ∀ (claim : Claim X.types (Slots X.shape.AccWitness)) (f : FoldClaim X.types),
        tableClass X.scheme (X.relations βf β lay) base bits width
          (FiniteStageAdvance.boundedProfile bits width) (hardwired claim f) →
        f.Accepted X.scheme (X.relations βf β lay) → ∃ o, f.Extracted (X.relations βf β lay) o := by
  obtain ⟨bits, width, fold, first, computed⟩ :=
    X.additive_fold_classes βf β lay hβ wide base (A.stage X.scheme fun _ _ W => W)
  obtain ⟨ch, -, member, -, lost⟩ := LaneTwoSlotIVC.knowledgeSound_of_additive_fold lay sound
    hcap fits βf β fold _ A n first computed hn
  rw [MachineProfile.plus_none] at member
  refine ⟨bits, width, fold, first, computed,
    ⟨ch, member, member.stage, Finset.card_eq_zero.mp ?_⟩,
    LaneTwoSlotIVC.assumption1_of_additive_fold fold, fun claim f allowed accepted =>
      LaneTwoSlotIVC.opening_of_additive_fold fold zero_lt_one _ claim f allowed allowed.stage
        accepted⟩
  simpa using lost

/-- `two_slot_additive_fold_knowledge` holds at v1 with `K` children at a class with stages,
and its three consumers hold there. Hypotheses: the block's rows from `firstRow` end within
`2^25`, a Module-SIS bound `β ≥ 1`, stage encodings `base` with tapes encoded by their index,
and claims of at most `n < q` steps. Conclusion: stage encodings exist, and some `bits` and
`width` give
the assumption with error zero and no overhead at `tableClass`, the class of the table profile
`boundedProfile bits width` and the stages of `stageBounded`; the adversary's first stage in
that class, and one machine within that profile that computes it; by
`V1TwoSlotStepsAdditiveLongRun`, `n` extractors after which the last stage is in the class, one
machine within the profile computes it and no tape carries an accepted claim without the
witnesses of a valid run, two preimages with one hash or a Module-SIS solution; `Assumption1`
with error zero for the pending folds of the class; and an opening or a Module-SIS solution for
every accepted fold claim whose hardwired stage is in the class. The extractor writes one kernel
vector of the key and the machine is a table over every record the stage reaches, so the chain
ends on a Module-SIS solution wherever a fold was pending. -/
def V1TwoSlotStepsAdditiveClasses (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    Nonempty (StageWire X.types) ∧
    ∀ (βf β : ℕ), 1 ≤ β → ∀ (base : StageWire X.types)
      (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ), n < Q →
      (∀ t, (A.claim t).steps ≤ n) →
      ∃ bits width,
        X.two_slot_additive_fold_knowledge βf β lay (StageIndexedTape.wire base)
          (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩ 0 ∧
        tableClass X.scheme (X.relations βf β lay) base bits width
          (FiniteStageAdvance.boundedProfile bits width) (A.stage X.scheme fun _ _ W => W) ∧
        stageAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base) (A.stage X.scheme fun _ _ W => W) ∧
        (∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          tableClass X.scheme (X.relations βf β lay) base bits width
            (FiniteStageAdvance.boundedProfile bits width) ch.last ∧
          stageAdmitted (FiniteStageAdvance.boundedProfile bits width)
            (StageIndexedTape.wire base) ch.last ∧
          ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck = ∅) ∧
        Assumption1 X.scheme (X.relations βf β lay)
          (FoldOfStage (StageIndexedTape.wire base)
            (tableClass X.scheme (X.relations βf β lay) base bits width))
          (Prepends X.scheme (X.relations βf β lay) (StageIndexedTape.wire base)
            (tableClass X.scheme (X.relations βf β lay) base bits width) ⟨0, 0, 0⟩) 0 ∧
        ∀ (claim : Claim X.types (Slots X.shape.AccWitness)) (f : FoldClaim X.types),
          tableClass X.scheme (X.relations βf β lay) base bits width
            (FiniteStageAdvance.boundedProfile bits width) (hardwired claim f) →
          f.Accepted X.scheme (X.relations βf β lay) →
          ∃ o, f.Extracted (X.relations βf β lay) o

theorem v1TwoSlotStepsAdditiveClasses :
    V1TwoSlotStepsAdditiveClasses 9 nine_children 286860 ∧
      V1TwoSlotStepsAdditiveClasses 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR =>
      ⟨(v1Steps h8 9 nine_children seed circuits B lays words).exists_stageWire,
        fun βf β hβ base A n _ hn =>
          classes_of (v1Steps h8 9 nine_children seed circuits B lays words)
            (v1StepLayout h8 9 nine_children seed circuits B lays words)
            (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR) le_rfl
            Params.TwoSlot.fits_nine FixedSetupKernel.commitment_card_lt βf β hβ base A n hn⟩,
    fun h8 seed circuits B lays words hR =>
      ⟨(v1Steps h8 10 ten_children seed circuits B lays words).exists_stageWire,
        fun βf β hβ base A n _ hn =>
          classes_of (v1Steps h8 10 ten_children seed circuits B lays words)
            (v1StepLayout h8 10 ten_children seed circuits B lays words)
            (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR) le_rfl
            Params.TwoSlot.fits_ten FixedSetupKernel.commitment_card_lt βf β hβ base A n hn⟩⟩

/-- A scheme's types with one value of each kind, no fresh witness and no break. -/
abbrev unopenedTypes : Types := ⟨Unit, Unit, Unit, Unit, Unit, Unit, Unit, Unit, Empty, Empty⟩

/-- The scheme on `unopenedTypes` whose fold verifier accepts everything. -/
noncomputable def unopenedScheme : Scheme unopenedTypes where
  key := ()
  verify _ _ _ _ _ := some ()
  default := ()
  step _ _ := ()
  valid _ _ := True
  hash _ := ()
  out _ := ()
  decEq := Classical.decEq _

/-- The relations on `unopenedTypes`: every running instance is opened, and no fresh one. -/
def unopenedRelations : Relations unopenedTypes where
  running _ _ _ := True
  fresh _ w := w.elim
  read w := w.elim
  breaks b := b.elim

/-- `AdditiveStep` fails for a concrete scheme: for `unopenedScheme`, whose fold claim is
accepted and has no opening and no break, the premise is false at the class of all stages for
every stage encoding, overhead and error below one. Stage encodings of the scheme exist. -/
theorem unopened_not_additiveStep :
    Nonempty (StageWire unopenedTypes) ∧
      ∀ (wire : StageWire unopenedTypes) (c : MachineProfile) (ε : ℝ), ε < 1 →
        ¬ AdditiveStep unopenedScheme unopenedRelations wire (fun _ _ => True) c ε := by
  refine ⟨exists_stageWire unopenedTypes, fun wire c ε small => ?_⟩
  let claim : Claim unopenedTypes Unit := ⟨0, (), (), none⟩
  let f : FoldClaim unopenedTypes := ⟨0, (), (), (), (), ()⟩
  refine not_additiveStep_of_unopened wire small
    ⟨(wire.stage.encode (claim, .fold 1 claim.z0 claim.zn [] f)).length + 14, 0,
      Polynomial.X + 2⟩ claim f trivial
    (hardwired_admitted wire _ claim f le_rfl fun n => by simp) ⟨rfl, trivial⟩ ?_
  rintro (⟨-, w⟩ | b)
  · exact w.elim
  · exact b.elim

/-- `AdditiveStep` holds at the empty class for the same scheme, at every stage encoding,
overhead and error. -/
theorem unopened_additiveStep_empty (wire : StageWire unopenedTypes) (c : MachineProfile)
    (ε : ℝ) : AdditiveStep unopenedScheme unopenedRelations wire (fun _ _ => False) c ε :=
  additiveStep_empty wire c ε

end ProtogaLattice.Tests.TwoSlotLongRun

#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveLongRun
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveAssumption1
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveKernel
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.classes_of private_in tests.V1.TwoSlotLongRun
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveClasses
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.unopened_not_additiveStep
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.unopened_additiveStep_empty
