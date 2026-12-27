import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotClasses
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import tests.V1.TwoSlotClosed

/-!
# Machine classes at which the class hypotheses of the two-slot knowledge theorem hold at v1

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5, and
`paper/decisions/DR-020-refresh.md`, section 5. `V1TwoSlotStepsKnowledge` takes `Assumption1` and
`Closed` for classes of fold adversaries, stages and extractors that its caller chooses. This
target names classes of machines at which both hold at v1 and which hold the first stage of any
adversary, and applies `V1TwoSlotStepsKnowledge` at them. The `def … : Prop` states the claim, and
the `theorem` after it proves it from the library.

The classes hold because v1's key has a kernel vector of norm at most `1`, which the extractor
writes and which counts as an extraction. The target shows that the hypotheses of
`V1TwoSlotStepsKnowledge` are satisfiable at nonempty classes. It is not a security statement:
its extractor finds nothing.

* `V1TwoSlotStepsKnowledgeClasses`: for every adversary and every Module-SIS bound `β ≥ 1`, some
  machine classes hold its first stage, satisfy `Assumption1` with error zero and `Closed`, and
  give a chain of extractors of those classes with no failure.
-/

namespace ProtogaLattice.Tests.TwoSlotClasses

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Exec.Circuit ProtogaLattice.Tests.TwoSlotClosed

attribute [local instance] fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- The class hypotheses of `V1TwoSlotStepsKnowledge` at v1 with `K` children hold together at
classes of machines that hold the first stage of any adversary. Hypotheses: the block's rows from
`firstRow` end within `2^25`, a Module-SIS bound `β ≥ 1`, stage encodings `base` with tapes
encoded by their index, and claims of at most `n` steps. Conclusion: some budgets `m`, `bits` and
`width` give `Assumption1` with error zero for the fold adversaries that one table machine within
`boundedProfile bits width` computes and the extractors within the constant-output profile `m`;
`Closed` for those classes and the stages of `stageBounded`; the adversary's first stage in that
class; and, by `V1TwoSlotStepsKnowledge` at these classes, `n` extractors of the class after which
no tape carries an accepted claim without the witnesses of a valid run, two preimages with one
hash or a Module-SIS solution. The extractor writes one kernel vector of the key, so the chain
ends on a Module-SIS solution wherever a fold was pending. -/
def V1TwoSlotStepsKnowledgeClasses (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ), 1 ≤ β → ∀ (base : StageWire X.types)
      (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ), (∀ t, (A.claim t).steps ≤ n) →
      ∃ m bits width,
        Assumption1 X.scheme (X.relations βf β lay)
          (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
            (StageIndexedTape.wire base))
          (extractorEfficient (ConstantOutput.profile m) (StageIndexedTape.wire base)) 0 ∧
        Closed X.scheme (X.relations βf β lay)
          (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
            (StageIndexedTape.wire base))
          (stageBounded X.scheme (X.relations βf β lay) base bits width)
          (extractorEfficient (ConstantOutput.profile m) (StageIndexedTape.wire base)) ∧
        stageBounded X.scheme (X.relations βf β lay) base bits width
          (A.stage X.scheme fun _ _ W => W) ∧
        ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          ch.Efficient
              (extractorEfficient (ConstantOutput.profile m) (StageIndexedTape.wire base)) ∧
            ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck = ∅

theorem v1TwoSlotStepsKnowledgeClasses :
    V1TwoSlotStepsKnowledgeClasses 9 nine_children 286860 ∧
      V1TwoSlotStepsKnowledgeClasses 10 ten_children 305452 := by
  refine ⟨fun h8 seed circuits B lays words hR βf β hβ base A n hn => ?_,
    fun h8 seed circuits B lays words hR βf β hβ base A n hn => ?_⟩
  · obtain ⟨m, bits, width, fold, closed, first⟩ :=
      (v1Steps h8 9 nine_children seed circuits B lays words).knowledge_classes βf β
        (v1StepLayout h8 9 nine_children seed circuits B lays words) hβ
        FixedSetupKernel.commitment_card_lt base (A.stage _ fun _ _ W => W)
    obtain ⟨ch, efficient, lost⟩ := v1TwoSlotStepsKnowledge.1 h8 seed circuits B lays words hR βf
      β _ _ _ 0 fold closed A n first hn
    refine ⟨m, bits, width, fold, closed, first, ch, efficient, Finset.card_eq_zero.mp ?_⟩
    simpa using lost
  · obtain ⟨m, bits, width, fold, closed, first⟩ :=
      (v1Steps h8 10 ten_children seed circuits B lays words).knowledge_classes βf β
        (v1StepLayout h8 10 ten_children seed circuits B lays words) hβ
        FixedSetupKernel.commitment_card_lt base (A.stage _ fun _ _ W => W)
    obtain ⟨ch, efficient, lost⟩ := v1TwoSlotStepsKnowledge.2 h8 seed circuits B lays words hR βf
      β _ _ _ 0 fold closed A n first hn
    refine ⟨m, bits, width, fold, closed, first, ch, efficient, Finset.card_eq_zero.mp ?_⟩
    simpa using lost

end ProtogaLattice.Tests.TwoSlotClasses

#audit_axioms ProtogaLattice.Tests.TwoSlotClasses.v1TwoSlotStepsKnowledgeClasses
