import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotLongRun
import ProtogaLattice.Proofs.Security.ModuleSIS.FixedSetupKernel
import tests.V1.TwoSlotClosed

/-!
# Long runs of the two-slot IVC at v1 from one additive knowledge assumption on a fold

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5, and
`paper/decisions/DR-020-refresh.md`, section 5. `Proofs.IVC.Scheme.TwoSlotLongRun` states
`two_slot_additive_fold_knowledge` and proves Lemma 17's conclusion from it. These targets are its
statements on `v1Steps`, where both step circuits are sound, the cap is `64` and the honest bound
fits `K` digits, so the assumption is the one hypothesis left on the fold. Each `def … : Prop`
states one claim, and the `theorem` after it proves it from the library. Nothing here proves the
assumption.

* `V1TwoSlotStepsAdditiveLongRun`: for claims of at most `n < q` steps, `n` extractors leave one
  machine of control `P.control + n * c.control`, random tape `P.tape + n • c.tape` and expected
  time `P.time + n • c.time` that computes the last stage, with at most an `n * ε` share of
  failures.
* `V1TwoSlotStepsAdditiveAssumption1`: the assumption gives `Assumption1` at the same error.
* `V1TwoSlotStepsAdditiveKernel`: v1's key is wide enough that some vector is a break at every
  Module-SIS bound `β ≥ 1`, and every break satisfies the assumption with no error once the
  overhead pays for writing it over each pending fold.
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
`two_slot_additive_fold_knowledge` for the class `inClass`, the overhead `c` and the error `ε`;
one machine within `P` computes the adversary's first stage; and the profiles of control
`P.control + k * c.control`, random tape `P.tape + k • c.tape` and expected time
`P.time + k • c.time` are in the class for `k < n`. No hypothesis is left on either step circuit,
on `Assumption1` or on closure. Conclusion: some `n` extractors keep the stage after `k` of them
within the profile at `k`, one machine of control `P.control + n * c.control`, random tape
`P.tape + n • c.tape` and expected time `P.time + n • c.time` computes the last stage, and at most
an `n * ε` share of the last stage's tapes carry an accepted claim without the witnesses of a
valid run, two preimages with one hash or a Module-SIS solution. The proof does not read
`n < q`: it keeps the claim to runs whose step counter the state hash holds. -/
def V1TwoSlotStepsAdditiveLongRun (K : ℕ) (hK : K + 1 < 2 ^ 32) (firstRow : ℕ) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    firstRow + B.rows.length ≤ 2 ^ 25 →
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (wire : StageWire X.types) (inClass : MachineProfile → Prop)
      (c : MachineProfile) (ε : ℝ),
      X.two_slot_additive_fold_knowledge βf β lay wire inClass c ε →
      ∀ (P : MachineProfile) (A : Adversary X.types (Slots X.shape.AccWitness)) (n : ℕ), n < Q →
        (∀ k < n, inClass
          ⟨P.control + k * c.control, P.tape + k • c.tape, P.time + k • c.time⟩) →
        stageAdmitted P wire (A.stage X.scheme fun _ _ W => W) →
        (∀ t, (A.claim t).steps ≤ n) →
        ∃ ch : Chain X.scheme (X.relations βf β lay) (A.stage X.scheme fun _ _ W => W) n,
          ch.Within wire P c 0 ∧
            stageAdmitted ⟨P.control + n * c.control, P.tape + n • c.tape, P.time + n • c.time⟩
              wire ch.last ∧
            ((ch.last.failures X.scheme (X.relations βf β lay) X.finalCheck).card : ℝ) ≤
              n * ε * Fintype.card ch.last.Tape

theorem v1TwoSlotStepsAdditiveLongRun :
    V1TwoSlotStepsAdditiveLongRun 9 nine_children 286860 ∧
      V1TwoSlotStepsAdditiveLongRun 10 ten_children 305452 :=
  ⟨fun h8 seed circuits B lays words hR βf β _ _ _ _ fold P A n _ within hs hn =>
      LaneTwoSlotIVC.knowledgeSound_of_additive_fold
        (v1StepLayout h8 9 nine_children seed circuits B lays words)
        (v1TwoSlotStepsSound.1 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_nine βf β fold P A n within hs hn,
    fun h8 seed circuits B lays words hR βf β _ _ _ _ fold P A n _ within hs hn =>
      LaneTwoSlotIVC.knowledgeSound_of_additive_fold
        (v1StepLayout h8 10 ten_children seed circuits B lays words)
        (v1TwoSlotStepsSound.2 h8 seed circuits B lays words hR) le_rfl
        Params.TwoSlot.fits_ten βf β fold P A n within hs hn⟩

/-- At v1 with `K` children, `two_slot_additive_fold_knowledge` gives the fold's knowledge
soundness (`Assumption1`) at the same error, for the pending folds of the stages in the class and
the extractors that take such a stage one overhead up. -/
def V1TwoSlotStepsAdditiveAssumption1 (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ) (wire : StageWire X.types) (inClass : MachineProfile → Prop)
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
`two_slot_additive_fold_knowledge` with no error for every class and every overhead within which
a machine writes `v` over each pending fold of a stage of the class. -/
def V1TwoSlotStepsAdditiveKernel (K : ℕ) (hK : K + 1 < 2 ^ 32) : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (circuits : Slots (LaneStepCircuit Q 64 6 19 ℓz 4)) (B : Block Q 4)
    (lays : Slots (LaneLayoutC ℓz (2 ^ 19) 64)) (words : Slots (List ℕ)),
    let X := v1Steps h8 K hK seed circuits B lays words
    let lay := v1StepLayout h8 K hK seed circuits B lays words
    ∀ (βf β : ℕ), 1 ≤ β →
      (∃ v : X.shape.Break, (X.relations βf β lay).breaks v) ∧
        ∀ v : X.shape.Break, (X.relations βf β lay).breaks v →
          ∀ (wire : StageWire X.types) (inClass : MachineProfile → Prop) (c : MachineProfile),
            (∀ (P : MachineProfile) (st : Stage X.types (Slots X.shape.AccWitness)), inClass P →
              stageAdmitted P wire st → stageAdmitted (P.plus c 1) wire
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

end ProtogaLattice.Tests.TwoSlotLongRun

#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveLongRun
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveAssumption1
#audit_axioms ProtogaLattice.Tests.TwoSlotLongRun.v1TwoSlotStepsAdditiveKernel
