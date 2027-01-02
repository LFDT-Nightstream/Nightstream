import ProtogaLattice.Claims.TwoAccumulator
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.Meta.AxiomAudit

/-!
# The open propositions of the two-slot scheme: degenerate parameters refute them

An audit proved seven open propositions of the two-slot scheme outright at a parameter with no
content: an adversary's class that admits no machine, with the error `-1`, and for the two
propositions on variant R also a negative error of the compiled steps. Each proposition now
states that its error is not negative and that its class has a member, and the two on variant
R state the soundness of the compiled steps. This file states the negation of each of those
proofs, at the audit's parameters.

Four propositions have no hypothesis, and the audit's statement is refuted as it stood:

* `sponge_attack_refuted`: `two_slot_sponge_collision` at a profile with no control.
* `trace_coverage_attack_refuted`: `two_slot_trace_coverage` at a profile with no control.
* `tree_coverage_attack_refuted`: `two_slot_fold_tree_coverage` at the class with no
  adversary.
* `additive_attack_refuted`: `two_slot_additive_fold_knowledge` at the class with no stage.

Three have hypotheses on the instance, and hold with no content where one fails. They are
refuted at the deployed v1 instance of variant R with nine children, for every block that fits,
where `v1RTransferPremises` proves the hypotheses:

* `V1ROpenAttacksRefuted`, `v1ROpenAttacksRefuted`: **the statement**:
  `two_slot_ideal_sponge_collision`, `two_slot_recursion_transfer` and
  `two_slot_direct_close_transfer` are false at an adversary's profile with no control and at
  a negative error, and the two transfers are false at every error of the compiled steps that
  the steps are not sound within.
* `neg_error_unsound`: at that instance no compiled step is sound within an error that is
  negative at no query, so the last line covers the audit's error `-1`.

`OpenSecurity.adaptive_ivc`, `msis_advantage` and `state_hash_advantage` are not repaired:
they hold at a profile with no control at every error (`unrepaired_hold_of_no_control`).
-/

namespace ProtogaLattice.Tests.TwoSlotROpenAttacks

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Unconditional

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (Exec.NonSquare q r)]
  [NeZero N] (X : Exec.IVC.LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

theorem sponge_attack_refuted (pair : Encoding (HashInput X.types × HashInput X.types))
    (tape time : Polynomial ℕ) :
    ¬ OpenSecurity.two_slot_sponge_collision X pair ⟨0, tape, time⟩ (-1) :=
  TwoAccumulator.sponge_collision_false_of_no_control X pair tape time (-1)

theorem trace_coverage_attack_refuted {κ m : ℕ} (wire : Exec.TwoSlot.Coverage.Wire κ m)
    (verifier : Exec.TwoSlot.Coverage.Verifier κ m) (cap depth : ℕ)
    (extractCost : MachineProfile) (tape time : Polynomial ℕ) :
    ¬ OpenSecurity.two_slot_trace_coverage wire verifier cap depth ⟨0, tape, time⟩ extractCost
      (-1) :=
  TwoAccumulator.trace_coverage_false_of_no_control wire verifier cap depth tape time
    extractCost (-1)

theorem tree_coverage_attack_refuted (Ch : ChallengeSet (negaNorm q N)) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) :
    ¬ OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay (fun _ => False) Efficient (-1) :=
  TwoAccumulator.tree_coverage_false_of_empty X Ch βf β lay Efficient (-1)

theorem additive_attack_refuted (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind)
    (wire : StageWire X.types) (c : MachineProfile) :
    ¬ OpenSecurity.two_slot_additive_fold_knowledge X βf β lay wire (fun _ _ => False) c (-1) :=
  TwoAccumulator.additive_fold_false_of_empty X βf β lay wire c (-1)

end Unconditional

/-- **No compiled step of the deployed v1 instance is sound within an error that is negative
at no query**, at every seed and kind: the adversary that asks nothing and outputs the zero
statement and proof keeps zero queries, and a share of the permutations is not negative. So the
last line of `V1ROpenAttacksRefuted` applies to every such error, the audit's `-1` included. -/
theorem neg_error_unsound (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (seed : List UInt8) (kind : CircuitKind) {err : ℕ → ℝ}
    (neg : err 0 < 0) :
    ¬ ((v1Scheme base circuits B lays words seed).steps kind).SoundWithin rStepCode
      (rStepCorrector RField) 12 err := by
  refine CompiledStep.not_soundWithin_of_neg _ _ _ (.pure ?_) (OracleComp.QueryBound.pure _ 0) neg
  exact ⟨⟨fun _ _ => 0, default, fun _ => ⟨default, ⟨fun _ => 0, 0, fun _ => 0, fun _ => 0, 0⟩⟩⟩,
    ⟨default, ⟨fun _ => 0, 0, fun _ => 0, fun _ => 0, 0⟩⟩,
    ⟨fun _ => 0, fun _ _ => 0, 0, fun _ _ => 0, fun _ => (default, []), fun _ _ => (default, [])⟩⟩

/-- **The three open propositions with hypotheses on the instance are false at the audit's
parameters, at the deployed v1 instance of variant R.** For every base list, circuits, block
that fits from row 120,278, layouts and lane words, with `v1Instance` and `v1Scheme` as the
family that a seed keys:

* `two_slot_ideal_sponge_collision` is false at an adversary's profile with no control at
  every bound, and at every profile at a negative bound;
* `two_slot_recursion_transfer` and `two_slot_direct_close_transfer`, at every error `err` of
  the compiled steps, are false at an adversary's profile with no control at every `ε`, at
  every profile at a negative `ε`, and at every profile and `ε` where the compiled step of some
  seed and kind is not sound within `err`.

Before the repair each of these propositions held at these parameters. -/
def V1ROpenAttacksRefuted : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    let X := fun seed => v1Instance base circuits B lays words seed
    let R := fun seed => v1Scheme base circuits B lays words seed
    let lay := fun seed kind => rDeployedLayout 9 nine_children (rWords base seed) seed circuits
      B (rCertTags (rWords base seed)) lays words kind
    (∀ (tape time : Polynomial ℕ) (δ : ℚ),
      ¬ OpenSecurity.two_slot_ideal_sponge_collision X R base ⟨0, tape, time⟩ δ) ∧
    (∀ (attackCost : MachineProfile) (δ : ℚ), δ < 0 →
      ¬ OpenSecurity.two_slot_ideal_sponge_collision X R base attackCost δ) ∧
    (∀ (err : CircuitKind → ℕ → ℝ) claim (depth : ℕ) (extractCost : MachineProfile),
      (∀ (tape time : Polynomial ℕ) (ε : ℚ),
        ¬ OpenSecurity.two_slot_recursion_transfer X R lay base rStepCode (rStepCorrector RField)
          err claim depth ⟨0, tape, time⟩ extractCost ε) ∧
      (∀ (attackCost : MachineProfile) (ε : ℚ), ε < 0 →
        ¬ OpenSecurity.two_slot_recursion_transfer X R lay base rStepCode
          (rStepCorrector RField) err claim depth attackCost extractCost ε) ∧
      ∀ (attackCost : MachineProfile) (ε : ℚ) (seed : List UInt8) (kind : CircuitKind),
        ¬ ((R seed).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12 (err kind) →
        ¬ OpenSecurity.two_slot_recursion_transfer X R lay base rStepCode
          (rStepCorrector RField) err claim depth attackCost extractCost ε) ∧
    ∀ (err : CircuitKind → ℕ → ℝ) claim (depth : ℕ) (extractCost : MachineProfile),
      (∀ (tape time : Polynomial ℕ) (ε : ℚ),
        ¬ OpenSecurity.two_slot_direct_close_transfer X R (v1Deciders base) lay base rStepCode
          (rStepCorrector RField) err claim depth ⟨0, tape, time⟩ extractCost ε) ∧
      (∀ (attackCost : MachineProfile) (ε : ℚ), ε < 0 →
        ¬ OpenSecurity.two_slot_direct_close_transfer X R (v1Deciders base) lay base rStepCode
          (rStepCorrector RField) err claim depth attackCost extractCost ε) ∧
      ∀ (attackCost : MachineProfile) (ε : ℚ) (seed : List UInt8) (kind : CircuitKind),
        ¬ ((R seed).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12 (err kind) →
        ¬ OpenSecurity.two_slot_direct_close_transfer X R (v1Deciders base) lay base rStepCode
          (rStepCorrector RField) err claim depth attackCost extractCost ε

theorem v1ROpenAttacksRefuted : V1ROpenAttacksRefuted := by
  intro base circuits B lays words fits
  obtain ⟨params, outputs, word, stepSound, ranged, compiles, -, positions⟩ :=
    v1RDirectCloseTransferPremises base circuits B lays words fits
  exact ⟨fun tape time δ =>
      TwoAccumulator.ideal_sponge_collision_false_of_no_control _ _ _ params outputs word tape
        time δ,
    fun attackCost _ neg =>
      TwoAccumulator.ideal_sponge_collision_false_of_neg _ _ _ params outputs word attackCost neg,
    fun _ _ _ _ =>
      ⟨fun tape time _ => TwoAccumulator.recursion_transfer_false_of_no_control params outputs
          word stepSound ranged compiles tape time,
        fun _ _ neg => TwoAccumulator.recursion_transfer_false_of_neg params outputs word
          stepSound ranged compiles neg,
        fun _ _ _ _ unsound => TwoAccumulator.recursion_transfer_false_of_unsound params outputs
          word stepSound ranged compiles unsound⟩,
    fun _ _ _ _ =>
      ⟨fun tape time _ => direct_close_transfer_false_of_no_control params outputs word
          stepSound ranged compiles positions tape time,
        fun _ _ neg => direct_close_transfer_false_of_neg params outputs word stepSound ranged
          compiles positions neg,
        fun _ _ _ _ unsound => direct_close_transfer_false_of_unsound params outputs word
          stepSound ranged compiles positions unsound⟩⟩

/-- The three open propositions of `main` that bound every machine of a profile hold at a
profile with no control at every error, a negative one included: they are not repaired. -/
theorem unrepaired_hold_of_no_control (depth : ℕ) (wire : AdaptiveFoldGame.Wire)
    (extractCost : MachineProfile) (tape time : Polynomial ℕ) (ε : ℚ) :
    OpenSecurity.adaptive_ivc depth wire ⟨0, tape, time⟩ extractCost ε ∧
      OpenSecurity.msis_advantage wire ⟨0, tape, time⟩ ε ∧
      OpenSecurity.state_hash_advantage wire ⟨0, tape, time⟩ ε :=
  ⟨fun _ _ admitted => (MachineProfile.not_admits_of_no_control tape time _ _ admitted).elim,
    fun _ _ admitted => (MachineProfile.not_admits_of_no_control tape time _ _ admitted).elim,
    fun _ _ admitted => (MachineProfile.not_admits_of_no_control tape time _ _ admitted).elim⟩

end ProtogaLattice.Tests.TwoSlotROpenAttacks

#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.sponge_attack_refuted
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.trace_coverage_attack_refuted
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.tree_coverage_attack_refuted
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.additive_attack_refuted
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.neg_error_unsound
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.v1ROpenAttacksRefuted
#audit_axioms ProtogaLattice.Tests.TwoSlotROpenAttacks.unrepaired_hold_of_no_control
