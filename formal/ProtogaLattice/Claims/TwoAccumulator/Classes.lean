import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotClasses
import ProtogaLattice.Proofs.Folding.TwoSlot.Reference

/-! # Machine classes at which the class hypotheses of the two-slot knowledge claims hold -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.AdaptiveFoldGame
  ProtogaLattice.Protocols.TwoSlot.LocalWalk

/-- The class hypotheses of `lane_knowledge_sound` hold together at classes of machines that hold
the first stage of any adversary. Take a key with more Boolean inputs than commitments, a
Module-SIS bound `β ≥ 1` and stage encodings `base`, with tapes encoded by their index. For every
adversary, some budgets `n`, `bits` and `width` give the three hypotheses: `Assumption1` with
error zero for the fold adversaries that one machine within
`FiniteStageAdvance.boundedProfile bits width` computes, a table over the inputs of at most
`bits` bits, and the extractors within the constant-output profile `n`; `Closed` for those two classes and the stages of `stageBounded`, which have at most
`2^bits` tapes and reach only records of at most `width` bits; and the adversary's first stage in
that class. The extractor writes one kernel vector of the key, which counts as an extraction. The
claim says that the hypotheses are satisfiable at nonempty classes, not that an extractor finds
its output. -/
theorem lane_knowledge_sound_classes {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (A : Adversary X.types (Slots X.shape.AccWitness)) :
    ∃ n bits width,
      Assumption1 X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) 0 ∧
      Closed X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (stageBounded X.scheme (X.relations βf β lay) base bits width)
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) ∧
      stageBounded X.scheme (X.relations βf β lay) base bits width
        (A.stage X.scheme fun _ _ W => W) :=
  X.knowledge_classes βf β lay hβ wide base (A.stage X.scheme fun _ _ W => W)

/-- The class hypotheses of `knowledge_sound_of_tree_coverage` and `assumption1_of_tree_coverage`
hold together at the classes of `lane_knowledge_sound_classes`. For a key with more Boolean
inputs than commitments, a Module-SIS bound `β ≥ 1` and every adversary, some budgets give
`OpenSecurity.two_slot_fold_tree_coverage` with error zero, `Closed` and the adversary's first
stage in its class. The search returns no tree and its extractor writes one kernel vector. -/
theorem tree_coverage_classes {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (Ch : ChallengeSet (negaNorm q N))
    (βf β : ℕ) (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (base : StageWire X.types) (A : Adversary X.types (Slots X.shape.AccWitness)) :
    ∃ n bits width,
      OpenSecurity.two_slot_fold_tree_coverage X Ch βf β lay
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) 0 ∧
      Closed X.scheme (X.relations βf β lay)
        (foldAdmitted (FiniteStageAdvance.boundedProfile bits width)
          (StageIndexedTape.wire base))
        (stageBounded X.scheme (X.relations βf β lay) base bits width)
        (extractorEfficient (ConstantOutput.profile n) (StageIndexedTape.wire base)) ∧
      stageBounded X.scheme (X.relations βf β lay) base bits width
        (A.stage X.scheme fun _ _ W => W) :=
  X.tree_coverage_classes Ch βf β lay hβ wide base (A.stage X.scheme fun _ _ W => W)

/-- The class hypotheses of `reference_from_a1` hold together at the two-slot scheme, for a key
with more Boolean inputs than commitments and a Module-SIS bound `β ≥ 1`. For every one-fold
adversary projected from a uniform finite tape and any encodings, some control and
constant-output budget `n` give `Assumption1` with error zero for the fold adversaries that one
machine of that control computes in one step more than its input's length, and the projected
adversary in that class.
The extractor writes one kernel vector of the key. -/
theorem reference_from_a1_classes {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q]
    [Fact (Nat.Prime q)] [Fact (NonSquare q r)] [NeZero N]
    (X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (βf β : ℕ)
    (lay : (kind : CircuitKind) → X.Layout kind) (hβ : 1 ≤ β)
    (wide : Fintype.card (Fin κ → Fin N → ZMod q) < Fintype.card (Fin (2 ^ ℓ₁) → Bool))
    (wire : StageWire X.types) {V Tape : Type} [Fintype Tape] [Nonempty Tape]
    (attempt : V → Option (FoldClaim X.types)) (v : Tape → V) :
    ∃ n control,
      Assumption1 X.scheme (X.relations βf β lay)
        (foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire)
        (extractorEfficient (ConstantOutput.profile n) wire) 0 ∧
      foldAdmitted ⟨control, 0, Polynomial.X + 1⟩ wire (projected attempt v) :=
  X.fold_classes βf β lay hβ wide wire (projected attempt v)

end ProtogaLattice.Claims.TwoAccumulator
