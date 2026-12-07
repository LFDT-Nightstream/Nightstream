import ProtogaLattice.Proofs.History.Extraction.Stage.Physical.Coins
import ProtogaLattice.Proofs.History.Extraction.Stage.Bounded.Closure
import ProtogaLattice.Proofs.IVC.Verifier.Clear.VerifierDepth

/-! # Physical private coins at every extraction step of the v1 clear verifier

HyperNova Lemma 18. The fold hypothesis uses the registered initial support,
root tape bound and the verifier's 64-step cap to fix its machine budgets.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins

open Protocols.IVC

/-- The missing-history bound holds on a chain whose extractors take their actual
private bit strings. The hypotheses bound the initial tapes and records and assume
fold knowledge at the indexed wire's depth-calibrated profile. -/
theorem history (a : Application) (seed : List UInt8) (base : StageWire (a.lane seed).types)
    (p : MachineProfile) (initial : Finset (StageReachBudget.Record a seed)) (rootBits depth : ℕ)
    (A : Adversary (a.lane seed).types (a.lane seed).types.RunningWitness) (ε : ℝ)
    (fold : Assumption1 (a.scheme seed) (a.relation seed)
      (foldAdmitted (BoundedStageClosure.budget ⟨initial,rootBits,min depth 64⟩ base p) (StageIndexedTape.wire base))
      (extractorEfficient p (StageIndexedTape.wire base)) ε)
    (root : Fintype.card A.Tape ≤ 2^rootBits)
    (supports : ∀ t, StageReachBudget.record a seed (A.stage (a.scheme seed) fun _ _ w => w) t ∈ initial)
    (within : ∀ t, clearAccepts a seed (A.claim t) → (A.claim t).steps ≤ depth) :
    ∃ ch : Chain (a.scheme seed) (a.relation seed) (A.stage (a.scheme seed) fun _ _ w => w) (min depth 64),
      ch.Efficient (Efficient p (StageIndexedTape.wire base)) ∧
      ((ch.last.missingWitness (a.scheme seed) (a.relation seed) (clearAccepts a seed)).card : ℝ) ≤
        (min depth 64)*ε*Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme seed) (a.relation seed)).card := by
  let scope : BoundedStageClosure.Scope (StageReachBudget.Record a seed) := ⟨initial,rootBits,min depth 64⟩
  exact FiniteDepthKnowledge.clearWitnessBoundOfAccepted a seed ((assumption_iff ..).mp fold)
    (fun _ _ h => BoundedStageClosure.nifs scope base p h)
    (fun _ st E h efficient => BoundedStageClosure.next scope base p st E h (ordinary efficient))
    A (min depth 64) (BoundedStageClosure.start scope p _ root supports)
    (fun t ok => le_min (within t ok) (ClearVerifierDepth.accepted_steps a seed _ ok))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins
