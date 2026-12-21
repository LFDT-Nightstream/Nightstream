import ProtogaLattice.Proofs.Folding.Lane.Phases
import tests.Meta.AxiomAudit

/-! # Online lane messages and the same messages on a supplied path -/

namespace ProtogaLattice.Tests.ExecPhases

open Exec Exec.LaneRounds Protocols

/-- The one-pass lane loop returns every reference challenge and the final transcript.
Its retained messages and a batch on any supplied path have the reference encodings. -/
def LanePhaseExecution : Prop :=
  ∀ {q r n : ℕ} [Fact q.Prime] (H : Transcript → Nat → List UInt8) (w : ℕ)
      (s : Phase (Fq2 q r) n) (p : SumcheckProverC (Fq2 q r) n)
      (_same : ∀ ρ i, (s.prover.msgs ρ i).toPoly = (p.msgs ρ i).toPoly) (tr : Transcript),
    let z := s.play H w tr
    (List.ofFn z.draws, z.last) = scRoundsProve H "sum/round" "sum/r" (fun _ => w) p n tr [] ∧
    (∀ i, compress w (z.messages.get i) = compress w (p.msgs z.draws i)) ∧
    ∀ ρ i, compress w ((s.batch ρ).get i) = compress w (p.msgs ρ i)

theorem lanePhaseExecution : LanePhaseExecution := by
  intro q r n _ H w s p same tr z
  let alt := s.replace same
  refine ⟨(s.play_eq H w tr).symm.trans ?_, ?_, ?_⟩
  · exact congrFun (congrFun (congrFun (alt.rounds H "sum/round" "sum/r" (fun _ => w)) n) tr) []
  · intro i
    rw [show z.messages.get = _ from s.play_messages H w tr]
    exact alt.path w z.draws i
  · intro ρ i
    rw [Phase.batch_eq]
    exact alt.path w ρ i

end ProtogaLattice.Tests.ExecPhases

#audit_axioms ProtogaLattice.Tests.ExecPhases.lanePhaseExecution
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.msgs_send
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.batch_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.ofSteps_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.mix_msgs
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.followedBy_msgs
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.play_messages
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.play_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.compose_eq
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.msgs_cast
#audit_axioms ProtogaLattice.Exec.LaneRounds.Phase.after_first
