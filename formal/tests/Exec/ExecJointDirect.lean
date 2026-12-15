import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint
import tests.Meta.AxiomAudit

/-!
# Joint execution from the direct opening

DR-034 and DR-038. A prover may select any registered batch subject to
a common limit on the number of draws per group and in the main game.
-/

namespace ProtogaLattice.Tests.ExecJointDirect

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.Circuit ProtogaLattice.Math ProtogaLattice.Exec

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2

/-- DR-038. For a fitting, registered one-step batch, clearing the direct
rows extracts joined evidence. Any lane without an execution gives a joint
digest or IVC state hash collision from that same packed table. -/
def V1JointDirectExecution : Prop :=
  ∀ (draws : ℕ) (r : Joint.Registered draws) (W : ℕ → ZMod Q),
    Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars →
    r.Extracted W ∧ (r.FalseClaim → r.Collision W)

theorem v1JointDirectExecution : V1JointDirectExecution := by
  intro draws r W clear
  have found := r.extracted W clear
  exact ⟨found, fun h => r.collision h found⟩

/-- DR-034 and DR-038. For prover-selected registered one-step batches under
the Akita checkpoint coupling, the probability of a false execution is at most
the restoration loss plus the accepted miss, returned break and extracted
hash collision probabilities. -/
def V1JointDirectCheckpoint : Prop :=
  ∀ (draws queries : ℕ) (Certificate Break : Type)
    (c : CheckpointOpening (Joint.game draws) queries Certificate Break),
    @chance _ c.finite (fun t => Joint.FalseClaim (c.actual t)) ≤
      queries * (draws / (Fintype.card E : ℝ)) + (@chance _ c.finite c.Miss +
      @chance _ c.finite c.Collision) + @chance _ c.finite (fun t => Joint.Collision (c.actual t))

theorem v1JointDirectCheckpoint : V1JointDirectCheckpoint :=
  fun _ _ _ _ c => Joint.checkpoint c

end ProtogaLattice.Tests.ExecJointDirect

#audit_axioms ProtogaLattice.Tests.ExecJointDirect.v1JointDirectExecution
#audit_axioms ProtogaLattice.Tests.ExecJointDirect.v1JointDirectCheckpoint
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.pieces
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.arity
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.rows
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.extracted
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.batchDegree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.density
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.collision
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.ideal
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.cover
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.checkpoint
