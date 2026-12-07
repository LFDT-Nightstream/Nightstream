import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.PathProbe

/-! # Checking replay evidence against the seeded v1 commitment matrix -/

namespace ProtogaLattice.Exec.IVC.CheckpointKernelCheck

open AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Math Relations
open scoped Matrix
set_option maxRecDepth 4000
attribute [local irreducible] Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)

def kernel (w : Fin (2^19) → RqC Q 64) : Bool :=
  decide (w ≠ 0) && decide (∀ i, RqC.infNorm (w i) ≤ Params.v1.chainMSIS) &&
    decide ((a.lane seed).key *ᵥ w = 0)

theorem kernel_iff (w : Fin (2^19) → RqC Q 64) :
    kernel a seed w = true ↔ (a.relation seed).breaks w := by
  let M := (a.lane seed).key
  let v := fun i => RqC.toRq (w i)
  have nz : w = 0 ↔ v = 0 := by
    constructor
    · intro h; subst w; exact funext fun _ => RqC.toRq_zero
    · intro h; exact funext fun i => RqC.toRq_injective ((congrFun h i).trans RqC.toRq_zero.symm)
  have equation : M *ᵥ w = 0 ↔ M.map RqC.toRq *ᵥ v = 0 := by
    constructor
    · intro h; funext i
      rw [← RqC.toRq_commit, RqC.commit_eq_mulVec,h]
      exact RqC.toRq_zero
    · intro h; funext i
      apply RqC.toRq_injective
      rw [← RqC.commit_eq_mulVec,RqC.toRq_commit]
      exact (congrFun h i).trans RqC.toRq_zero.symm
  change _ ↔ IsMSISSolution (negaNorm Q 64) (M.map RqC.toRq) Params.v1.chainMSIS v
  simp only [kernel,Bool.and_eq_true,decide_eq_true_eq,IsMSISSolution,NormModel.vecNorm_le_iff,negaNorm_norm,v,RqC.infNorm_eq_negaInfNorm]
  exact ⟨fun h => ⟨nz.not.mp h.1.1,equation.mp h.2,h.1.2⟩,fun h => ⟨⟨nz.not.mpr h.1,h.2.2⟩,equation.mpr h.2.1⟩⟩

noncomputable def difference (l r z : Leaf) : Fin (2^19) → RqC Q 64 :=
  let d := (l.1-r.1) • z.2 + (r.1-z.1) • l.2 + (z.1-l.1) • r.2
  fun i => RqC.ofRq (d i)

end ProtogaLattice.Exec.IVC.CheckpointKernelCheck
