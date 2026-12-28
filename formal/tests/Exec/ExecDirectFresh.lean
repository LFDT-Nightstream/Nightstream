import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactRegistered
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredRows
import tests.Meta.AxiomAudit

/-!
# Direct-assignment fresh-only compression targets and axiom audit
-/

namespace ProtogaLattice.Tests.ExecDirectFresh

open ProtogaLattice.Math ProtogaLattice.Compression.Game ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.DirectFresh
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Memory
open scoped Matrix

attribute [local instance] ProtogaLattice.Exec.Circuit.fact_nonSquare_v1

/-- A satisfying v1 direct-layout assignment encodes into a valid fresh witness when it has
constant column one, agrees with the public state, vanishes on unused private columns, and is
ternary on width-one private columns. -/
def DirectFreshReconstruct : Prop :=
  ∀ {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
    (Y : ProtogaLattice.Exec.IVC.LaneIVC fieldModulus 2 (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)
    (_ : DirectLayout Y)
    (state : Fin (Y.dk.cs.w + Y.dk.cs.w) → Fin fieldModulus)
    (z : Fin (2 ^ ℓz) → Fin fieldModulus),
    z (binEquiv ℓz (fun _ => false)) = 1 →
    (∀ c ∈ Y.dk.cs.pubSet, toZ (z (binEquiv ℓz c)) = Y.dk.cs.pubVals state c) →
    (∀ c, c ≠ (fun _ => false) → c ∉ Y.dk.cs.pubSet → Y.lay.span.width c = 0 →
      z (binEquiv ℓz c) = 0) →
    (∀ c, c ∉ Y.dk.cs.pubSet → Y.lay.span.width c = 1 →
      toZ (z (binEquiv ℓz c)) * (toZ (z (binEquiv ℓz c)) ^ 2 - 1) = 0) →
    Y.dk.cs.satC z = true →
    FreshOK Y (Y.key *ᵥ Y.lay.encodeLaneC z, state) (Y.lay.encodeLaneC z)

theorem directFreshReconstruct : DirectFreshReconstruct :=
  fun Y hDir state z hZero hPub hUnused hWidth1 hSat =>
    freshOK_of_direct Y hDir state z hZero hPub hUnused hWidth1 hSat

/-- Concrete v1 per-draw soundness density for the 5-piece direct-assignment fresh-only create
(`n = 23`, `d = 8`, `m = 5`, `eCount = 5`, `q = 2^64 − 59`) is strictly below `2^(−120)`. -/
def DirectFreshV1SoundnessBits : Prop :=
  (((23 + 8 + 5 : ℕ) : ℝ) / Fintype.card (Fq2 fieldModulus 2)) < (2 : ℝ) ^ (-120 : ℤ) ∧
    (((5 + 5 + 2 : ℕ) : ℝ) / Fintype.card (Fq2 fieldModulus 2)) < (2 : ℝ) ^ (-120 : ℤ)

theorem directFreshV1SoundnessBits : DirectFreshV1SoundnessBits :=
  directV1_density_lt

example {k : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) (read : ∀ c, (C.lane c).Layout)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c))
    (good : ((c : Fin k) → (C.lane c).types.Witness) → Prop) :
    C.OpeningFailed P read hdr good (some (some none)) := Or.inl rfl

example {k : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) (read : ∀ c, (C.lane c).Layout)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c))
    (good : ((c : Fin k) → (C.lane c).types.Witness) → Prop) :
    ¬ C.OpeningFailed P read hdr good (some none) := by simp [RegisteredLanes.OpeningFailed]

end ProtogaLattice.Tests.ExecDirectFresh

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.bool_row_nc
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.zmod_Q_val_of_nc
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.abs_centre_le_one_of_nc
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.freshOK_of_direct
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.coeffPoly_ne_zero_of_exists
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.coeffPoly_natDegree_le
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.batchedFreshGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.batchedFreshGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.batchedFreshGame_ends
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.cubeSum_linear_comb
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.scalarMainGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.scalarMainGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.directV1_density_lt
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectProfile.zero_not_mem_pubSet
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectProfile.clearOne

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.roundTruth
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.fold_eqAt_prefix
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.lineAt_equality
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.equalityFactor_dvd_rounds
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.jointGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.jointGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evidence_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.joined_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.checkpoint_sound

#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.join
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.openingGame_avoids
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.openingGame_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.opening_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousFresh.LaneFrame.opening_real_sound
#audit_axioms ProtogaLattice.Compression.Game.OpeningKnowledge.transfer
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.rowBinding
#audit_axioms ProtogaLattice.Compression.Game.CheckpointOpening.win_le
#audit_axioms ProtogaLattice.Compression.Game.OpeningKnowledge.of_checkpoint
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.ccs_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalCell
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalForm
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.evalMatrix
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.lane_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.list_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.namedLane
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.namedMatrix
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.padded_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.prod_vars_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.realLane
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.realRow
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.rowPastEnd
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.slots_mat
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.mle_weighted
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.opening_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.opening_densityLe

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.RowBinding.assignment
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.registered_ideal_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.compactSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.compactStep
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.v1Step
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.packed_of_bounds

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.directFreshReconstruct
#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.directFreshV1SoundnessBits
