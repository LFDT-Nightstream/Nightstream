import ProtogaLattice.Implementation.Compression.Piecewise.CarryMetadata
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactThreeRun
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CompactRegistered
import tests.Exec.ExecPieceMetadata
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

section ThreeRun

open ProtogaLattice.Compression ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate

local notation "E" => Fq2 fieldModulus 2

/-- For the three-run Small profile and canonical weights, a checkpoint coupling bounds accepted
missing or invalid joined extraction by queries times 32 over the challenge field size plus the
accepted extractor miss and returned-break probabilities. A concrete reduction must identify
those breaks as Module-SIS solutions. -/
def Small512CheckpointSound : Prop := ∀ (C : Frame) (P : DirectProfile (lanes C))
    (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c)) {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (openingGame C P (batch C P hdr small512)
      small512.group (weights C P small512)) queries Certificate Break)
    (_ : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => OpeningFailed C P hdr ((couple real).actual ω)))
    (miss collision : ℝ)
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (_ : Small512Layout C P)
    (_ : Supports C P small512)
    (_ : ∀ c t, t ∈ (lanes C c).dk.cs.terms → t.2.length ≤ 7)
    (_ : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    (real : Real), wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem small512CheckpointSound : Small512CheckpointSound := by
  intro C P hdr Real Certificate Break wins queries couple law miss collision hm hc layout support ccsDeg aligned real
  exact small512_checkpoint_bound C P hdr wins queries couple law hm hc layout support ccsDeg aligned real

example (C : Frame) (P : DirectProfile (lanes C)) (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c)) :
    OpeningFailed C P hdr (some (some none)) := Or.inl rfl

example (C : Frame) (P : DirectProfile (lanes C)) (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c)) :
    ¬ OpeningFailed C P hdr (some none) := by simp [OpeningFailed]

/-- For a prover-selected registered Small frame, the Akita checkpoint coupling bounds accepted
missing or invalid extraction by queries times 32 over the field size plus the accepted-miss and
returned-break probabilities. -/
def RegisteredSmall512Sound : Prop := ∀ {Real Certificate Break : Type}
    (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening registeredGame queries Certificate Break)
    (miss collision : ℝ),
    (∀ real, wins real = @chance _ (couple real).finite
      (fun ω => RegisteredFailure ((couple real).actual ω))) →
    (∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss) →
    (∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision) →
    ∀ real, wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem registeredSmall512Sound : RegisteredSmall512Sound :=
  fun wins queries couple _ _ law hm hc => registered_checkpoint_bound wins queries couple law hm hc

/-- The checkpoint coupling bounds failed extraction from three registered compact Small runs under its miss and collision hypotheses. -/
def CompactRegisteredSmall512Sound : Prop := ∀ {Real Certificate Break : Type}
    (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (gameFor IVC.CompactLane.Direct.ThreeRun.Registered.game) queries Certificate Break)
    (miss collision : ℝ),
    (∀ real, wins real = @chance _ (couple real).finite
      (fun ω => failureFor IVC.CompactLane.Direct.ThreeRun.Registered.failed ((couple real).actual ω))) →
    (∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss) →
    (∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision) →
    ∀ real, wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem compactRegisteredSmall512Sound : CompactRegisteredSmall512Sound :=
  fun wins queries couple _ _ law hm hc => IVC.CompactLane.Direct.ThreeRun.registered_checkpoint_bound wins queries couple law hm hc

end ThreeRun

section Carry

open IVC.PieceWire

private def carryClaim : Bytes :=
  [134, 2, 1, 132, 1, 2, 3, 4, 132, 5, 6, 7, 8, 128, 152, 42] ++ List.replicate 42 0

#guard (IVC.CarryInner.readClaim 17 (fun _ => none) carryClaim).map
  (fun (c, rest) => (c.steps.toNat, c.segments.toNat, (c.finalWords 41).val, rest)) ==
    some (2, 1, 0, [])
#guard (IVC.CarryInner.readClaim 17 (fun _ => none) carryClaim.dropLast).isNone
#guard (IVC.PieceInner.readClaim 17 (fun _ => none) carryClaim).isNone

private def carryEnvelope (version : UInt8) : Bytes :=
  [133] ++ ExecPieceMetadata.metadataBytes ++ [131, version, 133, 130] ++
    ExecPieceInner.header 0 ++ ExecPieceInner.header 1 ++ [128, 131] ++
    carryClaim ++ carryClaim ++ carryClaim ++ [64, 128] ++ ExecPieceInner.midpoint

private def decodeCarry :=
  IVC.CarryMetadata.decodeExpected 17 (fun _ => none) ⟨List.replicate 32 0, [0, 0, 0, 0], []⟩

#guard (decodeCarry (carryEnvelope 1)).isSome
#guard (decodeCarry (carryEnvelope 2)).isNone
#guard (decodeCarry (carryEnvelope 1 ++ [0])).isNone

end Carry

open ProtogaLattice.Compression ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
  ProtogaLattice.Exec.IVC.WholeRunCreate

local notation "E" => Fq2 fieldModulus 2

/-- For DR-037's six whole-run lanes under Rust's direct layout and the canonical weights, a
checkpoint coupling bounds accepted missing or invalid joined extraction by queries times 32 over
the challenge field size plus the accepted extractor miss and returned-break probabilities. A
concrete reduction must identify those breaks as Module-SIS solutions. -/
def WholeRunCheckpointSound : Prop := ∀ {groups : ℕ} (C : Create) (m : C.Checked)
    (P : DirectProfile (lanes C).lane) (input : Input C) (S : SmallDirect groups)
    {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening ((lanes C).openingGame P
      (RegisteredLanes.batch (lanes C) P (header C m input) S.split) S.split.group
      (RegisteredLanes.weights (lanes C) P S.split)) queries Certificate Break)
    (_ : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => (lanes C).OpeningFailed P C.frame.read (header C m input) (C.Good m)
        ((couple real).actual ω)))
    (miss collision : ℝ)
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (_ : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (_ : S.Layout P)
    (_ : RegisteredLanes.Supports (lanes C) P S.split)
    (_ : ∀ c t, t ∈ ((lanes C).lane c).dk.cs.terms → t.2.length ≤ 7)
    (real : Real), wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem wholeRunCheckpointSound : WholeRunCheckpointSound := by
  intro groups C m P input S Real Certificate Break wins queries couple law miss collision hm hc
    layout support arity real
  exact small_checkpoint_bound C m P input S wins queries couple law hm hc layout support arity real

example (C : RegisteredLanes 6) (P : DirectProfile C.lane) (read : ∀ c, (C.lane c).Layout)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c))
    (good : ((c : Fin 6) → (C.lane c).types.Witness) → Prop) :
    C.OpeningFailed P read hdr good (some (some none)) := Or.inl rfl

example (C : RegisteredLanes 6) (P : DirectProfile C.lane) (read : ∀ c, (C.lane c).Layout)
    (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c))
    (good : ((c : Fin 6) → (C.lane c).types.Witness) → Prop) :
    ¬ C.OpeningFailed P read hdr good (some none) := by simp [RegisteredLanes.OpeningFailed]

/-- For a prover-selected registered whole-run create, the Akita checkpoint coupling bounds
accepted missing or invalid extraction by queries times 32 over the field size plus the
accepted-miss and returned-break probabilities. -/
def RegisteredWholeRunSound : Prop := ∀ {Real Certificate Break : Type}
    (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening registeredGame queries Certificate Break)
    (miss collision : ℝ),
    (∀ real, wins real = @chance _ (couple real).finite
      (fun ω => RegisteredFailure ((couple real).actual ω))) →
    (∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss) →
    (∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision) →
    ∀ real, wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem registeredWholeRunSound : RegisteredWholeRunSound :=
  fun wins queries couple _ _ law hm hc => registered_checkpoint_bound wins queries couple law hm hc

/-- The checkpoint coupling bounds failed extraction from DR-037's six registered compact
whole-run lanes under its miss and collision hypotheses. -/
def CompactRegisteredWholeRunSound : Prop := ∀ {Real Certificate Break : Type}
    (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening IVC.CompactLane.Direct.registeredGame queries Certificate
      Break)
    (miss collision : ℝ),
    (∀ real, wins real = @chance _ (couple real).finite
      (fun ω => IVC.CompactLane.Direct.RegisteredFailure ((couple real).actual ω))) →
    (∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss) →
    (∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision) →
    ∀ real, wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem compactRegisteredWholeRunSound : CompactRegisteredWholeRunSound :=
  fun wins queries couple _ _ law hm hc =>
    IVC.CompactLane.Direct.registered_checkpoint_bound wins queries couple law hm hc

/-- The checkpoint coupling bounds failed extraction from DR-037's six registered compact
whole-run lanes at the Small create's direct layout, Rust's three batches of at most 32 draws and
its chunks within a table of `2^24` cells, under its miss and collision hypotheses. -/
def CompactRegisteredSmallCreateSound : Prop := ∀ {Real Certificate Break : Type}
    (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening IVC.CompactLane.Direct.smallCreateGame queries Certificate
      Break)
    (miss collision : ℝ),
    (∀ real, wins real = @chance _ (couple real).finite
      (fun ω => IVC.CompactLane.Direct.SmallCreateFailure ((couple real).actual ω))) →
    (∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss) →
    (∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision) →
    ∀ real, wins real ≤ queries * (32 / (Fintype.card E : ℝ)) + (miss + collision)

theorem compactRegisteredSmallCreateSound : CompactRegisteredSmallCreateSound :=
  fun wins queries couple _ _ law hm hc =>
    IVC.CompactLane.Direct.smallCreate_checkpoint_bound wins queries couple law hm hc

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
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.rowBinding
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.SmallDirect.packed
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.small_checkpoint_bound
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
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.batchDegree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.batchPositive
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.batchSize
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.mainSize
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.Registered.avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.Registered.density
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.Registered.ideal
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.Registered.checkpoint
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.Registered.not_failed_none
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.registered_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.registered_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.endpoints
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.inputWords

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.RowBinding.assignment
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.registered_ideal_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.compactSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.compactStep
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.v1Step
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.transfer
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.Registered.joined
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.Registered.avoids
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.Registered.density
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.registered_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.registered_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.smallCreate_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.packed_of_bounds
#audit_axioms ProtogaLattice.Exec.IVC.WholeRunCreate.Create.statementPieces

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.directFreshReconstruct

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.directFreshV1SoundnessBits

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.registeredWholeRunSound

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.wholeRunCheckpointSound

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.compactRegisteredWholeRunSound

#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.compactRegisteredSmallCreateSound

#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.joined_of_cleared
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.checkpoint_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.join
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.rowBinding
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.small512_degree private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Rows
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.small512_packed
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.small512_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.opening_avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.opening_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.Registered.degrees
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.Registered.avoids
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.Registered.density
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.registered_ideal_sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.registered_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.small512_density_lt
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.WholeRunClaims.endpoints
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.WholeRunClaims.inputWords
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.Registered.joined
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.Registered.degrees
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.Registered.avoids
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.Registered.density
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.registered_checkpoint_bound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.joinPieces
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.Registered.memoryOutcome_of_step
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun.checkpoint_bound
#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.registeredSmall512Sound
#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.small512CheckpointSound
#audit_axioms ProtogaLattice.Tests.ExecDirectFresh.compactRegisteredSmall512Sound
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.Supports.registered
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.extraction_wire_common_tape
#audit_axioms ProtogaLattice.Exec.IVC.HeterogeneousCreate.Create.opening_real_sound
#audit_axioms ProtogaLattice.Exec.IVC.CarryInner.readClaim_fields
#audit_axioms ProtogaLattice.Exec.IVC.CarryInner.readInnerRaw_fields
#audit_axioms ProtogaLattice.Exec.IVC.CarryInner.readInner_fields
#audit_axioms ProtogaLattice.Exec.IVC.CarryMetadata.expected_consumes
