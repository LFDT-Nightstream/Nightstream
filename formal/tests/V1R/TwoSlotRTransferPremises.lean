import tests.V1R.TwoSlotRVerifier
import tests.V1R.TwoSlotRIdeal
import ProtogaLattice.Claims.Security.Open.Security

/-!
# Variant R at v1: the deployed instance meets the hypotheses of the open proposition on it

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 8 (variant R).

`OpenSecurity.two_slot_recursion_transfer` states knowledge soundness of the deployed scheme of
variant R under seven hypotheses on a family of instances that a seed keys. This module proves
that the seven hold together for the deployed v1 instance with nine children: the instance of
every other v1 target of variant R (`AtDeployed`), whose parameter words are a base list and
then the seed's bytes (`rWords`), whose commitment key is derived from that seed, and whose
certificate tags are those of the words (`rCertTags`). The compiled steps of all seeds have one
error, `(N + 5,922) · 2^-120` at `N` queries.

This is non-vacuity of the hypotheses and nothing more. It does not prove the open proposition,
it is not an assumption, and no theorem takes the open proposition as a premise.

* `v1Instance`, `v1Scheme`: **the deployed instance of variant R at v1 and its scheme**, for a
  seed.
* `v1Instance_params`: the instance's parameter words are the base list and then the seed's
  bytes.
* `V1RTransferPremises`, `v1RTransferPremises`: **the seven hypotheses hold at the deployed
  instance**, with the error `rStepError` of `tests.V1R.TwoSlotRIdeal` for all seeds.
* `transfer_reads`: the seven hypotheses are the ones of the open proposition as it is written.
-/

namespace ProtogaLattice.Tests.TwoSlotRTransferPremises

open ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- **The deployed two-slot instance of variant R at v1** for a seed, with nine children: the
parameter words are `base` and then the seed's bytes, the commitment key is derived from the
seed, and the certificate tags are those of the words. -/
noncomputable abbrev v1Instance (seed : List UInt8) :=
  rSteps 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words

/-- **The deployed scheme of variant R at v1** on `v1Instance`. -/
noncomputable abbrev v1Scheme (seed : List UInt8) :=
  rScheme 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    (rSideGadgets 9 (rWords base seed) seed circuits B (rCertTags (rWords base seed))) lays words

/-- **The deployed instance's parameter words are the base list and then the seed's bytes**,
the form that the open propositions of variant R ask of a family that a seed keys. -/
theorem v1Instance_params (seed : List UInt8) :
    (v1Instance base circuits B lays words seed).params = base ++ seed.map UInt8.toNat :=
  rfl

local notation "𝐗" => v1Instance base circuits B lays words
local notation "𝐑" => v1Scheme base circuits B lays words
local notation "𝐋" => fun (seed : List UInt8) (kind : CircuitKind) =>
  rDeployedLayout 9 nine_children (rWords base seed) seed circuits B (rCertTags (rWords base seed))
    lays words kind

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- `V1RTransferPremises` lists the hypotheses of the open proposition as it is written: at the
deployed instance the proposition is these seven hypotheses, in order, and then a conclusion.
The equation holds by unfolding. It proves nothing of the proposition. -/
theorem transfer_reads (claim : ∀ seed, Encoding (Claim (𝐑 seed).types
      (Slots (𝐗 seed).shape.AccWitness × (𝐑 seed).Final)))
    (depth : ℕ) (attackCost extractCost : MachineProfile) (ε : ℚ) :
    ∃ conclusion : Prop,
      OpenSecurity.two_slot_recursion_transfer (fun seed => 𝐗 seed) (fun seed => 𝐑 seed) 𝐋 base
          rStepCode (rStepCorrector RField) rStepError claim depth attackCost extractCost ε =
        ((∀ seed, (𝐗 seed).params = base ++ seed.map UInt8.toNat) →
          (∀ seed, 0 < (𝐗 seed).w) →
          Q ≤ 2 ^ 64 →
          (∀ seed kind, (𝐑 seed).StepSound kind (𝐋 seed kind)
            ((𝐑 seed).Certified (Duplex.poseidonZ Q))) →
          (∀ seed kind, (𝐑 seed).StepRanged kind (𝐋 seed kind)) →
          (∀ seed, (𝐗 seed).Compiles (𝐑 seed).steps) →
          (∀ seed kind, ((𝐑 seed).steps kind).SoundWithin rStepCode (rStepCorrector RField) 12
            (rStepError kind)) →
          conclusion) :=
  ⟨_, rfl⟩

/-- **The seven hypotheses of `OpenSecurity.two_slot_recursion_transfer` hold together at the
deployed v1 instance of variant R** with nine children, for every base list and every block
that fits from row 1,374,051, with the one error `rStepError` for the compiled steps of all
seeds. The family is `v1Instance`: the instance of the other v1 targets, keyed by its seed. This
says that the hypotheses of the open proposition are met by the deployed instance. It does not
prove the proposition, and no theorem assumes the proposition. -/
def V1RTransferPremises : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 1374051 + B.rows.length ≤ 2 ^ 26 →
    (∀ seed, (v1Instance base circuits B lays words seed).params =
      base ++ seed.map UInt8.toNat) ∧
    (∀ seed, 0 < (v1Instance base circuits B lays words seed).w) ∧
    Q ≤ 2 ^ 64 ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepSound kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)
      ((v1Scheme base circuits B lays words seed).Certified (Duplex.poseidonZ Q))) ∧
    (∀ seed kind, (v1Scheme base circuits B lays words seed).StepRanged kind
      (rDeployedLayout 9 nine_children (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) lays words kind)) ∧
    (∀ seed, (v1Instance base circuits B lays words seed).Compiles
      (v1Scheme base circuits B lays words seed).steps) ∧
    ∀ seed kind, ((v1Scheme base circuits B lays words seed).steps kind).SoundWithin
      rStepCode (rStepCorrector RField) 12 (rStepError kind)

theorem v1RTransferPremises : V1RTransferPremises := by
  intro base circuits B lays words hR
  refine ⟨fun _ => rfl, fun _ => ?_, ?_,
    fun seed kind => rDeployedSound base seed circuits B lays words hR kind,
    fun _ kind => rDeployed_ranged 9 nine_children _ _ _ _ _ _ _ kind,
    fun _ kind => rSteps_compiles 9 nine_children _ _ _ _ _ _ _ _ kind,
    fun _ kind => rScheme_stepSound 9 nine_children _ _ _ _ _ _ _ _ kind⟩
  · show 0 < 4
    norm_num
  · rw [Params.v1Modulus_eq]
    norm_num

end ProtogaLattice.Tests.TwoSlotRTransferPremises

#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1Instance_params
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.transfer_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1RTransferPremises
