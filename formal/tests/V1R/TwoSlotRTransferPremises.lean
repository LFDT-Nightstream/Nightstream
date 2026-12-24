import tests.V1R.TwoSlotRVerifier
import tests.V1R.TwoSlotRIdeal
import ProtogaLattice.Claims.Security.Open.Security

/-!
# Variant R at v1: the hypotheses of the open proposition on the deployed scheme hold together

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 8 (variant R).

`OpenSecurity.two_slot_recursion_transfer` states knowledge soundness of the deployed scheme of
variant R under seven hypotheses on a family of instances that a seed keys. This module proves
that the seven hold together for the v1 instance with nine children whose parameter words are
any `base` followed by the seed's bytes, with one error for the compiled steps of all seeds,
`(N + 5,922) · 2^-120` at `N` queries.

This is non-vacuity of the hypotheses and nothing more. It does not prove the open proposition,
it is not an assumption, and no theorem takes the open proposition as a premise.

* `seeded`, `seededScheme`: the instance and its deployed scheme for a seed.
* `V1RTransferPremises`, `v1RTransferPremises`: **the seven hypotheses hold at the seed-keyed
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
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.RStepCountTen
  ProtogaLattice.Tests.TwoSlotRInstance
  ProtogaLattice.Tests.TwoSlotRSteps ProtogaLattice.Tests.TwoSlotRRun
  ProtogaLattice.Tests.TwoSlotRIdeal

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (seed0 : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (B : Block Q 4) (T : V1Tags) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

/-- The two-slot instance whose parameter words are `base` and then the seed's bytes. -/
noncomputable abbrev seeded (seed : List UInt8) :=
  rSteps 9 nine_children (base ++ seed.map UInt8.toNat) seed0 circuits B T
    (rSideGadgets 9 (base ++ seed.map UInt8.toNat) seed0 circuits B T) lays words

/-- Variant R's deployed scheme on `seeded`. -/
noncomputable abbrev seededScheme (seed : List UInt8) :=
  rScheme 9 nine_children (base ++ seed.map UInt8.toNat) seed0 circuits B T
    (rSideGadgets 9 (base ++ seed.map UInt8.toNat) seed0 circuits B T) lays words

local notation "𝐗" => seeded base seed0 circuits B T lays words
local notation "𝐑" => seededScheme base seed0 circuits B T lays words
local notation "𝐋" => fun (seed : List UInt8) (kind : CircuitKind) =>
  rDeployedLayout 9 nine_children (base ++ seed.map UInt8.toNat) seed0 circuits B T lays words kind

open ProtogaLattice.Claims ProtogaLattice.Exec.IVC.AdaptiveFoldGame in
/-- `V1RTransferPremises` lists the hypotheses of the open proposition as it is written: at the
seed-keyed instance the proposition is these seven hypotheses, in order, and then a conclusion.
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

/-- **The seven hypotheses of `OpenSecurity.two_slot_recursion_transfer` hold together** at the
v1 instance with nine children that a seed keys, for every block that fits from row 1,374,051,
with the one error `rStepError` for the compiled steps of all seeds. This says that the
hypotheses of the open proposition can be met at this instance. It does not prove the
proposition, and no theorem assumes the proposition. -/
def V1RTransferPremises : Prop :=
  ∀ (base : List ℕ) (seed0 : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (T : V1Tags) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 1374051 + B.rows.length ≤ 2 ^ 26 →
    (∀ seed, (seeded base seed0 circuits B T lays words seed).params =
      base ++ seed.map UInt8.toNat) ∧
    (∀ seed, 0 < (seeded base seed0 circuits B T lays words seed).w) ∧
    Q ≤ 2 ^ 64 ∧
    (∀ seed kind, (seededScheme base seed0 circuits B T lays words seed).StepSound kind
      (rDeployedLayout 9 nine_children (base ++ seed.map UInt8.toNat) seed0 circuits B T lays
        words kind)
      ((seededScheme base seed0 circuits B T lays words seed).Certified (Duplex.poseidonZ Q))) ∧
    (∀ seed kind, (seededScheme base seed0 circuits B T lays words seed).StepRanged kind
      (rDeployedLayout 9 nine_children (base ++ seed.map UInt8.toNat) seed0 circuits B T lays
        words kind)) ∧
    (∀ seed, (seeded base seed0 circuits B T lays words seed).Compiles
      (seededScheme base seed0 circuits B T lays words seed).steps) ∧
    ∀ seed kind, ((seededScheme base seed0 circuits B T lays words seed).steps kind).SoundWithin
      rStepCode (rStepCorrector RField) 12 (rStepError kind)

theorem v1RTransferPremises : V1RTransferPremises := by
  intro base seed0 circuits B T lays words hR
  refine ⟨fun _ => rfl, fun _ => ?_, ?_, fun _ kind => rDeployedSound _ _ _ _ _ _ _ hR kind,
    fun _ kind => rDeployed_ranged 9 nine_children _ _ _ _ _ _ _ kind,
    fun _ kind => rSteps_compiles 9 nine_children _ _ _ _ _ _ _ _ kind,
    fun _ kind => rScheme_stepSound 9 nine_children _ _ _ _ _ _ _ _ kind⟩
  · show 0 < 4
    norm_num
  · rw [Params.v1Modulus_eq]
    norm_num

end ProtogaLattice.Tests.TwoSlotRTransferPremises

#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.transfer_reads
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferPremises.v1RTransferPremises
