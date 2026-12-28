import ProtogaLattice.Proofs.History.Recovery.Terminal.Table.HonestMachine
import tests.V1R.TwoSlotRDirectCloseTransfer
import tests.V1R.TwoSlotRDirectCloseRun
import tests.V1R.TwoSlotRNonVacuity
import tests.Meta.AxiomAudit

/-!
# Variant R at v1: the classes of the two open propositions on it hold an honest machine

Decision records: `paper/decisions/DR-041-refresh-certificate.md`, section 8, and
`paper/decisions/DR-044-direct-close.md`.

`OpenSecurity.two_slot_recursion_transfer` and `OpenSecurity.two_slot_direct_close_transfer`
state that the adversary's class holds an honest machine. This file shows that some profile
meets that conjunct at the reference block `chainApp.block`, for every claim encoding and
depth, so the conjunct does not make either proposition false at the deployed instance.

* `V1RTransferHonest`, `v1RTransferHonest`: **some profile holds an honest machine for both
  propositions**, `V1RDeployedHonest` and `V1RDirectCloseDeployedHonest`.

The profile is existential: its machine is a table of one accepted claim for each seed, the
claim of the run of no step, and no bound on its tape or time is stated.
-/

namespace ProtogaLattice.Tests.TwoSlotRTransferHonest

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
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Exec.IVC.AdaptiveFoldGame

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

variable (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
  (words : Slots (List ℕ))

local notation "𝐗" => v1Instance base circuits chainApp.block (rLays chainApp.block.fields) words
local notation "𝐑" => v1Scheme base circuits chainApp.block (rLays chainApp.block.fields) words
local notation "𝐃" => v1Deciders base

private theorem zero_lt_modulus : 0 < Q := by decide

/-- At every seed some output is honest for the final verifier with tail certificates: the code
of the accepted claim of the run of no step. -/
theorem honestOutput_exists
    (claim : ∀ seed, Encoding (Claim (𝐑 seed).types
      (Slots (𝐗 seed).shape.AccWitness × (𝐑 seed).Final)))
    (depth : ℕ) (seed : List UInt8) :
    ∃ output, (𝐑 seed).HonestOutput (claim seed) depth output := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RCompleteNonVacuousAt (rWords base seed) seed (rCertTags (rWords base seed))).2
      circuits words 0 zero_lt_modulus
  have accepted := accepts fun kind => baseLayout _
    (rDeployedLayout 9 nine_children (rWords base seed) seed circuits chainApp.block
      (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind)
  exact ⟨(claim seed).encode _, _, ((claim seed).canonical _ _).mpr rfl,
    length ▸ Nat.zero_le depth, accepted, ωs, rfl, run, rfl⟩

/-- At every seed some output is honest for the clear direct close: the code of the accepted
claim of the run of no step. -/
theorem directCloseHonestOutput_exists
    (claim : ∀ seed, Encoding ((𝐑 seed).DirectCloseClaim (𝐃 seed)))
    (depth : ℕ) (seed : List UInt8) :
    ∃ output, (𝐑 seed).DirectCloseHonestOutput (𝐃 seed) (claim seed) depth output := by
  obtain ⟨z0, ωs, length, run, accepts⟩ :=
    (v1RDirectCloseNonVacuousAt (rWords base seed) seed (rCertTags (rWords base seed))).2
      circuits words 0 zero_lt_modulus
  have accepted := accepts fun kind => baseLayout _
    (rDeployedLayout 9 nine_children (rWords base seed) seed circuits chainApp.block
      (rCertTags (rWords base seed)) (rLays chainApp.block.fields) words kind)
  exact ⟨(claim seed).encode _, _, ((claim seed).canonical _ _).mpr rfl,
    length ▸ Nat.zero_le depth, accepted, ωs, rfl, run, rfl⟩

/-- **The classes of the two open propositions of variant R hold an honest machine at the
reference block.** For every base list, circuits, lane words, claim encodings and depth, at the
deployed v1 instance with the block `chainApp.block` on its `field` spans, some profile admits
a machine whose output at every 32-byte seed and tape is honest for the final verifier with
tail certificates (`V1RDeployedHonest`), and some profile admits one whose output is honest
for the clear direct close (`V1RDirectCloseDeployedHonest`).

Each profile is existential: its machine is a table with one accepted claim for each seed, the
claim of the run of no step, and no bound on its tape or time is stated. So the statement says
that the honest conjunct of each open proposition is met somewhere at the reference block, and
nothing of the cost of an honest prover. -/
def V1RTransferHonest : Prop :=
  ∀ (base : List ℕ) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (words : Slots (List ℕ)) (depth : ℕ),
    (∀ claim, ∃ attackCost : MachineProfile,
      V1RDeployedHonest base circuits chainApp.block (rLays chainApp.block.fields) words claim
        depth attackCost) ∧
    ∀ claim, ∃ attackCost : MachineProfile,
      V1RDirectCloseDeployedHonest base circuits chainApp.block (rLays chainApp.block.fields)
        words claim depth attackCost

theorem v1RTransferHonest : V1RTransferHonest := fun base circuits words depth =>
  ⟨fun claim => exists_honestWithin _ fun z =>
      honestOutput_exists base circuits words claim depth (List.ofFn z),
    fun claim => exists_honestWithin _ fun z =>
      directCloseHonestOutput_exists base circuits words claim depth (List.ofFn z)⟩

end ProtogaLattice.Tests.TwoSlotRTransferHonest

#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferHonest.zero_lt_modulus private_in tests.V1R.TwoSlotRTransferHonest
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferHonest.honestOutput_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferHonest.directCloseHonestOutput_exists
#audit_axioms ProtogaLattice.Tests.TwoSlotRTransferHonest.v1RTransferHonest
