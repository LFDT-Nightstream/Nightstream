import ProtogaLattice.Claims.Security.Open.Security
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTerms
import tests.V1R.TwoSlotRDirectCloseAccEvery
import tests.Meta.AxiomAudit

/-!
# Variant R at its sizes: the family of instances that a seed keys

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

A 32-byte seed keys a family of instances of variant R at its sizes: the seed is in the
parameter words, and so in every tag. The open proposition of the table game
(`tests.V1R.TwoSlotRDirectCloseCompressedTransfer`) is stated at this family.

* `seededSteps`, `seededScheme`: the instance and variant R of a seed.
* `rTreeTags`: the four tree tags of the certificates, as a function of the parameter words.
* `seeded_premises`, `V1RDirectCloseAccSeededPremises`: **the seed is in every tag of the
  family.**

The targets that stood here under the seeded proposition on the two Poseidon2 terms are
deleted with it: its class of provers was empty at this family.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRNonVacuity
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRDirectClose
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccHonest
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccEvery
  ProtogaLattice.Tests.TwoSlotRDirectCloseRun ProtogaLattice.Tests.TwoSlotRProverExplicit
  ProtogaLattice.Tests.TwoSlotRIdealTen
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.Poseidon2.Pinned
open ProtogaLattice.Claims

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Family

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (base : List ℕ)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
  (Ms : List UInt8 → CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ))

/-- **The instance of a seed**: `rSteps` at the parameter words `rWords base seed`, the seed
and the certificate tags of those words. -/
noncomputable abbrev seededSteps (seed : List UInt8) : LaneTwoSlotIVC Q 2 64 64 17 6 20 21 4 3 1 :=
  rSteps children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed)) (Ms seed)
    lays words

/-- **Variant R of a seed**: `rScheme` at the same words, seed and tags. -/
noncomputable abbrev seededScheme (seed : List UInt8) :
    (seededSteps children hK base circuits B Ms lays words seed).VariantR RField 4 25 7 1 123
      132 8 :=
  rScheme children hK (rWords base seed) seed circuits B (rCertTags (rWords base seed)) (Ms seed)
    lays words

/-- **The four tree tags of the certificates at v1**, as a function of the parameter words:
the fresh tree's leaf and node tags and the accumulator tree's, each `certRoot` of its role.
Both kinds share them. -/
def rTreeTags (params : List ℕ) (_ : CircuitKind) : Fin 4 → Fin 4 → ZMod Q :=
  ![certRoot Q params .freshLeaf, certRoot Q params .freshNode, certRoot Q params .accLeaf,
    certRoot Q params .accNode]

local notation "𝐗" => seededSteps children hK base circuits B Ms lays words
local notation "𝐑" => seededScheme children hK base circuits B Ms lays words

/-- **The seed is in every tag of the family.** At every seed and kind: the instance's
parameter words are `base` and then the seed's bytes; the four tree tags of the kind's
certificates are `rTreeTags` of those words, each DR-008's tag of a role over them; and the
kind's spot-check decider starts from `directCloseRoot` of those words. -/
theorem seeded_premises :
    (∀ seed, (𝐗 seed).params = base ++ seed.map UInt8.toNat) ∧
      (∀ seed kind,
        ((𝐑 seed).steps kind).fresh.leafRoot = rTreeTags (𝐗 seed).params kind 0 ∧
        ((𝐑 seed).steps kind).fresh.nodeRoot = rTreeTags (𝐗 seed).params kind 1 ∧
        ((𝐑 seed).steps kind).acc.leafRoot = rTreeTags (𝐗 seed).params kind 2 ∧
        ((𝐑 seed).steps kind).acc.nodeRoot = rTreeTags (𝐗 seed).params kind 3) ∧
      ∀ seed kind, (rSpot (rWords base seed) kind).tag = directCloseRoot Q (𝐗 seed).params kind :=
  ⟨fun _ => rfl, fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ => rfl⟩

end Family

/-- **The seed is in every tag of the family of variant R at v1.** For every base list,
number of children, circuits, block, side gadgets, layouts and lane words, at every seed and
kind: the instance's parameter words are the base list and then the seed's bytes; the four
tree tags of the kind's certificates are `rTreeTags` of those words, each `certRoot` of its
role; and the kind's spot-check decider starts from `directCloseRoot` of those words. -/
def V1RDirectCloseAccSeededPremises : Prop :=
  ∀ (children : ℕ) (hK : children + 1 < 2 ^ 32) (base : List ℕ)
    (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : List UInt8 → CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)),
    (∀ seed, (seededSteps children hK base circuits B Ms lays words seed).params =
        base ++ seed.map UInt8.toNat) ∧
      (∀ seed kind,
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).fresh.leafRoot =
          certRoot Q (rWords base seed) .freshLeaf ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).fresh.nodeRoot =
          certRoot Q (rWords base seed) .freshNode ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).acc.leafRoot =
          certRoot Q (rWords base seed) .accLeaf ∧
        ((seededScheme children hK base circuits B Ms lays words seed).steps kind).acc.nodeRoot =
          certRoot Q (rWords base seed) .accNode) ∧
      ∀ seed kind, (rSpot (rWords base seed) kind).tag = directCloseRoot Q (rWords base seed) kind

theorem v1RDirectCloseAccSeededPremises : V1RDirectCloseAccSeededPremises :=
  fun _ _ _ _ _ _ _ _ => ⟨fun _ => rfl, fun _ _ => ⟨rfl, rfl, rfl, rfl⟩, fun _ _ => rfl⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen

#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.every_prover_no_run_of_terms
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin.terms_false_of_one_tree
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.not_isApplicationRun_of_noValidRun
#audit_axioms ProtogaLattice.Compression.Game.Drawn.nonempty
#audit_axioms ProtogaLattice.Compression.Game.Drawn.prob_into_eq
#audit_axioms ProtogaLattice.Compression.Game.exists_le_of_fintype
#audit_axioms ProtogaLattice.Compression.Game.expect_le_of_all_but
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Plays.unique
#audit_axioms ProtogaLattice.Compression.Game.Restorer.Plays.exists_bound
#audit_axioms ProtogaLattice.Compression.Game.Restorer.seedBits_ofFn_injective
#audit_axioms ProtogaLattice.Compression.Game.Restorer.atMost_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.asks_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.prob_erase_mapOut
#audit_axioms ProtogaLattice.Compression.Game.Restorer.nonempty_output
#audit_axioms ProtogaLattice.Compression.Game.seedMean_mono
#audit_axioms ProtogaLattice.Compression.Game.seedMean_const
#audit_axioms ProtogaLattice.Compression.Game.seedMean_add
#audit_axioms ProtogaLattice.Compression.Game.seedMean_le_of_all_but
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.seeded_premises
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAccOpen.v1RDirectCloseAccSeededPremises
