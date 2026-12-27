import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseOffTag
import tests.V1R.TwoSlotRTagSeparation
import tests.V1R.TwoSlotRDirectClose
import tests.Meta.AxiomAudit

/-!
# Variant R at v1: the ideal direct close queries off the tag of the final proof's sponge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_aux_checked` asks that each query of the check that follows the compiled
verifier is at a state with a chain from a root other than the compiled verifier's tag
(`OffTag`). At the deployed tags of variant R the check is the ideal direct close at given
positions, and the compiled verifier's sponge starts from `Duplex.rootOf` of a tag of two
elements. The condition holds for every such tag, by `V1RTagSeparation`: the third element of
a certificate's capacity is its hash's index, and that of `Duplex.rootOf` is `0`.

* `V1RDirectCloseOffTag`: **the ideal direct close at given positions queries off the tag**,
  at the deployed tags, for either number of children and every tag of two elements, with at
  most eleven roots.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseOffTag

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
  ProtogaLattice.Compression.Game
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.CertTagsR ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRTagSeparation
  ProtogaLattice.Tests.TwoSlotRDirectClose

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- **At the deployed tags the ideal direct close at given positions queries off the tag of
the final proof's sponge.** For every tag `tg` of two elements, with the sponge's capacity
`taggedRoot tg`, the roots `closeRoots` are at most eleven and hold the capacity, and on every
claim with certificates and lists of elements, each query of `coinCheckM` at rate 12 is at a
state with a chain, among its own calls, from a root other than the capacity. -/
def V1RDirectCloseOffTag : Prop :=
  AtDeployed fun params seed T =>
    ∀ (children : ℕ) (hK : children + 1 < 2 ^ 32)
      (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)) (tg : Fin Q × Fin Q),
      let R := rScheme children hK params seed circuits B T Ms lays words
      #(R.closeRoots (taggedRoot tg)) ≤ 11 ∧ taggedRoot tg ∈ R.closeRoots (taggedRoot tg) ∧
        ∀ (bound : CircuitKind → ℕ)
          (claim : R.DirectCloseIdealClaim (rSpot params) × (CircuitKind → List (ZMod Q))),
          OffTag (R.closeRoots (taggedRoot tg)) (taggedRoot tg)
            (coinCheckM (r := 12) bound claim)

theorem v1RDirectCloseOffTag : V1RDirectCloseOffTag :=
  fun base seed children hK circuits B Ms lays words tg =>
    ⟨card_closeRoots_le _ _, tag_mem_closeRoots _ _, fun bound claim =>
      VariantR.offTag_coinCheckM _ _
        (v1RTagSeparation base seed children hK circuits B Ms lays words).2.1 tg bound claim⟩

end ProtogaLattice.Tests.TwoSlotRDirectCloseOffTag

#audit_axioms ProtogaLattice.Compression.Game.OffTag.of_trace
#audit_axioms ProtogaLattice.Compression.Game.OffTag.map
#audit_axioms ProtogaLattice.Compression.Game.OffTag.ite
#audit_axioms ProtogaLattice.RoK.Duplex.trace_hash
#audit_axioms ProtogaLattice.Compression.Game.OffTag.hash
#audit_axioms ProtogaLattice.Compression.Game.OffTag.hashVec
#audit_axioms ProtogaLattice.Compression.Game.OffTag.leafHash
#audit_axioms ProtogaLattice.Compression.Game.OffTag.nodeHash
#audit_axioms ProtogaLattice.Compression.Game.OffTag.pathDigestM
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.offTag_opensM
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.offTag_verify
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.offTag_verifyAll
#audit_axioms ProtogaLattice.Protocols.HashAccumulation.CompiledStep.offTag_coinDecideM
#audit_axioms ProtogaLattice.Protocols.IVC.offTag_coinKindCheckM
#audit_axioms ProtogaLattice.Protocols.IVC.offTag_coinCheckM
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.card_closeRoots_le
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.tag_mem_closeRoots
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.certRoots_subset_closeRoots
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.stepRootsOff
#audit_axioms ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.offTag_coinCheckM
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseOffTag.v1RDirectCloseOffTag
