import tests.V1R.TwoSlotRInstance

/-!
# Variant R at v1: the certificates' capacities are separated

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). At the
certificate tags of its parameter words (`rCertTags`), the instance of variant R meets
`VariantR.TagsSeparated` and `VariantR.TagsOffRoots`: the five capacities of each kind's
certificates are pairwise different, and none is `Duplex.rootOf` of a tag. The proof reads the
third element of each capacity, a hash's index from `1` to `5`, and asks nothing of SHAKE256.

This separates the states that the hashes start from. It is no statement on the calls that
follow the first: nothing here says that a later state of one hash is not a state of another.

* `rScheme_certRoots`: a kind's five capacities are the instance's five tags.
* `V1RTagSeparation`: **the certificates' capacities are separated at the deployed tags**, for
  either number of children, every block, every update of the side state and every layout.
-/

namespace ProtogaLattice.Tests.TwoSlotRTagSeparation

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.Circuit.TwoSlotStep
  ProtogaLattice.Tests.TwoSlotClosed ProtogaLattice.Tests.AccumulationCompiledV1
  ProtogaLattice.Tests.CertTagsR ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.TwoSlotRInstance

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-- A kind's five capacities are the instance's five tags. -/
theorem rScheme_certRoots (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (T : V1Tags) (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T Ms lays words).certRoots kind = tagList T :=
  rfl

/-- **The certificates' capacities of variant R are separated at the deployed instance.** Take
any base list and seed, either number of children, any circuits, block, update of the side
state, lane layouts and lane words, at the parameter words `rWords` and their certificate tags. For each
kind the five capacities of a certificate's hashes are pairwise different, none is
`Duplex.rootOf` of a tag of another hash of the scheme (`VariantR.TagsSeparated`: the state
hash, the lattice accumulator's digest, the pending, accumulator and export hashes and both
folds' transcripts), and none is `Duplex.rootOf` of any tag at all (`VariantR.TagsOffRoots`).

Scope. The capacities are the states that the hashes start from. Nothing is said of a state
that a hash reaches after its first call, so this is not independence of the hashes on one
permutation. -/
def V1RTagSeparation : Prop :=
  AtDeployed fun params seed T =>
    ∀ (children : ℕ) (hK : children + 1 < 2 ^ 32)
      (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)),
      (rScheme children hK params seed circuits B T Ms lays words).TagsSeparated ∧
        (rScheme children hK params seed circuits B T Ms lays words).TagsOffRoots

theorem v1RTagSeparation : V1RTagSeparation :=
  fun base seed children hK circuits B Ms lays words =>
    ⟨fun kind =>
        ⟨(rScheme_certRoots children hK _ seed circuits B _ Ms lays words kind).symm ▸
            rCertTags_nodup (rWords base seed),
          fun c hc _ tag _ => rCertTags_off (rWords base seed) c
            ((rScheme_certRoots children hK _ seed circuits B _ Ms lays words kind) ▸ hc) tag⟩,
      fun kind c hc tag => rCertTags_off (rWords base seed) c
        ((rScheme_certRoots children hK _ seed circuits B _ Ms lays words kind) ▸ hc) tag⟩

end ProtogaLattice.Tests.TwoSlotRTagSeparation

#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.rScheme_certRoots
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.v1RTagSeparation
