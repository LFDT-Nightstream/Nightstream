import tests.V1R.TwoSlotRInstance

/-!
# Variant R at v1: the certificates' capacities are separated

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). At the
certificate tags of its parameter words (`rCertTags`), the instance of variant R meets
`VariantR.TagsSeparated`, `VariantR.TagsOffRoots` and `VariantR.KindsSeparated`: the five
capacities of each kind's certificates are pairwise different, none is `Duplex.rootOf` of a tag,
and the transcript's capacity of one kind is no capacity of the other kind. The proof reads the
third element of each capacity, a hash's index from `1` to `5`, and the fourth element of a
transcript's, its kind's element. It asks nothing of SHAKE256.

This separates the states that the hashes start from. It is no statement on the calls that
follow the first: nothing here says that a later state of one hash is not a state of another.

* `kindRoot`, `kindRoot_injective`, `kindRoot_ne_rootOf`, `kindRoot_transcript_ne`: a kind's
  capacities, their separation, and the two kinds' transcripts.
* `rScheme_certRoots`: a kind's five capacities are `kindRoot` of the five hashes.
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

/-- **A hash's capacity in a kind's certificates** over the parameter words: `certRoot`, and for
the transcript `kindTag` of it at the kind's element. -/
def kindRoot (params : List ℕ) (kind : CircuitKind) : CertRole → Fin 4 → ZMod Q
  | .transcript => kindTag (certRoot Q params .transcript) (kindElem kind)
  | role => certRoot Q params role

/-- The third element of a kind's capacity is its hash's index: the kind is in the fourth. -/
theorem kindRoot_two (params : List ℕ) (kind : CircuitKind) (role : CertRole) :
    kindRoot params kind role ⟨2, by norm_num⟩ = (role.index : ZMod Q) := by
  cases role <;> rfl

theorem index_of_cast {a b : CertRole} (h : (a.index : ZMod Q) = (b.index : ZMod Q)) : a = b := by
  rw [ZMod.natCast_eq_natCast_iff, Nat.ModEq,
    Nat.mod_eq_of_lt (lt_of_le_of_lt (index_pos_le a).2 five_lt_modulus),
    Nat.mod_eq_of_lt (lt_of_le_of_lt (index_pos_le b).2 five_lt_modulus)] at h
  exact index_injective h

theorem kindRoot_injective (params : List ℕ) (kind : CircuitKind) :
    Function.Injective (kindRoot params kind) := fun a b h => by
  have h2 := congrFun h ⟨2, by norm_num⟩
  rw [kindRoot_two, kindRoot_two] at h2
  exact index_of_cast h2

/-- **A kind's capacity is `Duplex.rootOf` of no tag**: its third element is not `0`. -/
theorem kindRoot_ne_rootOf (params : List ℕ) (kind : CircuitKind) (role : CertRole)
    (tag : Fin Q × Fin Q) : kindRoot params kind role ≠ fun j => toZ (Duplex.rootOf tag j) :=
  fun h => by
    have h2 := congrFun h ⟨2, by norm_num⟩
    rw [kindRoot_two, rootOf_two, ZMod.natCast_eq_zero_iff] at h2
    have := Nat.le_of_dvd (index_pos_le role).1 h2
    have := (index_pos_le role).2
    have := five_lt_modulus
    omega

/-- **The transcript's capacity of one kind is no capacity of the other kind**: a capacity with
the transcript's index is a transcript's, and the two transcripts differ in their fourth
element. -/
theorem kindRoot_transcript_ne (params : List ℕ) {kind other : CircuitKind} (h : kind ≠ other)
    (role : CertRole) : kindRoot params kind .transcript ≠ kindRoot params other role :=
  fun he => by
    have h2 := congrFun he ⟨2, by norm_num⟩
    rw [kindRoot_two, kindRoot_two] at h2
    obtain rfl := index_of_cast h2
    have hk := kindTag_injective _ he
    exact h (by rw [← kindOf_kindElem kind, hk, kindOf_kindElem])

/-- The five hashes of a certificate, in the order of `VariantR.certRoots`. -/
def certRoles : List CertRole :=
  [.transcript, .freshLeaf, .freshNode, .accLeaf, .accNode]

/-- **A kind's five capacities at the deployed tags** are `kindRoot` of the five hashes: the
transcript's holds the kind, and both kinds share the trees'. -/
theorem rScheme_certRoots (children : ℕ) (hK : children + 1 < 2 ^ 32) (params words' : List ℕ)
    (seed : List UInt8) (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
    (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B (rCertTags words') Ms lays words).certRoots kind =
      certRoles.map (kindRoot words' kind) :=
  rfl

/-- **The certificates' capacities of variant R are separated at the deployed instance.** Take
any base list and seed, either number of children, any circuits, block, update of the side
state, lane layouts and lane words, at the parameter words `rWords` and their certificate tags.

* For each kind the five capacities of a certificate's hashes are pairwise different, and none
  is `Duplex.rootOf` of a tag of another hash of the scheme (`VariantR.TagsSeparated`: the state
  hash, the lattice accumulator's digest, the pending, accumulator and export hashes and both
  folds' transcripts).
* None is `Duplex.rootOf` of any tag at all (`VariantR.TagsOffRoots`).
* The capacity of one kind's transcript is none of the five capacities of the other kind
  (`VariantR.KindsSeparated`): the kind's element is in the transcript's fourth capacity
  element.

Scope. The capacities are the states that the hashes start from. Nothing is said of a state
that a hash reaches after its first call, so this is not independence of the hashes on one
permutation. Both kinds have the same four tree capacities, so a tree's root or opening of one
kind is one of the other. -/
def V1RTagSeparation : Prop :=
  AtDeployed fun params seed T =>
    ∀ (children : ℕ) (hK : children + 1 < 2 ^ 32)
      (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4)
      (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
      (words : Slots (List ℕ)),
      (rScheme children hK params seed circuits B T Ms lays words).TagsSeparated ∧
        (rScheme children hK params seed circuits B T Ms lays words).TagsOffRoots ∧
        (rScheme children hK params seed circuits B T Ms lays words).KindsSeparated

theorem v1RTagSeparation : V1RTagSeparation :=
  fun base seed children hK circuits B Ms lays words => by
    have hroots := rScheme_certRoots children hK (rWords base seed) (rWords base seed) seed
      circuits B Ms lays words
    have hoff : ∀ kind, ∀ c ∈ (rScheme children hK (rWords base seed) seed circuits B
        (rCertTags (rWords base seed)) Ms lays words).certRoots kind, ∀ tag : Fin Q × Fin Q,
        c ≠ fun j => toZ (Duplex.rootOf tag j) := fun kind c hc tag => by
      rw [hroots kind] at hc
      obtain ⟨role, -, rfl⟩ := List.mem_map.mp hc
      exact kindRoot_ne_rootOf _ kind role tag
    refine ⟨fun kind => ⟨?_, fun c hc _ tag _ => hoff kind c hc tag⟩, hoff, fun kind other h hm => ?_⟩
    · rw [hroots kind]
      exact List.Nodup.map (kindRoot_injective _ kind) (by decide)
    · rw [hroots other] at hm
      obtain ⟨role, -, he⟩ := List.mem_map.mp hm
      exact kindRoot_transcript_ne _ h role he.symm

end ProtogaLattice.Tests.TwoSlotRTagSeparation

#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.kindRoot_two
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.index_of_cast
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.kindRoot_injective
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.kindRoot_ne_rootOf
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.kindRoot_transcript_ne
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.rScheme_certRoots
#audit_axioms ProtogaLattice.Tests.TwoSlotRTagSeparation.v1RTagSeparation
