import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRTags
import tests.V1.AccumulationCompiledV1
import tests.Meta.AxiomAudit

/-!
# The parameter words and certificate tags of variant R at v1, and the form of a deployed target

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
deployed instance of variant R is keyed by a seed of bytes: its parameter words are a base list
and then the seed's bytes (`rWords`), so the seed is in the input of every tag that DR-008's
`Duplex.tag` derives from the words. The five capacities of a certificate's hashes are
`LaneTwoSlotIVC.certRoot` over those words: DR-008's tag of the hash in two elements, and the
hash's index in the third.

* `certRoot_two`, `rootOf_two`: the third element of a certificate hash's capacity is the hash's
  index, and the third element of `Duplex.rootOf` is `0`.
* `certRoot_ne_rootOf`, `certRoot_injective`: for `5 < q` a certificate hash's capacity is
  `Duplex.rootOf` of no tag, and two different hashes have different capacities.
* `rWords`: **the parameter words of the deployed instance**, a base list and then the seed's
  bytes.
* `rCertTags`: **the tags of variant R at v1** over parameter words.
* `rCertTags_nodup`, `rCertTags_off`: the five are pairwise different, and none is
  `Duplex.rootOf` of a tag.
* `AtDeployed`: **a statement of variant R at the deployed instance**, for every base list and
  every seed: the parameter words `rWords`, that seed, and the certificate tags of the words.
-/

namespace ProtogaLattice.Tests.CertTagsR

open ProtogaLattice.Math ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Tests.AccumulationCompiledV1

local notation "Q" => ProtogaLattice.Params.v1Modulus

section Generic

variable {q : ℕ} [NeZero q]

theorem certRoot_two (params : List ℕ) (role : CertRole) :
    certRoot q params role ⟨2, by norm_num⟩ = (role.index : ZMod q) :=
  rfl

theorem rootOf_two (tag : Fin q × Fin q) :
    toZ (Duplex.rootOf tag ⟨2, by norm_num⟩) = 0 :=
  toZ_zero

theorem index_pos_le (role : CertRole) : 0 < role.index ∧ role.index ≤ 5 := by
  cases role <;> exact ⟨by decide, by decide⟩

theorem index_injective : Function.Injective CertRole.index := fun a b h => by
  cases a <;> cases b <;> first | rfl | exact absurd h (by decide)

/-- **A certificate hash's capacity is `Duplex.rootOf` of no tag**, for `5 < q`: its third
element is the hash's index, which is not `0`. -/
theorem certRoot_ne_rootOf (hq : 5 < q) (params : List ℕ) (role : CertRole)
    (tag : Fin q × Fin q) : certRoot q params role ≠ fun j => toZ (Duplex.rootOf tag j) :=
  fun h => by
    have h2 := congrFun h ⟨2, by norm_num⟩
    rw [certRoot_two, rootOf_two, ZMod.natCast_eq_zero_iff] at h2
    have := Nat.le_of_dvd (index_pos_le role).1 h2
    have := (index_pos_le role).2
    omega

/-- **Two different hashes of a certificate have different capacities**, for `5 < q`: their
third elements are their indices. -/
theorem certRoot_injective (hq : 5 < q) (params : List ℕ) :
    Function.Injective (certRoot q params) := fun a b h => by
  have h2 := congrFun h ⟨2, by norm_num⟩
  rw [certRoot_two, certRoot_two, ZMod.natCast_eq_natCast_iff, Nat.ModEq,
    Nat.mod_eq_of_lt (lt_of_le_of_lt (index_pos_le a).2 hq),
    Nat.mod_eq_of_lt (lt_of_le_of_lt (index_pos_le b).2 hq)] at h2
  exact index_injective h2

end Generic

theorem five_lt_modulus : 5 < Q := by
  rw [Params.v1Modulus_eq]
  norm_num

/-- **The certificate tags of variant R at v1** over the parameter words `params`: each hash's
capacity is `certRoot` of its role. -/
def rCertTags (params : List ℕ) : V1Tags where
  transcript := certRoot Q params .transcript
  freshLeaf := certRoot Q params .freshLeaf
  freshNode := certRoot Q params .freshNode
  accLeaf := certRoot Q params .accLeaf
  accNode := certRoot Q params .accNode

/-- The five tags of `rCertTags`, in the order of `VariantR.certRoots`. -/
def tagList (T : V1Tags) : List (Fin 4 → ZMod Q) :=
  [T.transcript, T.freshLeaf, T.freshNode, T.accLeaf, T.accNode]

theorem tagList_rCertTags (params : List ℕ) :
    tagList (rCertTags params) = [CertRole.transcript, CertRole.freshLeaf, CertRole.freshNode,
      CertRole.accLeaf, CertRole.accNode].map (certRoot Q params) :=
  rfl

/-- **The five tags of `rCertTags` are pairwise different.** -/
theorem rCertTags_nodup (params : List ℕ) : (tagList (rCertTags params)).Nodup := by
  rw [tagList_rCertTags]
  exact List.Nodup.map (certRoot_injective five_lt_modulus params) (by decide)

/-- **No tag of `rCertTags` is `Duplex.rootOf` of a tag.** -/
theorem rCertTags_off (params : List ℕ) (c : Fin 4 → ZMod Q)
    (hc : c ∈ tagList (rCertTags params)) (tag : Fin Q × Fin Q) :
    c ≠ fun j => toZ (Duplex.rootOf tag j) := by
  rw [tagList_rCertTags] at hc
  obtain ⟨role, -, rfl⟩ := List.mem_map.mp hc
  exact certRoot_ne_rootOf five_lt_modulus params role tag

/-- **The parameter words of the deployed instance of variant R**: the list `base`, and then
the seed's bytes, one word a byte. This is the form that the open propositions of variant R ask
of a family of instances that a seed keys (`OpenSecurity.two_slot_recursion_transfer`). -/
def rWords (base : List ℕ) (seed : List UInt8) : List ℕ :=
  base ++ seed.map UInt8.toNat

/-- **A statement of variant R at the deployed instance**: `P` for every base list and every
seed, at the parameter words `rWords base seed`, the seed, and the certificate tags of those
words. The seed keys the commitment key and is in the parameter words of every tag. -/
def AtDeployed (P : List ℕ → List UInt8 → V1Tags → Prop) : Prop :=
  ∀ (base : List ℕ) (seed : List UInt8),
    P (rWords base seed) seed (rCertTags (rWords base seed))

end ProtogaLattice.Tests.CertTagsR

#audit_axioms ProtogaLattice.Tests.CertTagsR.certRoot_two
#audit_axioms ProtogaLattice.Tests.CertTagsR.rootOf_two
#audit_axioms ProtogaLattice.Tests.CertTagsR.index_pos_le
#audit_axioms ProtogaLattice.Tests.CertTagsR.index_injective
#audit_axioms ProtogaLattice.Tests.CertTagsR.certRoot_ne_rootOf
#audit_axioms ProtogaLattice.Tests.CertTagsR.certRoot_injective
#audit_axioms ProtogaLattice.Tests.CertTagsR.five_lt_modulus
#audit_axioms ProtogaLattice.Tests.CertTagsR.tagList_rCertTags
#audit_axioms ProtogaLattice.Tests.CertTagsR.rCertTags_nodup
#audit_axioms ProtogaLattice.Tests.CertTagsR.rCertTags_off
