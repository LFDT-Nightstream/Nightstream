import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseCoinOffTag
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRTags
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotRDirectClose

/-!
# Variant R: the ideal direct close queries off the tag of a tagged sponge

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Protocols.IVC.offTag_coinCheckM` (`Proofs.IVC.Scheme.DirectCloseCoinOffTag`) asks that each
kind's five capacities are roots other than the tag of the compiled verifier's sponge. Here
the sponge's tag is `Duplex.rootOf` of a tag of two elements, as DR-008 derives every tagged
hash's capacity, and the condition follows from `VariantR.TagsOffRoots`: no capacity of a
certificate is `Duplex.rootOf` of a tag.

* `VariantR.taggedRoot`: the capacity of a tag of two elements.
* `VariantR.closeRoots`, `VariantR.card_closeRoots_le`: **the roots of the compiled direct
  close**: the sponge's tag and both kinds' five capacities, at most eleven.
* `VariantR.stepRootsOff`: each kind's five capacities are among them and none is the tag.
* `VariantR.offTag_coinCheckM`: **the ideal direct close at given positions queries off the
  tag.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Compression.Game

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K 4 ν lam l₂ sp tq ρ)

omit [Fact q.Prime] in
/-- The capacity that DR-008 gives a hash with the tag `tg`. -/
def taggedRoot (tg : Fin q × Fin q) : Fin 4 → ZMod q :=
  fun j => toZ (Duplex.rootOf tg j)

/-- **The roots of the compiled direct close**: the tag of the compiled verifier's sponge and
both kinds' five capacities. -/
def closeRoots (tag : Fin 4 → ZMod q) : Finset (Fin 4 → ZMod q) :=
  insert tag (R.certRoots .light ++ R.certRoots .refresh).toFinset

omit [NeZero q] in
theorem card_closeRoots_le (tag : Fin 4 → ZMod q) : #(R.closeRoots tag) ≤ 11 :=
  (card_insert_le _ _).trans (Nat.succ_le_succ (List.toFinset_card_le _))

omit [NeZero q] in
theorem tag_mem_closeRoots (tag : Fin 4 → ZMod q) : tag ∈ R.closeRoots tag :=
  mem_insert_self _ _

omit [NeZero q] in
theorem certRoots_subset_closeRoots (tag : Fin 4 → ZMod q) (kind : CircuitKind)
    {c : Fin 4 → ZMod q} (hc : c ∈ R.certRoots kind) : c ∈ R.closeRoots tag := by
  refine mem_insert_of_mem (List.mem_toFinset.mpr (List.mem_append.mpr ?_))
  cases kind
  · exact Or.inl hc
  · exact Or.inr hc

/-- **Each kind's five capacities are roots of the compiled direct close and none is its
tag**, for a tag of two elements and capacities that are `Duplex.rootOf` of no tag. -/
theorem stepRootsOff (off : R.TagsOffRoots) (tg : Fin q × Fin q) (kind : CircuitKind) :
    (R.steps kind).StepRootsOff (R.closeRoots (taggedRoot tg)) (taggedRoot tg) := by
  have each : ∀ c ∈ R.certRoots kind,
      c ∈ R.closeRoots (taggedRoot tg) ∧ c ≠ taggedRoot tg := fun c hc =>
    ⟨R.certRoots_subset_closeRoots _ kind hc, off kind c hc tg⟩
  exact ⟨each _ (by simp [certRoots]), each _ (by simp [certRoots]),
    each _ (by simp [certRoots]), each _ (by simp [certRoots]), each _ (by simp [certRoots])⟩

variable (Ds : CircuitKind → SpotDecider (ZMod q) 4)

/-- **The ideal direct close at given positions queries off the tag of a tagged sponge**: for
capacities that are `Duplex.rootOf` of no tag, each query of `coinCheckM` on any claim and any
lists of elements is at a state with a chain, among its own calls, from one of the kinds'
capacities, and none of them is the capacity of the tag `tg`. -/
theorem offTag_coinCheckM (off : R.TagsOffRoots) (tg : Fin q × Fin q) {rt : ℕ}
    (bound : CircuitKind → ℕ)
    (claim : R.DirectCloseIdealClaim Ds × (CircuitKind → List (ZMod q))) :
    OffTag (R.closeRoots (taggedRoot tg)) (taggedRoot tg) (coinCheckM (r := rt) bound claim) :=
  Protocols.IVC.offTag_coinCheckM (R.stepRootsOff off tg) bound claim

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
