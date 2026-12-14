import W24MaskedAddressComplete
import K30ChangeVisible

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Compact

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open ProtogaLattice.Exec
open Fresh24.Factored.Small
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev Atom := Rq Key30.terminal.innerDegree
abbrev Stripe := Fin Key30.terminal.innerRank → Atom
abbrev Input := Fresh24.Factored.Small.Ideal.Short.Input
abbrev DigestValue := Fresh24.Factored.Small.Ideal.Short.DigestValue
abbrev Hash := Fresh24.Factored.Small.Ideal.Short.Hash
abbrev TypedReply := Packet.Word (Fq2 Memory.fieldModulus 2)
@[ext] structure Masked (K : Type) where
  base : K
  tagE : Option DigestValue
  tagT : Option DigestValue

instance {K : Type} [Finite K] : Fintype (Masked K) := by
  letI : Finite (Masked K) := Finite.of_injective
    (fun p : Masked K => (p.base, p.tagE, p.tagT))
    (by intro x y h; simp only [Prod.mk.injEq] at h; exact Masked.ext h.1 h.2.1 h.2.2)
  exact Fintype.ofFinite _

abbrev Point (D : Deployment) (M : Type) := Masked (Key D M)

variable {D : Deployment} {M : Type}

noncomputable def last : Fin Key30.terminal.blocks := ⟨Key30.terminal.blocks - 1, by decide⟩

noncomputable def eOf (w : Word D M) : Atom := w.opening.partials last

noncomputable def tOf (w : Word D M) : Stripe := w.opening.state last

noncomputable def write (j : ℕ) (e : Atom) (t : Stripe) (w : Word D M) : Word D M :=
  { w with opening := { w.opening with
        partials := if 734 ≤ j then Function.update w.opening.partials last e else w.opening.partials
        state := if 641 ≤ j then Function.update w.opening.state last t else w.opening.state } }

noncomputable def erase (j : ℕ) (w : Word D M) : Word D M := write j 0 0 w

noncomputable def page (key : Key D M) : ℕ → Word D M
  | 0 => key.first
  | j + 1 => key.rest[j]?.getD key.first

noncomputable def mapKey (f : ℕ → Word D M → Word D M) (key : Key D M) : Key D M :=
  Ideal.Pages.request maxStages (fun j => f j (page key j)) key.rest.length

noncomputable def masked (key : Key D M) (e t : DigestValue) : Point D M :=
  ⟨mapKey erase key, if 734 ≤ key.rest.length then some e else none,
    if 641 ≤ key.rest.length then some t else none⟩

noncomputable def current (key : Key D M) := page key key.rest.length

noncomputable def back (hash : Hash) (key : Key D M) : Point D M :=
  masked key (hash (.inl (eOf (current key)))) (hash (.inr (tOf (current key))))

abbrev lookup := Fresh24.Factored.Small.Ideal.Short.lookup

noncomputable def candidate (record : List (Input × DigestValue)) (point : Point D M) : Key D M :=
  let e := match lookup record point.tagE with | some (.inl x) => x | _ => 0
  let t := match lookup record point.tagT with | some (.inr x) => x | _ => 0
  mapKey (fun j => write j e t) point.base

def Matches (record : List (Input × DigestValue)) (point : Point D M) (key : Key D M) : Prop :=
  masked key (point.tagE.getD 0) (point.tagT.getD 0) = point ∧
    (734 ≤ key.rest.length → (.inl (eOf (current key)), point.tagE.getD 0) ∈ record) ∧
    (641 ≤ key.rest.length → (.inr (tOf (current key)), point.tagT.getD 0) ∈ record)

open Classical in
noncomputable def resolve (record : List (Input × DigestValue)) (point : Point D M) : Option (Key D M) :=
  let key := candidate record point
  if Matches record point key then some key else none

theorem resolves (hash : Hash) (record : List (Input × DigestValue))
    (honest : ∀ entry ∈ record, entry.2 = hash entry.1)
    (point : Point D M) (address : Key D M) (solved : resolve record point = some address) :
    back hash address = point := by
  unfold resolve at solved
  dsimp only at solved
  split at solved
  · rename_i good
    cases solved
    obtain ⟨same, he, ht⟩ := good
    refine Eq.trans ?_ same
    apply Masked.ext
    · rfl
    · simp only [back, masked]
      split
      · rename_i h
        exact congrArg some (honest _ (he h)).symm
      · rfl
    · simp only [back, masked]
      split
      · rename_i h
        exact congrArg some (honest _ (ht h)).symm
      · rfl
  · cases solved

#audit_axioms ProtogaLattice.Akita.K30.Change.Compact.resolves

end
end ProtogaLattice.Akita.K30.Change.Compact
