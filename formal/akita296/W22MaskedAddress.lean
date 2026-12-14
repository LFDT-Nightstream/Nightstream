import W24MaskedAddressComplete
import W22Body
import W22Address

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open ProtogaLattice.Exec
open Fresh24.Factored.Small
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev Atom := Rq terminal.innerDegree
abbrev Stripe := Fin terminal.innerRank → Atom
abbrev Input := Fresh24.Factored.Small.Ideal.Short.Input
abbrev DigestValue := Fresh24.Factored.Small.Ideal.Short.DigestValue
abbrev Hash := Fresh24.Factored.Small.Ideal.Short.Hash
abbrev TypedReply := Public.Response
abbrev Wire (r : Early.Registered) := Public.Wire r BodyCodec.width
abbrev Key (r : Early.Registered) := Address (Wire r) 507

@[ext] structure Point (r : Early.Registered) where
  base : Key r
  tagE : Option DigestValue
  tagT : Option DigestValue

variable {r : Early.Registered}

instance : Fintype (Point r) := by
  letI : Finite (Point r) := Finite.of_injective
    (fun p : Point r => (p.base, p.tagE, p.tagT))
    (by intro x y h; simp only [Prod.mk.injEq] at h; exact Point.ext h.1 h.2.1 h.2.2)
  exact Fintype.ofFinite _

def last : Fin terminal.blocks := ⟨terminal.blocks - 1, by decide⟩

def eOf (w : Wire r) : Atom := w.2.data.partials last

def tOf (w : Wire r) : Stripe := w.2.data.state last

def write (j : ℕ) (e : Atom) (t : Stripe) (w : Wire r) : Wire r :=
  (w.1, { w.2 with data := { w.2.data with
        partials := if 506 ≤ j then Function.update w.2.data.partials last e else w.2.data.partials
        state := if 413 ≤ j then Function.update w.2.data.state last t else w.2.data.state } })

def erase (j : ℕ) (w : Wire r) : Wire r := write j 0 0 w

def page (key : Key r) : ℕ → Wire r
  | 0 => key.first
  | j + 1 => key.rest[j]?.getD key.first

def mapKey (f : ℕ → Wire r → Wire r) (key : Key r) : Key r :=
  Ideal.Pages.request 507 (fun j => f j (page key j)) key.rest.length

def masked (key : Key r) (e t : DigestValue) : Point r :=
  ⟨mapKey erase key, if 506 ≤ key.rest.length then some e else none,
    if 413 ≤ key.rest.length then some t else none⟩

def current (key : Key r) := page key key.rest.length

def back (hash : Hash) (key : Key r) : Point r :=
  masked key (hash (.inl (eOf (current key)))) (hash (.inr (tOf (current key))))

abbrev lookup := Fresh24.Factored.Small.Ideal.Short.lookup

def candidate (record : List (Input × DigestValue)) (point : Point r) : Key r :=
  let e := match lookup record point.tagE with | some (.inl x) => x | _ => 0
  let t := match lookup record point.tagT with | some (.inr x) => x | _ => 0
  mapKey (fun j => write j e t) point.base

def Matches (record : List (Input × DigestValue)) (point : Point r) (key : Key r) : Prop :=
  masked key (point.tagE.getD 0) (point.tagT.getD 0) = point ∧
    (506 ≤ key.rest.length → (.inl (eOf (current key)), point.tagE.getD 0) ∈ record) ∧
    (413 ≤ key.rest.length → (.inr (tOf (current key)), point.tagT.getD 0) ∈ record)

open Classical in
def resolve (record : List (Input × DigestValue)) (point : Point r) : Option (Key r) :=
  let key := candidate record point
  if Matches record point key then some key else none

theorem resolves (hash : Hash) (record : List (Input × DigestValue))
    (honest : ∀ entry ∈ record, entry.2 = hash entry.1)
    (point : Point r) (address : Key r) (solved : resolve record point = some address) :
    back hash address = point := by
  unfold resolve at solved
  dsimp only at solved
  split at solved
  · rename_i good
    cases solved
    obtain ⟨same, he, ht⟩ := good
    refine Eq.trans ?_ same
    apply Point.ext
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

#audit_axioms ProtogaLattice.Akita.W22.Short.resolves

end
end ProtogaLattice.Akita.W22.Short
