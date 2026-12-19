import W24EnvelopeReduction

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

abbrev Atom := Rq terminal.innerDegree
abbrev Stripe := Fin terminal.innerRank → Atom
abbrev Input := Atom ⊕ Stripe
abbrev DigestValue := Replay.Bytes 32
abbrev Hash := Input → DigestValue

@[ext] structure Point (Id : Type) where
  base : Key Id
  tagE : Option DigestValue
  tagT : Option DigestValue

variable {Id : Type}

instance [Finite Id] : Fintype (Point Id) := by
  letI : Finite (Point Id) := Finite.of_injective
    (fun p : Point Id => (p.base, p.tagE, p.tagT))
    (by intro x y h; simp only [Prod.mk.injEq] at h; exact Point.ext h.1 h.2.1 h.2.2)
  exact Fintype.ofFinite _

def last : Fin terminal.blocks := ⟨terminal.blocks - 1, by decide⟩

def eOf (w : Starstream.Message Id) : Atom := w.data.2.partials last

def tOf (w : Starstream.Message Id) : Stripe := w.data.2.state last

def write (j : ℕ) (e : Atom) (t : Stripe) (w : Starstream.Message Id) : Starstream.Message Id :=
  { w with data := (w.data.1,
      { w.data.2 with
        partials := if 567 ≤ j then Function.update w.data.2.partials last e else w.data.2.partials
        state := if 474 ≤ j then Function.update w.data.2.state last t else w.data.2.state }) }

def erase (j : ℕ) (w : Starstream.Message Id) : Starstream.Message Id := write j 0 0 w

def page (key : Key Id) : ℕ → Starstream.Message Id
  | 0 => key.first
  | j + 1 => key.rest[j]?.getD key.first

def mapKey (f : ℕ → Starstream.Message Id → Starstream.Message Id) (key : Key Id) : Key Id :=
  Pages.request 568 (fun j => f j (page key j)) key.rest.length

def masked (key : Key Id) (e t : DigestValue) : Point Id :=
  ⟨mapKey erase key, if 567 ≤ key.rest.length then some e else none,
    if 474 ≤ key.rest.length then some t else none⟩

def current (key : Key Id) := page key key.rest.length

def back (hash : Hash) (key : Key Id) : Point Id :=
  masked key (hash (.inl (eOf (current key)))) (hash (.inr (tOf (current key))))

def lookup (record : List (Input × DigestValue)) (tag : Option DigestValue) : Option Input :=
  (record.find? fun entry => some entry.2 == tag).map Prod.fst

def candidate (record : List (Input × DigestValue)) (point : Point Id) : Key Id :=
  let e := match lookup record point.tagE with | some (.inl x) => x | _ => 0
  let t := match lookup record point.tagT with | some (.inr x) => x | _ => 0
  mapKey (fun j => write j e t) point.base

def Matches (record : List (Input × DigestValue)) (point : Point Id) (key : Key Id) : Prop :=
  masked key (point.tagE.getD 0) (point.tagT.getD 0) = point ∧
    (567 ≤ key.rest.length → (.inl (eOf (current key)), point.tagE.getD 0) ∈ record) ∧
    (474 ≤ key.rest.length → (.inr (tOf (current key)), point.tagT.getD 0) ∈ record)

open Classical in
def resolve (record : List (Input × DigestValue)) (point : Point Id) : Option (Key Id) :=
  let key := candidate record point
  if Matches record point key then some key else none

theorem resolves (hash : Hash) (record : List (Input × DigestValue))
    (honest : ∀ entry ∈ record, entry.2 = hash entry.1)
    (point : Point Id) (address : Key Id) (solved : resolve record point = some address) :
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

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.resolves

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
