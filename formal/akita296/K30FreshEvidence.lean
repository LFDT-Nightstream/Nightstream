import K30FreshBinding
import K30FreshScope

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace PCS

open Classical

abbrev Tag (Root Link : Type) := BoundRoot (Roots Root Link)
abbrev Input (Root Proof Link : Type) := Point (Tag Root Link) (Proof × Proof)

variable {Root Proof Link : Type} (P : Commitment Root Proof Link)

def mainEntry (p : Input Root Proof Link) : Entry Proof :=
  (point p, (values p).1, p.2.2.2.1)

def auxEntry (p : Input Root Proof Link) : Entry Proof :=
  (point p, (values p).2, p.2.2.2.2)

theorem input_ext (p q : Input Root Proof Link) (same : p.1 = q.1)
    (m : mainEntry p = mainEntry q) (u : auxEntry p = auxEntry q) : p = q := by
  simp only [mainEntry, auxEntry, point, values, Prod.mk.injEq] at m u
  exact Prod.ext same (Prod.ext m.1 (Prod.ext (Prod.ext m.2.1 u.2.1) (Prod.ext m.2.2 u.2.2)))

variable (g : Header (Tag Root Link)) (s : Finset (Input Root Proof Link))

def firstAnswers (x : F) : Samples := (answers s x).1
def otherAnswers (x : F) : Samples := (answers s x).2

def mFit : Rows Width := fit Width (by decide) (indices s) (firstAnswers s)
def qFit : Rows (2 * Width) := fit (2 * Width) (by decide) (indices s) (otherAnswers s)

def duplicates : Prop :=
  twin P Width g.2.2.1 (extended P Width (by decide) (s.image mainEntry)
    (indices s) (firstAnswers s)) ∨
  twin P (2 * Width) g.2.2.2.1 (extended P (2 * Width) (by decide) (s.image auxEntry)
    (indices s) (otherAnswers s))

def altered : Prop :=
  rebind P Width (by decide) g.2.2.1 (s.image mainEntry) (indices s) (firstAnswers s) ∨
  rebind P (2 * Width) (by decide) g.2.2.2.1 (s.image auxEntry) (indices s) (otherAnswers s)

def mismatch (A : Key) : Prop :=
  differentImage P (projection A) g.2.2.1 g.1 g.2.2.2.2
    (projection A (mFit s).grid) (P.link (projection A) (mFit s))

variable (scope : Scope) (A : Key)

theorem checked (ok : batch (scopedTest (test P) scope) A g s) (p : Input Root Proof Link)
    (hp : p ∈ s) :
    opens P Width g.2.2.1 (mainEntry p) ∧ opens P (2 * Width) g.2.2.2.1 (auxEntry p) ∧
      P.verifyMap (projection A) g.2.2.1 g.1 g.2.2.2.2 = true := by
  obtain ⟨valid, eq⟩ := ok p hp
  subst g
  have h := ((valid_scoped _ _ _ _).mp valid).2
  simp only [Fresh.valid, test, Bool.and_eq_true] at h
  exact ⟨h.1.1, h.1.2, h.2⟩

theorem unique (ok : batch (scopedTest (test P) scope) A g s) (single : ¬ duplicates P g s) :
    Set.InjOn point (s : Set (Input Root Proof Link)) := by
  intro p hp q hq same
  obtain ⟨m, u, _⟩ := checked P g s scope A ok p hp
  obtain ⟨m', u', _⟩ := checked P g s scope A ok q hq
  refine input_ext p q ((ok p hp).2.trans (ok q hq).2.symm) ?_ ?_
  · by_contra ne
    exact single (Or.inl ⟨mainEntry p,
      Finset.mem_union_left _ (Finset.mem_image_of_mem _ hp), mainEntry q,
      Finset.mem_union_left _ (Finset.mem_image_of_mem _ hq), same, ne, m, m'⟩)
  · by_contra ne
    exact single (Or.inr ⟨auxEntry p,
      Finset.mem_union_left _ (Finset.mem_image_of_mem _ hp), auxEntry q,
      Finset.mem_union_left _ (Finset.mem_image_of_mem _ hq), same, ne, u, u'⟩)

theorem fits (ok : batch (scopedTest (test P) scope) A g s) (large : 3 * Width ≤ s.card)
    (single : ¬ duplicates P g s) (bound : ¬ altered P g s) (linear : ¬ mismatch P g s A) :
    Fits A g.1 (indices s) (answers s) := by
  have inj := unique P g s scope A ok single
  have card : (indices s).card = s.card := Finset.card_image_of_injOn inj
  have m : authentic P Width g.2.2.1 (s.image mainEntry) (indices s) (firstAnswers s) := by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hx
    rw [firstAnswers, answers_at s inj p hp]
    exact ⟨_, Finset.mem_image_of_mem mainEntry hp, (checked P g s scope A ok p hp).1⟩
  have q : authentic P (2 * Width) g.2.2.2.1 (s.image auxEntry) (indices s) (otherAnswers s) := by
    intro x hx
    obtain ⟨p, hp, rfl⟩ := Finset.mem_image.mp hx
    rw [otherAnswers, answers_at s inj p hp]
    exact ⟨_, Finset.mem_image_of_mem auxEntry hp, (checked P g s scope A ok p hp).2.1⟩
  obtain ⟨same, hm⟩ := decode P Width (by decide) _ _ _ _ (by omega) m
    (fun bad => single (.inl bad)) (fun bad => bound (.inl bad))
  obtain ⟨_, hq⟩ := decode P (2 * Width) (by decide) _ _ _ _ (by omega) q
    (fun bad => single (.inr bad)) (fun bad => bound (.inr bad))
  obtain ⟨p, hp⟩ := Finset.card_pos.mp ((by decide : 0 < 3 * Width).trans_le large)
  have cert := (checked P g s scope A ok p hp).2.2
  have image := image_eq P (projection A) _ _ _ (mFit s) same cert linear
  rw [projection_eq] at image
  refine ⟨join (mFit s) (qFit s), ?_, ?_⟩
  · rw [← grid_main]
    exact image
  · intro x hx
    rw [sample_join]
    exact Prod.ext (hm x hx) (hq x hx)

theorem evidence
    (bad : ambiguous (scopedTest (test P) scope) A g s ∨
      inconsistent (scopedTest (test P) scope) A g s) :
    duplicates P g s ∨ altered P g s ∨ mismatch P g s A := by
  by_cases clash : duplicates P g s
  · exact .inl clash
  rcases bad with ⟨ok, repeated⟩ | ⟨ok, inj, large, failure⟩
  · exact (repeated (unique P g s scope A ok clash)).elim
  · right
    by_contra no
    have size : 3 * Width ≤ (indices s).card := by
      rw [indices, Finset.card_image_of_injOn inj]
      exact large
    exact failure ((fits_iff _ _ _ _ size).mp
      (fits P g s scope A ok large clash (fun h => no (.inl h)) (fun h => no (.inr h))))

end PCS

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.mainEntry
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.auxEntry
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.input_ext
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.firstAnswers
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.otherAnswers
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.mFit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.qFit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.duplicates
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.altered
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.mismatch
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.checked
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.unique
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.fits
#audit_axioms ProtogaLattice.Akita.K30.Fresh.PCS.evidence
