import K30Uniform
import ProtogaLattice.Implementation.Compression.Akita.Setup.PrefixTable

set_option autoImplicit false
set_option maxRecDepth 12288
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.K30.Expansion

open Exec.IVC.Lane AkitaStageThree AkitaSetupPrefixTable AkitaSetupPage
open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)

def slot : Registered → Slot
  | .v27 => .v27
  | .v28 => .v28
  | .v29w28 | .v29w29 => .v29
  | .v30w29 | .v30w30 => .v30

theorem rounds (r : Registered) : (slot r).rounds = r.setupVars := by cases r <;> rfl

theorem page_le (j : Slot) : pageCount j ≤ pageCount .v30 := by cases j <;> decide

def restrict (ps : Pages .v30) (j : Slot) : Pages j :=
  Vector.ofFn fun k => ps.get (Fin.castLE (page_le j) k)

theorem derived {ps : Pages .v30} {budget : ℕ} (full : derive .v30 budget = some ps) (j : Slot) :
    derive j budget = some (restrict ps j) := by
  apply (derived_iff ..).mpr
  intro k
  have eq := (derived_iff ..).mp full (Fin.castLE (page_le j) k)
  rw [Fin.getElem_fin, restrict, Vector.getElem_ofFn]
  exact eq

def words (ps : Pages .v30) : Supply := fun i => coefficient ps i

def inputs (r : Registered) (ps : Pages (slot r)) : Fin (2^r.setupVars) → Zq :=
  fun i => coefficient ps (Fin.cast (congrArg (2 ^ ·) (rounds r).symm) i)

theorem same (r : Registered) (ps : Pages .v30) :
    inputs r (restrict ps (slot r)) = supply r (words ps) := by
  funext i
  have picked (j : Slot) (k : Fin (pageCount j)) :
      (restrict ps j).get k = ps.get (Fin.castLE (page_le j) k) := by
    change (restrict ps j)[k.val] = _
    rw [restrict, Vector.getElem_ofFn]
  simp only [inputs, words, supply, coefficient]
  simp only [picked]
  rfl

theorem matrices {ps : Pages .v30} {budget : ℕ} (full : derive .v30 budget = some ps)
    (r : Registered) :
    ∃ part : Pages (slot r), derive (slot r) budget = some part ∧
      ∀ i ∈ (view r).views, Setup.view i (inputs r part) = Setup.view i (words ps) := by
  refine ⟨restrict ps (slot r), derived full _, fun i mem => ?_⟩
  rw [same]
  exact same_view _ _ _ mem

theorem tail (ps : Pages .v30) :
    words ps ⟨Slot.v30.naturalLength, by decide⟩ = ps[3840][0] := by
  have h :=
    coefficient_page ps ⟨3840, by decide⟩ ⟨0, by decide⟩ (by decide)
  exact h

end ProtogaLattice.Akita.K30.Expansion

#audit_axioms ProtogaLattice.Akita.K30.Expansion.rounds
#audit_axioms ProtogaLattice.Akita.K30.Expansion.page_le
#audit_axioms ProtogaLattice.Akita.K30.Expansion.derived
#audit_axioms ProtogaLattice.Akita.K30.Expansion.same
#audit_axioms ProtogaLattice.Akita.K30.Expansion.matrices
#audit_axioms ProtogaLattice.Akita.K30.Expansion.tail
