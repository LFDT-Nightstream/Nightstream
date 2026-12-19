import W24SetupExpansion
import W24SealedSubmission

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24

open NightstreamFPrime.Spec.Compression.Akita

def Inventory : Prop :=
  views.length = 39 ∧
  (views.map fun i => (i.degree, i.rows, i.cols, i.euclidean, i.bound)).dedup.length = 24 ∧
  (views.map fun i => (i.degree, i.rows, i.cols)).dedup.length = 23 ∧
  (views.get ⟨0, by decide⟩).size = 2 ^ 20

theorem inventory : Inventory := by
  unfold Inventory
  decide

/-- Akita (35) and Table 3. All occurrences use the same seed expansion, including
the offloaded root. The bound on a Euclidean view is squared. -/
structure SetupCoverage (s : SetupVector) : Prop where
  pin : Factored.Small.Sealed.Pinned s
  good : Pages.Good (Pages.blocks Replay.Setup.sampleSeed)
  inventory : Inventory
  fits : ∀ i : Index, (views.get i).size ≤ 2 ^ 20
  coefficient : ∀ i : Index, let I := views.get i
    ∀ (r : Fin I.rows) (c : Fin I.cols) (k : Fin I.degree),
      coeff (Setup.view I s r c) k.val =
        Pages.vector (Pages.blocks Replay.Setup.sampleSeed)
          ⟨(r.val * I.cols + c.val) * I.degree + k.val, (I.index_lt r c k.isLt).trans_le (fits i)⟩

theorem coverage {s : SetupVector} (pin : Factored.Small.Sealed.Pinned s) : SetupCoverage s := by
  obtain ⟨good, same⟩ := Pages.replay_iff.mp pin.1
  refine ⟨pin, good, inventory, fits, ?_⟩
  intro i I r c k
  rw [Setup.view, Matrix.of_apply, coeff_ofCoeffs _ k.isLt,
    dite_eq_left ((I.index_lt r c k.isLt).trans_le (fits i)), same]

theorem certified_setup (certificate : SeedCommit.checkRegistry = true) :
    ∃! s, SetupCoverage s := by
  obtain ⟨s, pin⟩ := Factored.Small.Sealed.pin_exists certificate
  exact ⟨s, coverage pin, fun _ h => Option.some.inj (h.pin.1.symm.trans pin.1)⟩

end ProtogaLattice.Akita.Fresh24.W24

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.inventory
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.coverage
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.certified_setup
