import RecursiveFoldPacking
import RecursiveFoldPrimitive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

open Akita.Fresh24 Akita.Fresh24.Transaction
attribute [local instance] Circuit.fact_nonSquare_v1

variable {e k : ℕ} (r : Registration e k) (s : r.Submission)
  (S : CompressSetup (ℓ₀ := 6) r.lane)
  (prior : ∀ i, CompressSetup (ℓ₀ := 6) (r.lanes i))
  (o : Outcome (ℓ₀ := 6) r.lane)
  (packets : ∀ i, Outcome (ℓ₀ := 6) (r.lanes i))

noncomputable def extract : r.Witnesses :=
  r.assemble (S.freshWitness o) fun i => (prior i).freshWitness (packets i)

theorem fresh_of_clear (original : o.1 = s.terminal)
    (order : ∀ i, (packets i).1 = r.runs s i)
    {terminalLink : StateLinks (ℓ₀ := 6) r.lane}
    {earlierLink : ∀ i, StateLinks (ℓ₀ := 6) (r.lanes i)}
    (final : S.Clear o terminalLink)
    (others : ∀ i, (prior i).Clear (packets i) (earlierLink i)) :
    r.Fresh s (r.extract S prior o packets) := by
  apply r.fresh_of_packets
  · intro c
    rw [← original]
    exact (final c).2.2
  · intro i j
    rw [← order i]
    exact (others i j).2.2

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.fresh_of_clear
