import RecursiveFoldProfile

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

open AdaptiveFoldGame
attribute [local instance] Circuit.fact_nonSquare_v1

variable {e k : ℕ} (r : Registration e k)

abbrev Index := Option (Fin r.packets)

def count : r.Index → ℕ
  | none => k
  | some i => r.size i

def batch : (i : r.Index) → Fin (r.count i) → V1Lane e
  | none => r.lane
  | some i => r.lanes i

abbrev Headers (i : r.Index) := Lane.Runs (ℓ₀ := 6) (r.batch i)

def submitted (s : r.Submission) : (i : r.Index) → r.Headers i
  | none => s.terminal
  | some i => r.runs s i

abbrev Openings (i : r.Index) := ∀ j, (r.batch i j).types.FreshWitness

def assembleAll (w : ∀ i, r.Openings i) : r.Witnesses :=
  r.assemble (w none) fun i => w (some i)

variable (s : r.Submission) (w : ∀ i, r.Openings i)

theorem fresh_of_all (opened : ∀ i j,
    FreshOK (ℓ₀ := 6) (r.batch i j) (r.submitted s i j).fresh (w i j)) :
    r.Fresh s (r.assembleAll w) :=
  r.fresh_of_packets s (w none) (fun i => w (some i)) (opened none) (fun i => opened (some i))

theorem index_bound (limit : k ≤ 32) (ok : r.Public s) : Fintype.card r.Index ≤ 64 := by
  rw [Fintype.card_option, Fintype.card_fin]
  have := (r.limits s ok).2.1
  omega

theorem index_three {r : Registration e 3} (s : r.Submission) (ok : r.Public s) :
    Fintype.card r.Index ≤ 7 := by
  rw [Fintype.card_option, Fintype.card_fin]
  exact (create_limits s ok).2.1

theorem batch_bounds (positive : 0 < k) (ok : r.Public s)
    (fits : claimCount (fun c => (s.terminal c).steps) ≤ 32) (i : r.Index) :
    0 < r.count i ∧ claimCount (fun j => (r.submitted s i j).steps) ≤ 32 := by
  cases i with
  | none => exact ⟨positive, fits⟩
  | some i =>
    exact ⟨(r.size_range i).1, (r.packet_claims s ok i).2.trans_le (r.size_range i).2⟩

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.fresh_of_all
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.index_bound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.index_three
#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.batch_bounds
