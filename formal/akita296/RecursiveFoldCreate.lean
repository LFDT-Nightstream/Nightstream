import RecursiveFoldMemory
import W24CreateVerifier
import W24CreateEndpoints

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

open Akita.Fresh24 Akita.Fresh24.Transaction Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1

variable {e : ℕ} (r : Registration e 3) (s : r.Submission) (w : r.Witnesses)

def endpoints : Endpoints where
  initial c := List.ofFn (r.checked c).claim.initial
  final c := List.ofFn (r.checked c).claim.final

def Runs (boundary : Endpoints) : Prop :=
  r.Public s ∧ r.Fresh s w ∧ r.Executed w ∧
    ∀ c, RunEndpoints (r.data c) (r.history w c) boundary c

def Accepted (tx : Create) : Prop := r.Public s ∧ check tx r.endpoints = true

def Recovered (tx : Create) : Prop := ExecutesCreate tx r.endpoints (r.Runs s w)

theorem create_or_hit (tx : Create) (ok : r.Accepted s tx) (opened : r.Fresh s w) :
    r.Recovered s w tx ∨ LaneHit (r.laneReport s w) ∨ r.MemoryHit w := by
  rcases r.execution_or_hit s w ok.1 opened with executed | bad
  · refine .inl ⟨⟨ok.1, opened, executed, fun c => ?_⟩, (check_iff tx r.endpoints).mp ok.2⟩
    exact ⟨rfl, rfl, (executed c).2.2.2.2.2.executes⟩
  · exact .inr bad

theorem false_implies_miss (tx : Create) (falseClaim : ¬ ∃ v, r.Recovered s v tx) :
    ¬ r.Recovered s w tx := fun success => falseClaim ⟨w, success⟩

end ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration

#audit_axioms ProtogaLattice.Exec.IVC.Lane.RecursiveFold.Registration.create_or_hit
