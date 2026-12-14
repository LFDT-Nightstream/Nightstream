import W24CreateWire
import W24CreateVerifier
import W24CreateEndpoints
import ProtogaLattice.Proofs.Compression.Heterogeneous.Create

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Exec.IVC
open Exec.IVC.CompactLane
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.Memory (fieldModulus)

local instance (s : PieceWire.Start Root fieldModulus) (c : PieceWire.Claim fieldModulus) :
    Decidable (PieceWire.ClaimChecks Run.wireDigest s c) := by
  unfold PieceWire.ClaimChecks
  infer_instance

def claimsOK (l : Ledger) (p : Submission) : Bool :=
  decide (∀ i, (p.claims i).steps.toNat = 1 ∧
    PieceWire.ClaimChecks Run.wireDigest (l.start i) (p.claims i))

theorem claimsOK_iff (l : Ledger) (p : Submission) :
    claimsOK l p = true ↔ ∀ i, (p.claims i).steps.toNat = 1 ∧
      PieceWire.ClaimChecks Run.wireDigest (l.start i) (p.claims i) :=
  decide_eq_true_iff

variable (l : Ledger) (p : Submission) (r : Direct.ThreeRun.Registered)
  (starts : ∀ i, l.start i =
    { (r.claims.run i).wireStart r.claims.seed (r.claims.initial i) with key := (l.start i).key })
  (claims : p.claims = r.claims.claim)

include starts claims

theorem claimsOK_of_registered : claimsOK l p = true := by
  apply (claimsOK_iff l p).mpr
  intro i
  rw [claims, starts]
  exact ⟨r.claims.oneStep i, r.claims.checked i⟩

theorem endpoints_eq : endpoints l p = Transaction.smallEndpoints r := by
  unfold endpoints smallEndpoints
  congr 1
  · funext i
    rw [starts]
    exact (Run.readState (r.claims.checked i).1).symm
  · funext i
    rw [claims]
    exact (Run.readState (r.claims.checked i).2.1).symm

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.claimsOK_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.claimsOK_of_registered
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.endpoints_eq
