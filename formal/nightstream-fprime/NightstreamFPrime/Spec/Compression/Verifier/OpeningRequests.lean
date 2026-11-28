import NightstreamFPrime.Spec.Compression.Algebra.Point

/-! SPEC.md Algorithm 10, step 11. -/

namespace NightstreamFPrime.Spec.Compression.Verifier

open NightstreamFPrime.Spec.Compression.Algebra

variable {K C : Type} [Field K]

abbrev OpeningRequest (C K : Type) := C × List K × K

def checkOpeningRequests [DecidableEq C] [DecidableEq K]
    (observed : List (OpeningRequest C K)) (key witness inverse : C)
    (rowVars spanVars zeros : ℕ) (omega : K) (kp ρ : List K) (kv wv sharedInverse : K) : Bool :=
  decide (observed = [(key, kp ++ rowPoint rowVars omega, kv), (witness, ρ, wv),
    (inverse, ρ.take spanVars ++ List.replicate zeros 0, sharedInverse)])

theorem checkOpeningRequests_iff [DecidableEq C] [DecidableEq K]
    (observed : List (OpeningRequest C K)) (key witness inverse : C)
    (rowVars spanVars zeros : ℕ) (omega : K) (kp ρ : List K) (kv wv sharedInverse : K) :
    checkOpeningRequests observed key witness inverse rowVars spanVars zeros omega kp ρ kv wv sharedInverse = true ↔
      observed = [(key, kp ++ rowPoint rowVars omega, kv), (witness, ρ, wv),
        (inverse, ρ.take spanVars ++ List.replicate zeros 0, sharedInverse)] := by
  simp [checkOpeningRequests]

end NightstreamFPrime.Spec.Compression.Verifier
