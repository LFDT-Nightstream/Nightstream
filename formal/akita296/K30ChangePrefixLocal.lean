import K30ChangePrefixOracle

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Prefix

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
open ProtogaLattice.Compression
open NightstreamFPrime.Spec.Compression.Akita.Extract
open Fresh24 K30Challenges
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

variable (d : Deployment) (ends : Ends) (x : Raw) (r r' : Replies)
  (session session' : Fin 4 → CompressedTranscript.Word)

theorem oracleState_eq {X : Type} (output : X) :
    state d output (oracleFile d ends x r session) =
      state d output (oracleFile d ends x r' session') := rfl

theorem oraclePage_eq (k : ℕ) (same : ∀ i : Fin 165, i.val < k → r i = r' i) :
    page d (oracleFile d ends x r session) k = page d (oracleFile d ends x r' session') k := by
  unfold page
  split
  · rfl
  split
  · rename_i eq
    subst k
    have rho : (fun c => ((path d (oracleFile d ends x r session)).fresh c).rho) =
        (fun c => ((path d (oracleFile d ends x r' session')).fresh c).rho) := by
      funext c i
      change sample Reply E (extend r (27*c.val+2+i.val)) = sample Reply E (extend r' (27*c.val+2+i.val))
      unfold extend
      rw [dite_eq_left (by omega), dite_eq_left (by omega), same _ (by simp only; omega)]
    unfold namedPage
    rw [rho]
    rfl
  · rfl

theorem afterPrefix (f : File ends) (k : ℕ) (late : 165 < k) : page d f k = none := by
  unfold page
  rw [dite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
    ite_eq_right (by omega), dite_eq_right (by omega), ite_eq_right (by omega)]

end
end ProtogaLattice.Akita.K30.Change.Wire.Prefix

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.oracleState_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.oraclePage_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Prefix.afterPrefix
