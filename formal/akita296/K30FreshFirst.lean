import K30FreshCertificate

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical

namespace Route

variable {T : Types} (S : Scheme T) (R : Relations T) (t : Terminal T)

def expected : HashInput T := ⟨S.key, t.steps, t.z0, t.zn, t.running⟩

def decoded : HashInput T := (R.read t.w).1.next (R.read t.w).2

def firstFold : FoldClaim T :=
  let u := (R.read t.w).1
  ⟨u.iteration - 1, u.running, u.fresh, u.proof, t.running, t.W⟩

theorem first_or_collision (sound : S.CircuitSound R) (ok : valid S R t) (n : ℕ)
    (length : t.steps = n + 2) (later : Walk.Solver T) :
    checked S R later n (n + 1) (start S R t) = some (firstFold R t) ∨
    Extraction.Valid S R (claim R t) (.collision (expected S t) (decoded R t)) := by
  obtain ⟨_, carried, _, fresh⟩ := ok
  obtain ⟨transition, binds⟩ := sound _ _ fresh
  by_cases matchKey : decoded R t = expected S t
  · left
    have index : (R.read t.w).1.iteration = n + 1 := by
      have bound := congrArg HashInput.iteration matchKey
      simp only [expected, decoded, Input.next, length] at bound
      omega
    unfold decoded expected at matchKey
    simp only [checked, start, claim, Pending.startSplit, Pending.advance, matchKey,
      ↓reduceIte, index, Nat.succ_ne_zero, seek, Nat.add_sub_cancel, firstFold]
  · exact .inr ⟨Ne.symm matchKey, carried.symm.trans (binds.trans transition.2.2.1)⟩

end Route

namespace Run

variable {Root Proof : Type} {B : Accumulator Root Proof} (r : Run Root Proof B)
  (h : Oracle Root Proof) (z : Path r.T)

theorem first_or_collision (out : r.producer.run h = some z) (length : z.1.steps = 3)
    (ok : Route.valid (r.S h) (r.R h) z.1) :
    r.reached 2 1 h (Route.firstFold (r.R h) z.1) ∨
    Extraction.Valid (r.S h) (r.R h) (Route.claim (r.R h) z.1)
      (.collision (Route.expected (r.S h) z.1) (Route.decoded (r.R h) z.1)) := by
  rcases Route.first_or_collision _ _ _ (r.circuit h) ok 1 length z.2 with found | clash
  · exact .inl ⟨z, out, length.le, ok, found⟩
  · exact .inr clash

theorem unique_or_msis (n k : ℕ) (f : FoldClaim r.T)
    (hit : r.reached n k h f) (ok : ¬ r.failure n k h) (v : Unmix.Vector) (short : r.short f v) :
    let candidate := r.recover (r.producer.queries h) f
    candidate = v ∨
      IsMSISSolution (negaNorm Params.v1Modulus 64) (key r.app r.seed) 2 (candidate - v) := by
  have good := (r.outside n k h f hit ok).2.2.1
  exact or_iff_not_imp_left.mpr (binding_collision good.2 short.2 good.1 short.1)

end Run

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.expected
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.decoded
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.firstFold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Route.first_or_collision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.first_or_collision
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Run.unique_or_msis
