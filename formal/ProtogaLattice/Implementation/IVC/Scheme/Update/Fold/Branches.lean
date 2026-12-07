import ProtogaLattice.Implementation.IVC.Scheme.Update.Fold.State
import ProtogaLattice.Implementation.IVC.Scheme.Update.PriorVerifier
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.State

/-!
# Case analysis of the accepted clear-prefix update on its original prior proof
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput

open Circuit CompilerModel Protocols.IVC UpdateInput.Fresh
open UpdateCount (AcceptedUpdate)

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] laneFsVerify LaneIVC.fold LaneIVC.resumeState LaneIVC.proveStep

theorem before_base (u : Update) (h : u.2.prior = none) : beforeFold u = some (baseState u) := by
  rw [beforeFold,h]
  rfl

theorem before_resumed (u : Update) (p : ProofAt u.1) (h : u.2.prior = some p) :
    beforeFold u = (verifyPrior u.1 u.2.i (toData u.1 p)).map (fun z => resumedState u p z.1) := by
  rw [beforeFold,h]
  cases hv : verifyPrior u.1 u.2.i (toData u.1 p) with
  | none =>
    change Option.bind (verifyPrior u.1 u.2.i (toData u.1 p)) _ = _
    rw [hv]; rfl
  | some q =>
    change Option.bind (verifyPrior u.1 u.2.i (toData u.1 p)) _ = _
    rw [hv]; rfl

theorem branches (a b : AcceptedUpdate) (h : UpdateCountSnapshot.Agrees a b)
    (first : clear (request a (baseState a.val)) = clear (request b (baseState b.val)))
    (later : ∀ (pa : ProofAt a.val.1) (pb : ProofAt b.val.1), toData a.val.1 pa = toData b.val.1 pb →
      ∀ U : VerifierCompact.Acc, clear (request a (resumedState a.val pa U)) = clear (request b (resumedState b.val pb U))) :
    a.val.nextBytes = b.val.nextBytes := by
  have pd := prior_agrees h.dynamic
  cases p : a.val.2.prior <;> cases q : b.val.2.prior
  · exact (next_some a _ (before_base _ p)).trans (first.trans (next_some b _ (before_base _ q)).symm)
  · simp only [priorData,p,q,Option.map_none,Option.map_some,reduceCtorEq] at pd
  · simp only [priorData,p,q,Option.map_none,Option.map_some,reduceCtorEq] at pd
  case some.some pa pb =>
    have eq : toData a.val.1 pa = toData b.val.1 pb := by simpa only [priorData,p,q,Option.map_some,Option.some.injEq] using pd
    have hv := verifyPrior_agrees a b h (toData b.val.1 pb)
    have verify := (congrArg (verifyPrior a.val.1 a.val.2.i) eq).trans hv
    rw [next,next,before_resumed _ _ p,before_resumed _ _ q,verify]
    cases run : verifyPrior b.val.1 b.val.2.i (toData b.val.1 pb) with
    | none => rfl
    | some z =>
      exact (request_clear a _).trans ((later pa pb eq z.1).trans (request_clear b _).symm)

end ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput
