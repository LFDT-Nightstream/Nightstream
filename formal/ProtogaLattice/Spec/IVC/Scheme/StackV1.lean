import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Implementation.Circuits.Assembly.Block
import ProtogaLattice.Implementation.IVC.Verifier.Key.DeciderKey
import ProtogaLattice.Implementation.Folding.Stack.Computation.Acc
import ProtogaLattice.Implementation.Folding.Merged.Computation.Prover
import ProtogaLattice.Foundations.Ring.Rq.Ajtai
import ProtogaLattice.Implementation.Folding.Stack.Computation.Step
import ProtogaLattice.Implementation.Folding.Stack.Computation.StepSpec

/-!
# The IVC's state hash pattern and its reasons to reject

Decision records: `paper/decisions/DR-027-stacked-claims.md`, "Dropping the refresh", and
`paper/decisions/DR-018-recursive-verifier.md`, items 1, 5 and 6. What the IVC on the lane cube
(`Spec.IVC.Scheme.V1`) takes from DR-018's one-slot IVC over the stacked step, which DR-030's unit H6e
deleted.

* `ivcDomainLabel`, `statePattern`: DR-018's domain and the state hash's I/O pattern.
* `IVCReject`: why the final verifier rejects, in the order it checks.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open scoped Matrix

variable {q r N M κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ}

namespace StackIVC

/-- DR-018's domain of the state hash. -/
def ivcDomainLabel : String := "ProtogaLattice/v1/ivc/poseidon2"

/-- The state hash's I/O pattern: `pp`'s 4 elements, `i`, `z_0` and `z_i` of `zw` each and the
accumulator digest's 4, then `w` elements. -/
def statePattern (zw w : ℕ) : List Op :=
  [Duplex.absorbPattern "ivc/state" (4 + 1 + (zw + zw) + 4),
    Duplex.squeezePattern "ivc/digest" kindF w]

/-- Why the final verifier rejects, in the order it checks: a proof after `0` steps or none after
`n ≥ 1`, or `z_n ≠ z_0` after `0`; `u_n`'s output state is not `h_n`; the fold of `u_n` into `U_n`
fails `stackFsCheck` (its fold index `n − 1` is `L` or more when `n > L`); the final check
fails. -/
inductive IVCReject
  | steps
  | outputHash
  | step (e : RejectReason)
  | finalCheck
  deriving DecidableEq, Repr

end StackIVC

end ProtogaLattice.Exec.IVC
