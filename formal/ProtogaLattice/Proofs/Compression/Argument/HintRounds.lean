import ProtogaLattice.Proofs.Compression.Argument.TableRounds
import ProtogaLattice.Implementation.Transcript.FiatShamir.Rounds

/-! # Omitting the linear coefficient in compression sum-checks -/

namespace ProtogaLattice.Exec.TableRounds

open ProtogaLattice.Compression.Lib IVC.Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

variable {k n d : ℕ}

def advance (claim : E) (body : Chunk d) (x : E) :=
  (roundPoly (List.ofFn body) claim).eval x

theorem advance_eq (p : UPoly E) (claim x : E) (positive : 1 ≤ d)
    (degree : p.toPoly.natDegree ≤ d) (sum : p.toPoly.eval 0 + p.toPoly.eval 1 = claim) :
    advance claim (compress d p) x = p.toPoly.eval x := by
  rw [advance, ← UPoly.eval_toPoly, toPoly_roundPoly_compress positive _ _ degree
    (by rwa [← UPoly.eval_toPoly, ← UPoly.eval_toPoly])]

end ProtogaLattice.Exec.TableRounds
