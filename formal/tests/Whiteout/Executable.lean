import tests.Whiteout.Rounds
import ProtogaLattice.Implementation.Compression.Files.DirectReplay

/-! # Evaluation of fresh and main sumcheck messages -/

namespace Whiteout

open ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.Circuit
attribute [local instance] fact_nonSquare_v1

noncomputable section

theorem evaluate_main (u v c r : E) :
    DirectFile.evaluate [u, c - (u + u) - v, v] r = mainRow c ![u,v] r := by
  simp [DirectFile.evaluate, mainRow]
  ring

theorem evaluate_fresh (t : Chunk 7) (a c r : E) :
    DirectFile.evaluate (DirectFile.restore t a c) r = freshRow a c t r := by
  simp [DirectFile.evaluate, DirectFile.restore, freshRow, List.ofFn_succ, Fin.sum_univ_succ]
  ring

end
end Whiteout
