import ProtogaLattice.Implementation.Machines.Cost.Lane

/-!
# The honest fold prover on its complete wire input and output
-/

namespace ProtogaLattice.Exec.IVC.LaneCost

/-- Produce the honest fold proof, folded accumulator and opening on the given prover state. -/
def fold_prover (control : ℕ) (time : Polynomial ℕ) : Prop :=
  computesWithin control ProverInput.bytes ProverInput.output fun p => time.eval p.bytes.length

end ProtogaLattice.Exec.IVC.LaneCost
