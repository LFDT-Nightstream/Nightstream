import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarSubstitution
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitFile
import ProtogaLattice.Proofs.Folding.Pair

/-! # Simultaneous split fresh and pair-fold scalar substitution -/

namespace ProtogaLattice.Exec.IVC

open Lane Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

namespace Lane.DirectFile.Scalar

def pair (n : ℕ) : Kernel n := fun T =>
  ((TExpr.Line.standard TableRounds.product).withPair.replace (TableRounds.columns n T)).run

theorem pair_correct (n : ℕ) : Correct (pair n) := by
  intro T i past
  exact ((TExpr.Line.standard TableRounds.product).withPair.prover_eq
    (TableRounds.columns n T) i past).trans (table_correct n T i past)

end Lane.DirectFile.Scalar

open DirectFile

theorem DirectFresh.Joint.Registered.pair_file {budget : ℕ} (r : DirectFresh.Joint.Registered budget)
    (W : ℕ → ZMod Params.v1Modulus) {bytes : ℕ} {valid : Bytes → Bool}
    (file : File r.k (r.fileProfile bytes) valid) (fits : r.profile.wVars < Params.v1Modulus) :
    r.fileWith W file fits (r.splitSend (fun i => r.columns i W)) (Scalar.pair r.profile.wVars) =
      r.withScalar W file fits :=
  (r.fileWith_eq_fileBy W file fits _ _ (Scalar.pair_correct _)).trans (r.split_file W file fits)

end ProtogaLattice.Exec.IVC
