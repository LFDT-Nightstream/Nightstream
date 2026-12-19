import ProtogaLattice.Proofs.Compression.Transfer.Direct.Readback
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Registry
import ProtogaLattice.Proofs.Compression.Transfer.BatchHistory
import ProtogaLattice.Proofs.Compression.Transfer.Cutoff

/-! # Decoding the witness and inverse tables from the reconstruction program -/

namespace ProtogaLattice.Exec.IVC.Lane.TableRead

open Circuit CompressedArgument CompressedVerifiedFile CompressedOneStepLoss Compression.Game
  ReplayWork BatchHistory Protocols.IVC
open scoped Classical
attribute [local instance] fact_nonSquare_v1

/-- Alternating witness and inverse entries, each a little-endian 64-bit word reduced
in the base field. Missing high bits and trailing words decode as zero. -/
def entry (xs : List Bool) (i : ℕ) : Base :=
  (((xs.drop (64*i)).take 64).foldr (fun b n => (if b then 1 else 0) + 2*n) 0 : ℕ)

variable (A : Solver) (X : Readback A)

def witness (t : X.Tape) : Table := fun i => entry (X.output t) (2*i)
def inverse (t : X.Tape) : Table := fun i => entry (X.output t) (2*i+1)

end ProtogaLattice.Exec.IVC.Lane.TableRead
