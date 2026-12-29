import Blocks000
import Common
open Sweep ProtogaLattice.Compression.Akita.AjtaiSetupV1 ProtogaLattice.Compression.Akita.Replay
set_option maxRecDepth 8192
set_option maxHeartbeats 2500000
set_option exponentiation.threshold 20000

def repBits (p : Fin 256) (x : Wide) (y : UInt64) : Bool :=
  (List.range 64).all fun i => x.getLsbD (256*i+p) == y.toBitVec.getLsbD i

theorem repOfBits {p : Fin 256} {x : Wide} {y : UInt64}
    (h : repBits p x y = true) : Rep p x y := by
  intro i hi
  exact beq_iff_eq.mp (List.all_eq_true.mp h i (List.mem_range.mpr hi))
