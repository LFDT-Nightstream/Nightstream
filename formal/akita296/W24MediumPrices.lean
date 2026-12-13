import W24CreatePrices
import W24MediumLoss

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

open Factored.Small.Ideal (extended)
open Starstream (Program)
open Wire.Primitive (reporter_prices kernel_prices)
open Starstream.AtSetup (kernelSuccess)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {l : Ledger} {Seed : Type} (r : Registration l) (program : Program (Entry l) Seed)
  (s : W24.SetupVector) (stream stream' : W24.Lazy.StreamFees)

variable [Fintype Seed]

theorem kernelSuccess_prices (fees fees' : W24.SolverFees) (i : W24.Index) :
    kernelSuccess r.protocol.registry program (extended stream) fees s i =
      kernelSuccess r.protocol.registry program (extended stream') fees' s i :=
  kernel_prices r.protocol.registry program s stream stream' fees fees' i

variable (post post' : Fees)

theorem pairSuccess_prices (measured : r.Measured) :
    pairSuccess r post program (extended stream) s =
      pairSuccess r post' program (extended stream') s := by
  unfold pairSuccess
  rw [stopped_pair _ _ _ _ _ measured, stopped_pair _ _ _ _ _ measured]
  have equal : recover r program (extended stream) s = recover r program (extended stream') s :=
    reporter_prices r.protocol.registry program s stream stream'
  unfold collision
  rw [equal]

theorem segmentSuccess_prices :
    segmentSuccess r post program (extended stream) s =
      segmentSuccess r post' program (extended stream') s := by
  unfold segmentSuccess
  rw [stopped_segments, stopped_segments]
  have equal : recover r program (extended stream) s = recover r program (extended stream') s :=
    reporter_prices r.protocol.registry program s stream stream'
  unfold segments
  rw [equal]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.kernelSuccess_prices
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.pairSuccess_prices
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.segmentSuccess_prices
