import PermutationReplay

namespace Nightstream.ReadCoin

open Aeneas.Std nightstream.neo_math.field

theorem add_zero_on_canonical_lane (x : U64) (canonical : x.val < 18446744073709551557) :
    Fq.Insts.CoreOpsArithAddFqFq.add x 0#u64 = .ok x :=
  Nightstream.PoseidonReplay.add_zero_on_canonical_lane x canonical

end Nightstream.ReadCoin
