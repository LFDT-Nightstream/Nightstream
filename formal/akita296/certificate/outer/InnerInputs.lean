import KeyCanon
open NightstreamFPrime.Spec.Compression.Akita.Replay
namespace OuterReceipt
private def allInputs := (List.range 64).all fun i => Inner32.keyOk (InnerData.rows.getD i 0)
set_option maxRecDepth 12000
set_option exponentiation.threshold 2048
private theorem inputsOk : allInputs = true := rfl
theorem imageOk (b r : Nat) (hb : b < 32) (hr : r < 2) : Inner32.keyOk (InnerData.packed b r) = true :=
  List.all_eq_true.mp (show (List.range 64).all _ = true from inputsOk) (2*b+r)
    (List.mem_range.mpr (by omega))
end OuterReceipt
