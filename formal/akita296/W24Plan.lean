import NightstreamFPrime.Spec.Compression.Akita.Replay.Layout

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita.Replay (Run)

private def natural (s : String) : Except String Nat :=
  match s.toNat? with
  | some n => .ok n
  | none => .error ("invalid integer: " ++ s)

def parsePlan (text : String) : Except String (Array Run) :=
  (text.splitOn "\n").filter (· != "") |>.toArray.mapM fun line => do
    match line.splitOn "\t" with
    | [site, loss, bits, nonceBits, count, setBits] =>
      return ⟨site, ← natural loss, ← natural bits, ← natural nonceBits, ← natural count, ← natural setBits⟩
    | _ => throw ("invalid plan line: " ++ line)

end ProtogaLattice.Akita.Fresh24
