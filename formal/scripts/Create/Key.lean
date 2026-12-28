import scripts.Create.Types
import ProtogaLattice.Proofs.FPrime.V1
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2Fast

namespace CreateHistory

open ProtogaLattice ProtogaLattice.Exec
open Poseidon2.Fast (W16 permute16)

private def seed := (List.range 32).map Nat.toUInt8

private structure DuplexState where
  state : W16
  rate : Array UInt64

private def absorbBlock (s : W16) (x : Array UInt64) : W16 :=
  permute16 Poseidon2.v1
    ⟨Native.addmod s.x0 x[0]!, Native.addmod s.x1 x[1]!, Native.addmod s.x2 x[2]!,
     Native.addmod s.x3 x[3]!, Native.addmod s.x4 x[4]!, Native.addmod s.x5 x[5]!,
     Native.addmod s.x6 x[6]!, Native.addmod s.x7 x[7]!, Native.addmod s.x8 x[8]!,
     Native.addmod s.x9 x[9]!, Native.addmod s.x10 x[10]!, Native.addmod s.x11 x[11]!,
     s.x12, s.x13, s.x14, s.x15⟩

private def absorb (s : DuplexState) (n : Nat) : DuplexState :=
  let words := s.rate.push n.toUInt64
  if words.size == 12 then ⟨absorbBlock s.state words, Array.emptyWithCapacity 12⟩
  else ⟨s.state, words⟩

/-- DR-011's `ppDigest` for a v1 assembly. The span at column zero marks the constant.
The assembled matrices and spans omit the power-of-two padding. For a batch,
pass the largest assignment length to every lane (`LaneAssembly::batch`). -/
def parameterDigest (cells : Matrices) (spans : Array Nat) (batchWidth : Nat := 0) : IO (Array Nat) := do
  let head := Circuit.v1LaneFirstColumn
  unless cells.size == 4 && spans.size ≥ head && spans[0]? == some 0 do
    throw (IO.userError "expected a v1 assembly with four matrices")
  let columns := 2 ^ (max 17 (Nat.clog 2 (max spans.size batchWidth)))
  let header := [2^25, columns, 4, 3, 1, 2, 0, 1, Native.P - 1, 1, 2, 1, 7] ++ List.replicate 7 3
  let ccsLen := cells.foldl (fun n m => n + 1 + 3 * m.size) (header.length + 1)
  let tag := Duplex.tag (q := Native.P) ppDomainLabel Params.v1.words
    [Duplex.absorbPattern "pp/setup" 10, Duplex.absorbPattern "pp/ccs" ccsLen,
     Duplex.absorbPattern "pp/layout" (1 + spans.size - head), Duplex.squeezePattern "pp/digest" kindF 4]
  let initial := W16.ofList (List.replicate 12 0 ++ [tag.1.val.toUInt64, tag.2.val.toUInt64, 0, 0])
  let mut sponge := (seedWords seed ++ [17, 2^19] ++ header).foldl absorb ⟨initial, #[]⟩
  for m in cells do
    sponge := absorb sponge m.size
    for c in m do
      sponge := absorb (absorb (absorb sponge c.row) c.col) c.value
  sponge := absorb (absorb sponge 4) head
  for i in [head:spans.size] do
    let width := spans[i]!
    unless width == 1 || width == 41 do throw (IO.userError "invalid v1 span")
    sponge := absorb sponge (if width == 1 then 0 else 1)
  let s := if sponge.rate.isEmpty then sponge.state else
    absorbBlock sponge.state (sponge.rate ++ Array.replicate (12 - sponge.rate.size) 0)
  return #[s.x0.toNat, s.x1.toNat, s.x2.toNat, s.x3.toNat]

end CreateHistory
