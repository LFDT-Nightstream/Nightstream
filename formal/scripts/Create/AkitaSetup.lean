import scripts.Create.AkitaPacking
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec IVC.Lane AkitaStageThree CompressedArgument Prover

open private signedBits signedShift maxSignedBytes from scripts.Create.AkitaMatrix
open private packFastAt packedMatrixWith onesAt reduceAt from scripts.Create.AkitaCommit

private def slotPayload (cm : Committed) : AkitaStageThree.Payload :=
  fun i => Fin.ofNat Params.v1Modulus cm.last.image[i.val]!.toNat

-- AkitaSetupPrefixTable.table_page includes the seed-derived tail of v30.
private def slotValues (start count : Nat) : Array UInt64 := Id.run do
  if start < setupTable.size then return setupTable.extract start (start+count)
  let mut values := Array.emptyWithCapacity count
  for page in [start/4096:(start+count)/4096] do values := values ++ setupPage page
  return values

@[inline] private def biasedBytes (x : UInt64) : Nat :=
  (x + 0x8080808080808080 + if x > 0x7f7f7f7f7f7f7f7f then 59 else 0).toNat

private def slotRows (s : Shape) (size : Nat) : Array Product :=
  let matrix := packedMatrixWith (packFastAt signedBits) s.d (s.cols*s.rank)
  let ones := onesAt signedBits s.d
  let mask := ones * 255
  let negative := arrayOf s.rank fun r => Id.run do
    let mut sum := 0
    for j in [:s.cols] do sum := sum + matrix[r*s.cols+j]!
    return sum * ones * 128
  let jobs := arrayOf s.blocks fun b => Task.spawn fun _ => Id.run do
    let values := slotValues (size*b) size
    let mut totals := Array.replicate s.rank 0
    for j in [:s.cols/8] do
      let digits := packFastAt signedBits (fun k => biasedBytes values[k]!) s.d.log2 (j*s.d)
      for plane in [:8] do
        let column := (digits >>> (8*plane)) &&& mask
        for r in [:s.rank] do
          let a := matrix[r*s.cols+8*j+plane]!
          totals := totals.modify r (· + a * column)
    return arrayOf s.rank fun r => reduceAt signedBits signedShift s.d totals[r]! negative[r]!
  jobs.flatMap (·.get)

private def prefixPayload (slot : Slot) : IO AkitaStageThree.Payload := do
  if slot == .v29 then return slotPayload commitSetup
  let p := slot.profile
  let s : Shape := ⟨p.inner.dimension,p.inner.width,p.inner.rank,p.geometry.blocks,
    p.outer.dimension,p.outer.rank,p.geometry.slices,4⟩
  let size := s.d*s.cols/p.innerDigits
  unless p.innerBasisLog == 8 && p.innerDigits == 8 && s.cols%8 == 0 &&
      s.d*s.cols ≤ maxSignedBytes && s.d == 2^s.d.log2 && size*s.blocks == 2^slot.rounds && size%4096 == 0 do
    throw (IO.userError "invalid byte-digit setup slot")
  let inner := slotRows s size
  return slotPayload (makeCommitted 1 (fun _ => #[]) s inner)

private def keyPart (bytes : List UInt8) : IO Blob := do
  if h : bytes.length < Params.v1Modulus then return ⟨⟨bytes.length,h⟩,⟨bytes,rfl⟩⟩
  throw (IO.userError "oversized setup key part")

def setup (original : Committed) : IO CompressedTranscript.Key := do
  let registry : Registry := ((← prefixPayload .v29, ← prefixPayload .v28),
    (← prefixPayload .v27, ← prefixPayload .v30))
  let key : CompressedTranscript.Key := ⟨← keyPart original.bytes, ← keyPart (registryCodec.encode registry)⟩
  unless key.bytes == CompressedTranscript.key30Bytes do
    throw (IO.userError "derived setup differs from the registered v1 key")
  return key

end CreateHistory.Akita
