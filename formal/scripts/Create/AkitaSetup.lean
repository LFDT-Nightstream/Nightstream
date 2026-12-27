import scripts.Create.AkitaPacking
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec IVC.Lane AkitaStageThree CompressedArgument Prover

private def slotPayload (cm : Committed) : AkitaStageThree.Payload :=
  fun i => Fin.ofNat Params.v1Modulus cm.last.image[i.val]!.toNat

-- AkitaSetupPrefixTable.table_page includes the seed-derived tail of v30.
private def slotValues (start count : Nat) : Array UInt64 := Id.run do
  if start < setupTable.size then return setupTable.extract start (start+count)
  let mut values := Array.emptyWithCapacity count
  for page in [start/4096:(start+count)/4096] do values := values ++ setupPage page
  return values

private def prefixPayload (slot : Slot) : IO AkitaStageThree.Payload := do
  if slot == .v29 then return slotPayload commitSetup
  let p := slot.profile
  let s : Shape := ⟨p.inner.dimension,p.inner.width,p.inner.rank,p.geometry.blocks,
    p.outer.dimension,p.outer.rank,p.geometry.slices,4⟩
  let size := s.d*s.cols/p.innerDigits
  unless p.innerBasisLog == 8 && size*s.blocks == 2^slot.rounds && size%4096 == 0 do
    throw (IO.userError "invalid byte-digit setup slot")
  let matrix := packedMatrix s.d (s.cols*s.rank)
  let jobs := arrayOf s.blocks fun b => Task.spawn fun _ =>
    let values := slotValues (size*b) size
    let digits := digitRows s.d p.innerBasisLog p.innerDigits values
    arrayOf s.rank fun r => matrixRow s.d s.cols matrix digits 0 digits.size r
  let inner := jobs.flatMap (·.get)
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
