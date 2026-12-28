import NightstreamFPrime.Spec.Compression.Akita.Replay.StageReadings

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

/-- The bytes that `fieldDigest` hashes: the tag `akita-pcs/field-digest/v8` in 32 bytes, then
the 8 bytes of each word. -/
def digestInput (values : Array Fq) : ByteArray :=
  values.foldl (fun out a => out ++ Setup.littleEndian 8 a.word.toNat)
    ("akita-pcs/field-digest/v8".toUTF8 ++ ByteArray.mk (Array.replicate 7 0))

theorem fieldDigest_input (digest : ByteArray → ByteArray) (values : Array Fq) :
    fieldDigest digest values = digest (digestInput values) := rfl

end NightstreamFPrime.Spec.Compression.Akita.Replay
