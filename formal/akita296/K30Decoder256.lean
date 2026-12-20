import K30Decoder

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30Decoder

abbrev open256 : Replay.FoldGroup := ⟨0, 256, 256, 23, 0, false⟩

theorem open256_bits : open256.candidateBits = 131 :=
  Key20.candidateBits_open (m := 108) rfl (by decide) (by decide)

theorem open256_fits : open256.candidateBits ≤ 131 := open256_bits.le

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.open256_bits
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.open256_fits

end NightstreamFPrime.Spec.Compression.Akita.K30Decoder
