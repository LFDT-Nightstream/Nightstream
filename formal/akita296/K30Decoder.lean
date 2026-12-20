import W24ErrorRates
import NightstreamFPrime.Spec.Compression.Akita.Key30Opening

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.K30Decoder

open Extract
open ProtogaLattice.Akita.Fresh24.Moments

variable {E : Type}

theorem decoded64 (s : Replay.CodeSlot E) : (Replay.CodeSlot.kept64 s).isSome :=
  have := (Nat.card_pos_iff.mp ((Nat.two_pow_pos 126).trans_le filtered64)).1
  Replay.Fill.decode_isSome _

theorem decoded128 (s : Replay.CodeSlot E) : (Replay.CodeSlot.kept128 s).isSome :=
  have := (Nat.card_pos_iff.mp ((Nat.two_pow_pos 125).trans_le filtered128)).1
  Replay.Fill.decode_isSome _

variable [Fintype E] [Nonempty E]

theorem bound64 : slotChance (Replay.CodeSlot.kept64 (E := E)) ≤ 4 / (fieldModulus : ℝ) ^ 2 :=
  Replay.slotChance_kept64.trans <| le_trans
    (one_div_le_one_div_of_le (by positivity : (0 : ℝ) < 2 ^ 126) (by exact_mod_cast filtered64))
    (by norm_num [fieldModulus])

theorem bound128 : slotChance (Replay.CodeSlot.kept128 (E := E)) ≤ 8 / (fieldModulus : ℝ) ^ 2 :=
  Replay.slotChance_kept128.trans <| le_trans
    (one_div_le_one_div_of_le (by positivity : (0 : ℝ) < 2 ^ 125) (by exact_mod_cast filtered128))
    (by norm_num [fieldModulus])

theorem relax {a : ℝ} (h : a ≤ 1 / (fieldModulus : ℝ) ^ 2) :
    a ≤ 4 / (fieldModulus : ℝ) ^ 2 :=
  h.trans (by norm_num [fieldModulus])

theorem relax64 {a : ℝ} (h : a ≤ 4 / (fieldModulus : ℝ) ^ 2) :
    a ≤ 8 / (fieldModulus : ℝ) ^ 2 :=
  h.trans (by norm_num [fieldModulus])

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.decoded64
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.decoded128
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.bound64
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.bound128
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.relax
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Decoder.relax64

end NightstreamFPrime.Spec.Compression.Akita.K30Decoder
