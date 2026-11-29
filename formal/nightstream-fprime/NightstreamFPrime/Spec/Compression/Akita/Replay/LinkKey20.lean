import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTrace

/-! -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

theorem cast_ne_zero {n : ℕ} (positive : 0 < n) (small : n < fieldModulus) : ((n : ℕ) : Zq) ≠ 0 :=
  fun zero => absurd (Nat.le_of_dvd positive ((ZMod.natCast_eq_zero_iff _ _).mp zero))
    (not_le.mpr small)

end NightstreamFPrime.Spec.Compression.Akita.Replay
