import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTrace

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The receivers with evaluation trace of `key20.aks` with the rounds `ν = μ − 1` of the tensor
reduction of the level before them: `4·(d/4) = d`, `2·(d/4) = 2^{log_2(d/2)}`, `M` is a power of
two, `ν` has the coordinates of `ρ_pack` and `ρ_pos`, and `B ≤ 2^{|ρ_blk|}` (Akita Section 4.5,
(40) to (42)). -/
theorem key20_segments :
    ∀ x ∈ [(Key20.level₂.shape, Key20.level₁.tail), (Key20.level₃.shape, Key20.level₂.tail),
        (Key20.level₄.shape, Key20.level₃.tail), (Key20.level₅.shape, Key20.level₄.tail),
        (Key20.terminal, Key20.level₅.tail)],
      4 * (x.1.innerDegree / 4) = x.1.innerDegree ∧
      2 * (x.1.innerDegree / 4) = 2 ^ Nat.log 2 (x.1.innerDegree / 2) ∧
      x.1.blockLength = 2 ^ Nat.log 2 x.1.blockLength ∧
      Nat.log 2 (x.1.innerDegree / 2) + Nat.log 2 x.1.blockLength ≤ x.2 ∧
      x.1.blocks ≤ 2 ^ (x.2 - (Nat.log 2 (x.1.innerDegree / 2) + Nat.log 2 x.1.blockLength)) := by
  decide

theorem cast_ne_zero {n : ℕ} (positive : 0 < n) (small : n < fieldModulus) : ((n : ℕ) : Zq) ≠ 0 :=
  fun zero => absurd (Nat.le_of_dvd positive ((ZMod.natCast_eq_zero_iff _ _).mp zero))
    (not_le.mpr small)

end NightstreamFPrime.Spec.Compression.Akita.Replay
