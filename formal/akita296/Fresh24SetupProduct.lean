import NightstreamFPrime.Spec.Compression.Akita.Replay.TerminalSpec
import NightstreamFPrime.Spec.Compression.Akita.Replay.WeightTraceSpec

/-! Kronecker packing for signed matrix rows, using SuperNeo #296
`Replay.Kron.packFast_eq` and `Replay.Poly.toRq_dotSmall` (Apache-2.0). -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.SeedCommit
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open scoped BigOperators

def packedProduct (d w : ℕ) (a : ℕ → Array Fq) (z : ℕ → ℕ → ℕ) : ℕ :=
  Kron.sumNat (fun c =>
    let ac := a c
    Kron.packFast (fun i => (Poly.get ac i).word.toNat) d 0 * Kron.packFast (z c) d 0) w

theorem packedProduct_eq (d w : ℕ) (a : ℕ → Array Fq) (z : ℕ → ℕ → ℕ) :
    packedProduct d w a z = Kron.kron d w a z := by
  unfold packedProduct Kron.kron
  congr 1
  funext c
  dsimp only
  rw [Kron.sumNat_eq, Kron.packFast_eq, mul_zero, add_zero, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  rw [Nat.shiftLeft_eq, show Kron.base ^ i = 2 ^ (96 * i) by rw [Kron.base, ← pow_mul]]
  ring

def smallProduct (d w : ℕ) (a : ℕ → Array Fq) (z : ℕ → ℕ → ℤ) : Array Fq :=
  let positive := packedProduct d w a (fun c j => (z c j).toNat)
  let negative := packedProduct d w a (fun c j => (-z c j).toNat)
  Poly.ofFn d fun k => Fq.ofInt ((Kron.digit positive k : ℤ) - Kron.digit negative k -
    Kron.digit positive (k + d) + Kron.digit negative (k + d))

def row (d pieces width : ℕ) (a : ℕ → Array Fq) (z : ℕ → ℕ → ℤ) : Array Fq :=
  Poly.sum d (fun group => smallProduct d width (fun c => a (group * width + c))
    (fun c => z (group * width + c))) pieces

theorem row_eq {d pieces width : ℕ} [NeZero d] (bound : width * d ≤ 2 ^ 16)
    (a : ℕ → Array Fq) (z : ℕ → ℕ → ℤ) (small : ∀ c j, (z c j).natAbs ≤ 2 ^ 15) :
    Poly.toRq d (row d pieces width a z) = ∑ c ∈ Finset.range (pieces * width),
      Poly.toRq d (a c) * Poly.toRq d (Poly.ofFn d fun j => Fq.ofInt (z c j)) := by
  rw [row, Poly.toRq_sum, ← sum_range_mul _ width pieces]
  apply Finset.sum_congr rfl
  intro group _
  simp only [smallProduct, packedProduct_eq]
  exact Poly.toRq_dotSmall bound _ _ (fun c j => small _ j)

end ProtogaLattice.Akita.Fresh24.SeedCommit
