import NightstreamFPrime.Spec.Compression.Algebra.Ring

namespace Nightstream.TerminalKey

open Finset NightstreamFPrime.Spec.Compression.Algebra

variable {R : Type} [CommRing R]

theorem firstLane (D : ℕ) (δ : R) (P : ℕ → R) :
    lanes D δ P 0 = ∑ l ∈ range D, P l * δ ^ l := by
  simp [lanes, value, mulX]

theorem nextLane (D : ℕ) (δ : R) (P : ℕ → R) (h : ℕ) (room : h < D) :
    lanes D δ P (h+1) = lanes D δ P h * δ - (1 + δ ^ D) * P (D - 1 - h) := by
  cases D with
  | zero => omega
  | succ d =>
    have shift (i : ℕ) : mulX (d+1) (h+1) P (i+1) = mulX (d+1) h P i := by
      by_cases le : h ≤ i
      · simp [mulX, le]
      · simp [mulX, le, show i+1+(d+1)-(h+1) = i+(d+1)-h by omega]
    have last : mulX (d+1) h P d = P (d - h) := by simp [mulX, show h ≤ d by omega]
    have first : mulX (d+1) (h+1) P 0 = -P (d - h) := by simp [mulX]
    unfold lanes value
    conv_lhs => rw [sum_range_succ']
    conv_rhs => rw [sum_range_succ]
    simp only [first, pow_zero, mul_one, shift, last, Nat.add_sub_cancel,
      pow_succ, ← mul_assoc, ← sum_mul]
    ring

end Nightstream.TerminalKey
