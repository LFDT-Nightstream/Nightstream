import LaneMath
open NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace LaneMath

theorem linearB {d x y n m a b : Nat} (hx : Bounded d n x) (hy : Bounded d m y)
    (safe : a*(n-1)+b*(m-1)<Kron.base) :
    Bounded d (a*(n-1)+b*(m-1)+1) (a*x+b*y) := by
  have xx : Kron.pack (Kron.digit x) d = x := (packDigits x d).trans (Nat.mod_eq_of_lt hx.fits)
  have yy : Kron.pack (Kron.digit y) d = y := (packDigits y d).trans (Nat.mod_eq_of_lt hy.fits)
  have digitlt {x n : Nat} (h : Bounded d n x) (j : Nat) : Kron.digit x j ≤ n-1 := by
    by_cases hj : j < d
    · have := h.small j hj; omega
    · unfold Kron.digit
      rw [Nat.div_eq_of_lt (lt_of_lt_of_le h.fits (Nat.pow_le_pow_right (by decide) (by omega)))]
      simp
  have bound (j : Nat) : a*Kron.digit x j+b*Kron.digit y j ≤ a*(n-1)+b*(m-1) :=
    Nat.add_le_add (Nat.mul_le_mul_left _ (digitlt hx j)) (Nat.mul_le_mul_left _ (digitlt hy j))
  constructor
  · calc a*x+b*y = a*Kron.pack (Kron.digit x) d+b*Kron.pack (Kron.digit y) d := by rw [xx, yy]
         _ = Kron.pack (fun j => a*Kron.digit x j+b*Kron.digit y j) d := by
              simp only [Kron.pack_eq,Nat.add_mul,Finset.sum_add_distrib,Finset.mul_sum,Nat.mul_assoc]
         _ < _ := packLt (fun j => lt_of_le_of_lt (bound j) safe)
  · intro i hi;rw [linear hx hy a b safe hi];exact Nat.lt_succ_of_le (bound i)

theorem planeB {d x k r : Nat} (hc : r+k ≤ 96) (hk : k ≤ 95) : Bounded d (2^k) (plane x d r k) := by
  constructor
  · refine lt_of_le_of_lt Nat.and_le_right ?_
    rw [mask_eq]
    apply packLt
    have h : 2^k ≤ 2^95 := Nat.pow_le_pow_right (by decide) hk
    have := Nat.two_pow_pos k
    intro; unfold Kron.base; omega
  · intro i hi;rw [plane_digit hi hc];exact Nat.mod_lt _ (Nat.two_pow_pos k)

theorem diff {d x y n m : Nat} (hx : Bounded d n x) (hy : Bounded d m y)
    (le : ∀ j < d, Kron.digit y j ≤ Kron.digit x j) (j : Nat) (hj : j < d) :
    Kron.digit (x-y) j = Kron.digit x j - Kron.digit y j := by
  let f := fun i => Kron.digit x i - Kron.digit y i
  have small : ∀ i, f i < Kron.base := fun i => lt_of_le_of_lt (Nat.sub_le ..) (Nat.mod_lt _ (by decide))
  have sumEq : Kron.pack f d + y = x := by
    have xx := (packDigits x d).trans (Nat.mod_eq_of_lt hx.fits)
    have yy := (packDigits y d).trans (Nat.mod_eq_of_lt hy.fits)
    calc Kron.pack f d+y = Kron.pack f d + Kron.pack (Kron.digit y) d := by rw [yy]
         _ = Kron.pack (Kron.digit x) d := by
          simp only [Kron.pack_eq,← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i hi => by rw [← Nat.add_mul];congr 1;exact Nat.sub_add_cancel (le i (Finset.mem_range.mp hi))
         _ = x := xx
  have eq : x-y = Kron.pack f d := by omega
  rw [eq, Kron.digit_pack f d small, ite_eq_left hj]

end LaneMath
