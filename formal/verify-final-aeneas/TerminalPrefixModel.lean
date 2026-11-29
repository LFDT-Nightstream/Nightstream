import NightstreamFPrime.Spec.Compression.Algebra.Point

namespace Nightstream.TerminalPrefix

open Finset NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Algebra

variable {K : Type} [Field K]

private def value (p a : List K) (n : ℕ) := eqAt p n * eqAt a n

def below (p a : List K) (n : ℕ) : K :=
  ∑ j ∈ range (min n (2 ^ p.length)), value p a j

def equal (p a : List K) (n : ℕ) : K :=
  if n < 2 ^ p.length then value p a n else 0

theorem base (a : List K) (n : ℕ) :
    below [] a n = (if n = 0 then 0 else eqAt a 0) ∧
    equal [] a n = (if n = 0 then eqAt a 0 else 0) := by
  cases n <;> simp [below, equal, value, eqAt]

theorem step (p a : K) (ps as' : List K) (n : ℕ) :
    let z := (1 - p) * (1 - a)
    let o := p * a
    below (p :: ps) (a :: as') n =
      (z + o) * below ps as' (n / 2) + (if n % 2 = 1 then z * equal ps as' (n / 2) else 0) ∧
    equal (p :: ps) (a :: as') n = (if n % 2 = 1 then o else z) * equal ps as' (n / 2) := by
  dsimp only
  let B := 2 ^ ps.length
  have even (j : ℕ) : value (p :: ps) (a :: as') (2 * j) =
      ((1 - p) * (1 - a)) * value ps as' j := by
    simp [value, eqAt, show 2 * j % 2 = 0 by omega, show 2 * j / 2 = j by omega]
    ring
  have odd (j : ℕ) : value (p :: ps) (a :: as') (2 * j + 1) =
      (p * a) * value ps as' j := by
    simp [value, eqAt, show (2 * j + 1) % 2 = 1 by omega, show (2 * j + 1) / 2 = j by omega]
    ring
  have pairs (m : ℕ) : (∑ j ∈ range (2 * m), value (p :: ps) (a :: as') j) =
      ((1 - p) * (1 - a) + p * a) * ∑ j ∈ range m, value ps as' j := by
    rw [sum_range_double, mul_sum]
    apply sum_congr rfl
    intro j _
    rw [even, odd, add_mul]
  unfold below equal
  simp only [List.length_cons, pow_succ]
  change (_ = _ ∧ (if n < B * 2 then _ else _) = _ * (if n / 2 < B then _ else _))
  by_cases small : n / 2 < B
  · have sm : n < B * 2 := by omega
    rw [min_eq_left sm.le, min_eq_left small.le, ite_eq_left sm, ite_eq_left small]
    rcases Nat.mod_two_eq_zero_or_one n with h | h
    · have hn : n = 2 * (n / 2) := by omega
      simp only [h, Nat.zero_ne_one, ite_false, add_zero]
      exact ⟨(congrArg (fun m => ∑ j ∈ range m, value (p :: ps) (a :: as') j) hn).trans
        (pairs _), (congrArg (value (p :: ps) (a :: as')) hn).trans (even _)⟩
    · have hn : n = 2 * (n / 2) + 1 := by omega
      simp only [h, ite_true]
      constructor
      · conv_lhs => rw [hn, sum_range_succ, pairs, even]
      · exact (congrArg (value (p :: ps) (a :: as')) hn).trans (odd _)
  · have large : B * 2 ≤ n := by omega
    rw [min_eq_right large, min_eq_right (by omega), ite_eq_right (Nat.not_lt.mpr large), ite_eq_right small]
    rw [Nat.mul_comm B 2, pairs]
    simp [B]

theorem below_spec (p a : List K) (n : ℕ) (h : p.length ≤ a.length) :
    below p a n = prefixEquality p n a :=
  (prefixEquality_spec p a n h).symm

end Nightstream.TerminalPrefix
