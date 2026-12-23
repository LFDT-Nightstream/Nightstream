import ProtogaLattice.Implementation.Transcript.Hash.Keccak

/-!
# SHAKE128 and SHAKE256 output length and prefix consistency

`Keccak.shake` at a positive rate returns exactly the requested number of bytes, and its output at a
shorter length is the prefix of its output at a longer length on the same input.
The absorbed state does not depend on the output length, so both facts are facts about
`Keccak.squeeze`.
Like `Implementation.Transcript.Hash.Keccak`, this module uses only Lean core.
-/

namespace ProtogaLattice.Exec

namespace Keccak

theorem length_rateBytes (rate : Nat) (s : Array UInt64) : (rateBytes rate s).length = rate := by
  rw [rateBytes, List.length_map, List.length_range]

theorem length_squeeze (rate : Nat) :
    ∀ (n : Nat) (s : Array UInt64), (squeeze rate n s).length = rate * n
  | 0, _ => by rw [squeeze, List.length_nil, Nat.mul_zero]
  | n + 1, s => by
    rw [squeeze, List.length_append, length_rateBytes, length_squeeze rate n (keccakF s),
      Nat.mul_add_one, Nat.add_comm]

theorem squeeze_prefix (rate : Nat) {k k' : Nat} (h : k ≤ k') (s : Array UInt64) :
    squeeze rate k s <+: squeeze rate k' s := by
  induction k generalizing k' s with
  | zero => exact ⟨squeeze rate k' s, by simp only [squeeze, List.nil_append]⟩
  | succ k ih =>
    cases k' with
    | zero => omega
    | succ k' =>
      obtain ⟨t, ht⟩ := ih (by omega : k ≤ k') (keccakF s)
      exact ⟨t, by simp only [squeeze, ht, List.append_assoc]⟩

/-- `(n + rate - 1) / rate` blocks of a positive rate hold at least `n` bytes. -/
theorem le_rate_mul_blocks {rate : Nat} (hrate : 0 < rate) (n : Nat) :
    n ≤ rate * ((n + rate - 1) / rate) := by
  have hdiv := Nat.div_add_mod (n + rate - 1) rate
  have hmod := Nat.mod_lt (n + rate - 1) hrate
  omega

theorem length_take_squeeze {rate : Nat} (hrate : 0 < rate) (n : Nat) (s : Array UInt64) :
    ((squeeze rate ((n + rate - 1) / rate) s).take n).length = n := by
  rw [List.length_take, length_squeeze]
  exact Nat.min_eq_left (le_rate_mul_blocks hrate n)

theorem take_take_squeeze {rate : Nat} (hrate : 0 < rate) {m n : Nat} (hmn : m ≤ n)
    (s : Array UInt64) :
    ((squeeze rate ((n + rate - 1) / rate) s).take n).take m =
      (squeeze rate ((m + rate - 1) / rate) s).take m := by
  have hblocks : (m + rate - 1) / rate ≤ (n + rate - 1) / rate :=
    Nat.div_le_div_right (by omega)
  obtain ⟨t, ht⟩ := squeeze_prefix rate hblocks s
  rw [List.take_take, Nat.min_eq_left hmn, ← ht]
  exact List.take_append_of_le_length
    (by rw [length_squeeze]; exact le_rate_mul_blocks hrate m)

/-- SHAKE at a positive rate returns exactly `outLen` bytes. -/
theorem length_shake {rate : Nat} (hrate : 0 < rate) (input : List UInt8) (outLen : Nat) :
    (shake rate input outLen).length = outLen :=
  length_take_squeeze hrate outLen _

/-- SHAKE at a positive rate is an extendable-output function: the first `m` bytes of its `n`-byte
output are its `m`-byte output. -/
theorem take_shake {rate : Nat} (hrate : 0 < rate) (input : List UInt8) {m n : Nat}
    (hmn : m ≤ n) : (shake rate input n).take m = shake rate input m :=
  take_take_squeeze hrate hmn _

end Keccak

theorem length_shake128 (msg : List UInt8) (n : Nat) : (shake128 msg n).length = n :=
  Keccak.length_shake (rate := Keccak.shake128Rate) (by decide) msg n

theorem length_shake256 (msg : List UInt8) (n : Nat) : (shake256 msg n).length = n :=
  Keccak.length_shake (rate := Keccak.shake256Rate) (by decide) msg n

theorem take_shake128 (msg : List UInt8) {m n : Nat} (hmn : m ≤ n) :
    (shake128 msg n).take m = shake128 msg m :=
  Keccak.take_shake (rate := Keccak.shake128Rate) (by decide) msg hmn

theorem take_shake256 (msg : List UInt8) {m n : Nat} (hmn : m ≤ n) :
    (shake256 msg n).take m = shake256 msg m :=
  Keccak.take_shake (rate := Keccak.shake256Rate) (by decide) msg hmn

end ProtogaLattice.Exec
