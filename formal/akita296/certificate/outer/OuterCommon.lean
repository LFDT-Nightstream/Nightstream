import FinalLemmas
import InnerData
import MatrixWords
import Bias
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec
open FinalRows
namespace OuterReceipt
def raw (c j : Nat) :=
  Kron.digit (InnerData.packed (c/128) (c/64%2)) ((c/16%4)*128+j)
def limit : Int := 8608480567731124087
def center (w : Nat) : Int :=
  let n : Nat := (w % 2^64) % 18446744073709551557
  if (n:Int) ≤ limit then n else (n:Int) - 18446744073709551557
theorem center_eq (w : Nat) : lift 16 16 (Fq.mk w.toUInt64).toZq = center w := by
  rw [lift, Fq.toZq, ZMod.val_natCast]
  have ht : min ((((16 / 2 : ℕ) : ℤ) - 1) * ∑ u ∈ Finset.range 16, ((16 : ℕ) : ℤ)^u)
    (fieldModulus / 2 : ℕ) = limit := by decide +kernel
  rw [ht]
  rfl
def nibble (z : Int) (u : Nat) : Int := (z+9838263505978427528) / 16^u % 16 - 8
theorem nibble_eq (z : Int) (u : Fin 16) : balancedDigit 16 z u = nibble z u := by
  rw [PackedView.biasedDigit _ (by decide)]
  fin_cases u <;> norm_num [PackedView.bias, nibble] <;> omega
def fastDigit (c j : Nat) : Int := nibble (center (raw c j)) (c%16)
def f (neg : Bool) := term 128 (access MatrixWords.source) fun c j =>
  let digit := fastDigit c j
  (if neg then -digit else digit).toNat
end OuterReceipt
