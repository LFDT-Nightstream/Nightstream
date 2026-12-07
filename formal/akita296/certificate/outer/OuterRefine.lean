import NibbleSelect
import Window
import InnerInputs
import OuterBridge
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit
open PackedView LaneMath FinalRows OuterReceipt
namespace Nibble32
set_option maxRecDepth 7000
set_option maxHeartbeats 2000000
attribute [local irreducible] az MatrixWords.source InnerData.packed
theorem key_scalar (c i : Nat) (hc : c < 4096) (hi : i < 128) :
    (access MatrixWords.source (c*128+i)).word.toNat = Kron.digit (kcol c) i := by
  have h := (Inner32.keyBound (Inner32.allKeys (c/4) (by omega))).1
  have et : c*128+i = c/4*512 + (c%4*128+i) := by omega
  have small : c%4*128+i < 512 := by omega
  rw [kcol,windowDigit _ _ _ hi, access, show (c*128+i)/512 = c/4 by omega, show (c*128+i)%512 = c%4*128+i by omega]
  exact Nat.mod_eq_of_lt (h.small _ small)
theorem digit_scalar (c i : Nat) (hc : c < 4096) (hi : i < 128) (neg : Bool) :
    Kron.digit (az (icol c) (c%16) neg) i =
      (if neg then -fastDigit c i else fastDigit c i).toNat := by
  obtain ⟨h,canon⟩ := Inner32.keyBound (imageOk (c/128) (c/64%2) (by omega) (by omega))
  have sub : c/16%4 < 4 := Nat.mod_lt _ (by decide)
  have in_ : c/16%4*128+i < 512 := by omega
  have bw := windowBound h _ sub
  have check : Kron.digit (icol c) i < 18446744073709551557 := by
    rw [icol, windowDigit _ _ _ hi]; exact canon _ in_
  have hz := az_scalar (x := icol c) bw hi check (⟨c%16,by omega⟩ : Fin 16) neg
  rw [OuterReceipt.center_eq, OuterReceipt.nibble_eq] at hz
  simpa only [Fin.val_mk, fastDigit,raw,icol,windowDigit _ _ _ hi] using hz

theorem term_eq (c : Nat) (hc : c < 4096) (neg : Bool) :
    f neg c = value c neg := by
  unfold f term value
  apply congrArg₂ Nat.mul
  · refine fastEq _ _ _ (windowBound (Inner32.keyBound (Inner32.allKeys (c/4) (by omega))).1 (c%4) (Nat.mod_lt c (by decide))).fits ?_
    exact fun i hi => key_scalar c i hc hi
  · exact fastEq _ _ _ (az_fits (x:=icol c) (⟨c%16, by omega⟩ : Fin 16) neg) (fun i hi => (digit_scalar c i hc hi neg).symm)

theorem total (start n : Nat) (bound : start+n ≤ 4096) (neg : Bool) :
    portion (f neg) start n = dotTotal start neg n := by
  unfold portion
  induction n with
  | zero => rfl
  | succ n ih =>
    change _ + f neg (start+n) = _ + value (start+n) neg
    rw [ih (by omega),term_eq _ (by omega)]
end Nibble32
