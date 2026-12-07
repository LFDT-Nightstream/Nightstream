import NibbleCalc
import WordBounds
open NightstreamFPrime.Spec.Compression.Akita.Replay PackedView
namespace Nibble32
open LaneMath
set_option maxHeartbeats 3000000
set_option maxRecDepth 16000
set_option exponentiation.threshold 16000

theorem window_eq (x sub : Nat) : window x sub = x / Kron.base^(sub*128) % Kron.base^128 := by
  unfold window Kron.base
  rw [Nat.shiftRight_eq_div_pow, ← pow_mul, ← pow_mul]
  rw [show 96*(sub*128) = 12288*sub by omega]

theorem windowDigit (x sub i : Nat) (hi : i<128) :
    Kron.digit (window x sub) i = Kron.digit x (sub*128+i) := by
  have eq : Kron.base^128 = Kron.base^i * Kron.base^(128-i) := by
    rw [←pow_add];congr 1;omega
  rw [window_eq,Kron.digit,eq,Nat.mod_mul_right_div_self,Nat.mod_mod_of_dvd _ (dvd_pow_self _ (by omega : 128-i ≠ 0)),
    Nat.div_div_eq_div_mul,←pow_add]
  rfl

theorem windowBound {x : Nat} (h : Bounded 512 (2^64) x) (sub : Nat) (hs : sub < 4) :
    Bounded 128 (2^64) (window x sub) := by
  constructor
  · rw [window_eq]; exact Nat.mod_lt _ (Nat.pow_pos (by decide))
  · intro i hi
    rw [windowDigit _ _ _ hi]
    exact h.small _ (by omega)

end Nibble32
