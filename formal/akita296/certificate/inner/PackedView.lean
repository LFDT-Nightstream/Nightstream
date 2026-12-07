import Fresh24SetupProduct
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Akita.Fresh24.SeedCommit

namespace PackedView

theorem digit_succ (n i : Nat) : Kron.digit n (i+1) = Kron.digit (n / Kron.base) i := by
  simp [Kron.digit, pow_succ', Nat.div_div_eq_div_mul]

theorem packDigits : ∀ (n k : Nat), Kron.pack (fun i => Kron.digit n i) k = n % Kron.base ^ k
  | _, 0 => by simp [Kron.pack, Nat.mod_one]
  | n, k+1 => by
    rw [Kron.pack, show (fun i => Kron.digit n (i + 1)) = (fun i => Kron.digit (n / Kron.base) i) by funext i; exact digit_succ n i,
      packDigits, pow_succ']
    simp only [Kron.digit, pow_zero, Nat.div_one]
    exact Nat.mod_mul.symm

theorem fastDigits (n k : Nat) :
    Kron.packFast (Kron.digit n) k 0 = n % Kron.base ^ k := by
  simpa only [Kron.packFast_eq, mul_zero, add_zero, Kron.pack_eq] using packDigits n k

theorem fastEq (f : Nat → Nat) (n k : Nat) (size : n < Kron.base ^ k)
    (eqn : ∀ i < k, f i = Kron.digit n i) : Kron.packFast f k 0 = n := by
  rw [← Nat.mod_eq_of_lt size, ← fastDigits,
      Kron.packFast_eq, Kron.packFast_eq]
  congr 1
  exact Finset.sum_congr rfl fun i hi => congrArg (· * _) (eqn i (Finset.mem_range.mp hi))

theorem dot (a : Nat → Array Fq) (z : Nat → Nat → Nat) (ak zk : Nat → Nat) (d w : Nat)
    (h1 : ∀ c < w, Kron.packFast (fun i => (Poly.get (a c) i).word.toNat) d 0 = ak c)
    (h2 : ∀ c < w, Kron.packFast (z c) d 0 = zk c) :
    packedProduct d w a z = Kron.sumNat (fun i => ak i * zk i) w := by
  rw [packedProduct, Kron.sumNat_eq, Kron.sumNat_eq]
  apply Finset.sum_congr rfl
  intro c hc
  exact congrArg₂ (· * ·) (h1 _ (Finset.mem_range.mp hc)) (h2 _ (Finset.mem_range.mp hc))


def mask (d bits : Nat) := Kron.pack (fun _ => 2 ^ bits - 1) d

theorem digit_and (x y i : Nat) : Kron.digit (x &&& y) i = (Kron.digit x i &&& Kron.digit y i) := by
  simp only [Kron.digit, Kron.base, ← pow_mul, ← Nat.shiftRight_eq_div_pow, Nat.shiftRight_and_distrib,
    Nat.and_mod_two_pow]

theorem smallDigit {bits d x : Nat} (h : x &&& mask d bits = x) (lim : 2 ^ bits - 1 < Kron.base)
    (i : Nat) : Kron.digit x i < 2 ^ bits := by
  have hm := congrArg (Kron.digit · i) h
  rw [digit_and] at hm
  have le := Nat.and_le_right (n := Kron.digit x i) (m := Kron.digit (mask d bits) i)
  rw [hm, mask, Kron.digit_pack _ _ (fun _ => lim)] at le
  have := Nat.two_pow_pos bits
  split at le <;> omega

def coeffs (d x : Nat) : Array Fq := Poly.ofFn d fun i => ⟨(Kron.digit x i).toUInt64⟩

end PackedView
