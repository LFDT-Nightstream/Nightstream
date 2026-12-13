import W24ErrorSpectrum
namespace ProtogaLattice.Akita.Fresh24.Filter
open NightstreamFPrime.Spec.Compression.Akita

def count (n : ℕ) (f : ℕ → ℤ) (v : ℕ) : ℕ :=
  ∑ i ∈ Finset.range n, if (f i).natAbs = v then 1 else 0

structure Family (Tag : Type) (n a b bound : ℕ) where
  word : Tag → ℕ → ℤ
  short : ∀ t, Short n (word t)
  ones : ∀ t, count n (word t) 1 = a
  twos : ∀ t, count n (word t) 2 = b
  peak : ∀ t, Peak n (word t) bound
  distinct : ∀ t u, (∀ i < n, word t i = word u i) → t = u

variable {n a b bound : ℕ} {Tag : Type}

def zip (f g : ℕ → ℤ) (i : ℕ) : ℤ := if i % 2 = 0 then f (i / 2) else g (i / 2)

private theorem zip_even (f g : ℕ → ℤ) (i : ℕ) : zip f g (2*i) = f i := by
  simp [zip]

private theorem zip_odd (f g : ℕ → ℤ) (i : ℕ) : zip f g (2*i + 1) = g i := by
  rw [zip, ite_eq_right (by omega), show (2*i+1)/2 = i by omega]

private theorem zip_sum {M : Type} [AddCommMonoid M] (f : ℕ → M) (n : ℕ) :
    ∑ i ∈ Finset.range (2*n), f i =
      (∑ i ∈ Finset.range n, f (2*i)) + ∑ i ∈ Finset.range n, f (2*i+1) := by
  induction n with
  | zero => simp
  | succ k ih =>
    rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih,
      Finset.sum_range_succ, Finset.sum_range_succ]
    ac_rfl

private theorem zip_count (f g : ℕ → ℤ) (n v : ℕ) :
    count (2*n) (zip f g) v = count n f v + count n g v := by
  unfold count
  rw [zip_sum]
  simp only [zip_even, zip_odd]

private theorem zip_peak {f g : ℕ → ℤ} (hf : Peak n f a) (hg : Peak n g b) :
    Peak (2*n) (zip f g) (a+b) := by
  intro m odd
  have half : (root (2*n) ^ m)^2 = root n ^ m := by
    rw [← pow_mul, Nat.mul_comm m 2, pow_mul, root_pow (n := 2*n)]
    have angle : Real.pi * (2 : ℕ) / ↑(2 * n : ℕ) = Real.pi / n := by
      push_cast
      ring
    rw [angle]
    rfl
  have sum : polynomial (2*n) (zip f g) (root (2*n) ^ m) =
      polynomial n f (root n ^ m) + polynomial n g (root n ^ m) * root (2*n) ^ m := by
    unfold polynomial
    rw [zip_sum, Finset.sum_mul]
    simp only [zip_even, zip_odd, pow_add, pow_one, pow_mul, half, mul_assoc]
  rw [sum, Nat.cast_add, add_div]
  apply (norm_add_le _ _).trans
  rw [norm_mul, norm_pow, root_unit, one_pow, mul_one]
  exact add_le_add (hf m odd) (hg m odd)

def Family.interleave {Tag' : Type} {a' b' bound' : ℕ}
    (F : Family Tag n a b bound) (G : Family Tag' n a' b' bound') :
    Family (Tag × Tag') (2*n) (a+a') (b+b') (bound+bound') where
  word t := zip (F.word t.1) (G.word t.2)
  short t i hi := by
    unfold zip
    split
    · exact F.short _ _ (by omega)
    · exact G.short _ _ (by omega)
  ones t := by rw [zip_count, F.ones, G.ones]
  twos t := by rw [zip_count, F.twos, G.twos]
  peak t := zip_peak (F.peak _) (G.peak _)
  distinct t u h := Prod.ext
    (F.distinct _ _ fun i hi => by simpa only [zip_even] using h (2*i) (by omega))
    (G.distinct _ _ fun i hi => by simpa only [zip_odd] using h (2*i+1) (by omega))

private theorem centred_small (v : ℤ) (h : |v| ≤ 2) : (v : Zq).valMinAbs = v := by
  obtain ⟨_, _⟩ := abs_le.mp h
  interval_cases v <;> decide

theorem Family.card [NeZero n] (F : Family Tag n a b bound)
    (small : n ≤ 128) (even : 2 ∣ n) (eps : (TrigTable.code n 48).error = 1)
    {threshold : ℕ} (slack : bound + 1 ≤ 1000 * threshold) :
    Nat.card Tag ≤ Nat.card {c ∈ SparseFamily n a b | TrigTable.codeAccepts n threshold c} := by
  classical
  let encode (t : Tag) : Rq n := ofCoeffs fun i => (F.word t i : Zq)
  have centred (t : Tag) (i : ℕ) (hi : i < n) : (coeff (encode t) i).valMinAbs = F.word t i := by
    rw [show encode t = ofCoeffs _ from rfl, coeff_ofCoeffs _ hi, centred_small _ (F.short t i hi)]
  have counts (t : Tag) (v : ℕ) :
      ((Finset.range n).filter fun i => magnitude (coeff (encode t) i) = v).card =
        count n (F.word t) v := by
    rw [Finset.card_filter]
    exact Finset.sum_congr rfl fun i hi => by rw [magnitude, centred t i (Finset.mem_range.mp hi)]
  have inside (t : Tag) : encode t ∈ SparseFamily n a b := by
    refine ⟨(normInf_le_iff _ _).mpr fun i hi => ?_, (counts t 1).trans (F.ones t),
      (counts t 2).trans (F.twos t)⟩
    rw [magnitude, centred t i hi]
    have := abs_le.mp (F.short t i hi)
    omega
  let : Finite (Rq n) :=
    Finite.of_injective (fun x (i : Fin n) => coeff x i) fun _ _ same =>
      ext_coeff fun i hi => congrFun same ⟨i, hi⟩
  refine Nat.card_le_card_of_injective (fun t => ⟨encode t, inside t,
    code_accepts small even eps (F.short t) (F.peak t) slack (centred t)⟩) ?_
  intro t u same
  have eq : encode t = encode u := congrArg Subtype.val same
  exact F.distinct t u fun i hi => by rw [← centred t i hi, ← centred u i hi, eq]

end ProtogaLattice.Akita.Fresh24.Filter
