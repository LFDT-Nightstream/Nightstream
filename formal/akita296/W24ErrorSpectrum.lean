import Extraction

namespace ProtogaLattice.Akita.Fresh24.Filter

open NightstreamFPrime.Spec.Compression.Akita

noncomputable def root (n : ℕ) : ℂ := Complex.exp ((Real.pi / n : ℝ) * Complex.I)

noncomputable def polynomial (n : ℕ) (f : ℕ → ℤ) (z : ℂ) : ℂ :=
  ∑ i ∈ Finset.range n, (f i : ℂ) * z ^ i

def Short (n : ℕ) (f : ℕ → ℤ) : Prop := ∀ i < n, |f i| ≤ 2

def Peak (n : ℕ) (f : ℕ → ℤ) (b : ℕ) : Prop :=
  ∀ m : ℕ, Odd m → ‖polynomial n f (root n ^ m)‖ ≤ (b : ℝ) / 1000

variable {n : ℕ}

theorem root_pow (t : ℕ) :
    root n ^ t = Complex.exp ((Real.pi * t / n : ℝ) * Complex.I) := by
  rw [root, ← Complex.exp_nat_mul]
  congr 1
  push_cast
  field_simp

theorem root_half (hn : 0 < n) : root n ^ n = -1 := by
  rw [root_pow, show Real.pi * n / n = Real.pi by field_simp, Complex.exp_pi_mul_I]

theorem root_period (hn : 0 < n) : root n ^ (2 * n) = 1 := by
  rw [Nat.mul_comm, pow_mul, root_half hn]
  norm_num

theorem root_unit (n : ℕ) : ‖root n‖ = 1 := Complex.norm_exp_ofReal_mul_I _

def dot (n : ℕ) (f : ℕ → ℤ) (m : ℕ) (table : ℕ → ℤ) : ℕ → ℤ
  | 0 => 0
  | i + 1 => dot n f m table i + f i * table (m * i % (2 * n))

theorem dot_eq (n : ℕ) (f : ℕ → ℤ) (m : ℕ) (table : ℕ → ℤ) (k : ℕ) :
    dot n f m table k = ∑ i ∈ Finset.range k, f i * table (m * i % (2 * n)) := by
  induction k with
  | zero => simp [dot]
  | succ k ih => rw [dot, ih, Finset.sum_range_succ]

noncomputable def pair (x y : ℤ) : ℂ := (x : ℂ) + (y : ℂ) * Complex.I

theorem pair_sq (x y : ℤ) : ‖pair x y‖ ^ 2 = (x : ℝ) ^ 2 + (y : ℝ) ^ 2 := by
  rw [Complex.sq_norm, Complex.normSq_apply]
  simp [pair, sq]

private theorem pair_sum (n : ℕ) (f : ℕ → ℤ) (m : ℕ) (c s : ℕ → ℤ) :
    pair (dot n f m c n) (dot n f m s n) =
      ∑ i ∈ Finset.range n, (f i : ℂ) * pair (c (m * i % (2 * n))) (s (m * i % (2 * n))) := by
  simp only [pair, dot_eq, Int.cast_sum, Int.cast_mul, Finset.sum_mul, ← Finset.sum_add_distrib,
    mul_add, mul_assoc]

theorem close (hn : 0 < n) (small : n ≤ 128) {f : ℕ → ℤ} (short : Short n f)
    {table : TrigTable} (accurate : table.Accurate n) (eps : table.error = 1) (m : ℕ) :
    ‖pair (dot n f m table.cos n) (dot n f m table.sin n) -
      (table.scale : ℂ) * polynomial n f (root n ^ m)‖ ≤ 512 := by
  rw [pair_sum, polynomial, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine (norm_sum_le _ _).trans ?_
  calc
    _ ≤ ∑ _i ∈ Finset.range n, (4 : ℝ) := Finset.sum_le_sum fun i hi => by
      rw [mul_left_comm (table.scale : ℂ), ← mul_sub, norm_mul, ← pow_mul,
        pow_eq_pow_mod (m * i) (root_period hn), root_pow]
      have hf : ‖(f i : ℂ)‖ ≤ 2 := by
        rw [← Complex.ofReal_intCast, Complex.norm_real, Real.norm_eq_abs]
        exact_mod_cast short i (Finset.mem_range.mp hi)
      obtain ⟨hc, hs⟩ := accurate (m * i % (2 * n)) (Nat.mod_lt _ (by omega))
      rw [eps, Nat.cast_one] at hc hs
      refine (mul_le_mul hf ((Complex.norm_le_abs_re_add_abs_im _).trans ?_) (norm_nonneg _)
        (by norm_num)).trans (show (2 : ℝ) * 2 ≤ 4 by norm_num)
      simpa [pair, -Complex.ofReal_div, -Complex.ofReal_mul,
        Complex.exp_ofReal_mul_I_re, Complex.exp_ofReal_mul_I_im] using
        (show _ ≤ (2 : ℝ) from (add_le_add hc hs).trans (by norm_num))
    _ ≤ 512 := by
      rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
      linarith [(show (n : ℝ) ≤ 128 by exact_mod_cast small)]

def scale : ℤ := 2 ^ 48

def test (n : ℕ) (f : ℕ → ℤ) (b : ℕ) (c s : ℕ → ℤ) : Bool :=
  (List.range n).all fun k =>
    let x := dot n f (2 * k + 1) c n
    let y := dot n f (2 * k + 1) s n
    decide (1000 ^ 2 * (x ^ 2 + y ^ 2) ≤ ((b - 1 : ℕ) * scale) ^ 2)

theorem peak_of_test (hn : 0 < n) (small : n ≤ 128) (even : 2 ∣ n)
    (eps : (TrigTable.code n 48).error = 1) {f : ℕ → ℤ} (short : Short n f)
    {b : ℕ} (pos : 0 < b)
    (tested : test n f b (TrigTable.code n 48).cos (TrigTable.code n 48).sin) : Peak n f b := by
  intro m odd
  obtain ⟨k, rfl⟩ := odd
  have h := List.all_eq_true.mp tested (k % n) (List.mem_range.mpr (Nat.mod_lt _ hn))
  let t := TrigTable.code n 48
  let m := 2 * (k % n) + 1
  let x := dot n f m t.cos n
  let y := dot n f m t.sin n
  have ht : (1000 : ℤ) ^ 2 * (x ^ 2 + y ^ 2) ≤ ((b - 1 : ℕ) * scale) ^ 2 := of_decide_eq_true h
  have hp : 1000 * ‖pair x y‖ ≤ ((b - 1 : ℕ) : ℝ) * scale := by
    apply (sq_le_sq₀ (by positivity) (by unfold scale; positivity)).mp
    rw [mul_pow, pair_sq]
    exact_mod_cast ht
  have hdiff := close hn small short (TrigTable.code_accurate even (by decide)) eps m
  rw [norm_sub_rev] at hdiff
  have hu := (norm_sub_norm_le _ _).trans hdiff
  change ‖(t.scale : ℂ) * polynomial n f (root n ^ m)‖ - ‖pair x y‖ ≤ 512 at hu
  rw [norm_mul, Complex.norm_natCast, show t.scale = 2 ^ 48 from rfl] at hu
  have reduce : root n ^ (2 * k + 1) = root n ^ m := by
    rw [pow_add, pow_mul, pow_eq_pow_mod k (show (root n ^ 2) ^ n = 1 by
      rw [← pow_mul, root_period hn]), ← pow_mul, ← pow_add]
  rw [reduce]
  rw [Nat.cast_sub pos] at hp
  norm_num [scale] at hp hu
  linarith only [hu, hp]

private theorem upper_bound {x y r t : ℝ} (hr : 0 ≤ r) (hr' : r ≤ 256)
    (bound : x ^ 2 + y ^ 2 ≤ (t - 512) ^ 2) (ht : 512 ≤ t) :
    x ^ 2 + y ^ 2 + 2 * (|x| + |y|) * r + 2 * r ^ 2 ≤ t ^ 2 := by
  have hx : |x| ≤ t - 512 := (sq_le_sq₀ (abs_nonneg _) (by linarith)).mp
    (by rw [sq_abs]; linarith [sq_nonneg y])
  have hy : |y| ≤ t - 512 := (sq_le_sq₀ (abs_nonneg _) (by linarith)).mp
    (by rw [sq_abs]; linarith [sq_nonneg x])
  nlinarith [mul_le_mul (add_le_add hx hy) hr' hr (by linarith : 0 ≤ t - 512 + (t - 512)),
    mul_self_le_mul_self hr hr']

theorem code_accepts_at [NeZero n] (small : n ≤ 128) (even : 2 ∣ n)
    (eps : (TrigTable.code n 48).error = 1) {f : ℕ → ℤ} (short : Short n f)
    {b threshold : ℕ} (peak : ∀ k < n/2, ‖polynomial n f (root n ^ (2*k+1))‖ ≤ (b : ℝ) / 1000)
    (slack : b + 1 ≤ 1000 * threshold)
    {c : Rq n} (centred : ∀ i < n, (coeff c i).valMinAbs = f i) :
    TrigTable.codeAccepts n threshold c := by
  intro k hk
  let table := TrigTable.code n 48
  have mass : normOne c ≤ 256 := by
    refine (Finset.sum_le_card_nsmul (Finset.range n) _ 2 ?_).trans ?_
    · intro i hi
      rw [magnitude, centred i (Finset.mem_range.mp hi)]
      have := abs_le.mp (short i (Finset.mem_range.mp hi))
      omega
    · rw [Finset.card_range, smul_eq_mul]; omega
  have exactDot (g : ℕ → ℤ) :
      (∑ i ∈ Finset.range n, (coeff c i).valMinAbs * g ((2 * k + 1) * i % (2 * n))) =
        dot n f (2 * k + 1) g n := by
    rw [dot_eq]
    exact Finset.sum_congr rfl fun i hi => by rw [centred i (Finset.mem_range.mp hi)]
  have hdiff := close (NeZero.pos n) small short (TrigTable.code_accurate even (by decide)) eps (2*k+1)
  have hu := (norm_sub_norm_le _ _).trans hdiff
  rw [norm_mul, Complex.norm_natCast] at hu
  let x := dot n f (2*k+1) table.cos n
  let y := dot n f (2*k+1) table.sin n
  have step : ‖pair x y‖ ≤ (threshold : ℝ) * table.scale - 512 := by
    have hp := peak k hk
    have sb : (b : ℝ) + 1 ≤ 1000 * threshold := by exact_mod_cast slack
    change ‖pair x y‖ - table.scale * ‖polynomial n f (root n ^ (2 * k + 1))‖ ≤ 512 at hu
    rw [show table.scale = 2 ^ 48 from rfl] at hu ⊢
    push_cast at hu ⊢
    linarith only [hu, hp, sb]
  have sq := mul_self_le_mul_self (norm_nonneg _) step
  rw [← pow_two, ← pow_two, pair_sq] at sq
  have h := upper_bound (Nat.cast_nonneg (normOne c)) (by exact_mod_cast mass) sq
    (by linarith [norm_nonneg (pair x y)])
  rw [mul_pow] at h
  unfold TrigTable.upper TrigTable.real TrigTable.imaginary
  rw [exactDot, exactDot, eps, Nat.mul_one]
  exact_mod_cast h

theorem code_accepts [NeZero n] (small : n ≤ 128) (even : 2 ∣ n)
    (eps : (TrigTable.code n 48).error = 1) {f : ℕ → ℤ} (short : Short n f)
    {b threshold : ℕ} (peak : Peak n f b) (slack : b + 1 ≤ 1000 * threshold)
    {c : Rq n} (centred : ∀ i < n, (coeff c i).valMinAbs = f i) :
    TrigTable.codeAccepts n threshold c :=
  code_accepts_at small even eps short (fun k _ => peak _ (odd_two_mul_add_one k)) slack centred

end ProtogaLattice.Akita.Fresh24.Filter
