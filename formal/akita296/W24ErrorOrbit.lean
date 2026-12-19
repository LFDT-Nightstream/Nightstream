import W24ErrorFamily
namespace ProtogaLattice.Akita.Fresh24.Filter
open NightstreamFPrime.Spec.Compression.Akita

variable {n m r : ℕ}

def wrap (n : ℕ) (f : ℕ → ℤ) (x : ℕ) : ℤ :=
  let i := x % (2*n)
  if i < n then f i else -f (i - n)

private theorem wrap_congr {x y : ℕ} (f : ℕ → ℤ) (h : x ≡ y [MOD 2*n]) :
    wrap n f x = wrap n f y := by
  unfold wrap
  rw [show x % (2*n) = y % (2*n) from h]

private theorem wrap_small (f : ℕ → ℤ) {x : ℕ} (hx : x < n) : wrap n f x = f x := by
  simp [wrap, Nat.mod_eq_of_lt (show x < 2*n by omega), hx]

private theorem wrap_shift (hn : 0 < n) (f : ℕ → ℤ) (x : ℕ) :
    wrap n f (x+n) = -wrap n f x := by
  have hi := Nat.mod_lt x (show 0 < 2*n by omega)
  have h := (Nat.mod_modEq x (2*n)).add_right n
  rw [← wrap_congr f h]
  by_cases lt : x % (2*n) < n
  · simp [wrap, Nat.mod_eq_of_lt (show x % (2*n) + n < 2*n by omega), lt]
  · have hmod : (x % (2*n) + n) % (2*n) = x % (2*n) - n := by
      rw [show x % (2*n) + n = x % (2*n) - n + 2*n by omega, Nat.add_mod_right,
        Nat.mod_eq_of_lt (by omega)]
    simp [wrap, lt, hmod, show x % (2*n) - n < n by omega]

private theorem wrap_cases (hn : 0 < n) (x : ℕ) :
    x ≡ x%n [MOD 2*n] ∨ x ≡ x%n+n [MOD 2*n] := by
  have hi := Nat.mod_lt x (show 0 < 2*n by omega)
  have eq := Nat.mod_mod_of_dvd x (show n ∣ 2*n by simp)
  have hb := Nat.mod_lt x hn
  by_cases lt : x % (2*n) < n
  · rw [Nat.mod_eq_of_lt lt] at eq
    exact Or.inl ((Nat.mod_modEq x _).symm.trans (eq ▸ Nat.ModEq.refl _))
  · rw [show x % (2*n) = x % (2*n) - n + n by omega, Nat.add_mod_right,
      Nat.mod_eq_of_lt (by omega)] at eq
    exact Or.inr (show x % (2*n) = (x%n+n) % (2*n) by rw [Nat.mod_eq_of_lt (by omega : x%n+n < 2*n)]; omega)

private theorem wrap_abs (hn : 0 < n) (f : ℕ → ℤ) (x : ℕ) :
    |wrap n f x| = |f (x%n)| := by
  rcases wrap_cases hn x with h | h
  · rw [wrap_congr f h, wrap_small f (Nat.mod_lt _ hn)]
  · rw [wrap_congr f h, wrap_shift hn, abs_neg, wrap_small f (Nat.mod_lt _ hn)]

private theorem wrap_eval (hn : 0 < n) (f : ℕ → ℤ) {z : ℂ} (hz : z ^ n = -1) (x : ℕ) :
    (wrap n f x : ℂ) * z ^ x = (f (x%n) : ℂ) * z ^ (x%n) := by
  have eq (y : ℕ) (h : x ≡ y [MOD 2*n]) : z ^ x = z ^ y := by
    have p : z ^ (2*n) = 1 := by rw [Nat.mul_comm, pow_mul, hz]; norm_num
    rw [pow_eq_pow_mod x p, pow_eq_pow_mod y p, show x%(2*n) = y%(2*n) from h]
  rcases wrap_cases hn x with h | h
  · rw [wrap_congr f h, wrap_small f (Nat.mod_lt _ hn), eq _ h]
  · rw [wrap_congr f h, wrap_shift hn, wrap_small f (Nat.mod_lt _ hn), eq _ h, pow_add, hz]
    simp

private theorem affine_surjective (hn : 0 < n) (hm : m.Coprime n) (r i : ℕ) (hi : i < n) :
    ∃ j < n, m*j+r ≡ i [MOD n] := by
  let f (j : Fin n) : Fin n := ⟨(m*j.val+r)%n, Nat.mod_lt _ hn⟩
  have inj : Function.Injective f := by
    intro x y h
    have eq : m*x.val+r ≡ m*y.val+r [MOD n] := congrArg Fin.val h
    exact Fin.ext ((Nat.ModEq.cancel_left_of_coprime hm.symm
      (Nat.ModEq.add_right_cancel (Nat.ModEq.refl r) eq)).eq_of_lt_of_lt x.isLt y.isLt)
  obtain ⟨j, eq⟩ := Finite.surjective_of_injective inj ⟨i,hi⟩
  exact ⟨j.val, j.isLt, (show (m*j.val+r)%n = i%n by rw [Nat.mod_eq_of_lt hi]; exact congrArg Fin.val eq)⟩

private theorem affine_sum {M : Type} [AddCommMonoid M] (hn : 0 < n)
    (hm : m.Coprime n) (r : ℕ) (f : ℕ → M) :
    ∑ j ∈ Finset.range n, f ((m*j+r)%n) = ∑ i ∈ Finset.range n, f i := by
  refine Finset.sum_nbij (fun j => (m*j+r)%n)
    (fun _ _ => Finset.mem_range.mpr (Nat.mod_lt _ hn)) ?_ ?_ (fun _ _ => rfl)
  · intro i hi j hj eq
    exact (Nat.ModEq.cancel_left_of_coprime hm.symm
      (Nat.ModEq.add_right_cancel (Nat.ModEq.refl r) eq)).eq_of_lt_of_lt
        (Finset.mem_range.mp hi) (Finset.mem_range.mp hj)
  · intro i hi
    obtain ⟨j, hj, eq⟩ := affine_surjective hn hm r i (Finset.mem_range.mp hi)
    exact ⟨j, Finset.mem_range.mpr hj, (Nat.mod_modEq _ _).trans eq |>.eq_of_lt_of_lt
      (Nat.mod_lt _ hn) (Finset.mem_range.mp hi)⟩

def orbit (n : ℕ) (f : ℕ → ℤ) (m r j : ℕ) : ℤ := wrap n f (m*j+r)

theorem orbit_count (hn : 0 < n) (hm : m.Coprime n) (f : ℕ → ℤ) (r v : ℕ) :
    count n (orbit n f m r) v = count n f v := by
  unfold count
  rw [← affine_sum hn hm r (fun i => if (f i).natAbs = v then (1 : ℕ) else 0)]
  refine Finset.sum_congr rfl fun j _ => ?_
  have eq : (orbit n f m r j).natAbs = (f ((m*j+r)%n)).natAbs := by
    exact_mod_cast (show ((orbit n f m r j).natAbs : ℤ) = ((f ((m*j+r)%n)).natAbs : ℤ) by
      rw [Int.natCast_natAbs, Int.natCast_natAbs, orbit, wrap_abs hn])
  rw [eq]

theorem orbit_peak (hn : 0 < n) (hm : m.Coprime (2*n)) {f : ℕ → ℤ} {b : ℕ}
    (peak : Peak n f b) (r : ℕ) : Peak n (orbit n f m r) b := by
  intro k hk
  obtain ⟨u, _, inv⟩ := Nat.exists_mul_mod_eq_one_of_coprime hm (by omega)
  have odd : Odd u := by
    have h : m*u ≡ 1 [MOD 2*n] := by simpa [Nat.ModEq, Nat.mod_eq_of_lt (by omega : 1 < 2*n)]
    exact (Nat.odd_mul.mp (Nat.odd_iff.mpr (h.of_dvd (by simp : 2 ∣ 2*n)))).2
  let z := root n ^ (k*u)
  have half : z ^ n = -1 := by
    unfold z
    rw [← pow_mul, Nat.mul_comm (k*u), pow_mul, root_half hn, (hk.mul odd).neg_one_pow]
  have undo : z ^ m = root n ^ k := by
    unfold z
    rw [← pow_mul, Nat.mul_assoc, Nat.mul_comm u m, pow_mul, pow_eq_pow_mod (m*u)
      (show (root n ^ k) ^ (2*n) = 1 by rw [← pow_mul, Nat.mul_comm k, pow_mul, root_period hn, one_pow]),
      inv, pow_one]
  have eq : polynomial n (orbit n f m r) (root n ^ k) * z ^ r = polynomial n f z := by
    unfold polynomial
    rw [Finset.sum_mul, ← affine_sum hn (hm.of_dvd_right (by simp : n ∣ 2*n)) r
      (fun i => (f i : ℂ) * z ^ i)]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [mul_assoc, ← undo, ← pow_mul, ← pow_add, orbit, wrap_eval hn f half]
  have unit : ‖z‖ = 1 := by unfold z; rw [norm_pow, root_unit, one_pow]
  have good := peak (k*u) (hk.mul odd)
  change ‖polynomial n f z‖ ≤ _ at good
  rwa [← eq, norm_mul, norm_pow, unit, one_pow, mul_one] at good

private theorem orbit_shift (hn : 0 < n) (f : ℕ → ℤ) (odd : Odd m) (r i : ℕ) :
    orbit n f m r (i+n) = -orbit n f m r i := by
  obtain ⟨k, rfl⟩ := odd
  have h : (2*k+1)*(i+n)+r ≡ (2*k+1)*i+r+n [MOD 2*n] := by
    rw [show (2*k+1)*(i+n)+r = ((2*k+1)*i+r+n) + 2*n*k by ring]
    exact Nat.add_mul_mod_self_left _ _ _
  rw [orbit, wrap_congr f h, wrap_shift hn]
  rfl

def separated (n width : ℕ) (words : Array (Array ℤ)) : Bool :=
  (List.range words.size).all fun i =>
  (List.range words.size).all fun j =>
  (List.range n).all fun k =>
  (List.range (2*n)).all fun r =>
    let m := 2*k+1
    !(List.range n).all (fun t => (words[i]!)[t]! == orbit n (fun a => (words[j]!)[a]!) m r t) ||
    (i == j && m == 1 && r == 0) ||
    (List.range width).all (fun u => decide (2*width ≤ m*(2*u+1)%(2*n)))

abbrev Tag (words : Array (Array ℤ)) (n width : ℕ) := Fin words.size × Fin width × Fin (2*n)

def member (words : Array (Array ℤ)) (n width : ℕ) (tag : Tag words n width) : ℕ → ℤ :=
  orbit n (fun i => (words[tag.1.val]!)[i]!) (2*tag.2.1.val+1) tag.2.2.val

private theorem compare_orbits {f g : ℕ → ℤ} {p q s : ℕ}
    (hn : 0 < n) (hp : p.Coprime (2*n)) (odd : Odd p) (odd' : Odd q)
    (same : ∀ i < n, orbit n f p r i = orbit n g q s i) :
    ∃ k < n, ∃ a < 2*n, (2*k+1)*p ≡ q [MOD 2*n] ∧ (2*k+1)*r+a ≡ s [MOD 2*n] ∧
      ∀ t < n, f t = orbit n g (2*k+1) a t := by
  obtain ⟨m, hm, eq⟩ := affine_surjective (by omega) hp 0 (q % (2*n)) (Nat.mod_lt _ (by omega))
  rw [Nat.add_zero, mul_comm p m] at eq
  have mul := eq.trans (Nat.mod_modEq q (2*n))
  have om : Odd m := (Nat.odd_mul.mp (Nat.odd_iff.mpr
    ((show (m*p)%2 = q%2 from mul.of_dvd (by simp)).trans (Nat.odd_iff.mp odd')))).1
  obtain ⟨k, rfl⟩ := om
  obtain ⟨a, ha, shift⟩ := affine_surjective (by omega : 0 < 2*n) (Nat.coprime_one_left _) ((2*k+1)*r)
    (s%(2*n)) (Nat.mod_lt _ (by omega))
  rw [one_mul, add_comm a] at shift
  have add := shift.trans (Nat.mod_modEq s (2*n))
  refine ⟨k, by omega, a, ha, mul, add, ?_⟩
  intro t ht
  obtain ⟨i, hi, atT⟩ := affine_surjective (by omega) hp r t (by omega)
  have row : orbit n f p r i = orbit n g q s i := by
    by_cases h : i < n
    · exact same i h
    rw [show i = (i-n)+n by omega, orbit_shift hn f odd, orbit_shift hn g odd', same (i-n) (by omega)]
  have target : (2*k+1)*t+a ≡ q*i+s [MOD 2*n] := by
    apply ((atT.symm.mul_left (2*k+1)).add_right a).trans
    rw [mul_add, ← mul_assoc, add_assoc]
    exact (mul.mul_right i).add add
  rw [← wrap_small f ht, ← wrap_congr f atT, orbit, wrap_congr g target]
  exact row

theorem distinct {words : Array (Array ℤ)} {width : ℕ} (hn : 0 < n)
    (power : ∀ p : ℕ, Odd p → p.Coprime (2*n)) (hw : width ≤ n)
    (checked : separated n width words) (t u : Tag words n width)
    (same : ∀ i < n, member words n width t i = member words n width u i) : t = u := by
  obtain ⟨k, hk, a, ha, mul, add, row⟩ := compare_orbits
    (f := fun i => (words[t.1.val]!)[i]!) (g := fun i => (words[u.1.val]!)[i]!)
    (r := t.2.2.val) (s := u.2.2.val)
    hn (power _ (odd_two_mul_add_one t.2.1.val)) (odd_two_mul_add_one _)
    (odd_two_mul_add_one u.2.1.val) same
  have c₁ := List.all_eq_true.mp checked _ (List.mem_range.mpr t.1.isLt)
  have c₂ := List.all_eq_true.mp c₁ _ (List.mem_range.mpr u.1.isLt)
  have c₃ := List.all_eq_true.mp c₂ _ (List.mem_range.mpr hk)
  have c₄ := List.all_eq_true.mp c₃ _ (List.mem_range.mpr ha)
  have test : (List.range n).all (fun i => (words[t.1.val]!)[i]! ==
      orbit n (fun j => (words[u.1.val]!)[j]!) (2*k+1) a i) := by
    exact List.all_eq_true.mpr fun i hi => beq_iff_eq.mpr (row i (List.mem_range.mp hi))
  simp only [test, Bool.not_true, Bool.false_or, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at c₄
  rcases c₄ with ⟨⟨idx, one⟩, zero⟩ | outside
  · rw [one, one_mul] at mul
    rw [one, one_mul, zero, add_zero] at add
    have h := mul.eq_of_lt_of_lt (by omega) (by omega)
    exact Prod.ext (Fin.ext idx) (Prod.ext (Fin.ext (by omega))
      (Fin.ext (add.eq_of_lt_of_lt t.2.2.isLt u.2.2.isLt)))
  · have impossible := of_decide_eq_true (List.all_eq_true.mp outside _ (List.mem_range.mpr t.2.1.isLt))
    rw [show (2*k+1)*(2*t.2.1.val+1)%(2*n) = (2*u.2.1.val+1)%(2*n) from mul,
      Nat.mod_eq_of_lt (by omega)] at impossible
    omega

private def hits (f : ℕ → ℤ) (v : ℕ) : ℕ → ℕ
  | 0 => 0
  | i + 1 => hits f v i + if (f i).natAbs = v then 1 else 0

private theorem hits_eq (f : ℕ → ℤ) (v n : ℕ) : hits f v n = count n f v := by
  unfold count
  induction n with
  | zero => simp [hits]
  | succ k ih => rw [hits, ih, Finset.sum_range_succ]

def certify (n a b bound : ℕ) (words : Array (Array ℤ)) (c s : ℕ → ℤ) : Bool :=
  (List.range words.size).all fun i =>
    let f := fun j : ℕ => (words[i]!)[j]!
    decide ((words[i]!).size = n) &&
    (List.range n).all (fun t => decide (|f t| ≤ 2)) &&
    decide (hits f 1 n = a) && decide (hits f 2 n = b) && test n f bound c s

def family {words : Array (Array ℤ)} {width a b bound : ℕ}
    (hn : 0 < n) (small : n ≤ 128) (even : 2 ∣ n)
    (power : ∀ p : ℕ, Odd p → p.Coprime (2*n)) (hw : width ≤ n)
    (eps : (TrigTable.code n 48).error = 1) (pos : 0 < bound)
    (checked : separated n width words)
    (cert : certify n a b bound words (TrigTable.code n 48).cos (TrigTable.code n 48).sin) :
    Family (Tag words n width) n a b bound := by
  let f (t : Tag words n width) := fun j : ℕ => (words[t.1.val]!)[j]!
  have valid (t : Tag words n width) : Short n (f t) ∧ count n (f t) 1 = a ∧
      count n (f t) 2 = b ∧ Peak n (f t) bound := by
    have all := List.all_eq_true.mp cert _ (List.mem_range.mpr t.1.isLt)
    simp only [Bool.and_eq_true, decide_eq_true_eq, hits_eq] at all
    obtain ⟨⟨⟨⟨_, short⟩, first⟩, second⟩, tested⟩ := all
    have h : Short n (f t) := fun j hj =>
      of_decide_eq_true (List.all_eq_true.mp short _ (List.mem_range.mpr hj))
    exact ⟨h, first, second, peak_of_test hn small even eps h pos tested⟩
  have cop (t : Tag words n width) := power _ (odd_two_mul_add_one t.2.1.val)
  exact {
    word := member words n width
    short := fun t j _ => by
      rw [member, orbit, wrap_abs hn]
      exact (valid t).1 _ (Nat.mod_lt _ hn)
    ones := fun t => (orbit_count hn ((cop t).of_dvd_right (by simp : n ∣ 2*n)) (f t) _ 1).trans
      (valid t).2.1
    twos := fun t => (orbit_count hn ((cop t).of_dvd_right (by simp : n ∣ 2*n)) (f t) _ 2).trans
      (valid t).2.2.1
    peak := fun t => orbit_peak hn (cop t) (valid t).2.2.2 _
    distinct := distinct hn power hw checked }

end ProtogaLattice.Akita.Fresh24.Filter
