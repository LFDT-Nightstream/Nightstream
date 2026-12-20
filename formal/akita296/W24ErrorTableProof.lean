import W24ErrorTable

namespace ProtogaLattice.Akita.Fresh24.Moments

open NightstreamFPrime.Spec.Compression.Akita.Replay.FoldGroup (binomial_eq_choose)

private theorem sumTo_cast (f : ℕ → ℤ) (n : ℕ) :
    (sumTo f n : ℂ) = ∑ i ∈ Finset.range (n+1), (f i : ℂ) := by
  induction n with
  | zero => simp [sumTo]
  | succ n ih => rw [sumTo, Int.cast_add, Finset.sum_range_succ _ (n+1), ih]

variable {p : Profile} {x y : Grid} {u : ℂ} {a b r k l d : ℕ}

def Children (p : Profile) (u : ℂ) (r a b : ℕ) (x y : Grid) : Prop :=
  ∀ i j, i ≤ p.order → j ≤ p.order → i+j+2 ≤ 2*r → (i+j)%2 = 0 →
    (cell x i j : ℂ) = (if a = 0 then 0 else omitSite p.n u p.zeros i j (a-1) b) ∧
    (cell y i j : ℂ) = (if b = 0 then 0 else omitSite p.n u p.zeros i j a (b-1))

theorem contribution_eq (kids : Children p u r a b x y)
    (hk : k ≤ p.order) (hl : l ≤ p.order) (deg : k+l+d ≤ 2*r) (even : (k+l+d)%2 = 0) :
    (contribution x y k l d : ℂ) = lower p.n u p.zeros k l d a b := by
  unfold contribution lower
  simp only [sumTo_cast, Int.cast_mul, Int.cast_natCast, binomial_eq_choose]
  refine Finset.sum_congr rfl fun i hi => Finset.sum_congr rfl fun j hj => ?_
  have il := Finset.mem_range.mp hi
  have jl := Finset.mem_range.mp hj
  generalize ht : k-i+(l-j)+d = t
  by_cases hz : t = 0
  · simp [insertDigit, shifted, hz]
  by_cases he : t%2 = 0
  · obtain ⟨cx, cy⟩ := kids i j (by omega) (by omega) (by omega) (by omega)
    simp [insertDigit, shifted, mix, he, hz, cx, cy]
  · simp [insertDigit, shifted, mix, he, hz]

theorem powerSum_eq (good : Phase p.n u) (kids : Children p u r a b x y)
    (hk : k ≤ p.order) (deg : k ≤ r) :
    (powerSum x y p.zeros a b k : ℂ) = moment p.n u p.zeros k a b := by
  cases k with
  | zero => simp [powerSum, initial, moment_zero, base, size, binomial_eq_choose]
  | succ k =>
    rw [powerSum, moment_succ good]
    exact contribution_eq kids (by omega) hk (by omega) (by omega)

theorem entry_eq (good : Phase p.n u) (small : p.order < 2*p.n)
    (kids : Children p u r a b x y) (hk : k ≤ p.order) (hl : l ≤ p.order)
    (deg : k+l ≤ 2*r) (even : (k+l)%2 = 0) :
    (entry p x y a b k l : ℂ) = omitSite p.n u p.zeros k l a b := by
  rw [omitSite_eq good _ _ _ (by omega) (by omega) even, entry, Int.cast_sub,
    contribution_eq kids hk hl (by omega) (by omega)]
  split
  · rw [Int.cast_mul, Int.cast_natCast, powerSum_eq good kids hk (by omega)]
  · rw [Int.cast_zero]

structure Verified (p : Profile) (t : Table) : Prop where
  room : p.order < p.ones
  small : p.order < 2*p.n
  tables : ∀ r ≤ p.order, check p t r

variable {t : Table} {v : ℕ}

private theorem checked_cell (valid : Verified p t) (hr : r ≤ p.order)
    (hv : v ≤ min (p.order-r) p.twos) (hk : k ≤ p.order) (hl : l ≤ p.order)
    (deg : k+l ≤ 2*r) (even : (k+l)%2 = 0) :
    cell (child (row t r) v) k l = entry p (child (previous t r) v)
      (if v = p.twos then #[] else child (previous t r) (v+1))
      (p.ones-(p.order-r-v)) (p.twos-v) k l := by
  have h := List.all_eq_true.mp (valid.tables r hr) v (List.mem_range.mpr (by omega))
  have h' := List.all_eq_true.mp h k (List.mem_range.mpr (by omega))
  have h'' := List.all_eq_true.mp h' l (List.mem_range.mpr (by omega))
  simpa [even] using h''

theorem children (good : Phase p.n u) (valid : Verified p t) (hr : r ≤ p.order)
    (hv : v ≤ min (p.order-r) p.twos) :
    Children p u r (p.ones-(p.order-r-v)) (p.twos-v)
      (child (previous t r) v) (if v = p.twos then #[] else child (previous t r) (v+1)) := by
  induction r generalizing v with
  | zero =>
    intro i j _ _ h
    omega
  | succ r ih =>
    intro i j hi hj deg even
    have room := valid.room
    have hr' : r ≤ p.order := by omega
    have step (w : ℕ) (hw : w ≤ min (p.order-r) p.twos) :
        (cell (child (previous t (r+1)) w) i j : ℂ) =
        omitSite p.n u p.zeros i j (p.ones-(p.order-r-w)) (p.twos-w) := by
      rw [show previous t (r+1) = row t r from rfl,
        checked_cell valid hr' hw hi hj (by omega) even]
      exact entry_eq good valid.small (ih hr' hw) hi hj (by omega) even
    constructor
    · rw [step v (by omega), ite_eq_right (by omega), show p.ones-(p.order-r-v) =
        p.ones-(p.order-(r+1)-v)-1 by omega]
    · by_cases he : v = p.twos
      · simp [he, cell]
      · rw [ite_eq_right he, step (v+1) (by omega), ite_eq_right (by omega),
          show p.order-r-(v+1) = p.order-(r+1)-v by omega, Nat.sub_sub p.twos v 1]

def result (p : Profile) (t : Table) (k : ℕ) : ℤ :=
  powerSum (child (previous t p.order) 0)
    (if 0 = p.twos then #[] else child (previous t p.order) 1) p.zeros p.ones p.twos k

theorem result_eq (good : Phase p.n u) (valid : Verified p t) (hk : k ≤ p.order) :
    (result p t k : ℂ) = moment p.n u p.zeros k p.ones p.twos := by
  have h := children good valid (le_refl p.order) (v := 0) (Nat.zero_le _)
  simp only [Nat.sub_self, Nat.sub_zero] at h
  exact powerSum_eq good h hk hk

end ProtogaLattice.Akita.Fresh24.Moments
