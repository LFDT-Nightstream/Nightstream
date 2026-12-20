import W24ErrorSpectrum

namespace ProtogaLattice.Akita.Fresh24.Moments

def size (n a b : ℕ) : ℕ := Nat.choose n (a+b) * Nat.choose (a+b) a * 2^(a+b)

private theorem size_succ (n a b : ℕ) :
    size (n+1) a b = size n a b +
      (if a = 0 then 0 else 2 * size n (a-1) b) +
      (if b = 0 then 0 else 2 * size n a (b-1)) := by
  cases a <;> cases b
  · simp [size]
  · simp [size, Nat.choose_succ_succ, pow_succ]
    ring
  · simp [size, Nat.choose_succ_succ n, pow_succ]
    ring
  · rename_i a b
    simp only [size, Nat.succ_ne_zero, ↓reduceIte, Nat.succ_sub_one,
      Nat.succ_add, Nat.add_succ, Nat.choose_succ_succ n (a+b+1),
      Nat.choose_succ_succ (a+b+1) a, pow_succ]
    ring

def base (z a b : ℕ) : ℂ := size (z+a+b) a b

def residual (z : ℕ) : ℕ → ℕ → ℕ → ℂ
  | 0, a, b => base z a b
  | k+1, a, b => residual z k a b -
      (if a = 0 then 0 else 2 * residual z k (a-1) b) -
      (if b = 0 then 0 else 2 * residual z k a (b-1))

private theorem residual_eq {z k a b : ℕ} (valid : k ≤ z+a+b) :
    residual z k a b = size (z+a+b-k) a b := by
  induction k generalizing a b with
  | zero => rfl
  | succ k ih =>
    rw [residual, ih (by omega), show z+a+b-k = z+a+b-(k+1)+1 by omega,
      size_succ, Nat.cast_add, Nat.cast_add]
    split_ifs with ha hb
    · simp
    · rw [ih (by omega), show z+a+(b-1)-k = z+a+b-(k+1) by omega]
      push_cast
      ring
    · rw [ih (by omega), show z+(a-1)+b-k = z+a+b-(k+1) by omega]
      push_cast
      ring
    · rw [ih (by omega), ih (by omega), show z+(a-1)+b-k = z+a+b-(k+1) by omega,
        show z+a+(b-1)-k = z+a+b-(k+1) by omega]
      push_cast
      ring

abbrev Letter := Fin 5
abbrev Word (n : ℕ) := Fin n → Letter

def digit : Letter → ℤ := ![0,1,-1,2,-2]

variable {n : ℕ}

def pop (s : Finset (Fin n)) (f : Word n) (v : ℕ) : ℕ :=
  ∑ i ∈ s, if (digit (f i)).natAbs = v then 1 else 0

/-- The signed coefficient weights for extracting the fixed-support moment in Akita
Appendix H.2, (292). The two shifts reduce the requested counts of ones and twos.
The zero letter subtracts both signs of both shifts. With all positions filled,
`weight_full` recovers the exact indicator of the requested support. -/
def weight (z : ℕ) (s : Finset (Fin n)) (f : Word n) (a b : ℕ) : ℂ :=
  if pop s f 1 ≤ a ∧ pop s f 2 ≤ b then
    residual z (pop s f 0) (a-pop s f 1) (b-pop s f 2)
  else 0

private theorem pop_total (s : Finset (Fin n)) (f : Word n) :
    pop s f 0 + pop s f 1 + pop s f 2 = s.card := by
  unfold pop
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  calc
    _ = ∑ _i ∈ s, (1 : ℕ) := Finset.sum_congr rfl fun i _ => by
      generalize f i = t
      fin_cases t <;> decide
    _ = _ := by simp

theorem weight_full {z a b : ℕ} (dim : n = z+a+b) (f : Word n) :
    weight z Finset.univ f a b =
      if pop Finset.univ f 1 = a ∧ pop Finset.univ f 2 = b then 1 else 0 := by
  have total := pop_total Finset.univ f
  rw [Finset.card_univ, Fintype.card_fin] at total
  rw [weight]
  split_ifs with fit eq
  · simp [eq, residual_eq (by omega : pop Finset.univ f 0 ≤ z + 0 + 0), size]
  · rw [residual_eq (by omega), size, Nat.choose_eq_zero_of_lt (by omega)]
    simp
  · omega
  · rfl

private theorem pop_update {s : Finset (Fin n)} {j : Fin n} (hj : j ∈ s)
    (f : Word n) (v : Letter) (m : ℕ) :
    pop s (Function.update f j v) m =
      pop (s.erase j) f m + if (digit v).natAbs = m then 1 else 0 := by
  unfold pop
  rw [← Finset.sum_erase_add _ _ hj, Function.update_self]
  exact congrArg (· + _) (Finset.sum_congr rfl fun i hi => by
    rw [Function.update_of_ne (Finset.mem_erase.mp hi).1])

theorem weight_update {s : Finset (Fin n)} {j : Fin n} (hj : j ∈ s)
    (f : Word n) (v : Letter) (z a b : ℕ) :
    weight z s (Function.update f j v) a b =
      let w := weight z (s.erase j) f
      let x := if a = 0 then 0 else w (a-1) b
      let y := if b = 0 then 0 else w a (b-1)
      if (digit v).natAbs = 0 then w a b - 2*x - 2*y
      else if (digit v).natAbs = 1 then x else y := by
  have bound : (digit v).natAbs ≤ 2 := by fin_cases v <;> decide
  simp only [weight, pop_update hj]
  generalize pop (s.erase j) f 0 = u
  generalize pop (s.erase j) f 1 = l
  generalize pop (s.erase j) f 2 = h
  generalize hv : (digit v).natAbs = c
  rw [hv] at bound
  interval_cases c <;> simp only [Nat.add_zero, ↓reduceIte, Nat.zero_ne_one, Nat.one_ne_zero,
    show (0 : ℕ) ≠ 2 by decide, show (1 : ℕ) ≠ 2 by decide, show (2 : ℕ) ≠ 0 by decide,
    show (2 : ℕ) ≠ 1 by decide, residual, ← Nat.sub_sub, show a - 1 - l = a - l - 1 by omega,
    show b - 1 - h = b - h - 1 by omega]
  all_goals split_ifs <;> first | omega | ring

private def swap (j : Fin n) : (Word n × Letter) ≃ (Word n × Letter) :=
  let sw := fun p : Word n × Letter => (Function.update p.1 j p.2, p.1 j)
  have back : Function.Involutive sw := by
    intro p
    simp [sw]
  ⟨sw,sw,back,back⟩

theorem sum_update (j : Fin n) (g : Word n → ℂ) :
    ∑ f, g f = ∑ f : Word n, (∑ v : Letter, g (Function.update f j v)) / 5 := by
  have h := Fintype.sum_equiv (swap j)
    (fun p => g (Function.update p.1 j p.2)) (fun p => g p.1) (fun _ => rfl)
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at h
  rw [← Finset.sum_div, h]
  simp [Letter, ← Finset.mul_sum]

private theorem sum_digit (x y w : ℂ) (k : ℕ) :
    (∑ v : Letter, ((if (digit v).natAbs = 0 then w - 2*x - 2*y
        else if (digit v).natAbs = 1 then x else y) * (digit v : ℂ)^k)) =
      if k = 0 then w else if k % 2 = 0 then 2*x + 2*2^k*y else 0 := by
  simp [Letter, Fin.sum_univ_succ, digit]
  split
  · subst k; norm_num; ring
  · rename_i h
    rw [zero_pow h]
    split
    · rename_i ev
      have e := Nat.even_iff.mpr ev
      simp only [e.neg_pow, one_pow]
      ring
    · rename_i odd
      have o := Nat.odd_iff.mpr (by omega : k % 2 = 1)
      simp only [o.neg_pow, one_pow]
      ring

def mix (a b k : ℕ) (w : ℕ → ℕ → ℂ) : ℂ :=
  if k = 0 then w a b else if k % 2 = 0 then
    2 * (if a = 0 then 0 else w (a-1) b) + 2*2^k * (if b = 0 then 0 else w a (b-1)) else 0

theorem weighted_digit {s : Finset (Fin n)} {j : Fin n} (hj : j ∈ s)
    (f : Word n) (z a b k : ℕ) :
    (∑ v : Letter, weight z s (Function.update f j v) a b * (digit v : ℂ)^k) =
    mix a b k (weight z (s.erase j) f) := by
  simp only [weight_update hj]
  exact sum_digit _ _ _ k

theorem base_eq (n z a b : ℕ) :
    (∑ f : Word n, weight z Finset.univ f a b) = base z a b := by
  suffices h : ∀ s : Finset (Fin n), (∑ f : Word n, weight z s f a b) = 5^(n-s.card) * base z a b by
    have eq := h Finset.univ
    simpa using eq
  intro s
  induction s using Finset.induction_on with
  | empty => simp [weight, pop, residual]
  | @insert j s hj ih =>
    have eq (f : Word n) : (∑ v : Letter, weight z (insert j s) (Function.update f j v) a b) =
        weight z s f a b := by
      simpa [mix, Finset.erase_insert hj] using weighted_digit
        (s := insert j s) (Finset.mem_insert_self j s) f z a b 0
    rw [sum_update j (fun f => weight z (insert j s) f a b), Finset.card_insert_of_notMem hj]
    simp only [eq, ← Finset.sum_div]
    have room := Finset.card_le_univ (insert j s)
    rw [Finset.card_insert_of_notMem hj, Fintype.card_fin] at room
    rw [show n-s.card = n-(s.card+1)+1 by omega, pow_succ] at ih
    rw [ih]
    ring

end ProtogaLattice.Akita.Fresh24.Moments
