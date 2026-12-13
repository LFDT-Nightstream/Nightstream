import W24ErrorWeights

namespace ProtogaLattice.Akita.Fresh24.Moments

open ComplexConjugate

variable {n : ℕ} {u : ℂ}

structure Phase (n : ℕ) (u : ℂ) : Prop where
  primitive : IsPrimitiveRoot u (2*n)
  half : u ^ n = -1
  unit : ‖u‖ = 1

theorem phase {m : ℕ} (hn : 0 < n) (odd : Odd m) (coprime : m.Coprime (2*n)) :
    Phase n (Filter.root n ^ m) := by
  have h := Complex.isPrimitiveRoot_exp (2*n) (by omega)
  have eq : Filter.root n = Complex.exp (2 * Real.pi * Complex.I / ↑(2*n : ℕ)) := by
    unfold Filter.root
    congr 1
    push_cast
    field_simp
  exact ⟨by rw [eq]; exact h.pow_of_coprime m coprime,
    by rw [← pow_mul, Nat.mul_comm m, pow_mul, Filter.root_half hn, odd.neg_one_pow],
    by rw [norm_pow, Filter.root_unit, one_pow]⟩

private theorem phase_cancel (good : Phase n u) (i : ℕ) :
    u ^ i * conj (u ^ i) = 1 := by
  rw [Complex.mul_conj, Complex.normSq_eq_norm_sq, norm_pow, good.unit]
  simp

private theorem phase_sum (good : Phase n u) {k l : ℕ} (hk : k < 2*n) (hl : l < 2*n)
    (even : (k+l)%2 = 0) :
    (∑ j : Fin n, (conj (u ^ j.val)) ^ k * (u ^ j.val) ^ l) =
      if k = l then (n : ℂ) else 0 := by
  let w := conj (u^k) * u^l
  have eq (i : ℕ) : (conj (u ^ i)) ^ k * (u ^ i) ^ l = w ^ i := by
    unfold w
    rw [mul_pow, ← map_pow, ← map_pow, ← pow_mul, ← pow_mul,
      Nat.mul_comm i k, ← pow_mul, ← pow_mul, Nat.mul_comm i l]
  simp only [eq]
  rw [Fin.sum_univ_eq_sum_range (fun i => w^i)]
  split
  · subst l
    have hw : w = 1 := (mul_comm _ _).trans (phase_cancel good _)
    simp [hw]
  · rename_i ne
    have different : w ≠ 1 := by
      intro same
      have h : u^k = u^l := by
        calc
          _ = u^k * w := by rw [same, mul_one]
          _ = _ := by unfold w; rw [← mul_assoc, phase_cancel good, one_mul]
      exact ne (good.primitive.pow_inj hk hl h)
    have power : w ^ n = 1 := by
      unfold w
      rw [mul_pow, ← map_pow, ← pow_mul, ← pow_mul, Nat.mul_comm k n, Nat.mul_comm l n,
        pow_mul, pow_mul, good.half, map_pow, map_neg, map_one, ← pow_add,
        (Nat.even_iff.mpr even).neg_one_pow]
    exact (mul_eq_zero.mp ((geom_sum_mul w n).trans (by rw [power, sub_self]))).resolve_right
      (sub_ne_zero.mpr different)

def signal (u : ℂ) (s : Finset (Fin n)) (f : Word n) : ℂ :=
  ∑ i ∈ s, (digit (f i) : ℂ) * u ^ i.val

def mixed (k l : ℕ) (x : ℂ) : ℂ := x ^ k * conj x ^ l

def site (u : ℂ) (j : Fin n) (s : Finset (Fin n)) (f : Word n) : ℂ :=
  signal u s f * conj (u ^ j.val)

theorem site_update (good : Phase n u) (j : Fin n) (f : Word n) (v : Letter) :
    site u j Finset.univ (Function.update f j v) =
      site u j (Finset.univ.erase j) f + digit v := by
  unfold site signal
  rw [← Finset.sum_erase_add _ _ (Finset.mem_univ j), Function.update_self, add_mul,
    mul_assoc (digit v : ℂ), phase_cancel good, mul_one]
  congr 2
  exact Finset.sum_congr rfl fun i hi => by
    rw [Function.update_of_ne (Finset.mem_erase.mp hi).1]

/-- The unnormalized moment of `|∑ cᵢuⁱ|²` at level `k` in (292). For `n = z + a + b`,
`weight_full` selects all signed words with `z` zeros, `a` ones and `b` twos. -/
def moment (n : ℕ) (u : ℂ) (z k a b : ℕ) : ℂ :=
  ∑ f : Word n, weight z Finset.univ f a b * mixed k k (signal u Finset.univ f)

theorem moment_zero (n : ℕ) (u : ℂ) (z a b : ℕ) :
    moment n u z 0 a b = base z a b := by
  simpa [moment, mixed] using base_eq n z a b

def expand (n : ℕ) (u : ℂ) (z k l d a b : ℕ) : ℂ :=
  ∑ j : Fin n, ∑ f : Word n, weight z Finset.univ f a b *
    (digit (f j) : ℂ)^d * mixed k l (site u j Finset.univ f)

theorem expand_zero (good : Phase n u) (z a b : ℕ) {k l : ℕ}
    (hk : k < 2*n) (hl : l < 2*n) (even : (k+l)%2 = 0) :
    expand n u z k l 0 a b = if k = l then n * moment n u z k a b else 0 := by
  have h (f : Word n) :
      (∑ j : Fin n, weight z Finset.univ f a b * (digit (f j) : ℂ)^0 *
          mixed k l (site u j Finset.univ f)) =
        weight z Finset.univ f a b * mixed k l (signal u Finset.univ f) *
          (if k = l then (n : ℂ) else 0) := by
    rw [← phase_sum good hk hl even, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [site, mixed, mixed, map_mul, starRingEnd_self_apply]
    ring
  rw [expand, Finset.sum_comm]
  simp only [h]
  split
  · subst l; rw [← Finset.sum_mul, mul_comm, moment]
  · simp

theorem expand_one (good : Phase n u) (z k a b : ℕ) :
    expand n u z k (k+1) 1 a b = moment n u z (k+1) a b := by
  rw [expand, Finset.sum_comm, moment]
  refine Finset.sum_congr rfl fun f _ => ?_
  have h (j : Fin n) :
      mixed k (k+1) (site u j Finset.univ f) =
        mixed k k (signal u Finset.univ f) * conj (signal u Finset.univ f) * u ^ j.val := by
    rw [site, mixed, mixed, map_mul, starRingEnd_self_apply, pow_succ, mul_pow, mul_pow]
    have unit := congrArg (fun x : ℂ => x^k) (phase_cancel good j.val)
    simp only [mul_pow, one_pow] at unit
    linear_combination
      (signal u Finset.univ f ^ k * conj (signal u Finset.univ f) ^ (k+1) * u ^ j.val) * unit
  have h' (j : Fin n) :
      weight z Finset.univ f a b * (digit (f j) : ℂ)^1 * mixed k (k+1) (site u j Finset.univ f) =
      weight z Finset.univ f a b * mixed k k (signal u Finset.univ f) * conj (signal u Finset.univ f) *
        ((digit (f j) : ℂ) * u ^ j.val) := by rw [h]; ring
  simp only [h', ← Finset.mul_sum]
  change _ * signal u Finset.univ f = _
  unfold mixed
  ring

end ProtogaLattice.Akita.Fresh24.Moments
