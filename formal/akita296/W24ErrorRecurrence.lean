import W24ErrorPhase

namespace ProtogaLattice.Akita.Fresh24.Moments

open ComplexConjugate

variable {n : ℕ} {u : ℂ}

private theorem mixed_expand (x : ℂ) (y : ℤ) (w : ℂ) (k l d : ℕ) :
    w * (y : ℂ)^d * mixed k l (x+y) =
      ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1),
        (k.choose i : ℂ) * l.choose j *
          (w * (y : ℂ)^(k-i+(l-j)+d)) * mixed i j x := by
  rw [mixed, map_add, map_intCast, add_pow, add_pow, Finset.sum_mul]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  unfold mixed
  ring

private theorem sum_swap {α : Type} [Fintype α] (k l : ℕ) (g : α → ℕ → ℕ → ℂ) :
    (∑ t, ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1), g t i j) =
    ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1), ∑ t, g t i j := by
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_comm

private theorem mix_sum {α : Type} [Fintype α] (a b k : ℕ) (w : α → ℕ → ℕ → ℂ) (v : α → ℂ) :
    (∑ t, mix a b k (w t) * v t) = mix a b k (fun i j => ∑ t, w t i j * v t) := by
  unfold mix
  split_ifs <;> simp [add_mul, mul_assoc, Finset.sum_add_distrib, Finset.mul_sum]

/-- Sum over the omitted coordinate `r` after rotating the spectrum by `u⁻ʳ`.
The factor 1/5 cancels enumeration of the unused letter at that coordinate. -/
noncomputable def omitSite (n : ℕ) (u : ℂ) (z k l a b : ℕ) : ℂ :=
  ∑ r : Fin n, ∑ f : Word n, weight z (Finset.univ.erase r) f a b *
    (mixed k l (site u r (Finset.univ.erase r) f) / 5)

private theorem expand_site (good : Phase n u) (z k l d a b : ℕ) (r : Fin n) (f : Word n) :
    (∑ v : Letter, weight z Finset.univ (Function.update f r v) a b *
      (digit ((Function.update f r v) r) : ℂ)^d *
      mixed k l (site u r Finset.univ (Function.update f r v))) / 5 =
    ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1),
      (k.choose i : ℂ) * l.choose j *
      (mix a b (k-i+(l-j)+d) (weight z (Finset.univ.erase r) f) *
        (mixed i j (site u r (Finset.univ.erase r) f) / 5)) := by
  simp only [Function.update_self, site_update good, mixed_expand]
  rw [sum_swap k l, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.sum_mul, ← Finset.mul_sum, weighted_digit (Finset.mem_univ r)]
  ring

private theorem mix_all (z i j a b t : ℕ) (u : ℂ) :
    (∑ r : Fin n, ∑ f : Word n, mix a b t (weight z (Finset.univ.erase r) f) *
      (mixed i j (site u r (Finset.univ.erase r) f) / 5)) =
    mix a b t (omitSite n u z i j) := by
  simp_rw [mix_sum]
  unfold mix omitSite
  split_ifs <;> simp [Finset.sum_add_distrib, Finset.mul_sum]

/-- Binomial expansion of Akita (292) after distinguishing one coefficient.
At `d = 0`, summing the phases cancels unequal exponents of even total degree.
At `d = 1`, the distinguished letter contributes one factor of the full spectrum.
Both cases reduce to strictly lower total degree in `lower`. -/
theorem expansion (good : Phase n u) (z k l d a b : ℕ) :
    expand n u z k l d a b =
    ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1),
      (k.choose i : ℂ) * l.choose j * mix a b (k-i+(l-j)+d) (omitSite n u z i j) := by
  unfold expand
  have h (r : Fin n) := sum_update r (fun f => weight z Finset.univ f a b *
    (digit (f r) : ℂ)^d * mixed k l (site u r Finset.univ f))
  simp only [h, expand_site good]
  simp_rw [sum_swap k l (α := Word n)]
  rw [sum_swap k l]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  simp only [← Finset.mul_sum, mix_all]

def shifted (a b t : ℕ) (w : ℕ → ℕ → ℂ) : ℂ :=
  if t = 0 then 0 else mix a b t w

noncomputable def lower (n : ℕ) (u : ℂ) (z k l d a b : ℕ) : ℂ :=
  ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1),
    (k.choose i : ℂ) * l.choose j * shifted a b (k-i+(l-j)+d) (omitSite n u z i j)

theorem moment_succ (good : Phase n u) (z k a b : ℕ) :
    moment n u z (k+1) a b = lower n u z k (k+1) 1 a b := by
  rw [← expand_one good, expansion good]
  simp only [lower, shifted, Nat.succ_ne_zero, ↓reduceIte]

theorem omitSite_eq (good : Phase n u) (z a b : ℕ) {k l : ℕ}
    (hk : k < 2*n) (hl : l < 2*n) (even : (k+l)%2 = 0) :
    omitSite n u z k l a b =
      (if k = l then n * moment n u z k a b else 0) - lower n u z k l 0 a b := by
  rw [← expand_zero good z a b hk hl even, expansion good, eq_sub_iff_add_eq]
  let w := omitSite n u z k l a b
  have unique : w = ∑ i ∈ Finset.range (k+1), ∑ j ∈ Finset.range (l+1),
      if i = k then (if j = l then w else 0) else 0 := by
    simp [Finset.sum_ite_eq']
  change w + _ = _
  rw [unique, lower, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i hi => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j hj => ?_
  have iLe := Finset.mem_range.mp hi
  have jLe := Finset.mem_range.mp hj
  by_cases eq : k-i+(l-j) = 0
  · obtain ⟨rfl, rfl⟩ : i=k ∧ j=l := by omega
    simp [shifted, mix, w]
  · simp only [Nat.add_zero, shifted, ite_eq_right eq, add_eq_right]
    split_ifs <;> first | rfl | omega

end ProtogaLattice.Akita.Fresh24.Moments
