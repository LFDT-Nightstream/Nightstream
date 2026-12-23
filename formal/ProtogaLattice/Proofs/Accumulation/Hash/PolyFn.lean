import ProtogaLattice.Spec.Accumulation.Hash.PolyFn
import ProtogaLattice.Proofs.Compression.Lib.Density
import Mathlib.RingTheory.Polynomial.Basic
import Mathlib.RingTheory.MvPolynomial.Tower

/-!
# Polynomial functions of bounded degree: closure and the root count

* `PolyFn.mono`, `const`, `id`, `add`, `sub`, `neg`, `mul`, `const_mul`, `sum`, `prod`,
  `prod_le`: closure. Degrees add under a product.
* `PolyFn.comp_affine`: composition with `x ↦ a + b x` keeps the degree.
* `PolyFn.aeval`: a polynomial of total degree at most `d` in several variables, along a curve
  whose coordinates are polynomial functions of degree at most `1`, has degree at most `d`.
* `PolyFn.eq_of_agree`: two polynomial functions of degree at most `D` that agree on more than
  `D` points are equal. `PolyFn.card_agree_le`: over a finite field two different ones agree on at
  most `D` points. `PolyFn.density_agree_le` is the same as a share of the field, the form that
  `Compression.Game.DensityLe` asks of a draw's bad set.
* `roundPoly_natDegree_le`, `roundPoly_eval`: `roundPoly` has degree at most `D`, and the values
  of the function when it is a polynomial function. `PolyFn.agree_eq_zeros`: the points where two
  polynomial functions agree are the library's `zeros` of the difference of their polynomials, the
  bad set of `Compression.Game.sumcheck`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Polynomial Finset

section Closure

variable {K : Type*} [CommRing K] {D D' : ℕ} {g h : K → K}

namespace PolyFn

theorem mono (hg : PolyFn D g) (hD : D ≤ D') : PolyFn D' g :=
  let ⟨p, hp, he⟩ := hg
  ⟨p, hp.trans hD, he⟩

theorem const (D : ℕ) (a : K) : PolyFn D fun _ => a :=
  ⟨C a, (natDegree_C a).le.trans (Nat.zero_le D), fun _ => eval_C⟩

protected theorem id : PolyFn 1 fun x : K => x :=
  ⟨X, natDegree_X_le, fun _ => eval_X⟩

theorem add (hg : PolyFn D g) (hh : PolyFn D' h) : PolyFn (max D D') fun x => g x + h x := by
  obtain ⟨p, hp, hpe⟩ := hg
  obtain ⟨q, hq, hqe⟩ := hh
  exact ⟨p + q, (natDegree_add_le p q).trans (max_le_max hp hq), fun x => by
    rw [eval_add, hpe, hqe]⟩

theorem neg (hg : PolyFn D g) : PolyFn D fun x => -g x := by
  obtain ⟨p, hp, hpe⟩ := hg
  exact ⟨-p, (natDegree_neg p).le.trans hp, fun x => by rw [eval_neg, hpe]⟩

theorem sub (hg : PolyFn D g) (hh : PolyFn D' h) : PolyFn (max D D') fun x => g x - h x := by
  simpa only [sub_eq_add_neg] using hg.add hh.neg

/-- Degrees add under a product. -/
theorem mul (hg : PolyFn D g) (hh : PolyFn D' h) : PolyFn (D + D') fun x => g x * h x := by
  obtain ⟨p, hp, hpe⟩ := hg
  obtain ⟨q, hq, hqe⟩ := hh
  exact ⟨p * q, natDegree_mul_le.trans (Nat.add_le_add hp hq), fun x => by
    rw [eval_mul, hpe, hqe]⟩

theorem const_mul (a : K) (hg : PolyFn D g) : PolyFn D fun x => a * g x := by
  simpa only [Nat.zero_add] using (const 0 a).mul hg

theorem mul_const (a : K) (hg : PolyFn D g) : PolyFn D fun x => g x * a := by
  simpa only [Nat.add_zero] using hg.mul (const 0 a)

theorem sum {ι : Type*} (s : Finset ι) (g : ι → K → K) (hg : ∀ i ∈ s, PolyFn D (g i)) :
    PolyFn D fun x => ∑ i ∈ s, g i x := by
  choose! p hp hpe using hg
  refine ⟨∑ i ∈ s, p i, natDegree_sum_le_of_forall_le s p hp, fun x => ?_⟩
  rw [eval_finsetSum]
  exact sum_congr rfl fun i hi => hpe i hi x

/-- The degree of a product is at most the sum of the degrees. -/
theorem prod {ι : Type*} (s : Finset ι) (d : ι → ℕ) (g : ι → K → K)
    (hg : ∀ i ∈ s, PolyFn (d i) (g i)) : PolyFn (∑ i ∈ s, d i) fun x => ∏ i ∈ s, g i x := by
  choose! p hp hpe using hg
  refine ⟨∏ i ∈ s, p i, (natDegree_prod_le s p).trans (sum_le_sum hp), fun x => ?_⟩
  rw [eval_prod]
  exact prod_congr rfl fun i hi => hpe i hi x

/-- A product of `n` polynomial functions of degree at most `D` has degree at most `n * D`. -/
theorem prod_le {ι : Type*} (s : Finset ι) (g : ι → K → K) (hg : ∀ i ∈ s, PolyFn D (g i)) :
    PolyFn (#s * D) fun x => ∏ i ∈ s, g i x := by
  simpa only [sum_const, smul_eq_mul] using prod s (fun _ => D) g hg

/-- Composition with an affine map keeps the degree. -/
theorem comp_affine (a b : K) (hg : PolyFn D g) : PolyFn D fun x => g (a + b * x) := by
  obtain ⟨p, hp, hpe⟩ := hg
  refine ⟨p.comp (C a + C b * X), ?_, fun x => by simp [eval_comp, hpe]⟩
  refine natDegree_comp_le.trans ?_
  have h1 : (C a + C b * X).natDegree ≤ 1 :=
    (natDegree_add_le _ _).trans (max_le ((natDegree_C a).le.trans zero_le_one)
      (natDegree_C_mul_le _ _ |>.trans natDegree_X_le))
  calc p.natDegree * (C a + C b * X).natDegree ≤ D * 1 := Nat.mul_le_mul hp h1
    _ = D := Nat.mul_one D

/-- A polynomial of total degree at most `d`, along a curve whose coordinates are polynomial
functions of degree at most `1`, is a polynomial function of degree at most `d`. -/
protected theorem aeval {F σ : Type*} [CommSemiring F] [Algebra F K] {d : ℕ}
    (P : MvPolynomial σ F) (hP : P.totalDegree ≤ d) (g : σ → K → K) (hg : ∀ s, PolyFn 1 (g s)) :
    PolyFn d fun x => MvPolynomial.aeval (fun s => g s x) P := by
  choose q hq hqe using hg
  have hs : (MvPolynomial.map (algebraMap F K) P).support ⊆ P.support :=
    MvPolynomial.support_map_subset (algebraMap F K) P
  have hd : (MvPolynomial.map (algebraMap F K) P).totalDegree ≤ d := (Finset.sup_mono hs).trans hP
  refine ⟨MvPolynomial.aeval (R := K) q (MvPolynomial.map (algebraMap F K) P), ?_, fun x => ?_⟩
  · simpa only [Nat.mul_one] using
      MvPolynomial.aeval_natDegree_le (R := K) (MvPolynomial.map (algebraMap F K) P) hd q hq
  · have h := MvPolynomial.comp_aeval_apply (R := K) (Polynomial.aeval x : K[X] →ₐ[K] K) (f := q)
      (MvPolynomial.map (algebraMap F K) P)
    rw [coe_aeval_eq_eval] at h
    rw [h]
    have h2 := MvPolynomial.aeval_map_algebraMap (R := F) (A := K) (B := K)
      (fun s => (q s).eval x) P
    simpa only [coe_aeval_eq_eval, hqe] using h2

end PolyFn

theorem roundPoly_natDegree_le (D : ℕ) (g : K → K) : (roundPoly D g).natDegree ≤ D := by
  unfold roundPoly
  split
  · rename_i h
    exact h.choose_spec.1
  · simp

theorem roundPoly_eval (hg : PolyFn D g) (x : K) : (roundPoly D g).eval x = g x := by
  unfold roundPoly
  rw [dite_eq_left hg]
  exact hg.choose_spec.2 x

end Closure

section Roots

namespace PolyFn

variable {K : Type*} [Field K] {D : ℕ} {g h : K → K}

/-- Two polynomial functions of degree at most `D` that agree on more than `D` points are
equal. -/
theorem eq_of_agree (hg : PolyFn D g) (hh : PolyFn D h) (s : Finset K) (hs : D < #s)
    (heq : ∀ x ∈ s, g x = h x) : g = h := by
  obtain ⟨p, hp, hpe⟩ := hg
  obtain ⟨q, hq, hqe⟩ := hh
  have hz : p - q = 0 := by
    refine eq_zero_of_natDegree_lt_card_of_eval_eq_zero' (p - q) s (fun x hx => ?_) ?_
    · rw [eval_sub, hpe, hqe, heq x hx, sub_self]
    · exact ((natDegree_sub_le p q).trans (max_le hp hq)).trans_lt hs
  funext x
  rw [← hpe, ← hqe, sub_eq_zero.mp hz]

variable [Fintype K] [DecidableEq K]

/-- Over a finite field, two different polynomial functions of degree at most `D` agree on at
most `D` points. -/
theorem card_agree_le (hg : PolyFn D g) (hh : PolyFn D h) (hne : g ≠ h) :
    #{x | g x = h x} ≤ D := by
  by_contra hlt
  exact hne (hg.eq_of_agree hh _ (not_le.mp hlt) fun x hx => (mem_filter.mp hx).2)

end PolyFn

end Roots

section Game

open ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {D : ℕ} {g h : K → K}

/-- Two different polynomial functions of degree at most `D` agree on a share of at most
`D / |K|` of the field. -/
theorem PolyFn.density_agree_le (hg : PolyFn D g) (hh : PolyFn D h) (hne : g ≠ h) :
    density ({x | g x = h x} : Finset K) ≤ D / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast hg.card_agree_le hh hne) (by positivity)

/-- The points where two different polynomial functions agree are the roots of the difference of
their polynomials, the bad set of a draw of `Compression.Game.sumcheck`. -/
theorem PolyFn.agree_eq_zeros (hg : PolyFn D g) (hh : PolyFn D h) (hne : g ≠ h) :
    ({x | g x = h x} : Finset K) = zeros (roundPoly D g - roundPoly D h) := by
  have hp : roundPoly D g - roundPoly D h ≠ 0 := fun hz =>
    hne (funext fun x => by rw [← roundPoly_eval hg, ← roundPoly_eval hh, sub_eq_zero.mp hz])
  ext x
  unfold zeros
  rw [ite_eq_right hp]
  simp only [mem_filter, mem_univ, true_and, eval_sub, roundPoly_eval hg, roundPoly_eval hh,
    sub_eq_zero]

end Game

end ProtogaLattice.Protocols.HashAccumulation
