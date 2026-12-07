import ProtogaLattice.Foundations.Polynomials.Computation.MPoly
import ProtogaLattice.Foundations.Polynomials.Division

/-!
# Division by the generators `Z_rs`, executable

Paper: Figure 3's prover step (lines 662–668) and Proposition 1 (lines 477–491) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`; the spec is
`Foundations.Polynomials.Division`.

A monomial `Y^e ≠ 1` with least variable `r` is `Y_r Y_{s_1} ⋯ Y_{s_n}`, with every `s_t ≥ r`
(`monoVars e = r :: [s_1, …, s_n]`). Telescoping, with `Y_r Y_s = Z_rs + Y_r`,

`Y^e − Y_r = ∑_{t=1}^{n} Z_{r s_t} Y_{s_1} ⋯ Y_{s_{t−1}}` (`sum_telescope`, `sum_divMono`),

so `Y^e` reduces to `Y_r` with quotients of degree at most `|e| − 2`, and `1` reduces to itself.
`divQ P r s` collects these quotients over the terms of `P`, and `remCoeff P` the remainders, on
`Y_0, …, Y_{n−1}, Y_n = 1`. Then:

* `P = ∑_{r ≤ s} Z_rs K_rs + ∑_i c_i Y_i` with `K = divQ P` and `c = remCoeff P`, as
  `MvPolynomial`s (`quotPart_divQ_add`);
* if `P` lies in the vanishing ideal, the remainder is `0` and `P = ∑_{r ≤ s} Z_rs K_rs`
  (`quotPart_divQ`), as `Algebra.quotPart_divQ` says of the spec's `divQuot`;
* every term of `K_rs` has degree at most `deg P − 2` (`degree_divQ_le`).

The spec's `divQuot` is a choice, so no algorithm is provably equal to it entry by entry; what
Figure 3's verifier reads, `∑_{r ≤ s} Z_rs K_rs` and the degree bound, is equal.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Algebra

variable {R : Type*} [CommRing R] {n : ℕ}

/-- The variables of `Y^e` with multiplicity, in increasing order: `0` repeated `e_0` times, then
`1` repeated `e_1` times, and so on. -/
def monoVars (e : Mono n) : List (Fin n) :=
  (List.finRange n).flatMap fun i => List.replicate (e i) i

theorem prod_map_flatMap {α β M : Type*} [CommMonoid M] (f : α → List β) (g : β → M) :
    ∀ l : List α, ((l.flatMap f).map g).prod = (l.map fun a => ((f a).map g).prod).prod
  | [] => rfl
  | a :: l => by
    rw [List.flatMap_cons, List.map_append, List.prod_append, prod_map_flatMap f g l,
      List.map_cons, List.prod_cons]

theorem prod_monoVars (e : Mono n) :
    ((monoVars e).map fun i => (X i : MvPolynomial (Fin n) R)).prod = monomial e.toFs 1 := by
  rw [monoVars, prod_map_flatMap, monomial_eq, Finsupp.prod_fintype _ _ fun _ => pow_zero _,
    map_one, one_mul, Fin.prod_univ_def]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  rw [List.map_replicate, List.prod_replicate]
  rfl

omit [CommRing R] in
theorem length_monoVars (e : Mono n) : (monoVars e).length = ∑ i, e i := by
  rw [monoVars, List.length_flatMap, Fin.sum_univ_def]
  simp

omit [CommRing R] in
theorem pairwise_monoVars (e : Mono n) : (monoVars e).Pairwise (· ≤ ·) := by
  rw [monoVars, List.pairwise_flatMap]
  refine ⟨fun i _ => List.pairwise_replicate.mpr (Or.inr le_rfl), ?_⟩
  refine (List.pairwise_lt_finRange n).imp fun {a b} hab x hx y hy => ?_
  rw [List.eq_of_mem_replicate hx, List.eq_of_mem_replicate hy]
  exact hab.le

/-- The telescoping quotients of `Y_r ∏_{u ∈ l} Y_u − Y_r`: the pairs `(s, m)` with
`Y_r ∏_{u ∈ l} Y_u − Y_r = ∑ Z_rs Y^m`, for every `r`. -/
def telescope : List (Fin n) → List (Fin n × Mono n)
  | [] => []
  | s :: l => (s, 0) :: (telescope l).map fun p => (p.1, p.2 + Pi.single s 1)

theorem sum_telescope (r : Fin n) : ∀ l : List (Fin n),
    ((telescope l).map fun p => zPoly R r p.1 * monomial p.2.toFs (1 : R)).sum =
      X r * (l.map X).prod - X r
  | [] => by simp [telescope]
  | s :: l => by
    have ih := sum_telescope r l
    have h : ∀ p : Fin n × Mono n, zPoly R r p.1 * monomial (p.2 + Pi.single s 1).toFs (1 : R) =
        X s * (zPoly R r p.1 * monomial p.2.toFs 1) := fun p => by
      rw [Mono.toFs_add, Mono.toFs_single, monomial_add_single, pow_one]
      ring
    rw [telescope, List.map_cons, List.sum_cons, List.map_map]
    simp only [Function.comp_def, h]
    rw [List.sum_map_mul_left, ih, Mono.toFs_zero, ← C_apply, map_one, mul_one, List.map_cons,
      List.prod_cons, zPoly]
    ring

omit [CommRing R] in
theorem mem_telescope : ∀ {l : List (Fin n)} {p : Fin n × Mono n}, p ∈ telescope l →
    p.1 ∈ l ∧ ∑ i, p.2 i < l.length
  | [], p, h => by simp [telescope] at h
  | s :: l, p, h => by
    simp only [telescope, List.mem_cons, List.mem_map] at h
    rcases h with rfl | ⟨q, hq, rfl⟩
    · simp
    · obtain ⟨h1, h2⟩ := mem_telescope hq
      refine ⟨List.mem_cons_of_mem _ h1, ?_⟩
      simp only [Pi.add_apply, sum_add_distrib, Finset.sum_pi_single', mem_univ, ite_true,
        List.length_cons]
      omega

/-- The division of `Y^e`: the triples `(r, s, m)` with `Y^e − Y_ρ = ∑ Z_rs Y^m`, where `Y_ρ` is
the least variable of `e`, or `1` for `e = 0` (`remIdx`). -/
def divMono (e : Mono n) : List (Fin n × Fin n × Mono n) :=
  match monoVars e with
  | [] => []
  | r :: l => (telescope l).map fun p => (r, p.1, p.2)

/-- The remainder of `Y^e`: its least variable `ρ`, or `n` (`Y_n = 1`) for `e = 0`. -/
def remIdx (e : Mono n) : Fin (n + 1) :=
  match monoVars e with
  | [] => Fin.last n
  | r :: _ => r.castSucc

/-- `Y^e = ∑ Z_rs Y^m + Y_ρ` over `divMono e`. -/
theorem sum_divMono (e : Mono n) :
    ((divMono e).map fun q => zPoly R q.1 q.2.1 * monomial q.2.2.toFs (1 : R)).sum +
      yVar R n (remIdx e) = monomial e.toFs 1 := by
  rw [← prod_monoVars]
  rcases hv : monoVars e with _ | ⟨r, l⟩
  · simp [divMono, remIdx, hv]
  · simp only [divMono, remIdx, hv, List.map_map, Function.comp_def, yVar_castSucc,
      List.map_cons, List.prod_cons]
    rw [sum_telescope, sub_add_cancel]

omit [CommRing R] in
/-- Each quotient of `Y^e` has `r ≤ s` and degree at most `|e| − 2`. -/
theorem le_of_mem_divMono {e : Mono n} {q : Fin n × Fin n × Mono n} (hq : q ∈ divMono e) :
    q.1 ≤ q.2.1 ∧ ∑ i, q.2.2 i + 2 ≤ ∑ i, e i := by
  have hlen := length_monoVars e
  have hpair := pairwise_monoVars e
  rcases hv : monoVars e with _ | ⟨r, l⟩
  · simp [divMono, hv] at hq
  · simp only [divMono, hv, List.mem_map] at hq
    obtain ⟨p, hp, rfl⟩ := hq
    rw [hv] at hlen hpair
    obtain ⟨h1, h2⟩ := mem_telescope hp
    dsimp only
    refine ⟨List.rel_of_pairwise_cons hpair h1, ?_⟩
    simp only [List.length_cons] at hlen
    omega

/-- The quotient terms `(r, s, m, c)` of `P`: for each term `(e, c)`, those of `divMono e`
with the coefficient `c`. -/
def divTerms (P : MPoly R n) : List (Fin n × Fin n × Mono n × R) :=
  P.terms.flatMap fun t => (divMono t.1).map fun q => (q.1, q.2.1, q.2.2, t.2)

/-- The quotient `K_rs` of `P`: its quotient terms at `(r, s)`. -/
def divQ (P : MPoly R n) (r s : Fin n) : MPoly R n :=
  ⟨(divTerms P).filterMap fun q => if q.1 = r ∧ q.2.1 = s then some (q.2.2.1, q.2.2.2) else none⟩

/-- The remainder of `P` on `Y_0, …, Y_{n−1}, Y_n = 1`: coefficient `i` sums the terms whose
monomial reduces to `Y_i`. -/
def remCoeff (P : MPoly R n) (i : Fin (n + 1)) : R :=
  (P.terms.map fun t => if remIdx t.1 = i then t.2 else 0).sum

/-- A list of quotient terms with `r ≤ s`, regrouped by `(r, s)`: its quotient part is the sum of
its terms `Z_rs c Y^m`. -/
theorem quotPart_filterMap (L : List (Fin n × Fin n × Mono n × R)) (hL : ∀ q ∈ L, q.1 ≤ q.2.1) :
    quotPart (fun r s => (⟨L.filterMap fun q =>
      if q.1 = r ∧ q.2.1 = s then some (q.2.2.1, q.2.2.2) else none⟩ : MPoly R n).toMv) =
      (L.map fun q => zPoly R q.1 q.2.1 * monomial q.2.2.1.toFs q.2.2.2).sum := by
  classical
  induction L with
  | nil => simp [quotPart, MPoly.toMv]
  | cons q L ih =>
    have hK : (fun r s => (⟨(q :: L).filterMap fun q =>
        if q.1 = r ∧ q.2.1 = s then some (q.2.2.1, q.2.2.2) else none⟩ : MPoly R n).toMv) =
        (fun r s => if q.1 = r ∧ q.2.1 = s then monomial q.2.2.1.toFs q.2.2.2 else 0) +
          fun r s => (⟨L.filterMap fun q =>
            if q.1 = r ∧ q.2.1 = s then some (q.2.2.1, q.2.2.2) else none⟩ : MPoly R n).toMv := by
      funext r s
      rw [Pi.add_apply, Pi.add_apply, List.filterMap_cons]
      split_ifs
      · rw [MPoly.toMv_cons]
      · rw [zero_add]
    rw [hK, quotPart_add, ih fun q' hq' => hL q' (List.mem_cons_of_mem _ hq'), List.map_cons,
      List.sum_cons]
    congr 1
    simp only [quotPart]
    rw [Finset.sum_eq_single q.1 (fun r _ hr => Finset.sum_eq_zero fun s _ => by
        simp [Ne.symm hr]) (by simp),
      Finset.sum_eq_single q.2.1 (fun s _ hs => by simp [Ne.symm hs]) (by simp)]
    simp [hL q List.mem_cons_self]

theorem ofCoeff_add (c c' : Fin (n + 1) → R) : ofCoeff (c + c') = ofCoeff c + ofCoeff c' := by
  simp [ofCoeff, add_mul, sum_add_distrib]

theorem ofCoeff_ite (i : Fin (n + 1)) (a : R) :
    ofCoeff (fun j => if i = j then a else 0) = C a * yVar R n i := by
  simp only [ofCoeff, apply_ite C, map_zero, ite_mul, zero_mul, Finset.sum_ite_eq, mem_univ,
    ite_true]

/-- The division algorithm: `P = ∑_{r ≤ s} Z_rs K_rs + ∑_i c_i Y_i` with `K = divQ P` and
`c = remCoeff P`. -/
theorem quotPart_divQ_add (P : MPoly R n) :
    quotPart (fun r s => (divQ P r s).toMv) + ofCoeff (remCoeff P) = P.toMv := by
  have hL : ∀ q ∈ divTerms P, q.1 ≤ q.2.1 := fun q hq => by
    obtain ⟨t, -, hq⟩ := List.mem_flatMap.mp hq
    obtain ⟨q', hq', rfl⟩ := List.mem_map.mp hq
    exact (le_of_mem_divMono hq').1
  have hq : quotPart (fun r s => (divQ P r s).toMv) =
      ((divTerms P).map fun q => zPoly R q.1 q.2.1 * monomial q.2.2.1.toFs q.2.2.2).sum :=
    quotPart_filterMap _ hL
  rw [hq]
  clear hq
  obtain ⟨l⟩ := P
  induction l with
  | nil => simp [divTerms, remCoeff, MPoly.toMv, ofCoeff]
  | cons t l ih =>
    have hrem : remCoeff ⟨t :: l⟩ = (fun i => if remIdx t.1 = i then t.2 else 0) + remCoeff ⟨l⟩ :=
      funext fun i => by simp [remCoeff]
    have hterm : ((divMono t.1).map fun q => zPoly R q.1 q.2.1 * monomial q.2.2.toFs t.2).sum +
        C t.2 * yVar R n (remIdx t.1) = monomial t.1.toFs t.2 := by
      have h := congrArg (C t.2 * ·) (sum_divMono (R := R) t.1)
      simp only [mul_add, ← List.sum_map_mul_left, C_mul_monomial, mul_one] at h
      rw [← h]
      congr 2
      refine List.map_congr_left fun q _ => ?_
      rw [show monomial q.2.2.toFs t.2 = C t.2 * monomial q.2.2.toFs 1 by
        rw [C_mul_monomial, mul_one]]
      ring
    have hL' : ∀ q ∈ divTerms ⟨l⟩, q.1 ≤ q.2.1 := fun q hq =>
      hL q (List.mem_append_right _ hq)
    rw [hrem, ofCoeff_add, ofCoeff_ite, MPoly.toMv_cons, ← ih hL', ← hterm]
    simp only [divTerms, List.flatMap_cons, List.map_append, List.sum_append, List.map_map,
      Function.comp_def]
    ring

/-- An element of the ideal is the quotient part of its executable division:
`P = ∑_{r ≤ s} Z_rs K_rs` with `K = divQ P`, as `MvPolynomial`s. -/
theorem quotPart_divQ {P : MPoly R n} (hP : P.toMv ∈ vanishingIdeal R n) :
    quotPart (fun r s => (divQ P r s).toMv) = P.toMv := by
  have h := quotPart_divQ_add P
  have hrem : ofCoeff (remCoeff P) - ofCoeff 0 ∈ vanishingIdeal R n := by
    rw [ofCoeff_zero, sub_zero, ← add_sub_cancel_left (quotPart fun r s => (divQ P r s).toMv)
      (ofCoeff (remCoeff P)), h]
    exact sub_mem hP (quotPart_mem _)
  rw [ofCoeff_eq_of_sub_mem hrem, ofCoeff_zero, add_zero] at h
  exact h

omit [CommRing R] in
/-- Every term of `K_rs` has degree at most `deg P − 2`. -/
theorem degree_divQ_le (P : MPoly R n) (r s : Fin n) : (divQ P r s).degree ≤ P.degree - 2 := by
  rw [MPoly.degree_le_iff]
  intro t ht
  obtain ⟨q, hq, hqt⟩ := List.mem_filterMap.mp ht
  split_ifs at hqt
  cases hqt
  obtain ⟨t', ht', hq⟩ := List.mem_flatMap.mp hq
  obtain ⟨q', hq', rfl⟩ := List.mem_map.mp hq
  have h1 := (le_of_mem_divMono hq').2
  have h2 := MPoly.degree_le_iff.mp le_rfl t' ht'
  simp only at h1 ⊢
  omega

end ProtogaLattice.Exec
