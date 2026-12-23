import ProtogaLattice.Proofs.Accumulation.Hash.SecondRound
import ProtogaLattice.Proofs.Accumulation.Hash.PartialFold

/-!
# One round of each sum-check, without probability

Paper: ePrint 2025/753, Claim 6.7 (a round of the first sum-check) and the proof of Lemma 8.4
(a round of the second). Each is the textbook step: two polynomial functions of bounded degree
that differ agree at few challenges, so a false claim that passes the round check stays false
unless the challenge is one of them.

Here `p` is the prover's round function, `t` the true one, and `agreeSet p t` the round's bad set.
For a message of coefficients, `p` is `c ↦ (coeffPoly message).eval c` (`polyFn_coeffPoly`).

For every pair of functions:

* `card_agreeSet_le`, `density_agreeSet_le`: the bad set has at most `D` challenges, a share
  `D / |K|`, for round functions of degree at most `D`. `agreeSet_subset_zeros`,
  `agreeSet_eq_zeros`: it is inside the bad set of a draw of `Compression.Game.sumcheck`, and
  equal to it when the field has more than `D` elements.
* `round_sound`: a false claim that passes the round check gives a false next claim at every
  challenge outside the bad set. `round_back` is the same read from the next claim.
* `round_true`: a prover's round function equal to the true one passes the check exactly at the
  true claim, and its value at every challenge is the true next claim.

For the first sum-check with fixed families (`firstPartial`), for the first sum-check one level at
a time (`levelSummand`, where the next claim is of the folded families), and for the second
sum-check (`secondPartial`), each has the three statements: `card_…_agreeSet_le`,
`…_round_sound` (with `levelSummand_round_back`), and `…_round_true`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK

section Bad

variable {K : Type*} [Field K] [Fintype K] {D : ℕ} {p t : K → K} {claim truth : K}

omit [Field K] in
theorem agreeSet_self (p : K → K) : agreeSet p p = ∅ := by
  unfold agreeSet
  rw [ite_eq_left rfl]

omit [Field K] in
open Classical in
theorem mem_agreeSet (hne : p ≠ t) (c : K) : c ∈ agreeSet p t ↔ p c = t c := by
  unfold agreeSet
  rw [ite_eq_right hne, mem_filter]
  exact and_iff_right (mem_univ c)

/-- The bad set of a round of degree at most `D` has at most `D` challenges. -/
theorem card_agreeSet_le (hp : PolyFn D p) (ht : PolyFn D t) : #(agreeSet p t) ≤ D := by
  classical
  by_cases hne : p = t
  · rw [hne, agreeSet_self, card_empty]
    exact Nat.zero_le D
  · have h := hp.card_agree_le ht hne
    unfold agreeSet
    rw [ite_eq_right hne]
    convert h

/-- **One round of a sum-check.** If the claim before the round is false and the prover's round
function passes the round check, then at every challenge outside the bad set the next claim is
false. -/
theorem round_sound (hhalves : t 0 + t 1 = truth) (hcheck : p 0 + p 1 = claim)
    (hfalse : claim ≠ truth) {c : K} (hc : c ∉ agreeSet p t) : p c ≠ t c := by
  have hne : p ≠ t := fun h => hfalse (by rw [← hcheck, h, hhalves])
  exact fun h => hc ((mem_agreeSet hne c).mpr h)

/-- One round of a sum-check, read from the next claim: if it is true at a challenge outside the
bad set and the round check passes, the claim before the round is true. -/
theorem round_back (hhalves : t 0 + t 1 = truth) (hcheck : p 0 + p 1 = claim) {c : K}
    (hc : c ∉ agreeSet p t) (hnext : p c = t c) : claim = truth :=
  by_contra fun hfalse => round_sound hhalves hcheck hfalse hc hnext

omit [Fintype K] in
/-- A prover's round function equal to the true one passes the round check exactly at the true
claim, and the next claim is true at every challenge. -/
theorem round_true (hhalves : t 0 + t 1 = truth) (heq : p = t) :
    p 0 + p 1 = truth ∧ ∀ c, p c = t c :=
  ⟨heq ▸ hhalves, fun c => congrFun heq c⟩

end Bad

section Game

open ProtogaLattice.Compression.Lib Polynomial

variable {K : Type} [Field K] {D : ℕ} {p t : K → K}

/-- A message of `D + 1` coefficients is a round function of degree at most `D`. -/
theorem polyFn_coeffPoly (message : Fin (D + 1) → K) :
    PolyFn D fun c => (coeffPoly message).eval c :=
  ⟨coeffPoly message, coeffPoly_natDegree message, fun _ => rfl⟩

variable [Fintype K]

/-- The bad set of a round of degree at most `D` is a share of at most `D / |K|` of the
challenges. -/
theorem density_agreeSet_le (hp : PolyFn D p) (ht : PolyFn D t) :
    density (agreeSet p t) ≤ D / Fintype.card K :=
  div_le_div_of_nonneg_right (by exact_mod_cast card_agreeSet_le hp ht) (by positivity)

variable [DecidableEq K] {P Q : K[X]}

/-- The bad set of a round is inside the bad set of a draw of `Compression.Game.sumcheck`, the
roots of the difference of the two round polynomials. -/
theorem agreeSet_subset_zeros (P Q : K[X]) :
    agreeSet (fun c => P.eval c) (fun c => Q.eval c) ⊆ zeros (P - Q) := by
  intro c hc
  by_cases hfun : (fun c => P.eval c) = fun c => Q.eval c
  · rw [hfun, agreeSet_self] at hc
    exact absurd hc (notMem_empty c)
  · have hne : P - Q ≠ 0 := fun h => hfun (by rw [sub_eq_zero.mp h])
    rw [zeros, ite_eq_right hne, mem_filter]
    exact ⟨mem_univ c, by rw [eval_sub, (mem_agreeSet hfun c).mp hc, sub_self]⟩

/-- When the field has more than `D` elements, the bad set of a round of degree at most `D` is
the bad set of a draw of `Compression.Game.sumcheck`. -/
theorem agreeSet_eq_zeros (hP : P.natDegree ≤ D) (hQ : Q.natDegree ≤ D)
    (hK : D < Fintype.card K) :
    agreeSet (fun c => P.eval c) (fun c => Q.eval c) = zeros (P - Q) := by
  refine (agreeSet_subset_zeros P Q).antisymm fun c hc => ?_
  by_cases hne : P - Q = 0
  · rw [zeros, ite_eq_left hne] at hc
    exact absurd hc (notMem_empty c)
  · have hfun : (fun c => P.eval c) ≠ fun c => Q.eval c := fun h => hne
      (eq_zero_of_natDegree_lt_card_of_eval_eq_zero' (P - Q) univ
        (fun x _ => by rw [eval_sub, congrFun h x, sub_self])
        (((natDegree_sub_le P Q).trans (max_le hP hQ)).trans_lt (by rwa [card_univ])))
    rw [zeros, ite_eq_right hne, mem_filter, eval_sub, sub_eq_zero] at hc
    exact (mem_agreeSet hfun c).mpr hc.2

end Game

section First

variable {F K : Type*} [Field F] [Field K] [Algebra F K] [Fintype K] {m κ k ν lam d : ℕ}
  (S : EquationSystem F m κ k) (ω : K) {p : K → K} {claim : K}

section Fixed

variable (τ : Fin lam → K) (cs : (Fin lam → Bool) → Claim K m κ ν)
  (Ws : (Fin lam → Bool) → AccWitness K k ν) (pre : List K)

/-- A round of the first sum-check has at most `firstDegree ν m d` bad challenges. -/
theorem card_firstPartial_agreeSet_le (hd : S.degree ≤ d) (hp : PolyFn (firstDegree ν m d) p) :
    #(agreeSet p fun c => firstPartial S τ ω cs Ws (pre ++ [c])) ≤ firstDegree ν m d :=
  card_agreeSet_le hp (firstPartial_polyFn S τ ω cs Ws hd pre)

/-- A round of the first sum-check: a false claim that passes the round check gives a false next
claim at every challenge outside the bad set. -/
theorem firstPartial_round_sound (hlen : pre.length < lam) (hcheck : p 0 + p 1 = claim)
    (hfalse : claim ≠ firstPartial S τ ω cs Ws pre) {c : K}
    (hc : c ∉ agreeSet p fun c => firstPartial S τ ω cs Ws (pre ++ [c])) :
    p c ≠ firstPartial S τ ω cs Ws (pre ++ [c]) :=
  round_sound (firstPartial_halves S τ ω cs Ws hlen) hcheck hfalse hc

omit [Fintype K] in
/-- A round of the first sum-check with the true round function: the round check passes exactly
at the true claim, and the next claim is true at every challenge. -/
theorem firstPartial_round_true (hlen : pre.length < lam)
    (heq : p = fun c => firstPartial S τ ω cs Ws (pre ++ [c])) :
    p 0 + p 1 = firstPartial S τ ω cs Ws pre ∧
      ∀ c, p c = firstPartial S τ ω cs Ws (pre ++ [c]) :=
  round_true (firstPartial_halves S τ ω cs Ws hlen) heq

end Fixed

section Level

variable (f : (Fin (lam + 1) → Bool) → (Fin ν → Bool) → K)
  (w : (Fin (lam + 1) → Bool) → Fin k → K) (A : (Fin (lam + 1) → Bool) → Fin ν → K)
  (Bτ : (Fin (lam + 1) → Bool) → Fin m → K) (Bx : (Fin (lam + 1) → Bool) → Fin κ → K)
  (τ₀ : K) (τ : Fin lam → K)

/-- The first round of the first sum-check on any five families has at most `firstDegree ν m d`
bad challenges. -/
theorem card_levelSummand_agreeSet_le (hd : S.degree ≤ d) (hp : PolyFn (firstDegree ν m d) p) :
    #(agreeSet p (headRound (levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ)))) ≤
      firstDegree ν m d :=
  card_agreeSet_le hp ((headRound_polyFn (levelSummand_coordPolyFn S ω f w A Bτ Bx _)).mono
    (firstDegree_mono ν m hd))

/-- The first round of the first sum-check on any five families: a false claim of their sum that
passes the round check gives, at every challenge `c` outside the bad set, a false claim of
`eq(τ₀, c)` times the sum of the families folded by `c`. -/
theorem levelSummand_round_sound (hcheck : p 0 + p 1 = claim)
    (hfalse : claim ≠ ∑ i, levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ) (cube i)) {c : K}
    (hc : c ∉ agreeSet p (headRound (levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ)))) :
    p c ≠ (τ₀ * c + (1 - τ₀) * (1 - c)) *
      ∑ i, levelSummand S ω (foldHead c f) (foldHead c w) (foldHead c A) (foldHead c Bτ)
        (foldHead c Bx) τ (cube i) := by
  rw [← headRound_levelSummand]
  exact round_sound (headRound_halves _) hcheck hfalse hc

/-- The same round read from the folded families (ePrint 2025/753, proof of Lemma 6.6): if the
claim of the families folded by a challenge `c` outside the bad set is true and the round check
passes, the claim of the families before the fold is true. -/
theorem levelSummand_round_back (hcheck : p 0 + p 1 = claim) {c : K}
    (hc : c ∉ agreeSet p (headRound (levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ))))
    (hnext : p c = (τ₀ * c + (1 - τ₀) * (1 - c)) *
      ∑ i, levelSummand S ω (foldHead c f) (foldHead c w) (foldHead c A) (foldHead c Bτ)
        (foldHead c Bx) τ (cube i)) :
    claim = ∑ i, levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ) (cube i) :=
  by_contra fun hfalse => levelSummand_round_sound S ω f w A Bτ Bx τ₀ τ hcheck hfalse hc hnext

omit [Fintype K] in
/-- The first round of the first sum-check with the true round function: the round check passes
exactly at the sum of the families, and at every challenge `c` the next claim is `eq(τ₀, c)` times
the sum of the families folded by `c`. -/
theorem levelSummand_round_true
    (heq : p = headRound (levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ))) :
    p 0 + p 1 = ∑ i, levelSummand S ω f w A Bτ Bx (Fin.cons τ₀ τ) (cube i) ∧
      ∀ c, p c = (τ₀ * c + (1 - τ₀) * (1 - c)) *
        ∑ i, levelSummand S ω (foldHead c f) (foldHead c w) (foldHead c A) (foldHead c Bτ)
          (foldHead c Bx) τ (cube i) := by
  refine ⟨(round_true (headRound_halves _) heq).1, fun c => ?_⟩
  rw [heq, headRound_levelSummand]

end Level

end First

section Second

variable {K : Type*} [Field K] [Fintype K] {ν ρ : ℕ} (ξ : Fin ρ → K)
  (ζs : (Fin ρ → Bool) → Fin ν → K) (f : (Fin ν → Bool) → K) (pre : List K) {p : K → K}
  {claim : K}

/-- A round of the second sum-check has at most `2` bad challenges. -/
theorem card_secondPartial_agreeSet_le (hp : PolyFn 2 p) :
    #(agreeSet p fun c => secondPartial ξ ζs f (pre ++ [c])) ≤ 2 :=
  card_agreeSet_le hp (secondPartial_polyFn ξ ζs f pre)

/-- A round of the second sum-check: a false claim that passes the round check gives a false next
claim at every challenge outside the bad set. -/
theorem secondPartial_round_sound (hlen : pre.length < ν) (hcheck : p 0 + p 1 = claim)
    (hfalse : claim ≠ secondPartial ξ ζs f pre) {c : K}
    (hc : c ∉ agreeSet p fun c => secondPartial ξ ζs f (pre ++ [c])) :
    p c ≠ secondPartial ξ ζs f (pre ++ [c]) :=
  round_sound (secondPartial_halves ξ ζs f hlen) hcheck hfalse hc

omit [Fintype K] in
/-- A round of the second sum-check with the true round function: the round check passes exactly
at the true claim, and the next claim is true at every challenge. -/
theorem secondPartial_round_true (hlen : pre.length < ν)
    (heq : p = fun c => secondPartial ξ ζs f (pre ++ [c])) :
    p 0 + p 1 = secondPartial ξ ζs f pre ∧ ∀ c, p c = secondPartial ξ ζs f (pre ++ [c]) :=
  round_true (secondPartial_halves ξ ζs f hlen) heq

end Second

end ProtogaLattice.Protocols.HashAccumulation
