import ProtogaLattice.Proofs.Folding.Range.NC
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.LinearCombination

/-!
# DR-003: Π_NC's field claims as ring claims (the Neo embedding)

Decision records: `paper/decisions/DR-003-range-proof-embedding.md`, items 1 and 2, DR-012, and
`paper/decisions/DR-022-field-ring.md`. Paper: Appendix C.3, "Adapting the range proof to
ProtogaLattice" (line 1054) of `docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`,
and SuperNeo's Lemmas 5–6 and Theorems 8–10 (`docs/SuperNeo.pdf.md`, lines 543–635).

A ring element over `E` is written as a polynomial of degree below `D`, the degree of the modulus.

* `CtTwist E D` is a constant-term functional `ct` and a twist `tw` on `E[X]` with
  `ct(tw(c) · a) = ∑_{t<D} c_t a_t` for every `a` of degree below `D` (SuperNeo's Lemma 6). v1's
  instance is the one of `X^N + 1` (`negaCtTwist`, `Proofs.Folding.Range.Nega`).
* The coefficients are indexed by a layout `idx : {0,1}^{ℓ₀} ≃ Fin M` with `D ≤ M` slots. A ring
  element of degree below `D` has coefficient `0` in slots `D, …, M − 1`, so Π_NC runs on a
  zero-padded witness. v1 has `D = M = 64`, so `ℓ₀ = 6` and no slot is padded.
* `ct_tw_ringEval`, the evaluation form (SuperNeo's Theorem 10 with `B = F`). Let `w` be a vector
  of ring elements over `K` indexed by `{0,1}^{ℓ₁}`. The coefficient vector `cf(w)` (`cfVec`) is a
  field vector on `{0,1}^{ℓ₀+ℓ₁}`. Then `ct(tw(ê(r₀)) · ŷ) = cf(w)~(r₀, r₁)`, where
  `ŷ = ∑_j eq(r₁, j) w_j` is the ring-level evaluation (`ringEval`) and `ê(r₀)` is the vector
  `eq(r₀, idx⁻¹(·))` (`eqLo`).
* `ncRing_sound`: Π_NC run on `cf(w_i)`, where the prover sends ring elements `ŷ_i` and the
  verifier derives `y'_i = ct(tw(ê(r'_lo)) · ŷ_i)`. If every path accepts and the ring claims
  `ŷ_i = ∑_j eq(r'_hi, j) w_{i,j}` hold, every coefficient of every `w_{i,j}` is in
  `{−b+1, …, b−1}`.
-/

namespace ProtogaLattice.Protocols

open Polynomial Finset ProtogaLattice.RoK

/-- A constant-term identity for elements of degree below `D` over `E`:
`ct(tw(c) · a) = ∑_{t<D} c_t a_t` whenever `deg a < D` (SuperNeo's Lemma 6). -/
structure CtTwist (E : Type*) [CommRing E] (D : ℕ) where
  ct : E[X] → E
  tw : (ℕ → E) → E[X]
  ct_tw_mul : ∀ (c : ℕ → E) {a : E[X]}, a.natDegree < D →
    ct (tw c * a) = ∑ t ∈ range D, c t * a.coeff t

section Evaluation

variable {K E : Type*} [Field K] [Field E] [Algebra K E] {ℓ₀ ℓ₁ D M : ℕ}

/-- The coefficient vector `cf(w)` of a ring vector `w` indexed by `{0,1}^{ℓ₁}`, as Π_NC's field
witness on `{0,1}^{ℓ₀+ℓ₁}`: the point `(x_lo, x_hi)` names coefficient `idx(x_lo)` of `w(x_hi)`. -/
def cfVec (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (w : (Fin ℓ₁ → Bool) → K[X]) :
    (Fin (ℓ₀ + ℓ₁) → Bool) → K :=
  fun x => (w fun s => x (Fin.natAdd ℓ₀ s)).coeff (idx fun t => x (Fin.castAdd ℓ₁ t))

/-- The verifier's vector `c_t = eq(r_lo, idx⁻¹(t))` for `t < M`, and `0` beyond. -/
noncomputable def eqLo (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (r₀ : Fin ℓ₀ → E) : ℕ → E :=
  fun t => if h : t < M then eqVal (cube (idx.symm ⟨t, h⟩)) r₀ else 0

/-- The ring-level evaluation `ŷ = ∑_j eq(r_hi, j) w_j ∈ E[X]` of a ring vector over `K`. -/
noncomputable def ringEval (w : (Fin ℓ₁ → Bool) → K[X]) (r₁ : Fin ℓ₁ → E) : E[X] :=
  ∑ j, C (eqVal (cube j) r₁) * (w j).map (algebraMap K E)

theorem natDegree_ringEval_lt (hD : 1 ≤ D) {w : (Fin ℓ₁ → Bool) → K[X]}
    (hw : ∀ j, (w j).natDegree < D) (r₁ : Fin ℓ₁ → E) : (ringEval w r₁).natDegree < D :=
  lt_of_le_of_lt (natDegree_sum_le_of_forall_le _ _ fun j _ => natDegree_C_mul_le _ _ |>.trans
    (natDegree_map_le.trans (Nat.le_sub_one_of_lt (hw j)))) (by omega)

/-- Π_NC's evaluation of `cf(w)` at `(r₀, r₁)`, split over the coefficient bits `x₀` and the
position bits `x₁`. -/
theorem eval_mle_cfVec (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (w : (Fin ℓ₁ → Bool) → K[X])
    (r₀ : Fin ℓ₀ → E) (r₁ : Fin ℓ₁ → E) :
    MvPolynomial.eval (Fin.append r₀ r₁) (mle (cfVec idx w)) =
      ∑ x₀, ∑ x₁, eqVal (cube x₀) r₀ * eqVal (cube x₁) r₁ *
        algebraMap K E ((w x₁).coeff (idx x₀)) := by
  rw [eval_mle, ← (Fin.appendEquiv ℓ₀ ℓ₁).sum_comp, Fintype.sum_prod_type]
  refine sum_congr rfl fun x₀ _ => sum_congr rfl fun x₁ _ => ?_
  rw [show (Fin.appendEquiv ℓ₀ ℓ₁) (x₀, x₁) = Fin.append x₀ x₁ from rfl, Fin.prod_univ_add,
    eqVal_cube, eqVal_cube]
  simp only [cfVec, Fin.append_left, Fin.append_right]
  ring

/-- The evaluation form of the constant-term identity with a padded layout:
`ct(tw(ê(r₀)) · ŷ) = cf(w)~(r₀, r₁)` for ring elements of degree below `D ≤ M`. -/
theorem ct_tw_ringEval (ctw : CtTwist E D) (hD : 1 ≤ D) (hDM : D ≤ M)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {w : (Fin ℓ₁ → Bool) → K[X]} (hw : ∀ j, (w j).natDegree < D)
    (r₀ : Fin ℓ₀ → E) (r₁ : Fin ℓ₁ → E) :
    ctw.ct (ctw.tw (eqLo idx r₀) * ringEval w r₁) =
      MvPolynomial.eval (Fin.append r₀ r₁) (mle (cfVec idx w)) := by
  have hdeg := natDegree_ringEval_lt hD hw r₁
  have hlo : ∀ x₀ : Fin ℓ₀ → Bool, eqLo idx r₀ (idx x₀) = eqVal (cube x₀) r₀ := fun x₀ => by
    simp [eqLo]
  have hpad : ∑ t ∈ range D, eqLo idx r₀ t * (ringEval w r₁).coeff t =
      ∑ t ∈ range M, eqLo idx r₀ t * (ringEval w r₁).coeff t := by
    have hz : ∑ t ∈ Ico D M, eqLo idx r₀ t * (ringEval w r₁).coeff t = 0 :=
      sum_eq_zero fun t ht => by
        rw [coeff_eq_zero_of_natDegree_lt (hdeg.trans_le (mem_Ico.mp ht).1), mul_zero]
    rw [← sum_range_add_sum_Ico _ hDM, hz, add_zero]
  rw [ctw.ct_tw_mul _ hdeg, hpad, eval_mle_cfVec,
    sum_range fun t => eqLo idx r₀ t * (ringEval w r₁).coeff t, ← idx.sum_comp]
  refine sum_congr rfl fun x₀ _ => ?_
  simp only [hlo, ringEval, finsetSum_coeff, coeff_C_mul, coeff_map, mul_sum]
  exact sum_congr rfl fun x₁ _ => by ring

/-- Soundness of Π_NC on coefficient vectors with ring-valued answers, for any `CtTwist` and a
padded layout. As `ncRing_sound`, with `y'_i = ct(tw(ê(r'_lo)) · ŷ_i)`: if every path in
`S^{ℓ₀+ℓ₁} × S × S^{ℓ₀+ℓ₁}` accepts and the ring claims `ŷ_i = ∑_j eq(r'_hi, j) w_{i,j}` hold,
every coefficient of every `w_{i,j}` is one of `−b+1, …, b−1`. -/
theorem ncRing_sound (ctw : CtTwist E D) (hD : 1 ≤ D) (hDM : D ≤ M)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {k b : ℕ} {S : Finset E}
    (hb : 1 ≤ b) (hcard : 2 * b < S.card) (hk : k ≤ S.card)
    {w : Fin k → (Fin ℓ₁ → Bool) → K[X]} (hw : ∀ i j, (w i j).natDegree < D)
    (g : (Fin (ℓ₀ + ℓ₁) → E) → E → SumcheckProver E (ℓ₀ + ℓ₁))
    (yhat : (Fin (ℓ₀ + ℓ₁) → E) → E → (Fin (ℓ₀ + ℓ₁) → E) → Fin k → E[X])
    (h : ∀ α : Fin (ℓ₀ + ℓ₁) → E, (∀ j, α j ∈ S) → ∀ γ ∈ S, ∀ r : Fin (ℓ₀ + ℓ₁) → E,
      (∀ j, r j ∈ S) →
        ncAccepts b α γ ((g α γ).msgs r) r (fun i => ctw.ct (ctw.tw
          (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) * yhat α γ r i)) ∧
        ∀ i, yhat α γ r i = ringEval (w i) fun s => r (Fin.natAdd ℓ₀ s))
    (i : Fin k) (j : Fin ℓ₁ → Bool) (t : Fin M) :
    ∃ a ∈ Ioo (-(b : ℤ)) b, (w i j).coeff t = a := by
  have hnorm := nc_sound (com := fun _ : (Fin (ℓ₀ + ℓ₁) → Bool) → K => ()) (t := fun _ => ())
    (w := fun i => cfVec idx (w i)) hb hcard hk
    ⟨g, fun α γ r i => ctw.ct (ctw.tw (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) * yhat α γ r i)⟩
    fun α hα γ hγ r hr => by
      obtain ⟨hacc, hy⟩ := h α hα γ hγ r hr
      refine ⟨hacc, fun i => ⟨rfl, ?_⟩⟩
      show ctw.ct _ = _
      rw [hy i, ct_tw_ringEval ctw hD hDM idx (hw i), Fin.append_castAdd_natAdd]
  obtain ⟨a, ha, hx⟩ := (hnorm i).2 (Fin.append (idx.symm t) j)
  refine ⟨a, ha, ?_⟩
  simpa [cfVec, Fin.append_left, Fin.append_right] using hx

end Evaluation

end ProtogaLattice.Protocols
