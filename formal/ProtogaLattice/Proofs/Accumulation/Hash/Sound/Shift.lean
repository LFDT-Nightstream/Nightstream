import ProtogaLattice.Proofs.Accumulation.Hash.Step
import ProtogaLattice.Proofs.Transcript.Code.Distance
import ProtogaLattice.Proofs.Compression.Lib.Density

/-!
# The shift queries

Paper: ePrint 2025/753, Lemma 7.3 with no out-of-domain sample (`s = 0`), the bound
`ε_shift ≤ (1 − δ)^t`. The verifier draws `t` positions and takes the fold's symbol at each as a
claimed value of the new word. If the candidate codeword `u` differs from the fold `g` at more
than `e` of the `n` positions, all `t` positions land where the two agree with density at most
`((n − e − 1) / n)^t`.

* `shift_density`: for a fold with erasures, `g : ι → Option A`, and `Code.disagree`.
* `shift_density_word`: for a total fold and the Hamming distance.
* `shift_density_mlFold`: on the cube, in the verifier's terms: each claim `û(x_k) = ∑_i eq(γ, i)
  f_i(x_k)` of Construction 7.2 holds of `u`.

The paper's `(1 − δ)^t` is for more than `δ n` disagreements. Here they number at least `e + 1`,
which gives `(n − e − 1) / n` and not `(n − e) / n`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Compression.Lib

variable {ι : Type} [Fintype ι] [DecidableEq ι] {A : Type*} [DecidableEq A] {e : ℕ}

omit [DecidableEq ι] in
theorem card_agree_le_of_lt_card_disagree {g : ι → Option A} {u : ι → A}
    (hfar : e < #(disagree g u)) :
    #(univ.filter fun j => g j = some (u j)) ≤ Fintype.card ι - e - 1 := by
  have hsplit := card_filter_add_card_filter_not (s := (univ : Finset ι))
    fun j => g j = some (u j)
  rw [card_univ] at hsplit
  have hdis : #(univ.filter fun j => ¬ g j = some (u j)) = #(disagree g u) := rfl
  omega

/-- **The shift queries** (ePrint 2025/753, Lemma 7.3 at `s = 0`). If the candidate `u` is more
than `e` positions from the fold `g`, then `t` uniform positions all land where `g` has the
symbol of `u` with density at most `((n − e − 1) / n)^t`. -/
theorem shift_density {g : ι → Option A} {u : ι → A} (hfar : e < #(disagree g u)) (t : ℕ) :
    density (univ.filter fun xs : Fin t → ι => ∀ k, g (xs k) = some (u (xs k))) ≤
      (((Fintype.card ι - e - 1 : ℕ) : ℝ) / Fintype.card ι) ^ t := by
  have hset : (univ.filter fun xs : Fin t → ι => ∀ k, g (xs k) = some (u (xs k))) =
      univ.filter fun xs : Fin t → ι => ∀ k, xs k ∈ univ.filter fun j => g j = some (u j) := by
    ext xs
    simp
  rw [hset, density_pi_mem]
  refine pow_le_pow_left₀ (density_nonneg _) ?_ t
  exact div_le_div_of_nonneg_right (by exact_mod_cast card_agree_le_of_lt_card_disagree hfar)
    (by positivity)

/-- The shift queries for a total fold: if `u` is at Hamming distance more than `e` from `g`,
then `t` uniform positions all land where the two agree with density at most
`((n − e − 1) / n)^t`. -/
theorem shift_density_word {g u : ι → A} (hfar : e < hammingDist g u) (t : ℕ) :
    density (univ.filter fun xs : Fin t → ι => ∀ k, g (xs k) = u (xs k)) ≤
      (((Fintype.card ι - e - 1 : ℕ) : ℝ) / Fintype.card ι) ^ t := by
  have hdis : #(disagree (fun j => some (g j)) u) = hammingDist g u := by
    simp [disagree, hammingDist]
  have h := shift_density (g := fun j => some (g j)) (u := u) (hdis ▸ hfar) t
  simpa using h

/-- The shift queries in the verifier's terms (ePrint 2025/753, Construction 7.2): if the
candidate `u` is more than `e` positions from the fold of the words by `γ`, every claim
`û(x_k) = ∑_i eq(γ, i) f_i(x_k)` at `t` uniform points of the cube holds of `u` with density at
most `((2^ν − e − 1) / 2^ν)^t`. -/
theorem shift_density_mlFold {K : Type*} [Field K] [DecidableEq K] {ν lam : ℕ}
    {words : (Fin lam → Bool) → (Fin ν → Bool) → K} {γ : Fin lam → K} {u : (Fin ν → Bool) → K}
    (hfar : e < hammingDist (mlFold γ words) u) (t : ℕ) :
    density (univ.filter fun xs : Fin t → Fin ν → Bool =>
      ∀ k, mleVal u (cube (xs k)) = ∑ i, eqVal (cube i) γ * words i (xs k)) ≤
        (((2 ^ ν - e - 1 : ℕ) : ℝ) / (2 ^ ν : ℕ)) ^ t := by
  have h := shift_density_word hfar t
  rw [Fintype.card_pi_const, Fintype.card_bool] at h
  refine le_trans (density_mono fun xs hxs => ?_) h
  rw [mem_filter] at hxs ⊢
  refine ⟨mem_univ xs, fun k => ?_⟩
  have hk := hxs.2 k
  rw [mleVal_cube] at hk
  rw [hk]
  simp [mlFold]

end ProtogaLattice.Protocols.HashAccumulation
