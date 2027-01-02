import ProtogaLattice.Proofs.Accumulation.Hash.EncodeWeights
import ProtogaLattice.Proofs.Folding.Range.Count

/-!
# A message and its interpolant's coefficients, tied at one random point

Paper: ePrint 2025/753, Definition 3.6. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2.

The library's Reed-Solomon encoder is systematic, so the product weights `powerWeight` belong to
the coefficients `c` of the interpolant and not to the message `w`
(`Proofs.Accumulation.Hash.EncodeWeights`, `productForm_ne_systematic`). With both `w` and `c`
committed, `w` is the systematic message of `c` when `w_j = p_c(g^j)` for `j < k`, where
`p_c = ∑_m c_m X^m`. Here `k = 2^κ`.

* `coeffPoly`, `sysMessage`: the polynomial of a coefficient vector, and its values on the first
  `k` points.
* `mleVal_sysMessage`: **the consistency form.** At any point `ρ` of `K^κ`,
  `mle(sysMessage g c)(ρ) = ∑_m c_m · powerWeight g ρ m`. `mleVal_sysMessage_embed` is the same at
  a point with coordinates in a subfield `E`, and `powerWeight_map` puts the weights in `E` when
  `g` is in `E`.
* `consistencyHolds`: the points `ρ` of `E^κ` at which one opening of `w` equals the linear form
  in `c`.
* `consistencyHolds_eq_univ`: completeness. When `w` is the systematic message of `c`, the
  equation holds at every point.
* `card_consistencyHolds_le`, `consistency_density_le`: soundness. When `w` is not the systematic
  message of `c`, the equation holds at no more than `κ · |E|^(κ−1)` points of `E^κ`, a fraction
  `κ / |E|`. The difference of the two tables has cells in `K` and the point is in `E`: its
  extension is a nonzero polynomial over `K` of degree at most 1 in each variable, and the image
  of `E` in `K` is the sampling set of `MvPolynomial.card_zeros_le_of_degreeOf_le`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset Polynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec

variable {K : Type*} [Field K] {k κ : ℕ}

/-- The polynomial `∑_m c_m X^m` of a coefficient vector. -/
noncomputable def coeffPoly (c : Fin k → K) : K[X] :=
  ∑ m : Fin k, C (c m) * X ^ (m : ℕ)

theorem coeff_coeffPoly (c : Fin k → K) (m : Fin k) : (coeffPoly c).coeff m = c m := by
  simp only [coeffPoly, finsetSum_coeff, coeff_C_mul_X_pow]
  rw [sum_eq_single m (fun i _ hi => ite_eq_right fun h => hi (Fin.ext h).symm)
    (fun h => absurd (mem_univ _) h), ite_eq_left rfl]

theorem degree_coeffPoly_lt (c : Fin k → K) : (coeffPoly c).degree < k :=
  (degree_sum_le _ _).trans_lt ((Finset.sup_lt_iff (WithBot.bot_lt_coe k)).mpr fun m _ =>
    (degree_C_mul_X_pow_le _ _).trans_lt (WithBot.coe_lt_coe.mpr m.isLt))

theorem eval_coeffPoly (c : Fin k → K) (y : K) :
    (coeffPoly c).eval y = ∑ m : Fin k, c m * y ^ (m : ℕ) := by
  simp [coeffPoly, eval_finsetSum]

/-- **The systematic message of a coefficient vector**: the values of `∑_m c_m X^m` on the first
`k` points `g^j`. -/
def sysMessage (g : K) (c : Fin k → K) : Fin k → K :=
  fun j => ∑ m : Fin k, c m * (g ^ (j : ℕ)) ^ (m : ℕ)

theorem sysMessage_apply (g : K) (c : Fin k → K) (j : Fin k) :
    sysMessage g c j = (coeffPoly c).eval (g ^ (j : ℕ)) :=
  (eval_coeffPoly c _).symm

theorem sum_coeffPoly_range (c : Fin k → K) (f : ℕ → K) :
    ∑ m ∈ range k, (coeffPoly c).coeff m * f m = ∑ m : Fin k, c m * f m := by
  rw [← Fin.sum_univ_eq_sum_range (fun m => (coeffPoly c).coeff m * f m) k]
  exact sum_congr rfl fun m _ => by rw [coeff_coeffPoly]

/-- **The consistency form.** The multilinear extension of the systematic message of `c`, at any
point `ρ`, is the linear form in `c` with the product weights. -/
theorem mleVal_sysMessage (g : K) (c : Fin (2 ^ κ) → K) (ρ : Fin κ → K) :
    mleVal (cubeWord κ (sysMessage g c)) ρ = ∑ m : Fin (2 ^ κ), c m * powerWeight g ρ m := by
  rw [show sysMessage g c = fun i : Fin (2 ^ κ) => (coeffPoly c).eval (g ^ (i : ℕ)) from
    funext (sysMessage_apply g c), mleVal_eval_geomPoints g (degree_coeffPoly_lt c) ρ,
    sum_coeffPoly_range]

variable {E : Type*} [Field E] [Algebra E K]

/-- A point of `E^κ` as a point of `K^κ`. -/
def embedPoint (ρ : Fin κ → E) : Fin κ → K :=
  fun a => algebraMap E K (ρ a)

/-- The consistency form at a point with coordinates in the subfield `E`. -/
theorem mleVal_sysMessage_embed (g : K) (c : Fin (2 ^ κ) → K) (ρ : Fin κ → E) :
    mleVal (cubeWord κ (sysMessage g c)) (embedPoint ρ) =
      ∑ m : Fin (2 ^ κ), c m * powerWeight g (embedPoint ρ) m :=
  mleVal_sysMessage g c (embedPoint ρ)

/-- With `g` in `E` the weights at a point of `E^κ` are in `E`. -/
theorem powerWeight_map (g : E) (ρ : Fin κ → E) (m : ℕ) :
    powerWeight (algebraMap E K g) (embedPoint ρ) m = algebraMap E K (powerWeight g ρ m) := by
  simp [powerWeight, embedPoint]

variable [Fintype E]

open Classical in
/-- The points of `E^κ` at which the opening of `w` equals the linear form in `c`. -/
noncomputable def consistencyHolds (g : K) (w c : Fin (2 ^ κ) → K) : Finset (Fin κ → E) :=
  univ.filter fun ρ =>
    mleVal (cubeWord κ w) (embedPoint ρ) = ∑ m : Fin (2 ^ κ), c m * powerWeight g (embedPoint ρ) m

/-- **Completeness of the consistency check**: on the systematic message of `c` the equation
holds at every point. -/
theorem consistencyHolds_eq_univ (g : K) (c : Fin (2 ^ κ) → K) :
    consistencyHolds (E := E) g (sysMessage g c) c = univ := by
  classical
  exact filter_true_of_mem fun ρ _ => mleVal_sysMessage_embed g c ρ

/-- **Soundness of the consistency check**: when `w` is not the systematic message of `c`, the
equation holds at no more than `κ · |E|^(κ−1)` points of `E^κ`. -/
theorem card_consistencyHolds_le {g : K} {w c : Fin (2 ^ κ) → K} (h : w ≠ sysMessage g c) :
    (consistencyHolds (E := E) g w c).card ≤ κ * Fintype.card E ^ (κ - 1) := by
  classical
  let d : (Fin κ → Bool) → K := fun b => cubeWord κ w b - cubeWord κ (sysMessage g c) b
  obtain ⟨j, hj⟩ := Function.ne_iff.mp h
  have hd : d ((binEquiv κ).symm j) ≠ 0 := by
    simp only [d, cubeWord_apply, Equiv.apply_symm_apply]
    exact sub_ne_zero.mpr hj
  have hne : Protocols.mle (K := K) (E := K) d ≠ 0 := fun h0 => hd (by
    have hx := eval_cube_mle (E := K) d ((binEquiv κ).symm j)
    rw [h0, map_zero, Algebra.algebraMap_self, RingHom.id_apply] at hx
    exact hx.symm)
  have hval : ∀ ρ : Fin κ → K, MvPolynomial.eval ρ (Protocols.mle (K := K) (E := K) d) =
      mleVal (cubeWord κ w) ρ - mleVal (cubeWord κ (sysMessage g c)) ρ := fun ρ => by
    rw [← mleVal_eq_eval_mle]
    simp only [mleVal, d, mul_sub, sum_sub_distrib]
  let S : Finset K := univ.map ⟨algebraMap E K, (algebraMap E K).injective⟩
  have hS : S.card = Fintype.card E := by rw [card_map, card_univ]
  have hz := MvPolynomial.card_zeros_le_of_degreeOf_le (sampling_field S) hne
    (degreeOf_mle_le d)
  rw [one_mul, hS] at hz
  refine le_trans (card_le_card_of_injOn (embedPoint (K := K)) (fun ρ hρ => ?_)
    fun ρ _ ρ' _ hρρ' => funext fun a => (algebraMap E K).injective (congrFun hρρ' a)) hz
  rw [mem_coe, consistencyHolds, mem_filter] at hρ
  rw [mem_coe, mem_filter, Fintype.mem_piFinset, hval, hρ.2, mleVal_sysMessage_embed, sub_self]
  exact ⟨fun a => mem_map.mpr ⟨ρ a, mem_univ _, rfl⟩, rfl⟩

/-- The soundness error of the consistency check: a fraction `κ / |E|` of the points. -/
theorem consistency_density_le {g : K} {w c : Fin (2 ^ κ) → K} (h : w ≠ sysMessage g c) :
    ((consistencyHolds (E := E) g w c).card : ℚ) / (Fintype.card E : ℚ) ^ κ ≤
      (κ : ℚ) / Fintype.card E := by
  have hE : (0 : ℚ) < Fintype.card E := by exact_mod_cast Fintype.card_pos
  have hcard : ((consistencyHolds (E := E) g w c).card : ℚ) ≤
      κ * (Fintype.card E : ℚ) ^ (κ - 1) := by exact_mod_cast card_consistencyHolds_le h
  rcases Nat.eq_zero_or_pos κ with rfl | hκ
  · have h0 : (consistencyHolds (E := E) g w c).card = 0 :=
      Nat.le_zero.mp (by simpa using card_consistencyHolds_le (E := E) h)
    simp [h0]
  · rw [div_le_div_iff₀ (by positivity) hE]
    calc ((consistencyHolds (E := E) g w c).card : ℚ) * Fintype.card E
        ≤ κ * (Fintype.card E : ℚ) ^ (κ - 1) * Fintype.card E :=
          mul_le_mul_of_nonneg_right hcard hE.le
      _ = κ * (Fintype.card E : ℚ) ^ κ := by
          rw [mul_assoc, ← pow_succ, Nat.sub_add_cancel hκ]

end ProtogaLattice.Protocols.HashAccumulation
