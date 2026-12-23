import ProtogaLattice.Foundations.Norms.Spectral

/-!
# Centred Euclidean norm of the full witness and its MSIS relation

`exactL2OpNorm` is the least natural bound on multiplication in the real norm before rounding.
`wholeVecL2Norm` takes the ceiling once across all coordinates.
-/

namespace ProtogaLattice.Math

open Finset Matrix

noncomputable def wholeVecL2Sq {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) : ℝ :=
  ∑ j : Fin m, negaL2Sq (w j)

noncomputable def wholeVecL2Real {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) : ℝ :=
  Real.sqrt (wholeVecL2Sq w)

noncomputable def wholeVecL2Norm {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) : ℕ :=
  Nat.ceil (wholeVecL2Real w)

theorem wholeVecL2Sq_nonneg {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    0 ≤ wholeVecL2Sq w :=
  Finset.sum_nonneg fun j _ => negaL2Sq_nonneg (w j)

theorem wholeVecL2Real_nonneg {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    0 ≤ wholeVecL2Real w :=
  Real.sqrt_nonneg _

theorem wholeVecL2Real_sq {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Real w ^ 2 = wholeVecL2Sq w :=
  Real.sq_sqrt (wholeVecL2Sq_nonneg w)

theorem wholeVecL2Sq_zero {m : ℕ} :
    wholeVecL2Sq (0 : Fin m → NegaQ Params.v1Modulus 64) = 0 := by
  simp [wholeVecL2Sq, negaL2Sq]

theorem wholeVecL2Real_zero {m : ℕ} :
    wholeVecL2Real (0 : Fin m → NegaQ Params.v1Modulus 64) = 0 := by
  simp [wholeVecL2Real, wholeVecL2Sq_zero]

theorem wholeVecL2Norm_zero {m : ℕ} :
    wholeVecL2Norm (0 : Fin m → NegaQ Params.v1Modulus 64) = 0 := by
  simp [wholeVecL2Norm, wholeVecL2Real_zero]

private theorem negaL2Sq_neg (x : NegaQ Params.v1Modulus 64) :
    negaL2Sq (-x) = negaL2Sq x := by
  unfold negaL2Sq
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [map_neg, Pi.neg_apply, valMinAbs_neg_v1, Int.cast_neg, neg_sq]

theorem wholeVecL2Sq_neg {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Sq (-w) = wholeVecL2Sq w := by
  unfold wholeVecL2Sq
  refine Finset.sum_congr rfl fun j _ => negaL2Sq_neg (w j)

theorem wholeVecL2Real_neg {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Real (-w) = wholeVecL2Real w := by
  simp [wholeVecL2Real, wholeVecL2Sq_neg]

theorem wholeVecL2Norm_neg {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Norm (-w) = wholeVecL2Norm w := by
  simp [wholeVecL2Norm, wholeVecL2Real_neg]

theorem wholeVecL2Real_add_le {m : ℕ} (u v : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Real (u + v) ≤ wholeVecL2Real u + wholeVecL2Real v := by
  unfold wholeVecL2Real
  refine Real.sqrt_le_iff.mpr ⟨add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _), ?_⟩
  have hcs_sq : (∑ j : Fin m, negaL2Norm (u j) * negaL2Norm (v j)) ^ 2 ≤
      wholeVecL2Sq u * wholeVecL2Sq v := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun j : Fin m => negaL2Norm (u j)) (fun j : Fin m => negaL2Norm (v j))
    simpa only [wholeVecL2Sq, negaL2Norm, Real.sq_sqrt (negaL2Sq_nonneg _)] using h
  have hcs : ∑ j : Fin m, negaL2Norm (u j) * negaL2Norm (v j) ≤
      Real.sqrt (wholeVecL2Sq u) * Real.sqrt (wholeVecL2Sq v) := by
    rw [← Real.sqrt_mul (wholeVecL2Sq_nonneg u)]
    exact Real.le_sqrt_of_sq_le hcs_sq
  have hterm : ∀ j : Fin m, negaL2Sq (u j + v j) ≤
      negaL2Sq (u j) + 2 * (negaL2Norm (u j) * negaL2Norm (v j)) + negaL2Sq (v j) := fun j => by
    have hadd := negaL2Norm_add_le (u j) (v j)
    have hsq := pow_le_pow_left₀ (negaL2Norm_nonneg _) hadd 2
    have h0 : negaL2Norm (u j + v j) ^ 2 = negaL2Sq (u j + v j) :=
      Real.sq_sqrt (negaL2Sq_nonneg _)
    have h1 : negaL2Norm (u j) ^ 2 = negaL2Sq (u j) := Real.sq_sqrt (negaL2Sq_nonneg _)
    have h2 : negaL2Norm (v j) ^ 2 = negaL2Sq (v j) := Real.sq_sqrt (negaL2Sq_nonneg _)
    nlinarith
  have hsum : wholeVecL2Sq (u + v) ≤
      wholeVecL2Sq u + 2 * (∑ j : Fin m, negaL2Norm (u j) * negaL2Norm (v j)) + wholeVecL2Sq v := by
    calc wholeVecL2Sq (u + v)
        ≤ ∑ j : Fin m, (negaL2Sq (u j) + 2 * (negaL2Norm (u j) * negaL2Norm (v j)) + negaL2Sq (v j)) :=
          Finset.sum_le_sum fun j _ => hterm j
      _ = wholeVecL2Sq u + 2 * (∑ j : Fin m, negaL2Norm (u j) * negaL2Norm (v j)) + wholeVecL2Sq v := by
          simp only [wholeVecL2Sq, Finset.sum_add_distrib, ← Finset.mul_sum]
  have hu_sq : Real.sqrt (wholeVecL2Sq u) ^ 2 = wholeVecL2Sq u :=
    Real.sq_sqrt (wholeVecL2Sq_nonneg u)
  have hv_sq : Real.sqrt (wholeVecL2Sq v) ^ 2 = wholeVecL2Sq v :=
    Real.sq_sqrt (wholeVecL2Sq_nonneg v)
  nlinarith

theorem wholeVecL2Real_sub_le {m : ℕ} (u v : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Real (u - v) ≤ wholeVecL2Real u + wholeVecL2Real v := by
  rw [sub_eq_add_neg, ← wholeVecL2Real_neg v]
  exact wholeVecL2Real_add_le u (-v)

theorem wholeVecL2Norm_add_le {m : ℕ} (u v : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Norm (u + v) ≤ wholeVecL2Norm u + wholeVecL2Norm v := by
  unfold wholeVecL2Norm
  refine Nat.ceil_le.mpr ?_
  calc wholeVecL2Real (u + v)
      ≤ wholeVecL2Real u + wholeVecL2Real v := wholeVecL2Real_add_le u v
    _ ≤ (Nat.ceil (wholeVecL2Real u) : ℝ) + (Nat.ceil (wholeVecL2Real v) : ℝ) :=
        add_le_add (Nat.le_ceil _) (Nat.le_ceil _)
    _ = ((Nat.ceil (wholeVecL2Real u) + Nat.ceil (wholeVecL2Real v) : ℕ) : ℝ) := by
        push_cast; rfl

theorem wholeVecL2Norm_sub_le {m : ℕ} (u v : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Norm (u - v) ≤ wholeVecL2Norm u + wholeVecL2Norm v := by
  rw [sub_eq_add_neg, ← wholeVecL2Norm_neg v]
  exact wholeVecL2Norm_add_le u (-v)

theorem wholeVecL2Sq_smul_le_of_spectral {m : ℕ} (c : Fin 64 → ℤ)
    (w : Fin m → NegaQ Params.v1Modulus 64) {Γ : ℝ} (hΓ : 0 ≤ Γ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ Γ) :
    wholeVecL2Sq (negaOfIntCoeffs (q := Params.v1Modulus) c • w) ≤ Γ ^ 2 * wholeVecL2Sq w := by
  calc wholeVecL2Sq (negaOfIntCoeffs (q := Params.v1Modulus) c • w)
      = ∑ j : Fin m, negaL2Sq (negaOfIntCoeffs (q := Params.v1Modulus) c * w j) := rfl
    _ ≤ ∑ j : Fin m, Γ ^ 2 * negaL2Sq (w j) := by
        refine Finset.sum_le_sum fun j _ => ?_
        have h := modular_spectral_l2_bound c (w j) hΓ hspec
        have hsq := pow_le_pow_left₀ (negaL2Norm_nonneg _) h 2
        simpa only [mul_pow, negaL2Norm, Real.sq_sqrt (negaL2Sq_nonneg _)] using hsq
    _ = Γ ^ 2 * wholeVecL2Sq w := by rw [← Finset.mul_sum]; rfl

theorem wholeVecL2Real_smul_le_of_spectral {m : ℕ} (c : Fin 64 → ℤ)
    (w : Fin m → NegaQ Params.v1Modulus 64) {Γ : ℝ} (hΓ : 0 ≤ Γ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ Γ) :
    wholeVecL2Real (negaOfIntCoeffs (q := Params.v1Modulus) c • w) ≤ Γ * wholeVecL2Real w := by
  unfold wholeVecL2Real
  refine Real.sqrt_le_iff.mpr ⟨mul_nonneg hΓ (Real.sqrt_nonneg _), ?_⟩
  rw [mul_pow, Real.sq_sqrt (wholeVecL2Sq_nonneg w)]
  exact wholeVecL2Sq_smul_le_of_spectral c w hΓ hspec

theorem wholeVecL2Norm_smul_le_of_spectral {m : ℕ} (c : Fin 64 → ℤ)
    (w : Fin m → NegaQ Params.v1Modulus 64) (Γ : ℕ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (Γ : ℝ)) :
    wholeVecL2Norm (negaOfIntCoeffs (q := Params.v1Modulus) c • w) ≤ Γ * wholeVecL2Norm w := by
  unfold wholeVecL2Norm
  refine Nat.ceil_le.mpr ?_
  calc wholeVecL2Real (negaOfIntCoeffs (q := Params.v1Modulus) c • w)
      ≤ (Γ : ℝ) * wholeVecL2Real w :=
        wholeVecL2Real_smul_le_of_spectral c w (Nat.cast_nonneg Γ) hspec
    _ ≤ (Γ : ℝ) * (Nat.ceil (wholeVecL2Real w) : ℝ) :=
        mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg Γ)
    _ = ((Γ * Nat.ceil (wholeVecL2Real w) : ℕ) : ℝ) := by push_cast; rfl

noncomputable def exactL2OpNorm (c : NegaQ Params.v1Modulus 64) : ℕ :=
  sInf {k : ℕ | ∀ x : NegaQ Params.v1Modulus 64, negaL2Norm (c * x) ≤ (k : ℝ) * negaL2Norm x}

private theorem exactL2OpNorm_set_nonempty (c : NegaQ Params.v1Modulus 64) :
    ({k : ℕ | ∀ x : NegaQ Params.v1Modulus 64,
      negaL2Norm (c * x) ≤ (k : ℝ) * negaL2Norm x}).Nonempty := by
  let cInt : Fin 64 → ℤ := fun j => (Nega.cf (ZMod Params.v1Modulus) 64 c j).valMinAbs
  refine ⟨64 * (Params.v1Modulus / 2), fun x => ?_⟩
  rw [← negaOfIntCoeffs_valMinAbs c]
  refine modular_spectral_l2_bound cInt x (by positivity) fun m => ?_
  exact spectral_exact_norm_le_bound cInt (Params.v1Modulus / 2)
    (fun _ => ZMod.natAbs_valMinAbs_le _) m

theorem exactL2OpNorm_mul_real_le (c x : NegaQ Params.v1Modulus 64) :
    negaL2Norm (c * x) ≤ (exactL2OpNorm c : ℝ) * negaL2Norm x :=
  Nat.sInf_mem (exactL2OpNorm_set_nonempty c) x

theorem exactL2OpNorm_le_of_spectral (c : Fin 64 → ℤ) (Γ : ℕ)
    (hspec : ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (Γ : ℝ)) :
    exactL2OpNorm (negaOfIntCoeffs (q := Params.v1Modulus) c) ≤ Γ :=
  Nat.sInf_le fun x => modular_spectral_l2_bound c x (Nat.cast_nonneg Γ) hspec

theorem wholeVecL2Real_smul_le {m : ℕ} (c : NegaQ Params.v1Modulus 64)
    (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Real (c • w) ≤ (exactL2OpNorm c : ℝ) * wholeVecL2Real w := by
  unfold wholeVecL2Real
  refine Real.sqrt_le_iff.mpr ⟨mul_nonneg (Nat.cast_nonneg _) (Real.sqrt_nonneg _), ?_⟩
  rw [mul_pow, Real.sq_sqrt (wholeVecL2Sq_nonneg w)]
  calc wholeVecL2Sq (c • w)
      = ∑ j : Fin m, negaL2Sq (c * w j) := rfl
    _ ≤ ∑ j : Fin m, (exactL2OpNorm c : ℝ) ^ 2 * negaL2Sq (w j) := by
        refine Finset.sum_le_sum fun j _ => ?_
        have h := pow_le_pow_left₀ (negaL2Norm_nonneg _) (exactL2OpNorm_mul_real_le c (w j)) 2
        simpa only [mul_pow, negaL2Norm, Real.sq_sqrt (negaL2Sq_nonneg _)] using h
    _ = (exactL2OpNorm c : ℝ) ^ 2 * wholeVecL2Sq w := by rw [← Finset.mul_sum]; rfl

theorem wholeVecL2Norm_smul_le {m : ℕ} (c : NegaQ Params.v1Modulus 64)
    (w : Fin m → NegaQ Params.v1Modulus 64) :
    wholeVecL2Norm (c • w) ≤ exactL2OpNorm c * wholeVecL2Norm w := by
  unfold wholeVecL2Norm
  refine Nat.ceil_le.mpr ?_
  calc wholeVecL2Real (c • w)
      ≤ (exactL2OpNorm c : ℝ) * wholeVecL2Real w := wholeVecL2Real_smul_le c w
    _ ≤ (exactL2OpNorm c : ℝ) * (Nat.ceil (wholeVecL2Real w) : ℝ) :=
        mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg _)
    _ = ((exactL2OpNorm c * Nat.ceil (wholeVecL2Real w) : ℕ) : ℝ) := by push_cast; rfl

theorem exactL2OpNorm_one_le : exactL2OpNorm 1 ≤ 1 :=
  Nat.sInf_le fun x => by simp

theorem exactL2OpNorm_add_le (a b : NegaQ Params.v1Modulus 64) :
    exactL2OpNorm (a + b) ≤ exactL2OpNorm a + exactL2OpNorm b :=
  Nat.sInf_le fun x => by
    calc negaL2Norm ((a + b) * x)
        = negaL2Norm (a * x + b * x) := by rw [add_mul]
      _ ≤ negaL2Norm (a * x) + negaL2Norm (b * x) := negaL2Norm_add_le _ _
      _ ≤ (exactL2OpNorm a : ℝ) * negaL2Norm x + (exactL2OpNorm b : ℝ) * negaL2Norm x :=
          add_le_add (exactL2OpNorm_mul_real_le a x) (exactL2OpNorm_mul_real_le b x)
      _ = ((exactL2OpNorm a + exactL2OpNorm b : ℕ) : ℝ) * negaL2Norm x := by push_cast; ring

theorem exactL2OpNorm_neg (a : NegaQ Params.v1Modulus 64) :
    exactL2OpNorm (-a) = exactL2OpNorm a := by
  unfold exactL2OpNorm
  congr 1
  ext k
  have hneg : ∀ x : NegaQ Params.v1Modulus 64, negaL2Norm ((-a) * x) = negaL2Norm (a * x) :=
    fun x => by rw [neg_mul]; simp only [negaL2Norm, negaL2Sq_neg]
  simp only [Set.mem_ofPred_eq, hneg]

theorem exactL2OpNorm_mul_le (a b : NegaQ Params.v1Modulus 64) :
    exactL2OpNorm (a * b) ≤ exactL2OpNorm a * exactL2OpNorm b :=
  Nat.sInf_le fun x => by
    calc negaL2Norm ((a * b) * x)
        = negaL2Norm (a * (b * x)) := by rw [mul_assoc]
      _ ≤ (exactL2OpNorm a : ℝ) * negaL2Norm (b * x) := exactL2OpNorm_mul_real_le a (b * x)
      _ ≤ (exactL2OpNorm a : ℝ) * ((exactL2OpNorm b : ℝ) * negaL2Norm x) :=
          mul_le_mul_of_nonneg_left (exactL2OpNorm_mul_real_le b x) (Nat.cast_nonneg _)
      _ = ((exactL2OpNorm a * exactL2OpNorm b : ℕ) : ℝ) * negaL2Norm x := by push_cast; ring

noncomputable def exactL2NormModel : NormModel (NegaQ Params.v1Modulus 64) where
  norm := euclideanNorm
  opNorm := exactL2OpNorm
  norm_zero := euclideanNormModel.norm_zero
  norm_neg := euclideanNormModel.norm_neg
  norm_add_le := euclideanNormModel.norm_add_le
  norm_mul_le c x := by
    unfold euclideanNorm
    refine Nat.ceil_le.mpr ?_
    calc negaL2Norm (c * x)
        ≤ (exactL2OpNorm c : ℝ) * negaL2Norm x := exactL2OpNorm_mul_real_le c x
      _ ≤ (exactL2OpNorm c : ℝ) * (Nat.ceil (negaL2Norm x) : ℝ) :=
          mul_le_mul_of_nonneg_left (Nat.le_ceil _) (Nat.cast_nonneg _)
      _ = ((exactL2OpNorm c * Nat.ceil (negaL2Norm x) : ℕ) : ℝ) := by push_cast; rfl
  opNorm_one_le := exactL2OpNorm_one_le
  opNorm_add_le := exactL2OpNorm_add_le
  opNorm_neg := exactL2OpNorm_neg
  opNorm_mul_le := exactL2OpNorm_mul_le

structure WholeVecNormModel (R : Type*) [Ring R] (m : ℕ) where
  vecNorm : (Fin m → R) → ℕ
  opNorm : R → ℕ
  vecNorm_zero : vecNorm 0 = 0
  vecNorm_neg (w : Fin m → R) : vecNorm (-w) = vecNorm w
  vecNorm_add_le (u v : Fin m → R) : vecNorm (u + v) ≤ vecNorm u + vecNorm v
  vecNorm_smul_le (c : R) (w : Fin m → R) : vecNorm (c • w) ≤ opNorm c * vecNorm w
  opNorm_one_le : opNorm 1 ≤ 1
  opNorm_add_le (a b : R) : opNorm (a + b) ≤ opNorm a + opNorm b
  opNorm_neg (a : R) : opNorm (-a) = opNorm a
  opNorm_mul_le (a b : R) : opNorm (a * b) ≤ opNorm a * opNorm b

noncomputable def wholeVecL2NormModel (m : ℕ) : WholeVecNormModel (NegaQ Params.v1Modulus 64) m where
  vecNorm := wholeVecL2Norm
  opNorm := exactL2OpNorm
  vecNorm_zero := wholeVecL2Norm_zero
  vecNorm_neg := wholeVecL2Norm_neg
  vecNorm_add_le := wholeVecL2Norm_add_le
  vecNorm_smul_le := wholeVecL2Norm_smul_le
  opNorm_one_le := exactL2OpNorm_one_le
  opNorm_add_le := exactL2OpNorm_add_le
  opNorm_neg := exactL2OpNorm_neg
  opNorm_mul_le := exactL2OpNorm_mul_le

theorem negaL2Norm_le_wholeVecL2Real {m : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64) (j : Fin m) :
    negaL2Norm (w j) ≤ wholeVecL2Real w :=
  Real.sqrt_le_sqrt (Finset.single_le_sum (fun i _ => negaL2Sq_nonneg (w i)) (Finset.mem_univ j))

theorem exactL2NormModel_vecNorm_le_of_wholeVecL2Real {m : ℕ}
    (w : Fin m → NegaQ Params.v1Modulus 64) {γ : ℝ} (hγ : wholeVecL2Real w ≤ γ) :
    exactL2NormModel.vecNorm w ≤ Nat.ceil γ := by
  rw [NormModel.vecNorm_le_iff]
  intro j
  exact Nat.ceil_le.mpr ((negaL2Norm_le_wholeVecL2Real w j).trans (hγ.trans (Nat.le_ceil γ)))

theorem exactL2NormModel_vecNorm_le_wholeVecL2Norm {m : ℕ}
    (w : Fin m → NegaQ Params.v1Modulus 64) :
    exactL2NormModel.vecNorm w ≤ wholeVecL2Norm w :=
  exactL2NormModel_vecNorm_le_of_wholeVecL2Real w le_rfl

theorem wholeVecL2Real_le_of_exactL2_vecNorm {m B : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64)
    (hw : exactL2NormModel.vecNorm w ≤ 8 * B) :
    wholeVecL2Real w ≤ Real.sqrt ((64 * m : ℕ) : ℝ) * (B : ℝ) := by
  have hsq : wholeVecL2Sq w ≤ ((64 * m : ℕ) : ℝ) * (B : ℝ) ^ 2 := by
    calc wholeVecL2Sq w
        = ∑ j : Fin m, negaL2Sq (w j) := rfl
      _ ≤ ∑ _j : Fin m, ((8 * B : ℕ) : ℝ) ^ 2 := by
          refine Finset.sum_le_sum fun j _ => ?_
          have hj : euclideanNorm (w j) ≤ 8 * B := (exactL2NormModel.norm_le_vecNorm w j).trans hw
          have hr : negaL2Norm (w j) ≤ ((8 * B : ℕ) : ℝ) :=
            (Nat.le_ceil _).trans (Nat.cast_le.mpr hj)
          have h2 := pow_le_pow_left₀ (negaL2Norm_nonneg _) hr 2
          simpa only [negaL2Norm, Real.sq_sqrt (negaL2Sq_nonneg _)] using h2
      _ = ((64 * m : ℕ) : ℝ) * (B : ℝ) ^ 2 := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
            Nat.cast_mul, Nat.cast_ofNat]
          ring
  unfold wholeVecL2Real
  refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  exact hsq

theorem wholeVecL2Real_le_of_support_coeff_bound {m B : ℕ}
    (w : Fin m → NegaQ Params.v1Modulus 64) (S : Finset (Fin m × Fin 64))
    (hsupp : ∀ j i, (j, i) ∉ S → Nega.cf (ZMod Params.v1Modulus) 64 (w j) i = 0)
    (hB : ∀ p ∈ S, (Nega.cf (ZMod Params.v1Modulus) 64 (w p.1) p.2).valMinAbs.natAbs ≤ B) :
    wholeVecL2Real w ≤ Real.sqrt (S.card : ℝ) * (B : ℝ) := by
  have hsq : wholeVecL2Sq w ≤ (S.card : ℝ) * (B : ℝ) ^ 2 := by
    have hflat : wholeVecL2Sq w =
        ∑ p : Fin m × Fin 64, ((Nega.cf (ZMod Params.v1Modulus) 64 (w p.1) p.2).valMinAbs : ℝ) ^ 2 := by
      rw [Fintype.sum_prod_type]
      rfl
    rw [hflat]
    have hsub : (∑ p : Fin m × Fin 64,
        ((Nega.cf (ZMod Params.v1Modulus) 64 (w p.1) p.2).valMinAbs : ℝ) ^ 2) =
        ∑ p ∈ S, ((Nega.cf (ZMod Params.v1Modulus) 64 (w p.1) p.2).valMinAbs : ℝ) ^ 2 := by
      symm
      refine Finset.sum_subset (Finset.subset_univ S) fun p _ hp => ?_
      rw [hsupp p.1 p.2 hp]
      simp
    rw [hsub]
    calc (∑ p ∈ S, ((Nega.cf (ZMod Params.v1Modulus) 64 (w p.1) p.2).valMinAbs : ℝ) ^ 2)
        ≤ ∑ _p ∈ S, (B : ℝ) ^ 2 := by
          refine Finset.sum_le_sum fun p hp => ?_
          rw [← sq_abs, ← Int.cast_abs, Int.abs_eq_natAbs, Int.cast_natCast]
          exact pow_le_pow_left₀ (by positivity) (Nat.cast_le.mpr (hB p hp)) 2
      _ = (S.card : ℝ) * (B : ℝ) ^ 2 := by simp [Finset.sum_const, nsmul_eq_mul]
  unfold wholeVecL2Real
  refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  exact hsq

theorem wholeVecL2Real_le_of_infNorm {m γ_inf : ℕ} (w : Fin m → NegaQ Params.v1Modulus 64)
    (hw : ∀ j i, (Nega.cf (ZMod Params.v1Modulus) 64 (w j) i).valMinAbs.natAbs ≤ γ_inf) :
    wholeVecL2Real w ≤ (γ_inf : ℝ) * Real.sqrt (64 * (m : ℝ)) := by
  have bound := wholeVecL2Real_le_of_support_coeff_bound (B := γ_inf) w univ
    (by simp) (fun p _ => hw p.1 p.2)
  simpa only [card_univ, Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, Nat.cast_ofNat,
    mul_comm] using bound

open Classical in

noncomputable def exactL2SpectralChallengeSet (Γ : ℕ) (S : Finset (Fin 64 → ℤ))
    (hbox : ∀ c ∈ S, ∀ i, |c i| ≤ 2)
    (hspec : ∀ c ∈ S, ∀ k : Fin 32, ‖spectral_exact c k‖ ≤ (Γ : ℝ)) :
    ChallengeSet exactL2NormModel where
  C := S.image (negaOfIntCoeffs (q := Params.v1Modulus))
  T := Γ
  opNorm_le := by
    intro r hr
    rcases Finset.mem_image.mp hr with ⟨c, hcS, rfl⟩
    exact exactL2OpNorm_le_of_spectral c Γ (hspec c hcS)
  isUnit_sub := by
    intro r₁ hr₁ r₂ hr₂ hne
    rcases Finset.mem_image.mp hr₁ with ⟨c₁, hc₁, rfl⟩
    rcases Finset.mem_image.mp hr₂ with ⟨c₂, hc₂, rfl⟩
    exact box2_difference_isUnit c₁ c₂ (hbox c₁ hc₁) (hbox c₂ hc₂) (fun h => hne (by rw [h]))

def IsWholeL2MSISSolution {κ m : ℕ} (A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64))
    (β : ℝ) (v : Fin m → NegaQ Params.v1Modulus 64) : Prop :=
  v ≠ 0 ∧ A *ᵥ v = 0 ∧ wholeVecL2Real v ≤ β

theorem wholeL2_binding_collision {κ m : ℕ}
    {A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64)} {γ : ℝ}
    {cm : Fin κ → NegaQ Params.v1Modulus 64} {x₁ x₂ : Fin m → NegaQ Params.v1Modulus 64}
    (h₁ : A *ᵥ x₁ = cm) (h₂ : A *ᵥ x₂ = cm)
    (hn₁ : wholeVecL2Real x₁ ≤ γ) (hn₂ : wholeVecL2Real x₂ ≤ γ) (hne : x₁ ≠ x₂) :
    IsWholeL2MSISSolution A (2 * γ) (x₁ - x₂) := by
  refine ⟨sub_ne_zero.mpr hne, by rw [mulVec_sub, h₁, h₂, sub_self], ?_⟩
  linarith [wholeVecL2Real_sub_le x₁ x₂]

theorem wholeL2_weakOpening_collision {κ m : ℕ}
    {A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64)}
    {Ch : ChallengeSet exactL2NormModel} {B : ℝ}
    {cm : Fin κ → NegaQ Params.v1Modulus 64}
    {c₁ c₁' c₂ c₂' : NegaQ Params.v1Modulus 64}
    (hc₁ : c₁ ∈ Ch.C) (hc₁' : c₁' ∈ Ch.C) (hc₂ : c₂ ∈ Ch.C) (hc₂' : c₂' ∈ Ch.C)
    {x₁ x₂ : Fin m → NegaQ Params.v1Modulus 64}
    (ho₁ : (c₁ - c₁') • cm = A *ᵥ x₁) (ho₂ : (c₂ - c₂') • cm = A *ᵥ x₂)
    (hn₁ : wholeVecL2Real x₁ ≤ B) (hn₂ : wholeVecL2Real x₂ ≤ B)
    (hne : (c₁ - c₁') • x₂ ≠ (c₂ - c₂') • x₁) :
    IsWholeL2MSISSolution A (4 * (Ch.T : ℝ) * B) ((c₁ - c₁') • x₂ - (c₂ - c₂') • x₁) := by
  refine ⟨sub_ne_zero.mpr hne, ?_, ?_⟩
  · rw [mulVec_sub, mulVec_smul, mulVec_smul, ← ho₁, ← ho₂, smul_smul, smul_smul, mul_comm, sub_self]
  · have hΔ₁ : (exactL2OpNorm (c₁ - c₁') : ℝ) ≤ 2 * (Ch.T : ℝ) := by
      exact_mod_cast Ch.opNorm_sub_le hc₁ hc₁'
    have hΔ₂ : (exactL2OpNorm (c₂ - c₂') : ℝ) ≤ 2 * (Ch.T : ℝ) := by
      exact_mod_cast Ch.opNorm_sub_le hc₂ hc₂'
    have hs₁ : wholeVecL2Real ((c₁ - c₁') • x₂) ≤ 2 * (Ch.T : ℝ) * B :=
      (wholeVecL2Real_smul_le _ _).trans
        (mul_le_mul hΔ₁ hn₂ (wholeVecL2Real_nonneg _) (by positivity))
    have hs₂ : wholeVecL2Real ((c₂ - c₂') • x₁) ≤ 2 * (Ch.T : ℝ) * B :=
      (wholeVecL2Real_smul_le _ _).trans
        (mul_le_mul hΔ₂ hn₁ (wholeVecL2Real_nonneg _) (by positivity))
    linarith [wholeVecL2Real_sub_le ((c₁ - c₁') • x₂) ((c₂ - c₂') • x₁)]

theorem wholeL2_affine_msis {κ m : ℕ}
    {A : Matrix (Fin κ) (Fin m) (NegaQ Params.v1Modulus 64)}
    {Ch : ChallengeSet exactL2NormModel} {γ : ℝ}
    {cm₀ cm₁ : Fin κ → NegaQ Params.v1Modulus 64}
    {c₁ c₂ c₃ : NegaQ Params.v1Modulus 64}
    (hc₁ : c₁ ∈ Ch.C) (hc₂ : c₂ ∈ Ch.C) (hc₃ : c₃ ∈ Ch.C)
    {w₁ w₂ w₃ : Fin m → NegaQ Params.v1Modulus 64}
    (ho₁ : A *ᵥ w₁ = cm₀ + c₁ • cm₁) (ho₂ : A *ᵥ w₂ = cm₀ + c₂ • cm₁) (ho₃ : A *ᵥ w₃ = cm₀ + c₃ • cm₁)
    (hn₁ : wholeVecL2Real w₁ ≤ γ) (hn₂ : wholeVecL2Real w₂ ≤ γ) (hn₃ : wholeVecL2Real w₃ ≤ γ)
    (hne : (c₃ - c₂) • w₁ + (c₁ - c₃) • w₂ + (c₂ - c₁) • w₃ ≠ 0) :
    IsWholeL2MSISSolution A (6 * (Ch.T : ℝ) * γ)
      ((c₃ - c₂) • w₁ + (c₁ - c₃) • w₂ + (c₂ - c₁) • w₃) := by
  refine ⟨hne, ?_, ?_⟩
  · rw [mulVec_add, mulVec_add, mulVec_smul, mulVec_smul, mulVec_smul, ho₁, ho₂, ho₃]
    funext i
    simp only [Pi.add_apply, Pi.smul_apply, Pi.zero_apply, smul_eq_mul]
    ring
  · have h32 : (exactL2OpNorm (c₃ - c₂) : ℝ) ≤ 2 * (Ch.T : ℝ) := by
      exact_mod_cast Ch.opNorm_sub_le hc₃ hc₂
    have h13 : (exactL2OpNorm (c₁ - c₃) : ℝ) ≤ 2 * (Ch.T : ℝ) := by
      exact_mod_cast Ch.opNorm_sub_le hc₁ hc₃
    have h21 : (exactL2OpNorm (c₂ - c₁) : ℝ) ≤ 2 * (Ch.T : ℝ) := by
      exact_mod_cast Ch.opNorm_sub_le hc₂ hc₁
    have s1 : wholeVecL2Real ((c₃ - c₂) • w₁) ≤ 2 * (Ch.T : ℝ) * γ :=
      (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h32 hn₁ (wholeVecL2Real_nonneg _) (by positivity))
    have s2 : wholeVecL2Real ((c₁ - c₃) • w₂) ≤ 2 * (Ch.T : ℝ) * γ :=
      (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h13 hn₂ (wholeVecL2Real_nonneg _) (by positivity))
    have s3 : wholeVecL2Real ((c₂ - c₁) • w₃) ≤ 2 * (Ch.T : ℝ) * γ :=
      (wholeVecL2Real_smul_le _ _).trans (mul_le_mul h21 hn₃ (wholeVecL2Real_nonneg _) (by positivity))
    have t1 := wholeVecL2Real_add_le ((c₃ - c₂) • w₁ + (c₁ - c₃) • w₂) ((c₂ - c₁) • w₃)
    have t2 := wholeVecL2Real_add_le ((c₃ - c₂) • w₁) ((c₁ - c₃) • w₂)
    linarith

end ProtogaLattice.Math
