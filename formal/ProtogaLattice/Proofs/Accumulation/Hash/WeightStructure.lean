import ProtogaLattice.Proofs.Accumulation.Hash.WeightTableCost
import ProtogaLattice.Foundations.Sumcheck.Count

/-!
# The structure of the weight tables: which of them a sum-check can replace

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 2.

A linear form `∑_m c_m · T(m)` in the coefficients can be a claim inside an argument when a
sum-check over the bits of `m` reduces it to one opening of `c` and one value that the verifier
computes without the table. Here `k = 2^κ` and `G_j = g^(2^j)`.

## The product weights

`T_ρ(m) = powerWeight g ρ m = ∏_a (1 − ρ_a + ρ_a · ∏_b G_(a+b)^(m_b))`. Each of the `κ` factors
is an affine combination of the constant table and one table that is a product over the bits of
`m`, and the table is the entrywise product of the factors.

* `powerWeight_not_bitProduct`: the table is not a product over the bits of `m`. For `κ ≥ 2` and
  `g` outside `0, 1, −1` there is a point `ρ` at which no functions `f_b` of one bit give
  `T_ρ(m) = ∏_b f_b(m_b)`. So it is not the table of an `eq` polynomial, or of any other product
  of one-variable factors.
* `mleVal_powerWeight_symm`: its multilinear extension is the symmetric form
  `T̃_ρ(r) = T̃_r(ρ) = ∑_j eq(ρ, j) · T_r(j)`, a sum over all `k` cells.
* `powerExt g ρ`: the polynomial `∏_a (1 − ρ_a + ρ_a · ∏_b (1 + (G_(a+b) − 1) X_b))` in the
  `κ` bits of `m`, for a point `ρ` of `ν` coordinates: `ν = κ` for the consistency form and
  `ν = log n` for the evaluation claim. It is the table on the cube (`eval_cube_powerExt`) and
  it has degree at most `ν` in each variable (`degreeOf_powerExt_le`).
* `sum_powerWeight_eq_cubeSum`, `degreeOf_powerSummand_le`, `powerForm_sumcheck_count`: the form
  `∑_m c_m · T_ρ(m)` is the sum over the cube of `c̃ · powerExt g ρ`, of degree at most `ν + 1`
  in each variable. A sum-check of a false value of the form, with challenges in a sampling set
  `S`, passes on at most `κ (ν + 1) |S|^(κ−1)` of the `|S|^κ` paths, and it ends in the opening
  `c̃(r)` and the value `powerExt g ρ` at `r`.
* `powerExtC`, `powerExtC_val`, `powerExtC_muls`: that value in
  `(ν + κ − 2) + ν · 2κ + (ν − 1)` multiplications for `κ, ν ≥ 1`, which at `κ = 21` is `942`
  for `ν = 21` and `1118` for `ν = 25` (`powerExt_muls_21`, `powerExt_muls_25`).

## The spot check's weights

`S(m) = ∑_i γ^i · x_i^m` is a sum of `t` tables that are each a product over the bits of `m`.

* `mleVal_spotTable`: its multilinear extension at `r` is `∑_i γ^i · powerWeight x_i r 1`,
  with `powerWeight x r 1 = ∏_b (1 − r_b + r_b · x^(2^b))`.
* `tableSummand`, `sum_eq_cubeSum_tableSummand`, `tableForm_sumcheck_count`: for any table `T`
  the form `∑_m c_m · T(m)` is the sum over the cube of `c̃ · T̃`, of degree at most 2 in each
  variable. A sum-check of a false value passes on at most `κ · 2 · |S|^(κ−1)` paths, and it
  ends in the opening `c̃(r)` and the value `T̃(r)`.
* `spotExtC`, `spotExtC_val`, `spotExtC_muls`: that value in `(t − 1) + t · (3κ − 1)`
  multiplications for `κ ≥ 1`, which is `8315` at `t = 132` and `8819` at `t = 140` with
  `κ = 21` (`spotExt_muls_132`, `spotExt_muls_140`).
-/

universe u

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset MvPolynomial ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec

variable {K : Type u} [Field K] {κ ν t : ℕ}

/-! ## The product weights are not a product over the bits -/

/-- **The table of the product weights is not a product over the bits of the exponent.** -/
theorem powerWeight_not_bitProduct {g : K} (h0 : g ≠ 0) (h1 : g ≠ 1) (hm1 : g ≠ -1) (κ : ℕ) :
    ∃ ρ : Fin (κ + 2) → K, ¬ ∃ f : Fin (κ + 2) → Bool → K,
      ∀ x : Fin (κ + 2) → Bool, powerWeight g ρ (binEquiv (κ + 2) x) = ∏ a, f a (x a) := by
  refine ⟨Fin.cons g fun _ => 0, fun ⟨f, hf⟩ => ?_⟩
  have hw : ∀ m : ℕ, powerWeight g (Fin.cons g fun _ => 0 : Fin (κ + 2) → K) m =
      1 - g + g * g ^ m := fun m => by
    simp [powerWeight, Fin.prod_univ_succ]
  have hbin : ∀ b₀ b₁ : Bool,
      (binEquiv (κ + 2) (Fin.cons b₀ (Fin.cons b₁ fun _ => false)) : ℕ) =
        (if b₀ then 1 else 0) + (if b₁ then 2 else 0) := fun b₀ b₁ => by
    rw [val_binEquiv]
    simp [Fin.sum_univ_succ]
  have hprod : ∀ b₀ b₁ : Bool,
      ∏ a, f a ((Fin.cons b₀ (Fin.cons b₁ fun _ => false) : Fin (κ + 2) → Bool) a) =
        f 0 b₀ * (f 1 b₁ * ∏ a : Fin κ, f a.succ.succ false) := fun b₀ b₁ => by
    simp [Fin.prod_univ_succ]
  have e := fun b₀ b₁ => (hw _).symm.trans ((hf (Fin.cons b₀ (Fin.cons b₁ fun _ => false))).trans
    (hprod b₀ b₁))
  have e00 := e false false
  have e10 := e true false
  have e01 := e false true
  have e11 := e true true
  simp only [hbin, ite_true, ite_false, Bool.false_eq_true, add_zero, zero_add, pow_zero,
    Nat.reduceAdd] at e00 e10 e01 e11
  have hcross : (1 - g + g * 1) * (1 - g + g * g ^ 3) =
      (1 - g + g * g ^ 1) * (1 - g + g * g ^ 2) := by
    rw [e00, e10, e01, e11]
    ring
  have hzero : g * (1 - g) * ((g - 1) ^ 2 * (g + 1)) = 0 := by
    linear_combination hcross
  exact mul_ne_zero (mul_ne_zero h0 (sub_ne_zero.mpr (Ne.symm h1)))
    (mul_ne_zero (pow_ne_zero 2 (sub_ne_zero.mpr h1))
      (fun h => hm1 (eq_neg_of_add_eq_zero_left h))) hzero

/-- **The extension of the table is the symmetric form**: the extension at `r` of the table at
`ρ` is the extension at `ρ` of the table at `r`. -/
theorem mleVal_powerWeight_symm (g : K) (ρ r : Fin κ → K) :
    mleVal (cubeWord κ fun m : Fin (2 ^ κ) => powerWeight g ρ m) r =
      mleVal (cubeWord κ fun m : Fin (2 ^ κ) => powerWeight g r m) ρ := by
  have key : ∀ ρ r : Fin κ → K,
      mleVal (cubeWord κ fun m : Fin (2 ^ κ) => powerWeight g ρ m) r =
        ∑ x : Fin κ → Bool, ∑ y : Fin κ → Bool, eqVal (cube x) r * eqVal (cube y) ρ *
          g ^ ((binEquiv κ x : ℕ) * (binEquiv κ y : ℕ)) := fun ρ r => by
    rw [mleVal]
    refine sum_congr rfl fun x _ => ?_
    rw [cubeWord_apply, ← mleVal_geomPowers, mleVal, mul_sum]
    refine sum_congr rfl fun y _ => ?_
    rw [cubeWord_apply, ← pow_mul, mul_comm (binEquiv κ y : ℕ), mul_assoc]
  rw [key ρ r, key r ρ, sum_comm]
  exact sum_congr rfl fun y _ => sum_congr rfl fun x _ => by
    rw [mul_comm (binEquiv κ x : ℕ), mul_comm (eqVal (cube x) r)]

/-! ## The polynomial of degree `ν` in each variable -/

/-- `∏_a (1 − ρ_a + ρ_a · ∏_b (1 + (g^(2^(a+b)) − 1) X_b))`: the product weights as a polynomial
in the bits of the exponent. -/
noncomputable def powerExt (g : K) (ρ : Fin ν → K) : MvPolynomial (Fin κ) K :=
  ∏ a : Fin ν, (C (1 - ρ a) + C (ρ a) *
    ∏ b : Fin κ, (1 + C (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * X b))

theorem eval_powerExt (g : K) (ρ : Fin ν → K) (r : Fin κ → K) :
    eval r (powerExt g ρ) =
      ∏ a : Fin ν,
        (1 - ρ a + ρ a * ∏ b : Fin κ, (1 + (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * r b)) := by
  simp [powerExt]

/-- **On the cube the polynomial is the table of the product weights.** -/
theorem eval_cube_powerExt (g : K) (ρ : Fin ν → K) (x : Fin κ → Bool) :
    eval (cube x) (powerExt g ρ) = powerWeight g ρ (binEquiv κ x) := by
  rw [eval_powerExt, powerWeight]
  refine prod_congr rfl fun a _ => ?_
  rw [val_binEquiv, mul_comm _ (2 ^ (a : ℕ)), pow_mul, ← prod_pow_eq_pow_sum]
  congr 2
  refine prod_congr rfl fun b _ => ?_
  cases hx : x b <;> simp [cube, hx, pow_add, pow_mul]

/-- The polynomial has degree at most `ν`, the number of coordinates of `ρ`, in each variable. -/
theorem degreeOf_powerExt_le (g : K) (ρ : Fin ν → K) (j : Fin κ) :
    (powerExt g ρ).degreeOf j ≤ ν := by
  classical
  have hlin : ∀ (e : K) (b : Fin κ),
      (1 + C e * X b : MvPolynomial (Fin κ) K).degreeOf j ≤ if j = b then 1 else 0 := fun e b =>
    (degreeOf_add_le _ _ _).trans (max_le (by rw [degreeOf_one]; exact Nat.zero_le _)
      ((degreeOf_C_mul_le _ _ _).trans (degreeOf_X j b).le))
  have hinner : ∀ a : Fin ν,
      (∏ b : Fin κ, (1 + C (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * X b :
        MvPolynomial (Fin κ) K)).degreeOf j ≤ 1 := fun a =>
    calc _ ≤ ∑ b : Fin κ, (1 + C (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * X b :
          MvPolynomial (Fin κ) K).degreeOf j := degreeOf_prod_le _ _ _
      _ ≤ ∑ b : Fin κ, if j = b then 1 else 0 := sum_le_sum fun b _ => hlin _ b
      _ = 1 := by simp
  have hfactor : ∀ a : Fin ν, (C (1 - ρ a) + C (ρ a) *
      ∏ b : Fin κ, (1 + C (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * X b) :
        MvPolynomial (Fin κ) K).degreeOf j ≤ 1 := fun a =>
    (degreeOf_add_le _ _ _).trans (max_le (by rw [degreeOf_C]; exact Nat.zero_le _)
      ((degreeOf_C_mul_le _ _ _).trans (hinner a)))
  calc (powerExt g ρ).degreeOf j ≤ ∑ a : Fin ν, (C (1 - ρ a) + C (ρ a) *
        ∏ b : Fin κ, (1 + C (g ^ 2 ^ ((a : ℕ) + (b : ℕ)) - 1) * X b) :
          MvPolynomial (Fin κ) K).degreeOf j := degreeOf_prod_le _ _ _
    _ ≤ ∑ _a : Fin ν, 1 := sum_le_sum fun a _ => hfactor a
    _ = ν := by simp

/-- The summand of the form on the cube: the extension of `c` times the polynomial. -/
noncomputable def powerSummand (g : K) (ρ : Fin ν → K) (c : Fin (2 ^ κ) → K) :
    MvPolynomial (Fin κ) K :=
  Protocols.mle (E := K) (cubeWord κ c) * powerExt g ρ

/-- At a point the summand is the opening of `c` times the polynomial's value. -/
theorem eval_powerSummand (g : K) (ρ : Fin ν → K) (c : Fin (2 ^ κ) → K) (r : Fin κ → K) :
    eval r (powerSummand g ρ c) = mleVal (cubeWord κ c) r * eval r (powerExt g ρ) := by
  rw [powerSummand, map_mul, ← mleVal_eq_eval_mle]

/-- **The form in the coefficients is a sum over the cube.** -/
theorem sum_powerWeight_eq_cubeSum (g : K) (ρ : Fin ν → K) (c : Fin (2 ^ κ) → K) :
    ∑ m : Fin (2 ^ κ), c m * powerWeight g ρ m = cubeSum (powerSummand g ρ c) := by
  rw [cubeSum, ← Equiv.sum_comp (binEquiv κ)]
  refine sum_congr rfl fun x _ => ?_
  rw [eval_powerSummand, mleVal_cube, cubeWord_apply, eval_cube_powerExt]

theorem degreeOf_powerSummand_le (g : K) (ρ : Fin ν → K) (c : Fin (2 ^ κ) → K) (j : Fin κ) :
    (powerSummand g ρ c).degreeOf j ≤ ν + 1 :=
  (degreeOf_mul_le _ _ _).trans (by
    have h1 := Protocols.degreeOf_mle_le (E := K) (cubeWord κ c) j
    have h2 := degreeOf_powerExt_le g ρ j
    omega)

open Classical in
/-- **The form as a claim inside a sum-check.** For a false value `v` of the form, every prover
passes the round checks with the output `c̃(r) · powerExt g ρ (r)` on at most
`κ (ν + 1) |S|^(κ−1)` of the paths `r` of `S^κ`. -/
theorem powerForm_sumcheck_count (g : K) (ρ : Fin ν → K) (c : Fin (2 ^ κ) → K) (S : Finset K)
    {v : K} (hv : v ≠ ∑ m : Fin (2 ^ κ), c m * powerWeight g ρ m) (P : SumcheckProver K κ) :
    #{r ∈ Fintype.piFinset (fun _ : Fin κ => S) |
      SumcheckPasses (ν + 1) (powerSummand g ρ c) v P r} ≤ κ * (ν + 1) * #S ^ (κ - 1) :=
  sumcheck_count (Protocols.sampling_field S) (degreeOf_powerSummand_le g ρ c)
    (by rwa [← sum_powerWeight_eq_cubeSum]) P

/-! ## A form with any table as a sum over the cube -/

/-- The summand of the form with the table `T`: the two multilinear extensions' product. -/
noncomputable def tableSummand (c T : Fin (2 ^ κ) → K) : MvPolynomial (Fin κ) K :=
  Protocols.mle (E := K) (cubeWord κ c) * Protocols.mle (E := K) (cubeWord κ T)

theorem eval_tableSummand (c T : Fin (2 ^ κ) → K) (r : Fin κ → K) :
    eval r (tableSummand c T) = mleVal (cubeWord κ c) r * mleVal (cubeWord κ T) r := by
  rw [tableSummand, map_mul, ← mleVal_eq_eval_mle, ← mleVal_eq_eval_mle]

theorem sum_eq_cubeSum_tableSummand (c T : Fin (2 ^ κ) → K) :
    ∑ m : Fin (2 ^ κ), c m * T m = cubeSum (tableSummand c T) := by
  rw [cubeSum, ← Equiv.sum_comp (binEquiv κ)]
  refine sum_congr rfl fun x _ => ?_
  rw [eval_tableSummand, mleVal_cube, mleVal_cube, cubeWord_apply, cubeWord_apply]

theorem degreeOf_tableSummand_le (c T : Fin (2 ^ κ) → K) (j : Fin κ) :
    (tableSummand c T).degreeOf j ≤ 2 :=
  (degreeOf_mul_le _ _ _).trans (by
    have h1 := Protocols.degreeOf_mle_le (E := K) (cubeWord κ c) j
    have h2 := Protocols.degreeOf_mle_le (E := K) (cubeWord κ T) j
    omega)

open Classical in
/-- **A form with any table as a claim inside a sum-check.** For a false value `v` of the form,
every prover passes the round checks with the output `c̃(r) · T̃(r)` on at most
`κ · 2 · |S|^(κ−1)` of the paths `r` of `S^κ`. -/
theorem tableForm_sumcheck_count (c T : Fin (2 ^ κ) → K) (S : Finset K) {v : K}
    (hv : v ≠ ∑ m : Fin (2 ^ κ), c m * T m) (P : SumcheckProver K κ) :
    #{r ∈ Fintype.piFinset (fun _ : Fin κ => S) |
      SumcheckPasses 2 (tableSummand c T) v P r} ≤ κ * 2 * #S ^ (κ - 1) :=
  sumcheck_count (Protocols.sampling_field S) (degreeOf_tableSummand_le c T)
    (by rwa [← sum_eq_cubeSum_tableSummand]) P

/-! ## The spot check's weights are a sum of products over the bits -/

/-- **The extension of the spot check's table**: a sum of `t` products of `κ` factors. -/
theorem mleVal_spotTable (γ : K) (x : Fin t → K) (r : Fin κ → K) :
    mleVal (cubeWord κ fun m : Fin (2 ^ κ) => ∑ i : Fin t, γ ^ (i : ℕ) * x i ^ (m : ℕ)) r =
      ∑ i : Fin t, γ ^ (i : ℕ) * powerWeight (x i) r 1 := by
  rw [show (cubeWord κ fun m : Fin (2 ^ κ) => ∑ i : Fin t, γ ^ (i : ℕ) * x i ^ (m : ℕ)) =
      fun b => ∑ i ∈ (univ : Finset (Fin t)), γ ^ (i : ℕ) *
        (cubeWord κ fun m : Fin (2 ^ κ) => (x i ^ (m : ℕ)) ^ 1) b from
    funext fun b => by simp only [cubeWord_apply, pow_one], mleVal_sum_mul]
  exact sum_congr rfl fun i _ => by rw [mleVal_geomPowers]

/-! ## The verifier's cost of the two values -/

/-- `∏_b (1 − r_b + r_b · x^(2^b))` for one point `x`. -/
def powerWeightOneC (r : List K) (x : K) : Counted K := do
  let G ← sqChainC r.length x
  let z ← zipMulC r G
  prodC (List.zipWith (fun a b => 1 - a + b) r z)

theorem powerWeightOneC_val (r : List K) (x : K) :
    (powerWeightOneC r x).val = weightEntry r (sqChain x r.length) 1 := by
  simp only [powerWeightOneC, Counted.bind_val, sqChainC_val, zipMulC_val, prodC_val]
  rw [weightEntry, ← zipWith_affine_step]
  simp only [pow_one]

theorem powerWeightOneC_muls (r : List K) (x : K) :
    (powerWeightOneC r x).muls = (r.length - 1) + r.length + (r.length - 1) := by
  simp only [powerWeightOneC, Counted.bind_muls, sqChainC_val, sqChainC_muls, zipMulC_val,
    zipMulC_muls, prodC_muls, List.length_zipWith, sqChain_length, min_self]
  omega

/-- `∑_i cs_i · ∏_b (1 − r_b + r_b · xs_i^(2^b))`. -/
def spotSumC (r : List K) : List K → List K → Counted K
  | c :: cs, x :: xs => do
      let p ← powerWeightOneC r x
      let e ← Counted.mul c p
      let rest ← spotSumC r cs xs
      pure (e + rest)
  | [], _ => pure 0
  | _ :: _, [] => pure 0

theorem spotSumC_val (r : List K) : ∀ cs xs : List K, (spotSumC r cs xs).val =
    (List.zipWith (fun c x => c * weightEntry r (sqChain x r.length) 1) cs xs).sum
  | [], _ => by simp [spotSumC]
  | _ :: _, [] => by simp [spotSumC]
  | c :: cs, x :: xs => by
      simp [spotSumC, spotSumC_val r cs xs, powerWeightOneC_val]

theorem spotSumC_muls (r : List K) : ∀ cs xs : List K, (spotSumC r cs xs).muls =
    min cs.length xs.length * ((r.length - 1) + r.length + (r.length - 1) + 1)
  | [], _ => by simp [spotSumC]
  | _ :: _, [] => by simp [spotSumC]
  | c :: cs, x :: xs => by
      simp only [spotSumC, Counted.bind_muls, Counted.mul_muls, Counted.pure_muls,
        spotSumC_muls r cs xs, powerWeightOneC_muls, List.length_cons, Nat.add_min_add_right]
      ring

/-- **The extension of the spot check's table at a point**, from the points and `γ`. -/
def spotExtC (γ : K) (r xs : List K) : Counted K := do
  let cs ← powersC γ xs.length 1
  spotSumC r cs xs

theorem spotExtC_val (γ : K) (r : Fin κ → K) (x : Fin t → K) :
    (spotExtC γ (List.ofFn r) (List.ofFn x)).val =
      ∑ i : Fin t, γ ^ (i : ℕ) * powerWeight (x i) r 1 := by
  simp only [spotExtC, Counted.bind_val, spotSumC_val, powersC_val, one_mul, List.length_ofFn]
  rw [← List.map_coe_finRange_eq_range, List.map_map, List.ofFn_eq_map (f := x),
    List.zipWith_map, List.zipWith_self, Fin.sum_univ_def]
  refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
  simp only [Function.comp, weightEntry_ofFn]

/-- **The count for the extension of the spot check's table**: `t − 1` multiplications for the
powers of `γ`, and for each point `κ − 1` squarings, `κ` products with the point, `κ − 1` for
the product of the factors and one for the power of `γ`. -/
theorem spotExtC_muls (γ : K) (r : Fin κ → K) (x : Fin t → K) :
    (spotExtC γ (List.ofFn r) (List.ofFn x)).muls =
      (t - 1) + t * ((κ - 1) + κ + (κ - 1) + 1) := by
  simp [spotExtC, spotSumC_muls, powersC_muls, powersC_val]

/-- One factor of `powerExt`: `1 − ρ_a + ρ_a · ∏_b (1 + (G_b − 1) r_b)`. -/
def extFactorC (r : List K) (ρa : K) (G : List K) : Counted K := do
  let d ← zipMulC (G.map (· - 1)) r
  let inner ← prodC (d.map (1 + ·))
  let e ← Counted.mul ρa inner
  pure (1 - ρa + e)

/-- The factors of `powerExt`, each from the bases one place further. -/
def extLoopC (r : List K) : List K → List K → Counted (List K)
  | ρa :: ρs, G => do
      let f ← extFactorC r ρa G
      let rest ← extLoopC r ρs G.tail
      pure (f :: rest)
  | [], _ => pure []

/-- **The polynomial `powerExt g ρ` at a point `r`.** -/
def powerExtC (g : K) (ρ r : List K) : Counted K := do
  let G ← sqChainC (ρ.length + r.length - 1) g
  let fs ← extLoopC r ρ G
  prodC fs

theorem zipWith_range_ofFn (f : ℕ → K) (r : Fin κ → K) {n : ℕ} (hn : κ ≤ n) :
    List.zipWith (· * ·) ((List.range n).map f) (List.ofFn r) =
      List.ofFn fun b : Fin κ => f b * r b :=
  List.ext_getElem (by simp [hn]) fun i h1 h2 => by simp

theorem extFactorC_val (h : ℕ → K) (r : Fin κ → K) (ρa : K) {n : ℕ} (hn : κ ≤ n) (s : ℕ) :
    (extFactorC (List.ofFn r) ρa ((List.range n).map fun j => h (s + j))).val =
      1 - ρa + ρa * ∏ b : Fin κ, (1 + (h (s + b) - 1) * r b) := by
  simp only [extFactorC, Counted.bind_val, Counted.pure_val, Counted.mul_val, zipMulC_val,
    prodC_val, List.map_map]
  rw [zipWith_range_ofFn _ r hn, List.map_ofFn, List.prod_ofFn]
  rfl

theorem tail_map_range {α : Type*} (h : ℕ → α) (s n : ℕ) :
    ((List.range n).map fun j => h (s + j)).tail =
      (List.range (n - 1)).map fun j => h (s + 1 + j) := by
  cases n with
  | zero => rfl
  | succ n =>
      rw [map_range_succ, List.tail_cons, Nat.add_sub_cancel]
      exact List.map_congr_left fun j _ => congrArg h (by omega)

/-- The factors that the loop computes, from the base `h (s + ·)`. -/
def extFactors (h : ℕ → K) (r : Fin κ → K) : ℕ → List K → List K
  | _, [] => []
  | s, ρa :: ρs =>
      (1 - ρa + ρa * ∏ b : Fin κ, (1 + (h (s + b) - 1) * r b)) :: extFactors h r (s + 1) ρs

theorem extLoopC_val (h : ℕ → K) (r : Fin κ → K) : ∀ (ρs : List K) (n s : ℕ),
    (ρs ≠ [] → ρs.length + κ ≤ n + 1) →
    (extLoopC (List.ofFn r) ρs ((List.range n).map fun j => h (s + j))).val =
      extFactors h r s ρs
  | [], _, _, _ => rfl
  | ρa :: ρs, n, s, hn => by
      have hκ : κ ≤ n := by
        have := hn (List.cons_ne_nil _ _)
        simp only [List.length_cons] at this
        omega
      have ih := extLoopC_val h r ρs (n - 1) (s + 1) fun hne => by
        have := hn (List.cons_ne_nil _ _)
        have hpos := List.length_pos_of_ne_nil hne
        simp only [List.length_cons] at this
        omega
      simp only [extLoopC, Counted.bind_val, Counted.pure_val, extFactorC_val h r ρa hκ s,
        tail_map_range, ih, extFactors]

theorem prod_extFactors (h : ℕ → K) (r : Fin κ → K) : ∀ {n : ℕ} (ρ : Fin n → K) (s : ℕ),
    (extFactors h r s (List.ofFn ρ)).prod =
      ∏ a : Fin n, (1 - ρ a + ρ a * ∏ b : Fin κ, (1 + (h (s + a + b) - 1) * r b))
  | 0, _, _ => by simp [extFactors]
  | n + 1, ρ, s => by
      rw [List.ofFn_succ, extFactors, List.prod_cons, prod_extFactors h r (fun i => ρ i.succ),
        Fin.prod_univ_succ]
      refine congrArg₂ (· * ·) (by simp) (prod_congr rfl fun a _ => ?_)
      simp only [Fin.val_succ, show s + 1 + (a : ℕ) = s + ((a : ℕ) + 1) by omega]

/-- The program computes `powerExt g ρ` at `r`. -/
theorem powerExtC_val (g : K) (ρ : Fin ν → K) (r : Fin κ → K) :
    (powerExtC g (List.ofFn ρ) (List.ofFn r)).val = eval r (powerExt g ρ) := by
  have hloop := extLoopC_val (fun j => g ^ 2 ^ j) r (List.ofFn ρ) (ν + κ - 1) 0 fun hne => by
    have hpos := List.length_pos_of_ne_nil hne
    simp only [List.length_ofFn] at hpos ⊢
    omega
  simp only [zero_add] at hloop
  simp only [powerExtC, Counted.bind_val, sqChainC_val, prodC_val, List.length_ofFn, sqChain,
    hloop, prod_extFactors, eval_powerExt, zero_add]

theorem extFactorC_muls (r : List K) (ρa : K) {G : List K} (hG : r.length ≤ G.length) :
    (extFactorC r ρa G).muls = r.length + (r.length - 1) + 1 := by
  simp only [extFactorC, Counted.bind_muls, Counted.pure_muls, Counted.mul_muls, zipMulC_val,
    zipMulC_muls, prodC_muls, List.length_map, List.length_zipWith, min_eq_right hG, add_zero]
  omega

theorem extLoopC_muls (r : List K) : ∀ (ρs G : List K),
    (ρs ≠ [] → ρs.length + r.length ≤ G.length + 1) →
    (extLoopC r ρs G).muls = ρs.length * (r.length + (r.length - 1) + 1)
  | [], _, _ => by simp [extLoopC]
  | ρa :: ρs, G, hn => by
      have hG : r.length ≤ G.length := by
        have := hn (List.cons_ne_nil _ _)
        simp only [List.length_cons] at this
        omega
      have ih := extLoopC_muls r ρs G.tail fun hne => by
        have := hn (List.cons_ne_nil _ _)
        have hpos := List.length_pos_of_ne_nil hne
        simp only [List.length_cons, List.length_tail] at this ⊢
        omega
      simp only [extLoopC, Counted.bind_muls, Counted.pure_muls, extFactorC_muls r ρa hG, ih,
        List.length_cons, add_zero]
      ring

theorem extLoopC_length (r : List K) : ∀ ρs G : List K,
    (extLoopC r ρs G).val.length = ρs.length
  | [], _ => rfl
  | ρa :: ρs, G => by
      simp only [extLoopC, Counted.bind_val, Counted.pure_val, List.length_cons,
        extLoopC_length r ρs G.tail]

/-- **The count for `powerExt g ρ` at a point**: `ν + κ − 2` squarings, `2κ` multiplications
for each of the `ν` factors, and `ν − 1` for their product. -/
theorem powerExtC_muls (g : K) (ρ : Fin ν → K) (r : Fin κ → K) :
    (powerExtC g (List.ofFn ρ) (List.ofFn r)).muls =
      (ν + κ - 1 - 1) + ν * (κ + (κ - 1) + 1) + (ν - 1) := by
  have hloop := extLoopC_muls (List.ofFn r) (List.ofFn ρ) (sqChain g (ν + κ - 1)) fun hne => by
    have hpos := List.length_pos_of_ne_nil hne
    simp only [List.length_ofFn, sqChain_length] at hpos ⊢
    omega
  simp only [List.length_ofFn] at hloop
  simp only [powerExtC, Counted.bind_muls, sqChainC_val, sqChainC_muls, prodC_muls,
    List.length_ofFn, hloop, extLoopC_length]
  ring

/-! ## The counts at `κ = 21` -/

theorem powerExt_muls_21 (g : K) (ρ r : Fin 21 → K) :
    (powerExtC g (List.ofFn ρ) (List.ofFn r)).muls = 942 := by
  rw [powerExtC_muls]

theorem powerExt_muls_25 (g : K) (α : Fin 25 → K) (r : Fin 21 → K) :
    (powerExtC g (List.ofFn α) (List.ofFn r)).muls = 1118 := by
  rw [powerExtC_muls]

theorem spotExt_muls_132 (γ : K) (r : Fin 21 → K) (x : Fin 132 → K) :
    (spotExtC γ (List.ofFn r) (List.ofFn x)).muls = 8315 := by
  rw [spotExtC_muls]

theorem spotExt_muls_140 (γ : K) (r : Fin 21 → K) (x : Fin 140 → K) :
    (spotExtC γ (List.ofFn r) (List.ofFn x)).muls = 8819 := by
  rw [spotExtC_muls]

end ProtogaLattice.Protocols.HashAccumulation
