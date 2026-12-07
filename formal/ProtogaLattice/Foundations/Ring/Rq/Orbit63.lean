import ProtogaLattice.Foundations.Ring.Rq.Evaluations

/-!
# Scaled dyadic evaluation orbits for prepared commitments

The Rust prover groups coefficients by exponent modulo four and samples each CRT half at
63 distinct scaled dyadic nodes. The generated interpolation weights recover the ring product, including
when a worker prepares only a prefix of the public key.
-/

namespace ProtogaLattice.Exec.Orbit63

open Finset Polynomial Params Prepared

abbrev F := Prepared.F

/-- Base and scale exponents of each quartet, in the Rust transform's storage order. -/
def exponents : ℕ → ℤ × ℤ
  | 0 => (0, 0) | 1 => (1, 0) | 2 => (-1, 31) | 3 => (2, 0)
  | 4 => (-2, 62) | 5 => (3, 1) | 6 => (-3, 94) | 7 => (4, -4)
  | 8 => (-4, 120) | 9 => (5, 0) | 10 => (-5, 155) | 11 => (6, -11)
  | 12 => (-6, 175) | 13 => (7, 2) | 14 => (-7, 219) | _ => (9, 8)

/-- Negative exponents start from the canonical inverse of two, as in Rust. -/
def dyadic : ℤ → F
  | .ofNat n => 2 ^ n
  | .negSucc n => ((v1Modulus / 2 + 1 : ℕ) : F) ^ (n + 1)

theorem dyadic_zpow (e : ℤ) : dyadic e = (2 : F) ^ e := by
  have h : ((v1Modulus / 2 + 1 : ℕ) : F) = (2 : F)⁻¹ := by
    apply eq_inv_of_mul_eq_one_left
    decide
  cases e <;> simp [dyadic, h]

/-- Rust's entry at residue-class index t is the scale times the ordinary power. -/
theorem power_weight (k s : ℤ) (t : ℕ) :
    dyadic (k * t + s) = dyadic s * dyadic k ^ t := by
  have h : (2 : F) ≠ 0 := by decide
  simp only [dyadic_zpow, zpow_add₀ h, zpow_mul, zpow_natCast, mul_comm]

def weightWord (g : Fin 16) (t : ℕ) : ℕ :=
  (dyadic ((exponents g.val).1 * t + (exponents g.val).2)).val

set_option maxRecDepth 100000 in
/-- The exact carry-free bound checked by the Rust constant-table constructor. -/
theorem weight_bound : ∀ (g : Fin 16) (r : Fin 4),
    ∑ j : Fin 8, weightWord g (4 * j.val + r.val) < 2 ^ 64 := by decide

theorem partial_dot_bound (g : Fin 16) (r : Fin 4) (x : Fin 8 → F) :
    ∑ j : Fin 8, (x j).val * weightWord g (4 * j.val + r.val) < 2 ^ 128 := by
  calc
    _ ≤ ∑ j : Fin 8, (2 ^ 64) * weightWord g (4 * j.val + r.val) := by
      apply sum_le_sum
      intro j _
      exact Nat.mul_le_mul_right _ (le_trans (x j).val_lt.le (by decide))
    _ = (2 ^ 64) * ∑ j : Fin 8, weightWord g (4 * j.val + r.val) := by rw [mul_sum]
    _ < (2 ^ 64) * 2 ^ 64 := Nat.mul_lt_mul_of_pos_left (k := 2 ^ 64) (n := ∑ j : Fin 8, weightWord g (4 * j.val + r.val)) (m := 2 ^ 64) (weight_bound g r) (by decide)
    _ = _ := by decide

def groupBase (i : ℕ) : F := dyadic (exponents (i / 4)).1
def scale (j : Fin 63) : F := dyadic (exponents (j.val / 4)).2

def base (i : ℕ) : F :=
  let x := groupBase i
  match i % 4 with
  | 0 => x
  | 1 => toZ crtR * x
  | 2 => -x
  | _ => -(toZ crtR * x)

def orbitNode (i : Fin 63) : F := base i.val

set_option maxRecDepth 100000 in
theorem orbitNode_inj : Function.Injective orbitNode := by
  decide

noncomputable def orbitDenominator (j : Fin 63) : F :=
  ∏ i ∈ univ.erase j, (orbitNode j - orbitNode i)

noncomputable def orbitWeight (k : ℕ) (j : Fin 63) : F :=
  (Lagrange.nodal (univ.erase j) orbitNode).coeff k * (orbitDenominator j)⁻¹

noncomputable def orbitInterpolate {ι : Type*} (s : Finset ι) (x y : ι → ℕ → F) (k : ℕ) : F :=
  ∑ j : Fin 63, (∑ c ∈ s, (poly (x c)).eval (orbitNode j) * (poly (y c)).eval (orbitNode j)) * orbitWeight k j

theorem orbitInterpolate_eq {ι : Type*} (s : Finset ι) (x y : ι → ℕ → F) (k : ℕ) :
    orbitInterpolate s x y k = ∑ c ∈ s, convN 32 (x c) (y c) k := by
  simpa only [orbitInterpolate, orbitWeight, orbitDenominator] using
    interpolate_nodes_eq orbitNode orbitNode_inj s x y k

noncomputable def orbitVanishing (n : ℕ) : F[X] := ∏ i ∈ range n, (X - C (base i))

theorem vanishing_zero : orbitVanishing 0 = 1 := by simp [orbitVanishing]

theorem vanishing_step (n : ℕ) : orbitVanishing (n + 1) = (X - C (base n)) * orbitVanishing n := by
  simp [orbitVanishing, prod_range_succ, mul_comm]

theorem vanishing_step_zero (n : ℕ) :
    (orbitVanishing (n + 1)).coeff 0 = -(base n) * (orbitVanishing n).coeff 0 := by
  rw [vanishing_step, sub_mul, coeff_sub, coeff_X_mul_zero, coeff_C_mul]
  ring

theorem vanishing_step_succ (n k : ℕ) :
    (orbitVanishing (n + 1)).coeff (k + 1) = (orbitVanishing n).coeff k - (base n) * (orbitVanishing n).coeff (k + 1) := by
  rw [vanishing_step, sub_mul, coeff_sub, coeff_X_mul, coeff_C_mul]

theorem vanishing_full : orbitVanishing 63 = Lagrange.nodal univ orbitNode := by
  exact (Fin.prod_univ_eq_prod_range (fun i : ℕ => (X - C (base i))) 63).symm

/-- The initial coefficient array and each subsequent orbitDescending update of that array. -/
def orbitNodalCoeff : ℕ → ℕ → F
  | 0, k => if k = 0 then 1 else 0
  | n + 1, 0 => -(base n) * orbitNodalCoeff n 0
  | n + 1, k + 1 => orbitNodalCoeff n k - (base n) * orbitNodalCoeff n (k + 1)

theorem nodalCoeff_eq (n k : ℕ) : orbitNodalCoeff n k = (orbitVanishing n).coeff k := by
  induction n generalizing k with
  | zero => simp [orbitNodalCoeff, vanishing_zero, coeff_one]
  | succ n ih =>
    cases k with
    | zero => rw [orbitNodalCoeff, ih, vanishing_step_zero]
    | succ k => rw [orbitNodalCoeff, ih, ih, vanishing_step_succ]

/-- The inner orbitDescending synthetic division, indexed by the number of steps from the top. -/
def orbitDescending (j : Fin 63) : ℕ → F
  | 0 => 0
  | d + 1 => orbitNodalCoeff 63 (63 - d) + orbitNode j * orbitDescending j d

theorem descending_eq (j : Fin 63) (d : ℕ) (hd : d ≤ 63) :
    orbitDescending j d = (Lagrange.nodal (univ.erase j) orbitNode).coeff (63 - d) := by
  induction d with
  | zero =>
    simp only [orbitDescending, Nat.sub_zero]
    symm
    apply coeff_eq_zero_of_degree_lt
    rw [Lagrange.degree_nodal, Finset.card_erase_of_mem (mem_univ j)]
    decide
  | succ d ih =>
    have hd' : d ≤ 63 := by omega
    have he : 63 - d = (63 - (d + 1)) + 1 := by omega
    rw [orbitDescending, ih hd', nodalCoeff_eq, vanishing_full, Lagrange.nodal_eq_mul_nodal_erase (mem_univ j),
      sub_mul, coeff_sub, he, coeff_X_mul, coeff_C_mul, sub_add_cancel]

theorem denominator_ne (j : Fin 63) : orbitDenominator j ≠ 0 := by
  apply prod_ne_zero_iff.mpr
  intro i hi
  exact sub_ne_zero.mpr (fun eq => (mem_erase.mp hi).1 (orbitNode_inj eq).symm)

theorem denominator_inv (j : Fin 63) : orbitDenominator j ^ (v1Modulus - 2) = (orbitDenominator j)⁻¹ := by
  apply (mul_left_cancel₀ (denominator_ne j))
  rw [mul_inv_cancel₀ (denominator_ne j), ← pow_succ', show v1Modulus - 2 + 1 = v1Modulus - 1 by decide]
  exact ZMod.pow_card_sub_one_eq_one (denominator_ne j)

theorem scale_ne (j : Fin 63) : scale j ≠ 0 := by
  revert j
  decide

/-- All 3,969 coefficients generated by the two public recurrences and Fermat inversion. -/
theorem orbitGenerated_weight (k j : Fin 63) :
    orbitDescending j (63 - k.val) * (orbitDenominator j * scale j ^ 2) ^ (v1Modulus - 2) =
      orbitWeight k j * (scale j ^ 2)⁻¹ := by
  have hn := mul_ne_zero (denominator_ne j) (pow_ne_zero 2 (scale_ne j))
  have h : (orbitDenominator j * scale j ^ 2) ^ (v1Modulus - 2) = (orbitDenominator j * scale j ^ 2)⁻¹ := by
    apply (mul_left_cancel₀ hn)
    rw [mul_inv_cancel₀ hn, ← pow_succ', show v1Modulus - 2 + 1 = v1Modulus - 1 by decide]
    exact ZMod.pow_card_sub_one_eq_one hn
  rw [h, mul_inv_rev, descending_eq _ _ (by omega), orbitWeight, show 63 - (63 - k.val) = k.val by omega]
  ring



noncomputable def group (x : ℕ → F) (u : F) (j : ℕ) : F :=
  wordDot (fun i : Fin 8 => x (4 * i.val + j)) (fun i => u ^ (4 * i.val + j))

set_option maxRecDepth 8192 in
theorem eval_orbit (x : ℕ → F) (u : F) :
    let a := group x u 0
    let b := group x u 1
    let c := group x u 2
    let d := group x u 3
    (poly x).eval u = (a + c) + (b + d) ∧
    (poly x).eval (toZ crtR * u) = (a - c) + toZ crtR * (b - d) ∧
    (poly x).eval (-u) = (a + c) - (b + d) ∧
    (poly x).eval (-(toZ crtR * u)) = (a - c) - toZ crtR * (b - d) := by
  have hr2 : (toZ crtR : F)^2 = -1 := by simpa [pow_two] using crtR_mul_self
  have hr4 : (toZ crtR : F)^4 = 1 := by rw [show 4 = 2 * 2 by decide, pow_mul, hr2]; norm_num
  dsimp only
  simp only [group, wordDot_eq, poly, eval_finsetSum, eval_monomial]
  simp_rw [show 32 = 2 * 16 by decide, sum_pairs]
  simp_rw [show 16 = 2 * 8 by decide, sum_pairs]
  simp only [sum_add_distrib, ← Fin.sum_univ_eq_sum_range]
  simp only [show ∀ i : ℕ, 2 * (2 * i) = 4 * i by omega,
    show ∀ i : ℕ, 2 * (2 * i + 1) = 4 * i + 2 by omega]
  have hr (i : ℕ) : (toZ crtR : F) ^ (4 * i) = 1 := by rw [pow_mul, hr4, one_pow]
  have he (i : ℕ) : Even (4 * i) := ⟨2 * i, by omega⟩
  have hneg (v : F) (i : ℕ) : (-v) ^ (4 * i) = v ^ (4 * i) := (he i).neg_pow v
  simp only [mul_pow, pow_add, hr, hneg, one_mul, hr2]
  simp only [pow_zero, pow_succ, mul_neg, neg_mul, neg_neg, mul_one, one_mul,
    Nat.add_zero, show ∀ n : ℕ, n + 2 + 1 = n + 3 by omega,
    mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> apply sum_congr rfl <;> intro i hi <;> ring
  linear_combination (x (2 + i.val * 4) * u ^ (4 * i.val) * u ^ 2 - x (3 + i.val * 4) * u ^ (4 * i.val) * u ^ 3 * toZ crtR) * hr2



noncomputable def scaledGroup (x : ℕ → F) (u sc : F) (j : ℕ) : F :=
  wordDot (fun i : Fin 8 => x (4 * i.val + j)) (fun i => sc * u ^ (4 * i.val + j))

theorem scaledGroup_eq (x : ℕ → F) (u sc : F) (j : ℕ) :
    scaledGroup x u sc j = sc * group x u j := by
  simp only [scaledGroup, group, wordDot_eq, mul_sum]
  exact sum_congr rfl fun _ _ => by ring

noncomputable def sample (x : ℕ → F) (j : Fin 63) : F :=
  let u := groupBase j.val
  let a := scaledGroup x u (scale j) 0
  let b := scaledGroup x u (scale j) 1
  let c := scaledGroup x u (scale j) 2
  let d := scaledGroup x u (scale j) 3
  match j.val % 4 with
  | 0 => (a + c) + (b + d)
  | 1 => (a - c) + toZ crtR * (b - d)
  | 2 => (a + c) - (b + d)
  | _ => (a - c) - toZ crtR * (b - d)

theorem sample_eq (x : ℕ → F) (j : Fin 63) : sample x j = scale j * (poly x).eval (orbitNode j) := by
  obtain ⟨ha, hb, hc, hd⟩ := eval_orbit x (groupBase j.val)
  unfold sample orbitNode base
  simp only [scaledGroup_eq]
  split <;> simp_all <;> ring

/-- One half's reconstructed coefficient, with the omitted top slot 63 interpreted as zero. -/
noncomputable def slot {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) : F :=
  if k < 63 then
    wordDot (fun j : Fin 63 => wordDot (fun c => sample (x c) j) (fun c => sample (y c) j))
      (fun j => orbitDescending j (63 - k) * (orbitDenominator j * scale j ^ 2) ^ (v1Modulus - 2))
  else 0

theorem slot_eq {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) :
    slot x y k = orbitInterpolate univ x y k := by
  unfold slot
  split_ifs with hk
  · simp only [wordDot_eq, sample_eq]
    have hw (j : Fin 63) := orbitGenerated_weight (⟨k, hk⟩ : Fin 63) j
    simp only [hw, orbitInterpolate]
    apply sum_congr rfl
    intro j _
    rw [sum_mul, sum_mul]
    apply sum_congr rfl
    intro c _
    field_simp [scale_ne j]
  · rw [orbitInterpolate_eq]
    exact (sum_eq_zero fun c _ => convN_eq_zero _ _ (by omega)).symm

noncomputable def row {n : ℕ} (a b : Fin n → RqC v1Modulus 64) (k : Fin 64) : F :=
  let half σ := slot (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c)))
  crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
    (foldBack 32 (toZ crtR) (half (toZ crtR))) (foldBack 32 (-toZ crtR) (half (-toZ crtR))) k

theorem row_eq {n : ℕ} (a b : Fin n → RqC v1Modulus 64) (k : Fin 64) :
    row a b k = dot univ a b k := by
  have hs (x y : Fin n → ℕ → F) : slot x y = interpolateSlot univ x y := by
    funext t
    rw [slot_eq, orbitInterpolate_eq, interpolateSlot_eq]
  simp only [row, dot, hs]

/-- The prepared masked and mask sums, evaluated and interpolated separately, recover
the corresponding ordinary Ajtai commitment coefficient. -/
theorem masked_commit {κ n : ℕ} (A : Matrix (Fin κ) (Fin n) (RqC v1Modulus 64))
    (w r : Fin n → RqC v1Modulus 64) (i : Fin κ) (k : Fin 64) :
    row (A i) (fun j => w j + r j) k - row (A i) r k = (RqC.commit A w i).zcoeff k := by
  rw [row_eq, row_eq, masked_row]

/-- A worker may interpolate any public prefix and use ordinary products for its remaining
columns. The same mask cancels across both parts, including either empty part. -/
theorem masked_prefix {κ p n : ℕ} (A : Matrix (Fin κ) (Fin (p + n)) (RqC v1Modulus 64))
    (w r : Fin (p + n) → RqC v1Modulus 64) (i : Fin κ) (k : Fin 64) :
    let part (v : Fin (p + n) → RqC v1Modulus 64) :=
      row (fun j : Fin p => A i (Fin.castAdd n j)) (fun j => v (Fin.castAdd n j)) k +
        (∑ j : Fin n, A i (Fin.natAdd p j) * v (Fin.natAdd p j)).zcoeff k
    part (w + r) - part r = (RqC.commit A w i).zcoeff k := by
  dsimp only
  simp only [row_eq, dot_eq, Pi.add_apply, mul_add, sum_add_distrib, RqC.zcoeff_add]
  rw [RqC.commit_eq_mulVec]
  change _ = (∑ j, A i j * w j).zcoeff k
  rw [Fin.sum_univ_add, RqC.zcoeff_add, Pi.add_apply]
  abel

end ProtogaLattice.Exec.Orbit63
