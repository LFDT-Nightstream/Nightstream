import ProtogaLattice.Foundations.Ring.Rq.Crt
import ProtogaLattice.Foundations.Ring.Rq.Ajtai
import Mathlib.LinearAlgebra.Lagrange

/-!
# Prepared evaluations for the masked Ajtai dot product

The general interpolation theorem supports any 63 distinct nodes. This module also proves the
signed-node construction. `Foundations.Ring.Rq.Orbit63` instantiates the theorem for the Rust prover.
`masked_commit` connects the two 63-point CRT-half interpolations to the executable Ajtai
commitment. `wordDot_bounds` gives the machine bounds for the three reduction sites.
-/

namespace ProtogaLattice.Exec.Prepared

open Finset Polynomial Params

abbrev F := ZMod v1Modulus

/-- The nodes in storage order, −31 through 31. -/
def node (i : Fin 63) : F := (i.val : F) - 31

theorem node_inj : Function.Injective node := by
  intro i j h
  have he : (i.val : F) = (j.val : F) := sub_left_inj.mp h
  have hlt (k : Fin 63) : k.val < v1Modulus := lt_trans k.isLt (by decide)
  apply Fin.ext
  simpa only [ZMod.val_natCast_of_lt (hlt i), ZMod.val_natCast_of_lt (hlt j)] using congrArg ZMod.val he

/-- The canonical word written by the two branches of Rust's `node`. -/
theorem node_word (j : Fin 63) :
    ((if j.val < 31 then v1Modulus - (31 - j.val) else j.val - 31 : ℕ) : F) = node j := by
  split_ifs with h
  · have hq : 31 - j.val ≤ v1Modulus := le_trans (Nat.sub_le _ _) (by decide)
    rw [Nat.cast_sub hq, Nat.cast_sub h.le, ZMod.natCast_self, zero_sub, neg_sub, node]
    norm_num
  · rw [Nat.cast_sub (by omega), node]
    norm_num

/-- The 32 coefficients of a CRT half, as an ordinary polynomial. -/
noncomputable def poly (x : ℕ → F) : F[X] := ∑ i ∈ range 32, monomial i (x i)

theorem product_coeff (x y : ℕ → F) (k : ℕ) :
    (poly x * poly y).coeff k = convN 32 x y k := by
  simp [poly, Finset.sum_mul, Finset.mul_sum, Finsupp.single_apply, monomial_mul_monomial,
    coeff_monomial, convN, eq_comm]
  rw [Finset.sum_comm]

def denominator (j : Fin 63) : F := ∏ i ∈ univ.erase j, (node j - node i)

/-- Coefficient k of the quotient by X − node(j), divided by its value at node(j). -/
noncomputable def weight (k : ℕ) (j : Fin 63) : F :=
  (Lagrange.nodal (univ.erase j) node).coeff k * (denominator j)⁻¹

noncomputable def interpolateSlot {ι : Type*} (s : Finset ι) (x y : ι → ℕ → F) (k : ℕ) : F :=
  ∑ j : Fin 63, (∑ c ∈ s, (poly (x c)).eval (node j) * (poly (y c)).eval (node j)) * weight k j

theorem interpolate_nodes_eq {ι : Type*} (nodes : Fin 63 → F)
    (hinj : Function.Injective nodes) (s : Finset ι) (x y : ι → ℕ → F) (k : ℕ) :
    (∑ j : Fin 63, (∑ c ∈ s, (poly (x c)).eval (nodes j) * (poly (y c)).eval (nodes j)) *
      ((Lagrange.nodal (univ.erase j) nodes).coeff k *
        (∏ i ∈ univ.erase j, (nodes j - nodes i))⁻¹)) =
      ∑ c ∈ s, convN 32 (x c) (y c) k := by
  let f := ∑ c ∈ s, poly (x c) * poly (y c)
  have hd : f.degree < (63 : ℕ) := by
    apply (degree_lt_iff_coeff_zero _ _).mpr
    intro n hn
    simp only [f, finsetSum_coeff, product_coeff]
    exact sum_eq_zero fun c _ => convN_eq_zero _ _ hn
  have h := Lagrange.eq_interpolate (s := (univ : Finset (Fin 63))) hinj.injOn (by simpa using hd)
  have hc := congrArg (fun p : F[X] => p.coeff k) h
  rw [Lagrange.interpolate_eq_sum] at hc
  simp only [f, finsetSum_coeff, product_coeff, eval_finsetSum, eval_mul, coeff_C_mul] at hc
  rw [hc]
  simp only [Lagrange.nodal_eq]
  apply sum_congr rfl
  intro j _
  ring

theorem interpolateSlot_eq {ι : Type*} (s : Finset ι) (x y : ι → ℕ → F) (k : ℕ) :
    interpolateSlot s x y k = ∑ c ∈ s, convN 32 (x c) (y c) k := by
  simpa only [interpolateSlot, weight, denominator] using interpolate_nodes_eq node node_inj s x y k

/-- A prepared dot product at one ring coefficient, after interpolating each half. -/
noncomputable def dot {ι : Type*} (s : Finset ι) (a b : ι → RqC v1Modulus 64) (k : Fin 64) : F :=
  let half σ := interpolateSlot s (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c)))
  crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
    (foldBack 32 (toZ crtR) (half (toZ crtR))) (foldBack 32 (-toZ crtR) (half (-toZ crtR))) k

theorem dot_eq {ι : Type*} (s : Finset ι) (a b : ι → RqC v1Modulus 64) (k : Fin 64) :
    dot s a b k = (∑ c ∈ s, a c * b c).zcoeff k := by
  dsimp only [dot]
  have hs (σ : F) : interpolateSlot s (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c))) =
      fun t => ∑ c ∈ s, convN 32 (halveN 32 σ (zseq (a c))) (halveN 32 σ (zseq (b c))) t :=
    funext fun t => interpolateSlot_eq _ _ _ t
  rw [hs, hs]
  rw [zcoeff_sum, Finset.sum_apply]
  simp only [zcoeff_mul_negaN]
  refine crtJoin_halve _ _ _ two_mul_crtHalf two_mul_crtR_mul_crtHalfOverR
    (fun t => ∑ c ∈ s, negaN 64 (zseq (a c)) (zseq (b c)) t) _ _ ?_ ?_ k.isLt
  · intro i hi
    rw [foldBack_sum, halveN_sum]
    exact sum_congr rfl fun c _ => (negaN_halve _ crtR_mul_self _ _ hi).symm
  · intro i hi
    rw [foldBack_sum, halveN_sum]
    exact sum_congr rfl fun c _ => (negaN_halve _ (by rw [neg_mul_neg]; exact crtR_mul_self) _ _ hi).symm

/-- The masked row computation at a given coefficient. Both dot products use the same mask. -/
theorem masked_row {κ n : ℕ} (A : Matrix (Fin κ) (Fin n) (RqC v1Modulus 64))
    (w r : Fin n → RqC v1Modulus 64) (i : Fin κ) (k : Fin 64) :
    dot univ (A i) (fun j => w j + r j) k - dot univ (A i) r k =
    (RqC.commit A w i).zcoeff k := by
  rw [dot_eq, dot_eq, RqC.commit_eq_mulVec]
  simp only [mul_add, Finset.sum_add_distrib, RqC.zcoeff_add, Pi.add_apply, add_sub_cancel_right]
  rfl

/-- The ascending product in the compile-time construction of the nodal polynomial. -/
noncomputable def vanishing (n : ℕ) : F[X] := ∏ i ∈ range n, (X - C ((i : F) - 31))

theorem vanishing_zero : vanishing 0 = 1 := by simp [vanishing]

theorem vanishing_step (n : ℕ) : vanishing (n + 1) = (X - C ((n : F) - 31)) * vanishing n := by
  simp [vanishing, prod_range_succ, mul_comm]

theorem vanishing_step_zero (n : ℕ) :
    (vanishing (n + 1)).coeff 0 = -((n : F) - 31) * (vanishing n).coeff 0 := by
  rw [vanishing_step, sub_mul, coeff_sub, coeff_X_mul_zero, coeff_C_mul]
  ring

theorem vanishing_step_succ (n k : ℕ) :
    (vanishing (n + 1)).coeff (k + 1) = (vanishing n).coeff k - ((n : F) - 31) * (vanishing n).coeff (k + 1) := by
  rw [vanishing_step, sub_mul, coeff_sub, coeff_X_mul, coeff_C_mul]

theorem vanishing_full : vanishing 63 = Lagrange.nodal univ node := by
  exact (Fin.prod_univ_eq_prod_range (fun i : ℕ => (X - C ((i : F) - 31))) 63).symm

/-- The initial coefficient array and each subsequent descending update of that array. -/
def nodalCoeff : ℕ → ℕ → F
  | 0, k => if k = 0 then 1 else 0
  | n + 1, 0 => -((n : F) - 31) * nodalCoeff n 0
  | n + 1, k + 1 => nodalCoeff n k - ((n : F) - 31) * nodalCoeff n (k + 1)

theorem nodalCoeff_eq (n k : ℕ) : nodalCoeff n k = (vanishing n).coeff k := by
  induction n generalizing k with
  | zero => simp [nodalCoeff, vanishing_zero, coeff_one]
  | succ n ih =>
    cases k with
    | zero => rw [nodalCoeff, ih, vanishing_step_zero]
    | succ k => rw [nodalCoeff, ih, ih, vanishing_step_succ]

/-- The inner descending synthetic division, indexed by the number of steps from the top. -/
def descending (j : Fin 63) : ℕ → F
  | 0 => 0
  | d + 1 => nodalCoeff 63 (63 - d) + node j * descending j d

theorem descending_eq (j : Fin 63) (d : ℕ) (hd : d ≤ 63) :
    descending j d = (Lagrange.nodal (univ.erase j) node).coeff (63 - d) := by
  induction d with
  | zero =>
    simp only [descending, Nat.sub_zero]
    symm
    apply coeff_eq_zero_of_degree_lt
    rw [Lagrange.degree_nodal, Finset.card_erase_of_mem (mem_univ j)]
    decide
  | succ d ih =>
    have hd' : d ≤ 63 := by omega
    have he : 63 - d = (63 - (d + 1)) + 1 := by omega
    rw [descending, ih hd', nodalCoeff_eq, vanishing_full, Lagrange.nodal_eq_mul_nodal_erase (mem_univ j),
      sub_mul, coeff_sub, he, coeff_X_mul, coeff_C_mul, sub_add_cancel]

theorem denominator_ne (j : Fin 63) : denominator j ≠ 0 := by
  apply prod_ne_zero_iff.mpr
  intro i hi
  exact sub_ne_zero.mpr (fun eq => (mem_erase.mp hi).1 (node_inj eq).symm)

theorem denominator_inv (j : Fin 63) : denominator j ^ (v1Modulus - 2) = (denominator j)⁻¹ := by
  apply (mul_left_cancel₀ (denominator_ne j))
  rw [mul_inv_cancel₀ (denominator_ne j), ← pow_succ', show v1Modulus - 2 + 1 = v1Modulus - 1 by decide]
  exact ZMod.pow_card_sub_one_eq_one (denominator_ne j)

/-- All 3,969 coefficients generated by the two public recurrences and Fermat inversion. -/
theorem generated_weight (k j : Fin 63) :
    descending j (63 - k.val) * denominator j ^ (v1Modulus - 2) = weight k j := by
  rw [denominator_inv, descending_eq _ _ (by omega), weight, show 63 - (63 - k.val) = k.val by omega]

/-- A word dot product using the exact low 128 bits and the wrap count, then Rust's reduction. -/
def wordDot {n : ℕ} (a b : Fin n → F) : F :=
  let xs := List.ofFn fun i => (a i).val * (b i).val
  let (lo, hi) := xs.foldl lazyStep (0, 0)
  toZ (Fin.ofNat v1Modulus (lo % 2 ^ 64 + 59 * (lo / 2 ^ 64) + 59 ^ 2 * hi))

theorem wordDot_eq {n : ℕ} (a b : Fin n → F) : wordDot a b = ∑ i, a i * b i := by
  dsimp only [wordDot]
  rw [← lazy_residue, toZ_ofNat, List.sum_ofFn, Nat.cast_sum]
  simp only [Nat.cast_mul, ZMod.natCast_zmod_val]

/-- One product of canonical words gives at most one carry from a 128-bit slot. -/
theorem append_carry (lo : ℕ) (hlo : lo < 2 ^ 128) (a b : F) :
    (lo + a.val * b.val) / 2 ^ 128 ≤ 1 := by
  apply lazyStep_wrap (s := (lo, 0)) hlo
  exact lt_of_le_of_lt (Nat.mul_le_mul (ZMod.val_lt a).le (ZMod.val_lt b).le) (by decide)

/-- Applies to a 16-term evaluation, a 63-term interpolation and at most 2 ^ 49 columns. -/
theorem wordDot_bounds {n : ℕ} (hn : n ≤ 2 ^ 49) (a b : Fin n → F) :
    let xs := List.ofFn fun i => (a i).val * (b i).val
    (xs.foldl lazyStep (0, 0)).1 < 2 ^ 128 ∧ (xs.foldl lazyStep (0, 0)).2 ≤ n ∧
      59 ^ 2 * (xs.foldl lazyStep (0, 0)).2 < v1Modulus := by
  let xs := List.ofFn fun i => (a i).val * (b i).val
  change (xs.foldl lazyStep (0, 0)).1 < 2 ^ 128 ∧ (xs.foldl lazyStep (0, 0)).2 ≤ n ∧
    59 ^ 2 * (xs.foldl lazyStep (0, 0)).2 < v1Modulus
  refine ⟨lazy_fst_lt _ (by decide), ?_⟩
  have small (i : Fin n) : (a i).val * (b i).val ≤ 2 ^ 128 := by
    have ha := ZMod.val_lt (a i)
    have hb := ZMod.val_lt (b i)
    calc _ ≤ v1Modulus * v1Modulus := Nat.mul_le_mul ha.le hb.le
         _ ≤ _ := by decide
  have he := lazy_sum xs (0, 0)
  simp only [mul_zero, add_zero, zero_add] at he
  have bound : xs.sum ≤ n * 2 ^ 128 := by
    rw [show xs.sum = ∑ i, (a i).val * (b i).val by simp [xs, List.sum_ofFn]]
    simpa using sum_le_sum fun i (_ : i ∈ (univ : Finset (Fin n))) => small i
  have hhi : (xs.foldl lazyStep (0, 0)).2 ≤ n := by omega
  exact ⟨hhi, lt_of_le_of_lt (Nat.mul_le_mul_left _ (hhi.trans hn)) (by decide)⟩

theorem sum_pairs (n : ℕ) (f : ℕ → F) :
    ∑ i ∈ range (2 * n), f i = ∑ i ∈ range n, (f (2 * i) + f (2 * i + 1)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.mul_succ, sum_range_succ, sum_range_succ, ih, sum_range_succ]
    ring

/-- Rust evaluates the even and odd powers separately and obtains both signed nodes. -/
theorem eval_signed (x : ℕ → F) (u : F) :
    let even := wordDot (fun i : Fin 16 => x (2 * i.val)) (fun i => u^(2 * i.val))
    let odd := wordDot (fun i : Fin 16 => x (2 * i.val + 1)) (fun i => u^(2 * i.val + 1))
    (poly x).eval u = even + odd ∧ (poly x).eval (-u) = even - odd := by
  dsimp only
  rw [wordDot_eq, wordDot_eq]
  simp only [poly, eval_finsetSum, eval_monomial]
  rw [show 32 = 2*16 by decide, sum_pairs, sum_pairs]
  rw [sum_add_distrib, sum_add_distrib]
  simp only [← Fin.sum_univ_eq_sum_range, even_two_mul, Even.neg_pow, pow_succ,
    mul_neg, ← Finset.sum_neg_distrib, sub_eq_add_neg, and_self]

/-- Stored power column zero is one. Increasing the column multiplies by the positive node. -/
def power (u : F) : ℕ → F
  | 0 => 1
  | i + 1 => power u i * u

theorem power_eq (u : F) (i : ℕ) : power u i = u ^ i := by
  induction i with
  | zero => simp [power]
  | succ i ih => rw [power, ih, pow_succ]

private def evenPart (x : ℕ → F) (u : F) : F :=
  wordDot (fun i : Fin 16 => x (2 * i.val)) (fun i => power u (2 * i.val))

private def oddPart (x : ℕ → F) (u : F) : F :=
  wordDot (fun i : Fin 16 => x (2 * i.val + 1)) (fun i => power u (2 * i.val + 1))

/-- Values at indices 0..30, 31 and 32..62 respectively. -/
def sample (x : ℕ → F) (j : Fin 63) : F :=
  if j.val < 31 then evenPart x (31 - (j.val : F)) - oddPart x (31 - (j.val : F))
  else if j.val = 31 then x 0 else evenPart x (node j) + oddPart x (node j)

theorem sample_eq (x : ℕ → F) (j : Fin 63) : sample x j = (poly x).eval (node j) := by
  unfold sample evenPart oddPart
  simp only [power_eq]
  split_ifs with hl he
  · have h := (eval_signed x (31 - (j.val : F))).2
    simpa [node, neg_sub] using h.symm
  · simp [node, he, ← coeff_zero_eq_eval_zero, poly, Finsupp.single_apply]
  · exact (eval_signed x (node j)).1.symm

/-- One half's reconstructed coefficient, with the omitted top slot 63 interpreted as zero. -/
noncomputable def slot {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) : F :=
  if k < 63 then
    wordDot (fun j : Fin 63 => wordDot (fun c => sample (x c) j) (fun c => sample (y c) j))
      (fun j => descending j (63 - k) * denominator j ^ (v1Modulus - 2))
  else 0

theorem slot_eq {n : ℕ} (x y : Fin n → ℕ → F) (k : ℕ) :
    slot x y k = interpolateSlot univ x y k := by
  unfold slot
  split_ifs with hk
  · simp only [wordDot_eq, sample_eq]
    have hw (j : Fin 63) := generated_weight (⟨k, hk⟩ : Fin 63) j
    simp only [hw, interpolateSlot]
  · rw [interpolateSlot_eq]
    exact (sum_eq_zero fun c _ => convN_eq_zero _ _ (by omega)).symm

noncomputable def row {n : ℕ} (a b : Fin n → RqC v1Modulus 64) (k : Fin 64) : F :=
  let half σ := slot (fun c => halveN 32 σ (zseq (a c))) (fun c => halveN 32 σ (zseq (b c)))
  crtJoin 32 (toZ crtHalf) (toZ crtHalfOverR)
    (foldBack 32 (toZ crtR) (half (toZ crtR))) (foldBack 32 (-toZ crtR) (half (-toZ crtR))) k

theorem row_eq {n : ℕ} (a b : Fin n → RqC v1Modulus 64) (k : Fin 64) :
    row a b k = dot univ a b k := by
  have hs (x y : Fin n → ℕ → F) : slot x y = interpolateSlot univ x y := funext (slot_eq x y)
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

end ProtogaLattice.Exec.Prepared
