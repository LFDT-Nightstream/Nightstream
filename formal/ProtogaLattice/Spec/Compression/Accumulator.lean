import ProtogaLattice.Proofs.Compression.Verifier.Bound
import ProtogaLattice.Implementation.Folding.Stack.Computation.Twist
import ProtogaLattice.Proofs.Folding.Merged.Batch

/-!
# What the runs' claims of the compression argument share

Decision record: `paper/decisions/DR-028-akita-compression.md`, section 1. The claims of the
accumulators on the lane cube (`Implementation.Folding.Lane.Computation.Compress`) read their witnesses, keys and named values
through these lemmas, which tie the verifier model ported from SuperNeo (`Compression/Verifier/`) to this project's algebra.

* The model's product `mul` of `R[X]/(X^D + 1)` on coefficient sequences: it reads its factors
  only below `D` (`mul_congr_left`, `mul_congr_right`), commutes with ring maps (`ringMul_map`), is
  linear in each factor (`mul_sum_left`, `mul_smul_left`, `mul_sum_right`, `mul_smul_right`), and
  a constant factor scales each lane (`mul_const`). `conjugate` is linear (`conjugate_sum`,
  `conjugate_smul`), commutes with ring maps (`conjugate_map`) and reads its argument only below
  `D` (`conjugate_congr`).
* `cells x h`, coefficient `h` of `x ∈ R_q = ℤ_q[X]/(X^{2^lv} + 1)`: the coefficients of a product
  are the model's `mul` of the cells (`cells_mul`), and a ring element is its cells
  (`eq_of_cells`).
* The model's `eq` at the binary index `binEquiv x` is `eqVal (cube x)` (`eqAt_binEquiv`).
* `keyOf A`: lane `h` of key element `(i, j)` of the Ajtai key `A`. `Layout n`: the slices of `W`
  for `n` claims and the variables that Rust `Layout::new` gives (Lean does not model it).
* `coords_eq`: a claim named lane by lane in `E` as `Σ_x eq(x, r) L_x` has coordinate `b` the ring
  element `Σ_x e_b(x) L_x`.
* `sliceWitness W S`, `sliceWitnessC W S`: the witness that slice `S` of `W` holds, and its
  executable form. The table `[−bound, bound]` bounds every cell of a slice exactly
  (`cabs_tableValue`, `exists_tableValue`), and `witnessCell w` lays a witness out on a slice.
* `Fq2.card`: `F_{q^2}` has `q^2` elements.

`mul_congr_left`, `mul_congr_right` and `ringMul_map` are copied from SuperNeo at commit
`b4e170d`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Compression/Claim/Ring.lean`
(Apache-2.0), with `ringMul_map` renamed from `map_mul`.
-/

namespace ProtogaLattice.Exec

/-- `F_{q^2}` by its two coordinates in `F_q`. -/
instance Fq2.instFintype {q r : ℕ} : Fintype (Fq2 q r) :=
  Fintype.ofEquiv (Fin q × Fin q) ⟨fun p => ⟨p.1, p.2⟩, fun x => (x.re, x.im), fun _ => rfl,
    fun _ => rfl⟩

/-- `F_{q^2}` has `q^2` elements. -/
theorem Fq2.card (q r : ℕ) : Fintype.card (Fq2 q r) = q ^ 2 := by
  rw [Fintype.ofEquiv_card, Fintype.card_prod, Fintype.card_fin, sq]

namespace Compress

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.RoK
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier
open scoped Matrix

section Ring

variable {R : Type} [CommRing R]

theorem mul_congr_left {D l : ℕ} (lane : l < D) {a a' : ℕ → R} (same : ∀ i < D, a i = a' i)
    (b : ℕ → R) : mul D a b l = mul D a' b l := by
  refine sum_congr rfl fun h member => ?_
  have := mem_range.mp member
  simp only [mulX]
  split_ifs <;> rw [same _ (by omega)]

theorem mul_congr_right (D l : ℕ) (a : ℕ → R) {b b' : ℕ → R} (same : ∀ h < D, b h = b' h) :
    mul D a b l = mul D a b' l :=
  sum_congr rfl fun h member => by rw [same h (mem_range.mp member)]

/-- A ring map commutes with the product of `R[X]/(X^D + 1)`. -/
theorem ringMul_map {S : Type} [CommRing S] (f : R →+* S) (D : ℕ) (a b : ℕ → R) (l : ℕ) :
    f (mul D a b l) = mul D (fun h => f (a h)) (fun h => f (b h)) l := by
  simp only [mul, mulX, map_sum, _root_.map_mul]
  refine sum_congr rfl fun h _ => ?_
  split_ifs <;> simp

/-- A factor that is the constant `c` multiplies each lane by `c`. -/
theorem mul_const {D l : ℕ} (lane : l < D) (a b : ℕ → R) (c : R) (zero : a 0 = c)
    (rest : ∀ i, 0 < i → i < D → a i = 0) : mul D a b l = c * b l := by
  rw [mul, sum_eq_single l]
  · rw [mulX, ite_eq_left le_rfl, Nat.sub_self, zero, mul_comm]
  · intro h member other
    have := mem_range.mp member
    rw [mulX]
    split_ifs
    · rw [rest (l - h) (by omega) (by omega), mul_zero]
    · rw [rest (l + D - h) (by omega) (by omega), neg_zero, mul_zero]
  · intro out
    exact absurd (mem_range.mpr lane) out

theorem mul_sum_left {ι : Type} (S : Finset ι) (D : ℕ) (a : ι → ℕ → R) (b : ℕ → R) (l : ℕ) :
    mul D (fun h => ∑ i ∈ S, a i h) b l = ∑ i ∈ S, mul D (a i) b l := by
  simp only [mul, mulX]
  rw [sum_comm]
  refine sum_congr rfl fun h _ => ?_
  split_ifs <;> simp [mul_sum, sum_neg_distrib]

theorem mul_smul_left (D : ℕ) (c : R) (a b : ℕ → R) (l : ℕ) :
    mul D (fun h => c * a h) b l = c * mul D a b l := by
  simp only [mul, mulX, mul_sum]
  refine sum_congr rfl fun h _ => ?_
  split_ifs <;> ring

theorem mul_sum_right {ι : Type} (S : Finset ι) (D : ℕ) (a : ℕ → R) (b : ι → ℕ → R) (l : ℕ) :
    mul D a (fun h => ∑ i ∈ S, b i h) l = ∑ i ∈ S, mul D a (b i) l := by
  simp only [mul, sum_mul]
  exact sum_comm

theorem mul_smul_right (D : ℕ) (c : R) (a b : ℕ → R) (l : ℕ) :
    mul D a (fun h => c * b h) l = c * mul D a b l := by
  simp only [mul, mul_sum, mul_assoc]

theorem conjugate_sum {ι : Type} (S : Finset ι) (D : ℕ) (a : ι → ℕ → R) (l : ℕ) :
    conjugate D (fun h => ∑ i ∈ S, a i h) l = ∑ i ∈ S, conjugate D (a i) l := by
  simp only [conjugate]
  split_ifs <;> simp

theorem conjugate_smul (D : ℕ) (c : R) (a : ℕ → R) (l : ℕ) :
    conjugate D (fun h => c * a h) l = c * conjugate D a l := by
  simp only [conjugate]
  split_ifs <;> ring

theorem conjugate_map {S : Type} [CommRing S] (f : R →+* S) (D : ℕ) (a : ℕ → R) (l : ℕ) :
    conjugate D (fun h => f (a h)) l = f (conjugate D a l) := by
  simp only [conjugate]
  split_ifs <;> simp

/-- The conjugate reads its argument only below `D`. -/
theorem conjugate_congr {D l : ℕ} (lane : l < D) {a a' : ℕ → R} (same : ∀ i < D, a i = a' i) :
    conjugate D a l = conjugate D a' l := by
  simp only [conjugate]
  split_ifs <;> rw [same _ (by omega)]

end Ring

section Cells

variable {q : ℕ} [Fact q.Prime] {lv : ℕ}

/-- Cell `h` of a ring element of `R_q = ℤ_q[X]/(X^{2^lv} + 1)`: its coefficient of `X^h` below
`2^lv`, and `0` from there. -/
noncomputable def cells (x : NegaQ q (2 ^ lv)) (h : ℕ) : ZMod q :=
  if lane : h < 2 ^ lv then Nega.cf (ZMod q) (2 ^ lv) x ⟨h, lane⟩ else 0

/-- The coefficients of a product are the product `mul` of the model on the cells. -/
theorem cells_mul (x y : NegaQ q (2 ^ lv)) {l : ℕ} (lane : l < 2 ^ lv) :
    cells (x * y) l = mul (2 ^ lv) (cells x) (cells y) l := by
  rw [cells, dite_eq_left lane, Nega.cf_mul_eq_sum_negaSign, mul, ← Fin.sum_univ_eq_sum_range, sum_comm]
  refine sum_congr rfl fun j _ => ?_
  have j_lt := j.isLt
  rw [cells, dite_eq_left j_lt, mulX]
  split_ifs with low
  · rw [sum_eq_single ⟨l - j, by omega⟩]
    · simp only [negaSign, show l - (j : ℕ) + j = l by omega, ite_true, Int.cast_one, mul_one, cells,
        dite_eq_left (show l - (j : ℕ) < 2 ^ lv by omega)]
      ring
    · intro i _ other
      have : (i : ℕ) ≠ l - j := fun same => other (Fin.ext same)
      have := i.isLt
      simp only [negaSign, ite_eq_right (show (i : ℕ) + j ≠ l by omega),
        ite_eq_right (show (i : ℕ) + j ≠ l + 2 ^ lv by omega), Int.cast_zero, mul_zero]
    · intro out
      exact absurd (mem_univ _) out
  · rw [sum_eq_single ⟨l + 2 ^ lv - j, by omega⟩]
    · simp only [negaSign, show l + 2 ^ lv - (j : ℕ) + j = l + 2 ^ lv by omega,
        ite_eq_right (show l + 2 ^ lv ≠ l by omega), ite_true, Int.cast_neg, Int.cast_one,
        mul_neg, mul_one, cells, dite_eq_left (show l + 2 ^ lv - (j : ℕ) < 2 ^ lv by omega)]
      ring
    · intro i _ other
      have : (i : ℕ) ≠ l + 2 ^ lv - j := fun same => other (Fin.ext same)
      have := i.isLt
      simp only [negaSign, ite_eq_right (show (i : ℕ) + j ≠ l by omega),
        ite_eq_right (show (i : ℕ) + j ≠ l + 2 ^ lv by omega), Int.cast_zero, mul_zero]
    · intro out
      exact absurd (mem_univ _) out

theorem cells_sum {ι : Type} (S : Finset ι) (x : ι → NegaQ q (2 ^ lv)) (h : ℕ) :
    cells (∑ i ∈ S, x i) h = ∑ i ∈ S, cells (x i) h := by
  unfold cells
  split_ifs <;> simp

theorem cells_add (x y : NegaQ q (2 ^ lv)) (h : ℕ) : cells (x + y) h = cells x h + cells y h := by
  unfold cells
  split_ifs <;> simp

theorem cells_algebraMap_mul (c : ZMod q) (x : NegaQ q (2 ^ lv)) (h : ℕ) :
    cells (algebraMap (ZMod q) (NegaQ q (2 ^ lv)) c * x) h = c * cells x h := by
  unfold cells
  split_ifs
  · rw [← Algebra.smul_def, map_smul]
    rfl
  · rw [mul_zero]

/-- A ring element is its cells. -/
theorem eq_of_cells {x y : NegaQ q (2 ^ lv)} (same : ∀ h < 2 ^ lv, cells x h = cells y h) : x = y :=
  (Nega.cf (ZMod q) (2 ^ lv)).injective (funext fun h => by
    have := same h h.isLt
    simpa only [cells, dite_eq_left h.isLt] using this)

theorem cells_cf_symm (c : Fin (2 ^ lv) → ZMod q) {h : ℕ} (lane : h < 2 ^ lv) :
    cells ((Nega.cf (ZMod q) (2 ^ lv)).symm c) h = c ⟨h, lane⟩ := by
  rw [cells, dite_eq_left lane, LinearEquiv.apply_symm_apply]

end Cells

section Eq

variable {K : Type} [Field K]

/-- `eq(0, i)` on `n` coordinates: `1` at `i = 0` and `0` at every other `i < 2^n`. -/
theorem eqAt_replicate_zero : ∀ (n i : ℕ), i < 2 ^ n →
    eqAt (List.replicate n (0 : K)) i = if i = 0 then 1 else 0
  | 0, i, lt => by
      obtain rfl : i = 0 := by simpa using lt
      simp [eqAt]
  | n + 1, i, lt => by
      rw [List.replicate_succ, eqAt, eqAt_replicate_zero n (i / 2) (by rw [pow_succ] at lt; omega)]
      rcases Nat.mod_two_eq_zero_or_one i with even | odd
      · by_cases zero : i = 0
        · simp [zero]
        · simp [even, zero, show i / 2 ≠ 0 by omega]
      · simp [odd, show i ≠ 0 by omega]

/-- `eq(r, ·)` at the binary index `Σ_s x_s 2^s` is `Π_s (r_s if x_s, else 1 − r_s)`. -/
theorem eqAt_ofFn : ∀ {n : ℕ} (r : Fin n → K) (x : Fin n → Bool),
    eqAt (List.ofFn r) (∑ s, if x s then 2 ^ (s : ℕ) else 0) = ∏ s, if x s then r s else 1 - r s
  | 0, r, x => by simp [eqAt]
  | n + 1, r, x => by
      have split : (∑ s : Fin n, if x s.succ then 2 ^ ((s.succ : Fin (n + 1)) : ℕ) else 0) =
          2 * ∑ s : Fin n, if x s.succ then 2 ^ (s : ℕ) else 0 := by
        rw [mul_sum]
        refine sum_congr rfl fun s _ => ?_
        simp only [Fin.val_succ, pow_succ]
        split_ifs <;> ring
      rw [List.ofFn_succ, eqAt, Fin.sum_univ_succ, Fin.prod_univ_succ, split,
        ← eqAt_ofFn (fun i => r i.succ) (fun i => x i.succ)]
      cases x 0
      · simp only [Bool.false_eq_true, ite_false, zero_add, Nat.mul_mod_right,
          Nat.mul_div_cancel_left _ two_pos]
        rfl
      · simp only [ite_true, Fin.val_zero, pow_zero]
        rw [show (1 + 2 * ∑ s : Fin n, if x s.succ then 2 ^ (s : ℕ) else 0) % 2 = 1 by omega,
          show (1 + 2 * ∑ s : Fin n, if x s.succ then 2 ^ (s : ℕ) else 0) / 2 =
            ∑ s : Fin n, if x s.succ then 2 ^ (s : ℕ) else 0 by omega, ite_eq_left rfl]

/-- `eq(r, ·)` at a point of the cube. -/
theorem eqVal_cube {n : ℕ} (r : Fin n → K) (x : Fin n → Bool) :
    eqVal (cube x) r = ∏ s, if x s then r s else 1 - r s :=
  prod_congr rfl fun s _ => by cases h : x s <;> simp [cube, h]

/-- The model's `eq` at the binary index of `x` is `eq(x, r)`. -/
theorem eqAt_binEquiv {n : ℕ} (r : Fin n → K) (x : Fin n → Bool) :
    eqAt (List.ofFn r) (binEquiv n x) = eqVal (cube x) r := by
  rw [val_binEquiv, eqAt_ofFn, eqVal_cube]

end Eq

theorem sum_map_filter {B M : Type} [AddCommMonoid M] (p : B → Bool) (f : B → M) :
    ∀ l : List B, ((l.filter p).map f).sum = (l.map fun b => if p b then f b else 0).sum
  | [] => rfl
  | b :: l => by by_cases h : p b <;> simp [h, sum_map_filter p f l]

section Key

variable {q : ℕ} [Fact q.Prime] {lv κ ℓ₁ : ℕ}

/-- Lane `h` of key element `(i, j)` of the Ajtai key `A`, and `0` outside the key. -/
noncomputable def keyOf (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ lv))) (i j h : ℕ) :
    ZMod q :=
  if row : i < κ then if column : j < 2 ^ ℓ₁ then cells (A ⟨i, row⟩ ⟨j, column⟩) h else 0 else 0

end Key

/-- What the prover's layout gives for `n` claims: each claim's slices of `W` for its witness and
its counts, the variables of `W`, of the span of the witnesses and of the key's blocks (Rust
`Layout::new`, which Lean does not model). -/
structure Layout (n : ℕ) where
  witness : Fin n → Slice
  counts : Fin n → Slice
  witnessVars : ℕ
  spanVars : ℕ
  keyBlockVars : ℕ

section Named

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {lv ℓ₁ : ℕ}

local notation "ι" => algebraMap (ZMod q) E

/-- A claim named lane by lane in `E` as `Σ_x eq(x, r) L_x`: coordinate `b` of each lane is the
ring element `Σ_x e_b(x) L_x`. -/
theorem coords_eq (r : Fin ℓ₁ → E) (Y : ℕ → E) (L : (Fin ℓ₁ → Bool) → NegaQ q (2 ^ lv))
    (hY : ∀ h < 2 ^ lv, Y h = ∑ x, eqVal (cube x) r * ι (cells (L x) h)) (b : Fin ν) :
    (Nega.cf (ZMod q) (2 ^ lv)).symm (fun h => bE.repr (Y h) b) =
      ∑ x, algebraMap (ZMod q) (NegaQ q (2 ^ lv)) (eCoord bE r b x) * L x := by
  refine eq_of_cells fun h lane => ?_
  rw [cells_cf_symm _ lane, cells_sum, hY h lane, map_sum, Finsupp.finsetSum_apply]
  refine sum_congr rfl fun x _ => ?_
  rw [cells_algebraMap_mul, eCoord, mul_comm (eqVal _ _), ← Algebra.smul_def, map_smul,
    Finsupp.smul_apply, smul_eq_mul, mul_comm]

end Named

section Slices

variable {q : ℕ} [Fact q.Prime] {lv ℓ₁ : ℕ}

/-- The witness that slice `S` of `W` holds: ring element `j` has the cells `2^lv j` to
`2^lv j + 2^lv − 1` of the slice. -/
noncomputable def sliceWitness (W : ℕ → ZMod q) (S : Slice) (j : Fin (2 ^ ℓ₁)) :
    NegaQ q (2 ^ lv) :=
  (Nega.cf (ZMod q) (2 ^ lv)).symm fun h => W (S.offset + (2 ^ lv * j + h))

/-- A value of the table `[−bound, bound]` has centred absolute value at most `bound`. -/
theorem cabs_tableValue {bound v : ℕ} (value : v < 2 * bound + 1) :
    cabs (tableValue bound v : ZMod q) ≤ bound := by
  have : (tableValue bound v : ZMod q) = (((v : ℤ) - bound : ℤ) : ZMod q) := by
    simp [tableValue]
  rw [this]
  exact (cabs_intCast_le _).trans (by omega)

/-- Cell `y` of a witness of `2^ℓ₁` ring elements: coefficient `y mod 2^lv` of element
`⌊y / 2^lv⌋`, and `0` past the witness. -/
noncomputable def witnessCell (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ lv)) (y : ℕ) : ZMod q :=
  if inside : y / 2 ^ lv < 2 ^ ℓ₁ then cells (w ⟨y / 2 ^ lv, inside⟩) (y % 2 ^ lv) else 0

theorem witnessCell_block (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ lv)) (j : Fin (2 ^ ℓ₁)) {h : ℕ}
    (lane : h < 2 ^ lv) : witnessCell w (2 ^ lv * j + h) = cells (w j) h := by
  have div : (2 ^ lv * (j : ℕ) + h) / 2 ^ lv = j := by
    rw [Nat.mul_add_div (pow_pos two_pos _), Nat.div_eq_of_lt lane, add_zero]
  have mod : (2 ^ lv * (j : ℕ) + h) % 2 ^ lv = h := by
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt lane]
  rw [witnessCell, dite_eq_left (by rw [div]; exact j.isLt)]
  simp only [div, mod]

/-- Every value of centred absolute value at most `bound` is in the table `[−bound, bound]`. -/
theorem exists_tableValue {bound : ℕ} {x : ZMod q} (small : cabs x ≤ bound) :
    ∃ v < 2 * bound + 1, x = tableValue bound v := by
  have abs : x.valMinAbs.natAbs ≤ bound := small
  refine ⟨(x.valMinAbs + bound).toNat, by omega, ?_⟩
  have cast : (((x.valMinAbs + bound).toNat : ℕ) : ZMod q) = ((x.valMinAbs + bound : ℤ) : ZMod q) := by
    rw [← Int.cast_natCast, Int.toNat_of_nonneg (by omega)]
  rw [tableValue, cast, Int.cast_add, ZMod.coe_valMinAbs, Int.cast_natCast, add_sub_cancel_right]

theorem cabs_witnessCell {bound : ℕ} (w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ lv))
    (small : (negaNorm q (2 ^ lv)).vecNorm w ≤ bound) (y : ℕ) : cabs (witnessCell w y) ≤ bound := by
  rw [witnessCell]
  split_ifs with inside
  · rw [cells, dite_eq_left (Nat.mod_lt _ (pow_pos two_pos _))]
    exact (cabs_le_negaInfNorm _ _).trans (((negaNorm q (2 ^ lv)).vecNorm_le_iff.mp small) _)
  · rw [cabs_zero]
    exact Nat.zero_le _

/-- The executable witness that slice `S` of `W` holds. -/
def sliceWitnessC (W : ℕ → ZMod q) (S : Slice) (j : Fin (2 ^ ℓ₁)) : RqC q (2 ^ lv) :=
  RqC.ofFn fun h => ofZ (W (S.offset + (2 ^ lv * j + h)))

theorem toRq_sliceWitnessC (W : ℕ → ZMod q) (S : Slice) (j : Fin (2 ^ ℓ₁)) :
    RqC.toRq (sliceWitnessC (lv := lv) W S j) = sliceWitness W S j :=
  (Nega.cf (ZMod q) (2 ^ lv)).injective (by
    rw [RqC.cf_toRq, sliceWitnessC, RqC.zcoeff_ofFn, sliceWitness, LinearEquiv.apply_symm_apply]
    funext h
    exact toZ_ofZ _)

end Slices

end Compress

end ProtogaLattice.Exec
