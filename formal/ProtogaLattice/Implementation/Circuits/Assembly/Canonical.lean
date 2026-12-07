import ProtogaLattice.Implementation.Circuits.Gadgets.Field
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# The canonical 64-bit decomposition of an element of `F_q`, `q = 2^64 − 59`

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 3, and
`paper/decisions/DR-022-field-ring.md`. Adapted from SuperNeo's
`NightstreamFPrime/Gadgets/Range/CanonicalU64.lean` (nightstream-fprime at `9e59fd5`, Apache-2.0;
see `NOTICE`), with its rows written as rows `a · b = c` (`s = 0`) and its canonicity test redone for
`q = 2^64 − 59`. The sampler of `C` (`Implementation.Circuits.Gadgets.Sampler`) reads five squeezed elements' canonical
values, so `F'` needs them as bits.

* `weighted c n k`: the form `Σ_{i<k} c_i z_{n+i}`; `wsum c env n k`: `Σ_{i<k} c_i · val(z_{n+i})` as
  a natural number. Through `toZ` the form's value is the sum's (`toZ_eval_weighted`).
* `canonical x`: 64 bits `b_i` of `x` in columns `n`, …, `n + 63`, a product in `n + 64` and an
  inverse hint in `n + 65`, in 67 rows. 64 rows ask for bits and one recomposes `x` as
  `Σ_{i<64} 2^i b_i`. Since `q = 64 (2^58 − 1) + 5`, a 64-bit number is at least `q` exactly when
  its top 58 bits are all ones and its low six bits spell at least `5`. Two rows reject that:
  `(b₀ + b₁) · b₂ = p` and `inv · d = b₃ + b₄ + b₅ + p` with `d = top − (2^58 − 1)`.
  When `d = 0` the second row makes `b₃ + b₄ + b₅ + b₂ (b₀ + b₁)` zero, so the low six bits spell
  at most `4`. When `d ≠ 0` the prover's `inv` is that sum over `d`.
* `canonicalCircuit x`: the formal circuit, for `x` depending only on the columns below its start.

The old test for `2^64 − 2^32 + 1` took the same 67 rows and 66 columns.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

/-! ## Weighted sums of columns -/

section Weighted

variable {q : ℕ} [NeZero q]

/-- The form `Σ_{i<k} c_i z_{n+i}`. -/
def weighted (c : ℕ → ℕ) (n k : ℕ) : Lin q :=
  ⟨0, (List.range k).map fun i => (n + i, Fin.ofNat q (c i))⟩

/-- `Σ_{i<k} c_i · val(z_{n+i})`. -/
def wsum (c : ℕ → ℕ) (env : Env q) (n k : ℕ) : ℕ :=
  ((List.range k).map fun i => c i * (env (n + i)).val).sum

theorem toZ_eval_weighted (c : ℕ → ℕ) (env : Env q) (n : ℕ) :
    ∀ k, toZ ((weighted c n k : Lin q).eval env) = (wsum c env n k : ZMod q)
  | 0 => by simp [weighted, wsum, Lin.eval, toZ_zero]
  | k + 1 => by
    have ih := toZ_eval_weighted c env n k
    simp only [weighted, wsum, Lin.eval, List.range_succ, List.map_append, List.sum_append,
      List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, zero_add] at ih ⊢
    rw [toZ_add, ih, toZ_mul, toZ_ofNat]
    push_cast
    rfl

omit [NeZero q] in
theorem wsum_succ (c : ℕ → ℕ) (env : Env q) (n k : ℕ) :
    wsum c env n (k + 1) = wsum c env n k + c k * (env (n + k)).val := by
  simp [wsum, List.range_succ]

omit [NeZero q] in
/-- With every column at most `1`, the binary sum stays below `2^k`. -/
theorem wsum_lt_pow {env : Env q} {n : ℕ} :
    ∀ k, (∀ i < k, (env (n + i)).val ≤ 1) → wsum (2 ^ ·) env n k < 2 ^ k
  | 0, _ => by simp [wsum]
  | k + 1, h => by
    rw [wsum_succ, pow_succ]
    have := wsum_lt_pow k fun i hi => h i (by omega)
    have := h k (by omega)
    have : 2 ^ k * (env (n + k)).val ≤ 2 ^ k := by nlinarith
    omega

omit [NeZero q] in
/-- With every column at most `1`, the sum is at most the sum of the weights. -/
theorem wsum_le {env : Env q} {n : ℕ} (c : ℕ → ℕ) :
    ∀ k, (∀ i < k, (env (n + i)).val ≤ 1) → wsum c env n k ≤ ((List.range k).map c).sum
  | 0, _ => by simp [wsum]
  | k + 1, h => by
    rw [wsum_succ]
    simp only [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil,
      List.sum_cons, List.sum_nil, add_zero]
    have := wsum_le c k fun i hi => h i (by omega)
    have := h k (by omega)
    have : c k * (env (n + k)).val ≤ c k := by nlinarith
    omega

omit [NeZero q] in
/-- The binary digits of `v`, `v / 2^i % 2`, sum back to `v` mod `2^k`. -/
theorem wsum_digits {env : Env q} {n v : ℕ} :
    ∀ k, (∀ i < k, (env (n + i)).val = v / 2 ^ i % 2) → wsum (2 ^ ·) env n k = v % 2 ^ k
  | 0, _ => by simp [wsum, Nat.mod_one]
  | k + 1, hd => by
    rw [wsum_succ, wsum_digits k fun i hi => hd i (by omega), hd k (by omega), Nat.mod_pow_succ]

omit [NeZero q] in
theorem wsum_add (c : ℕ → ℕ) (env : Env q) (b k m : ℕ) :
    wsum c env b (k + m) = wsum c env b k + wsum (fun i => c (k + i)) env (b + k) m := by
  induction m with
  | zero => simp [wsum]
  | succ m ih =>
    rw [← Nat.add_assoc, wsum_succ, ih, wsum_succ, Nat.add_assoc b k m]
    ring

omit [NeZero q] in
theorem wsum_mul (a : ℕ) (c : ℕ → ℕ) (env : Env q) (b k : ℕ) :
    wsum (fun i => a * c i) env b k = a * wsum c env b k := by
  induction k with
  | zero => simp [wsum]
  | succ k ih => rw [wsum_succ, wsum_succ, ih]; ring

omit [NeZero q] in
/-- The binary sum over `k + m` columns is the low `k` columns' plus `2^k` times the rest's. -/
theorem wsum_pow_add (env : Env q) (b k m : ℕ) :
    wsum (2 ^ ·) env b (k + m) = wsum (2 ^ ·) env b k + 2 ^ k * wsum (2 ^ ·) env (b + k) m := by
  rw [wsum_add, ← wsum_mul]
  exact congrArg (wsum (2 ^ ·) env b k + ·)
    (congrArg (fun c => wsum c env (b + k) m) (funext fun i => pow_add 2 k i))

theorem dependsBelow_weighted (c : ℕ → ℕ) (n k : ℕ) :
    (weighted c n k : Lin q).DependsBelow (n + k) := Lin.dependsBelow_of_terms fun t ht => by
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
  simp only [List.mem_range] at hi
  show n + i < n + k
  omega

end Weighted

/-! ## The decomposition -/

local notation "Q" => Params.v1Modulus

/-- `2^58 − 1`, the largest value of the top 58 bits. -/
def maxTop : ℕ := 2 ^ 58 - 1

theorem Q_val : Q = 18446744073709551557 := rfl

theorem Q_eq : Q = 64 * maxTop + 5 := by
  norm_num [Params.v1Modulus, maxTop]

theorem maxTop_val : maxTop = 288230376151711743 := by norm_num [maxTop]

section Canonical

variable (x : Lin Q) (n : ℕ)

/-- Bit `i`'s column. -/
abbrev bitF (i : ℕ) : Lin Q := .var (n + i)

/-- The top 58 bits' number `Σ_{i<58} 2^i b_{6+i}`, less its largest value. -/
def topGap : Lin Q := weighted (2 ^ ·) (n + 6) 58 - Lin.ofConst (Fin.ofNat Q maxTop)

/-- `b₃ + b₄ + b₅ + p`: zero exactly when the low six bits spell at most `4`. -/
def lowExcess : Lin Q := bitF n 3 + bitF n 4 + bitF n 5 + .var (n + 64)

/-- The 64 bit rows, the recomposition `x = Σ 2^i b_i`, `p = (b₀ + b₁) b₂`, and the canonicity row. -/
def canonRows : List (Row Q) :=
  (List.range 64).map (fun i => Row.bit (bitF n i)) ++
    [Row.equal x (weighted (2 ^ ·) n 64),
      Row.product (bitF n 0 + bitF n 1) (bitF n 2) (.var (n + 64)),
      Row.product (.var (n + 65)) (topGap n) (lowExcess n)]

/-- Bit `i` of `v`. -/
def bitOf (v i : ℕ) : ℕ := v / 2 ^ i % 2

/-- The prover's values: `x`'s bits, then `p = (b₀ + b₁) b₂`, then the hint
`(b₃ + b₄ + b₅ + p) · d^(q−2)`. -/
def canonValues (env : Env Q) (j : ℕ) : Fin Q :=
  let v := (x.eval env).val
  let d : Fin Q := Fin.ofNat Q (v / 2 ^ 6) - Fin.ofNat Q maxTop
  if j < 64 then Fin.ofNat Q (bitOf v j)
  else if j = 64 then Fin.ofNat Q ((bitOf v 0 + bitOf v 1) * bitOf v 2)
  else Fin.ofNat Q (bitOf v 3 + bitOf v 4 + bitOf v 5 + (bitOf v 0 + bitOf v 1) * bitOf v 2) *
    d ^ (Q - 2)

/-- The prover's values as expressions. -/
def canonExprs (j : ℕ) : Expr Q :=
  let bit (i : ℕ) : Expr Q := .ofNat (.lin x) [.div (2 ^ i), .mod 2]
  let d : Expr Q := .sub (.ofNat (.lin x) [.div (2 ^ 6)]) (.const (Fin.ofNat Q maxTop))
  let p : Expr Q := .mul (.add (bit 0) (bit 1)) (bit 2)
  if j < 64 then bit j
  else if j = 64 then p
  else .mul (.add (.add (.add (bit 3) (bit 4)) (bit 5)) p) (.pow d (Q - 2))

theorem ofNat_bitOf_lt (v i : ℕ) : bitOf v i < Q :=
  lt_of_lt_of_le (Nat.mod_lt _ (by norm_num)) (by rw [Q_val]; norm_num)

theorem canonExprs_eval (env : Env Q) (j : ℕ) : (canonExprs x j).eval env = canonValues x env j := by
  have hb : ∀ i, Fin.ofNat Q ((x.eval env).val / 2 ^ i % 2) = Fin.ofNat Q (bitOf (x.eval env).val i) :=
    fun _ => rfl
  have hadd : ∀ a c : ℕ, a < Q → c < Q → a + c < Q →
      Fin.ofNat Q a + Fin.ofNat Q c = Fin.ofNat Q (a + c) := fun a c _ _ _ => by
    apply toZ_injective; rw [toZ_add, toZ_ofNat, toZ_ofNat, toZ_ofNat]; push_cast; rfl
  have hmul : ∀ a c : ℕ, Fin.ofNat Q a * Fin.ofNat Q c = Fin.ofNat Q (a * c) := fun a c => by
    apply toZ_injective; rw [toZ_mul, toZ_ofNat, toZ_ofNat, toZ_ofNat]; push_cast; rfl
  unfold canonExprs canonValues
  split_ifs
  · rfl
  · simp only [Expr.eval, NatOp.apply, List.foldl_cons, List.foldl_nil, hb]
    rw [hadd _ _ (ofNat_bitOf_lt _ _) (ofNat_bitOf_lt _ _) (by
      have := ofNat_bitOf_lt (x.eval env).val 0; unfold bitOf at *; rw [Q_val] at *; omega), hmul]
  · simp only [Expr.eval, NatOp.apply, List.foldl_cons, List.foldl_nil, hb]
    congr 1
    apply toZ_injective
    simp only [toZ_add, toZ_mul, toZ_ofNat]
    push_cast
    ring

/-- The decomposition as a program: 66 columns, then the rows; its result is its first bit's
column. -/
def canonical : Program Q ℕ :=
  Program.batch (fun _ => 66) (.exprs (canonExprs x)) (canonRows x) (fun n => n)

theorem rows_canonical : rows ((canonical x).ops n) = canonRows x n := rows_batch _ _ _ _ n

theorem width_canonical : width ((canonical x).ops n) = 66 := width_batch _ _ _ _ n

theorem fill_canonical (env : Env Q) (i : ℕ) : fill ((canonical x).ops n) env i =
    if n ≤ i ∧ i < n + 66 then canonValues x env (i - n) else env i := by
  refine (fill_batch _ _ _ _ n env i).trans ?_
  rw [Recipe.values_exprs, canonExprs_eval]

end Canonical

/-- `x`'s value as the bits' number: every bit column is a bit, and `x`'s canonical value is
`Σ_{i<64} 2^i b_i`. -/
def CanonSpec (x : Lin Q) (n : ℕ) (env : Env Q) : Prop :=
  (∀ i < 64, env (n + i) = 0 ∨ env (n + i) = 1) ∧ (x.eval env).val = wsum (2 ^ ·) env n 64

theorem val_le_one {a : Fin Q} (h : a = 0 ∨ a = 1) : a.val ≤ 1 := by
  rcases h with rfl | rfl
  · exact Nat.zero_le _
  · exact Nat.mod_le 1 Q

theorem eq_of_toZ_natCast {a : Fin Q} {m : ℕ} (hm : m < Q) (h : toZ a = (m : ZMod Q)) :
    a.val = m := by
  have := congrArg ZMod.val h
  rwa [val_toZ, ZMod.val_natCast, Nat.mod_eq_of_lt hm] at this

theorem toZ_eq_val (a : Fin Q) : toZ a = (a.val : ZMod Q) := rfl

theorem canonical_sound (x : Lin Q) (n : ℕ) (env : Env Q) (h : RowsHold env (canonRows x n)) :
    CanonSpec x n env := by
  rw [canonRows, rowsHold_append] at h
  obtain ⟨hbits, hrest⟩ := h
  simp only [rowsHold_cons, rowsHold_nil, and_true] at hrest
  obtain ⟨hrec, hp, hinv⟩ := hrest
  have hb : ∀ i < 64, env (n + i) = 0 ∨ env (n + i) = 1 := by
    intro i hi
    have := hbits _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
    simpa only [Row.bit_holds, Lin.eval_var] using this
  have hv : ∀ i < 64, (env (n + i)).val ≤ 1 := fun i hi => val_le_one (hb i hi)
  refine ⟨hb, ?_⟩
  have hsplit := wsum_pow_add env n 6 58
  have hL := wsum_lt_pow (env := env) (n := n) 6 fun i hi => hv i (by omega)
  have hH := wsum_lt_pow (env := env) (n := n + 6) 58 fun i hi => by
    rw [Nat.add_assoc]; exact hv (6 + i) (by omega)
  have hlow : wsum (2 ^ ·) env n 6 = (env n).val + 2 * (env (n + 1)).val + 4 * (env (n + 2)).val +
      8 * (env (n + 3)).val + 16 * (env (n + 4)).val + 32 * (env (n + 5)).val := by
    simp only [wsum, List.range_succ, List.range_zero, List.map_append, List.map_cons, List.map_nil,
      List.sum_append, List.sum_cons, List.sum_nil, List.nil_append]
    norm_num
  have hhighZ := toZ_eval_weighted (q := Q) (2 ^ ·) env (n + 6) 58
  have hQ := Q_val
  have h64 : wsum (2 ^ ·) env n 64 < Q := by
    rw [show (64 : ℕ) = 6 + 58 from rfl, hsplit, show (2 : ℕ) ^ 6 = 64 from rfl]
    norm_num at hL hH
    by_cases hT : wsum (2 ^ ·) env (n + 6) 58 = maxTop
    · have hd : (topGap n).eval env = 0 := by
        apply toZ_injective
        rw [topGap, Lin.eval_sub, Lin.eval_ofConst, toZ_sub, hhighZ, toZ_ofNat, toZ_zero, hT,
          sub_self]
      simp only [Row.product_holds, hd, mul_zero, lowExcess, Lin.eval_add, Lin.eval_var,
        bitF] at hinv
      simp only [Row.product_holds, Lin.eval_add, Lin.eval_var, bitF, Nat.add_zero] at hp
      rw [← hp] at hinv
      have h0 : (env n).val ≤ 1 := hv 0 (by norm_num)
      have h1 := hv 1 (by norm_num); have h2 := hv 2 (by norm_num)
      have h3 := hv 3 (by norm_num); have h4 := hv 4 (by norm_num); have h5 := hv 5 (by norm_num)
      have hsum_lt : (env (n + 3)).val + (env (n + 4)).val + (env (n + 5)).val +
          ((env n).val + (env (n + 1)).val) * (env (n + 2)).val < Q := by
        have : ((env n).val + (env (n + 1)).val) * (env (n + 2)).val ≤ 2 := by
          rcases Nat.le_one_iff_eq_zero_or_eq_one.mp h2 with h | h <;> rw [h] <;> omega
        omega
      have hnat := eq_of_toZ_natCast (a := (0 : Fin Q)) hsum_lt (by
        rw [hinv]
        simp only [toZ_add, toZ_mul]
        simp only [toZ_eq_val]
        push_cast
        ring)
      rw [Fin.val_zero] at hnat
      rw [hlow, hT, maxTop_val]
      rcases Nat.le_one_iff_eq_zero_or_eq_one.mp h2 with h | h <;> rw [h] at hnat ⊢ <;> omega
    · have : wsum (2 ^ ·) env (n + 6) 58 < maxTop := by rw [maxTop_val] at hT ⊢; omega
      rw [maxTop_val] at this
      omega
  simp only [Row.equal_holds] at hrec
  apply eq_of_toZ_natCast h64
  rw [toZ_eq_val, hrec, ← toZ_eq_val, toZ_eval_weighted]

theorem canonRows_depends (x : Lin Q) (n : ℕ) (hx : x.DependsBelow n) :
    ∀ r ∈ canonRows x n, r.DependsBelow (n + 66) := by
  have hvar : ∀ i < 66, (Lin.var (n + i) : Lin Q).DependsBelow (n + 66) := fun i hi =>
    Lin.dependsBelow_var (by omega)
  have hx' := hx.mono (Nat.le_add_right n 66)
  intro r hr
  rcases List.mem_append.mp hr with hr | hr
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hi
    exact Row.bit_dependsBelow (hvar i (by omega))
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl
    · exact Row.equal_dependsBelow hx' ((dependsBelow_weighted _ n 64).mono (by omega))
    · exact Row.product_dependsBelow ((hvar 0 (by norm_num)).add (hvar 1 (by norm_num)))
        (hvar 2 (by norm_num)) (hvar 64 (by norm_num))
    · exact Row.product_dependsBelow (hvar 65 (by norm_num))
        (((dependsBelow_weighted _ (n + 6) 58).mono (by omega)).sub (Lin.dependsBelow_ofConst _ _))
        ((((hvar 3 (by norm_num)).add (hvar 4 (by norm_num))).add (hvar 5 (by norm_num))).add
          (hvar 64 (by norm_num)))

theorem val_ofNat_small {a : ℕ} (ha : a < Q) : (Fin.ofNat Q a).val = a := by
  rw [Fin.val_ofNat, Nat.mod_eq_of_lt ha]

theorem canonical_complete (x : Lin Q) (n : ℕ) (hx : x.DependsBelow n) (env : Env Q) :
    RowsHold (fill ((canonical x).ops n) env) (canonRows x n) := by
  set env' := fill ((canonical x).ops n) env with henv'
  have he : x.eval env' = x.eval env :=
    hx _ _ fun i hi => by rw [henv', fill_canonical, ite_eq_right (by omega)]
  generalize hv : (x.eval env).val = v
  have hvQ : v < Q := hv ▸ (x.eval env).isLt
  have hcol : ∀ j < 66, env' (n + j) = canonValues x env j := fun j hj => by
    rw [henv', fill_canonical, ite_eq_left (by omega), Nat.add_sub_cancel_left]
  have hbit : ∀ i < 64, env' (n + i) = Fin.ofNat Q (bitOf v i) :=
    fun i hi => by rw [hcol i (by omega), canonValues, ite_eq_left hi, hv]
  have hbitval : ∀ i < 64, (env' (n + i)).val = v / 2 ^ i % 2 :=
    fun i hi => by rw [hbit i hi, val_ofNat_small (ofNat_bitOf_lt v i), bitOf]
  set d : Fin Q := Fin.ofNat Q (v / 2 ^ 6) - Fin.ofNat Q maxTop with hd
  set s : ℕ := bitOf v 3 + bitOf v 4 + bitOf v 5 + (bitOf v 0 + bitOf v 1) * bitOf v 2 with hs
  have hp : env' (n + 64) = Fin.ofNat Q ((bitOf v 0 + bitOf v 1) * bitOf v 2) := by
    rw [hcol 64 (by norm_num), canonValues, ite_eq_right (by norm_num), ite_eq_left rfl, hv]
  have hinv : env' (n + 65) = Fin.ofNat Q s * d ^ (Q - 2) := by
    rw [hcol 65 (by norm_num), canonValues, ite_eq_right (by norm_num), ite_eq_right (by norm_num),
      hv]
  have hbit2 : ∀ i, bitOf v i ≤ 1 := fun i => Nat.le_of_lt_succ (Nat.mod_lt _ (by norm_num))
  have hQ := Q_val
  have hall := wsum_digits (env := env') (n := n) (v := v) 64 fun i hi => hbitval i hi
  rw [Nat.mod_eq_of_lt (by omega)] at hall
  have htop := wsum_digits (env := env') (n := n + 6) (v := v / 2 ^ 6) 58 fun i hi => by
    rw [Nat.add_assoc, hbitval (6 + i) (by omega), Nat.div_div_eq_div_mul, ← pow_add]
  rw [Nat.mod_eq_of_lt (Nat.div_lt_of_lt_mul (by norm_num; omega))] at htop
  have hgap : (topGap n).eval env' = d := by
    apply toZ_injective
    rw [topGap, Lin.eval_sub, Lin.eval_ofConst, hd, toZ_sub, toZ_sub, toZ_eval_weighted, htop,
      toZ_ofNat, toZ_ofNat]
  rw [canonRows, rowsHold_append]
  refine ⟨fun r hr => ?_, ?_⟩
  · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hi
    simp only [Row.bit_holds, Lin.eval_var, bitF, hbit i hi, bitOf]
    rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ i) with h | h <;> rw [h]
    · exact Or.inl rfl
    · exact Or.inr rfl
  simp only [rowsHold_cons, rowsHold_nil, and_true]
  refine ⟨?_, ?_, ?_⟩
  · rw [Row.equal_holds, he]
    apply toZ_injective
    rw [toZ_eval_weighted, hall, toZ_eq_val, hv]
  · have hb0 : env' n = Fin.ofNat Q (bitOf v 0) := hbit 0 (by norm_num)
    simp only [Row.product_holds, Lin.eval_add, Lin.eval_var, bitF, Nat.add_zero, hb0,
      hbit 1 (by norm_num), hbit 2 (by norm_num), hp]
    rcases Nat.le_one_iff_eq_zero_or_eq_one.mp (hbit2 2) with h2 | h2 <;> rw [h2] <;>
      apply toZ_injective <;> simp only [toZ_mul, toZ_add, toZ_ofNat] <;> push_cast <;> ring
  · simp only [Row.product_holds, lowExcess, Lin.eval_add, Lin.eval_var, bitF, hgap, hinv,
      hbit 3 (by norm_num), hbit 4 (by norm_num), hbit 5 (by norm_num), hp]
    have hsum : Fin.ofNat Q (bitOf v 3) + Fin.ofNat Q (bitOf v 4) + Fin.ofNat Q (bitOf v 5) +
        Fin.ofNat Q ((bitOf v 0 + bitOf v 1) * bitOf v 2) = Fin.ofNat Q s := by
      apply toZ_injective
      simp only [toZ_add, toZ_ofNat, hs]
      push_cast
      ring
    rw [hsum]
    by_cases hd0 : d = 0
    · -- the top bits are all ones, so `x < q` puts the low six bits below 5
      have hT : v / 2 ^ 6 = maxTop := by
        have h1 := congrArg Fin.val (sub_eq_zero.mp (hd ▸ hd0))
        rwa [val_ofNat_small (by omega),
          val_ofNat_small (by rw [Q_val, maxTop_val]; norm_num)] at h1
      have hlow : v % 64 < 5 := by
        have := Nat.mod_add_div v 64
        rw [show (64 : ℕ) = 2 ^ 6 from rfl, hT, maxTop_val] at this
        omega
      have hs0 : s = 0 := by
        have h3 : v / 8 % 2 = 0 := by omega
        have h4 : v / 16 % 2 = 0 := by omega
        have h5 : v / 32 % 2 = 0 := by omega
        have h2 : v / 4 % 2 = 0 ∨ (v % 2 = 0 ∧ v / 2 % 2 = 0) := by omega
        simp only [hs, bitOf, pow_zero, pow_one, Nat.div_one, show (2 : ℕ) ^ 2 = 4 from rfl,
          show (2 : ℕ) ^ 3 = 8 from rfl, show (2 : ℕ) ^ 4 = 16 from rfl,
          show (2 : ℕ) ^ 5 = 32 from rfl, h3, h4, h5]
        rcases h2 with h2 | ⟨h0, h1⟩
        · rw [h2, Nat.mul_zero]
        · rw [h0, h1, Nat.zero_add, Nat.zero_mul]
      rw [hs0, hd0]
      simp only [mul_zero, Fin.ofNat_zero]
    · rw [show Fin.ofNat Q s * d ^ (Q - 2) * d = Fin.ofNat Q s * (d * d ^ (Q - 2)) by ring,
        mul_pow_sub_two hd0, mul_one]

/-- The decomposition as a formal circuit, for `x` depending only on the columns below its start. -/
def canonicalCircuit (x : Lin Q) : FormalCircuit Q ℕ where
  main := canonical x
  Assumptions n := x.DependsBelow n
  Spec n env := CanonSpec x n env
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := canonical_sound x n env (by rwa [rows_canonical] at h)
  complete n env hx _ :=
    ⟨agreesOutside_batch _ _ _ _ n env, by rw [rows_canonical]; exact canonical_complete x n hx env⟩
  rows_depend n hx := by
    rw [rows_canonical, width_canonical]
    exact canonRows_depends x n hx

end ProtogaLattice.Exec.Circuit
