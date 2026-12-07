import ProtogaLattice.Implementation.Circuits.Assembly.Canonical
import ProtogaLattice.Implementation.Transcript.Encoding.Bytes

/-!
# The sampler of `C`: SuperNeo's wide reduction

Decision records: `paper/decisions/DR-023-challenge-decoder.md`, decision 4, and
`paper/decisions/DR-019-cubic-rows.md`. Ported from SuperNeo's
`NightstreamFPrime/Gadgets/Sampling/WideReduction.lean` and its `Soundness.lean` (SuperNeo PR 266
at `dd6754c`, Apache-2.0; see `NOTICE`): the five canonical decompositions, the quotient and the
digits, and the check rows modulo SuperNeo's seven moduli near `2^50`, with the argument through
the Chinese remainder theorem. Here a row with `s = 0` is `a · b = c`, and each digit is one column
checked by products of forms where SuperNeo uses bits, and each coefficient's column is its digit
less 2.

A challenge of `C = [−2, 2]^64` is `challengeOfDraw` of five squeezed elements `x_k`
(`Implementation.Transcript.Encoding.Bytes`): with `N = Σ_k q^k val(x_k)`, coefficient `h` is digit `h` of `N` in base 5,
minus 2.

* `drawFC xs`: the canonical decompositions of the five elements (`Implementation.Circuits.Assembly.Canonical`), 66 columns
  and 67 rows each, then `wideFC` on their 320 bits `b_{k,i}`: 838 columns and 850 rows.
* `wideFC`, from its start `m`, 508 columns and 515 rows:
  - coefficient `c_h = D_h − 2` in column `m + h`, `w_h = c_h³ − c_h` in column `m + 64 + h` and
    `s_h = c_h²` in column `m + 286 + h`, with the rows `c · c = s`, `c · (s − 1) = w` and
    `w · (s − 4) = 0`, which hold exactly when `c ∈ [−2, 2]` (`quinaryRows`);
  - the quotient `N / 5^64` as 109 base-3 digits `T_j ∈ {0, 1, 2}` from column `m + 128`, each with
    `u_j = T_j (T_j − 1)` in column `m + 350 + j` and the rows `T · (T − 1) = u` and
    `u · (T − 2) = 0` (`ternaryRows`), since `5^64 · 3^109 > q^5`;
  - for each modulus `m_r`, seven base-3 digits `K_{r,j}`, each with its `u` and its two rows, and
    the row
    `Σ (2^i q^k mod m_r) b_{k,i} + 692 m_r = Σ (5^h mod m_r) D_h + Σ (5^64 3^j mod m_r) T_j +
    m_r Σ 3^j K_{r,j}` (`checkRow`).
* `wide_sound`: both sides of a check row stay below `q`, so it holds over the integers, and the
  bits' number and `5^64 Σ 3^j T_j + Σ 5^h D_h` agree mod `m_r`. The moduli are pairwise coprime
  and their product exceeds both (`modEq_modulusProd`), so the two are equal and `D_h` is digit `h`
  of `N mod 5^64`. `drawFC_sound`: the coefficients are `challengeOfDraw`'s.
* `wide_complete`: the prover's digits are `N`'s, computed from the five elements by
  `Expr.ofLimbs`, and its check digits are those of `(left side − result side) / m_r`. Every row
  holds, from any assignment (`drawFC_noPre`).

Each coefficient is one column. The per-coefficient residue mod 5 this replaced took 76 columns and
79 rows a coefficient, 4,864 and 5,056 a challenge, and SuperNeo's layout with bits takes 845
rows.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

local notation "Q" => Params.v1Modulus

/-! ## Naturals below `q` -/

/-- Two natural numbers below `q` that agree in `ZMod q` are equal. -/
theorem natEq_of_cast {a c : ℕ} (ha : a < Q) (hc : c < Q) (h : (a : ZMod Q) = c) : a = c := by
  have := congrArg ZMod.val h
  rwa [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hc] at this

/-- An element whose image in `ZMod q` is a small natural number `k` has value `k`. -/
theorem val_eq_of_toZ {a : Fin Q} {k : ℕ} (hk : k < Q) (h : toZ a = (k : ZMod Q)) : a.val = k :=
  eq_of_toZ_natCast hk h

/-! ## Digits -/

/-- `Σ_{i<k} b^i d_i`. -/
def dsum (b : ℕ) (d : ℕ → ℕ) (k : ℕ) : ℕ :=
  ((List.range k).map fun i => b ^ i * d i).sum

theorem dsum_succ (b : ℕ) (d : ℕ → ℕ) (k : ℕ) : dsum b d (k + 1) = dsum b d k + b ^ k * d k := by
  simp [dsum, List.range_succ]

/-- The base-`b` digits of `v` sum back to `v mod b^k`. -/
theorem dsum_digits (b v : ℕ) : ∀ k, dsum b (fun i => v / b ^ i % b) k = v % b ^ k
  | 0 => by simp [dsum, Nat.mod_one]
  | k + 1 => by rw [dsum_succ, dsum_digits b v k, Nat.mod_pow_succ]

theorem dsum_lt {b : ℕ} {d : ℕ → ℕ} : ∀ k, (∀ i < k, d i < b) → dsum b d k < b ^ k
  | 0, _ => by simp [dsum]
  | k + 1, h => by
    rw [dsum_succ, pow_succ]
    have h1 := dsum_lt k fun i hi => h i (by omega)
    have h2 : d k + 1 ≤ b := h k (by omega)
    nlinarith

/-- Digit `h` of a digit sum with digits below `b` is `d_h`. -/
theorem dsum_digit {b : ℕ} {d : ℕ → ℕ} : ∀ k, (∀ i < k, d i < b) → ∀ h < k,
    dsum b d k / b ^ h % b = d h
  | 0, _, _, hh => absurd hh (Nat.not_lt_zero _)
  | k + 1, hd, h, hh => by
    have hb : 0 < b := lt_of_le_of_lt (Nat.zero_le _) (hd 0 (by omega))
    rw [dsum_succ]
    rcases Nat.lt_succ_iff_lt_or_eq.mp hh with hh | rfl
    · obtain ⟨e, he⟩ : ∃ e, k = h + 1 + e := ⟨k - h - 1, by omega⟩
      rw [he, show b ^ (h + 1 + e) * d (h + 1 + e) = b ^ h * (b * (b ^ e * d (h + 1 + e))) by ring,
        Nat.add_mul_div_left _ _ (Nat.pow_pos hb), Nat.add_mul_mod_self_left, ← he]
      exact dsum_digit k (fun i hi => hd i (by omega)) h hh
    · rw [Nat.add_mul_div_left _ _ (Nat.pow_pos hb),
        Nat.div_eq_of_lt (dsum_lt _ fun i hi => hd i (by omega)), Nat.zero_add,
        Nat.mod_eq_of_lt (hd _ (by omega))]

/-- Division by `b^e`, as `e` divisions by `b`: each divisor is one word of a package. -/
def divPow (b e : ℕ) : List NatOp :=
  List.replicate e (.div b)

theorem foldl_divPow (b e v : ℕ) :
    (divPow b e).foldl (fun v o => o.apply v) v = v / b ^ e := by
  induction e generalizing v with
  | zero => simp [divPow]
  | succ e ih =>
    rw [divPow, List.replicate_succ, List.foldl_cons, ← divPow, ih]
    simp only [NatOp.apply, Nat.div_div_eq_div_mul, pow_succ']

/-! ## Linear forms with natural coefficients -/

/-- `Σ_t c_t f_t` over terms `(c_t, f_t)`. -/
def lsum : List (ℕ × Lin Q) → Lin Q
  | [] => 0
  | t :: ts => Lin.smul (Fin.ofNat Q t.1) t.2 + lsum ts

/-- `Σ_t c_t · val(f_t)`, a natural number. -/
def lval (env : Env Q) (ts : List (ℕ × Lin Q)) : ℕ :=
  (ts.map fun t => t.1 * (t.2.eval env).val).sum

theorem toZ_eval_lsum (env : Env Q) : ∀ ts, toZ ((lsum ts).eval env) = (lval env ts : ZMod Q)
  | [] => by simp [lsum, lval, toZ_zero]
  | t :: ts => by
    rw [lsum, Lin.eval_add, Lin.eval_smul, toZ_add, toZ_mul, toZ_ofNat, toZ_eval_lsum env ts,
      toZ_eq_val]
    simp only [lval, List.map_cons, List.sum_cons]
    push_cast
    ring

theorem lval_append (env : Env Q) (a b : List (ℕ × Lin Q)) :
    lval env (a ++ b) = lval env a + lval env b := by
  simp [lval]

theorem lval_flatMap {α : Type} (env : Env Q) (L : List α) (g : α → List (ℕ × Lin Q)) :
    lval env (L.flatMap g) = (L.map fun a => lval env (g a)).sum := by
  induction L with
  | nil => simp [lval]
  | cons a L ih => rw [List.flatMap_cons, lval_append, ih, List.map_cons, List.sum_cons]

/-- With every coefficient at most `c` and every value at most `B`, the sum is at most
`len · c · B`. -/
theorem lval_le (env : Env Q) (c B : ℕ) :
    ∀ ts : List (ℕ × Lin Q), (∀ t ∈ ts, t.1 ≤ c ∧ (t.2.eval env).val ≤ B) →
      lval env ts ≤ ts.length * (c * B)
  | [], _ => by simp [lval]
  | t :: ts, h => by
    have h1 := h t (List.mem_cons_self ..)
    have h2 := lval_le env c B ts fun t' ht' => h t' (List.mem_cons_of_mem _ ht')
    simp only [lval, List.map_cons, List.sum_cons, List.length_cons] at h2 ⊢
    have : t.1 * (t.2.eval env).val ≤ c * B := Nat.mul_le_mul h1.1 h1.2
    nlinarith

/-- The terms with their coefficients reduced mod `m`. -/
def reduce (m : ℕ) (ts : List (ℕ × Lin Q)) : List (ℕ × Lin Q) :=
  ts.map fun t => (t.1 % m, t.2)

theorem lval_reduce (env : Env Q) (m : ℕ) :
    ∀ ts, lval env (reduce m ts) ≡ lval env ts [MOD m]
  | [] => rfl
  | t :: ts => by
    simp only [reduce, lval, List.map_cons, List.sum_cons] at lval_reduce ⊢
    exact ((Nat.mod_modEq _ _).mul_right _).add (lval_reduce env m ts)

theorem length_reduce (m : ℕ) (ts : List (ℕ × Lin Q)) : (reduce m ts).length = ts.length :=
  List.length_map _

theorem mem_reduce {m : ℕ} {ts : List (ℕ × Lin Q)} {t : ℕ × Lin Q} (h : t ∈ reduce m ts) :
    ∃ t' ∈ ts, t = (t'.1 % m, t'.2) := by
  obtain ⟨t', ht', rfl⟩ := List.mem_map.mp h
  exact ⟨t', ht', rfl⟩

theorem lsum_dependsBelow {n : ℕ} :
    ∀ ts : List (ℕ × Lin Q), (∀ t ∈ ts, t.2.DependsBelow n) → (lsum ts).DependsBelow n
  | [], _ => Lin.dependsBelow_zero n
  | t :: ts, h => ((h t (List.mem_cons_self ..)).smul _).add
      (lsum_dependsBelow ts fun t' ht' => h t' (List.mem_cons_of_mem _ ht'))

/-! ## The rows -/

/-- SuperNeo's seven moduli near `2^50`, pairwise coprime. -/
def modulus : Fin 7 → ℕ :=
  ![1125899906842623, 1125899906842621, 1125899906842619, 1125899906842615, 1125899906842613,
    1125899906842609, 1125899906842607]

theorem modulus_lt (r : Fin 7) : modulus r < 2 ^ 50 := by
  fin_cases r <;> decide

theorem modulus_pos (r : Fin 7) : 0 < modulus r := by
  fin_cases r <;> decide

/-- The moduli's product. -/
def modulusProd : ℕ :=
  modulus 0 * modulus 1 * modulus 2 * modulus 3 * modulus 4 * modulus 5 * modulus 6

/-- The Chinese remainder theorem on the seven moduli. -/
theorem modEq_modulusProd {a b : ℕ} (h : ∀ r, a ≡ b [MOD modulus r]) : a ≡ b [MOD modulusProd] := by
  have c1 := (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨h 0, h 1⟩
  have c2 := (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨c1, h 2⟩
  have c3 := (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨c2, h 3⟩
  have c4 := (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨c3, h 4⟩
  have c5 := (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨c4, h 5⟩
  exact (Nat.modEq_and_modEq_iff_modEq_mul (by decide)).mp ⟨c5, h 6⟩

/-- The check rows' bias, `4 · 173`: the result side is below `692 m_r`, so the left side with
`692 m_r` added is at least the result side. -/
abbrev bias : ℕ := 692

section Rows

variable (s m : ℕ)

/-- The 320 bits of the five decompositions from `s`: bit `i` of element `k` at column
`s + 66 k + i`, weighted `2^i q^k`. -/
def drawTerms : List (ℕ × Lin Q) :=
  (List.range 5).flatMap fun k => (List.range 64).map fun i => (2 ^ i * Q ^ k, .var (s + 66 * k + i))

/-- The result from `m`: coefficient `h` as `c_h + 2`, weighted `5^h`, then quotient digit `j`,
weighted `5^64 3^j`. -/
def resultTerms : List (ℕ × Lin Q) :=
  (List.range 64).map (fun h => (5 ^ h, .var (m + h) + .ofConst (Fin.ofNat Q 2))) ++
    (List.range 109).map fun j => (5 ^ 64 * 3 ^ j, .var (m + 128 + j))

/-- Modulus `r`'s check digits from `m`, digit `j` weighted `m_r 3^j`. -/
def checkTerms (r : Fin 7) : List (ℕ × Lin Q) :=
  (List.range 7).map fun j => (modulus r * 3 ^ j, .var (m + 237 + 7 * r + j))

/-- The left side of check row `r` less its result side: `m_r` times its check value. -/
def checkGap (r : Fin 7) : Lin Q :=
  lsum (reduce (modulus r) (drawTerms s)) + .ofConst (Fin.ofNat Q (modulus r * bias)) -
    lsum (reduce (modulus r) (resultTerms m))

/-- Check row `r`: `Σ (2^i q^k mod m_r) b + bias · m_r = Σ (5^h mod m_r) D_h +
Σ (5^64 3^j mod m_r) T_j + m_r Σ 3^j K_{r,j}`. -/
def checkRow (r : Fin 7) : Row Q :=
  Row.equal (lsum (reduce (modulus r) (drawTerms s)) + .ofConst (Fin.ofNat Q (modulus r * bias)))
    (lsum (reduce (modulus r) (resultTerms m)) + lsum (checkTerms m r))

/-- `c ∈ [−2, 2]` with `s = c²` and `w = c³ − c`: `c · c = s`, `c · (s − 1) = w` and
`w · (s − 4) = 0`. -/
def quinaryRows (c w s : Lin Q) : List (Row Q) :=
  [Row.product c c s, Row.product c (s - .ofConst 1) w,
    Row.product w (s - .ofConst (Fin.ofNat Q 4)) 0]

/-- `t ∈ {0, 1, 2}` with `u = t (t − 1)`: `t · (t − 1) = u` and `u · (t − 2) = 0`. -/
def ternaryRows (t u : Lin Q) : List (Row Q) :=
  [Row.product t (t - .ofConst 1) u, Row.product u (t - .ofConst (Fin.ofNat Q 2)) 0]

/-- The 64 coefficients' three rows each, the 109 quotient digits' and the 49 check digits' two
rows each, and the seven check rows. -/
def wideRows : List (Row Q) :=
  (List.range 64).flatMap (fun h => quinaryRows (.var (m + h)) (.var (m + 64 + h))
      (.var (m + 286 + h))) ++
    (List.range 158).flatMap (fun j => ternaryRows (.var (m + 128 + j)) (.var (m + 350 + j))) ++
    (List.finRange 7).map (checkRow s m)

end Rows

/-! ## The prover's values -/

section Values

variable (xs : Fin 5 → Lin Q) (s m : ℕ)

/-- `ops` applied to `N = Σ_k q^k val(x_k)`. -/
def drawExpr (ops : List NatOp) : Expr Q :=
  .ofLimbs 5 (fun k => .lin (xs k)) ops

/-- Coefficient `h`: digit `h` of `N` in base 5, minus 2. -/
def coeffExpr (h : ℕ) : Expr Q :=
  .sub (drawExpr xs (divPow 5 h ++ [.mod 5])) (.const (Fin.ofNat Q 2))

/-- The first batch: the 64 coefficients, their cubes less themselves, and the 109 base-3 digits of
`N / 5^64`. -/
def digitExprs (j : ℕ) : Expr Q :=
  if j < 64 then coeffExpr xs j
  else if j < 128 then .sub (.pow (coeffExpr xs (j - 64)) 3) (coeffExpr xs (j - 64))
  else drawExpr xs (divPow 5 64 ++ divPow 3 (j - 128) ++ [.mod 3])

/-- The second batch: for modulus `r = j / 7`, digit `j mod 7` in base 3 of the check value. -/
def checkExprs (j : ℕ) : Expr Q :=
  .ofNat (.lin (checkGap s m (Fin.ofNat 7 (j / 7))))
    (.div (modulus (Fin.ofNat 7 (j / 7))) :: divPow 3 (j % 7) ++ [.mod 3])

/-- The third batch: each coefficient's square, then `T (T − 1)` of each of the 158 digits. -/
def auxExprs (j : ℕ) : Expr Q :=
  if j < 64 then .mul (.lin (.var (m + j))) (.lin (.var (m + j)))
  else .mul (.lin (.var (m + 128 + (j - 64)))) (.sub (.lin (.var (m + 128 + (j - 64)))) (.const 1))

/-- The wide reduction from `m` on the decompositions from `s`: 237 columns of digits, 49 of check
digits, 222 of squares and digit products, then the rows. Its result is the coefficients'
columns. -/
def wide : Program Q (Fin 64 → Lin Q) := fun m =>
  (fun h => .var (m + h), m + 508,
    [.witness m 237 (.exprs (digitExprs xs)), .witness (m + 237) 49 (.exprs (checkExprs s m)),
      .witness (m + 286) 222 (.exprs (auxExprs m))] ++ (wideRows s m).map .row)

theorem rows_witnessBatches (r₁ r₂ r₃ : Recipe Q) (rs : List (Row Q)) :
    rows ([Op.witness m 237 r₁, Op.witness (m + 237) 49 r₂, Op.witness (m + 286) 222 r₃] ++
      rs.map Op.row) = rs := by
  rw [rows_append, rows_map_row]
  rfl

theorem rows_wide : rows ((wide xs s).ops m) = wideRows s m :=
  rows_witnessBatches m (.exprs (digitExprs xs)) (.exprs (checkExprs s m))
    (.exprs (auxExprs m)) (wideRows s m)

theorem width_wide : width ((wide xs s).ops m) = 508 := by
  show width ([Op.witness m 237 _, Op.witness (m + 237) 49 _, Op.witness (m + 286) 222 _] ++
    (wideRows s m).map Op.row) = _
  rw [width_append, width_map_row]
  rfl

/-- The assignment after the digits' batch. -/
def wideFill₁ (env : Env Q) : Env Q := fun i =>
  if m ≤ i ∧ i < m + 237 then (digitExprs xs (i - m)).eval env else env i

/-- The assignment after the check digits' batch. -/
def wideFill₂ (env : Env Q) : Env Q := fun i =>
  if m + 237 ≤ i ∧ i < m + 237 + 49 then (checkExprs s m (i - (m + 237))).eval (wideFill₁ xs m env)
  else wideFill₁ xs m env i

theorem fill_wide (env : Env Q) (i : ℕ) : fill ((wide xs s).ops m) env i =
    if m + 286 ≤ i ∧ i < m + 286 + 222 then (auxExprs m (i - (m + 286))).eval (wideFill₂ xs s m env)
    else wideFill₂ xs s m env i := by
  show fill ([Op.witness m 237 _, Op.witness (m + 237) 49 _, Op.witness (m + 286) 222 _] ++
    (wideRows s m).map Op.row) env i = _
  rw [fill_append, fill_map_row]
  rfl

end Values

/-! ## Soundness -/

/-- An element whose image in `ZMod q` is one of `0, …, k` has value at most `k`. -/
theorem val_le_of_toZ {a : Fin Q} {k : ℕ} (hk : k < Q)
    (h : ∃ d ≤ k, toZ a = (d : ZMod Q)) : a.val ≤ k := by
  obtain ⟨d, hd, he⟩ := h
  rw [val_eq_of_toZ (by omega) he]
  exact hd

/-- The quinary rows keep `c ∈ [−2, 2]`: `c + 2` is at most `4`. -/
theorem quinary_sound (c w s : Lin Q) (env : Env Q) (h : RowsHold env (quinaryRows c w s)) :
    (c.eval env + Fin.ofNat Q 2).val ≤ 4 := by
  simp only [quinaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero] at h
  obtain ⟨hA, hB, hC⟩ := h
  have hA' := congrArg toZ hA
  have hB' := congrArg toZ hB
  have hC' := congrArg toZ hC
  simp only [toZ_mul, toZ_sub, toZ_one, toZ_ofNat, toZ_zero] at hA' hB' hC'
  push_cast at hC'
  refine val_le_of_toZ (by rw [Q_val]; norm_num) ?_
  rw [toZ_add, toZ_ofNat]
  generalize toZ (c.eval env) = a at hA' hB' hC' ⊢
  generalize toZ (w.eval env) = b at hA' hB' hC'
  generalize toZ (s.eval env) = d at hA' hB' hC'
  have hp : (a + 2) * (a + 2 - 1) * (a + 2 - 2) * (a + 2 - 3) * (a + 2 - 4) = 0 := by
    linear_combination hC' + (d - 4) * hB' + a * (a * a + d - 5) * hA'
  rcases mul_eq_zero.mp hp with hp | h4
  · rcases mul_eq_zero.mp hp with hp | h3
    · rcases mul_eq_zero.mp hp with hp | h2
      · rcases mul_eq_zero.mp hp with h0 | h1
        · exact ⟨0, by norm_num, by push_cast; linear_combination h0⟩
        · exact ⟨1, by norm_num, by push_cast; linear_combination h1⟩
      · exact ⟨2, by norm_num, by push_cast; linear_combination h2⟩
    · exact ⟨3, by norm_num, by push_cast; linear_combination h3⟩
  · exact ⟨4, le_rfl, by push_cast; linear_combination h4⟩

/-- The ternary rows keep `t ∈ {0, 1, 2}`. -/
theorem ternary_sound (t u : Lin Q) (env : Env Q) (h : RowsHold env (ternaryRows t u)) :
    (t.eval env).val ≤ 2 := by
  simp only [ternaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero] at h
  obtain ⟨hA, hB⟩ := h
  have hA' := congrArg toZ hA
  have hB' := congrArg toZ hB
  simp only [toZ_mul, toZ_sub, toZ_one, toZ_ofNat, toZ_zero] at hA' hB'
  push_cast at hB'
  refine val_le_of_toZ (by rw [Q_val]; norm_num) ?_
  generalize toZ (t.eval env) = a at hA' hB' ⊢
  generalize toZ (u.eval env) = b at hA' hB'
  have hp : a * (a - 1) * (a - 2) = 0 := by linear_combination hB' + (a - 2) * hA'
  rcases mul_eq_zero.mp hp with hp | h2
  · rcases mul_eq_zero.mp hp with h0 | h1
    · exact ⟨0, by norm_num, by push_cast; linear_combination h0⟩
    · exact ⟨1, by norm_num, by push_cast; linear_combination h1⟩
  · exact ⟨2, le_rfl, by push_cast; linear_combination h2⟩

theorem length_drawTerms (s : ℕ) : (drawTerms s).length = 320 := by
  simp [drawTerms, List.length_flatMap]

theorem length_resultTerms (m : ℕ) : (resultTerms m).length = 173 := by
  simp [resultTerms]

theorem length_checkTerms (m : ℕ) (r : Fin 7) : (checkTerms m r).length = 7 := by
  simp [checkTerms]

theorem lval_reduce_le (env : Env Q) (m B : ℕ) (hm : 0 < m) (ts : List (ℕ × Lin Q))
    (h : ∀ t ∈ ts, (t.2.eval env).val ≤ B) :
    lval env (reduce m ts) ≤ ts.length * ((m - 1) * B) := by
  rw [← length_reduce m ts]
  refine lval_le env _ _ _ fun t ht => ?_
  obtain ⟨t', ht', rfl⟩ := mem_reduce ht
  exact ⟨Nat.le_sub_one_of_lt (Nat.mod_lt _ hm), h t' ht'⟩

theorem dvd_lval_checkTerms (env : Env Q) (m : ℕ) (r : Fin 7) :
    modulus r ∣ lval env (checkTerms m r) := by
  refine List.dvd_sum fun x hx => ?_
  obtain ⟨t, ht, rfl⟩ := List.mem_map.mp hx
  obtain ⟨j, -, rfl⟩ := List.mem_map.mp ht
  exact (dvd_mul_right _ _).mul_right _

/-- Check row `r` holds over the integers, so the bits' number and the result agree mod `m_r`. -/
theorem check_sound (s m : ℕ) (r : Fin 7) (env : Env Q)
    (hb : ∀ t ∈ drawTerms s, (t.2.eval env).val ≤ 1)
    (hr : ∀ t ∈ resultTerms m, (t.2.eval env).val ≤ 4)
    (hk : ∀ t ∈ checkTerms m r, (t.2.eval env).val ≤ 2) (h : (checkRow s m r).Holds env) :
    lval env (drawTerms s) ≡ lval env (resultTerms m) [MOD modulus r] := by
  have hm := modulus_pos r
  have hm50 := modulus_lt r
  rw [checkRow, Row.equal_holds] at h
  have h' := congrArg toZ h
  simp only [Lin.eval_add, Lin.eval_ofConst, toZ_add, toZ_eval_lsum, toZ_ofNat] at h'
  rw [← Nat.cast_add, ← Nat.cast_add] at h'
  have hL := lval_reduce_le env (modulus r) 1 hm _ hb
  have hR := lval_reduce_le env (modulus r) 4 hm _ hr
  have hK : lval env (checkTerms m r) ≤ 7 * (modulus r * 3 ^ 6 * 2) := by
    rw [← length_checkTerms m r]
    refine lval_le env _ _ _ fun t ht => ⟨?_, hk t ht⟩
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
    exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by norm_num) (by simp at hj; omega))
  rw [length_drawTerms] at hL
  rw [length_resultTerms] at hR
  have hQ := Q_val
  rw [show bias = 692 from rfl] at h'
  have heq := natEq_of_cast (by omega) (by omega) h'
  have e1 := (lval_reduce env (modulus r) (drawTerms s)).add
    (Nat.modEq_zero_iff_dvd.mpr (dvd_mul_right (modulus r) bias))
  have e2 := (lval_reduce env (modulus r) (resultTerms m)).add
    (Nat.modEq_zero_iff_dvd.mpr (dvd_lval_checkTerms env m r))
  rw [heq, Nat.add_zero] at e1
  rw [Nat.add_zero] at e2
  exact e1.symm.trans e2

theorem lval_drawTerms (env : Env Q) (s : ℕ) :
    lval env (drawTerms s) =
      ((List.range 5).map fun k => Q ^ k * wsum (2 ^ ·) env (s + 66 * k) 64).sum := by
  rw [drawTerms, lval_flatMap]
  refine congrArg List.sum (List.map_congr_left fun k _ => ?_)
  simp only [lval, wsum, List.map_map, Function.comp_def, Lin.eval_var]
  rw [← List.sum_map_mul_left]
  refine congrArg List.sum (List.map_congr_left fun i _ => ?_)
  rw [Nat.add_assoc]
  ring

theorem lval_resultTerms (env : Env Q) (m : ℕ) :
    lval env (resultTerms m) = dsum 5 (fun h => (env (m + h) + Fin.ofNat Q 2).val) 64 +
      5 ^ 64 * dsum 3 (fun j => (env (m + 128 + j)).val) 109 := by
  rw [resultTerms, lval_append]
  refine congrArg₂ (· + ·) ?_ ?_
  · simp only [lval, dsum, List.map_map, Function.comp_def, Lin.eval_add, Lin.eval_var,
      Lin.eval_ofConst]
  · simp only [lval, dsum, List.map_map, Function.comp_def, Lin.eval_var]
    rw [← List.sum_map_mul_left]
    refine congrArg List.sum (List.map_congr_left fun j _ => ?_)
    ring

theorem lval_checkTerms (env : Env Q) (m : ℕ) (r : Fin 7) :
    lval env (checkTerms m r) =
      modulus r * dsum 3 (fun j => (env (m + 237 + 7 * r + j)).val) 7 := by
  simp only [checkTerms, lval, dsum, List.map_map, Function.comp_def, Lin.eval_var]
  rw [← List.sum_map_mul_left]
  refine congrArg List.sum (List.map_congr_left fun j _ => ?_)
  ring

/-- `(d : ℤ) − 2` in `F_q` from the value `d` of `c + 2`. -/
theorem ofInt_sub_two (c : Fin Q) : ofInt (((c + Fin.ofNat Q 2).val : ℤ) - 2) = c := by
  apply toZ_injective
  have h := toZ_eq_val (c + Fin.ofNat Q 2)
  rw [toZ_add, toZ_ofNat] at h
  rw [toZ_ofInt]
  push_cast
  linear_combination -h

/-- The wide reduction's rows, with bits in the decompositions' bit columns, put in column `m + h`
digit `h` of `N mod 5^64` in base 5, minus 2, where `N = Σ_k q^k Σ_i 2^i b_{k,i}`. -/
theorem decode_of_digit_bounds (s m : ℕ) (env : Env Q)
    (hbits : ∀ k < 5, ∀ i < 64, env (s + 66 * k + i) = 0 ∨ env (s + 66 * k + i) = 1)
    (hD : ∀ h < 64, (env (m + h) + Fin.ofNat Q 2).val ≤ 4)
    (hT : ∀ j < 158, (env (m + 128 + j)).val ≤ 2)
    (hc : RowsHold env ((List.finRange 7).map (checkRow s m))) (h' : ℕ) (hh : h' < 64) :
    env (m + h') = ofInt (((lval env (drawTerms s) % 5 ^ 64 / 5 ^ h' % 5 : ℕ) : ℤ) - 2) := by
  have hb : ∀ t ∈ drawTerms s, (t.2.eval env).val ≤ 1 := by
    intro t ht
    obtain ⟨k, hk, ht⟩ := List.mem_flatMap.mp ht
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
    simp only [List.mem_range] at hk hi
    simp only [Lin.eval_var]
    exact val_le_one (hbits k hk i hi)
  have hr : ∀ t ∈ resultTerms m, (t.2.eval env).val ≤ 4 := by
    intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨h, hh, rfl⟩ := List.mem_map.mp ht
      simp only [Lin.eval_add, Lin.eval_var, Lin.eval_ofConst]
      exact hD h (List.mem_range.mp hh)
    · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
      simp only [Lin.eval_var]
      exact (hT j (by simp only [List.mem_range] at hj; omega)).trans (by norm_num)
  have hk : ∀ r : Fin 7, ∀ t ∈ checkTerms m r, (t.2.eval env).val ≤ 2 := by
    intro r t ht
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
    simp only [List.mem_range] at hj
    have := hT (109 + 7 * r + j) (by omega)
    simp only [Lin.eval_var]
    rwa [show m + 128 + (109 + 7 * r + j) = m + 237 + 7 * r + j by omega] at this
  have hcrt := modEq_modulusProd fun r =>
    check_sound s m r env hb hr (hk r) (hc _ (List.mem_map.mpr ⟨r, List.mem_finRange r, rfl⟩))
  have hN : lval env (drawTerms s) < modulusProd := by
    have := lval_le env (2 ^ 63 * Q ^ 4) 1 _ fun t ht => by
      refine ⟨?_, hb t ht⟩
      obtain ⟨k, hk, ht⟩ := List.mem_flatMap.mp ht
      obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
      simp only [List.mem_range] at hk hi
      exact Nat.mul_le_mul (Nat.pow_le_pow_right (by norm_num) (by omega))
        (Nat.pow_le_pow_right (by rw [Q_val]; norm_num) (by omega))
    rw [length_drawTerms] at this
    exact lt_of_le_of_lt this (by decide)
  have hR : lval env (resultTerms m) < modulusProd := by
    have := lval_le env (5 ^ 64 * 3 ^ 108) 4 _ fun t ht => by
      refine ⟨?_, hr t ht⟩
      rcases List.mem_append.mp ht with ht | ht
      · obtain ⟨h, hh, rfl⟩ := List.mem_map.mp ht
        simp only [List.mem_range] at hh
        exact le_trans (Nat.pow_le_pow_right (by norm_num) (by omega : h ≤ 64))
          (Nat.le_mul_of_pos_right _ (by norm_num))
      · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
        simp only [List.mem_range] at hj
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by norm_num) (by omega))
    rw [length_resultTerms] at this
    exact lt_of_le_of_lt this (by decide)
  have heq : lval env (drawTerms s) = lval env (resultTerms m) := by
    unfold Nat.ModEq at hcrt
    rwa [Nat.mod_eq_of_lt hN, Nat.mod_eq_of_lt hR] at hcrt
  have hD5 : ∀ i < 64, (fun h => (env (m + h) + Fin.ofNat Q 2).val) i < 5 := fun i hi => by
    have := hD i hi
    simp only
    omega
  rw [heq, lval_resultTerms, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (dsum_lt 64 hD5),
    dsum_digit 64 hD5 h' hh, ofInt_sub_two]

theorem wide_sound (s m : ℕ) (env : Env Q)
    (hbits : ∀ k < 5, ∀ i < 64, env (s + 66 * k + i) = 0 ∨ env (s + 66 * k + i) = 1)
    (h : RowsHold env (wideRows s m)) (h' : ℕ) (hh : h' < 64) :
    env (m + h') = ofInt (((lval env (drawTerms s) % 5 ^ 64 / 5 ^ h' % 5 : ℕ) : ℤ) - 2) := by
  rw [wideRows, rowsHold_append, rowsHold_append] at h
  obtain ⟨⟨hq, ht⟩, hc⟩ := h
  have hD : ∀ h < 64, (env (m + h) + Fin.ofNat Q 2).val ≤ 4 := fun h hh => by
    have := quinary_sound (.var (m + h)) (.var (m + 64 + h)) (.var (m + 286 + h)) env fun r hr =>
      hq r (List.mem_flatMap.mpr ⟨h, List.mem_range.mpr hh, hr⟩)
    simpa only [Lin.eval_var] using this
  have hT : ∀ j < 158, (env (m + 128 + j)).val ≤ 2 := fun j hj => by
    have := ternary_sound (.var (m + 128 + j)) (.var (m + 350 + j)) env fun r hr =>
      ht r (List.mem_flatMap.mpr ⟨j, List.mem_range.mpr hj, hr⟩)
    simpa only [Lin.eval_var] using this
  exact decode_of_digit_bounds s m env hbits hD hT hc h' hh

/-! ## Completeness -/

/-- `N = Σ_k q^k val(x_k)`, as `drawExpr` reads it: `x_0 + q (x_1 + q (… + q x_4))`. -/
def drawNat (xs : Fin 5 → Lin Q) (env : Env Q) : ℕ :=
  Fin.foldr 5 (fun k v => ((xs k).eval env).val + Q * v) 0

theorem eval_drawExpr (xs : Fin 5 → Lin Q) (ops : List NatOp) (env : Env Q) :
    (drawExpr xs ops).eval env = Fin.ofNat Q (ops.foldl (fun v o => o.apply v) (drawNat xs env)) :=
  rfl

theorem drawNat_eq (xs : Fin 5 → Lin Q) (env : Env Q) :
    drawNat xs env = ((xs 0).eval env).val + Q * (((xs 1).eval env).val + Q * (((xs 2).eval env).val +
      Q * (((xs 3).eval env).val + Q * ((xs 4).eval env).val))) := by
  simp [drawNat, Fin.foldr_succ]

theorem drawNat_lt (xs : Fin 5 → Lin Q) (env : Env Q) : drawNat xs env < Q ^ 5 := by
  rw [drawNat_eq]
  have h0 := ((xs 0).eval env).isLt
  have h1 := ((xs 1).eval env).isLt
  have h2 := ((xs 2).eval env).isLt
  have h3 := ((xs 3).eval env).isLt
  have h4 := ((xs 4).eval env).isLt
  generalize ((xs 0).eval env).val = a0 at h0 ⊢
  generalize ((xs 1).eval env).val = a1 at h1 ⊢
  generalize ((xs 2).eval env).val = a2 at h2 ⊢
  generalize ((xs 3).eval env).val = a3 at h3 ⊢
  generalize ((xs 4).eval env).val = a4 at h4 ⊢
  have e4 : a3 + Q * a4 < Q ^ 2 := by nlinarith
  have e3 : a2 + Q * (a3 + Q * a4) < Q ^ 3 := by nlinarith
  have e2 : a1 + Q * (a2 + Q * (a3 + Q * a4)) < Q ^ 4 := by nlinarith
  nlinarith

/-- With each element's canonical bits in its decomposition, the bits' number is `N`. -/
theorem lval_drawTerms_eq (xs : Fin 5 → Lin Q) (s : ℕ) (env : Env Q)
    (hc : ∀ k : Fin 5, ((xs k).eval env).val = wsum (2 ^ ·) env (s + 66 * k) 64) :
    lval env (drawTerms s) = drawNat xs env := by
  have h0 := hc 0
  have h1 := hc 1
  have h2 := hc 2
  have h3 := hc 3
  have h4 := hc 4
  simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Nat.mul_zero, Nat.add_zero] at h0 h1 h2
  rw [lval_drawTerms, drawNat_eq, h0, h1, h2, h3, h4]
  simp only [List.range_succ, List.range_zero, List.nil_append, List.map_append, List.map_cons,
    List.map_nil, List.sum_append, List.sum_cons, List.sum_nil]
  norm_num
  ring

theorem lval_congr {env env' : Env Q} :
    ∀ ts : List (ℕ × Lin Q), (∀ t ∈ ts, t.2.eval env = t.2.eval env') → lval env ts = lval env' ts
  | [], _ => rfl
  | t :: ts, h => by
    simp only [lval, List.map_cons, List.sum_cons] at lval_congr ⊢
    rw [h t (List.mem_cons_self ..), lval_congr ts fun t' ht' => h t' (List.mem_cons_of_mem _ ht')]

theorem quinary_complete {d : ℕ} (hd : d < 5) (c w s : Lin Q) (env : Env Q)
    (hc : c.eval env = Fin.ofNat Q d - Fin.ofNat Q 2) (hw : w.eval env = c.eval env ^ 3 - c.eval env)
    (hs : s.eval env = c.eval env * c.eval env) : RowsHold env (quinaryRows c w s) := by
  simp only [quinaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero, hw, hs]
  refine ⟨trivial, by ring, ?_⟩
  apply toZ_injective
  simp only [toZ_mul, toZ_sub, toZ_pow, toZ_ofNat, toZ_zero, hc]
  interval_cases d <;> push_cast <;> ring

theorem ternary_complete {d : ℕ} (hd : d < 3) (t u : Lin Q) (env : Env Q)
    (ht : t.eval env = Fin.ofNat Q d) (hu : u.eval env = t.eval env * (t.eval env - 1)) :
    RowsHold env (ternaryRows t u) := by
  simp only [ternaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero, hu]
  refine ⟨trivial, ?_⟩
  apply toZ_injective
  simp only [toZ_mul, toZ_sub, toZ_one, toZ_ofNat, toZ_zero, ht]
  interval_cases d <;> push_cast <;> ring

/-- With the bits' number and the result both `N`, and the check digits the base-3 digits of the
check value, check row `r` holds. -/
theorem check_complete (s m : ℕ) (r : Fin 7) (env : Env Q) {N : ℕ}
    (hN : lval env (drawTerms s) = N) (hR : lval env (resultTerms m) = N)
    (hb : ∀ t ∈ drawTerms s, (t.2.eval env).val ≤ 1)
    (hr : ∀ t ∈ resultTerms m, (t.2.eval env).val ≤ 4)
    (hk : ∀ j < 7, env (m + 237 + 7 * r + j) =
      Fin.ofNat Q (((checkGap s m r).eval env).val / modulus r / 3 ^ j % 3)) :
    (checkRow s m r).Holds env := by
  have hm := modulus_pos r
  have hm50 := modulus_lt r
  have hQ := Q_val
  set Lv := lval env (reduce (modulus r) (drawTerms s)) with hLv
  set Rv := lval env (reduce (modulus r) (resultTerms m)) with hRv
  have hL := lval_reduce_le env (modulus r) 1 hm _ hb
  have hRle := lval_reduce_le env (modulus r) 4 hm _ hr
  rw [length_drawTerms, ← hLv] at hL
  rw [length_resultTerms, ← hRv] at hRle
  have hle : Rv ≤ Lv + modulus r * bias := by
    rw [show bias = 692 from rfl]
    omega
  have hG : ((checkGap s m r).eval env).val = Lv + modulus r * bias - Rv := by
    apply val_eq_of_toZ (by rw [show bias = 692 from rfl]; omega)
    simp only [checkGap, Lin.eval_sub, Lin.eval_add, Lin.eval_ofConst, toZ_sub, toZ_add,
      toZ_eval_lsum, toZ_ofNat]
    rw [Nat.cast_sub hle]
    push_cast
    ring
  have hdvd : modulus r ∣ Lv + modulus r * bias - Rv := by
    have e1 := (lval_reduce env (modulus r) (drawTerms s)).add
      (Nat.modEq_zero_iff_dvd.mpr (dvd_mul_right (modulus r) bias))
    have e2 := lval_reduce env (modulus r) (resultTerms m)
    rw [Nat.add_zero, hN] at e1
    rw [hR] at e2
    exact (Nat.modEq_iff_dvd' hle).mp (e2.trans e1.symm)
  set K := (Lv + modulus r * bias - Rv) / modulus r with hK
  have hK3 : K < 3 ^ 7 := by
    rw [hK]
    apply Nat.div_lt_of_lt_mul
    rw [show bias = 692 from rfl]
    omega
  have hKv : lval env (checkTerms m r) = Lv + modulus r * bias - Rv := by
    rw [lval_checkTerms]
    have hdig : dsum 3 (fun j => (env (m + 237 + 7 * r + j)).val) 7 = dsum 3 (fun j => K / 3 ^ j % 3) 7 := by
      simp only [dsum]
      refine congrArg List.sum (List.map_congr_left fun j hj => ?_)
      rw [hk j (List.mem_range.mp hj), hG, val_ofNat_small (by
        have := Nat.mod_lt ((Lv + modulus r * bias - Rv) / modulus r / 3 ^ j) (show 3 > 0 by norm_num)
        rw [Q_val]; omega)]
    rw [hdig, dsum_digits, Nat.mod_eq_of_lt hK3, hK, Nat.mul_div_cancel' hdvd]
  rw [checkRow, Row.equal_holds]
  apply toZ_injective
  simp only [Lin.eval_add, Lin.eval_ofConst, toZ_add, toZ_eval_lsum, toZ_ofNat]
  rw [hKv, ← hLv, ← hRv, Nat.cast_sub hle]
  push_cast
  ring

theorem eval_coeffExpr (xs : Fin 5 → Lin Q) (h : ℕ) (env : Env Q) :
    (coeffExpr xs h).eval env = Fin.ofNat Q (drawNat xs env / 5 ^ h % 5) - Fin.ofNat Q 2 := by
  show (drawExpr xs _).eval env - Fin.ofNat Q 2 = _
  rw [eval_drawExpr, List.foldl_append, foldl_divPow]
  rfl

theorem eval_checkExprs (s m j : ℕ) (env : Env Q) :
    (checkExprs s m j).eval env = Fin.ofNat Q (((checkGap s m (Fin.ofNat 7 (j / 7))).eval env).val /
      modulus (Fin.ofNat 7 (j / 7)) / 3 ^ (j % 7) % 3) := by
  show Fin.ofNat Q ((NatOp.div _ :: (divPow 3 (j % 7) ++ [NatOp.mod 3])).foldl _ _) = _
  rw [List.foldl_cons, List.foldl_append, foldl_divPow]
  rfl

theorem dependsBelow_var_add_const {i n : ℕ} (h : i < n) (a : Fin Q) :
    (Lin.var i + Lin.ofConst a : Lin Q).DependsBelow n :=
  (Lin.dependsBelow_var h).add (Lin.dependsBelow_ofConst _ _)

theorem drawTerms_depends {s n : ℕ} (h : s + 330 ≤ n) :
    ∀ t ∈ drawTerms s, t.2.DependsBelow n := by
  intro t ht
  obtain ⟨k, hk, ht⟩ := List.mem_flatMap.mp ht
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
  simp only [List.mem_range] at hk hi
  exact Lin.dependsBelow_var (by omega)

theorem resultTerms_depends (m : ℕ) : ∀ t ∈ resultTerms m, t.2.DependsBelow (m + 237) := by
  intro t ht
  rcases List.mem_append.mp ht with ht | ht
  · obtain ⟨h, hh, rfl⟩ := List.mem_map.mp ht
    simp only [List.mem_range] at hh
    exact dependsBelow_var_add_const (by omega) _
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
    simp only [List.mem_range] at hj
    exact Lin.dependsBelow_var (by omega)

theorem checkTerms_depends (m : ℕ) (r : Fin 7) :
    ∀ t ∈ checkTerms m r, t.2.DependsBelow (m + 286) := by
  intro t ht
  obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
  simp only [List.mem_range] at hj
  exact Lin.dependsBelow_var (by omega)

theorem checkGap_depends {s m : ℕ} (h : s + 330 ≤ m) (r : Fin 7) :
    (checkGap s m r).DependsBelow (m + 237) := by
  refine ((lsum_dependsBelow _ fun t ht => ?_).add (Lin.dependsBelow_ofConst _ _)).sub
    (lsum_dependsBelow _ fun t ht => ?_)
  · obtain ⟨t', ht', rfl⟩ := mem_reduce ht
    exact drawTerms_depends (by omega) t' ht'
  · obtain ⟨t', ht', rfl⟩ := mem_reduce ht
    exact resultTerms_depends m t' ht'

theorem wideRows_depends {s m : ℕ} (h : s + 330 ≤ m) :
    ∀ r ∈ wideRows s m, r.DependsBelow (m + 508) := by
  intro r hr
  rw [wideRows] at hr
  rcases List.mem_append.mp hr with hr | hr
  · rcases List.mem_append.mp hr with hr | hr
    · obtain ⟨h, hh, hr⟩ := List.mem_flatMap.mp hr
      simp only [List.mem_range] at hh
      have hc : (Lin.var (m + h) : Lin Q).DependsBelow (m + 508) := Lin.dependsBelow_var (by omega)
      have hw : (Lin.var (m + 64 + h) : Lin Q).DependsBelow (m + 508) :=
        Lin.dependsBelow_var (by omega)
      have hs : (Lin.var (m + 286 + h) : Lin Q).DependsBelow (m + 508) :=
        Lin.dependsBelow_var (by omega)
      simp only [quinaryRows, List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl | rfl
      · exact Row.product_dependsBelow hc hc hs
      · exact Row.product_dependsBelow hc (hs.sub (Lin.dependsBelow_ofConst _ _)) hw
      · exact Row.product_dependsBelow hw (hs.sub (Lin.dependsBelow_ofConst _ _))
          (Lin.dependsBelow_zero _)
    · obtain ⟨j, hj, hr⟩ := List.mem_flatMap.mp hr
      simp only [List.mem_range] at hj
      have ht : (Lin.var (m + 128 + j) : Lin Q).DependsBelow (m + 508) :=
        Lin.dependsBelow_var (by omega)
      have hu : (Lin.var (m + 350 + j) : Lin Q).DependsBelow (m + 508) :=
        Lin.dependsBelow_var (by omega)
      simp only [ternaryRows, List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl
      · exact Row.product_dependsBelow ht (ht.sub (Lin.dependsBelow_ofConst _ _)) hu
      · exact Row.product_dependsBelow hu (ht.sub (Lin.dependsBelow_ofConst _ _))
          (Lin.dependsBelow_zero _)
  · obtain ⟨r, -, rfl⟩ := List.mem_map.mp hr
    refine Row.equal_dependsBelow ?_ ?_
    · refine (lsum_dependsBelow _ fun t ht => ?_).add (Lin.dependsBelow_ofConst _ _)
      obtain ⟨t', ht', rfl⟩ := mem_reduce ht
      exact drawTerms_depends (by omega) t' ht'
    · refine (lsum_dependsBelow _ fun t ht => ?_).add
        (lsum_dependsBelow _ fun t ht => (checkTerms_depends m r t ht).mono (by omega))
      obtain ⟨t', ht', rfl⟩ := mem_reduce ht
      exact (resultTerms_depends m t' ht').mono (by omega)

theorem quot_lt (xs : Fin 5 → Lin Q) (env : Env Q) : drawNat xs env / 5 ^ 64 < 3 ^ 109 :=
  Nat.div_lt_of_lt_mul (lt_of_lt_of_le (drawNat_lt xs env) (by decide))

theorem checkRows_of_filled_digits (xs : Fin 5 → Lin Q) (s m : ℕ) (hsm : s + 330 ≤ m)
    (env E F : Env Q) (hc : ∀ k : Fin 5, CanonSpec (xs k) (s + 66 * k) env)
    (hlt : ∀ i < m, E i = env i) (hFE : ∀ i < m + 237, F i = E i)
    (hcoef : ∀ h < 64, E (m + h) = Fin.ofNat Q (drawNat xs env / 5 ^ h % 5) - Fin.ofNat Q 2)
    (hT : ∀ j < 109, E (m + 128 + j) = Fin.ofNat Q (drawNat xs env / 5 ^ 64 / 3 ^ j % 3))
    (hchk : ∀ j < 49, E (m + 237 + j) = (checkExprs s m j).eval F) :
    RowsHold E ((List.finRange 7).map (checkRow s m)) := by
  set N := drawNat xs env
  have hsmall : ∀ v d : ℕ, 0 < d → d ≤ 5 → (Fin.ofNat Q (v % d)).val = v % d := fun v d hd hd5 =>
    val_ofNat_small (by have := Nat.mod_lt v hd; rw [Q_val]; omega)
  have hD : ∀ h < 64, (E (m + h) + Fin.ofNat Q 2).val = N / 5 ^ h % 5 := fun h hh => by
    rw [hcoef h hh, sub_add_cancel, hsmall _ _ (by norm_num) le_rfl]
  have hb : ∀ t ∈ drawTerms s, (t.2.eval E).val ≤ 1 := by
    intro t ht
    obtain ⟨k, hk, ht⟩ := List.mem_flatMap.mp ht
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp ht
    simp only [List.mem_range] at hk hi
    simp only [Lin.eval_var]
    rw [hlt _ (by omega)]
    have := (hc ⟨k, hk⟩).1 i hi
    exact val_le_one this
  have hdraw : lval E (drawTerms s) = N := by
    rw [lval_congr (env' := env) (drawTerms s) fun t ht => (drawTerms_depends hsm t ht) _ _ hlt]
    exact lval_drawTerms_eq xs s env fun k => (hc k).2
  have hres : lval E (resultTerms m) = N := by
    rw [lval_resultTerms]
    have h1 : dsum 5 (fun h => (E (m + h) + Fin.ofNat Q 2).val) 64 = dsum 5 (fun h => N / 5 ^ h % 5) 64 := by
      simp only [dsum]
      exact congrArg List.sum (List.map_congr_left fun h hh => by rw [hD h (List.mem_range.mp hh)])
    have h2 : dsum 3 (fun j => (E (m + 128 + j)).val) 109 = dsum 3 (fun j => N / 5 ^ 64 / 3 ^ j % 3) 109 := by
      simp only [dsum]
      exact congrArg List.sum (List.map_congr_left fun j hj => by
        rw [hT j (List.mem_range.mp hj), hsmall _ _ (by norm_num) (by norm_num)])
    rw [h1, h2, dsum_digits, dsum_digits, Nat.mod_eq_of_lt (quot_lt xs env), Nat.mod_add_div]
  have hr : ∀ t ∈ resultTerms m, (t.2.eval E).val ≤ 4 := by
    intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · obtain ⟨h, hh, rfl⟩ := List.mem_map.mp ht
      simp only [Lin.eval_add, Lin.eval_var, Lin.eval_ofConst]
      rw [hD h (List.mem_range.mp hh)]
      have := Nat.mod_lt (N / 5 ^ h) (show 5 > 0 by norm_num)
      omega
    · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp ht
      simp only [Lin.eval_var]
      rw [hT j (List.mem_range.mp hj), hsmall _ _ (by norm_num) (by norm_num)]
      have := Nat.mod_lt (N / 5 ^ 64 / 3 ^ j) (show 3 > 0 by norm_num)
      omega
  intro row hrow
  obtain ⟨r, -, rfl⟩ := List.mem_map.mp hrow
  refine check_complete s m r E hdraw hres hb hr fun j hj => ?_
  have hr7 : (Fin.ofNat 7 ((7 * r + j) / 7) : Fin 7) = r := by
    apply Fin.ext
    rw [Fin.val_ofNat, show (7 * r.val + j) / 7 = r.val by omega, Nat.mod_eq_of_lt r.isLt]
  rw [show m + 237 + 7 * r + j = m + 237 + (7 * r + j) by omega, hchk _ (by omega),
    eval_checkExprs, hr7, show (7 * r.val + j) % 7 = j by omega,
    (checkGap_depends hsm r) F E hFE]

/-- The prover's assignment makes the wide reduction's rows hold, from an assignment whose
decompositions hold the five elements' canonical bits. -/
theorem wide_complete (xs : Fin 5 → Lin Q) (s m : ℕ) (hsm : s + 330 ≤ m) (env : Env Q)
    (hc : ∀ k : Fin 5, CanonSpec (xs k) (s + 66 * k) env) :
    RowsHold (fill ((wide xs s).ops m) env) (wideRows s m) := by
  set E := fill ((wide xs s).ops m) env with hE
  set F := wideFill₁ xs m env with hF
  set G := wideFill₂ xs s m env with hG
  have hlt : ∀ i < m, E i = env i := fun i hi => by
    rw [hE, fill_wide, ite_eq_right (by omega), wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_right (by omega)]
  have hFE : ∀ i < m + 237, F i = E i := fun i hi => by
    rw [hE, fill_wide, ite_eq_right (by omega), wideFill₂, ite_eq_right (by omega)]
  have hGE : ∀ i < m + 286, G i = E i := fun i hi => by rw [hE, fill_wide, ite_eq_right (by omega)]
  have hdig : ∀ j < 237, E (m + j) = (digitExprs xs j).eval env := fun j hj => by
    rw [hE, fill_wide, ite_eq_right (by omega), wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_left (by omega), Nat.add_sub_cancel_left]
  have hchk : ∀ j < 49, E (m + 237 + j) = (checkExprs s m j).eval F := fun j hj => by
    rw [hE, fill_wide, ite_eq_right (by omega), wideFill₂, ite_eq_left (by omega),
      Nat.add_sub_cancel_left]
  have haux : ∀ j < 222, E (m + 286 + j) = (auxExprs m j).eval G := fun j hj => by
    rw [hE, fill_wide, ite_eq_left (by omega), Nat.add_sub_cancel_left]
  have hsq : ∀ h < 64, E (m + 286 + h) = E (m + h) * E (m + h) := fun h hh => by
    rw [haux h (by omega), auxExprs, ite_eq_left hh]
    simp only [Expr.eval, Lin.eval_var]
    rw [hGE _ (by omega)]
  have hu : ∀ j < 158, E (m + 350 + j) = E (m + 128 + j) * (E (m + 128 + j) - 1) := fun j hj => by
    rw [show m + 350 + j = m + 286 + (64 + j) by omega, haux (64 + j) (by omega), auxExprs,
      ite_eq_right (by omega), show 64 + j - 64 = j by omega]
    simp only [Expr.eval, Lin.eval_var]
    rw [hGE _ (by omega)]
  set N := drawNat xs env with hN
  have hcoef : ∀ h < 64, E (m + h) = Fin.ofNat Q (N / 5 ^ h % 5) - Fin.ofNat Q 2 := fun h hh => by
    rw [hdig h (by omega), digitExprs, ite_eq_left hh, eval_coeffExpr]
  have hw : ∀ h < 64, E (m + 64 + h) = E (m + h) ^ 3 - E (m + h) := fun h hh => by
    rw [Nat.add_assoc, hdig (64 + h) (by omega), digitExprs, ite_eq_right (by omega), ite_eq_left (by omega),
      Nat.add_sub_cancel_left, hcoef h hh, ← eval_coeffExpr]
    rfl
  have hT : ∀ j < 109, E (m + 128 + j) = Fin.ofNat Q (N / 5 ^ 64 / 3 ^ j % 3) := fun j hj => by
    rw [Nat.add_assoc, hdig (128 + j) (by omega), digitExprs, ite_eq_right (by omega), ite_eq_right (by omega),
      Nat.add_sub_cancel_left]
    show Fin.ofNat Q (((divPow 5 64 ++ divPow 3 j) ++ [NatOp.mod 3]).foldl _ _) = _
    rw [List.foldl_append, List.foldl_append, foldl_divPow, foldl_divPow]
    rfl
  rw [wideRows, rowsHold_append, rowsHold_append]
  refine ⟨⟨fun row hrow => ?_, fun row hrow => ?_⟩,
    checkRows_of_filled_digits xs s m hsm env E F hc hlt hFE hcoef hT hchk⟩
  · obtain ⟨h, hh, hrow⟩ := List.mem_flatMap.mp hrow
    have hh := List.mem_range.mp hh
    refine quinary_complete (Nat.mod_lt (N / 5 ^ h) (show 5 > 0 by norm_num)) _ _ _ E ?_ ?_ ?_ row
      hrow
    · rw [Lin.eval_var, hcoef h hh]
    · rw [Lin.eval_var, Lin.eval_var, hw h hh]
    · rw [Lin.eval_var, Lin.eval_var, hsq h hh]
  · obtain ⟨j, hj, hrow⟩ := List.mem_flatMap.mp hrow
    have hj := List.mem_range.mp hj
    have hu' : (Lin.var (m + 350 + j) : Lin Q).eval E =
        (Lin.var (m + 128 + j) : Lin Q).eval E * ((Lin.var (m + 128 + j) : Lin Q).eval E - 1) := by
      rw [Lin.eval_var, Lin.eval_var, hu j hj]
    by_cases hjq : j < 109
    · exact ternary_complete (Nat.mod_lt (N / 5 ^ 64 / 3 ^ j) (show 3 > 0 by norm_num)) _ _ E
        (by rw [Lin.eval_var, hT j hjq]) hu' row hrow
    · have hv := hchk (j - 109) (by omega)
      rw [eval_checkExprs, show m + 237 + (j - 109) = m + 128 + j by omega] at hv
      exact ternary_complete (Nat.mod_lt _ (show 3 > 0 by norm_num)) _ _ E (by rw [Lin.eval_var, hv])
        hu' row hrow
/-- The wide reduction on the decompositions from `s` as a formal circuit, from `s + 330` on: its
rows give the decoder's coefficients of the bits' number, and its prover's assignment makes them
hold when the decompositions hold the elements' canonical bits. -/
def wideFC (xs : Fin 5 → Lin Q) (s : ℕ) : FormalCircuit Q (Fin 64 → Lin Q) where
  main := wide xs s
  Assumptions m := s + 330 ≤ m
  Spec m env := (∀ k < 5, ∀ i < 64, env (s + 66 * k + i) = 0 ∨ env (s + 66 * k + i) = 1) →
    ∀ h < 64, env (m + h) = ofInt (((lval env (drawTerms s) % 5 ^ 64 / 5 ^ h % 5 : ℕ) : ℤ) - 2)
  Pre m env := ∀ k : Fin 5, CanonSpec (xs k) (s + 66 * k) env
  next_eq m := by rw [width_wide]; rfl
  sound m env _ h hb := wide_sound s m env hb (by rwa [rows_wide] at h)
  complete m env ha hp := by
    refine ⟨fun i hi => ?_, by rw [rows_wide]; exact wide_complete xs s m ha env hp⟩
    rw [width_wide] at hi
    rw [fill_wide, ite_eq_right (by omega), wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_right (by omega)]
  rows_depend m ha := by
    rw [rows_wide, width_wide]
    exact wideRows_depends ha

/-! ## The sampler -/

theorem wsum_congr {c : ℕ → ℕ} {env env' : Env Q} {n k : ℕ}
    (h : ∀ i < k, env (n + i) = env' (n + i)) : wsum c env n k = wsum c env' n k := by
  simp only [wsum]
  exact congrArg List.sum (List.map_congr_left fun i hi => by rw [h i (List.mem_range.mp hi)])

/-- A decomposition's meaning reads only `x`'s columns and its own bits. -/
theorem canonSpec_congr {x : Lin Q} {n : ℕ} (hx : x.DependsBelow n) {env env' : Env Q}
    (h : ∀ i < n + 64, env i = env' i) (hs : CanonSpec x n env) : CanonSpec x n env' := by
  refine ⟨fun i hi => ?_, ?_⟩
  · rw [← h _ (by omega)]
    exact hs.1 i hi
  · rw [← hx env env' fun i hi => h i (by omega), hs.2, wsum_congr fun i hi => h _ (by omega)]

/-- The five decompositions in turn, then the wide reduction on their bits. -/
def drawChain (xs : Fin 5 → Lin Q) : FormalCircuit Q (Fin 64 → Lin Q) :=
  (canonicalCircuit (xs 0)).andThen fun s =>
  (canonicalCircuit (xs 1)).andThen fun _ =>
  (canonicalCircuit (xs 2)).andThen fun _ =>
  (canonicalCircuit (xs 3)).andThen fun _ =>
  (canonicalCircuit (xs 4)).andThen fun _ => wideFC xs s

/-- The decompositions' provers leave each element's canonical bits in its decomposition, which is
what the wide reduction's prover needs. -/
theorem drawChain_pre (xs : Fin 5 → Lin Q) (n : ℕ) (env : Env Q)
    (ha : (drawChain xs).Assumptions n) : (drawChain xs).Pre n env := by
  obtain ⟨h0, h1, h2, h3, h4, -⟩ := ha
  refine FormalCircuit.andThen_pre_of h0 trivial fun e1 s1 _ => ?_
  refine FormalCircuit.andThen_pre_of h1 trivial fun e2 s2 a2 => ?_
  refine FormalCircuit.andThen_pre_of h2 trivial fun e3 s3 a3 => ?_
  refine FormalCircuit.andThen_pre_of h3 trivial fun e4 s4 a4 => ?_
  refine FormalCircuit.andThen_pre_of h4 trivial fun e5 s5 a5 => ?_
  have a2' : ∀ i < n + 66, e2 i = e1 i := a2
  have a3' : ∀ i < n + 132, e3 i = e2 i := a3
  have a4' : ∀ i < n + 198, e4 i = e3 i := a4
  have a5' : ∀ i < n + 264, e5 i = e4 i := a5
  have s2' : CanonSpec (xs 1) (n + 66) e2 := s2
  have s3' : CanonSpec (xs 2) (n + 132) e3 := s3
  have s4' : CanonSpec (xs 3) (n + 198) e4 := s4
  have s5' : CanonSpec (xs 4) (n + 264) e5 := s5
  have h1' : (xs 1).DependsBelow (n + 66) := h1
  have h2' : (xs 2).DependsBelow (n + 132) := h2
  have h3' : (xs 3).DependsBelow (n + 198) := h3
  intro k
  fin_cases k
  · exact canonSpec_congr h0 (fun i hi => ((a2' i (by omega)).symm.trans ((a3' i (by omega)).symm.trans
      ((a4' i (by omega)).symm.trans (a5' i (by omega)).symm)))) s1
  · exact canonSpec_congr h1' (fun i hi => ((a3' i (by omega)).symm.trans
      ((a4' i (by omega)).symm.trans (a5' i (by omega)).symm))) s2'
  · exact canonSpec_congr h2' (fun i hi => ((a4' i (by omega)).symm.trans (a5' i (by omega)).symm))
      s3'
  · exact canonSpec_congr h3' (fun i hi => (a5' i (by omega)).symm) s4'
  · exact s5'

/-- A challenge of `C` from the five squeezed forms `xs`: the decompositions, then the wide
reduction. Its result is the 64 coefficients' columns, and its prover needs nothing of the
assignment it starts from. -/
def drawFC (xs : Fin 5 → Lin Q) : FormalCircuit Q (Fin 64 → Lin Q) where
  main := (drawChain xs).main
  Assumptions := (drawChain xs).Assumptions
  Spec := (drawChain xs).Spec
  next_eq := (drawChain xs).next_eq
  sound := (drawChain xs).sound
  complete n env ha _ := (drawChain xs).complete n env ha (drawChain_pre xs n env ha)
  rows_depend := (drawChain xs).rows_depend

theorem drawFC_noPre (xs : Fin 5 → Lin Q) : (drawFC xs).NoPre := fun _ _ => trivial

theorem drawFC_main (xs : Fin 5 → Lin Q) : (drawFC xs).main = (drawChain xs).main :=
  rfl

theorem canonicalCircuit_next (x : Lin Q) (n : ℕ) : (canonicalCircuit x).main.next n = n + 66 :=
  rfl

theorem canonicalCircuit_output (x : Lin Q) (n : ℕ) : (canonicalCircuit x).main.output n = n :=
  rfl

theorem drawFC_output (xs : Fin 5 → Lin Q) (n : ℕ) :
    (drawFC xs).main.output n = fun h => .var (n + 330 + h) := by
  show (fun h : Fin 64 => (Lin.var (n + 66 + 66 + 66 + 66 + 66 + h) : Lin Q)) = _
  rw [show n + 66 + 66 + 66 + 66 + 66 = n + 330 by omega]

theorem drawFC_next (xs : Fin 5 → Lin Q) (n : ℕ) : (drawFC xs).main.next n = n + 838 := by
  show n + 66 + 66 + 66 + 66 + 66 + 508 = _
  omega

/-- The sampler's rows give `challengeOfDraw` of the five forms' values. -/
theorem drawFC_sound (xs : Fin 5 → Lin Q) (n : ℕ) (env : Env Q) (h : (drawFC xs).Spec n env) :
    RqC.ofFn (fun h => ((drawFC xs).main.output n h).eval env) =
      challengeOfDraw fun k => (xs k).eval env := by
  obtain ⟨s0, s1, s2, s3, s4, hw⟩ := h
  have hc : ∀ k : Fin 5, CanonSpec (xs k) (n + 66 * k) env := by
    intro k
    fin_cases k
    exacts [s0, s1, s2, s3, s4]
  have hv := hw fun k hk i hi => (hc ⟨k, hk⟩).1 i hi
  simp only [canonicalCircuit_next, canonicalCircuit_output,
    show n + 66 + 66 + 66 + 66 + 66 = n + 330 by omega] at hv
  rw [lval_drawTerms_eq xs n env fun k => (hc k).2, drawNat_eq] at hv
  rw [drawFC_output, challengeOfDraw]
  congr 1
  funext h
  rw [Lin.eval_var]
  exact hv h h.isLt

theorem drawFC_assumptions {xs : Fin 5 → Lin Q} {n : ℕ} (hx : ∀ k, (xs k).DependsBelow n) :
    (drawFC xs).Assumptions n ∧
      ∀ h, ((drawFC xs).main.output n h).DependsBelow ((drawFC xs).main.next n) := by
  refine ⟨⟨hx 0, (hx 1).mono (show n ≤ n + 66 by omega), (hx 2).mono (show n ≤ n + 66 + 66 by omega),
    (hx 3).mono (show n ≤ n + 66 + 66 + 66 by omega),
    (hx 4).mono (show n ≤ n + 66 + 66 + 66 + 66 by omega),
    show n + 330 ≤ n + 66 + 66 + 66 + 66 + 66 by omega⟩, fun h => ?_⟩
  rw [drawFC_output, drawFC_next]
  exact Lin.dependsBelow_var (by omega)

end ProtogaLattice.Exec.Circuit
