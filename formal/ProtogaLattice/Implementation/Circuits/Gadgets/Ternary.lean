import ProtogaLattice.Implementation.Circuits.Gadgets.TreePath

/-!
# A squeezed element as a position of a hash tree

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. The compiled accumulation
verifier (`Spec.Accumulation.Hash.Compiled`, `decodeMid`, `Decides`) reads a shift query from one
squeezed element `x` as the position `val x mod 2^ν` (`IndexDraw.position`), and opens each tree
at `digits arity height` of it (`Spec.Transcript.Code.Commit`). There is no rejection: the bias
of `val x mod 2^ν` is charged to the soundness error (`Proofs.Transcript.Duplex.IndexDraw`). This
module is that map on forms over v1's prime, for any arity.

* `hotCircuit p a w`: the digit `val p / w mod a` as `a` columns, `1` at the digit and `0`
  elsewhere, with `a` bit rows and the row that the columns sum to `1`. Its rows hold exactly of
  columns that mark one child (`OneHot`).
* `digitsFC a h p`: `val p < a^h` and its `h` digits in base `a`, the first child first, each as
  the columns of `hotCircuit`: level by level, the digit times its weight is taken off `p`, and
  the rest is `0` after the last. The decomposition is unique because `a^h < q`.
* `positionFC x ν a h`: the canonical 64 bits of `x` (`canonicalCircuit`, which makes the bits
  those of `val x < q`), the form `Σ_{i<ν} 2^i b_i` of `val x mod 2^ν`, and its digits.
* `positionFC_sound`, `position_rows_sound`: the rows give forms that mark
  `digits a h (val x mod 2^ν)`, the specification's `digits a h (binEquiv ν (shift))` for the
  shift query `decodeMid` reads from `x` (`positionFC_draw`).
* `position_complete`: for `ν ≤ 64` and `2^ν ≤ a^h`, the prover's assignment `fill` makes every
  row hold.
* `positionFC_sized`: `66 + h · a` columns and `68 + h · (a + 1)` rows.
* `openFC T x ν h root leaf kids`: one opening, the position and then the path check of
  `Implementation.Circuits.Gadgets.TreePath` at it (`openFC_sound`, `openFC_complete`,
  `openFC_sized`).
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

open RoK.HashTree (digits)

local notation "Q" => Params.v1Modulus

/-! ## Columns that mark one child -/

section Marks

variable {env : Env Q} {n : ℕ}

theorem eq_zero_of_wsum_one_eq_zero : ∀ k, (∀ j < k, env (n + j) = 0 ∨ env (n + j) = 1) →
    wsum (fun _ => 1) env n k = 0 → ∀ j < k, env (n + j) = 0
  | 0, _, _ => fun _ hj => absurd hj (Nat.not_lt_zero _)
  | k + 1, hb, hs => by
    rw [wsum_succ, Nat.one_mul] at hs
    have hk : env (n + k) = 0 := by
      rcases hb k (Nat.lt_succ_self k) with h | h
      · exact h
      · rw [h, val_one_Q] at hs
        omega
    intro j hj
    rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
    · exact eq_zero_of_wsum_one_eq_zero k (fun j hj => hb j (by omega)) (by omega) j hj
    · exact hk

/-- Bits that sum to `1` mark one column. -/
theorem exists_mark_of_wsum_one : ∀ k, (∀ j < k, env (n + j) = 0 ∨ env (n + j) = 1) →
    wsum (fun _ => 1) env n k = 1 → ∃ i < k, ∀ j < k, env (n + j) = if j = i then 1 else 0
  | 0, _, hs => by simp [wsum] at hs
  | k + 1, hb, hs => by
    rw [wsum_succ, Nat.one_mul] at hs
    rcases hb k (Nat.lt_succ_self k) with h | h
    · rw [h, Fin.val_zero, Nat.add_zero] at hs
      obtain ⟨i, hi, hm⟩ := exists_mark_of_wsum_one k (fun j hj => hb j (by omega)) hs
      refine ⟨i, by omega, fun j hj => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · exact hm j hj
      · rw [h, ite_eq_right (by omega)]
    · rw [h, val_one_Q] at hs
      have hz := eq_zero_of_wsum_one_eq_zero k (fun j hj => hb j (by omega)) (by omega)
      refine ⟨k, Nat.lt_succ_self k, fun j hj => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [hz j hj, ite_eq_right (by omega)]
      · rw [h, ite_eq_left rfl]

/-- A weighted sum over columns that mark `i` is the weight of `i`. -/
theorem wsum_mark (c : ℕ → ℕ) (i : ℕ) : ∀ k, (∀ j < k, env (n + j) = if j = i then 1 else 0) →
    wsum c env n k = if i < k then c i else 0
  | 0, _ => by simp [wsum]
  | k + 1, hm => by
    rw [wsum_succ, wsum_mark c i k fun j hj => hm j (by omega), hm k (Nat.lt_succ_self k)]
    by_cases hki : k = i
    · subst hki
      rw [ite_eq_left rfl, val_one_Q, ite_eq_right (Nat.lt_irrefl _),
        ite_eq_left (Nat.lt_succ_self _)]
      omega
    · rw [ite_eq_right hki, Fin.val_zero, Nat.mul_zero, Nat.add_zero]
      by_cases hik : i < k
      · rw [ite_eq_left hik, ite_eq_left (by omega)]
      · rw [ite_eq_right hik, ite_eq_right (by omega)]

end Marks

/-! ## One digit -/

section Hot

variable (p : Lin Q) (a w : ℕ)

/-- The prover's value of column `j`: `1` when the digit `val p / w mod a` is `j`, as the
difference of `[j ≤ digit]` and `[j + 1 ≤ digit]`. -/
def hotExpr (j : ℕ) : Expr Q :=
  .sub
    (.ofNat (.add (.ofNat (.lin p) [.div w, .mod a]) (.const (Fin.ofNat Q (a - j)))) [.div a])
    (.ofNat (.add (.ofNat (.lin p) [.div w, .mod a]) (.const (Fin.ofNat Q (a - j - 1)))) [.div a])

theorem hotExpr_eval (ha2 : 2 * a ≤ Q) (env : Env Q) {j : ℕ} (hj : j < a) :
    (hotExpr p a w j).eval env = if (p.eval env).val / w % a = j then 1 else 0 := by
  generalize hd : (p.eval env).val / w % a = d
  have hda : d < a := hd ▸ Nat.mod_lt _ (by omega)
  have hshift : ∀ s, s ≤ a → (Fin.ofNat Q d + Fin.ofNat Q s).val = d + s := fun s hs => by
    rw [Fin.val_add, val_ofNat_small (by omega), val_ofNat_small (by omega),
      Nat.mod_eq_of_lt (by omega)]
  have hdiv : ∀ s, s ≤ a → (d + s) / a = if a ≤ d + s then 1 else 0 := fun s hs => by
    split
    · exact Nat.div_eq_of_lt_le (by omega) (by omega)
    · exact Nat.div_eq_of_lt (by omega)
  simp only [hotExpr, Expr.eval, List.foldl_cons, List.foldl_nil, NatOp.apply, hd]
  rw [hshift _ (Nat.sub_le a j), hshift _ (by omega), hdiv _ (Nat.sub_le a j), hdiv _ (by omega)]
  apply toZ_injective
  by_cases h₁ : d = j
  · rw [ite_eq_left h₁, ite_eq_left (by omega), ite_eq_right (by omega), toZ_sub, toZ_ofNat,
      toZ_ofNat, toZ_one]
    simp
  · rw [ite_eq_right h₁, toZ_sub, toZ_ofNat, toZ_ofNat, toZ_zero]
    by_cases h₂ : j ≤ d
    · rw [ite_eq_left (by omega), ite_eq_left (by omega), sub_self]
    · rw [ite_eq_right (by omega), ite_eq_right (by omega), sub_self]

/-- `a` bit rows from column `n`, and the row that the columns sum to `1`. -/
def hotRows (n : ℕ) : List (Row Q) :=
  (List.range a).map (fun j => Row.bit (.var (n + j))) ++
    [Row.equal (weighted (fun _ => 1) n a) (Lin.ofConst 1)]

/-- One digit as a program: its `a` columns from `n`, then the rows; its result is its first
column. -/
def hot : Program Q ℕ :=
  Program.batch (fun _ => a) (.exprs (hotExpr p a w)) (hotRows a) fun n => n

variable (n : ℕ)

theorem rows_hot : rows ((hot p a w).ops n) = hotRows a n := rows_batch _ _ _ _ n

theorem width_hot : width ((hot p a w).ops n) = a := width_batch _ _ _ _ n

theorem fill_hot (env : Env Q) (i : ℕ) : fill ((hot p a w).ops n) env i =
    if n ≤ i ∧ i < n + a then (hotExpr p a w (i - n)).eval env else env i := by
  refine (fill_batch _ _ _ _ n env i).trans ?_
  rw [Recipe.values_exprs]

/-- The prover's columns mark the digit `val p / w mod a`. -/
theorem fill_hot_mark (ha2 : 2 * a ≤ Q) (env : Env Q) {j : ℕ} (hj : j < a) :
    fill ((hot p a w).ops n) env (n + j) = if j = (p.eval env).val / w % a then 1 else 0 := by
  rw [fill_hot, ite_eq_left (by omega), Nat.add_sub_cancel_left, hotExpr_eval p a w ha2 env hj]
  exact if_congr eq_comm rfl rfl

/-- The forms of a digit's `a` columns from `n`. -/
def hotForms (a n : ℕ) : Fin a → Lin Q :=
  fun j => .var (n + j)

theorem hotForms_depends (a n : ℕ) (j : Fin a) : (hotForms a n j).DependsBelow (n + a) :=
  Lin.dependsBelow_var (by omega)

theorem oneHot_hotForms {a n : ℕ} {env : Env Q} {i : Fin a} :
    OneHot env (hotForms a n) i ↔ ∀ j < a, env (n + j) = if j = i.val then 1 else 0 := by
  simp only [OneHot, hotForms, Lin.eval_var]
  refine ⟨fun h j hj => ?_, fun h j => ?_⟩
  · rw [h ⟨j, hj⟩]
    exact if_congr Fin.ext_iff rfl rfl
  · rw [h j j.isLt]
    exact if_congr Fin.ext_iff.symm rfl rfl

theorem hot_sound (ha : a < Q) (env : Env Q) (h : RowsHold env (hotRows a n)) :
    ∃ i : Fin a, OneHot env (hotForms a n) i := by
  rw [hotRows, rowsHold_append] at h
  obtain ⟨hbits, hsum⟩ := h
  simp only [rowsHold_cons, rowsHold_nil, and_true, Row.equal_holds, Lin.eval_ofConst] at hsum
  have hb : ∀ j < a, env (n + j) = 0 ∨ env (n + j) = 1 := fun j hj => by
    have := hbits _ (List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩)
    simpa only [Row.bit_holds, Lin.eval_var] using this
  have hle : wsum (fun _ => 1) env n a ≤ a := by
    have := wsum_le (env := env) (n := n) (fun _ => 1) a fun j hj => val_le_one (hb j hj)
    simpa using this
  have hone : wsum (fun _ => 1) env n a = 1 := by
    have := eq_of_toZ_natCast (a := (1 : Fin Q)) (lt_of_le_of_lt hle ha)
      (by rw [← hsum, toZ_eval_weighted])
    rw [val_one_Q] at this
    exact this.symm
  obtain ⟨i, hi, hm⟩ := exists_mark_of_wsum_one a hb hone
  exact ⟨⟨i, hi⟩, oneHot_hotForms.mpr hm⟩

theorem hotRows_depends : ∀ r ∈ hotRows a n, r.DependsBelow (n + a) := by
  intro r hr
  rcases List.mem_append.mp hr with hr | hr
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hj
    exact Row.bit_dependsBelow (Lin.dependsBelow_var (by omega))
  · rw [List.mem_singleton.mp hr]
    exact Row.equal_dependsBelow (dependsBelow_weighted _ n a) (Lin.dependsBelow_ofConst _ _)

theorem hot_complete (ha : 0 < a) (ha2 : 2 * a ≤ Q) (env : Env Q) :
    RowsHold (fill ((hot p a w).ops n) env) (hotRows a n) := by
  have hm := fun j (hj : j < a) => fill_hot_mark p a w n ha2 env hj
  rw [hotRows, rowsHold_append]
  refine ⟨fun r hr => ?_, ?_⟩
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hr
    simp only [List.mem_range] at hj
    simp only [Row.bit_holds, Lin.eval_var, hm j hj]
    split
    · exact Or.inr rfl
    · exact Or.inl rfl
  · simp only [rowsHold_cons, rowsHold_nil, and_true, Row.equal_holds, Lin.eval_ofConst]
    apply toZ_injective
    rw [toZ_eval_weighted, wsum_mark (fun _ => 1) _ a hm, ite_eq_left (Nat.mod_lt _ ha), toZ_one,
      Nat.cast_one]

/-- **One digit in one-hot form**, for `p` depending only on the columns below its start: its
rows hold exactly of columns that mark one child, and its prover marks `val p / w mod a`. -/
def hotCircuit (ha : 0 < a) (ha2 : 2 * a ≤ Q) : FormalCircuit Q ℕ where
  main := hot p a w
  Assumptions n := p.DependsBelow n
  Spec n env := ∃ i : Fin a, OneHot env (hotForms a n) i
  next_eq n := next_batch _ _ _ _ n
  sound n env _ h := hot_sound a n (by omega) env (by rwa [rows_hot] at h)
  complete n env _ _ :=
    ⟨agreesOutside_batch _ _ _ _ n env, by rw [rows_hot]; exact hot_complete p a w n ha ha2 env⟩
  rows_depend n _ := by
    rw [rows_hot, width_hot]
    exact hotRows_depends a n

theorem hotCircuit_sized (ha : 0 < a) (ha2 : 2 * a ≤ Q) :
    (hotCircuit p a w ha ha2).Sized a (a + 1) := fun n => by
  show width ((hot p a w).ops n) = a ∧ (rows ((hot p a w).ops n)).length = a + 1
  rw [width_hot, rows_hot, hotRows]
  simp

end Hot

/-! ## The digits of a value -/

section Digits

variable (a : ℕ) (ha : 0 < a) (ha2 : 2 * a ≤ Q)

/-- `p` less the digit in the columns from `n`, at the weight `w`. -/
def residual (p : Lin Q) (w n : ℕ) : Lin Q :=
  p - weighted (fun j => j * w) n a

/-- **The base-`a` digits of `p`, the first child first**: one digit in one-hot form for each of
`h` levels, taken off `p` at its weight `a^(h − 1)`, …, `1`, and `p = 0` after the last. -/
def digitsFC : ℕ → Lin Q → FormalCircuit Q (List (Fin a → Lin Q))
  | 0, p => (eqCircuit p 0).mapOut fun _ => []
  | h + 1, p =>
    (hotCircuit p a (a ^ h) ha ha2).andThen fun n₀ =>
      (digitsFC h (residual a p (a ^ h) n₀)).mapOut (hotForms a n₀ :: ·)

theorem residual_toZ {p : Lin Q} {w n : ℕ} {env : Env Q} {i : Fin a}
    (hot : OneHot env (hotForms a n) i) :
    toZ ((residual a p w n).eval env) = toZ (p.eval env) - ((i.val * w : ℕ) : ZMod Q) := by
  rw [residual, Lin.eval_sub, toZ_sub, toZ_eval_weighted,
    wsum_mark (fun j => j * w) i.val a (oneHot_hotForms.mp hot), ite_eq_left i.isLt]

/-- **The digits' rows give the specification's `digits`**: the forms mark the digits of
`val p`, which is below `a^h`. -/
theorem digitsFC_sound : ∀ (h : ℕ) (p : Lin Q) (n : ℕ) (env : Env Q), a ^ h < Q →
    (digitsFC a ha ha2 h p).Spec n env →
      ∃ pos : List (Fin a),
        List.Forall₂ (fun e i => OneHot env e i) ((digitsFC a ha ha2 h p).main.output n) pos ∧
          (p.eval env).val < a ^ h ∧ pos = digits a h (p.eval env).val
  | 0, p, n, env, _, hs => by
    have h0 : p.eval env = 0 := by rw [show p.eval env = (0 : Lin Q).eval env from hs, Lin.eval_zero]
    exact ⟨[], .nil, by rw [h0]; simp, rfl⟩
  | h + 1, p, n, env, hQ, hs => by
    obtain ⟨⟨i, hot⟩, hrest⟩ := hs
    have hpow : 0 < a ^ h := Nat.pow_pos ha
    have hQ' : a ^ h < Q := lt_of_le_of_lt (Nat.pow_le_pow_right ha (Nat.le_succ h)) hQ
    obtain ⟨pos, hpos, hlt, hdig⟩ :=
      digitsFC_sound h (residual a p (a ^ h) n) (n + a) env hQ' hrest
    have hres := residual_toZ a (p := p) (w := a ^ h) hot
    rw [toZ_eq_val] at hres
    generalize ((residual a p (a ^ h) n).eval env).val = r at hlt hdig hres
    have hbound : r + i.val * a ^ h < a ^ (h + 1) := by
      have h₁ : (i.val + 1) * a ^ h ≤ a * a ^ h := Nat.mul_le_mul_right _ i.isLt
      have h₂ : (i.val + 1) * a ^ h = i.val * a ^ h + a ^ h := by ring
      rw [pow_succ, Nat.mul_comm (a ^ h) a]
      omega
    have hval : (p.eval env).val = r + i.val * a ^ h := by
      refine eq_of_toZ_natCast (lt_trans hbound hQ) ?_
      rw [Nat.cast_add, hres]
      ring
    refine ⟨i :: pos, .cons hot hpos, by rw [hval]; exact hbound, ?_⟩
    have hdiv : (r + i.val * a ^ h) / a ^ h = i.val := by
      rw [Nat.add_mul_div_right _ _ hpow, Nat.div_eq_of_lt hlt, Nat.zero_add]
    have hmod : (r + i.val * a ^ h) % a ^ h = r := by
      rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hlt]
    rw [digits, dite_eq_left ha, hdig, hval]
    refine congrArg₂ List.cons (Fin.ext ?_) (by rw [hmod])
    show i.val = (r + i.val * a ^ h) / a ^ h % a
    rw [hdiv, Nat.mod_eq_of_lt i.isLt]

theorem residual_depends {p : Lin Q} {w n : ℕ} (hp : p.DependsBelow n) :
    (residual a p w n).DependsBelow (n + a) :=
  (hp.mono (Nat.le_add_right n a)).sub (dependsBelow_weighted _ n a)

theorem digitsFC_assume : ∀ (h : ℕ) {p : Lin Q} {n : ℕ}, p.DependsBelow n →
    (digitsFC a ha ha2 h p).Assumptions n ∧
      ∀ e ∈ (digitsFC a ha ha2 h p).main.output n, ∀ j,
        (e j).DependsBelow ((digitsFC a ha ha2 h p).main.next n)
  | 0, _, n, hp =>
    ⟨eqCircuit_assumptions hp (Lin.dependsBelow_zero n), fun _ he => absurd he List.not_mem_nil⟩
  | h + 1, p, n, hp => by
    obtain ⟨hA, hD⟩ := digitsFC_assume h (residual_depends a (w := a ^ h) hp)
    refine ⟨⟨hp, hA⟩, fun e he j => ?_⟩
    rcases List.mem_cons.mp he with rfl | he
    · exact (hotForms_depends a n j).mono (FormalCircuit.le_next _ _)
    · exact hD e he j

/-- The digits' prover makes every row hold of a value below `a^h`. -/
theorem digitsFC_pre : ∀ (h : ℕ) {p : Lin Q} {n : ℕ} {env : Env Q}, p.DependsBelow n →
    (p.eval env).val < a ^ h → (digitsFC a ha ha2 h p).Pre n env
  | 0, p, n, env, _, hv => by
    show p.eval env = (0 : Lin Q).eval env
    rw [Lin.eval_zero]
    exact Fin.ext (by rw [Fin.val_zero]; simpa using hv)
  | h + 1, p, n, env, hp, hv => by
    refine ⟨trivial, digitsFC_pre h (residual_depends a (w := a ^ h) hp) ?_⟩
    set env' := fill ((hot p a (a ^ h)).ops n) env with henv'
    have hpow : 0 < a ^ h := Nat.pow_pos ha
    have he : p.eval env' = p.eval env :=
      hp _ _ fun k hk => by rw [henv', fill_hot, ite_eq_right (by omega)]
    have hd : (p.eval env).val / a ^ h < a :=
      Nat.div_lt_of_lt_mul (by rwa [pow_succ] at hv)
    have hmark : OneHot env' (hotForms a n) ⟨(p.eval env).val / a ^ h, hd⟩ :=
      oneHot_hotForms.mpr fun j hj => by
        rw [henv', fill_hot_mark p a (a ^ h) n ha2 env hj, Nat.mod_eq_of_lt hd]
    have hres := residual_toZ a (p := p) (w := a ^ h) hmark
    have hlt : (p.eval env).val % a ^ h < Q :=
      lt_of_le_of_lt (Nat.mod_le _ _) (p.eval env).isLt
    have := eq_of_toZ_natCast hlt (by
      rw [hres, he, toZ_eq_val]
      nth_rewrite 1 [← Nat.mod_add_div' (p.eval env).val (a ^ h)]
      push_cast
      ring)
    show ((residual a p (a ^ h) n).eval env').val < a ^ h
    rw [this]
    exact Nat.mod_lt _ hpow

theorem digitsFC_length : ∀ (h : ℕ) (p : Lin Q) (n : ℕ),
    ((digitsFC a ha ha2 h p).main.output n).length = h
  | 0, _, _ => rfl
  | h + 1, p, n => by
    rw [digitsFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.length_cons,
      digitsFC_length h]

/-- `h` digits take `h · a` columns and `h · (a + 1) + 1` rows. -/
theorem digitsFC_sized : ∀ (h : ℕ) (p : Lin Q),
    (digitsFC a ha ha2 h p).Sized (h * a) (h * (a + 1) + 1)
  | 0, p => ((eqCircuit_sized p 0).mapOut _).congr (by simp) (by simp)
  | h + 1, p => by
    refine ((hotCircuit_sized p a (a ^ h) ha ha2).andThen fun n =>
      (digitsFC_sized h _).mapOut _).congr ?_ ?_ <;> ring

end Digits

/-! ## A position from a squeezed element -/

section Position

variable (x : Lin Q) (ν a h : ℕ) (ha : 0 < a) (ha2 : 2 * a ≤ Q)

/-- **The position a squeezed element names, as tree digits**: the canonical bits of `x`, and the
base-`a` digits of `Σ_{i<ν} 2^i b_i`, which is `val x mod 2^ν`. -/
def positionFC : FormalCircuit Q (List (Fin a → Lin Q)) :=
  (canonicalCircuit x).andThen fun n₀ => digitsFC a ha ha2 h (weighted (2 ^ ·) n₀ ν)

theorem low_bits_val {n : ℕ} {env : Env Q} (hν : ν ≤ 64) (hc : CanonSpec x n env) :
    ((weighted (2 ^ ·) n ν : Lin Q).eval env).val = (x.eval env).val % 2 ^ ν := by
  obtain ⟨hb, hx⟩ := hc
  have hsplit := wsum_pow_add env n ν (64 - ν)
  rw [show ν + (64 - ν) = 64 by omega, ← hx] at hsplit
  have hlow := wsum_lt_pow (env := env) (n := n) ν fun i hi => val_le_one (hb i (by omega))
  have hval : ((weighted (2 ^ ·) n ν : Lin Q).eval env).val = wsum (2 ^ ·) env n ν :=
    eq_of_toZ_natCast (lt_of_le_of_lt (by omega) (x.eval env).isLt) (toZ_eval_weighted _ env n ν)
  rw [hval, hsplit, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hlow]

/-- **Soundness.** The position's rows give forms that mark, level by level from the root, the
specification's `digits a h (val x mod 2^ν)`. -/
theorem positionFC_sound {n : ℕ} {env : Env Q} (hν : ν ≤ 64) (hQ : a ^ h < Q)
    (hs : (positionFC x ν a h ha ha2).Spec n env) :
    ∃ pos : List (Fin a),
      List.Forall₂ (fun e i => OneHot env e i) ((positionFC x ν a h ha ha2).main.output n) pos ∧
        pos = digits a h ((x.eval env).val % 2 ^ ν) := by
  obtain ⟨hc, hd⟩ := hs
  obtain ⟨pos, hpos, _, hdig⟩ := digitsFC_sound a ha ha2 h _ _ env hQ hd
  rw [show (canonicalCircuit x).main.output n = n from rfl, low_bits_val x ν hν hc] at hdig
  exact ⟨pos, hpos, hdig⟩

/-- The position the rows mark is the one the compiled verifier opens: `digits a h` of the index
of the shift query that `CompiledStep.decodeMid` reads from the element, with `val = ZMod.val`. -/
theorem positionFC_draw (env : Env Q) :
    digits a h ((x.eval env).val % 2 ^ ν) =
      digits a h (binEquiv ν ((binEquiv ν).symm
        (RoK.IndexDraw.position ZMod.val (2 ^ ν) (x.zval env)))) := by
  rw [Equiv.apply_symm_apply]
  show _ = digits a h ((x.zval env).val % 2 ^ ν)
  rw [Lin.zval, val_toZ]

theorem positionFC_assume {n : ℕ} (hν : ν ≤ 64) (hx : x.DependsBelow n) :
    (positionFC x ν a h ha ha2).Assumptions n ∧
      ∀ e ∈ (positionFC x ν a h ha ha2).main.output n, ∀ j,
        (e j).DependsBelow ((positionFC x ν a h ha ha2).main.next n) :=
  have hd := digitsFC_assume a ha ha2 h
    ((dependsBelow_weighted (q := Q) (2 ^ ·) n ν).mono (show n + ν ≤ n + 66 by omega))
  ⟨⟨hx, hd.1⟩, hd.2⟩

/-- The position's prover makes every row hold when the tree has a leaf for each of the `2^ν`
positions. -/
theorem positionFC_pre {n : ℕ} (env : Env Q) (hν : ν ≤ 64) (hleaves : 2 ^ ν ≤ a ^ h)
    (hx : x.DependsBelow n) : (positionFC x ν a h ha ha2).Pre n env :=
  FormalCircuit.andThen_pre_of (c₁ := canonicalCircuit x) hx trivial fun env' hc _ =>
    digitsFC_pre a ha ha2 h
      ((dependsBelow_weighted (q := Q) (2 ^ ·) n ν).mono (show n + ν ≤ n + 66 by omega))
      (by
        rw [show (canonicalCircuit x).main.output n = n from rfl, low_bits_val x ν hν hc]
        exact lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos ν)) hleaves)

/-- **The position's size**: `66 + h · a` columns and `68 + h · (a + 1)` rows. -/
theorem positionFC_sized :
    (positionFC x ν a h ha ha2).Sized (66 + h * a) (68 + h * (a + 1)) :=
  ((canonicalCircuit_sized x).andThen fun _ => digitsFC_sized a ha ha2 h _).congr rfl
    (by omega)

/-- **Soundness from the rows.** For `x` depending only on the columns below the start, `ν ≤ 64`
and `a^h < q`, the rows give forms that mark the digits of the position the compiled verifier
reads from `x`. -/
theorem position_rows_sound {n : ℕ} (env : Env Q) (hν : ν ≤ 64) (hQ : a ^ h < Q)
    (hx : x.DependsBelow n)
    (hrows : RowsHold env (rows ((positionFC x ν a h ha ha2).main.ops n))) :
    ∃ pos : List (Fin a),
      List.Forall₂ (fun e i => OneHot env e i) ((positionFC x ν a h ha ha2).main.output n) pos ∧
        pos = digits a h (binEquiv ν ((binEquiv ν).symm
          (RoK.IndexDraw.position ZMod.val (2 ^ ν) (x.zval env)))) := by
  rw [← positionFC_draw]
  exact positionFC_sound x ν a h ha ha2 hν hQ
    ((positionFC x ν a h ha ha2).sound n env (positionFC_assume x ν a h ha ha2 hν hx).1 hrows)

/-- **Completeness.** For `ν ≤ 64` and a tree with a leaf for each of the `2^ν` positions, the
prover's assignment `fill` makes every row hold and changes only the position's own columns. -/
theorem position_complete {n : ℕ} (env : Env Q) (hν : ν ≤ 64) (hleaves : 2 ^ ν ≤ a ^ h)
    (hx : x.DependsBelow n) :
    AgreesOutside env (fill ((positionFC x ν a h ha ha2).main.ops n) env) n
        (width ((positionFC x ν a h ha ha2).main.ops n)) ∧
      RowsHold (fill ((positionFC x ν a h ha ha2).main.ops n) env)
        (rows ((positionFC x ν a h ha ha2).main.ops n)) :=
  (positionFC x ν a h ha ha2).complete n env (positionFC_assume x ν a h ha ha2 hν hx).1
    (positionFC_pre x ν a h ha ha2 env hν hleaves hx)

/-- The position has one level of forms for each level of the tree. -/
theorem positionFC_length (n : ℕ) : ((positionFC x ν a h ha ha2).main.output n).length = h :=
  digitsFC_length a ha ha2 h _ _

end Position

/-! ## One opening -/

section Opening

open RoK RoK.HashTree

variable (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q) (x : Lin Q)
  (ν h : ℕ) (root : Fin T.digest → Lin Q) (leaf : Fin T.width → Lin Q)
  (kids : List (Fin T.arity → Fin T.digest → Lin Q))

/-- **One opening of a tree at the position a squeezed element names**: the position's digits,
then the path check with the children `kids`, one node for each level from the root down. Its
result is the position's forms, for a second tree of the same arity. -/
def openFC : FormalCircuit Q (List (Fin T.arity → Lin Q)) :=
  (positionFC x ν T.arity h hT hT2).andThen fun es =>
    (pathFC T root leaf (es.zip kids)).mapOut fun _ => es

/-- **Soundness of an opening.** The rows give the specification's `VerifiesOn` on Poseidon2 of
the root, the leaf and the path whose children are `kids` and whose position is `digits` of the
shift query that the compiled verifier reads from `x`: the two facts `AcceptsOn` and `Decides`
ask of each opened row. -/
theorem openFC_sound {n : ℕ} {env : Env Q} (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hk : kids.length = h) (hs : (openFC T hT hT2 x ν h root leaf kids).Spec n env) :
    T.VerifiesOn (Duplex.poseidonZ Q) (fun k => (root k).zval env) (fun i => (leaf i).zval env)
        (zOpen env (digits T.arity h (binEquiv ν ((binEquiv ν).symm
          (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env))))) kids) ∧
      List.Forall₂ (fun e i => OneHot env e i) ((openFC T hT hT2 x ν h root leaf kids).main.output n)
        (digits T.arity h (binEquiv ν ((binEquiv ν).symm
          (IndexDraw.position ZMod.val (2 ^ ν) (x.zval env))))) := by
  obtain ⟨hpos, hpath⟩ := hs
  obtain ⟨pos, hot, rfl⟩ := positionFC_sound x ν T.arity h hT hT2 hν hQ hpos
  rw [← positionFC_draw]
  have hlen : ((positionFC x ν T.arity h hT hT2).main.output n).length = kids.length := by
    rw [positionFC_length, hk]
  refine ⟨?_, hot⟩
  rw [← zPath_zip env _ _ kids hlen]
  exact pathFC_sound T (oneHot_zip kids hlen hot) hpath

theorem openFC_assume {n : ℕ} (hν : ν ≤ 64) (hx : x.DependsBelow n)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hkids : ∀ k ∈ kids, ∀ j c, (k j c).DependsBelow n) :
    (openFC T hT hT2 x ν h root leaf kids).Assumptions n := by
  obtain ⟨hA, hD⟩ := positionFC_assume x ν T.arity h hT hT2 hν hx
  have hle := (positionFC x ν T.arity h hT hT2).le_next n
  exact ⟨hA, pathFC_assume T (fun k => (hr k).mono hle) (fun i => (hl i).mono hle) fun s hs =>
    ⟨hD s.1 (List.of_mem_zip hs).1, fun j c => (hkids s.2 (List.of_mem_zip hs).2 j c).mono hle⟩⟩

/-- **Completeness of an opening.** For a tree with a leaf for each of the `2^ν` positions, and
a root, a leaf and children that verify at the position `x` names, the prover's assignment `fill`
makes every row hold and changes only the opening's own columns. -/
theorem openFC_complete {n : ℕ} (env : Env Q) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (hk : kids.length = h) (hx : x.DependsBelow n)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hkids : ∀ k ∈ kids, ∀ j c, (k j c).DependsBelow n)
    (hver : T.VerifiesOn (Duplex.poseidonZ Q) (fun k => (root k).zval env)
      (fun i => (leaf i).zval env)
      (zOpen env (digits T.arity h ((x.eval env).val % 2 ^ ν)) kids)) :
    AgreesOutside env (fill ((openFC T hT hT2 x ν h root leaf kids).main.ops n) env) n
        (width ((openFC T hT hT2 x ν h root leaf kids).main.ops n)) ∧
      RowsHold (fill ((openFC T hT hT2 x ν h root leaf kids).main.ops n) env)
        (rows ((openFC T hT hT2 x ν h root leaf kids).main.ops n)) := by
  have hA := openFC_assume T hT hT2 x ν h root leaf kids hν hx hr hl hkids
  obtain ⟨hAp, hD⟩ := positionFC_assume x ν T.arity h hT hT2 hν hx
  have hle := (positionFC x ν T.arity h hT hT2).le_next n
  refine (openFC T hT hT2 x ν h root leaf kids).complete n env hA
    (FormalCircuit.andThen_pre_of hAp (positionFC_pre x ν T.arity h hT hT2 env hν hleaves hx)
      fun env' hspec hag => ?_)
  obtain ⟨pos, hot, rfl⟩ := positionFC_sound x ν T.arity h hT hT2 hν hQ hspec
  have hlen : ((positionFC x ν T.arity h hT hT2).main.output n).length = kids.length := by
    rw [positionFC_length, hk]
  refine pathFC_pre T env' (fun k => (hr k).mono hle) (fun i => (hl i).mono hle) (fun s hs =>
    ⟨hD s.1 (List.of_mem_zip hs).1, fun j c => (hkids s.2 (List.of_mem_zip hs).2 j c).mono hle⟩)
    (oneHot_zip kids hlen hot) ?_
  rw [zPath_zip env' _ _ kids hlen, zOpen_congr hag _ hkids, hx env' env hag,
    show (fun k => (root k).zval env') = fun k => (root k).zval env from
      funext fun k => congrArg toZ (hr k env' env hag),
    show (fun i => (leaf i).zval env') = fun i => (leaf i).zval env from
      funext fun i => congrArg toZ (hl i env' env hag)]
  exact hver

/-- **An opening's size**: the position's `66 + h · a` columns, `150` for each of the
specification's `pathCalls` permutation calls, and `a · digest` for each level. -/
theorem openFC_sized (hk : kids.length = h) :
    (openFC T hT hT2 x ν h root leaf kids).Sized
      (66 + h * T.arity + (150 * T.pathCalls 12 h + h * (T.arity * T.digest)))
      (68 + h * (T.arity + 1) + (150 * T.pathCalls 12 h + h * (T.arity * T.digest) + T.digest)) :=
  (positionFC_sized x ν T.arity h hT hT2).andThen fun n => by
    have hlen : (((positionFC x ν T.arity h hT hT2).main.output n).zip kids).length = h := by
      rw [List.length_zip, positionFC_length, hk, Nat.min_self]
    have := (pathFC_sized T root leaf (((positionFC x ν T.arity h hT hT2).main.output n).zip
      kids)).mapOut fun _ => (positionFC x ν T.arity h hT hT2).main.output n
    rwa [hlen] at this

end Opening

end ProtogaLattice.Exec.Circuit
