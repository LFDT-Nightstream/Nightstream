import ProtogaLattice.Implementation.Circuits.Gadgets.Sampler

/-!
# Seventh-power digit checks for the compact recursive verifier

DR-035's compact circuit uses DR-023's five-word decoder adapted from SuperNeo's wide
reduction (see `Circuit.Sampler` and `NOTICE`). DR-032's degree-seven gate checks a centered
ternary digit in one row and a quinary digit in two rows at v1's prime.
-/

namespace ProtogaLattice.Exec.Circuit.CompactSampler

open Fin.CommRing
local notation "Q" => Params.v1Modulus

section Rows
variable (s m : ℕ)

/-- With square `s = c²`, the second row factors as
`c (c² − 1) (c² − 4) (c² + 5) = 0`. The last factor has no root at v1's prime. -/
def quinaryRows (c s : Lin Q) : List (Row Q) :=
  [Row.product c c s, ⟨c, .ofConst 20 - s.smul 21, 0, c⟩]

/-- At v1's prime the fixed points of the seventh power are 0, 1 and −1. -/
def ternaryRow (t : Lin Q) : Row Q :=
  Row.pow7 (t - .ofConst 1) (t - .ofConst 1)

def wideRows : List (Row Q) :=
  (List.range 64).flatMap (fun h => quinaryRows (.var (m + h)) (.var (m + 64 + h))) ++
    (List.range 158).map (fun j => ternaryRow (.var (m + 128 + j))) ++
    (List.finRange 7).map (checkRow s m)

end Rows

section Values
variable (xs : Fin 5 → Lin Q) (s m : ℕ)
/-- The first batch: the 64 coefficients, their squares, and the 109 base-3 digits of
`N / 5^64`. -/
def digitExprs (j : ℕ) : Expr Q :=
  if j < 64 then coeffExpr xs j
  else if j < 128 then .pow (coeffExpr xs (j - 64)) 2
  else drawExpr xs (divPow 5 64 ++ divPow 3 (j - 128) ++ [.mod 3])

/-- The wide reduction, with 237 digit and square columns and 49 check-digit columns. -/
def wide : Program Q (Fin 64 → Lin Q) := fun m =>
  (fun h => .var (m + h), m + 286,
    [.witness m 237 (.exprs (digitExprs xs)), .witness (m + 237) 49 (.exprs (checkExprs s m))] ++
      (wideRows s m).map .row)

theorem rows_wide : rows ((wide xs s).ops m) = wideRows s m := by
  show rows ([Op.witness m 237 _, Op.witness (m + 237) 49 _] ++
    (wideRows s m).map Op.row) = _
  rw [rows_append, rows_map_row]
  rfl

theorem width_wide : width ((wide xs s).ops m) = 286 := by
  show width ([Op.witness m 237 _, Op.witness (m + 237) 49 _] ++
    (wideRows s m).map Op.row) = _
  rw [width_append, width_map_row]
  rfl

def wideFill₁ (env : Env Q) : Env Q := fun i =>
  if m ≤ i ∧ i < m + 237 then (digitExprs xs (i - m)).eval env else env i

def wideFill₂ (env : Env Q) : Env Q := fun i =>
  if m + 237 ≤ i ∧ i < m + 237 + 49 then (checkExprs s m (i - (m + 237))).eval (wideFill₁ xs m env)
  else wideFill₁ xs m env i

theorem fill_wide (env : Env Q) (i : ℕ) : fill ((wide xs s).ops m) env i =
    wideFill₂ xs s m env i := by
  show fill ([Op.witness m 237 _, Op.witness (m + 237) 49 _] ++
    (wideRows s m).map Op.row) env i = _
  rw [fill_append, fill_map_row]
  rfl

end Values

theorem noSquareNegFive (x : ZMod Q) : x ^ 2 ≠ -5 := by
  intro hx
  have hs : IsSquare (-5 : ZMod Q) := (isSquare_iff_exists_sq _).mpr ⟨x, hx.symm⟩
  have he := (ZMod.euler_criterion Q (a := -5) (by unfold Params.v1Modulus; reduce_mod_char; decide)).mp hs
  unfold Params.v1Modulus at he
  norm_num only [Nat.reduceDiv] at he
  reduce_mod_char at he
  exact (by decide : (18446744073709551556 : ZMod 18446744073709551557) ≠ 1) he

theorem ternary_roots {x : ZMod Q} (h : x ^ 7 = x) :
    x = 0 ∨ x = 1 ∨ x = -1 := by
  rcases eq_or_ne x 0 with rfl | hx
  · exact Or.inl rfl
  have hp : (x ^ 6 - 1) * x = 0 := by linear_combination h
  have h6 := sub_eq_zero.mp ((mul_eq_zero.mp hp).resolve_right hx)
  have h2 : x ^ 2 = 1 := by
    rw [← orderOf_dvd_iff_pow_eq_one]
    have hd := Nat.dvd_gcd (orderOf_dvd_of_pow_eq_one h6) (ZMod.orderOf_dvd_card_sub_one hx)
    rwa [show Nat.gcd 6 (Q - 1) = 2 by decide] at hd
  have hp2 : (x - 1) * (x + 1) = 0 := by linear_combination h2
  rcases mul_eq_zero.mp hp2 with h1 | h1
  · exact Or.inr (.inl (sub_eq_zero.mp h1))
  · exact Or.inr (.inr (eq_neg_of_add_eq_zero_left h1))

theorem quinary_roots {x : ZMod Q} (h : x * (20 - 21 * (x * x)) + x ^ 7 = 0) :
    (x + 2) * (x + 2 - 1) * (x + 2 - 2) * (x + 2 - 3) * (x + 2 - 4) = 0 := by
  have hp : ((x + 2) * (x + 2 - 1) * (x + 2 - 2) * (x + 2 - 3) * (x + 2 - 4)) * (x ^ 2 + 5) = 0 := by
    linear_combination h
  exact (mul_eq_zero.mp hp).resolve_right (fun hz => noSquareNegFive x (eq_neg_of_add_eq_zero_left hz))

theorem quinary_sound (c s : Lin Q) (env : Env Q) (h : RowsHold env (quinaryRows c s)) :
    (c.eval env + Fin.ofNat Q 2).val ≤ 4 := by
  simp only [quinaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Row.Holds, Lin.eval_sub, Lin.eval_smul, Lin.eval_ofConst, Lin.eval_zero] at h
  obtain ⟨hs, hp⟩ := h
  rw [← hs] at hp
  have hz := congrArg toZ hp
  simp only [toZ_mul, toZ_add, toZ_sub, toZ_pow, toZ_zero] at hz
  change _ * ((20 : ZMod Q) - 21 * _) + _ = 0 at hz
  have hprod := quinary_roots hz
  refine val_le_of_toZ (by rw [Q_val]; norm_num) ?_
  rw [toZ_add, toZ_ofNat]
  rcases mul_eq_zero.mp hprod with hprod | h4
  · rcases mul_eq_zero.mp hprod with hprod | h3
    · rcases mul_eq_zero.mp hprod with hprod | h2
      · rcases mul_eq_zero.mp hprod with h0 | h1
        · exact ⟨0, by norm_num, by push_cast; linear_combination h0⟩
        · exact ⟨1, by norm_num, by push_cast; linear_combination h1⟩
      · exact ⟨2, by norm_num, by push_cast; linear_combination h2⟩
    · exact ⟨3, by norm_num, by push_cast; linear_combination h3⟩
  · exact ⟨4, le_rfl, by push_cast; linear_combination h4⟩

theorem ternary_sound (t : Lin Q) (env : Env Q) (h : (ternaryRow t).Holds env) :
    (t.eval env).val ≤ 2 := by
  rw [ternaryRow, Row.pow7_holds, Lin.eval_sub, Lin.eval_ofConst] at h
  have hz := congrArg toZ h
  simp only [toZ_pow, toZ_sub, toZ_one] at hz
  refine val_le_of_toZ (by rw [Q_val]; norm_num) ?_
  rcases ternary_roots hz with h1 | h2 | h0
  · exact ⟨1, by norm_num, by push_cast; linear_combination h1⟩
  · exact ⟨2, le_rfl, by push_cast; linear_combination h2⟩
  · exact ⟨0, by norm_num, by push_cast; linear_combination h0⟩

theorem wide_sound (s m : ℕ) (env : Env Q)
    (hbits : ∀ k < 5, ∀ i < 64, env (s + 66 * k + i) = 0 ∨ env (s + 66 * k + i) = 1)
    (h : RowsHold env (wideRows s m)) (h' : ℕ) (hh : h' < 64) :
    env (m + h') = ofInt (((lval env (drawTerms s) % 5 ^ 64 / 5 ^ h' % 5 : ℕ) : ℤ) - 2) := by
  rw [wideRows, rowsHold_append, rowsHold_append] at h
  obtain ⟨⟨hq, ht⟩, hc⟩ := h
  have hD : ∀ h < 64, (env (m + h) + Fin.ofNat Q 2).val ≤ 4 := fun h hh => by
    have := quinary_sound (.var (m + h)) (.var (m + 64 + h)) env fun r hr =>
      hq r (List.mem_flatMap.mpr ⟨h, List.mem_range.mpr hh, hr⟩)
    simpa only [Lin.eval_var] using this
  have hT : ∀ j < 158, (env (m + 128 + j)).val ≤ 2 := fun j hj => by
    have := ternary_sound (.var (m + 128 + j)) env
      (ht _ (List.mem_map.mpr ⟨j, List.mem_range.mpr hj, rfl⟩))
    simpa only [Lin.eval_var] using this
  exact decode_of_digit_bounds s m env hbits hD hT hc h' hh

theorem quinary_complete {d : ℕ} (hd : d < 5) (c s : Lin Q) (env : Env Q)
    (hc : c.eval env = Fin.ofNat Q d - Fin.ofNat Q 2)
    (hs : s.eval env = c.eval env * c.eval env) : RowsHold env (quinaryRows c s) := by
  simp only [quinaryRows, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Row.Holds, Lin.eval_smul, Lin.eval_sub, Lin.eval_ofConst, Lin.eval_zero, hs, true_and]
  apply toZ_injective
  simp only [toZ_mul, toZ_sub, toZ_pow, toZ_add, toZ_ofNat, toZ_zero, hc]
  change (_ - _) * ((20 : ZMod Q) - 21 * _) + _ = 0
  interval_cases d <;> push_cast <;> ring

theorem ternary_complete {d : ℕ} (hd : d < 3) (t : Lin Q) (env : Env Q)
    (ht : t.eval env = Fin.ofNat Q d) : (ternaryRow t).Holds env := by
  rw [ternaryRow, Row.pow7_holds, Lin.eval_sub, Lin.eval_ofConst, ht]
  apply toZ_injective
  simp only [toZ_sub, toZ_pow, toZ_ofNat, toZ_one]
  interval_cases d <;> push_cast <;> ring

theorem wideRows_depends {s m : ℕ} (h : s + 330 ≤ m) :
    ∀ r ∈ wideRows s m, r.DependsBelow (m + 286) := by
  intro r hr
  rw [wideRows] at hr
  rcases List.mem_append.mp hr with hr | hr
  · rcases List.mem_append.mp hr with hr | hr
    · obtain ⟨h, hh, hr⟩ := List.mem_flatMap.mp hr
      simp only [List.mem_range] at hh
      have hc : (Lin.var (m + h) : Lin Q).DependsBelow (m + 286) := Lin.dependsBelow_var (by omega)
      have hs : (Lin.var (m + 64 + h) : Lin Q).DependsBelow (m + 286) :=
        Lin.dependsBelow_var (by omega)
      simp only [quinaryRows, List.mem_cons, List.not_mem_nil, or_false] at hr
      rcases hr with rfl | rfl
      · exact Row.product_dependsBelow hc hc hs
      · rw [Row.DependsBelow]
        exact ⟨hc, (Lin.dependsBelow_ofConst _ _).sub (hs.smul _), Lin.dependsBelow_zero _, hc⟩
    · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hr
      have hj := List.mem_range.mp hj
      have ht : (Lin.var (m + 128 + j) : Lin Q).DependsBelow (m + 286) :=
        Lin.dependsBelow_var (by omega)
      exact Row.pow7_dependsBelow (ht.sub (Lin.dependsBelow_ofConst _ _)) (ht.sub (Lin.dependsBelow_ofConst _ _))
  · obtain ⟨r, -, rfl⟩ := List.mem_map.mp hr
    refine Row.equal_dependsBelow ?_ ?_
    · refine (lsum_dependsBelow _ fun t ht => ?_).add (Lin.dependsBelow_ofConst _ _)
      obtain ⟨t', ht', rfl⟩ := mem_reduce ht
      exact drawTerms_depends (by omega) t' ht'
    · refine (lsum_dependsBelow _ fun t ht => ?_).add
        (lsum_dependsBelow _ fun t ht => (checkTerms_depends m r t ht).mono (by omega))
      obtain ⟨t', ht', rfl⟩ := mem_reduce ht
      exact (resultTerms_depends m t' ht').mono (by omega)

/-- The prover's assignment makes the wide reduction's rows hold, from an assignment whose
decompositions hold the five elements' canonical bits. -/
theorem wide_complete (xs : Fin 5 → Lin Q) (s m : ℕ) (hsm : s + 330 ≤ m) (env : Env Q)
    (hc : ∀ k : Fin 5, CanonSpec (xs k) (s + 66 * k) env) :
    RowsHold (fill ((wide xs s).ops m) env) (wideRows s m) := by
  set E := fill ((wide xs s).ops m) env with hE
  set F := wideFill₁ xs m env with hF
  have hlt : ∀ i < m, E i = env i := fun i hi => by
    rw [hE, fill_wide, wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_right (by omega)]
  have hFE : ∀ i < m + 237, F i = E i := fun i hi => by
    rw [hE, fill_wide, wideFill₂, ite_eq_right (by omega)]
  have hdig : ∀ j < 237, E (m + j) = (digitExprs xs j).eval env := fun j hj => by
    rw [hE, fill_wide, wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_left (by omega), Nat.add_sub_cancel_left]
  have hchk : ∀ j < 49, E (m + 237 + j) = (checkExprs s m j).eval F := fun j hj => by
    rw [hE, fill_wide, wideFill₂, ite_eq_left (by omega),
      Nat.add_sub_cancel_left]
  set N := drawNat xs env with hN
  have hcoef : ∀ h < 64, E (m + h) = Fin.ofNat Q (N / 5 ^ h % 5) - Fin.ofNat Q 2 := fun h hh => by
    rw [hdig h (by omega), digitExprs, ite_eq_left hh, eval_coeffExpr]
  have hsq : ∀ h < 64, E (m + 64 + h) = E (m + h) * E (m + h) := fun h hh => by
    rw [Nat.add_assoc, hdig (64 + h) (by omega), digitExprs, ite_eq_right (by omega), ite_eq_left (by omega),
      Nat.add_sub_cancel_left, hcoef h hh, ← eval_coeffExpr]
    exact pow_two _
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
    refine quinary_complete (Nat.mod_lt (N / 5 ^ h) (show 5 > 0 by norm_num)) _ _ E ?_ ?_ row hrow
    · rw [Lin.eval_var, hcoef h hh]
    · rw [Lin.eval_var, Lin.eval_var, hsq h hh]
  · obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    have hj := List.mem_range.mp hj
    by_cases hjq : j < 109
    · exact ternary_complete (Nat.mod_lt (N / 5 ^ 64 / 3 ^ j) (show 3 > 0 by norm_num)) _ E
        (by rw [Lin.eval_var, hT j hjq])
    · have hv := hchk (j - 109) (by omega)
      rw [eval_checkExprs, show m + 237 + (j - 109) = m + 128 + j by omega] at hv
      exact ternary_complete (Nat.mod_lt _ (show 3 > 0 by norm_num)) _ E (by rw [Lin.eval_var, hv])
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
    rw [fill_wide, wideFill₂, ite_eq_right (by omega), wideFill₁,
      ite_eq_right (by omega)]
  rows_depend m ha := by
    rw [rows_wide, width_wide]
    exact wideRows_depends ha

def drawChain (xs : Fin 5 → Lin Q) : FormalCircuit Q (Fin 64 → Lin Q) :=
  (canonicalCircuit (xs 0)).andThen fun s =>
  (canonicalCircuit (xs 1)).andThen fun _ =>
  (canonicalCircuit (xs 2)).andThen fun _ =>
  (canonicalCircuit (xs 3)).andThen fun _ =>
  (canonicalCircuit (xs 4)).andThen fun _ => wideFC xs s

/-- A challenge of `C` from the five squeezed forms `xs`: the decompositions, then the wide
reduction. Its result is the 64 coefficients' columns, and its prover needs nothing of the
assignment it starts from. -/
def drawFC (xs : Fin 5 → Lin Q) : FormalCircuit Q (Fin 64 → Lin Q) where
  main := (drawChain xs).main
  Assumptions := (drawChain xs).Assumptions
  Spec := (drawChain xs).Spec
  next_eq := (drawChain xs).next_eq
  sound := (drawChain xs).sound
  complete n env ha _ := (drawChain xs).complete n env ha (Circuit.drawChain_pre xs n env ha)
  rows_depend := (drawChain xs).rows_depend

theorem drawFC_output (xs : Fin 5 → Lin Q) (n : ℕ) :
    (drawFC xs).main.output n = fun h => .var (n + 330 + h) := by
  show (fun h : Fin 64 => (Lin.var (n + 66 + 66 + 66 + 66 + 66 + h) : Lin Q)) = _
  rw [show n + 66 + 66 + 66 + 66 + 66 = n + 330 by omega]

theorem drawFC_sound (xs : Fin 5 → Lin Q) (n : ℕ) (env : Env Q) (h : (drawFC xs).Spec n env) :
    RqC.ofFn (fun i => ((drawFC xs).main.output n i).eval env) =
      challengeOfDraw fun k => (xs k).eval env := by
  have hd := Circuit.drawFC_sound xs n env h
  rw [Circuit.drawFC_output] at hd
  rw [drawFC_output]
  exact hd

theorem drawFC_assumptions {xs : Fin 5 → Lin Q} {n : ℕ} (hx : ∀ k, (xs k).DependsBelow n) :
    (drawFC xs).Assumptions n ∧
      ∀ i, ((drawFC xs).main.output n i).DependsBelow ((drawFC xs).main.next n) := by
  refine ⟨(Circuit.drawFC_assumptions hx).1, fun i => ?_⟩
  change (Lin.var (n + 66 + 66 + 66 + 66 + 66 + i) : Lin Q).DependsBelow
    (n + 66 + 66 + 66 + 66 + 66 + 286)
  exact Lin.dependsBelow_var (by omega)

end ProtogaLattice.Exec.Circuit.CompactSampler
