import tests.Whiteout.Residual

/-! # Evaluation of the compiled residual relation -/

namespace Whiteout.Residual

open ProtogaLattice.Compression.Lib

variable {K : Type} [Field K] {n : ℕ}

theorem eval_powers (init : Affine K) (start ratio : K) (step : Affine K → Fin n → K → Affine K)
    (pads : Slots K) (f : Fin n → K → K)
    (h : ∀ a i w, (step a i w).eval pads = a.eval pads + f i w) :
    (powers init start ratio step).eval pads =
      init.eval pads + ∑ i, f i (start * ratio ^ i.val) := by
  induction n generalizing init start with
  | zero => simp [powers_zero]
  | succ n ih =>
    rw [powers_succ, ih _ _ _ (fun i => f i.succ) (fun c i w => h c i.succ w), h,
      Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ', mul_assoc, add_assoc]

theorem eval_freshStep (wire pads : Slots K) (claim : Affine K) (a r : K)
    (t : Tail (Fin 359)) :
    (freshStep wire claim a r t).eval pads =
      freshRow a (claim.eval pads) (fun j => (wire - pads) (t j)) r := by
  unfold freshStep
  rw [Affine.eval_scale, eval_powers _ _ _ _ _ (fun i w => (wire - pads) (t i) * (w - a))]
  · simp only [freshRow, pow_succ']
  · intro c i w
    rw [Affine.eval_addScaled, eval_slot]

theorem eval_freshClaim (wire pads : Slots K) (d : Draw K n) (t : Fin n → Tail (Fin 359)) :
    (freshClaim wire d t).eval pads =
      runRows (d.rounds (fun i j => (wire - pads) (t i j))) 0 := by
  unfold freshClaim Draw.rounds
  rw [eval_rounds _ _ pads (fun i => fresh (d.alpha i) (d.point i)
      (fun j => (wire - pads) (t i j))), eval_constant]
  intro c i
  exact eval_freshStep wire pads c (d.alpha i) (d.point i) (t i)

theorem eval_jointClaim (wire pads : Slots K) (mu omega : K) :
    (jointClaim wire mu omega).eval pads =
      ∑ i : Fin 3, ∑ j : Fin 5, (decode (wire - pads)).named i j * (mu ^ i.val * omega ^ j.val) := by
  unfold jointClaim
  rw [eval_powers _ _ _ _ pads (fun i w =>
    ∑ j : Fin 5, (decode (wire - pads)).named i j * (w * omega ^ j.val)), eval_constant]
  · simp only [one_mul, zero_add]
  · intro c i w
    rw [eval_powers _ _ _ _ pads (fun j u => (decode (wire - pads)).named i j * u)]
    intro a j v
    rw [Affine.eval_addScaled, eval_slot]
    rfl

theorem eval_mainStep (wire pads : Slots K) (claim : Affine K) (r : K) (t : Pair (Fin 359)) :
    (mainStep wire claim r t).eval pads =
      mainRow (claim.eval pads) (fun j => (wire - pads) (t j)) r := by
  simp only [mainStep, Affine.eval_addScaled, Affine.eval_scale, eval_slot, mainRow]

theorem eval_mainClaim (wire pads : Slots K) (p : Inputs K) (g : K) :
    (mainClaim wire p g).eval pads =
      runRows (p.rounds (decode (wire - pads)))
        (∑ i : Fin 3, ∑ j : Fin 5,
           (decode (wire - pads)).named i j * (p.mu ^ i.val * p.omega ^ j.val)) -
        g * (decode (wire - pads)).evaluation := by
  unfold mainClaim Inputs.rounds
  rw [Affine.eval_addScaled, eval_slot, eval_rounds _ _ pads
    (fun i => main (p.rho i) ((decode (wire - pads)).quadratic i)), eval_jointClaim]
  · rw [mul_neg, mul_comm _ g, ← sub_eq_add_neg]
    rfl
  · intro c i
    exact eval_mainStep wire pads c (p.rho i) ((decode id).quadratic i)

theorem eval_column (wire pads : Slots K) (x : Named (Fin 359)) (o : Offset K) (j : Fin 4) :
    (column wire x o j).eval pads = (wire - pads) (x j.succ) + o j := by
  simp only [column, Affine.eval_addScaled, eval_slot, eval_constant, mul_one]

theorem auxiliary_iff [DecidableEq K] (wire pads : Slots K)
    (x : Named (Fin 359)) (o : Offset K) (z : Aux (Fin 359)) :
    ((auxiliary wire x o z).all fun q => decide (q.eval pads = 0)) = true ↔
      valid (fun i => (wire - pads) (x i)) o (fun i => (wire - pads) (z i)) := by
  simp only [auxiliary, List.all_cons, List.all_nil, Bool.and_true, Bool.and_eq_true,
    decide_eq_true_eq, ProductRow.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    add_zero, eval_pair, eval_column, eval_slot, sub_eq_zero, valid]
  exact and_congr eq_comm (and_congr eq_comm (and_congr eq_comm eq_comm))

theorem eval_laneTerms (wire pads : Slots K) (x : Named (Fin 359)) (o : Offset K)
    (z : Aux (Fin 359)) (lane scale gamma : K) :
    (laneTerms wire x o z lane scale gamma).eval pads =
      residual (fun i => (wire - pads) (x i)) o (fun i => (wire - pads) (z i)) lane scale gamma := by
  simp only [laneTerms, ProductRow.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    eval_pair, Affine.eval_scale, Affine.eval_addScaled, eval_slot, eval_constant, eval_column, residual]
  rw [show (1 : Fin 4).succ = 2 from rfl, show (2 : Fin 4).succ = 3 from rfl]
  ring

theorem eval_combine (a b : ProductRow K) (pads : Slots K) :
    (combine a b).eval pads = a.eval pads + b.eval pads := by
  simp only [ProductRow.eval, combine, List.map_cons, List.map_append, List.sum_cons,
    List.sum_append, Affine.eval_addScaled]
  ring

theorem batch_iff (claim : Affine K) (q : ProductRow K) (pads : Slots K) :
    (batch claim q).eval pads = 0 ↔ claim.eval pads = q.eval pads := by
  simp only [ProductRow.eval, batch, Affine.eval_addScaled, mul_one, sub_eq_zero, eq_sub_iff_add_eq]
  exact eq_comm

theorem check_iff [DecidableEq K] (p : Inputs K) (eq : Fin 2 → K) (g : K)
    (pads wire : Slots K) (hw : eq 0 = p.wasm.scale) (hi : eq 1 = p.interleaving.scale)
    (hg : g = p.G) :
    check p eq g pads wire = true ↔ rows p (decode (wire - pads)) (decodeAux (wire - pads)) := by
  simp only [check, build, Relation.check, List.all_append, List.all_cons, List.all_nil,
    Bool.and_true, Bool.and_eq_true, auxiliary_iff, batch_iff, eval_combine, eval_laneTerms,
    eval_freshClaim, decide_eq_true_eq, eval_mainClaim, hw, hi, hg, rows]
  constructor
  · rintro ⟨main, ⟨⟨⟨a,b⟩, wasm⟩, c⟩, inter⟩
    refine ⟨?_, wasm, inter, main⟩
    intro i
    fin_cases i
    · exact a
    · exact b
    · exact c
  · rintro ⟨aux, wasm, inter, main⟩
    exact ⟨main, ⟨⟨⟨aux 0, aux 1⟩, wasm⟩, aux 2⟩, inter⟩

theorem checked_iff [DecidableEq K] (p : Inputs K) (eq : Fin 2 → K) (g : K) (W : ℕ → K)
    (pads wire : Slots K) (hw : eq 0 = p.wasm.scale) (hi : eq 1 = p.interleaving.scale)
    (hg : g = p.G) :
    (check p eq g pads wire = true ∧ wire 358 - pads 358 = mle (List.ofFn p.rho) W) ↔
      Satisfied p W pads wire := by
  rw [check_iff p eq g pads wire hw hi hg, Satisfied]

end Whiteout.Residual
