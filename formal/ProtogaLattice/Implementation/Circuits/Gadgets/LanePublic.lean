import ProtogaLattice.Implementation.Circuits.Gadgets.LaneBaseDot

/-!
# The public matrix evaluations on the lane cube
-/

namespace ProtogaLattice.Exec.Circuit

open FormalCircuit

variable {q M w : ℕ} [NeZero q] {ℓ₀ ℓ₁ : ℕ}

private def prefixCost (ℓ₁ count : ℕ) := 2 * count + 3 * (ℓ₁ - 1) + 3

def usePublicPrefix (ℓ₀ ℓ₁ : ℕ) (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) : Bool :=
  prefixCost ℓ₁ cells.length < 3 * (ℓ₀ + ℓ₁) * cells.length &&
    cells.all fun c => c.row.val < 2 ^ ℓ₀

def lanePubSize (ℓ₀ ℓ₁ : ℕ) (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) : ℕ :=
  if usePublicPrefix ℓ₀ ℓ₁ cells then prefixCost ℓ₁ cells.length else 3 * (ℓ₀ + ℓ₁) * cells.length

private def lowTerms (T : List (ELin q)) (x : Fin (w + w) → Lin q)
    (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) :=
  cells.map fun c => (eqLoL (binEquiv ℓ₀) T c.row, Lin.smul c.val (pubAtL x c.col))

private def highFactors (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) :=
  List.ofFn fun j : Fin ℓ₁ => ELin.one.sub (ρ (Fin.natAdd ℓ₀ j))

variable [Fact (Odd q)] (r : ℕ)

/-- Evaluate sparse public cells, sharing the high-coordinate factor on rows below `2 ^ ℓ₀`. -/
def lanePubFC (T : List (ELin q)) (x : Fin (w + w) → Lin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) : FormalCircuit q (ELin q) :=
  if usePublicPrefix ℓ₀ ℓ₁ cells then
    (baseDotFC (lowTerms T x cells)).andThen fun lo =>
      (prodFC r (highFactors ρ)).andThen fun hi => eMulCircuit r lo hi
  else pubCellsFC r ρ x cells

theorem lanePublicPrefix_bits (row : Fin (2 ^ (ℓ₀ + ℓ₁))) (h : row.val < 2 ^ ℓ₀) :
    (binEquiv (ℓ₀ + ℓ₁)).symm row =
      Fin.append ((binEquiv ℓ₀).symm ⟨row.val, h⟩) (fun _ : Fin ℓ₁ => false) := by
  apply (binEquiv (ℓ₀ + ℓ₁)).injective
  rw [Equiv.apply_symm_apply]
  apply Fin.ext
  rw [val_binEquiv, Fin.sum_univ_add]
  simp only [Fin.append_left, Fin.append_right, Bool.false_eq_true, ite_false, Finset.sum_const_zero,
    add_zero, Fin.val_castAdd, ← val_binEquiv, Equiv.apply_symm_apply]

theorem lanePubFC_sound [Fact q.Prime] [Fact (NonSquare q r)] {z s : ℕ}
    (C : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ z) s) (T : List (ELin q))
    (x : Fin (C.w + C.w) → Lin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (l : Fin s) {n : ℕ} {env : Env q}
    (hT : T.map (fun a => (a.eval env : Fq2 q r)) =
      (eqVec fun j : Fin ℓ₀ => (ρ (Fin.castAdd ℓ₁ j)).eval env).toList)
    (h : (lanePubFC r T x ρ ((C.mats l).filter fun c => C.isPub c.col)).Spec n env) :
    (((lanePubFC r T x ρ ((C.mats l).filter fun c => C.isPub c.col)).main.output n).eval env :
      Fq2 q r) = pubValC C (fun i => (x i).eval env) (fun i => (ρ i).eval env) l := by
  unfold lanePubFC at h ⊢
  split_ifs at h ⊢ with hprefix
  · obtain ⟨hlo, hhi, hmul⟩ := h
    rw [andThen_output, andThen_output,
      show (((eMulCircuit r _ _).main.output _).eval env : Fq2 q r) = _ from hmul, baseDotFC_sound _ hlo,
      prodFC_sound r _ _ env hhi, highFactors, List.map_ofFn, List.prod_ofFn]
    rw [show ∀ a b : Fq2 q r, Fq2.mul a b = a * b from fun _ _ => rfl, pubValC]
    clear hmul hhi hlo
    generalize ((C.mats l).filter fun c => C.isPub c.col) = cells at hprefix ⊢
    simp only [usePublicPrefix, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hprefix
    obtain ⟨hcost, hrow⟩ := hprefix
    clear hcost
    induction cells with
    | nil => simp [lowTerms]
    | cons c cs ih =>
      simp only [lowTerms, List.map_cons, List.sum_cons, List.foldr_cons, add_mul] at ih ⊢
      rw [ih (fun a ha => hrow a (List.mem_cons_of_mem _ ha))]
      congr 1
      have hc := hrow c (List.mem_cons_self ..)
      rw [eval_eqLoL r _ hT, eqLoC, dite_eq_left hc, lanePublicPrefix_bits c.row hc]
      simp only [Protocols.eqVal_cube]
      rw [Fin.prod_univ_add]
      simp only [Fin.append_left, Fin.append_right, Bool.false_eq_true, ite_false,
        Function.comp_apply, ELin.eval_sub, ELin.eval_one, Lin.eval_smul,
        eval_pubAtL C]
      ring
  · exact pubValFC_sound r C x ρ l n env h

theorem lanePubFC_assumptions (T : List (ELin q)) (x : Fin (w + w) → Lin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) {n : ℕ}
    (hT : ∀ a ∈ T, a.DependsBelow n) (hx : ∀ j, (x j).DependsBelow n)
    (hρ : ∀ j, (ρ j).DependsBelow n) :
    (lanePubFC r T x ρ cells).Assumptions n ∧
      ((lanePubFC r T x ρ cells).main.output n).DependsBelow ((lanePubFC r T x ρ cells).main.next n) := by
  unfold lanePubFC
  split
  · refine andThen_assume (D₁ := fun o m => ELin.DependsBelow o m)
      (baseDotFC_assumptions _ fun a ha => ?_) fun lo m hm hlo => ?_
    · obtain ⟨c, _, rfl⟩ := List.mem_map.mp ha
      refine ⟨eqLoL_depends _ hT _, Lin.DependsBelow.smul _ ?_⟩
      unfold pubAtL
      split
      · exact hx _
      · exact Lin.dependsBelow_zero _
    refine andThen_assume (D₁ := fun o k => ELin.DependsBelow o k)
      (prodFC_assumptions r _ m fun a ha => ?_) fun hi k hk hhi => eMulCircuit_assume r (hlo.mono hk) hhi
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp ha
    exact (ELin.dependsBelow_one _).sub ((hρ _).mono hm)
  · exact pubCellsFC_assumptions r ρ x cells n hρ hx

theorem lanePubFC_noPre (T : List (ELin q)) (x : Fin (w + w) → Lin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) :
    (lanePubFC r T x ρ cells).NoPre := by
  unfold lanePubFC
  split
  · exact andThen_noPre (baseDotFC_noPre _) fun _ =>
      andThen_noPre (prodFC_pre r _) fun _ => eMulCircuit_noPre r _ _
  · exact pubCellsFC_pre r _ _ _

theorem lanePubFC_sized (hℓ : 1 ≤ ℓ₀ + ℓ₁) (T : List (ELin q)) (x : Fin (w + w) → Lin q)
    (ρ : Fin (ℓ₀ + ℓ₁) → ELin q) (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) :
    (lanePubFC r T x ρ cells).Sized (lanePubSize ℓ₀ ℓ₁ cells) (lanePubSize ℓ₀ ℓ₁ cells) := by
  unfold lanePubFC lanePubSize
  split
  · refine ((baseDotFC_sized _).andThen (w₂ := 3 * (ℓ₁ - 1) + 3) (k₂ := 3 * (ℓ₁ - 1) + 3)
      fun _ => ?_).congr (by simp [prefixCost, lowTerms]; omega) (by simp [prefixCost, lowTerms]; omega)
    refine ((prodFC_sized r _).andThen fun _ => eMulCircuit_sized r _ _).congr ?_ ?_ <;> simp [highFactors]
  · exact pubCellsFC_sized r hℓ ρ x cells

/-- The public cells' circuit reads each cell's column by its number. -/
theorem pubCellsFC_castLE {ℓn M M' w : ℕ} (u : Fin ℓn → ELin q) (x : Fin (w + w) → Lin q)
    (h : M ≤ M') : ∀ L : List (FqCell q (2 ^ ℓn) M),
      pubCellsFC r u x (L.map fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩) = pubCellsFC r u x L
  | [] => rfl
  | c :: L => by
    rw [List.map_cons, pubCellsFC, pubCellsFC, pubCellsFC_castLE u x h L]
    rfl

theorem lanePubFC_castLE {M' : ℕ} (h : M ≤ M') (T : List (ELin q))
    (x : Fin (w + w) → Lin q) (ρ : Fin (ℓ₀ + ℓ₁) → ELin q)
    (cells : List (FqCell q (2 ^ (ℓ₀ + ℓ₁)) M)) :
    lanePubFC r T x ρ (cells.map fun c => ⟨c.row, Fin.castLE h c.col, c.val⟩) =
      lanePubFC r T x ρ cells := by
  let widen := fun c : FqCell q (2 ^ (ℓ₀ + ℓ₁)) M => (⟨c.row, Fin.castLE h c.col, c.val⟩ :
    FqCell q (2 ^ (ℓ₀ + ℓ₁)) M')
  have same : usePublicPrefix ℓ₀ ℓ₁ (cells.map widen) = usePublicPrefix ℓ₀ ℓ₁ cells := by
    simp [usePublicPrefix, widen, Function.comp_def]
  change lanePubFC r T x ρ (cells.map widen) = _
  unfold lanePubFC
  rw [same]
  split
  · simp [lowTerms, widen, Function.comp_def, pubAtL]
  · exact pubCellsFC_castLE r ρ x h _

omit [Fact (Odd q)] in
theorem lanePubSize_linked_v1 [Fact q.Prime] {z : ℕ} (hwidth : 9 ≤ 2 ^ z) :
    (∑ l : Fin 4, lanePubSize 6 19
      (((linkedCCS (q := q) (2 ^ (6 + 19)) 4 [] (2 ^ z)).mats l).filter
        fun c => (linkedCCS (q := q) (2 ^ (6 + 19)) 4 [] (2 ^ z)).isPub c.col)) = 73 := by
  let C := linkedCCS (q := q) (2 ^ (6 + 19)) 4 [] (2 ^ z)
  have hrow (l : Fin 4) (c : FqCell q (2 ^ (6 + 19)) (2 ^ z)) (hc : c ∈ C.mats l) :
      c.row.val < 2 ^ 6 := by
    let rs := linkRows (q := q) 4 ++ ([] : List (Row q)).map (Row.shift 9)
    have bound (f : Row q → Lin q)
        (h : c ∈ Poseidon2.formRows 0 (rs.map fun a => (f a).toForm (2 ^ z))) : c.row.val < 2 ^ 6 := by
      have := (Poseidon2.row_mem_formRows h).2
      simp only [List.length_map, rs, List.map_nil, List.append_nil, linkRows, List.length_map,
        List.length_range, Nat.zero_add] at this
      omega
    fin_cases l
    · exact bound Row.a hc
    · exact bound Row.b hc
    · exact bound Row.c hc
    · exact bound Row.s hc
  have low (l : Fin 4) :
      (((C.mats l).filter fun c => C.isPub c.col).all fun c => c.row.val < 2 ^ 6) = true := by
    apply List.all_eq_true.mpr
    intro c hc
    exact decide_eq_true (hrow l c (List.mem_filter.mp hc).1)
  change (∑ l : Fin 4, lanePubSize 6 19 ((C.mats l).filter fun c => C.isPub c.col)) = 73
  simp only [lanePubSize, usePublicPrefix, low, Bool.and_true, C,
    pubCells_linkedCCS (by decide : 4 + 4 + 1 ≤ 2 ^ (6 + 19)) hwidth, Fin.sum_univ_four]
  decide

end ProtogaLattice.Exec.Circuit
