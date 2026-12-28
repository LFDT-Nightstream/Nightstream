import tests.Whiteout.StepAccess

/-! # The blinding tail vanishes in both arguments of the compiled quadratic form -/

namespace Whiteout.SaltRadical
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepMessage,`StepAccess] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def Agree (x y : Input slices) :=
  x.1 = y.1 ∧ ∀ i : Fin slices, i.val < 21680 → x.2 i = y.2 i

variable {x x' y y' : Input slices}

private theorem unit_eq (h : Agree x x') : unitTerm x = unitTerm x' :=
  congrArg baseMap h.1

private theorem constant_eq (h : Agree x x') (a : E) : constant a x = constant a x' :=
  congrArg (scalar a * ·) (unit_eq h)

private theorem block_eq (h : Agree x x') (i : ℕ) (hi : i < 21680) : block i x = block i x' := by
  have fit : i < slices := hi.trans (by decide)
  change (if h : i < slices then baseMap (x.2 ⟨i,h⟩) else 0) =
    (if h : i < slices then baseMap (x'.2 ⟨i,h⟩) else 0)
  rw [dite_eq_left fit,dite_eq_left fit,h.2 _ hi]

private theorem packed_eq (h : Agree x x') (i : ℕ) (hi : i ≤ 24) :
    packed 99 i x = packed 99 i x' := by
  delta packed
  rw [LinearMap.sum_apply,LinearMap.sum_apply]
  refine sum_congr rfl fun j _ => ?_
  rw [times_apply,times_apply,block_eq h _ (by delta sliceOf padStart; omega)]

private theorem slot_eq (h : Agree x x') {i : ℕ} (hi : i < 816) : slotTerm i x = slotTerm i x' := by
  delta slotTerm
  split
  · exact packed_eq h _ (operand_index ‹i ∈ operands›).le
  · delta regular
    rw [LinearMap.sum_apply,LinearMap.sum_apply]
    refine sum_congr rfl fun j _ => ?_
    have fit : sliceIndex (regularIndex (regularSlot i) j) < 21680 := by
      rw [(regular_location _ _).1]
      delta regularSlot padStart
      omega
    exact congrArg (fun z => scalar (radix j) *
      (negaTwR (axis (coordinate (regularIndex (regularSlot i) j))) * z)) (block_eq h _ fit)

private theorem cut_eq (h : Agree x x') (point : List E) : cutTerm point x = cutTerm point x' := by
  let p := List.replicate (20 - point.length) 0 ++ point.reverse
  change Cut.lift 4 976256 p (cutBlocks x) = Cut.lift 4 976256 p (cutBlocks x')
  rw [Cut.lift_apply,Cut.lift_apply]
  refine sum_congr rfl fun b hb => sum_congr rfl fun r hr => congrArg (_ * ·) ?_
  apply block_eq h
  rw [mem_range] at hb hr
  delta Cut.ringCount at hb
  split at hb <;> omega

private theorem form_eq (h : Agree x x') {n : ℕ} (hn : n ≤ 816)
    (a : E) (ts : List (Fin n × E)) :
    (constant a + (ts.map fun t => times t.2 (slotTerm t.1.val)).sum : Term slices) x =
    (constant a + (ts.map fun t => times t.2 (slotTerm t.1.val)).sum : Term slices) x' := by
  rw [LinearMap.add_apply,LinearMap.add_apply,constant_eq h]
  apply congrArg (_ + ·)
  induction ts with
  | nil => simp
  | cons t ts ih =>
    rw [List.map_cons,List.sum_cons,LinearMap.add_apply,LinearMap.add_apply,
      times_apply,times_apply,slot_eq h (t.1.isLt.trans_le hn),ih]

private theorem linear_eq (h : Agree x x') (a : Residual.Affine E) :
    linearRow appPads a x = linearRow appPads a x' :=
  form_eq h (by decide) a.constant a.terms

private theorem claim_eq (h : Agree x x') (a : ClaimForm) : a.term x = a.term x' :=
  form_eq h le_rfl a.offset a.terms

private theorem product_eq (h : Agree x x') (k : Agree y y') (r : Residual.ProductRow E) :
    productRow appPads r x y = productRow appPads r x' y' := by
  delta productRow affine
  rw [LinearMap.sub_apply,LinearMap.sub_apply,LinearMap.sub_apply,LinearMap.sub_apply,
    product_apply,product_apply,unit_eq h,linear_eq k]
  apply congrArg (· - _)
  induction r.first :: r.rest with
  | nil => simp
  | cons t ts ih =>
    have pad : appPads t.pad x = appPads t.pad x' := slot_eq h (i := t.pad.val) (by omega)
    rw [List.map_cons,List.sum_cons,LinearMap.add_apply,LinearMap.add_apply,
      LinearMap.add_apply,LinearMap.add_apply,ih]
    apply congrArg (· + _)
    delta pairRow
    rw [product_apply,product_apply,LinearMap.sub_apply,LinearMap.sub_apply,
      constant_eq h,pad,linear_eq k]

private theorem image_eq (h : Agree x x') (s : Stage) (i : Fin 3) :
    s.image i x = s.image i x' := by
  delta Stage.image
  rw [LinearMap.sub_apply,LinearMap.sub_apply,constant_eq h,packed_eq h _ (by omega)]

private theorem square_eq (h : Agree x x') (s : Stage) (i : Fin 3) :
    s.squareTerm i x = s.squareTerm i x' := by
  delta Stage.squareTerm
  rw [LinearMap.sub_apply,LinearMap.sub_apply,constant_eq h,packed_eq h _ (by omega)]

private theorem w_eq (h : Agree x x') (s : Stage) (i : Fin 3) :
    s.w i x = s.w i x' := by
  delta Stage.w
  rw [LinearMap.sub_apply,LinearMap.sub_apply,constant_eq h,packed_eq h _ (by omega)]

private theorem stage_eq (h : Agree x x') (k : Agree y y') (s : Stage) (i : Fin 3) (j : ℕ) :
    s.row i j x y = s.row i j x' y' := by
  delta Stage.row affine
  split_ifs <;>
    simp only [LinearMap.add_apply,LinearMap.sub_apply,product_apply,times_apply,
      unit_eq h,image_eq h,image_eq k,square_eq h,square_eq k,w_eq h,w_eq k,
      claim_eq k,constant_eq k]

private theorem rows_eq (h : Agree x x') (k : Agree y y') (rel : Residual.Relation E)
    (pre : Native.Prefix) (l : ℕ) : Native.rows rel pre l x y = Native.rows rel pre l x' y' := by
  delta Native.rows affine
  split_ifs
  · rw [product_apply,product_apply,unit_eq h,packed_eq k 24 le_rfl]
  · delta appAt
    split
    · exact product_eq h k _
    · simp
  · delta stageAt
    split
    · exact stage_eq h k _ _ _
    · simp
  · rw [product_apply,product_apply,unit_eq h,linear_eq k]
  · delta Prefix.cut affine
    rw [product_apply,product_apply,LinearMap.sub_apply,LinearMap.sub_apply,unit_eq h,cut_eq k,w_eq k]
  · delta tailRow affine
    split
    · simp
    · rw [product_apply,product_apply,unit_eq h]
      exact congrArg (fun z => unitTerm x' * (negaTwR (axis ⟨l%64,by omega⟩) * z))
        (packed_eq k (l/64-1) (by omega))
  · simp

private theorem aggregate_eq (h : Agree x x') (k : Agree y y') (rel : Residual.Relation E)
    (pre : Native.Prefix) (p : List E) :
    aggregate p (Native.rows rel pre) x y = aggregate p (Native.rows rel pre) x' y' := by
  delta aggregate
  simp only [cubeSum_eq_sum_range,LinearMap.sum_apply]
  refine sum_congr rfl fun i _ => ?_
  exact congrArg (outputScale (weight p i)) (rows_eq h k rel pre i)

private theorem radical (a : Statement) (d : Vec slices)
    (h : ∀ i : Fin slices, i.val < 21680 → d i = 0) : Radical a d := by
  intro v
  have dz : Agree (0,d) 0 := ⟨rfl,h⟩
  have vv : Agree v v := ⟨rfl,fun _ _ => rfl⟩
  delta quad
  simp only [← compiled_eq]
  rw [aggregate_eq dz vv,aggregate_eq vv dz,map_zero,LinearMap.zero_apply,map_zero]
  exact ⟨rfl,rfl⟩

private theorem decoded (rel : Residual.Relation E) (pre : Native.Prefix)
    (s r : Vec slices) (aligned : Aligned rel)
    (h : ∀ i : Fin slices, i.val < 21680 → s i = r i)
    (ok : Decoded rel pre s) : Decoded rel pre r := by
  have eq : Agree (1,s) (1,r) := ⟨rfl,h⟩
  apply decode_rows rel pre aligned
  intro l hl
  rw [← rows_eq eq eq]
  exact encode_rows rel pre aligned ok l hl

end
end Whiteout.SaltRadical
