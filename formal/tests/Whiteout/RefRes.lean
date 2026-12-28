import tests.Whiteout.RefResHex

/-! # Constructing and opening the cut residual from the signed witness and outer randomness -/

namespace Whiteout.RefRes
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),(`LawSalt,`LawSalt),
      (`LawGeometry,`LawGeometry),(`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),
      (`SetupZ,`SetupZ),(`PrivateInput,`PrivateInput),(`SaltMatrix,`SaltMatrix),
      (`RefResHex,`RefResHex)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure CutDigits where
  digitAt : ℕ → ℤ
  low : ∀ i, i < 976256 → |digitAt i| ≤ 4

private abbrev Randomness := Salt 81 256 4

variable (st : Stream) (w : CutDigits) (r : Randomness)

private def input (i : ℕ) : ℤ := if i < 976256 then w.digitAt i else 0

private def innerRing (b u : ℕ) : R 256 :=
  ∑ j : Fin 256, ring st (u*256 + j.val) * ring (fun i => (input w i : B)) (b*256 + j.val)

private def innerHex (i : ℕ) : ℤ :=
  let block := i / 4096
  let x := Nega.cf B 256 (innerRing st w (block/5) (block%5)) ⟨i%256,by omega⟩
  planeDigit x (i/256%16)

private def outerInput (i : ℕ) : ℤ :=
  if i < 307200 then innerHex st w i
  else if h : i < 327936 then
    signed (r ⟨(i-307200)/256,by omega⟩ ⟨i%256,by omega⟩)
  else 0

private def makeHead : Head :=
  Head.mk (fun i => if i < 983040 then input w i else outerInput st w r (i-983040))
    (by
      intro i hi
      rw [ite_eq_left (by omega),input,ite_eq_left hi]
      exact w.low i hi)
    (by
      intro i lo hi
      rw [ite_eq_left hi,input,ite_eq_right (by omega)])
    (by
      intro i lo hi
      rw [ite_eq_right (by omega)]
      delta outerInput
      split
      · exact balanced _ _
      · rw [dite_eq_left (by omega)]
        exact size16 _)

private def outerRing (u : ℕ) : R 256 :=
  ∑ j : Fin 1281, ring st (u*1281 + j.val) * ring (fun i => (outerInput st w r i : B)) j.val

private def makeRes : Raw :=
  fun i => Nega.cf B 256 (outerRing st w r (i.val/256)) ⟨i.val%256,by omega⟩

variable (m : Message)

private theorem input_digit (i : ℕ) (hi : i < 983040) :
    digit (nativeVec (makeHead st w r) m middle) i = (input w i : B) := by
  delta nativeVec
  rw [response_digit _ _ (by omega)]
  delta flat
  rw [ite_eq_left (by omega)]
  dsimp only [makeHead]
  rw [ite_eq_left hi]

private theorem cut_digit (i : ℕ) (hi : i < 976256) :
    digit (nativeVec (makeHead st w r) m middle) i = (CutDigits.digitAt w i : B) := by
  rw [input_digit st w r m i (by omega),input,ite_eq_left hi]

private theorem outer_digit (i : ℕ) (hi : i < 327936) :
    digit (nativeVec (makeHead st w r) m middle) (983040+i) = (outerInput st w r i : B) := by
  delta nativeVec
  rw [response_digit _ _ (by omega)]
  delta flat
  rw [ite_eq_left (by omega)]
  dsimp only [makeHead]
  rw [ite_eq_right (by omega),Nat.add_sub_cancel_left]

private theorem inner_plane (p j t : ℕ) (hp : p < 75) (hj : j < 16) (ht : t < 256) :
    outerInput st w r ((p*16+j)*256+t) =
      planeDigit (Nega.cf B 256 (innerRing st w (p/5) (p%5)) ⟨t,ht⟩) j := by
  delta outerInput
  rw [ite_eq_left (by omega)]
  dsimp only [innerHex]
  rw [show ((p*16+j)*256+t)/4096 = p by omega,show ((p*16+j)*256+t)/256%16 = j by omega]
  have pos : (⟨((p*16+j)*256+t)%256,by omega⟩ : Fin 256) = ⟨t,ht⟩ := Fin.ext (by dsimp; omega)
  rw [pos]

private theorem input_ring (b : ℕ) (hb : b < 15) (j : Fin 256) :
    ring (digit (nativeVec (makeHead st w r) m middle)) (b*256+j.val) =
      ring (fun i => (input w i : B)) (b*256+j.val) := by
  delta ring
  apply congrArg (Nega.cf B 256).symm
  funext t
  exact input_digit st w r m _ (by omega)

private theorem outer_ring (j : Fin 1281) :
    ring (digit (nativeVec (makeHead st w r) m middle)) (3840+j.val) =
      ring (fun i => (outerInput st w r i : B)) j.val := by
  delta ring
  apply congrArg (Nega.cf B 256).symm
  funext t
  rw [show (3840+j.val)*256+t.val = 983040+(j.val*256+t.val) by omega]
  exact outer_digit st w r m _ (by omega)

private def cell (i : ℕ) (k : Fin 64) : Fin 256 := ⟨4*k.val+i%4,by omega⟩

private theorem response (i : ℕ) (k : Fin 64) (z : Vec slices) :
    Nega.cf B 64 (responseRow st i z) k =
      Nega.cf B 256 (∑ j : Fin (width (i/20)), ring st (i%20/4*width (i/20)+j.val) *
        ring (digit z) (offset (i/20)+j.val)) (cell i k) := by
  have h := row_cf st (width (i/20)) 0 (offset (i/20)) (i%20/4) z (cell i k)
  have coord : coordinate (cell i k).val = k := Fin.ext (by dsimp only [coordinate,cell]; omega)
  rw [coord,show (cell i k).val%4 = i%4 by dsimp only [cell]; omega] at h
  simp only [zero_add] at h
  exact h

private theorem input_response (i : ℕ) (hi : i < 300) (k : Fin 64) :
    Nega.cf B 64 (responseRow st i (nativeVec (makeHead st w r) m middle)) k =
      Nega.cf B 256 (innerRing st w (i/20) (i%20/4)) (cell i k) := by
  rw [response]
  have hi' : i/20 < 15 := by omega
  rw [show width (i/20) = 256 by delta width; rw [ite_eq_left hi'],
    show offset (i/20) = i/20*256 by delta offset; rw [ite_eq_left hi']]
  delta innerRing
  apply congrArg (fun v => Nega.cf B 256 v (cell i k))
  apply Finset.sum_congr rfl
  intro j _
  rw [input_ring st w r m _ (by omega) j]

private theorem outer_response (i : ℕ) (lo : 300 ≤ i) (hi : i < 320) (k : Fin 64) :
    Nega.cf B 64 (responseRow st i (nativeVec (makeHead st w r) m middle)) k =
      Nega.cf B 256 (outerRing st w r (i%20/4)) (cell i k) := by
  rw [response,show i/20 = 15 by omega]
  rw [show width 15 = 1281 by rfl,show offset 15 = 3840 by rfl]
  delta outerRing
  refine congrArg (fun v => Nega.cf B 256 v (cell i k)) (Finset.sum_congr rfl ?_)
  intro j _
  rw [outer_ring st w r m j]

private theorem gadget_response (i : ℕ) (hi : i < 300) (k : Fin 64) :
    Nega.cf B 64 (gadgetRow i (nativeVec (makeHead st w r) m middle)) k =
      Nega.cf B 256 (innerRing st w (i/20) (i%20/4)) (cell i k) := by
  delta gadgetRow
  rw [ite_eq_left hi]
  simp only [LinearMap.sum_apply,LinearMap.smul_apply,map_sum,map_nsmul,Finset.sum_apply,
    Pi.smul_apply]
  simp only [nsmul_eq_mul,Nat.cast_pow,Nat.cast_ofNat]
  refine Eq.trans ?_ (recompose _)
  refine Finset.sum_congr rfl fun j hj => ?_
  rw [Finset.mem_range] at hj
  rw [lane_digit _ _ _ (Nat.mod_lt _ (by decide))]
  have addr : 256*(3840+i/4*16+j)+4*k.val+i%4 = 983040+((i/4*16+j)*256+(cell i k).val) := by
    dsimp only [cell]; omega
  rw [addr,outer_digit st w r m _ (by omega),inner_plane st w r _ _ _ (by omega) hj (cell i k).isLt]
  rw [show i/4/5 = i/20 by omega,show i/4%5 = i%20/4 by omega]

private theorem target_low (res : Raw) (i : Fin 340) (hi : i.val < 300) (k : Fin 64) :
    Nega.cf B 64 (targetImage res 0 i) k = 0 := by
  have small : Cut.position 4 (i.val/4) (i.val%4) k.val < 19200 := by
    delta Cut.position
    omega
  delta targetImage readImage
  rw [LinearEquiv.apply_symm_apply]
  dsimp only
  rw [ite_eq_left small]

private theorem target_high (i : Fin 340) (lo : 300 ≤ i.val) (hi : i.val < 320) (k : Fin 64) :
    Nega.cf B 64 (targetImage (makeRes st w r) 0 i) k =
      Nega.cf B 256 (outerRing st w r (i.val%20/4)) (cell i.val k) := by
  let p := Cut.position 4 (i.val/4) (i.val%4) k.val
  have low : 19200 ≤ p := by dsimp only [p,Cut.position]; omega
  have high : p < 20480 := by dsimp only [p,Cut.position]; omega
  delta targetImage readImage
  rw [LinearEquiv.apply_symm_apply]
  dsimp only
  rw [ite_eq_right (not_lt.mpr low),dite_eq_left high]
  dsimp only [makeRes]
  have row_pos : (p-19200)/256 = i.val%20/4 := by dsimp only [p,Cut.position]; omega
  have col_pos : (⟨(p-19200)%256,by omega⟩ : Fin 256) = cell i.val k :=
    Fin.ext (by dsimp only [cell,p,Cut.position]; omega)
  rw [row_pos,col_pos]

private theorem residual : ResidualOK st (makeHead st w r) m (makeRes st w r) := by
  intro i hi
  apply (Nega.cf B 64).injective
  funext k
  change Nega.cf B 64 ((responseRow st i.val - gadgetRow i.val)
    (nativeVec (makeHead st w r) m middle)) k = _
  rw [LinearMap.sub_apply,map_sub,Pi.sub_apply]
  by_cases h : i.val < 300
  · rw [input_response st w r m _ h,gadget_response st w r m _ h,sub_self,target_low _ i h]
  · rw [outer_response st w r m _ (by omega) hi,target_high st w r i (by omega) hi]
    delta gadgetRow
    rw [ite_eq_right h,LinearMap.zero_apply,map_zero,Pi.zero_apply,sub_zero]

end
end Whiteout.RefRes
