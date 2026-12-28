import tests.Whiteout.BindingPrefix

/-! # The response matrix and blinding functional over the challenge ring -/

namespace Whiteout.SetupZ
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
open Whiteout.FiatShamir (ChallengeRing)
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Scan `Whiteout.Scan
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [`B] :: s.openDecls }

open Finset
open ProtogaLattice.Compression.Algebra (mulX sum_range_mul)

private abbrev Row := Vec slices →ₗ[ChallengeRing] ChallengeRing

private def lane (i : ℕ) : Row :=
  if h : i < slices then LinearMap.proj ⟨i,h⟩ else 0

private theorem lane_digit (z : Vec slices) (c r : ℕ) (hr : r < 4) (t : Fin 64) :
    Nega.cf B 64 (lane (4*c+r) z) t = digit z (256*c+4*t.val+r) := by
  have ix : sliceIndex (256*c+4*t.val+r) = 4*c+r := by unfold sliceIndex; omega
  have pos : coordinate (256*c+4*t.val+r) = t := by
    apply Fin.ext
    unfold coordinate
    dsimp
    omega
  simp only [digit,ix,pos,lane]
  split <;> simp

private theorem encoded_digit (z : Vec slices) (j : ℕ) :
    encodeZ z j = algebraMap B E (digit z j) := by
  dsimp only [encodeZ,asColumn]
  by_cases hj : j < 1410304
  · rw [ite_eq_left hj]
  have : ¬sliceIndex j < slices := by unfold sliceIndex slices; omega
  rw [ite_eq_right hj,digit,dite_eq_right this]

private def subkey (a : Stream) (r s : ℕ) : ChallengeRing :=
  (Nega.cf B 64).symm fun k => mulX 256 s a (4*k.val+r)

private theorem cells_eq (x : ChallengeRing) (i : ℕ) (hi : i < 64) :
    Compress.cells (lv := 6) x i = Nega.cf B 64 x ⟨i,hi⟩ := by
  rw [Compress.cells,dite_eq_left (show i < 2^6 from hi)]
  rfl

private theorem carry (a : Stream) (r s i j : ℕ) (hs : s < 4) (hr : r < 4) (hi : i < 64)
    (hj : j < 64) :
    mulX 64 j (Compress.cells (lv := 6) (subkey a r s)) i =
      mulX 256 (4*j+s) a (4*i+r) := by
  unfold mulX
  by_cases h : j ≤ i
  · rw [ite_eq_left h,cells_eq _ _ (by omega)]
    simp only [subkey,LinearEquiv.apply_symm_apply,mulX]
    split_ifs <;> try omega
    all_goals first | exact congrArg a (by omega) | exact congrArg Neg.neg (congrArg a (by omega))
  · rw [ite_eq_right h,cells_eq _ _ (by omega)]
    simp only [subkey,LinearEquiv.apply_symm_apply,mulX]
    split_ifs <;> try omega
    exact congrArg Neg.neg (congrArg a (by omega))

private theorem subkey_mul (a : Stream) (z : Vec slices) (c r s : ℕ) (hr : r < 4) (hs : s < 4)
    (i : Fin 64) :
    Nega.cf B 64 (subkey a r s * lane (4*c+s) z) i =
      ∑ j ∈ range 64, digit z (256*c+4*j+s) * mulX 256 (4*j+s) a (4*i.val+r) := by
  have h := Compress.cells_mul (lv := 6) (subkey a r s) (lane (4*c+s) z) (l := i.val) i.isLt
  rw [cells_eq _ _ i.isLt] at h
  refine h.trans ?_
  change (∑ j ∈ range 64, Compress.cells (lv := 6) (lane (4*c+s) z) j *
    mulX 64 j (Compress.cells (lv := 6) (subkey a r s)) i.val) = _
  refine sum_congr rfl fun j hj => ?_
  have hj' : j < 64 := mem_range.mp hj
  rw [carry _ _ _ _ _ hs hr i.isLt hj',cells_eq _ _ hj']
  exact congrArg (· * _) (lane_digit z c s hs ⟨j,hj'⟩)

private def coeffs (stream : Stream) (ring : ℕ) : Stream := fun k => stream (ring*256+k)

private def row (stream : Stream) (cols start base u r : ℕ) : Row :=
  ∑ c ∈ range cols, ∑ s ∈ range 4,
    subkey (coeffs stream (start+u*cols+c)) r s • lane (4*(base+c)+s)

private def rowSum (stream : Stream) (cols start base i : ℕ) (z : Vec slices) :=
  ∑ j ∈ range (cols*256), encodeZ z (256*base+j) * entry 8 cols start stream i j

private theorem entry_eq (stream : Stream) (cols start c i j : ℕ) (hj : j < 256) :
    entry 8 cols start stream i (256*c+j) =
      algebraMap B E (mulX 256 j (coeffs stream (start+i/256*cols+c)) (i%256)) := by
  rw [entry,show (2:ℕ)^8 = 256 from rfl,Nat.mul_add_mod,Nat.mod_eq_of_lt hj,
    Nat.mul_add_div (by decide),Nat.div_eq_of_lt hj,Nat.add_zero]
  delta coefficients
  simp only [mulX,coeffs]
  split <;> simp

private theorem row_eq (stream : Stream) (cols start base i : ℕ) (z : Vec slices) :
    algebraMap B E (Nega.cf B 64 (row stream cols start base (i/256) (i%4) z) (coordinate i)) =
      rowSum stream cols start base i z := by
  simp only [row,LinearMap.sum_apply,LinearMap.smul_apply,smul_eq_mul,map_sum,Finset.sum_apply]
  rw [rowSum,Nat.mul_comm cols,sum_range_mul]
  refine sum_congr rfl fun c _ => ?_
  rw [show (256:ℕ) = 4*64 from rfl,sum_range_mul 4 _ 64,sum_comm]
  refine sum_congr rfl fun s hs => ?_
  have hs' : s < 4 := mem_range.mp hs
  rw [subkey_mul _ _ _ _ _ (Nat.mod_lt _ (by decide)) hs',map_sum]
  refine sum_congr rfl fun j hj => ?_
  have hj' := mem_range.mp hj
  change _ = encodeZ z (256*base + (256*c+(4*j+s))) * entry 8 cols start stream i (256*c+(4*j+s))
  rw [entry_eq _ _ _ _ _ _ (by omega),encoded_digit,map_mul,
    show 256*base + (256*c+(4*j+s)) = 256*(base+c)+4*j+s by omega,
    show 4*(coordinate i).val+i%4 = i%256 by unfold coordinate; dsimp; omega]

-- akita-zk-common/src/completion/matrix.rs, visit_aligned.
private def width (b : ℕ) :=
  if b < 15 then 256 else if b = 15 then 1281 else 388

private def offset (b : ℕ) :=
  if b < 15 then b*256 else if b = 15 then 3840 else 5121

private def responseRow (stream : Stream) (i : ℕ) : Row :=
  row stream (width (i/20)) 0 (offset (i/20)) (i%20/4) (i%4)

-- akita-zk-common/src/sigma/residual.rs, eval_g_outer_transpose_into.
private def gadgetRow (i : ℕ) : Row :=
  if i < 300 then ∑ h ∈ range 16,
    ((16:ℕ)^h) • lane (4*(3840+i/4*16+h)+i%4)
  else 0

private def zMatrix (stream : Stream) : Vec slices →ₗ[ChallengeRing] Image :=
  LinearMap.pi fun i => responseRow stream i.val - gadgetRow i.val

private theorem gadget_eq (z : Vec slices) (i : ℕ) :
    algebraMap B E (Nega.cf B 64 (gadgetRow (sliceIndex i) z) (coordinate i)) = outer z i := by
  unfold gadgetRow outer
  by_cases h : i < 19200
  · rw [ite_eq_left h,ite_eq_left (show sliceIndex i < 300 by unfold sliceIndex; omega)]
    simp only [LinearMap.sum_apply,LinearMap.smul_apply,map_sum,map_nsmul,Finset.sum_apply,
      Pi.smul_apply]
    simp only [nsmul_eq_mul,Nat.cast_pow,Nat.cast_ofNat]
    refine sum_congr rfl fun j _ => ?_
    rw [lane_digit _ _ _ (Nat.mod_lt _ (by decide))]
    have addr : 256*(3840+sliceIndex i/4*16+j)+4*(coordinate i).val+sliceIndex i%4 =
        983040+(i/256*16+j)*256+i%256 := by
      unfold sliceIndex coordinate
      dsimp
      omega
    rw [addr]
  · rw [ite_eq_right h,ite_eq_right (show ¬sliceIndex i < 300 by unfold sliceIndex; omega)]
    simp

private def responseValue (stream : Stream) (z : Vec slices) (i : ℕ) :=
  if i < 21760 then rowSum stream (width (i/1280)) 0 (offset (i/1280)) (i%1280) z else 0

private theorem matrix_eq (stream : Stream) (z : Vec slices) (i : ℕ) (hi : i < 21760) :
    algebraMap B E (digit (zMatrix stream z) i) + outer z i = responseValue stream z i := by
  rw [digit,dite_eq_left (show sliceIndex i < 340 by unfold sliceIndex; omega)]
  simp only [zMatrix,LinearMap.pi_apply,LinearMap.sub_apply,map_sub,Pi.sub_apply,
    gadget_eq,sub_add_cancel,responseValue,ite_eq_left hi]
  rw [← row_eq,responseRow,show sliceIndex i / 20 = i/1280 by unfold sliceIndex; omega,
    show sliceIndex i % 20 / 4 = i%1280/256 by unfold sliceIndex; omega,
    show sliceIndex i % 4 = i%1280%4 by unfold sliceIndex; omega,
    show coordinate (i%1280) = coordinate i by apply Fin.ext; unfold coordinate; dsimp; omega]

private theorem rectangle_eq (stream : Stream) (z : Vec slices) (rows cols start base t : ℕ)
    (emit : ℕ → ℕ × E) :
    applyRect stream (Rect.mk 8 0 rows cols start base (fun _ => emit)) (encodeZ z) t =
      ∑ i ∈ range (rows*256), rowSum stream cols start base i z * delta (emit i) t := by
  simp only [applyRect,address,pow_zero,sum_range_one,one_mul,Nat.mul_zero,Nat.zero_add,
    show (2:ℕ)^8 = 256 from rfl,Nat.mul_add,Nat.add_assoc,Nat.div_add_mod,rowSum,sum_mul]

private theorem straight_eq (stream : Stream) (z : Vec slices) (cols base b t : ℕ) :
    applyRect stream (straight 8 5 cols base (b*1280)) (encodeZ z) t =
      if t/1280 = b then rowSum stream cols 0 base (t%1280) z else 0 := by
  rw [straight,rectangle_eq]
  by_cases h : t/1280 = b
  · rw [ite_eq_left h,sum_eq_single (t%1280)]
    · simp only [delta,ite_eq_left (show t = b*1280+t%1280 by omega),mul_one]
    · intro i hi ne
      have : i < 1280 := mem_range.mp hi
      simp only [delta,ite_eq_right (show t ≠ b*1280+i by omega),mul_zero]
    · intro ne
      exact absurd (mem_range.mpr (show t%1280 < 5*256 by omega)) ne
  · rw [ite_eq_right h]
    refine sum_eq_zero fun i hi => ?_
    have : i < 1280 := mem_range.mp hi
    simp only [delta,ite_eq_right (show t ≠ b*1280+i by omega),mul_zero]

private theorem rect_response (a : E) (b : Fin 17) :
    zRect a (Fin.castAdd 2 b) = straight 8 5 (width b.val) (offset b.val) (b.val*1280) := by
  delta zRect
  simp only [Fin.val_castAdd,width,offset]
  split_ifs <;> first | omega | rfl | (congr 1; omega)

private theorem responses_eq (stream : Stream) (a : E) (z : Vec slices) (t : ℕ) :
    ∑ b : Fin 17, applyRect stream (zRect a (Fin.castAdd 2 b)) (encodeZ z) t =
      responseValue stream z t := by
  simp only [rect_response,straight_eq,responseValue]
  by_cases h : t < 21760
  · rw [ite_eq_left h,sum_eq_single (⟨t/1280,by omega⟩ : Fin 17)]
    · exact ite_eq_left rfl
    · intro b _ ne
      exact ite_eq_right (fun e => ne (Fin.ext e.symm))
    · intro ne
      exact absurd (mem_univ _) ne
  · rw [ite_eq_right h]
    exact sum_eq_zero fun b _ => ite_eq_right (show t/1280 ≠ b.val by omega)

private def toBasis (k : Fin 2) : ChallengeRing →ₗ[ChallengeRing] ExtRing where
  toFun x := scalar (basis k) * baseMap x
  map_add' x y := by rw [map_add,mul_add]
  map_smul' a x := by rw [RingHom.id_apply,base_smul,smul_eq_mul,map_mul,mul_left_comm]

-- akita-zk-common/src/completion/matrix.rs, visit_blinding_rows.
private def blindRow (stream : Stream) (k : Fin 2) :=
  (toBasis k).comp (row stream 89 (1940+k.val*89) 5420 0 0)

private def zBlind (stream : Stream) : Vec slices →ₗ[ChallengeRing] ExtRing :=
  ∑ k : Fin 2, blindRow stream k

private theorem blind_eval (stream : Stream) (z : Vec slices) (a : E) (k : Fin 2) :
    -ev a (blindRow stream k z) =
      ∑ i ∈ range 64, rowSum stream 89 (1940+k.val*89) 5420 (4*i) z * -(a^i*basis k) := by
  rw [← Fin.sum_univ_eq_sum_range,blindRow,LinearMap.comp_apply]
  change -ev a (scalar (basis k) * baseMap _) = _
  rw [ev_smul,ev_coeffs,mul_sum,← sum_neg_distrib]
  refine sum_congr rfl fun i _ => ?_
  have coord : coordinate (4*i.val) = i := by
    apply Fin.ext
    unfold coordinate
    dsimp
    omega
  rw [cf_baseMap,← row_eq,show 4*i.val / 256 = 0 by omega,
    show 4*i.val % 4 = 0 by omega,coord]
  ring

private theorem rect_blind (a : E) (k : Fin 2) :
    zRect a (Fin.natAdd 17 k) =
      Rect.mk 8 0 1 89 (1940+k.val*89) 5420 (fun _ i =>
        (23073,if i%4 = 0 then -(a^(i/4)*basis k) else 0)) := by
  delta zRect
  simp only [Fin.val_natAdd,ite_eq_right (show ¬17+k.val < 15 by omega),
    ite_eq_right (show 17+k.val ≠ 15 by omega),ite_eq_right (show 17+k.val ≠ 16 by omega),
    Nat.add_sub_cancel_left,Fin.eta]

private theorem blind_eq (stream : Stream) (z : Vec slices) (a : E) (k : Fin 2) (t : ℕ) :
    applyRect stream (zRect a (Fin.natAdd 17 k)) (encodeZ z) t =
      if t = 23073 then -ev a (blindRow stream k z) else 0 := by
  rw [rect_blind,rectangle_eq]
  by_cases h : t = 23073
  · simp only [delta,ite_eq_left h,blind_eval,show (1:ℕ)*256 = 4*64 from rfl]
    rw [sum_range_mul 4 _ 64]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_eq_single 0]
    · simp
    · intro j hj ne
      have hj' := mem_range.mp hj
      rw [Nat.mul_add_mod,Nat.mod_eq_of_lt hj',ite_eq_right ne,mul_zero]
    · simp
  · simp only [delta,ite_eq_right h,mul_zero,sum_const_zero]

private theorem blinds_eq (stream : Stream) (a : E) (z : Vec slices) (t : ℕ) :
    ∑ k : Fin 2, applyRect stream (zRect a (Fin.natAdd 17 k)) (encodeZ z) t =
      if t = 23073 then -ev a (zBlind stream z) else 0 := by
  simp only [blind_eq,zBlind,Fin.sum_univ_two,LinearMap.add_apply,ev_add]
  by_cases h : t = 23073
  · simp only [ite_eq_left h,neg_add]
  · simp only [ite_eq_right h,add_zero]

private theorem z_eq (stream : Stream) (x : Instance)
    (matrix : Setup.matrix (Instance.setup x) = zMatrix stream)
    (blind : Setup.blind (Instance.setup x) = zBlind stream) (z : Vec slices) :
    keysZ x z = emitRows stream (zRect (Instance.a x)) (encodeZ z) := by
  funext t
  delta keysZ
  rw [emitRows,Fin.sum_univ_add (a := 17) (b := 2),responses_eq,blinds_eq,matrix,blind]
  by_cases h : t < 21760
  · rw [ite_eq_left h,matrix_eq _ _ _ h,ite_eq_right (show t ≠ 23073 by omega),add_zero]
  · rw [ite_eq_right h,responseValue,ite_eq_right h,zero_add]

end
end Whiteout.SetupZ
