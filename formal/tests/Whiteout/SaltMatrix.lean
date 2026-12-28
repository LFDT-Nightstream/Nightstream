import tests.Whiteout.SaltVisible

/-! # The pad update leaves all residual rows unchanged -/

namespace Whiteout.SaltMatrix
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),(`SaltVisible,`SaltVisible),
      (`LawSalt,`LawSalt),(`LawGeometry,`LawGeometry),(`LawPad,`LawPad),
      (`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),(`SetupZ,`SetupZ),
      (`PrivateInput,`PrivateInput)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SaltKey `Whiteout.SaltKey
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .explicit `image (ns ++ `image) :: s.openDecls }

variable (st : Stream) (h : Head) (m : Message) (s : Coins)

private theorem early (i : Fin 340) (hi : i.val < 320) :
    zMatrix st (nativeVec h m s) i = zMatrix st (nativeVec h m middle) i := by
  have lane_eq (j : ℕ) (hj : j < 21680) :
      lane j (nativeVec h m s) = lane j (nativeVec h m middle) := by
    delta lane
    rw [dite_eq_left (show j < slices by delta slices; omega)]
    exact same h m s middle _ hj
  change (responseRow st i.val - gadgetRow i.val) (nativeVec h m s) =
    (responseRow st i.val - gadgetRow i.val) (nativeVec h m middle)
  rw [LinearMap.sub_apply,LinearMap.sub_apply]
  refine congrArg₂ (· - ·) ?_ ?_
  · delta responseRow row
    rw [LinearMap.sum_apply,LinearMap.sum_apply]
    refine Finset.sum_congr rfl fun c hc => ?_
    rw [LinearMap.sum_apply,LinearMap.sum_apply]
    refine Finset.sum_congr rfl fun u hu => ?_
    rw [LinearMap.smul_apply,LinearMap.smul_apply,lane_eq]
    rw [Finset.mem_range] at hc hu
    delta width at hc
    delta offset
    split_ifs at hc ⊢ <;> omega
  · delta gadgetRow
    split
    · next lt =>
      rw [LinearMap.sum_apply,LinearMap.sum_apply]
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [LinearMap.smul_apply,LinearMap.smul_apply,lane_eq]
      rw [Finset.mem_range] at hj
      omega
    · rw [LinearMap.zero_apply,LinearMap.zero_apply]

private theorem target_early (res a b : Raw) (i : Fin 340) (hi : i.val < 320) :
    targetImage res a i = targetImage res b i := by
  apply (Nega.cf B 64).injective
  funext k
  have le : Cut.position 4 (i.val/4) (i.val%4) k.val < 20480 := by
    delta Cut.position
    omega
  delta targetImage readImage
  rw [LinearEquiv.apply_symm_apply,LinearEquiv.apply_symm_apply]
  dsimp only
  rw [dite_eq_left le,dite_eq_left le]

private def ResidualOK (res : Raw) :=
  ∀ i : Fin 340, i.val < 320 → zMatrix st (nativeVec h m middle) i = targetImage res 0 i

private theorem matrix (res pad : Raw)
    (before : ResidualOK st h m res) (eq : pad = (splitPad (image st m s)).1) :
    zMatrix st (nativeVec h m s) = targetImage res pad := by
  subst pad
  funext i
  by_cases hi : i.val < 320
  · rw [early st h m s i hi,before i hi,target_early res _ _ i hi]
  · apply (Nega.cf B 64).injective
    funext k
    rw [at_pad st h m s i (by omega) k,target_pad res _ i (by omega) k]

end
end Whiteout.SaltMatrix
