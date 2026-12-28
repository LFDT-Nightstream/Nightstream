import tests.Whiteout.SaltKey

/-! # The last twenty native output lanes encode the public pad image -/

namespace Whiteout.SaltVisible
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),(`SaltKey,`SaltKey),
      (`LawSalt,`LawSalt),(`LawGeometry,`LawGeometry),(`LawPad,`LawPad),
      (`LinearMatrix,`LinearMatrix),(`Authentication,`Auth),(`SetupZ,`SetupZ),
      (`PrivateInput,`PrivateInput)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupZ `Whiteout.SetupZ
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `matrixBase (ns ++ `offset) :: s.openDecls }

variable (st : Stream) (h : Head) (m : Message) (s : Coins)

private theorem body_ring (j : Fin 299) :
    ring (digit (nativeVec h m s)) (5121+j.val) =
      (Nega.cf B 256).symm (fun k => (component m (256*j.val+k.val) : B)) := by
  delta ring
  exact congrArg (Nega.cf B 256).symm (funext (atMessage h m s j))

private theorem split_row (u : Fin 7) (hu : u.val < 5) :
    (∑ j : Fin 388, ring st (0+u.val*388+j.val) *
      ring (digit (nativeVec h m s)) (5121+j.val)) =
      messageRow st m u.val + noise st s u := by
  rw [Fin.sum_univ_add (a := 299) (b := 89)]
  refine congrArg₂ (· + ·) ?_ ?_
  · delta messageRow
    apply Finset.sum_congr rfl
    intro j _
    rw [Fin.val_castAdd,zero_add,body_ring]
  · delta noise
    apply Finset.sum_congr rfl
    intro j _
    have key : column u j = 0 + u.val*388 + (299+j.val) := by
      delta column
      rw [ite_eq_left hu]
      omega
    rw [Fin.val_natAdd,key,show 5121+(299+j.val) = 5420+j.val by omega,tail_ring]

private theorem word (i : Fin 1280) :
    Nega.cf B 64 (row st 388 0 5121 (i.val/256) (i.val%4) (nativeVec h m s))
        (coordinate i.val) = (splitPad (image st m s)).1 i := by
  let t : Fin 256 := ⟨i.val%256,by omega⟩
  let u : Fin 7 := ⟨i.val/256,by omega⟩
  have e := row_cf st 388 0 5121 u.val (nativeVec h m s) t
  have coord : coordinate t.val = coordinate i.val := by
    apply Fin.ext
    dsimp only [t,coordinate]
    omega
  rw [show t.val%4 = i.val%4 by dsimp only [t]; omega,coord,split_row st h m s u
    (by dsimp only [u]; omega)] at e
  dsimp only [t,u] at e
  rw [shown,e]

private def pos (i : Fin 340) (k : Fin 64) :=
  Cut.position 4 (i.val/4) (i.val%4) k.val

private theorem at_pad (i : Fin 340) (hi : 320 ≤ i.val) (k : Fin 64) :
    Nega.cf B 64 (zMatrix st (nativeVec h m s) i) k =
      (splitPad (image st m s)).1 ⟨pos i k - 20480,by delta pos Cut.position; omega⟩ := by
  let t : Fin 1280 := ⟨pos i k - 20480,by delta pos Cut.position; omega⟩
  have w := word st h m s t
  have coord : coordinate t.val = k := by
    apply Fin.ext
    dsimp only [coordinate,t,pos,Cut.position]
    omega
  have r : t.val/256 = i.val%20/4 := by dsimp only [t,pos,Cut.position]; omega
  have l : t.val%4 = i.val%4 := by dsimp only [t,pos,Cut.position]; omega
  rw [coord,r,l] at w
  change Nega.cf B 64 ((responseRow st i.val - gadgetRow i.val) (nativeVec h m s)) k = _
  delta gadgetRow
  rw [ite_eq_right (by omega),sub_zero,responseRow,show i.val/20 = 16 by omega]
  dsimp only [t] at w
  rw [show width 16 = 388 by rfl,show matrixBase 16 = 5121 by rfl,w]

private theorem target_pad (res pad : Raw) (i : Fin 340) (hi : 320 ≤ i.val) (k : Fin 64) :
    Nega.cf B 64 (targetImage res pad i) k =
      pad ⟨pos i k - 20480,by delta pos Cut.position; omega⟩ := by
  have live : 20480 ≤ Cut.position 4 (i.val/4) (i.val%4) k.val := by
    delta Cut.position
    omega
  delta targetImage readImage
  rw [LinearEquiv.apply_symm_apply]
  dsimp only
  rw [ite_eq_right (by omega),dite_eq_right (by omega)]
  rfl

end
end Whiteout.SaltVisible
