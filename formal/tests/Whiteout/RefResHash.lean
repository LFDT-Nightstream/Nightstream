import tests.Whiteout.RefRes

/-! # The outer residual image splits as the scheduled shift and an independent salt image -/

namespace Whiteout.RefResHash
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math
open Whiteout.Native hiding project
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`RefRes,`RefRes),(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),
      (`LawSalt,`LawSalt),(`LawGeometry,`LawGeometry),(`LinearMatrix,`LinearMatrix),
      (`Authentication,`Auth),(`PrivateInput,`PrivateInput)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LawSalt `Whiteout.LawSalt
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `hashAt (ns ++ `hash) :: .explicit `applyRows (ns ++ `product) :: s.openDecls }

variable (st : Stream) (w : CutDigits) (r : Randomness)

private def residualKey : Key 5 81 256 :=
  fun i j => ring st (i.val*1281 + 1200 + j.val)

private def payload (i : ℕ) : R 256 :=
  ∑ j : Fin 1200, ring st (i*1281+j.val) * ring (fun t => (innerHex st w t : B)) j.val

private def residualShift : Raw :=
  fun i => Nega.cf B 256 (payload st w (i.val/256)) ⟨i.val%256,by omega⟩

private def noise (i : Fin 5) : R 256 :=
  ∑ j : Fin 81, residualKey st i j * encode r j

private theorem payload_ring (j : Fin 1200) :
    ring (fun t => (outerInput st w r t : B)) j.val = ring (fun t => (innerHex st w t : B)) j.val := by
  delta ring
  apply congrArg (Nega.cf B 256).symm
  funext k
  dsimp only
  delta outerInput
  rw [ite_eq_left (by omega)]

private theorem noise_ring (j : Fin 81) :
    ring (fun t => (outerInput st w r t : B)) (1200+j.val) = encode r j := by
  apply (Nega.cf B 256).injective
  funext k
  delta ring encode
  rw [LinearEquiv.apply_symm_apply,cf_negaOfIntCoeffs]
  dsimp only
  delta outerInput
  rw [ite_eq_right (by omega),dite_eq_left (by omega)]
  have p : (⟨((1200+j.val)*256+k.val-307200)/256,by omega⟩ : Fin 81) = j :=
    Fin.ext (by dsimp; omega)
  have t : (⟨((1200+j.val)*256+k.val)%256,by omega⟩ : Fin 256) = k :=
    Fin.ext (by dsimp; omega)
  rw [p,t]
  rfl

private theorem outer_split (i : Fin 5) :
    outerRing st w r i.val = payload st w i.val + noise st r i := by
  delta outerRing
  rw [Fin.sum_univ_add (a := 1200) (b := 81)]
  refine congrArg₂ (· + ·) ?_ ?_
  · delta payload
    apply Finset.sum_congr rfl
    intro j _
    rw [Fin.val_castAdd,payload_ring st w r j]
  · delta noise residualKey
    apply Finset.sum_congr rfl
    intro j _
    rw [Fin.val_natAdd,noise_ring st w r j,Nat.add_assoc]

private theorem noise_at (i : Fin 1280) :
    residualHash (residualKey st) r i =
      Nega.cf B 256 (noise st r ⟨i.val/256,by omega⟩) ⟨i.val%256,by omega⟩ := by
  have loc (x : Fin (5*256)) : coordinates 5 256 x =
      (⟨x.val/256,by omega⟩,⟨x.val%256,by omega⟩) := Prod.ext (Fin.ext rfl) (Fin.ext rfl)
  delta residualHash hashAt project noise applyRows
  dsimp only [AddMonoidHom.coe_mk,ZeroHom.coe_mk]
  rw [loc i]

private theorem makeRes_eq :
    makeRes st w r = residualShift st w + residualHash (residualKey st) r := by
  funext i
  rw [Pi.add_apply,noise_at]
  delta makeRes residualShift
  have eq := outer_split st w r ⟨i.val/256,by omega⟩
  dsimp only at eq
  rw [eq,map_add,Pi.add_apply]

end
end Whiteout.RefResHash
