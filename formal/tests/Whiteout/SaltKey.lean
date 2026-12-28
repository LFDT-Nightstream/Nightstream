import tests.Whiteout.SaltRow
import tests.Whiteout.SaltDigits
import tests.Whiteout.LawPad

/-! # Visible and stride-zero coordinates of the joint pad image -/

namespace Whiteout.SaltKey
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math
open Whiteout.Native hiding project
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for (m,n) in [(`SaltRow,`SaltRow),(`SaltDigits,`SaltDigits),(`LawSalt,`LawSalt),
      (`LawGeometry,`LawGeometry),(`LawPad,`LawPad),(`LinearMatrix,`LinearMatrix),
      (`Authentication,`Auth)] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ n)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LawSalt `Whiteout.LawSalt
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `hashAt (ns ++ `hash) :: .explicit `applyRows (ns ++ `product) :: s.openDecls }

private def column (i : Fin 7) (j : Fin 89) :=
  if i.val < 5 then i.val * 388 + 299 + j.val else 1940 + (i.val-5)*89 + j.val

private def saltKey (st : Stream) : Key 7 89 256 := fun i j => ring st (column i j)

private def messageRow (st : Stream) (m : Message) (r : ℕ) :=
  ∑ j : Fin 299, ring st (r * 388 + j.val) *
    (Nega.cf B 256).symm (fun k => (component m (256*j.val+k.val) : B))

private def offset (st : Stream) (m : Message) : Out 1280 :=
  fun i => Nega.cf B 256 (messageRow st m (i.val/256)) ⟨i.val%256,by omega⟩

private def image (st : Stream) (m : Message) (s : Coins) :=
  splitPad.symm (offset st m,0) + padHash (saltKey st) s

private def noise (st : Stream) (s : Coins) (i : Fin 7) :=
  ∑ j : Fin 89, ring st (column i j) * encode s j

private theorem tail_ring (h : Head) (m : Message) (s : Coins) (j : Fin 89) :
    ring (digit (nativeVec h m s)) (5420+j.val) = encode s j := by
  apply (Nega.cf B 256).injective
  funext k
  delta ring encode
  rw [LinearEquiv.apply_symm_apply,cf_negaOfIntCoeffs]
  exact atSalt h m s j k

private theorem flat_hash (st : Stream) (s : Coins) (i : Fin 1408) :
    padHash (saltKey st) s i =
      Nega.cf B 256 (noise st s ⟨(padPositions i).val/256,by
        have h := (padPositions i).isLt
        omega⟩) ⟨(padPositions i).val%256,by omega⟩ := by
  have loc (x : Fin (7*256)) : coordinates 7 256 x =
      (⟨x.val/256,by omega⟩,⟨x.val%256,by omega⟩) := Prod.ext (Fin.ext rfl) (Fin.ext rfl)
  have atI := loc (padPositions i)
  change (padPositions.trans (coordinates 7 256)) i = _ at atI
  delta padHash hashAt project noise saltKey applyRows
  dsimp only [AddMonoidHom.coe_mk,ZeroHom.coe_mk]
  rw [atI]

private theorem hash_at (st : Stream) (s : Coins) (i : Fin 1408) (r : Fin 7) (c : Fin 256)
    (loc : (padPositions i).val = r.val*256+c.val) :
    padHash (saltKey st) s i = Nega.cf B 256 (noise st s r) c := by
  rw [flat_hash]
  apply congrArg₂ (fun u t => Nega.cf B 256 (noise st s u) t)
  · exact Fin.ext (show (padPositions i).val/256 = r.val by omega)
  · exact Fin.ext (show (padPositions i).val%256 = c.val by omega)

private theorem first (a : Out 1408) (i : Fin 1280) :
    (splitPad a).1 i = a ⟨i.val,by omega⟩ := rfl

private def idx (k : Fin 2) (j : Fin 64) : Fin 1408 :=
  ⟨1280+k.val*64+j.val,by omega⟩

private theorem extra (a : Out 1408) (k : Fin 2) (j : Fin 64) :
    Fq2.coordEquiv (Nega.cf E 64 (splitPad a).2 j) k = a (idx k j) := by
  let r := finProdFinEquiv (k,j)
  let v : Fin 64 → Fin 2 → B :=
    fun t l => a (Fin.natAdd 1280 (finProdFinEquiv (l,t)))
  let u : Fin 64 → E := fun t => (Fq2.coordEquiv (q := Q) (r := 2)).symm (v t)
  have main : (splitPad a).2 = (Nega.cf E 64).symm u := by
    delta splitPad ringPart
    rfl
  rw [main,LinearEquiv.apply_symm_apply]
  dsimp only [u]
  rw [LinearEquiv.apply_symm_apply]
  change a (Fin.natAdd 1280 r) = _
  apply congrArg a
  apply Fin.ext
  simp only [Fin.val_natAdd,r,finProdFinEquiv_apply_val,idx]
  omega

private theorem hidden (st : Stream) (m : Message) (s : Coins) (k : Fin 2) (j : Fin 64) :
    Fq2.coordEquiv (Nega.cf E 64 (splitPad (image st m s)).2 j) k =
      Nega.cf B 256 (noise st s ⟨5+k.val,by omega⟩) ⟨4*j.val,by omega⟩ := by
  delta image
  rw [extra,Pi.add_apply,← extra (splitPad.symm (offset st m,0)) k j,Equiv.apply_symm_apply]
  simp only [map_zero,Pi.zero_apply,zero_add]
  apply hash_at
  change (if (idx k j).val < 1280 then _ else _) = (5+k.val)*256 + 4*j.val
  rw [ite_eq_right (show ¬(idx k j).val < 1280 by dsimp only [idx]; omega)]
  dsimp only [idx]
  omega

private theorem shown (st : Stream) (m : Message) (s : Coins) (i : Fin 1280) :
    (splitPad (image st m s)).1 i = Nega.cf B 256
      (messageRow st m (i.val/256) + noise st s ⟨i.val/256,by omega⟩)
      ⟨i.val%256,by omega⟩ := by
  delta image
  rw [first,Pi.add_apply,← first (splitPad.symm (offset st m,0)) i,Equiv.apply_symm_apply,map_add,Pi.add_apply]
  delta offset
  dsimp only
  have loc : (padPositions ⟨i.val,by omega⟩).val = i.val := ite_eq_left i.isLt
  rw [hash_at st s ⟨i.val,by omega⟩ ⟨i.val/256,by omega⟩ ⟨i.val%256,by omega⟩
    (by dsimp only; omega)]

end
end Whiteout.SaltKey
