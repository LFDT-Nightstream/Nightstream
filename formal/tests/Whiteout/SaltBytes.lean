import tests.Whiteout.SaltDigits

/-! # Low nibble first with two centered pad digits per byte -/

namespace Whiteout.SaltBytes
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`SaltDigits,`LawSalt] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Bytes := Fin 11392 → Fin 256

private def unpack (b : Bytes) : Coins := fun j i =>
  let v := (b ⟨128*j.val + i.val/2,by omega⟩).val
  if i.val%2 = 0 then ⟨v%16,by omega⟩ else ⟨v/16,by omega⟩

private def pack (s : Coins) : Bytes := fun p =>
  let j : Fin 89 := ⟨p.val/128,by omega⟩
  let a := s j ⟨2*(p.val%128),by omega⟩
  let b := s j ⟨2*(p.val%128)+1,by omega⟩
  ⟨a.val + 16*b.val,by omega⟩

private theorem pack_unpack (b : Bytes) : pack (unpack b) = b := by
  funext p
  apply Fin.ext
  dsimp only [pack,unpack]
  rw [ite_eq_left (by omega),ite_eq_right (by omega)]
  dsimp only
  have lo : (⟨128*(p.val/128) + 2*(p.val%128)/2,by omega⟩ : Fin 11392) = p := Fin.ext (by dsimp; omega)
  have hi : (⟨128*(p.val/128) + (2*(p.val%128)+1)/2,by omega⟩ : Fin 11392) = p :=
    Fin.ext (by dsimp; omega)
  rw [lo,hi]
  exact Nat.mod_add_div _ _

private theorem unpack_pack (s : Coins) : unpack (pack s) = s := by
  funext j i
  apply Fin.ext
  dsimp only [pack,unpack]
  have col : (⟨(128*j.val+i.val/2)/128,by omega⟩ : Fin 89) = j := Fin.ext (by dsimp; omega)
  split <;> dsimp only <;> rw [col]
  · have lo : (⟨2*((128*j.val+i.val/2)%128),by omega⟩ : Fin 256) = i := Fin.ext (by dsimp; omega)
    rw [lo]
    omega
  · have hi : (⟨2*((128*j.val+i.val/2)%128)+1,by omega⟩ : Fin 256) = i := Fin.ext (by dsimp; omega)
    rw [hi]
    omega

private def bijection : Bytes ≃ Coins := ⟨unpack,pack,pack_unpack,unpack_pack⟩

private theorem uniform (f : Coins → ℝ) : (average fun b => f (unpack b)) = average f := by
  delta average
  exact congrArg₂ (fun a n => a / (n : ℝ)) (Equiv.sum_comp bijection f)
    (congrArg Nat.cast (Fintype.card_congr bijection))

end
end Whiteout.SaltBytes
