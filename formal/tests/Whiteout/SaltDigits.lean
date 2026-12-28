import tests.Whiteout.StepMessage
import tests.Whiteout.LawGeometry

/-! # The create witness before and after filling the final 89 columns -/

namespace Whiteout.SaltDigits
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`StepGram,`StepMessage,`StepSpin,`StepChart,`LawSalt] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Coins := Salt 89 256 4
private abbrev Nibble := Fin 16

private def signed (x : Nibble) : ℤ := x.val - (8 : ℤ)

private structure Head where
  digitAt : ℕ → ℤ
  low : ∀ i, i < 976256 → |digitAt i| ≤ 4
  gap : ∀ i, 976256 ≤ i → i < 983040 → digitAt i = 0
  high : ∀ i, 983040 ≤ i → i < 1310976 → |digitAt i| ≤ 8

private structure Message where
  regular : Fin 25344 → Nibble
  operand : Fin 24 → Fin 32 → Nibble
  mask : Fin 63 → Fin 32 → Nibble

private def plane (i : ℕ) : Fin 32 := ⟨i%2048/256*4 + i%4, by omega⟩

private def component (m : Message) (i : ℕ) : ℤ :=
  if h : i < 25344 then signed (m.regular ⟨i,h⟩)
  else if ho : i < 74496 then
    if i%256 < 4 then signed (m.operand ⟨(i-25344)/2048,by omega⟩ (plane (i-25344))) else 0
  else if i%256 < 4 then 0
  else signed (m.mask ⟨i%256/4-1,by omega⟩ (plane (i-74496)))

private def middle : Coins := fun _ _ => ⟨8,by decide⟩

private def flat (a : Head) (m : Message) (s : Coins) (i : ℕ) : ℤ :=
  if i < 1310976 then a.digitAt i
  else if i < 1387520 then component m (i-1310976)
  else if h : i < 1410304 then
    signed (s ⟨(i-1387520)/256,by omega⟩ ⟨i%256,by omega⟩)
  else 0

private def nativeVec (a : Head) (m : Message) (s : Coins) : Vec slices :=
  responseVector (flat a m s)

private theorem size16 (d : Nibble) : |signed d| ≤ 8 := by
  rw [abs_le]
  delta signed
  omega

private theorem message_bound (m : Message) (i : ℕ) : |component m i| ≤ 8 := by
  delta component
  split_ifs <;> first | exact size16 _ | norm_num

private theorem head_bound (a : Head) (i : ℕ) (hi : i < 1310976) : |a.digitAt i| ≤ 8 := by
  by_cases low : i < 976256
  · exact (a.low i low).trans (by decide)
  by_cases gap : i < 983040
  · rw [a.gap i (by omega) gap]
    norm_num
  exact a.high i (by omega) hi

private theorem digit_bound (a : Head) (m : Message) (s : Coins) (i : ℕ) : |flat a m s i| ≤ 8 := by
  delta flat
  split_ifs
  · exact head_bound _ _ ‹_›
  · exact message_bound _ _
  · exact size16 _
  · norm_num

private theorem same (a : Head) (m : Message) (s t : Coins)
    (i : Fin slices) (h : i.val < 21680) : nativeVec a m s i = nativeVec a m t i := by
  have early (j : Fin 64) : physical i j < 1387520 := by
    delta physical Cut.position
    omega
  delta nativeVec responseVector
  apply congrArg (Nega.cf (ZMod Q) 64).symm
  funext j
  delta flat
  rw [ite_eq_left (early j),ite_eq_left (early j)]

private theorem atSalt (a : Head) (m : Message) (s : Coins) (j : Fin 89) (k : Fin 256) :
    digit (nativeVec a m s) ((5420+j.val)*256+k.val) = (centered (s j) k : ZMod Q) := by
  delta nativeVec
  rw [response_digit _ _ (by omega)]
  congr 1
  delta flat
  rw [ite_eq_right (by omega),ite_eq_right (by omega),dite_eq_left (by omega)]
  have col : ((5420+j.val)*256+k.val-1387520)/256 = j.val := by omega
  have pos : ((5420+j.val)*256+k.val)%256 = k.val := by omega
  delta signed centered
  congr 4 <;> apply Fin.ext <;> assumption

private theorem atMessage (a : Head) (m : Message) (s : Coins) (j : Fin 299) (k : Fin 256) :
    digit (nativeVec a m s) ((5121+j.val)*256+k.val) =
      (component m (256*j.val+k.val) : ZMod Q) := by
  delta nativeVec
  rw [response_digit _ _ (by omega)]
  delta flat
  rw [ite_eq_right (by omega),ite_eq_left (by omega),
    show (5121+j.val)*256+k.val-1310976 = 256*j.val+k.val by omega]

end
end Whiteout.SaltDigits
