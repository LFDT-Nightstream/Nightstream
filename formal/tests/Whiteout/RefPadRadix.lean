import tests.Whiteout.RefPad
import tests.Whiteout.RefResHex

/-! # Balanced decomposition of the two pad field coordinates -/

namespace Whiteout.RefPadRadix
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefResHex] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .explicit `decodePad (ns ++ `decode) :: s.openDecls }

private def encode (x : E) (i : Fin 32) : Nibble :=
  let z := Fq2.coordEquiv x ⟨i.val/16,by omega⟩
  ⟨biased z / 16^(i.val%16) % 16, Nat.mod_lt _ (by decide)⟩

private theorem decode_encode (x : E) : decodePad (encode x) = x := by
  apply Fq2.coordEquiv.injective
  funext k
  delta decodePad
  rw [decode_coordinate,← Finset.sum_filter]
  refine Eq.trans ?_ (recompose (Fq2.coordEquiv x k))
  apply Finset.sum_bij (fun i _ => i.val%16)
  · intro i _
    exact Finset.mem_range.mpr (by omega)
  · intro i hi j hj eq
    simp only [Finset.mem_filter] at hi hj
    exact Fin.ext (by omega)
  · intro j hj
    rw [Finset.mem_range] at hj
    refine ⟨⟨k.val*16+j,by omega⟩,Finset.mem_filter.mpr ⟨Finset.mem_univ _,?_⟩,?_⟩
    · dsimp only
      omega
    · dsimp only
      omega
  · intro i hi
    have h : (⟨i.val/16,by omega⟩ : Fin 2) = k := Fin.ext (Finset.mem_filter.mp hi).2.symm
    dsimp only [signed,encode]
    rw [h,mul_comm]
    rfl

end
end Whiteout.RefPadRadix
