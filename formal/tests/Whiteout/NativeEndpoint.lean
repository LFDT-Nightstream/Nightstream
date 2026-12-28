import tests.Whiteout.NativeCut
import tests.Whiteout.NativeRows

/-! # Evaluation of the live cut coordinates of the extracted vector -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ}

def cutBlocks (v : Input n) (i : ℕ) := block i v

def cutTerm (point : List E) : Term n where
  toFun v := Cut.lift 4 976256 (List.replicate (20 - point.length) 0 ++ point.reverse) (cutBlocks v)
  map_add' a b := by
    rw [← map_add]
    congr 1
    funext i
    exact map_add (block i) a b
  map_smul' a b := by
    rw [RingHom.id_apply,base_smul,← smul_eq_mul,← map_smul]
    congr 1
    funext i
    rw [cutBlocks,map_smul,base_smul]
    rfl

def cutTable (s : Vec n) (i : ℕ) : E :=
  if i < 976256 then algebraMap (ZMod Q) E (digit s i) else 0

theorem cut_value (point : List E) (s : Vec n) :
    value s (cutTerm point) = mle point (cutTable s) := by
  have h := Cut.projection_padded (s := 4) (by decide) 976256 (20 - point.length)
    point.reverse (cutBlocks (1,s))
  rw [List.reverse_reverse] at h
  refine h.trans ?_
  congr 1
  funext i
  unfold Cut.flatten cutTable
  split
  · exact digit_eq s i
  · rfl

end
end Whiteout.Native
