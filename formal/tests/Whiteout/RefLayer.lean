import tests.Whiteout.RefMessages

/-! # Unmasking the two generated sumchecks at one recursive level -/

namespace Whiteout.RefLayer
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`SaltDigits,`RefPad,`RefRounds,`BindingMasked,`RefMessages] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.RefPad `Whiteout.RefPad
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `padAt (ns ++ `slots) :: .explicit `cell (ns ++ `stage) :: s.openDecls }

open AkitaStageTwoRelation
variable {n : ℕ} (l : LayerWire n) (ring : ℕ) (t : Tables E) (m : Message)
    (a : Head) (i : Fin 3) (parent : Fin 816)

private def Small (d : ℕ → E) := ∀ j, AkitaDigitRange.Balanced (d j)

private theorem first (ok : Small t.witness) :
    (rangeOutput (ranges l ring t m i parent)).decode (nativeVec a m middle) =
      AkitaDigitRange.leaf (imageValue l t) := by
  let ms := ranges l ring t m i parent
  have q := range (terminal := AkitaDigitRounds.terminal (images t)) (poly := rPoly l ring t)
    (nativeVec a m middle) ms [] (by
      rw [range_taus]
      exact AkitaDigitRounds.models _ _) (range_fresh l ring t m a i parent)
  dsimp only [ms,List.nil_append] at q
  have zero : (fun j => AkitaDigitRange.leaf (images t j)) = fun _ => (0 : E) :=
    funext fun j => (AkitaDigitRange.leaf_image _).mpr (ok j)
  rw [AkitaDigitRounds.initial,zero,mle_const,range_point] at q
  delta rangeOutput
  rw [range_advance]
  simp only [ClaimForm.decode,List.map_nil,List.sum_nil,add_zero]
  exact q

private theorem second :
    let ms := evals l ring t m i parent
    AkitaStageTwoRounds.finish (ms.map (Hint.clear (nativeVec a m middle)))
      (LayerWire.batch l * imageValue l t + otherClaim t n) =
      output (LayerWire.batch l) (eqEval (x l) (y l)) (mle (y l) t.linear)
        (mle (y l) t.binary) (evalValue l t) := by
  have len : (x l).length = n := List.length_ofFn
  have same : (y l).length = (x l).length := List.length_ofFn.trans len.symm
  have q := cubic (model t (x l) (LayerWire.batch l)) (nativeVec a m middle)
    (evals l ring t m i parent) [] (by rw [List.length_nil,zero_add,← List.length_map (f := Hint.r),
      eval_point,same]) (eval_fresh l ring t m a i parent)
  rw [AkitaStageTwoRelation.initial,List.nil_append,eval_point,AkitaStageTwoRelation.final _ _ _ _ same,len] at q
  exact q

end
end Whiteout.RefLayer
