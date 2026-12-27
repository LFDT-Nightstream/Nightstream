import tests.Whiteout.NativeHints

/-! # Reverse transfer through a masked coefficient-packing sumcheck -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open AkitaStageTwoRelation AkitaStageTwoRounds

def rangeSlot (i : Fin 3) : Fin 816 := ![451,606,751] i
def evalSlot (i : Fin 3) : Fin 816 := ![521,670,812] i

def Stage.rangeForm (a : Stage) (i : Fin 3) := masked a.rangeMasked (rangeSlot i)
def Stage.wForm (a : Stage) (i : Fin 3) := masked a.evalMasked (evalSlot i)

variable {n : ℕ}

theorem Stage.decode_w (a : Stage) (i : Fin 3) (s : Vec n) :
    (a.wForm i).decode s = value s (a.w i) := by
  have mem : (evalSlot i).val ∈ operands := by fin_cases i <;> decide
  have idx : operands.idxOf (evalSlot i).val = 17 + 3*i.val := by fin_cases i <;> decide
  rw [wForm,masked_decode,slotTerm,ite_eq_left mem,idx,w,value_sub,constant_value]

theorem Stage.decode_range (a : Stage) (i : Fin 3) (s : Vec n) :
    (a.rangeForm i).decode s = value s (a.image i) := by
  have mem : (rangeSlot i).val ∈ operands := by fin_cases i <;> decide
  have idx : operands.idxOf (rangeSlot i).val = 15 + 3*i.val := by fin_cases i <;> decide
  rw [rangeForm,masked_decode,slotTerm,ite_eq_left mem,idx,image,value_sub,constant_value]

structure Fold where
  firstPoint : List E
  beta : E
  relation : E
  weight : E
  hints : List Hint

variable (f : Fold) (a : Stage) (i : Fin 3) (src : ClaimForm)

def Fold.point := f.hints.map Hint.r

def Fold.initialForm : ClaimForm :=
  (((a.rangeForm i).mul f.beta).plus ⟨f.relation,[]⟩).plus (src.mul f.weight)

def Fold.start (s : Vec n) :=
  input f.beta (value s (a.image i)) f.relation (f.weight * src.decode s)

def Fold.Lowered := a.evalClaim = f.hints.foldl Hint.next (f.initialForm a i src)

theorem Fold.decoded (lower : f.Lowered a i src) (s : Vec n) :
    a.evalClaim.decode s =
      finish (f.hints.map (Hint.clear s)) (f.start a i src s) := by
  rw [lower,finish_decode,initialForm,ClaimForm.plus_decode,ClaimForm.plus_decode,
    ClaimForm.mul_decode,ClaimForm.mul_decode,Stage.decode_range]
  simp [ClaimForm.decode,start,input]

structure Fold.Avoids (s : Vec n) (t : Tables E) : Prop where
  scalar : f.weight ≠ 0
  batch : f.beta ∉ batchRoots t f.firstPoint (value s (a.image i)) f.relation
    (f.weight * src.decode s)
  cubic : ¬Collision (rounds t f.firstPoint f.beta)
    (f.hints.map (Hint.clear s)) [] (f.start a i src s)

structure Fold.Weights (t : Tables E) : Prop where
  width : f.point.length = f.firstPoint.length
  binary : a.binary = f.beta * eqEval f.firstPoint f.point + mle f.point t.binary
  linear : a.linear = mle f.point t.linear

theorem Fold.reverse {s : Vec n} {t : Tables E} {expected : E}
    (lower : f.Lowered a i src) (ok : a.Holds i s) (weights : f.Weights a t)
    (safe : f.Avoids a i src s t)
    (packed : otherClaim t f.firstPoint.length = f.relation + f.weight * expected)
    (child : value s (a.w i) = mle f.point t.witness) : src.decode s = expected := by
  have leaf : a.evalClaim.decode s = truth t f.firstPoint f.beta f.point := by
    rw [final _ _ _ _ weights.width,ok.eval_ok,child,Stage.oracle,weights.binary,weights.linear,
      output,AkitaDigitRange.image]
    ring
  have eqn : f.start a i src s = truth t f.firstPoint f.beta [] := by
    by_contra wrong
    have len : ([] : List E).length + (f.hints.map (Hint.clear s)).length ≤ f.firstPoint.length := by
      simpa only [List.length_nil,Nat.zero_add,List.length_map,point] using weights.width.le
    have bad := (trajectory (model t f.firstPoint f.beta) _ [] _ len wrong).resolve_left safe.cubic
    apply bad
    rw [← f.decoded a i src lower,List.nil_append,List.map_map]
    exact leaf
  have range : value s (a.image i) = mle f.firstPoint (fun j => AkitaDigitRange.image (t.witness j)) :=
    by_contra fun h => safe.batch (batch_root t _ _ _ _ _ h eqn)
  rw [start,range,input,AkitaStageTwoRelation.initial,packed,← add_assoc] at eqn
  exact mul_left_cancel₀ safe.scalar (add_left_cancel eqn)

end
end Whiteout.Native
