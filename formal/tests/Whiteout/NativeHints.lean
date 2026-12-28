import tests.Whiteout.NativeStage
import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Rounds
import ProtogaLattice.Spec.Compression.Akita.StageTwo.Relation

/-! # Decoding a masked cubic transcript commutes with affine lowering -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open AkitaStageTwoRounds

variable {n : ℕ}

def ClaimForm.plus (a b : ClaimForm) : ClaimForm := ⟨a.offset+b.offset, a.terms ++ b.terms⟩

def ClaimForm.mul (k : E) (a : ClaimForm) : ClaimForm :=
  ⟨k*a.offset, a.terms.map fun t => (t.1,k*t.2)⟩

def masked (m : E) (i : Fin 816) : ClaimForm := ⟨m,[(i,-1)]⟩

theorem ClaimForm.plus_decode (a b : ClaimForm) (s : Vec n) :
    (a.plus b).decode s = a.decode s + b.decode s := by
  simp only [plus,decode,List.map_append,List.sum_append]
  abel

theorem ClaimForm.mul_decode (k : E) (a : ClaimForm) (s : Vec n) :
    (a.mul k).decode s = k * a.decode s := by
  simp [mul,decode,mul_add,List.map_map,Function.comp_def,mul_assoc]
  induction a.terms with
  | nil => simp
  | cons x xs ih => rw [List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,ih,mul_add]

theorem masked_decode (m : E) (i : Fin 816) (s : Vec n) :
    (masked m i).decode s = m - value s (slotTerm i.val) := by
  simp [masked,ClaimForm.decode,sub_eq_add_neg]

structure Hint where
  wire : Fin 3 → E
  slots : Fin 3 → Fin 816
  r : E

def Hint.clear (s : Vec n) (m : Hint) : Step :=
  (fun j => m.wire j - value s (slotTerm (m.slots j).val),m.r)

def Hint.next (a : ClaimForm) (m : Hint) : ClaimForm :=
  let u j := masked (m.wire j) (m.slots j)
  (((a.mul m.r).plus ((u 0).mul (1-2*m.r))).plus
    ((u 1).mul (m.r^2-m.r))).plus ((u 2).mul (m.r^3-m.r))

theorem Hint.advance_decode (s : Vec n) (a : ClaimForm) (m : Hint) :
    (next a m).decode s = advance (a.decode s) (clear s m).1 m.r := by
  rw [AkitaStageTwoRounds.evaluate]
  simp only [clear,next,ClaimForm.plus_decode,ClaimForm.mul_decode,masked_decode]
  ring

theorem finish_decode (s : Vec n) (a : ClaimForm) (ms : List Hint) :
    (ms.foldl Hint.next a).decode s = finish (ms.map (Hint.clear s)) (a.decode s) := by
  induction ms generalizing a with
  | nil => rfl
  | cons m ms ih =>
    rw [List.foldl_cons,ih,Hint.advance_decode,List.map_cons]
    rfl

end
end Whiteout.Native
