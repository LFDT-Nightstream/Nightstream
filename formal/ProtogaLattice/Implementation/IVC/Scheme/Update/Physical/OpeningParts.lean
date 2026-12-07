import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.Prefix

/-!
# Splitting the canonical opening and copying the inherited witness bits
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalOpeningParts

open Protocols.IVC PhysicalBitProgram PhysicalBitFilter PhysicalTapeUpdate
open FoldProjectionMachine (frame)

def dropStep {n : ℕ} (k : Fin (n+1)) (b : Bool) : Fin (n+1) × Option Bool :=
  (⟨k.val-1,by omega⟩,if k.val=0 then some b else none)

theorem drop_output {n : ℕ} (k : Fin (n+1)) (xs : List Bool) : output dropStep k xs = xs.drop k.val := by
  induction xs generalizing k with
  | nil => simp [output]
  | cons b bs ih =>
    rw [output,ih]
    cases h : k.val with
    | zero => simp [dropStep,h]
    | succ j => simp [dropStep,h]

noncomputable def dropCost (n : ℕ) := controlSize (machine (Fin.last n) dropStep).tm

theorem drop_machine (n : ℕ) : Nonempty (AffineMachine (dropCost n) 2 2 raw raw (List.drop n)) :=
  affine (Fin.last n) dropStep raw raw (List.drop n) (fun xs => drop_output (Fin.last n) xs)

noncomputable def drop (n : ℕ) (e : Expr) := Expr.charged (dropCost n) 2 2 (List.drop n) (drop_machine n) e

noncomputable def take (n : ℕ) (e : Expr) := Expr.charged (PhysicalUpdatePrefix.takeControl n) 2 2
  (List.take n) (PhysicalUpdatePrefix.takeMachine n) e

def appendStep : Split.Phase → Bool → Split.Phase × Option Bool
  | .marker,b => (if b then .payload else .suffix,none)
  | .payload,b => (.marker,some b)
  | .suffix,b => (.suffix,some b)

theorem append_suffix (xs : List Bool) : output appendStep .suffix xs = xs := by
  induction xs with
  | nil => rfl
  | cons b xs ih => simp [output,appendStep,ih]

theorem append_frame (left right : List Bool) : output appendStep .marker (frame left right) = left++right := by
  induction left with
  | nil => simpa [frame,output,appendStep] using append_suffix right
  | cons b xs ih => simp [output,appendStep,frame,ih]

noncomputable def append (l r : Expr) : Expr :=
  .charged (controlSize (machine .marker appendStep).tm) 2 2 (output appendStep .marker)
    (affine .marker appendStep raw raw _ (fun _ => rfl)) (.frame l r)

theorem append_eval (l r : Expr) (xs : List Bool) : (append l r).eval xs = l.eval xs ++ r.eval xs := by
  simp only [append,Expr.eval.eq_12,Expr.eval.eq_4,append_frame]

def vectorBits := 2^19*512*8

def vecBytes (w : WitnessVector (2^19)) := seedBits (RqC.encodeVec w)

theorem vec_length (w : WitnessVector (2^19)) : (vecBytes w).length = vectorBits := by
  rw [vecBytes,seedBits_length,RqC.length_encodeVec]
  rfl

theorem successful (W w : WitnessVector (2^19)) :
    openingEncoding.encode (.inl (W,w)) = seedBits [0] ++ (vecBytes W ++ vecBytes w) := by
  change seedBits (0::RqC.encodeVec W++RqC.encodeVec w) = _
  simp only [vecBytes,seedBits,List.flatMap_cons,List.flatMap_nil,List.append_nil,List.flatMap_append,List.append_assoc]

theorem broken (b : WitnessVector (2^19)) :
    openingEncoding.encode (.inr b) = seedBits [1] ++ vecBytes b := by
  change seedBits (1::RqC.encodeVec b) = _
  simp only [vecBytes,seedBits,List.flatMap_cons,List.flatMap_nil,List.append_nil]

noncomputable def inherited (opening : Expr) := take vectorBits (drop 8 opening)
noncomputable def fresh (opening : Expr) := drop (8+vectorBits) opening
noncomputable def breakBody (opening : Expr) := drop 8 opening

theorem split_success (e : Expr) (xs : List Bool) (W w : WitnessVector (2^19))
    (ok : e.eval xs = openingEncoding.encode (.inl (W,w))) :
    (inherited e).eval xs = vecBytes W ∧ (fresh e).eval xs = vecBytes w ∧
      (e.eval xs).headD false = false := by
  simp only [inherited,fresh,take,drop,Expr.eval.eq_12,ok,successful]
  have hdr : (seedBits [0]).length = 8 := by rw [seedBits_length]; rfl
  have getFresh : (seedBits [0] ++ (vecBytes W ++ vecBytes w)).drop (8+vectorBits) = vecBytes w := by
    rw [← List.append_assoc,← vec_length W,← hdr,← List.length_append,List.drop_left]
  refine ⟨?_,getFresh,rfl⟩
  rw [← hdr,List.drop_left,← vec_length W,List.take_left]

theorem split_break (e : Expr) (xs : List Bool) (b : WitnessVector (2^19))
    (ok : e.eval xs = openingEncoding.encode (.inr b)) :
    (breakBody e).eval xs = vecBytes b ∧ (e.eval xs).headD false = true := by
  simp only [breakBody,drop,Expr.eval.eq_12,ok,broken]
  have hdr : (seedBits [1]).length = 8 := by rw [seedBits_length]; rfl
  exact ⟨by rw [← hdr,List.drop_left],rfl⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.PhysicalOpeningParts
