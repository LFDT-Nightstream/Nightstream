import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.SpanPrefix

/-!
# Reading a DR-033 digit directly from a serialized recursive opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshCoefficientRead

open Protocols.IVC Circuit Turing PhysicalOpeningParts PhysicalBitFilter PhysicalBitProgram PhysicalTapeUpdate

def byteOffset (r : Fin (2^19)) (j : Fin 64) := 512*r.val + 8*j.val

theorem coefficient (w : WitnessVector (2^19)) (r : Fin (2^19)) (j : Fin 64) :
    ((RqC.encodeVec w).drop (byteOffset r j)).take 8 = wordBytes 8 ((w r).coeff j).val := by
  apply List.ext_getElem?
  intro t
  rw [List.getElem?_take]
  split
  next ht =>
    rw [List.getElem?_drop,byteOffset, Nat.add_assoc, Nat.mul_comm 512]
    have fit : 8*j.val+t < 512 := by have := j.isLt; omega
    exact (getElem?_encodeFn RqC.encode 512 RqC.length_encode _ w r fit).trans
      ((RqC.getElem?_encode (w r) j ⟨t,ht⟩).trans (getElem?_wordBytes _ ht).symm)
  next ht => rw [List.getElem?_eq_none (by rw [length_wordBytes]; omega)]

theorem bitWindow (xs : List UInt8) (start count : ℕ) :
    ((seedBits xs).drop (8*start)).take (8*count) = seedBits ((xs.drop start).take count) := by
  have split (ys : List UInt8) (n : ℕ) :
      seedBits ys = seedBits (ys.take n) ++ seedBits (ys.drop n) := by
    unfold seedBits
    rw [← List.flatMap_append, List.take_append_drop]
  by_cases enough : start ≤ xs.length
  · conv_lhs => rw [split xs start]
    have len : (seedBits (xs.take start)).length = 8*start := by
      simp [seedBits_length,List.length_take,Nat.min_eq_left enough,Nat.mul_comm]
    rw [← len,List.drop_left]
    conv_lhs => rw [split (xs.drop start) count]
    by_cases room : count ≤ (xs.drop start).length
    · have len' : (seedBits ((xs.drop start).take count)).length = 8*count := by
        rw [seedBits_length,List.length_take,Nat.min_eq_left room,Nat.mul_comm]
      rw [← len',List.take_left]
    · simp only [List.take_of_length_le (by omega : (xs.drop start).length ≤ count),
        List.drop_of_length_le (by omega : (xs.drop start).length ≤ count),show seedBits [] = [] by rfl,List.append_nil,
        List.take_of_length_le (show (seedBits (xs.drop start)).length ≤ 8*count by rw [seedBits_length]; omega)]
  · rw [List.drop_of_length_le (show (seedBits xs).length ≤ 8*start by rw [seedBits_length]; omega),
      List.drop_of_length_le (by omega : xs.length ≤ start)]
    simp [seedBits]

def skipBits (r : Fin (2^19)) (j : Fin 64) := 8 + vectorBits + 8*byteOffset r j

def field (r : Fin (2^19)) (j : Fin 64) : Opening (2^19) → List Bool
  | .inl (_,w) => seedBits (wordBytes 8 ((w r).coeff j).val)
  | .inr _ => []

theorem window (r : Fin (2^19)) (j : Fin 64) (o : Opening (2^19)) :
    ((openingEncoding.encode o).drop (skipBits r j)).take 64 = field r j o := by
  cases o with
  | inl p =>
    obtain ⟨W,w⟩ := p
    rw [successful,← List.append_assoc,skipBits]
    have len : (seedBits [0] ++ vecBytes W).length = 8+vectorBits := by
      rw [List.length_append,seedBits_length,vec_length]; rfl
    rw [← len,List.drop_length_add_append,vecBytes,bitWindow _ _ 8,coefficient]
    rfl
  | inr b =>
    rw [broken,List.drop_of_length_le (by rw [List.length_append,seedBits_length,vec_length]; unfold skipBits; simp)]
    rfl

def step (width : ℕ) {n : ℕ} (k : Fin (n+1)) (b : Bool) : Fin (n+1) × Option Bool :=
  (⟨k.val-1,by omega⟩,if 0 < k.val ∧ k.val ≤ width then some b else none)

theorem scan (width : ℕ) {n : ℕ} (k : Fin (n+1)) (xs : List Bool) :
    output (step width) k xs = (xs.drop (k.val-width)).take (min k.val width) := by
  induction xs generalizing k with
  | nil => simp [output]
  | cons b bs ih =>
    rw [output,ih]
    cases h : k.val with
    | zero => simp [step,h]
    | succ j =>
      by_cases inside : j < width
      · have le : j+1 ≤ width := by omega
        simp [step,h,le,Nat.min_eq_left (Nat.le_of_lt inside),
          Nat.sub_eq_zero_of_le le,Nat.sub_eq_zero_of_le (Nat.le_of_lt inside)]
      · have off : j+1-width = (j-width)+1 := by omega
        simp [step,h,show ¬j+1 ≤ width by omega,off,Nat.min_eq_right (show width ≤ j by omega),
          Nat.min_eq_right (show width ≤ j+1 by omega)]

theorem scan_machine {α : Type} (input : Encoding α) (f : α → List Bool) (skip width : ℕ)
    (correct : ∀ x, ((input.encode x).drop skip).take width = f x) :
    Nonempty (AffineMachine (3*(skip+width+1)+26) 1 (width+2) input raw f) := by
  let n := skip+width
  have cost : controlSize (PhysicalBitFilter.machine (Fin.last n) (step width)).tm = 3*(n+1)+26 := by
    calc _ = PhysicalUpdatePrefix.takeControl n := by
           unfold controlSize PhysicalUpdatePrefix.takeControl
           congr 1
         _ = _ := PhysicalUpdatePrefix.take_cost n
  refine ⟨⟨PhysicalBitFilter.machine (Fin.last n) (step width),?_,cost.le,?_⟩⟩
  · intro k; cases k <;> dsimp [Γ] <;> infer_instance
  · intro o
    have result : output (step width) (Fin.last n) (input.encode o) = f o := by
      rw [scan]
      simpa only [n,Fin.val_last,Nat.add_sub_cancel,Nat.min_eq_right (Nat.le_add_left ..)]
        using correct o
    have bounded : (f o).length ≤ width := by
      rw [← correct]
      exact List.length_take_le ..
    obtain ⟨run⟩ := computes_exact_bound (Fin.last n) (step width) (input.encode o)
    rw [result] at run
    simp only [Equiv.refl_symm,Equiv.coe_refl,List.map_id,raw,id_eq,Nat.one_mul]
    exact ⟨{run with steps_le_m := run.steps_le_m.trans (by omega)}⟩

def extent (r : Fin (2^19)) (j : Fin 64) := skipBits r j + 64

theorem machine (r : Fin (2^19)) (j : Fin 64) :
    Nonempty (AffineMachine (3*(extent r j+1)+26) 1 66 openingEncoding raw (field r j)) :=
  scan_machine openingEncoding (field r j) (skipBits r j) 64 (window r j)

def digit (bits : List Bool) : Fin Params.v1Modulus :=
  Fin.ofNat _ (wordValue ((readOctets bits).getD []))

theorem decoded (v : Fin Params.v1Modulus) : digit (seedBits (wordBytes 8 v.val)) = v := by
  unfold digit
  rw [readOctets_seedBits,Option.getD_some,wordValue_wordBytes,
    Nat.mod_eq_of_lt (v.isLt.trans_le (by decide : Params.v1Modulus ≤ 256^8))]
  exact Fin.ext (Nat.mod_eq_of_lt v.isLt)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshCoefficientRead
