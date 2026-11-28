import PieceDecoding
import FieldWordArithmetic

open Aeneas Aeneas.Std Result CompressionTrace
open compiler_delivery compiler_delivery.nightstream_fprime compiler_delivery.nightstream_fprime.bounded_depth
open NightstreamFPrime.Spec NightstreamFPrime.Export.Package NightstreamFPrime.Export.Generic.Pieces

namespace Nightstream.PieceDecoding

abbrev RawTerm := Usize × U64

def termValue (x : RawTerm) : SparseTerm := ⟨x.1.val, x.2.val⟩

def sparse (r : bounded_depth.Linear) : SparseCombination := ⟨r.constant.val, r.terms.val.map termValue⟩

private theorem modulusWord : neo_math.field.Q = 18446744073709551557#u64 := by
  unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q
  rfl

private theorem foldWord : neo_math.field.TWO_POW_64_MOD_Q = 59#u64 := by
  unfold neo_math.field.TWO_POW_64_MOD_Q
  rw [modulusWord]
  rfl

private theorem mulWord {x y z : U64} (h : neo_math.field.Fq.Insts.CoreOpsArithMulAssignFq.mul_assign x y = .ok z) :
    z.val = (x.val * y.val) % fieldModulus := by
  apply FieldWordArithmetic.mul_value
  simp only [neo_math.field.Fq.Insts.CoreOpsArithMulAssignFq.mul_assign, neo_math.field.Fq.reduce128,
    foldWord, FieldWordArithmetic.mul, FieldWordArithmetic.reduce, FieldWordArithmetic.foldedWord,
    FieldWordArithmetic.correction, lift, bind_ok] at h ⊢
  exact h

private theorem addWord {x y z : U64} (cx : x.val < fieldModulus) (cy : y.val < fieldModulus)
    (h : neo_math.field.Fq.Insts.CoreOpsArithAddAssignFq.add_assign x y = .ok z) :
    z.val = (x.val + y.val) % fieldModulus := by
  apply FieldWordArithmetic.add_value _ _ _ cx cy
  simpa only [neo_math.field.Fq.Insts.CoreOpsArithAddAssignFq.add_assign,
    neo_math.field.Fq.Insts.CoreOpsArithAddFqFq.add, modulusWord,
    lift,bind_ok,FieldWordArithmetic.add] using h

private def scaleTerm (factor : F) (x : RawTerm) : SparseTerm :=
  ⟨x.1.val, (factor.val * x.2.val) % fieldModulus⟩

private theorem scaledLoop (v : alloc.vec.Vec RawTerm) (f : U64) (i : Usize) {out : alloc.vec.Vec RawTerm}
    (factor : F) (val : f.val = factor.val) (h : Linear.scale_loop v f i = .ok out) :
    out.val.map termValue = (v.val.take i.val).map termValue ++ (v.val.drop i.val).map (scaleTerm factor) := by
  unfold Linear.scale_loop loop at h
  obtain ⟨result,step,h⟩ := returned h
  unfold Linear.scale_loop.body at step
  dsimp only at step
  split at step
  next inside =>
    change i.val < v.val.length at inside
    obtain ⟨⟨⟨col,coeff⟩, store⟩, read, step⟩ := returned step
    obtain ⟨newCoeff, scaled, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    rw [alloc.vec.Vec.index_mut_slice_index] at read
    have spec := alloc.vec.Vec.index_mut_usize_spec v i inside
    rw [read, WP.spec_ok] at spec
    obtain ⟨found,rfl⟩ := spec
    have update := alloc.vec.Vec.set_val_eq v i (col,newCoeff)
    have inc := sliceNextIndex v.deref i (by simpa [alloc.vec.Vec.deref, Slice.from_val] using inside)
    rw [scaledLoop _ f _ factor val h, inc, update]
    have size : i.val < (v.val.set i.val (col,newCoeff)).length := by simpa using inside
    rw [List.take_succ_eq_append_getElem size, List.getElem_set_self, List.take_set_of_le (Nat.le_refl _),
      List.drop_set_of_lt (by omega), List.drop_eq_getElem_cons inside, ← found]
    have m := mulWord scaled
    rw [val, Nat.mul_comm] at m
    simp [termValue, scaleTerm, m, List.append_assoc]
  next outside =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp h
    change ¬ i.val < v.val.length at outside
    simp [List.take_of_length_le (Nat.le_of_not_lt outside), List.drop_eq_nil_of_le (Nat.le_of_not_lt outside)]
termination_by v.val.length - i.val
decreasing_by rw [inc,alloc.vec.Vec.set_val_eq, List.length_set]; omega

theorem scaled {r out : Linear} {f : U64} (factor : F) (val : f.val = factor.val)
    (h : r.scale f = .ok out) :
    sparse out = scale factor (sparse r) ∧ out.constant.val < fieldModulus := by
  unfold Linear.scale at h
  obtain ⟨z,prod,h⟩ := returned h
  obtain ⟨terms,program,h⟩ := returned h
  cases Result.ok.injEq.mp h
  have constant := mulWord prod
  rw [val,Nat.mul_comm] at constant
  have termsEq := scaledLoop r.terms f 0#usize factor val program
  simp only [show (0#usize).val = 0 by rfl,List.take_zero,List.drop_zero,List.map_nil,List.nil_append] at termsEq
  constructor
  · unfold sparse scale
    simp only [termsEq, List.map_map, Function.comp_def, termValue, constant]
    congr 1
    · change _ = (factor.val * (r.constant.val % fieldModulus)) % fieldModulus
      rw [Nat.mul_mod_mod]
    · apply List.map_congr_left
      intro x _
      change SparseTerm.mk x.1.val _ = SparseTerm.mk x.1.val ((factor.val * (x.2.val % fieldModulus)) % fieldModulus)
      rw [Nat.mul_mod_mod]
  · exact constant ▸ Nat.mod_lt _ (by decide)

theorem added {r s out : Linear} (cr : r.constant.val < fieldModulus) (cs : s.constant.val < fieldModulus)
    (h : r.plus s = .ok out) : sparse out = plus (sparse r) (sparse s) ∧ out.constant.val < fieldModulus := by
  unfold Linear.plus at h
  obtain ⟨z,sum,h⟩ := returned h
  obtain ⟨terms,copied,h⟩ := returned h
  cases Result.ok.injEq.mp h
  unfold alloc.vec.Vec.extend_from_slice at copied
  split at copied
  · obtain ⟨cl,copy,copied⟩ := returned copied
    cases Result.ok.injEq.mp copied
    have spec := @Aeneas.Std.List.clone_spec RawTerm (BuiltinClone RawTerm).clone s.terms.deref.val (by intros; rfl)
    rw [copy, WP.spec_ok] at spec
    have constant := addWord cr cs sum
    refine ⟨?_, constant ▸ Nat.mod_lt _ (by decide)⟩
    unfold sparse plus
    simp only [alloc.vec.Vec.from_val, spec.1, alloc.vec.Vec.deref, Slice.from_val, List.map_append, constant]
    congr 1
    change _ = ((r.constant.val % fieldModulus) + (s.constant.val % fieldModulus)) % fieldModulus
    rw [Nat.mod_eq_of_lt cr, Nat.mod_eq_of_lt cs]
  · simp at copied

end Nightstream.PieceDecoding
