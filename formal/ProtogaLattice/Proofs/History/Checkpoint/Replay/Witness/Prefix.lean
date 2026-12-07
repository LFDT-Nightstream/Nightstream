import ProtogaLattice.Proofs.History.Checkpoint.Replay.ArgumentStateRecord

/-! # Checking the branch-specific first words of a retry witness -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix
open CheckpointEvidenceEquality AdaptiveFoldGame PhysicalBitProgram PhysicalOpeningParts
local notation "F" => Fin Params.v1Modulus

theorem take_encode (n : ℕ) (xs : List F) : (encode xs).take (64*n) = encode (xs.take n) := by
  have split : encode xs = encode (xs.take n) ++ encode (xs.drop n) := by
    simpa only [encode,Duplex.bytesOfElems,seedBits,List.flatMap_append] using
      congrArg encode (List.take_append_drop n xs).symm
  by_cases room : n ≤ xs.length
  · have size : (encode (xs.take n)).length = 64*n := by rw [length,List.length_take_of_le room]
    rw [split,← size,List.take_left]
  · rw [List.take_of_length_le (by omega : xs.length ≤ n),List.take_of_length_le (by rw [length]; omega)]

noncomputable def shortTest (n : ℕ) (src : Expr) : Expr :=
  .equal (PhysicalOpeningParts.drop n (PhysicalOpeningParts.append src (.const [true]))) (.const [])

theorem short_eval (n : ℕ) (src : Expr) (tape : List Bool) :
    (shortTest n src).eval tape = [decide ((src.eval tape).length < n)] := by
  change [decide (((PhysicalOpeningParts.append src (.const [true])).eval tape).drop n = [])] = _
  rw [append_eval]
  simp only [Expr.eval,List.drop_eq_nil_iff,List.length_append,List.length_singleton,Nat.add_one_le_iff]

noncomputable def prefixTest (n : ℕ) (l r : Expr) : Expr :=
  .choice (shortTest (64*n) l) (.const [false]) (.choice (shortTest (64*n) r) (.const [false])
    (.choice (.equal (take (64*n) l) (take (64*n) r)) (.const [false]) (.const [true])))

theorem prefix_eval (n : ℕ) (l r : Expr) (tape : List Bool) (x y : List F)
    (left : l.eval tape = encode x) (right : r.eval tape = encode y) :
    (prefixTest n l r).eval tape = [CheckpointArgumentStateRecord.prefixDiff n x y] := by
  simp only [prefixTest,Expr.eval.eq_6,short_eval,left,right,length,List.headD_cons,decide_eq_true_eq,
    Expr.eval.eq_5,Expr.eval.eq_10,take,Expr.eval.eq_12,take_encode,injective.eq_iff,
    CheckpointArgumentStateRecord.prefixDiff]
  split_ifs <;> simp_all

open CheckpointWitnessRange CheckpointWitnessFrame CheckpointArgumentStateRecord

noncomputable def branchTest : Expr :=
  .choice Expr.input.snd.snd (prefixTest 8 Expr.input.fst Expr.input.snd.fst)
    (prefixTest 4 Expr.input.fst Expr.input.snd.fst)

theorem branch_eval (tape : List Bool) :
    branchTest.eval (output (readCanonical tape)) = [(witnessRead tape).any distinctPrefix] := by
  cases h : readCanonical tape with
  | none =>
    simp only [witnessRead,h]
    rfl
  | some p =>
    obtain ⟨b,l,r⟩ := p
    obtain ⟨_,x,y,hx,hy⟩ := canonical_parts h
    change encode x = l at hx
    change encode y = r at hy
    subst l
    subst r
    have parsed : witnessRead tape = some (if b then .inl (x,y) else .inr ⟨.state,x,y⟩) := by
      simp [witnessRead,h,encode,readOctets_seedBits,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)]
    rw [parsed]
    cases b <;> simp only [branchTest,Expr.eval.eq_6,Expr.eval.eq_3,Expr.eval.eq_1,output,
      Split.snd_frame,List.headD_cons,Bool.false_eq_true,ite_false,ite_true,Option.any_some,distinctPrefix]
    all_goals apply prefix_eval <;> simp [Expr.eval]

theorem physical_prefix : PhysicalPolynomial.Computes id (fun tape => [(witnessRead tape).any distinctPrefix]) :=
  parser_time.follow ((funext branch_eval) ▸ PhysicalPolynomial.affine branchTest.compileAtCost _)

end ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix
