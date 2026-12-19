import ProtogaLattice.Proofs.History.Checkpoint.Replay.ArgumentStateRecord

/-! # Checking the branch-specific first words of a retry witness -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix
open CheckpointEvidenceEquality AdaptiveFoldGame PhysicalBitProgram PhysicalOpeningParts
local notation "F" => Fin Params.v1Modulus

open CheckpointWitnessRange CheckpointWitnessFrame CheckpointArgumentStateRecord

private noncomputable def stateWidth (src : Expr) : Expr :=
  let bits := 64 * HashDomain.state.words
  .choice (shortTest bits src) (.const [false]) (shortTest (bits + 1) src)

private theorem stateWidth_eval (src : Expr) (tape : List Bool) (x : List F)
    (h : src.eval tape = encode x) :
    (stateWidth src).eval tape = [decide (x.length = HashDomain.state.words)] := by
  simp only [stateWidth,Expr.eval.eq_6,short_eval,h,length,List.headD_cons,decide_eq_true_eq,Expr.eval.eq_5]
  split <;> simp_all <;> omega

private noncomputable def stateTest (l r : Expr) : Expr :=
  .choice (stateWidth l) (.choice (stateWidth r) (prefixTest 4 l r) (.const [false])) (.const [false])

private theorem state_eval (l r : Expr) (tape : List Bool) (x y : List F)
    (left : l.eval tape = encode x) (right : r.eval tape = encode y) :
    (stateTest l r).eval tape = [decide (x.length = HashDomain.state.words ∧ y.length = HashDomain.state.words) &&
      CheckpointSeedBinding.prefixDiff 4 x y] := by
  simp only [stateTest,Expr.eval.eq_6,stateWidth_eval l tape x left,stateWidth_eval r tape y right,
    prefix_eval 4 l r tape x y left right,List.headD_cons,decide_eq_true_eq,Expr.eval.eq_5]
  split_ifs <;> simp_all

noncomputable def branchTest : Expr :=
  .choice Expr.input.snd.snd (prefixTest 8 Expr.input.fst Expr.input.snd.fst)
    (stateTest Expr.input.fst Expr.input.snd.fst)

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
    · apply state_eval <;> simp [Expr.eval]
    · apply prefix_eval <;> simp [Expr.eval]

theorem physical_prefix : PhysicalPolynomial.Computes id (fun tape => [(witnessRead tape).any distinctPrefix]) :=
  parser_time.follow ((funext branch_eval) ▸ PhysicalPolynomial.affine branchTest.compileAtCost _)

end ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix
