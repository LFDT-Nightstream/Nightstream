import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Descriptor

/-! # Serializing a kind-14 sparse cell on its requested row -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterCell
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram Kind14Arguments
open FoldProjectionMachine (frame)
local notation "F" => Fin Params.v1Modulus

abbrev Cell := ℕ × ℕ × F
def encoding := StageProduct.product CanonicalStageWire.nat (StageProduct.product CanonicalStageWire.nat field)

noncomputable def reverseWith (f : Bool → Bool → Bool × Option Bool) (e : Expr) : Expr :=
  let c := FreshCounter.reverseCost f
  .charged c.control c.slope c.fixed (fun xs => (PhysicalBitFilter.output f false xs).reverse)
    (FreshCounter.reverse_run f) e

noncomputable def coefficient := Expr.seq
  (reverseWith FreshCounter.significant (reverseWith FreshCounter.keep .input)) CheckpointParameterWord.word

theorem coefficient_word (v : F) : coefficient.eval (field.encode v) = seedBits (CompilerModel.bits [v.val]) := by
  have fit : v.val < 2^64 := v.isLt.trans_le (by decide)
  change CheckpointParameterWord.word.eval
    (PhysicalBitFilter.output FreshCounter.significant false (PhysicalBitFilter.output FreshCounter.keep false
      (seedBits (wordBytes 8 v.val))).reverse).reverse = _
  rw [FreshCounter.keep_all,FreshStateWitness.encoded_word,FreshCounter.trim_word _ _ fit,CheckpointParameterWord.word_eval]

noncomputable def term := PhysicalOpeningParts.append (.seq Expr.input.fst.snd CheckpointParameterWord.word)
  (.seq Expr.input.fst.fst coefficient)

theorem term_words (c : Cell) :
    term.eval (encoding.encode c) = seedBits (CompilerModel.bits [c.2.1,c.2.2.val]) := by
  rw [term,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,Expr.eval.eq_13]
  have col : Expr.input.fst.snd.eval (encoding.encode c) = CanonicalStageWire.nat.encode c.2.1 := by
    change Split.snd (Split.fst (frame (frame _ _) _)) = _
    rw [Split.fst_frame,Split.snd_frame]
  have value : Expr.input.fst.fst.eval (encoding.encode c) = field.encode c.2.2 := by
    change Split.fst (Split.fst (frame (frame _ _) _)) = _
    rw [Split.fst_frame,Split.fst_frame]
  rw [col,value,coefficient_word,CheckpointParameterWord.word_eval]
  have joined : CompilerModel.bits ([c.2.1] ++ [c.2.2.val]) = CompilerModel.bits [c.2.1] ++ CompilerModel.bits [c.2.2.val] :=
    List.flatMap_append ..
  exact (List.flatMap_append ..).symm.trans (congrArg seedBits joined.symm)

noncomputable def onRow := Expr.choice (.equal Expr.input.snd.snd Expr.input.fst) (.seq Expr.input.snd term) (.const [])

theorem row_term (c : Cell) (row : ℕ) :
    onRow.eval (frame (CanonicalStageWire.nat.encode row) (encoding.encode c)) =
      if c.1 = row then seedBits (CompilerModel.bits [c.2.1,c.2.2.val]) else [] := by
  have rowBits : Split.snd (encoding.encode c) = CanonicalStageWire.nat.encode c.1 := Split.snd_frame ..
  have inj : Function.Injective CanonicalStageWire.nat.encode := by
    intro x y eqn
    exact Option.some.inj (((CanonicalStageWire.nat.canonical _ x).mpr eqn).symm.trans
      ((CanonicalStageWire.nat.canonical _ y).mpr rfl))
  simp only [onRow,Expr.eval,Split.fst_frame,Split.snd_frame,rowBits,List.headD_cons,decide_eq_true_eq,
    inj.eq_iff,term_words c]

end ProtogaLattice.Exec.IVC.CheckpointParameterCell
