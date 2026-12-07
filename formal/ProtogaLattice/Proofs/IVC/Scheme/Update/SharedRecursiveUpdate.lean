import ProtogaLattice.Proofs.IVC.Scheme.Update.ComputedRecursiveUpdate

/-! # A recursive update machine fixed before the setup seed

The runtime input carries the derived verification key, encoded stage and extractor answer.
All F′ column decoders reuse the fixed application layout. -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SharedRecursiveUpdate

open ComputedRecursiveUpdate PhysicalBitProgram Protocols.IVC FreshColumnBatch PhysicalTapeUpdate
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (s t : List UInt8) (x : Pair)

theorem decode (c : Fin a.logCols → Bool) :
    (a.lane s).lay.decodeAt x.2 c = (a.lane t).lay.decodeAt x.2 c := by rfl

theorem env : Circuit.circuitEnv ((a.lane s).lay.decodeLaneC x.2) = Circuit.circuitEnv ((a.lane t).lay.decodeLaneC x.2) := by rfl

theorem counter : FreshCounter.counter a s x = FreshCounter.counter a t x := by
  rw [FreshCounter.counter_read,FreshCounter.counter_read]
  exact congrArg Fin.val (decode a s t x _)

theorem hash : FreshHashInput.encoded a s (FreshHashInput.value a s x) =
    FreshHashInput.encoded a t (FreshHashInput.value a t x) := by
  have iter (u : List UInt8) : (FreshHashInput.value a u x).iteration = FreshCounter.counter a u x + 1 := rfl
  simp only [FreshHashInput.encoded,FreshHashInput.running_words,FreshHashInput.key_words,
    FreshHashInput.initial_words,FreshHashInput.current_words,env a s t x,iter,counter a s t x]

theorem previous : (a.lane s).clearProofBytes (FreshPriorFields.predecessor a s x) =
    (a.lane t).clearProofBytes (FreshPriorFields.predecessor a t x) := by
  apply (FreshPriorFields.clearProof a s x x.1).trans
  apply Eq.trans _ (FreshPriorFields.clearProof a t x x.1).symm
  rw [FreshPriorFields.payload_words,FreshPriorFields.payload_words,env a s t x]

theorem historyState : (fresh a s x.2).zi = (fresh a t x.2).zi := by
  funext i
  exact (FreshStateWitness.state_read a s x i).trans ((decode a s t x _).trans (FreshStateWitness.state_read a t x i).symm)

theorem historyWitness : (fresh a s x.2).witness = (fresh a t x.2).witness := by
  funext i
  exact (FreshStateWitness.witness_read a s x i).trans ((decode a s t x _).trans (FreshStateWitness.witness_read a t x i).symm)

attribute [local irreducible] FoldProjectionMachine.frame FreshHashInput.hashBound FreshHashInput.encoded
  FreshHashInput.value CanonicalStageWire.nat in
theorem fields : (bundle a s).bits x = (bundle a t).bits x := by
  simp only [bundle,frameFields,Reader.frame,hashReader,boundedReader,baseReader,counterReader,stateReader,witnessReader,
    indexReader,proofReader,openingReader,hash a s t x,counter a s t x,previous a s t x,
    historyState a s t x,historyWitness a s t x]
  rfl

open PhysicalCanonicalUpdate PhysicalChildFanout
open FoldProjectionMachine (frame)
open Split (fst_frame snd_frame)

abbrev Input := List Bool × (List Bool × Opening (2^19))
def inputWire : Encoding Input := pairEncoding raw (pairEncoding raw openingEncoding)

noncomputable def inputOf (p : Row a s) : Input := (keyBits a s,((CanonicalStageWire.stage a s).encode p.1,p.2))

noncomputable def collectCost :=
  Expr.input.cost.both ((readerOpeningExpr (.snd (.snd .input))).cost.thenDo (bundle a []).cost)

noncomputable def collected (z : Input) := frame (inputWire.encode z) ((bundle a []).bits (readerOpening z.2.2))

theorem collect : At (collectCost a) inputWire raw (collected a) := by
  have read := (readerOpeningExpr (.snd (.snd .input))).compileForAtCost inputWire BitByteCall.successfulOpening
    (fun z => readerOpening z.2.2) (fun z => reader_opening_correct _ _ _ (by
      change Split.snd (Split.snd (frame _ (frame _ _))) = _
      rw [snd_frame,snd_frame]))
  have right := At.compose read (bundle a []).computes
  exact At.frame (Expr.input.compileForAtCost inputWire raw inputWire.encode (fun _ => rfl)) right

noncomputable def assemblyExpr : Expr :=
  .seq (.frame Expr.input.fst.snd.fst (answerFrom Expr.input.fst.fst Expr.input.fst.snd Expr.input.snd))
    (successor Expr.input.fst Expr.input.snd)

attribute [local irreducible] frame in
theorem expression (key row parts : List Bool) (same : key = keyBits a s) :
    assemblyExpr.eval (frame (frame key row) parts) = (assemble a s).eval (frame row parts) := by
  subst key
  simp only [assemblyExpr,ComputedRecursiveUpdate.assemble,ComputedRecursiveUpdate.answer,answerFrom,successRecord,Expr.eval.eq_1,Expr.eval.eq_2,
    Expr.eval.eq_3,Expr.eval.eq_4,Expr.eval.eq_5,Expr.eval.eq_6,Expr.eval.eq_7,Expr.eval.eq_10,Expr.eval.eq_13,
    PhysicalOpeningParts.breakBody,PhysicalOpeningParts.drop,Expr.eval.eq_12,fst_frame,snd_frame]

noncomputable def output (z : Input) := assemblyExpr.eval (collected a z)

theorem canonical (p : Row a s) : output a (inputOf a s p) =
    (CanonicalStageWire.stage a s).encode (PhysicalPendingUpdate.recordUpdate (a.scheme s) (a.relation s) p) := by
  unfold output collected
  change assemblyExpr.eval (frame (frame (keyBits a s) (rawRow a s p)) ((bundle a []).bits (readerOpening p.2))) = _
  have same := congrArg (fun bs => (ComputedRecursiveUpdate.assemble a s).eval (frame (rawRow a s p) bs))
    (fields a [] s (readerOpening p.2))
  exact (expression a s _ _ _ rfl).trans (same.trans (assembly a s p))

noncomputable def cost := (collectCost a).thenDo assemblyExpr.cost

theorem all_seeds : At (cost a) inputWire raw (output a) ∧ ∀ seed (p : Row a seed),
    output a (inputOf a seed p) =
      (CanonicalStageWire.stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) p) :=
  ⟨At.compose (collect a) assemblyExpr.compileAtCost,canonical a⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SharedRecursiveUpdate
