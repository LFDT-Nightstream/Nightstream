import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.Stream
import ProtogaLattice.Implementation.IVC.Scheme.Update.Seeded

/-! # Assembling a recursive record from a derived key, canonical witness, parent stage and opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveRecordAssembly
open Protocols.IVC ComputedRecursiveUpdate PhysicalBitProgram PhysicalChildFanout FreshColumnBatch AdaptiveUpdateFields
open FoldProjectionMachine (frame)
open SharedRecursiveUpdate (assemblyExpr)
variable (template : Application)

abbrev Input := List Bool × SharedRecursiveUpdate.Input
def wire := pairEncoding raw SharedRecursiveUpdate.inputWire

def opening (z : Input) := readerOpening z.2.2.2
noncomputable def extractOpening := readerOpeningExpr Expr.input.snd.snd.snd

theorem opening_machine : At extractOpening.cost wire BitByteCall.successfulOpening opening :=
  extractOpening.compileForAtCost _ _ _ (fun z => reader_opening_correct _ _ _ (by
    change Split.snd (Split.snd (Split.snd (frame _ (frame _ (frame _ _))))) = _
    rw [Split.snd_frame,Split.snd_frame,Split.snd_frame]))

noncomputable def liftOpening (r : OpeningReader) : Reader wire :=
  ⟨extractOpening.cost.thenDo r.cost,r.bits ∘ opening,At.compose (p:=extractOpening.cost) (q:=r.cost) opening_machine r.computes⟩

noncomputable def fields : Reader wire :=
  frameFields Reader.frame (liftOpening (hashReader template [])) (liftOpening (baseReader template []))
    (liftOpening (counterReader template [])) (liftOpening (stateReader template []))
    ⟨Expr.input.fst.cost,Prod.fst,Expr.input.fst.compileForAtCost wire raw Prod.fst (fun _ => Split.fst_frame ..)⟩
    (liftOpening (indexReader template [])) (liftOpening (proofReader template []))

noncomputable def input (a : Application) (seed : List UInt8) (p : Row a seed) : Input :=
  (seedBits (AdaptiveWitnessStream.witnessBytes template a.spans (readerOpening p.2)),SharedRecursiveUpdate.inputOf a seed p)

theorem state_bits (a : Application) (s : List UInt8) (x : Pair) :
    (stateReader template []).bits x = (stateReader a s).bits x := by
  have e := funext (AdaptiveUpdateFields.state template a [] s x)
  exact congrArg (CanonicalStageWire.state a s).encode e

attribute [local irreducible] FreshHashInput.encoded FreshHashInput.value FreshHashInput.hashBound CanonicalStageWire.nat FreshCounter.counter seedBits FreshPriorFields.predecessor in
theorem reader_equalities (a : Application) (s : List UInt8) (x : Pair) :
    (hashReader template []).bits x = (hashReader a s).bits x ∧
    (baseReader template []).bits x = (baseReader a s).bits x ∧
    (counterReader template []).bits x = (counterReader a s).bits x ∧
    (indexReader template []).bits x = (indexReader a s).bits x ∧
    (proofReader template []).bits x = (proofReader a s).bits x :=
  ⟨hashInput template a [] s x, congrArg (fun k : ℕ => [decide (k=0)]) (iteration template a [] s x),
    congrArg CanonicalStageWire.nat.encode (iteration template a [] s x),
    congrArg (fun k => CanonicalStageWire.nat.encode (k-1)) (iteration template a [] s x),
    congrArg seedBits (predecessor template a [] s x)⟩

theorem witness_bits (a : Application) (s : List UInt8) (p : Row a s) :
    (input template a s p).1 = (witnessReader a s).bits (readerOpening p.2) :=
  AdaptiveWitnessStream.encoded template a s _

attribute [local irreducible] hashReader baseReader counterReader stateReader indexReader proofReader frame in
theorem fields_apply (z : Input) :
    (fields template).bits z = frameFields frame ((hashReader template []).bits (opening z))
      ((baseReader template []).bits (opening z)) ((counterReader template []).bits (opening z))
      ((stateReader template []).bits (opening z)) z.1 ((indexReader template []).bits (opening z))
      ((proofReader template []).bits (opening z)) := by
  simp only [fields,frameFields,Reader.frame,liftOpening,Function.comp_apply]

attribute [local irreducible] hashReader baseReader counterReader stateReader indexReader proofReader witnessReader frame in
theorem bundle_apply (a : Application) (s : List UInt8) (x : Pair) :
    (bundle a s).bits x = frameFields frame ((hashReader a s).bits x)
      ((baseReader a s).bits x) ((counterReader a s).bits x) ((stateReader a s).bits x)
      ((witnessReader a s).bits x) ((indexReader a s).bits x) ((proofReader a s).bits x) := by
  simp only [bundle,frameFields,Reader.frame]

theorem opening_input (a : Application) (s : List UInt8) (p : Row a s) :
    opening (input template a s p) = readerOpening p.2 := rfl

attribute [local irreducible] frame hashReader baseReader counterReader indexReader proofReader witnessReader stateReader in
theorem field_bits (a : Application) (s : List UInt8) (p : Row a s) :
    (fields template).bits (input template a s p) = (bundle a s).bits (readerOpening p.2) := by
  obtain ⟨h,b,c,i,t⟩ := reader_equalities template a s (readerOpening p.2)
  rw [fields_apply,bundle_apply,opening_input,witness_bits,h,b,c,i,t,state_bits]

noncomputable def data (z : Input) := frame (SharedRecursiveUpdate.inputWire.encode z.2) ((fields template).bits z)
noncomputable def output (z : Input) := assemblyExpr.eval (data template z)
noncomputable def cost := (Expr.input.snd.cost.both (fields template).cost).thenDo assemblyExpr.cost

theorem machine : At (cost template) wire raw (output template) := by
  have row := Expr.input.snd.compileForAtCost wire raw (fun z => SharedRecursiveUpdate.inputWire.encode z.2)
    (fun _ => Split.snd_frame ..)
  have common := At.frame (p:=Expr.input.snd.cost) (q:=(fields template).cost) row (fields template).computes
  exact At.compose (p:=Expr.input.snd.cost.both (fields template).cost) (q:=assemblyExpr.cost) common assemblyExpr.compileAtCost

theorem canonical (a : Application) (s : List UInt8) (p : Row a s) :
    output template (input template a s p) = (CanonicalStageWire.stage a s).encode
      (PhysicalPendingUpdate.recordUpdate (a.scheme s) (a.relation s) p) := by
  unfold output data
  rw [field_bits]
  exact (SharedRecursiveUpdate.expression a s _ _ _ rfl).trans (assembly a s p)

theorem computes : At (cost reference) wire raw (output reference) ∧
    ∀ (a : Application) (s : List UInt8) (p : Row a s), output reference (input reference a s p) =
      (CanonicalStageWire.stage a s).encode (PhysicalPendingUpdate.recordUpdate (a.scheme s) (a.relation s) p) :=
  ⟨machine reference,canonical reference⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveRecordAssembly
