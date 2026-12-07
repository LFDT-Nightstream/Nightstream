import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.HashInput
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.CanonicalUpdate

/-!
# Computing the full recursive successor record from its stage and opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ComputedRecursiveUpdate

open Protocols.IVC PhysicalBitProgram PhysicalChildFanout FreshColumnBatch PhysicalTapeUpdate
open FoldProjectionMachine (frame)
open PhysicalOpeningParts (vecBytes)
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
abbrev T := (a.lane seed).types
abbrev Row := StageProjection.Result (T a seed) × Opening (2^19)
def rowWire : Encoding (Row a seed) := pairEncoding (CanonicalStageWire.stage a seed) openingEncoding

structure Reader {α : Type} (input : Encoding α) where
  cost : Cost
  bits : α → List Bool
  computes : At cost input raw bits

noncomputable def Reader.frame {α : Type} {input : Encoding α} (l r : Reader input) : Reader input :=
  ⟨l.cost.both r.cost,fun x => FoldProjectionMachine.frame (l.bits x) (r.bits x),At.frame (p:=l.cost) (q:=r.cost) l.computes r.computes⟩

def fresh := ((a.relation seed).read · |>.1)

abbrev OpeningReader := Reader BitByteCall.successfulOpening

def openingReader {β : Type} (out : Encoding β) (cost : Cost) (f : Pair → β)
    (h : At cost BitByteCall.successfulOpening out f) : OpeningReader :=
  ⟨cost,fun x => out.encode (f x),FreshHashInput.to_raw BitByteCall.successfulOpening out cost f h⟩

noncomputable def boundedReader (bound : FreshHashInput.Bound) (f : Pair → List Bool)
    (h : FreshHashInput.Reads bound f) : OpeningReader :=
  ⟨⟨bound.control,0,bound.time⟩,f,h.1⟩

attribute [local irreducible] FreshHashInput.hashBound FreshHashInput.value FreshHashInput.encoded
  BitByteCall.successfulOpening in
noncomputable def hashReader : OpeningReader :=
  boundedReader FreshHashInput.hashBound (fun x => FreshHashInput.encoded a seed (FreshHashInput.value a seed x)) (FreshHashInput.data a seed)

noncomputable def baseReader : OpeningReader :=
  ⟨FreshCounter.baseCost,fun x => [decide (FreshCounter.counter a seed x = 0)],FreshCounter.base a seed⟩

noncomputable def counterReader : OpeningReader :=
  openingReader CanonicalStageWire.nat FreshCounter.counterCost (FreshCounter.counter a seed) (FreshCounter.computes a seed)

noncomputable def stateReader : OpeningReader :=
  openingReader (CanonicalStageWire.state a seed) ⟨FreshStateWitness.fieldControl 4,0,FreshStateWitness.fieldTime 4⟩
    (fun x => (fresh a seed x.2).zi) (FreshStateWitness.history_fields a seed).1

noncomputable def witnessReader : OpeningReader :=
  let n := 4+a.block.k
  openingReader (CanonicalStageWire.witness a seed) ⟨FreshStateWitness.fieldControl n,0,FreshStateWitness.fieldTime n⟩
    (fun x => (fresh a seed x.2).witness) (FreshStateWitness.history_fields a seed).2

noncomputable def indexReader : OpeningReader :=
  openingReader CanonicalStageWire.nat FreshCounter.priorCost (fun x => FreshCounter.counter a seed x-1) (FreshCounter.prior a seed)

noncomputable def proofReader : OpeningReader :=
  ⟨FreshPriorFields.predecessorCost,fun x => seedBits ((a.lane seed).clearProofBytes (FreshPriorFields.predecessor a seed x)),
    FreshPriorFields.predecessor_machine a seed⟩

def frameFields {α : Type} (join : α → α → α) (hash base counter state witness index proof : α) : α :=
  join hash (join base (join counter (join state (join witness (join index proof)))))

noncomputable def bundle : OpeningReader :=
  frameFields Reader.frame (hashReader a seed) (baseReader a seed) (counterReader a seed) (stateReader a seed)
    (witnessReader a seed) (indexReader a seed) (proofReader a seed)

/-- The field readers accept a pair of witnesses. For a break, both inputs receive its vector.
The break branch returns the original evidence independently of those field reads. -/
def readerOpening : Opening (2^19) → Pair := Sum.elim id (fun b => (b,b))

noncomputable def readerOpeningExpr (e : Expr) : Expr :=
  let b := PhysicalOpeningParts.breakBody e
  .choice e (PhysicalOpeningParts.append (.const (seedBits [0])) (PhysicalOpeningParts.append b b)) e

theorem reader_opening_correct (e : Expr) (xs : List Bool) (o : Opening (2^19)) (ho : e.eval xs = openingEncoding.encode o) :
    (readerOpeningExpr e).eval xs = BitByteCall.successfulOpening.encode (readerOpening o) := by
  cases o with
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    simp only [readerOpeningExpr,Expr.eval.eq_6,ho]; rfl
  | inr b =>
    obtain ⟨hb,ht⟩ := PhysicalOpeningParts.split_break e xs b ho
    simp only [readerOpeningExpr,Expr.eval.eq_6,ht,ite_true,PhysicalOpeningParts.append_eval,Expr.eval.eq_5,hb]
    exact (PhysicalOpeningParts.successful b b).symm

def rawRow (x : Row a seed) := (rowWire a seed).encode x

theorem reader_opening_row :
    At (readerOpeningExpr (.snd .input)).cost (rowWire a seed) BitByteCall.successfulOpening (fun x => readerOpening x.2) :=
  (readerOpeningExpr (.snd .input)).compileForAtCost _ _ _ (fun x => reader_opening_correct _ _ x.2 (Split.snd_frame ..))

noncomputable def recordCost :=
  Expr.input.cost.both ((readerOpeningExpr (.snd .input)).cost.thenDo (bundle a seed).cost)

theorem record :
    At (recordCost a seed) (rowWire a seed) raw (fun x => frame (rawRow a seed x) ((bundle a seed).bits (readerOpening x.2))) := by
  have left := Expr.input.compileForAtCost (rowWire a seed) raw (rawRow a seed) (fun _ => rfl)
  have right := At.compose (p:=(readerOpeningExpr (.snd .input)).cost) (q:=(bundle a seed).cost)
    (reader_opening_row a seed) (bundle a seed).computes
  exact At.frame (p:=Expr.input.cost) (q:=(readerOpeningExpr (.snd .input)).cost.thenDo (bundle a seed).cost) left right

open PhysicalUpdateFields CanonicalStageWire PhysicalCanonicalUpdate
open Split (fst_frame snd_frame)

noncomputable def expected (old : Old (T a seed)) (r : PhysicalFreshRead.Result (T a seed)) : HashInput (T a seed) :=
  ⟨(a.scheme seed).key,r.next.iteration,old.z0,old.zi,old.running⟩

def prior (old : Old (T a seed)) (r : PhysicalFreshRead.Result (T a seed)) : FoldClaim (T a seed) :=
  ⟨r.iteration-1,r.prior.running,r.prior.fresh,r.prior.proof,old.running,r.prior.decider⟩

noncomputable def opened (old : Old (T a seed)) (r : PhysicalFreshRead.Result (T a seed)) : Opened (T a seed) :=
  letI := (a.scheme seed).decEq
  ⟨expected a seed old r,r.next,decide (r.next = expected a seed old r),r.iteration,r.zi,r.witness,prior a seed old r⟩

def freshFields (x : Pair) : PhysicalFreshRead.Result (T a seed) :=
  ⟨FreshHashInput.value a seed x,FreshCounter.counter a seed x,(fresh a seed x.2).zi,
    (fresh a seed x.2).witness,FreshPriorFields.predecessor a seed x⟩

def packet (r : PhysicalFreshRead.Result (T a seed)) :=
  frame ((hashInput a seed).encode r.next) (frame [decide (r.iteration=0)] (frame (nat.encode r.iteration)
    (frame ((state a seed).encode r.zi) (frame ((witness a seed).encode r.witness)
      (frame (nat.encode (r.iteration-1)) (seedBits ((a.lane seed).clearProofBytes r.prior)))))))

attribute [local irreducible] frame FreshHashInput.encoded FreshHashInput.value hashInput seedBits nat in
theorem bundle_bits (x : Pair) : (bundle a seed).bits x = packet a seed (freshFields a seed x) := by
  simp only [bundle,frameFields,Reader.frame,hashReader,boundedReader,baseReader,counterReader,stateReader,witnessReader,indexReader,
    proofReader,openingReader,packet,freshFields]
  exact congrArg₂ frame (FreshHashInput.canonical a seed _) rfl

noncomputable def keyBits := seedBits (FreshHashInput.encodeFour (a.scheme seed).key)

def successRecord (vk old parts : Expr) : Expr :=
  let next := parts.fst
  let more := parts.snd
  let ctr := more.snd
  let current := ctr.snd
  let advice := current.snd
  let proof := advice.snd
  let running := old.snd.snd
  let expect := Expr.frame (.frame (.frame (.frame running old.snd.fst) old.fst) next.fst.snd) vk
  let previous := Expr.frame (.frame running proof.snd) proof.fst
  .tag false (.frame (.equal next expect) (.frame expect (.frame next (.frame more.fst
    (.frame ctr.fst (.frame current.fst (.frame advice.fst previous)))))))

attribute [local irreducible] frame seedBits laneAccBytes CanonicalStageWire.nat in
theorem successRecord_eval (old : Old (T a seed)) (r : PhysicalFreshRead.Result (T a seed))
    (vk o data : Expr) (xs : List Bool)
    (key : vk.eval xs = keyBits a seed) (oldRead : o.eval xs = (oldEncoding a seed).encode old)
    (freshRead : data.eval xs = packet a seed r) :
    (successRecord vk o data).eval xs = summary a seed (.inl (opened a seed old r)) := by
  let want := expected a seed old r
  have e : (hashInput a seed).encode want = frame (frame (frame (frame (seedBits (laneAccBytes old.running))
      ((state a seed).encode old.zi)) ((state a seed).encode old.z0)) (nat.encode r.next.iteration)) (keyBits a seed) :=
    by
      rw [hashInput_encode]
      simp only [hashState,hashKey,want,expected,keyBits,FreshHashInput.encodeFour]
      rfl
  have previous := foldClaim_payload a seed (prior a seed old r)
  change (foldClaim a seed).encode (prior a seed old r) =
    frame (frame (seedBits (laneAccBytes old.running)) (seedBits ((a.lane seed).clearProofBytes r.prior))) (nat.encode (r.iteration-1)) at previous
  have inn : Split.snd (Split.fst ((hashInput a seed).encode r.next)) = nat.encode r.next.iteration := by
    rw [hashInput_encode,fst_frame,snd_frame]
  have eqn : decide ((hashInput a seed).encode r.next = (hashInput a seed).encode want) =
      @decide (r.next = want) ((a.scheme seed).decEq _ _) := by
    simp [(StageTapeExtent.encode_injective (hashInput a seed)).eq_iff]
  simp only [successRecord,Expr.eval.eq_2,Expr.eval.eq_3,Expr.eval.eq_4,Expr.eval.eq_7,Expr.eval.eq_10,
    key,oldRead,freshRead,packet,old_encode,fst_frame,snd_frame,inn,← e,eqn,← previous]
  rfl

noncomputable def answerFrom (key row parts : Expr) : Expr :=
  let opening := row.snd
  let old := Expr.seq row (tableInput .input).fst
  .choice opening (.tag true (PhysicalOpeningParts.breakBody opening))
    (successRecord key old parts)

noncomputable def answer : Expr := answerFrom (.const (keyBits a seed)) Expr.input.fst Expr.input.snd

noncomputable def assemble : Expr :=
  .seq (.frame Expr.input.fst.fst (answer a seed)) (successor Expr.input.fst Expr.input.snd)

noncomputable def recordBits (p : Row a seed) := frame (rawRow a seed p) ((bundle a seed).bits (readerOpening p.2))

theorem answer_fold (c : Claim (T a seed) (T a seed).RunningWitness) (i : ℕ)
    (z0 zi : (T a seed).State) (ws : List (T a seed).Witness) (f : FoldClaim (T a seed)) (o : Opening (2^19)) :
    let st := (stage a seed).encode (c,.fold i z0 zi ws f)
    let xs := frame (frame st (openingEncoding.encode o)) ((bundle a seed).bits (readerOpening o))
    (answer a seed).eval xs = summary a seed (shape a seed (oldFields z0 zi f,o)) := by
  intro st xs
  have read : Expr.input.fst.snd.eval xs = openingEncoding.encode o := (congrArg Split.snd (fst_frame ..)).trans (snd_frame ..)
  cases o with
  | inr b =>
    obtain ⟨broken,tag⟩ := PhysicalOpeningParts.split_break Expr.input.fst.snd _ b read
    simp only [answer,answerFrom,Expr.eval.eq_6,tag,ite_true,Expr.eval.eq_7,broken]
    exact congrArg (true :: ·) (PhysicalInheritedUpdate.solution_encode a seed b).symm
  | inl pair =>
    obtain ⟨W,w⟩ := pair
    have tag := (PhysicalOpeningParts.split_success Expr.input.fst.snd _ W w read).2.2
    simp only [answer,answerFrom,Expr.eval.eq_6,tag,Bool.false_eq_true,ite_false]
    apply successRecord_eval
    · rfl
    · change Split.fst ((tableInput .input).eval (Split.fst xs)) = _
      rw [show Split.fst xs = _ from fst_frame ..,activeLookup a seed c i z0 zi ws f]
      exact fst_frame ..
    · exact (snd_frame ..).trans (bundle_bits a seed (W,w))

theorem assembly (p : Row a seed) :
    (assemble a seed).eval (recordBits a seed p) =
      (stage a seed).encode (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed) p) := by
  obtain ⟨⟨c,pend⟩,o⟩ := p
  let st := (stage a seed).encode (c,pend)
  let xs := frame (frame st (openingEncoding.encode o)) ((bundle a seed).bits (readerOpening o))
  change (successor Expr.input.fst Expr.input.snd).eval (frame (Split.fst (Split.fst xs)) ((answer a seed).eval xs)) =
    (stage a seed).encode (c,pend.advance (a.scheme seed) (a.relation seed) o)
  have original : Split.fst (Split.fst xs) = st := (congrArg Split.fst (fst_frame ..)).trans (fst_frame ..)
  rw [original]
  cases pend with
  | fold i z0 zi hist f =>
    rw [show (answer a seed).eval _ = _ from answer_fold a seed c i z0 zi hist f o]
    rw [activeFinish,advance_eq]
  | done e => exact unchanged a seed c e _

noncomputable def updateCost := (recordCost a seed).thenDo (assemble a seed).cost

theorem key_width (a : Application) (s : List UInt8) : (keyBits a s).length = 256 := by
  rw [keyBits,seedBits_length,FreshHashInput.encodeFour,length_encodeFn _ _ (fun _ => length_wordBytes ..)]

theorem cost_by_width (a b : Application) (s t : List UInt8) (k : a.block.k = b.block.k) :
    updateCost a s = updateCost b t := by
  unfold updateCost
  apply congrArg₂ Cost.thenDo
  · unfold recordCost
    apply congrArg _
    apply congrArg _
    simp only [bundle,frameFields,Reader.frame,hashReader,boundedReader,baseReader,counterReader,stateReader,witnessReader,
      indexReader,proofReader,openingReader,k]
  · simp only [assemble,answer,answerFrom,successRecord,Expr.cost,key_width]

theorem runtime : At (updateCost a seed) (rowWire a seed) (stage a seed)
    (PhysicalPendingUpdate.recordUpdate (a.scheme seed) (a.relation seed)) := by
  have run := At.compose (p:=recordCost a seed) (q:=(assemble a seed).cost) (record a seed) (assemble a seed).compileAtCost
  exact At.transport (p:=updateCost a seed) run id (fun _ => rfl) (assembly a seed)

theorem closure : PhysicalRecursiveStage.Closure (a.scheme seed) (a.relation seed) (CanonicalStageWire.wire a seed)
    FoldProjectionMachine.profile (fun p ext => PhysicalTapeUpdate.profile
      (childProfile p ext) (updateCost a seed).control (updateCost a seed).slope (updateCost a seed).fixed) := by
  obtain ⟨update⟩ := runtime a seed
  exact PhysicalPendingUpdate.canonicalClosure a seed _ _ _ update

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ComputedRecursiveUpdate
