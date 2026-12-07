import ProtogaLattice.Implementation.Compression.Akita.Cubic.FifthCubic
import ProtogaLattice.Implementation.Compression.Akita.Cubic.MiddlePhysicalRange
import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Cubic

/-! # Middle cubics for the two coefficient-packed third-fold schedules
Akita d50f700, `stages/{stage1,stage2}.rs`, `proof/relation.rs`, and
the level-three and level-four layouts in the key30 v27 and v28 registrations. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaMiddleCubic

open Compression.Lib Compression.Algebra CompressedArgument CompressedPrefix
open AkitaRecursiveStageOne AkitaOrdinaryChild AkitaTerminalPhysicalRange
attribute [local instance] Circuit.fact_nonSquare_v1

structure Range where
  point : List E
  image : E
  binary : AkitaStageTwoInput.WorkDraw
  batch : AkitaStageTwoInput.WorkDraw

def readRange {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) : Option Range := do
  let leaf ← AkitaMiddlePhysicalRange.quarticLeaf 7 sw
  let init := AkitaSumcheckWire.absorbElement leaf.state 0 leaf.input
  let u ← AkitaSumcheckWire.readRounds quartic leaf.point.length true init leaf.remaining
  let (im,raw) ← readFixed element u.remaining
  guard (AkitaFactored.finish (steps leaf.point u) leaf.input = leafValueAt 4 leaf.gamma im)
  let b ← AkitaStageTwoInput.draw .compressionBinary (AkitaSumcheckWire.absorbElement u.state 0 im) raw
  let c ← AkitaStageTwoInput.draw .stageTwoBatch b.state b.remaining
  return ⟨u.rounds.map (·.challenge),im,b,c⟩
open AkitaRecursiveSecondCubic.Trace
open AkitaCompressionLinear (sumRange)
open AkitaRecursivePacking AkitaRecursiveSecondCubic.Packed
def packedLayout : Layout × AkitaRecursivePacking.Unit :=
  let u := (⟨196608,0,479232,0,21,9,23,⟨1,4⟩,3⟩ : AkitaRecursivePacking.Unit)
  (⟨1,6,⟨16,4⟩,u,u⟩,u)
def packedSupport : AkitaBinaryWeight.Support := ⟨495616,512000,514048,522240⟩
def readThird (row : Nat × Nat) (matrix : Array Field) (next : AkitaRecursiveHandoff.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) : Option (AkitaRootPayload.Payload × AkitaStageTwoReplay.Checkpoint) := do
  guard (row = (26,27) ∨ row = (27,28))
  let ⟨⟨.outer32,a,b,d⟩,sw⟩ ← AkitaRecursiveSwitch.readAt row 3 signed | none
  let g : AkitaRecursiveSecondRange.Shape := ⟨19,6,true⟩
  let start ← AkitaRecursiveSecondRange.prepare g ⟨⟨.outer32,a,b,d⟩,sw⟩
  let rr ← AkitaRecursiveStageOne.readLeaf start
  let draws ← AkitaRecursiveSecondRange.draws rr
  let tau := sw.tau1.point
  let claim := AkitaRecursiveSecondCubic.Claims.packed next
  let first := 1 + 5 + 1 + 1 + 2
  let rhs := AkitaRecursiveSecondCubic.rhs first claim sw.alpha tau
  let op := AkitaRecursiveSecondCubic.opening first claim tau
  let input := AkitaStageTwoRelation.input draws.batch.challenge rr.rangeImage rhs op
  let c ← AkitaStageTwoReplay.readClaim 19 (AkitaSumcheckWire.absorbElement draws.batch.state 0 input)
    draws.batch.remaining input

  let sw3 : AkitaRecursiveSecondSwitch.Switch := ⟨⟨.outer32,a,b,d⟩,sw⟩
  let (geometry,witnessUnit) := packedLayout
  let m ← matrixWeightAt geometry witnessUnit 5 512 matrix signed sw3 c
  let pack ← openingWeightAt geometry witnessUnit 10 next signed sw3 c
  let linear ← compressionWeightAt geometry packedSupport 8 matrix sw3 c
  let binary := draws.binary.challenge * packedSupport.eval rr.point c.point
  guard (c.outputClaim == AkitaStageTwoRelation.output draws.batch.challenge (eqEval rr.point c.point) (m+pack+linear) binary c.witness)
  return (sw.payload.1,c)

def readFourth (row : Nat × Nat) (matrix : Array Field) (commitment : AkitaRootPayload.Payload)
    (c : AkitaStageTwoReplay.Checkpoint) : Option (AkitaRecursiveFold.Checkpoint × AkitaStageTwoReplay.Checkpoint) := do
  guard ((row = (26,27) ∨ row = (27,28)) ∧ matrix.size ≥ 4*512*128)
  let reduction ← AkitaRecursiveExtension.readAt 18 6 c.point c.witness c.state c.remaining
  let (payload,rest) ← AkitaRootPayload.read reduction.remaining
  let cursor := AkitaOrdinaryChild.payloadState reduction.cursor payload
  let signedFour ← AkitaRecursiveFold.readAt row 4 cursor rest
  let ⟨_,sw4⟩ ← AkitaRecursiveSwitch.readAt row 4 signedFour
  guard (sw4.tau0.point.length = 18 ∧ sw4.tau1.point.length = 4)
  let range ← readRange sw4
  let claim : AkitaRecursiveSecondCubic.Claims := ⟨commitment,payload,reduction.output⟩
  let tau := sw4.tau1.point
  let first := 1 + 4 + 1 + 1 + 2
  let rhs := AkitaRecursiveSecondCubic.rhs first claim sw4.alpha tau
  let op := AkitaRecursiveSecondCubic.opening first claim tau
  let input := AkitaStageTwoRelation.input range.batch.challenge range.image rhs op
  let out ← AkitaStageTwoReplay.readClaim 18 (AkitaSumcheckWire.absorbElement range.batch.state 0 input)
    range.batch.remaining input

  let weight := eqAt tau 11 * reduction.weight *
    mle (out.point.take 7) (AkitaRecursiveSecondCubic.Trace.inner reduction.point) *
    sumRange 8 (fun b =>
      eqAt (reduction.point.drop 16) b * sumRange 13 (fun d =>
        (32:E)^d * eqAt (out.point.drop 7) (1024+13*b+d)))
  let [group] := signedFour.draws | none
  let mat := matrixAt 4 9 8 2 ⟨13,5⟩ matrix sw4.alpha tau out.point reduction.point (group.supports.toList.map group.group.ambient)
  let support : AkitaBinaryWeight.Support := ⟨197632,214016,214016,222208⟩
  let binary := range.binary.challenge * support.eval range.point out.point
  let rows : List AkitaCompressionLinear.Row :=
    [⟨7,197632,0,6,⟨5,1,128⟩⟩,⟨8,205824,0,6,⟨6,1,128⟩⟩,
     ⟨9,214016,0,5,⟨7,1,64⟩⟩,⟨10,218112,0,5,⟨8,1,64⟩⟩]
  let linear := (rows.map fun r => compressionRow r matrix sw4.alpha tau out.point).sum
  let total := AkitaStageTwoRelation.output range.batch.challenge (eqEval range.point out.point) (mat+linear+weight) binary out.witness
  guard (total = out.outputClaim)
  return (signedFour,out)

def setupPages (count budget : Nat) : Option (Array Field) := do
  let pages ← AkitaSetupPage.collect (Vector.ofFn fun i : Fin count =>
    AkitaSetupPage.page AkitaSetupPage.fixedSeed i.val.toUInt64 budget ⟨4096,by decide⟩)
  return pages.toArray.flatMap (fun (p : Vector AkitaSetupPage.Coefficient 4096) => p.toArray)

abbrev setup := setupPages 80

def terminal (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) := do
  let next ← AkitaRecursiveSecondCubic.preparePackedNext row sw second
  let signed ← AkitaRecursiveFold.readAt row 3 next.cursor next.remaining
  let matrix ← setup budget
  let (cm,third) ← readThird row matrix next signed
  let (response,fourth) ← readFourth row matrix cm third
  AkitaFifthCubic.verify row response fourth invalid plan offset budget

theorem linked (row : Nat × Nat) (sw : AkitaRecursiveSecondSwitch.Switch) (second : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response) :
    terminal row sw second invalid plan offset budget = some result ↔
    ∃ next signed matrix cm third response fourth,
      AkitaRecursiveSecondCubic.preparePackedNext row sw second = some next ∧
      AkitaRecursiveFold.readAt row 3 next.cursor next.remaining = some signed ∧ setup budget = some matrix ∧
      readThird row matrix next signed = some (cm,third) ∧ readFourth row matrix cm third = some (response,fourth) ∧
      AkitaFifthCubic.verify row response fourth invalid plan offset budget = some result := by
  constructor
  · intro accepted
    obtain ⟨next,hn,h⟩ := Option.bind_eq_some_iff.mp accepted
    obtain ⟨signed,hs,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨matrix,hm,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨cm,third⟩,ht,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨response,fourth⟩,hf,last⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨next,signed,matrix,cm,third,response,fourth,hn,hs,hm,ht,hf,last⟩
  · rintro ⟨next,signed,matrix,cm,third,response,fourth,hn,hs,hm,ht,hf,last⟩
    simp [terminal,hn,hs,hm,ht,hf,last]

theorem finish {row : Nat × Nat} {sw : AkitaRecursiveSecondSwitch.Switch} {second : AkitaStageTwoReplay.Checkpoint}
    {invalid : Bool} {plan : List AkitaTerminalReplay.Run} {offset budget : Nat} {result : AkitaTerminalCheck.Response}
    (accepted : terminal row sw second invalid plan offset budget = some result) :
    (row = (26,27) ∨ row = (27,28)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
    plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  obtain ⟨next,signed,matrix,cm,third,response,fourth,hn,_,_,_,_,last⟩ := (linked ..).mp accepted
  have arity := ((AkitaRecursiveSecondCubic.preparePackedNext_iff ..).mp hn).1
  have selected : row = (26,27) ∨ row = (27,28) := by
    unfold AkitaRecursiveSecondCubic.packedNextArity at arity
    split at arity <;> simp_all
  obtain ⟨_,_,s,_,_,c,_,_,_,_,_,_,_,_,_,raw⟩ :=
    AkitaFifthCubic.checked row response fourth invalid plan offset budget result last
  obtain ⟨_,_,_,sw6,_,c6,_,_,_,_,_,_,_,_,_,_,_,checked⟩ :=
    AkitaTerminalRawMatrix.checked row s c invalid plan offset budget result raw
  obtain ⟨ok,eof,_⟩ := AkitaTerminalReplay.verified_terminal _ _ _ _ _ checked
  have context : (invalid = false ∧ offset = 0) ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
    simpa [AkitaTerminalReplay.finish,AkitaTerminalHandoff.entry] using ok
  exact ⟨selected,eof,context.1.1,context.1.2,context.2⟩

def afterSecond (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) :
    AkitaRecursiveSecondCubic.PackedNext :=
  fun _ row sw c => (terminal row sw c invalid plan offset budget).isSome

def verify (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveSecondCubic.verify (afterSecond invalid plan offset budget) (fun _ _ _ => false)

open Circuit Compression CompressedVerifiedFile

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (bs : Bytes) (f : File st)
    (accepted : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify invalid plan offset budget) bs = some f) :
    ∃ signed sw r d matrix out result,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧ AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveSecondCubic.FileReplay (afterSecond invalid plan offset budget) (fun _ _ _ => false)
        key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val signed sw r d matrix out ∧
      terminal f.row sw out.2.1 invalid plan offset budget = some result ∧
      (f.row = (26,27) ∨ f.row = (27,28)) ∧ result.remaining = [] ∧ invalid = false ∧ offset = 0 ∧
      plan = AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity-1) := by
  classical
  obtain ⟨signed,sw,r,d,matrix,out,hs,hr,hm,reached⟩ := AkitaRecursiveSecondCubic.file st h8 seed B spans S
    four span key (afterSecond invalid plan offset budget) (fun _ _ _ => false) bs f accepted
  refine ⟨signed,sw,r,d,matrix,out,?_⟩
  have copy := reached
  obtain ⟨_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,handoff⟩ := copy
  rcases handoff with ⟨_,_,_,_,pass⟩ | ⟨_,_,_,_,pass⟩
  · have good := (of_decide_eq_true pass).2
    obtain ⟨result,ok⟩ := Option.isSome_iff_exists.mp good
    exact ⟨result,hs,hr,hm,reached,ok,finish ok⟩
  · exact False.elim (Bool.noConfusion (of_decide_eq_true pass).2)

end ProtogaLattice.Exec.IVC.Lane.AkitaMiddleCubic
