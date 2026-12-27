import tests.Meta.AxiomAudit
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Files.Direct

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedPrefix Compression.Lib
open AkitaCompressionLinear (sumRange)
open AkitaRecursiveSecondCubic
attribute [local instance] Circuit.fact_nonSquare_v1

namespace W22

private def words (xs : List Nat) := xs.flatMap (wordBytes 8)

-- key30_fresh.aks, d50f700 transcript_instance_descriptor with a single Lagrange claim.
private def descriptor : Bytes :=
  let hash := AkitaCommitmentDigest.sha3_256
  let seed := [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0
  let digests := [0x3515508ef6ca24a8b848b3ddc1aeb3929975ba77907e1b9b8e5955e51ab3eb8e,
    0xe482442365ca665b75bd772a0a44806dd2dcaefa3f4c86eea2919a818ddfe9b7,
    0x25834e349e35c6fd9c3c959eee1c12e93b4d9cca73bfb18a5192f4054bb9422b]
  words [6] ++ (wordBytes 32 Params.v1Modulus).reverse ++ words [1,2,3,64,0,1,4] ++
    hash seed ++ words [0] ++ digests.flatMap (fun n => (wordBytes 32 n).reverse) ++
    words [1,1,22,1,1,0] ++ hash (words [1,22,1])

private def root (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes) :
    Option AkitaRecursiveHandoff.Batch := do
  guard (session.length = 64 ∧ point.length = 22)
  let cm ← CompressedProfile.read DirectFile.w22 commitment
  let (payload,tail) ← AkitaRootPayload.read proof
  let data := (AkitaRootSponge.preamble session descriptor ++
    AkitaCommitmentDigest.digest commitment).toArray
  let start := (List.range (data.size / 8)).foldl
    (fun c i => AkitaOrdinaryChild.Cursor.word c (Keccak.loadLane data (8*i)))
    ⟨Array.replicate 25 0,0⟩
  let cursor := (point.foldl AkitaOrdinaryChild.Cursor.element start).element v
  return ⟨⟨point,v,cm⟩,payload,AkitaOrdinaryChild.payloadState cursor payload,tail⟩

private structure Level where
  response : AkitaRecursiveFold.Level
  switch : AkitaRecursiveSwitch.Shape
  unit : AkitaRecursivePacking.Unit
  ringBits : Nat
  tailBits : Nat
  rank : Nat
  slices : Nat
  support : AkitaBinaryWeight.Support

private def Level.layout (l : Level) : AkitaRecursivePacking.Layout :=
  ⟨l.ringBits - l.tailBits,
    l.tailBits,⟨22,3⟩,l.unit,l.unit⟩

private def Level.first (l : Level) : Nat := l.rank + l.slices + 2

private def Level.linear (l : Level) (matrix : Array Field) (alpha : E) (tau point : List E) : E :=
  let first := l.first
  let s := l.support
  let rows : List AkitaCompressionLinear.Row :=
    [⟨first,s.firstStart,s.firstEnd,6,⟨l.rank+1,l.slices,128⟩⟩,
     ⟨first+1,s.firstStart+8192*l.slices,s.firstEnd+64*22,6,⟨first-1,1,128⟩⟩,
     ⟨first+2,s.secondStart,s.secondEnd,5,⟨first,1,64⟩⟩,
     ⟨first+3,s.secondStart+4096,s.secondEnd+32*22,5,⟨first+1,1,64⟩⟩]
  (rows.map fun r => r.evaluate matrix alpha tau point).sum

open AkitaRecursivePacking in
private def Level.packing (l : Level) (group : AkitaRecursiveFold.Drawn) (alpha : E)
    (tau rho point : List E) : E :=
  let u := l.unit
  let g := l.layout
  let axes := (u.shape g).prepare rho
  let scalar := eqAt tau (l.first+4)
  let consistency := eqAt tau 0
  let select := (AkitaRelationMatrix.selector (point.drop g.tailBits)).get
  let e := sumRange u.liveBlocks fun b =>
    let support := group.supports.toArray[b]?.getD []
    let digits := sumRange 22 fun d => g.opening.weight d * sumRange 2 fun plane =>
      let pos := if g.tailBits = 6 then 2*d+plane else 22*plane+d
      extensionPlane plane * select (u.eStart/2^g.tailBits + 44*b + pos)
    (consistency * supportAt alpha support * mle (point.take g.tailBits) (fun i => alpha^i) +
      scalar * eqAt axes.block b * eqEval axes.tail (point.take g.tailBits)) * digits
  let other := fun t : AkitaRecursivePacking.Part =>
    mle (point.take (t.bits g)) (t.low g axes alpha) *
      u.high g t axes alpha consistency scalar group.supports.toList
        (AkitaRelationMatrix.selector (point.drop (t.bits g))).get
  e + other .quotient + other .packingZ

open AkitaRecursivePacking in
private def Level.matrixWeight (l : Level) (matrix : Array Field) (group : AkitaRecursiveFold.Drawn)
    (alpha : E) (tau point : List E) : E :=
  let u := l.unit
  let dim := 2^l.ringBits
  let width := 2^u.positionBits*u.witness.depth
  let common := mle (point.take 7) (fun i => alpha^i)
  let select := (AkitaRelationMatrix.selector (point.drop 7)).get
  let column := AkitaCompressionLinear.column matrix alpha
  let stride := dim/128
  let window := fun i => sumRange stride fun j => alpha^(128*j)*select (i*stride+j)
  let z := sumRange l.rank fun r => eqAt tau (1+r) * sumRange width fun i =>
    column dim (r*width+i) * sumRange u.foldDepth fun f =>
      -((8:E)^f) * window (i*u.foldDepth+f)
  let eCols := u.liveBlocks*22*2^l.layout.tailBits/64
  let tStart := u.eStart/128 + eCols
  let blockLen := l.rank*stride*22
  let t := sumRange l.slices fun s =>
    let first := u.liveBlocks*s/l.slices
    let last := u.liveBlocks*(s+1)/l.slices
    eqAt tau (l.rank+1+s) * sumRange ((last-first)*blockLen) fun i =>
      column 128 i * select (tStart+first*blockLen+i)
  let e := eqAt tau (l.first-1) * sumRange eCols fun i => column 128 i * select (u.eStart/128+i)
  let structured := (group.supports.toList.zipIdx.map fun (s,i) =>
    supportAt alpha (group.group.ambient s) * sumRange l.rank fun r =>
      eqAt tau (1+r) * sumRange stride fun j => alpha^(128*j) * sumRange 22 fun d =>
        (8:E)^d * select (tStart+(((l.rank*i+r)*stride+j)*22+d))).sum
  let innerQ := u.qStart + 22 * 2 * 2^l.layout.tailBits
  let outerQ := innerQ + 22 * l.rank * dim
  let quot := AkitaRelationMatrix.quotientRows alpha tau select
  let q := quot 1 l.rank innerQ dim + quot (1+l.rank) (l.slices+1) outerQ 128
  common * (z+t+e+structured+q)

private def first : Level :=
  ⟨AkitaRecursiveFold.single 7 .packing64 128 1024, ⟨.outer32,11,23,4⟩,
    ⟨1572864,0,4816896,0,22,5,128,⟨8,8⟩,6⟩,10,6,1,8,⟨4867584,4941312,4944128,4952320⟩⟩

private def second : Level :=
  ⟨AkitaRecursiveFold.single 5 .plain128 38 256, ⟨.outer32,9,21,4⟩,
    ⟨524288,0,1380352,0,23,9,38,⟨1,3⟩,4⟩,8,7,3,2,⟨1411328,1435904,1438720,1446912⟩⟩

private def third : Level :=
  ⟨AkitaRecursiveFold.single 5 .packing64 23 128, ⟨.outer32,8,20,4⟩,
    ⟨262144,0,650752,0,21,9,23,⟨1,3⟩,4⟩,7,6,5,1,⟨673280,689664,692480,700672⟩⟩

theorem packed_geometry :
    [first, second, third].all (fun l =>
      decide (l.unit.Fits l.layout l.switch.tau0Vars (l.first+4) ∧
        l.first+4 < 2^l.switch.tau1Vars ∧
        l.rank * 2^l.unit.positionBits * l.unit.witness.depth * 2^l.ringBits ≤
          112 * AkitaSetupPage.pageSize)) = true := by decide

private abbrev Result := AkitaRecursiveSecondSwitch.Switch × AkitaStageTwoReplay.Checkpoint

private def packed (l : Level) (matrix : Array Field) (b : AkitaRecursiveHandoff.Batch) :
    Option Result := do
  let signed ← AkitaRecursiveFold.read l.response b.cursor b.remaining
  let [group] := signed.draws | none
  guard (l.unit.matches l.layout group b.group.point)
  let sw ← AkitaRecursiveSwitch.read l.switch signed
  let n := l.switch.tau0Vars
  let leaf ← AkitaRecursiveSecondRange.prepare ⟨n,l.tailBits,false⟩ ⟨_,sw⟩
  let rr ← AkitaRecursiveStageOne.readLeaf leaf
  let draws ← AkitaRecursiveSecondRange.draws rr
  let tau := sw.tau1.point
  let claims := Claims.packed b
  let rhs := AkitaRecursiveSecondCubic.rhs (l.first+2) claims sw.alpha tau
  let op := opening (l.first+2) claims tau
  let input := AkitaStageTwoRelation.input draws.batch.challenge rr.rangeImage rhs op
  let c ← AkitaStageTwoReplay.readClaim n (AkitaSumcheckWire.absorbElement draws.batch.state 0 input)
    draws.batch.remaining input
  let mat := l.matrixWeight matrix group sw.alpha tau c.point
  let pack := l.packing group sw.alpha tau b.group.point c.point
  let lin := l.linear matrix sw.alpha tau c.point
  let mask := draws.binary.challenge * l.support.eval rr.point c.point
  guard (c.outputClaim = AkitaStageTwoRelation.output draws.batch.challenge
    (eqEval rr.point c.point) (mat+pack+lin) mask c.witness)
  return (⟨_,sw⟩,c)

private def nextBatch (r : Result) : Option AkitaRecursiveHandoff.Batch := do
  let cm ← AkitaRecursiveHandoff.outer r.1.1.successor r.1.2.payload
  let (payload,tail) ← AkitaRootPayload.read r.2.remaining
  return ⟨⟨r.2.point,r.2.witness,cm⟩,payload,AkitaRecursiveHandoff.batchCursor r.2 payload,tail⟩

private abbrev Outer := Fin 192 → Field
private abbrev Cubic := AkitaStageTwoReplay.Checkpoint

private def reduced (matrix : Array Field) (previous : Result) (cap : Nat) :
    Option (Outer × Cubic) := do
  let c := previous.2
  let cm ← AkitaRecursiveHandoff.outer previous.1.1.successor previous.1.2.payload
  let red ← AkitaRecursiveExtension.readAt 19 5 c.point c.witness c.state c.remaining
  let (payload,rest) ← AkitaRootPayload.read red.remaining
  let cursor := AkitaOrdinaryChild.payloadState red.cursor payload
  let signed ← AkitaRecursiveFold.read (AkitaRecursiveFold.single 4 .selective64 11 64) cursor rest
  let [group] := signed.draws | none
  let sw ← AkitaRecursiveSwitch.read ⟨.outer192,7,18,5⟩ signed
  let range ← AkitaMiddlePhysicalRange.read 6 cap sw
  let input := AkitaEvaluationCubic.inputClaim 14 cm payload red ⟨_,sw⟩ range
  let out ← AkitaStageTwoReplay.readClaim 18 (AkitaSumcheckWire.absorbElement range.batch.state 0 input)
    range.batch.remaining input
  let y := out.point
  let x := range.point
  let tau := sw.tau1.point
  let mat := Trace.matrixAtLayout 6 2 7 10 11 2 ⟨13,5⟩ matrix sw.alpha tau y red.point group.supports.toList
  let packedInner := AkitaTerminalCheck.packPsi fun i => eqAt (red.point.take 5) i.val
  let inner := ∑ i : Fin 64, eqAt (y.take 6) i.val * AkitaTerminalCubicOutput.innerCoefficient packedInner i
  let tr := eqAt tau 16 * red.weight * inner * sumRange 11 fun b =>
    eqAt (red.point.drop 16) b * sumRange 13 fun j => (32:E)^j * eqAt (y.drop 6) (2048+13*b+j)
  let support : AkitaBinaryWeight.Support := ⟨204288,220672,220672,228864⟩
  let mask := range.binary.challenge * support.eval x y
  let rows : List AkitaCompressionLinear.Row :=
    [⟨12,204288,0,6,⟨8,2,64⟩⟩,⟨13,212480,0,6,⟨10,2,64⟩⟩,
     ⟨14,220672,0,5,⟨12,1,64⟩⟩,⟨15,224768,0,5,⟨13,1,64⟩⟩]
  let lin := (rows.map fun r => Trace.compressionRow r matrix sw.alpha tau y).sum
  let phys := AkitaTerminalPhysicalWeight.digitWeight 1024 2 32 range.virtualChallenge
    (x.take 6) (x.drop 6) (y.take 6) (y.drop 6)
  guard (out.outputClaim = AkitaStageTwoRelation.output range.batch.challenge (eqEval x y)
    (mat+tr+lin+phys) mask out.witness)
  return (sw.payload.1,out)

private def raw (cm : Outer) (prev : Cubic) (arity cap : Nat)
    (g : AkitaRecursiveSwitch.Shape)
    (check : AkitaTerminalRawRelation.Prepared → AkitaRecursiveFold.Checkpoint →
      AkitaRecursiveSwitch.Checkpoint g → AkitaTerminalPhysicalRange.RangeOutput → Cubic → Bool) :
    Option (AkitaRecursiveSwitch.Checkpoint g × Cubic) := do
  let p ← AkitaTerminalRawRelation.prepareAt arity cm prev.point prev.witness prev.state prev.remaining
  let response ← AkitaRecursiveFold.read (AkitaRecursiveFold.single 3 .selective64 7 64) p.cursor p.remaining
  let sw ← AkitaRecursiveSwitch.read g response
  let prod ← AkitaRecursiveStageOne.readProduct (AkitaTerminalPhysicalRange.equality sw.tau0.point)
    sw.tau1.continuation.state sw.tau1.remaining
  let leaf ← AkitaTerminalPhysicalRange.readQuartic prod
  let range ← AkitaTerminalPhysicalRange.readDirect leaf cap
  let tau := sw.tau1.point
  let c ← AkitaTerminalHandoff.read range.batch.state range.batch.remaining
    (range.claim (p.fields.relation sw.alpha tau) (p.fields.openingClaim tau))
  guard (check p response sw range c)
  return (sw,c)

private def sharedTail : Nat × Nat := (26,27)

theorem terminal_schedule (s : AkitaOrdinaryChild.Cursor) (bs : Bytes) :
    AkitaRecursiveFold.readAt sharedTail 7 s bs =
      AkitaRecursiveFold.read (AkitaRecursiveFold.single 3 .selective64 5 64) s bs := rfl

-- Akita d50f700 key30_fresh.aks, W22 fold geometries and physical L2 caps.
def replay (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes) :
    Option AkitaTerminalReplay.Entrance := do
  let b ← root session commitment point v proof
  let m ← AkitaMiddleCubic.setupPages 112 AkitaSetupPage.pageSize
  let c ← packed first m b
  let d ← nextBatch c >>= packed second m
  let f ← nextBatch d >>= packed third m
  let (cm,c3) ← reduced m f 370774647
  let matrix ← AkitaTerminalCheck.loadMatrixPages 8 AkitaSetupPage.pageSize
  let (sw4,c4) ← raw cm c3 17 1424196530 AkitaTerminalRawRelation.priorShape
    (AkitaFifthCubic.validate matrix)
  let (sw5,c5) ← raw sw4.payload.1 c4 16 3029804899 AkitaTerminalWitness.lastSwitch
    (fun p s sw range c => decide (AkitaTerminalCubicOutput.expected
      (AkitaTerminalRawMatrix.fixed AkitaSetupPage.pageSize) p s sw range c.point c.witness =
        some c.outputClaim))
  return AkitaTerminalHandoff.entry sharedTail sw5 c5 false

open AkitaTerminalCheck AkitaTerminalReplay

def verify (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes) :
    Option Response := do
  let entry ← replay session commitment point v proof
  AkitaTerminalReplay.verify entry (terminalPlan 16) 0 AkitaSetupPage.pageSize

theorem verify_iff (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes)
    (r : Response) :
    verify session commitment point v proof = some r ↔
    ∃ entry, replay session commitment point v proof = some entry ∧
      finish entry (terminalPlan 16) 0 = true ∧
      ∃ p, eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
        acceptsFrom entry.predecessor p AkitaSetupPage.pageSize r := by
  simp [verify, Option.bind_eq_some_iff, AkitaTerminalReplay.verify_iff]

theorem verified {session commitment : Bytes} {point : List E} {v : E} {proof : Bytes}
    {r : Response} (ok : verify session commitment point v proof = some r) :
    session.length = 64 ∧ point.length = 22 ∧
    (CompressedProfile.read DirectFile.w22 commitment).isSome = true ∧
    r.remaining = [] ∧
    ∃ entry p A zs, replay session commitment point v proof = some entry ∧
      eor entry = some p ∧ readResponse entry.predecessor.row p = some r ∧
      loadMatrix AkitaSetupPage.pageSize = some A ∧ payload r.zPayload = some zs ∧
      normSq zs ≤ normLimit ∧ equations entry.predecessor p A r zs := by
  obtain ⟨entry,run,_,p,reduction,read,accepted⟩ := (verify_iff ..).mp ok
  obtain ⟨_,_,_,_,eof,A,zs,matrix,z,checks⟩ := accepted
  have roots : (root session commitment point v proof).isSome := by
    obtain ⟨b,h,_⟩ := Option.bind_eq_some_iff.mp run
    exact Option.isSome_of_eq_some h
  have shape : session.length = 64 ∧ point.length = 22 ∧
      (CompressedProfile.read DirectFile.w22 commitment).isSome = true := by
    obtain ⟨b,h⟩ := Option.isSome_iff_exists.mp roots
    obtain ⟨_,lengths,rest⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨cm,readCm,_⟩ := Option.bind_eq_some_iff.mp rest
    simp only [guard, Option.ite_none_right_eq_some, pure, failure] at lengths
    exact ⟨lengths.1.1,lengths.1.2,Option.isSome_of_eq_some readCm⟩
  obtain ⟨_,_,_,_,_,norm⟩ := (payload_iff ..).mp z
  exact ⟨shape.1,shape.2.1,shape.2.2,eof,entry,p,A,zs,run,reduction,read,matrix,z,
    norm,checks⟩

end W22

#audit_axioms W22.terminal_schedule
#audit_axioms W22.verify_iff
#audit_axioms W22.verified
#audit_axioms W22.packed_geometry
