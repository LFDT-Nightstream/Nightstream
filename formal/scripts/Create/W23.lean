import tests.Meta.AxiomAudit
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Files.Direct

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedPrefix Compression.Lib
open AkitaCompressionLinear (sumRange)
open AkitaRecursiveSecondCubic
attribute [local instance] Circuit.fact_nonSquare_v1

namespace W23

-- key30_fresh.aks, single Lagrange claim with 23 variables, Akita d50f700.
private def descriptor : List UInt8 :=
  let words := fun (xs : List Nat) => xs.flatMap (wordBytes 8)
  let hash := AkitaCommitmentDigest.sha3_256
  let seed := [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0
  let digests := [0xa11b611f4c7aca033467f94d898a64ec3813c90c971558a13187d8f0533577f5,
    0xbe418aefebb1fcaecfa2304d604a1381c4234bba60f18788c707ef3119c4b24f,
    0xaaab0ec82d155031d030bc3917c1cb1d677580244207d0e68ddf67dc7f25647b]
  words [6] ++ (wordBytes 32 Params.v1Modulus).reverse ++ words [1,2,3,64,0,1,4] ++
    hash seed ++ words [0] ++ digests.flatMap (fun n => (wordBytes 32 n).reverse) ++
    words [1,1,23,1,1,0] ++ hash (words [1,23,1])

private def root (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes) :
    Option AkitaRecursiveHandoff.Batch := do
  guard (session.length = 64 ∧ point.length = 23)
  let cm ← CompressedProfile.read DirectFile.w23 commitment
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
  gadget : AkitaStageTwoPacking.Gadget
  rank : Nat
  slices : Nat
  support : AkitaBinaryWeight.Support

private def Level.layout (l : Level) : AkitaRecursivePacking.Layout :=
  ⟨l.ringBits - 7,
    7,l.gadget,l.unit,l.unit⟩

private def Level.first (l : Level) : Nat := l.rank + l.slices + 2

private def Level.linear (l : Level) (matrix : Array Field) (alpha : E) (tau point : List E) : E :=
  let first := l.first
  let s := l.support
  let rows : List AkitaCompressionLinear.Row :=
    [⟨first,s.firstStart,s.firstEnd,6,⟨l.rank+1,l.slices,128⟩⟩,
     ⟨first+1,s.firstStart+8192*l.slices,s.firstEnd+64*l.gadget.depth,6,⟨first-1,1,128⟩⟩,
     ⟨first+2,s.secondStart,s.secondEnd,5,⟨first,1,64⟩⟩,
     ⟨first+3,s.secondStart+4096,s.secondEnd+32*l.gadget.depth,5,⟨first+1,1,64⟩⟩]
  (rows.map fun r => r.evaluateGadget l.gadget.depth (2^l.gadget.logBasis) matrix alpha tau point).sum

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
    let digits := sumRange g.opening.depth fun d => g.opening.weight d * sumRange 2 fun plane =>
      let pos := g.opening.depth*plane+d
      extensionPlane plane * select (u.eStart/2^g.tailBits + 2*g.opening.depth*b + pos)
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
  let depth := l.gadget.depth
  let dim := 2^l.ringBits
  let width := 2^u.positionBits*u.witness.depth
  let common := mle (point.take 7) (fun i => alpha^i)
  let select := (AkitaRelationMatrix.selector (point.drop 7)).get
  let column := AkitaCompressionLinear.column matrix alpha
  let stride := dim/128
  let window := fun i => sumRange stride fun j => alpha^(128*j)*select (i*stride+j)
  let z := sumRange l.rank fun r => eqAt tau (1+r) * sumRange width fun i =>
    column dim (r*width+i) * sumRange u.foldDepth fun f =>
      -(l.gadget.weight f) * window (i*u.foldDepth+f)
  let eCols := u.liveBlocks*depth*2
  let tStart := u.eStart/128 + eCols
  let blockLen := l.rank*stride*depth
  let t := sumRange l.slices fun s =>
    let first := u.liveBlocks*s/l.slices
    let last := u.liveBlocks*(s+1)/l.slices
    eqAt tau (l.rank+1+s) * sumRange ((last-first)*blockLen) fun i =>
      column 128 i * select (tStart+first*blockLen+i)
  let e := eqAt tau (l.first-1) * sumRange eCols fun i => column 128 i * select (u.eStart/128+i)
  let structured := (group.supports.toList.zipIdx.map fun (s,i) =>
    supportAt alpha (group.group.ambient s) * sumRange l.rank fun r =>
      eqAt tau (1+r) * sumRange stride fun j => alpha^(128*j) * sumRange depth fun d =>
        l.gadget.weight d * select (tStart+(((l.rank*i+r)*stride+j)*depth+d))).sum
  let innerQ := u.qStart + depth * 256
  let outerQ := innerQ + depth * l.rank * dim
  let quot := fun (row count start size : Nat) =>
    -(alpha^size+1) * sumRange count fun i => eqAt tau (row+i) * sumRange depth fun k =>
      l.gadget.weight k * sumRange (size/128) fun j =>
        alpha^(128*j) * select (start/128 + (i*depth+k)*(size/128) + j)
  let q := quot 1 l.rank innerQ dim + quot (1+l.rank) (l.slices+1) outerQ 128
  common * (z+t+e+structured+q)

private def first : Level :=
  ⟨AkitaRecursiveFold.single 5 .plain128 64 2048, ⟨.outer32,12,23,4⟩,
    ⟨4718592,0,7962624,0,23,6,64,⟨4,16⟩,9⟩,11,⟨22,3⟩,1,8,⟨8038656,8112384,8115200,8123392⟩⟩

private def second : Level :=
  ⟨AkitaRecursiveFold.single 4 .plain128 31 1024, ⟨.outer32,11,21,4⟩,
    ⟨786432,0,1421312,0,23,8,31,⟨1,3⟩,3⟩,10,⟨16,4⟩,1,2,⟨1447936,1472512,1474560,1482752⟩⟩

theorem packed_geometry :
    [first, second].all (fun l =>
      decide (l.unit.Fits l.layout l.switch.tau0Vars (l.first+4) ∧
        l.first+4 < 2^l.switch.tau1Vars ∧
        l.rank * 2^l.unit.positionBits * l.unit.witness.depth * 2^l.ringBits ≤
          128 * AkitaSetupPage.pageSize)) = true := by decide

private abbrev Result := AkitaRecursiveSecondSwitch.Switch × AkitaStageTwoReplay.Checkpoint

private def packed (l : Level) (matrix : Array Field) (b : AkitaRecursiveHandoff.Batch) :
    Option Result := do
  let signed ← AkitaRecursiveFold.read l.response b.cursor b.remaining
  let [group] := signed.draws | none
  guard (l.unit.matches l.layout group b.group.point)
  let sw ← AkitaRecursiveSwitch.read l.switch signed
  let n := l.switch.tau0Vars
  let leaf ← AkitaRecursiveSecondRange.prepare ⟨n,7,l.gadget.logBasis == 4⟩ ⟨_,sw⟩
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

private def sharedTail : Nat × Nat := (26,27)

theorem terminal_schedule (s : AkitaOrdinaryChild.Cursor) (bs : Bytes) :
    AkitaRecursiveFold.readAt sharedTail 7 s bs =
      AkitaRecursiveFold.read (AkitaRecursiveFold.single 3 .selective64 5 64) s bs := rfl

-- key30_fresh.aks, W23 shares levels three through seven with key30 row (26,27).
def replay (session commitment : Bytes) (point : List E) (v : E) (proof : Bytes) :
    Option AkitaTerminalReplay.Entrance := do
  let b ← root session commitment point v proof
  let budget := AkitaSetupPage.pageSize
  let m ← AkitaMiddleCubic.setupPages 128 budget
  let c ← packed first m b
  let d ← nextBatch c >>= packed second m
  let next ← preparePackedNext sharedTail d.1 d.2
  let signed ← AkitaRecursiveFold.readAt sharedTail 3 next.cursor next.remaining
  let (cm,third) ← AkitaMiddleCubic.readThird sharedTail m next signed
  let (s4,fourth) ← AkitaMiddleCubic.readFourth sharedTail m cm third
  let (s5,fifth) ← AkitaFifthCubic.read sharedTail s4 fourth budget
  let prior ← AkitaRecursiveSwitch.read AkitaTerminalRawRelation.priorShape s5
  let p ← AkitaTerminalRawRelation.prepare prior.payload.1 fifth.point fifth.witness fifth.state fifth.remaining
  let r ← AkitaRecursiveFold.readAt sharedTail 6 p.cursor p.remaining
  let sw ← AkitaRecursiveSwitch.read AkitaTerminalWitness.lastSwitch r
  let range ← AkitaTerminalPhysicalRange.read sharedTail sw
  let out ← AkitaTerminalHandoff.read range.batch.state range.batch.remaining
    (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point))
  guard (AkitaTerminalCubicOutput.expected (AkitaTerminalRawMatrix.fixed budget) p r sw range
    out.point out.witness = some out.outputClaim)
  return AkitaTerminalHandoff.entry sharedTail sw out false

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
    session.length = 64 ∧ point.length = 23 ∧
    (CompressedProfile.read DirectFile.w23 commitment).isSome = true ∧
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
  have shape : session.length = 64 ∧ point.length = 23 ∧
      (CompressedProfile.read DirectFile.w23 commitment).isSome = true := by
    obtain ⟨b,h⟩ := Option.isSome_iff_exists.mp roots
    obtain ⟨_,lengths,rest⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨cm,readCm,_⟩ := Option.bind_eq_some_iff.mp rest
    simp only [guard, Option.ite_none_right_eq_some, pure, failure] at lengths
    exact ⟨lengths.1.1,lengths.1.2,Option.isSome_of_eq_some readCm⟩
  obtain ⟨_,_,_,_,_,norm⟩ := (payload_iff ..).mp z
  exact ⟨shape.1,shape.2.1,shape.2.2,eof,entry,p,A,zs,run,reduction,read,matrix,z,
    norm,checks⟩

end W23

#audit_axioms W23.terminal_schedule
#audit_axioms W23.verify_iff
#audit_axioms W23.verified
#audit_axioms W23.packed_geometry
