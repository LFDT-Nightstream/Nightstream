import ProtogaLattice.Implementation.Compression.Akita.Cubic.MiddleCubic

/-! # Evaluation-trace cubic verification for the key30 middle folds
Akita d50f700, `stages/{stage1,stage2,physical_l2_norm}.rs` and `proof/relation_range_image.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaEvaluationCubic

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

inductive RangeMode where
  | binary
  | quartic
  | binaryPhysical (cap : Nat)
  | quarticPhysical (cap : Nat)

def RangeMode.read (mode : RangeMode) (ringBits : Nat) (sw : AkitaRecursiveSecondSwitch.Switch) :
    Option AkitaMiddlePhysicalRange.Output := do
  let unweighted := fun (point : List E) (image : E) (binary batch : AkitaStageTwoInput.WorkDraw) =>
    (⟨⟨point,image,0,0,batch⟩,⟨binary.challenge,binary.state,binary.remaining⟩⟩ : AkitaMiddlePhysicalRange.Output)
  match mode with
  | .quarticPhysical cap => AkitaMiddlePhysicalRange.read ringBits cap sw.2
  | .quartic =>
    guard (ringBits = 7)
    let r ← AkitaMiddleCubic.readRange sw.2
    return unweighted r.point r.image r.binary r.batch
  | .binary | .binaryPhysical _ =>
    let tau := sw.2.tau0.point
    let eq := tau.drop (tau.length-ringBits) ++ tau.take (tau.length-ringBits)
    let p ← AkitaRecursiveStageOne.readProduct eq sw.2.tau1.continuation.state sw.2.tau1.remaining
    let start := AkitaRecursiveStageOne.LeafStart.batched p
    if let .binaryPhysical cap := mode then
      return ← AkitaMiddlePhysicalRange.finishPhysical 2 cap ⟨start.equality,start.claim,p.gamma,p.state,p.remaining⟩
    let r ← AkitaRecursiveStageOne.readLeaf start
    let draws ← AkitaRecursiveSecondRange.draws r
    return unweighted r.point r.rangeImage draws.binary draws.batch

structure Layout128 where
  rank : Nat
  positionBits : Nat
  blocks : Nat
  foldDigits : Nat
  opening : AkitaStageTwoPacking.Gadget

open Compression.Lib AkitaRecursiveSecondCubic.Trace
open AkitaCompressionLinear (sumRange)

def Layout128.output (l : Layout128) (matrix : Array Field) (red : AkitaRecursiveExtension.Prefix)
    (alpha : E) (tau : List E) (supports : List AkitaRecursiveGroups.Support)
    (range : AkitaMiddlePhysicalRange.Output) (cubic : AkitaStageTwoReplay.Checkpoint) : E :=
  let ⟨rank,posbits,blocks,depth,gadget⟩ := l
  let opDepth := gadget.depth
  let basis : E := 2^gadget.logBasis
  let zcols := depth*2^posbits
  let first := (zcols+(1+rank)*opDepth*blocks)*128
  let y := cubic.point
  let x := range.point
  let trace := eqAt tau (rank+7) * red.weight * mle (y.take 7) (inner red.point) *
    sumRange blocks fun b => eqAt (red.point.drop (7+posbits)) b * sumRange opDepth fun d =>
      basis^d * eqAt (y.drop 7) (zcols+opDepth*b+d)
  let mat := matrixAt rank posbits blocks depth gadget matrix alpha tau y red.point
    supports
  let rows : List AkitaCompressionLinear.Row :=
    [⟨rank+3,first,0,6,⟨rank+1,1,128⟩⟩,⟨rank+4,first+8192,0,6,⟨rank+2,1,128⟩⟩,
     ⟨rank+5,first+16384,0,5,⟨rank+3,1,64⟩⟩,⟨rank+6,first+20480,0,5,⟨rank+4,1,64⟩⟩]
  let lin := (rows.map fun r => compressionRow r matrix alpha tau y).sum
  let phys := if range.virtualChallenge = 0 then 0 else AkitaTerminalPhysicalWeight.digitWeight (2^posbits) depth basis range.virtualChallenge (x.take 7) (x.drop 7) (y.take 7) (y.drop 7)
  let support : AkitaBinaryWeight.Support := ⟨first,first+16384,first+16384,first+24576⟩
  let mask := range.binary.challenge*support.eval x y
  AkitaStageTwoRelation.output range.batch.challenge (eqEval x y) (mat+trace+lin+phys) mask cubic.witness

def inputClaim (firstRow : Nat) (commitment payload : AkitaRootPayload.Payload) (red : AkitaRecursiveExtension.Prefix)
    (sw : AkitaRecursiveSecondSwitch.Switch) (range : AkitaMiddlePhysicalRange.Output) : E :=
  let claim : AkitaRecursiveSecondCubic.Claims := ⟨commitment,payload,red.output⟩
  let tau := sw.2.tau1.point
  let rhs := AkitaRecursiveSecondCubic.rhs firstRow claim sw.2.alpha tau
  let op := AkitaRecursiveSecondCubic.opening firstRow claim tau
  AkitaStageTwoRelation.input range.batch.challenge range.image rhs op + range.physical

structure Checkpoint where
  reduction : AkitaRecursiveExtension.Prefix
  signed : AkitaRecursiveFold.Checkpoint
  switch : AkitaRecursiveSecondSwitch.Switch
  range : AkitaMiddlePhysicalRange.Output
  cubic : AkitaStageTwoReplay.Checkpoint

structure Geometry where
  level : Nat
  ringBits : Nat
  extensionArity : Nat
  setupWords : Nat
  rounds : Nat
  rowBits : Nat
  firstRow : Nat
  route : Nat × Nat → Option RangeMode
  output : Array Field → AkitaRecursiveExtension.Prefix → E → List E → List AkitaRecursiveGroups.Support →
    AkitaMiddlePhysicalRange.Output → AkitaStageTwoReplay.Checkpoint → E

def readCubic (g : Geometry) (row : Nat × Nat) (matrix : Array Field) (prev : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option Checkpoint := do
  let mode ← g.route row
  guard (matrix.size ≥ g.setupWords)
  let red ← AkitaRecursiveExtension.readAt g.extensionArity (g.ringBits-1) c.point c.witness c.state c.remaining
  let (payload,rest) ← AkitaRootPayload.read red.remaining
  let signed ← AkitaRecursiveFold.readAt row g.level (AkitaOrdinaryChild.payloadState red.cursor payload) rest
  let sw ← AkitaRecursiveSwitch.readAt row g.level signed
  guard (sw.2.tau0.point.length = g.rounds ∧ sw.2.tau1.point.length = g.rowBits)
  let range ← mode.read g.ringBits sw
  let commitment ← AkitaRecursiveHandoff.outer prev.1.successor prev.2.payload
  let input := inputClaim g.firstRow commitment payload red sw range
  let tau := sw.2.tau1.point
  let cubic ← AkitaStageTwoReplay.readClaim g.rounds (AkitaSumcheckWire.absorbElement range.batch.state 0 input)
    range.batch.remaining input
  let [group] := signed.draws | none
  guard (cubic.outputClaim = g.output matrix red sw.2.alpha tau (group.supports.toList.map group.group.ambient) range cubic)
  return ⟨red,signed,sw,range,cubic⟩


theorem cubic_checked (g : Geometry) (row : Nat × Nat) (matrix : Array Field) (prev : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) (out : Checkpoint) (accepted : readCubic g row matrix prev c = some out) :
    ∃ (mode : RangeMode), ∃ payload rest commitment group,
      g.route row = some mode ∧ matrix.size ≥ g.setupWords ∧
      AkitaRecursiveExtension.readAt g.extensionArity (g.ringBits-1) c.point c.witness c.state c.remaining = some out.reduction ∧
      AkitaRootPayload.read out.reduction.remaining = some (payload,rest) ∧
      AkitaRecursiveFold.readAt row g.level (AkitaOrdinaryChild.payloadState out.reduction.cursor payload) rest = some out.signed ∧
      AkitaRecursiveSwitch.readAt row g.level out.signed = some out.switch ∧
      (out.switch.2.tau0.point.length = g.rounds ∧ out.switch.2.tau1.point.length = g.rowBits) ∧
      mode.read g.ringBits out.switch = some out.range ∧
      AkitaRecursiveHandoff.outer prev.1.successor prev.2.payload = some commitment ∧
      (let input := inputClaim g.firstRow commitment payload out.reduction out.switch out.range
       AkitaStageTwoReplay.readClaim g.rounds (AkitaSumcheckWire.absorbElement out.range.batch.state 0 input)
         out.range.batch.remaining input = some out.cubic) ∧
      out.signed.draws = [group] ∧ out.cubic.outputClaim = g.output matrix out.reduction out.switch.2.alpha
        out.switch.2.tau1.point (group.supports.toList.map group.group.ambient) out.range out.cubic := by
  obtain ⟨cap,hcap,h⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨_,hsize,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨red,hr,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨payload,rest⟩,hp,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨signed,hf,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨sw,hs,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,hd,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨range,hrange,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨cm,hcm,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨cubic,hc,h⟩ := Option.bind_eq_some_iff.mp h
  split at h <;> try contradiction
  rename_i group hg
  obtain ⟨_,he,done⟩ := Option.bind_eq_some_iff.mp h
  cases done
  refine ⟨cap,payload,rest,cm,group,hcap,?_,hr,hp,hf,hs,?_,hrange,hcm,hc,hg,?_⟩
  · simpa [guard] using hsize
  · simpa [guard] using hd
  · simpa [guard] using he

end ProtogaLattice.Exec.IVC.Lane.AkitaEvaluationCubic
