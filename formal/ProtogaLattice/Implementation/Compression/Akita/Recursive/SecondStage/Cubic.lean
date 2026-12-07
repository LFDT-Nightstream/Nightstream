import ProtogaLattice.Implementation.Compression.Akita.Recursive.SecondStage.Range

/-!
# Public input and transcript of the second recursive cubic sumcheck

Akita d50f700, `proof/relation.rs::assemble_compressed_relation_rhs`,
`stages/opening_semantics.rs::prepare_opening_semantics`, and
`stages/stage2.rs::replay_stage2`. The singleton gives two nonzero compressed
RHS rows and its scalar-opening row. EvaluationTrace uses the reduced claim
on the scalar row. Its transparent reduction factor belongs to the terminal
linear weight, which also uses the matrix and compression evaluations.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondCubic

open Circuit CompressedArgument CompressedPrefix Compression.Lib Compression.Algebra

attribute [local instance] fact_nonSquare_v1

structure Claims where
  commitment : AkitaRootPayload.Payload
  openingPayload : AkitaRootPayload.Payload
  target : E

def Claims.packed (b : AkitaRecursiveHandoff.Batch) : Claims :=
  ⟨b.group.commitment,b.openingPayload,b.group.claim⟩

def Claims.trace (b : AkitaRecursiveExtension.Batch) : Claims :=
  ⟨b.commitment,b.openingPayload,b.reduction.output⟩

def rowStart (row : ℕ × ℕ) : Option ℕ :=
  match row with
  | (26,27) | (27,28) | (28,29) | (29,29) | (29,30) => some 11
  | (30,30) => some 10
  | _ => none

def rhs (start : ℕ) (claim : Claims) (alpha : E) (tau : List E) : E :=
  eqAt tau start * value 32 alpha (AkitaRecursiveRelation.coefficient claim.commitment) +
    eqAt tau (start+1) * value 32 alpha (AkitaRecursiveRelation.coefficient claim.openingPayload)

def opening (start : ℕ) (claim : Claims) (tau : List E) : E :=
  eqAt tau (start+2) * claim.target

def input (row : ℕ × ℕ) (claim : Claims) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) :
    Option AkitaStageTwoInput.Checkpoint := do
  let start ← rowStart row
  let tau := sw.2.tau1.point
  guard (start+2 < 2^tau.length)
  let op := opening start claim tau
  let total := AkitaStageTwoRelation.input draws.batch.challenge range.rangeImage (rhs start claim sw.2.alpha tau) op
  return ⟨draws.binary,draws.batch,op,total,AkitaStageOne.absorbElement draws.batch.state 0 total⟩

theorem input_iff (row : ℕ × ℕ) (claim : Claims) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws)
    (out : AkitaStageTwoInput.Checkpoint) :
    input row claim sw range draws = some out ↔
    ∃ start, rowStart row = some start ∧ start+2 < 2^sw.2.tau1.point.length ∧
      out.binary = draws.binary ∧ out.batch = draws.batch ∧
      out.openingClaim = opening start claim sw.2.tau1.point ∧
      out.inputClaim = AkitaStageTwoRelation.input draws.batch.challenge range.rangeImage
        (rhs start claim sw.2.alpha sw.2.tau1.point) out.openingClaim ∧
      out.state = AkitaStageOne.absorbElement draws.batch.state 0 out.inputClaim := by
  rcases out with ⟨binary,batch,op,total,state⟩
  dsimp only
  constructor
  · intro accepted
    obtain ⟨start,selected,test⟩ := Option.bind_eq_some_iff.mp accepted
    obtain ⟨_,fits,next⟩ := Option.bind_eq_some_iff.mp test
    have bound : start+2 < 2^sw.2.tau1.point.length := by by_contra h; simp [guard,h] at fits
    cases next
    exact ⟨start,selected,bound,rfl,rfl,rfl,rfl,rfl⟩
  · rintro ⟨start,selected,bound,rfl,rfl,rfl,rfl,rfl⟩
    simp [input,selected,bound]

def read (rounds : ℕ) (in_ : AkitaStageTwoInput.Checkpoint) : Option AkitaStageTwoReplay.Checkpoint :=
  AkitaStageTwoReplay.readClaim rounds in_.state in_.remaining in_.inputClaim

theorem read_iff (rounds : ℕ) (in_ : AkitaStageTwoInput.Checkpoint) (out : AkitaStageTwoReplay.Checkpoint) :
    read rounds in_ = some out ↔
      AkitaStageTwoReplay.readRounds rounds true in_.state in_.remaining = some out.trace ∧
      out.trace.remaining = element.encode out.witness ++ out.remaining ∧
      AkitaStageTwoRounds.finish out.steps in_.inputClaim = out.outputClaim ∧
      AkitaSumcheckWire.absorbElement out.trace.state 0 out.witness = out.state :=
  AkitaStageTwoReplay.readClaim_iff ..

def replay (row : ℕ × ℕ) (claim : Claims) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) :
    Option (AkitaStageTwoInput.Checkpoint × AkitaStageTwoReplay.Checkpoint) := do
  let g ← AkitaRecursiveSecondRange.shape row
  let c ← input row claim sw range draws
  return (c, ← read g.rounds c)

def supports : List ((ℕ × ℕ) × AkitaBinaryWeight.Support) :=
  [((26,27),⟨1421312,1437696,1439744,1447936⟩),
   ((27,28),⟨1435648,1452032,1454080,1462272⟩),
   ((28,29),⟨2532608,2548992,2551808,2560000⟩),
   ((29,29),⟨2552320,2568704,2571520,2579712⟩),
   ((29,30),⟨1636352,1652736,1654784,1662976⟩),
   ((30,30),⟨1536000,1552384,1552384,1560576⟩)]

theorem registered_supports : supports.map Prod.fst = CompressedSchedule.rows ∧
    supports.all (fun (row,s) => (AkitaRecursiveSecondRange.shape row).any fun g =>
      decide (s.firstStart < s.firstEnd ∧ s.firstEnd ≤ s.secondStart ∧
        s.secondStart < s.secondEnd ∧ s.secondEnd ≤ 2^g.rounds)) := by decide

def binary (row : ℕ × ℕ) (gamma : E) (x y : List E) : Option E := do
  let g ← AkitaRecursiveSecondRange.shape row
  let s ← supports.lookup row
  guard (x.length = g.rounds ∧ y.length = g.rounds)
  return gamma * s.eval x y

theorem binary_iff (row : ℕ × ℕ) (gamma : E) (x y : List E) (b : E) :
    binary row gamma x y = some b ↔ ∃ r s, AkitaRecursiveSecondRange.shape row = some r ∧
      supports.lookup row = some s ∧ x.length = r.rounds ∧ y.length = r.rounds ∧
      b = gamma * ((∑ i ∈ Finset.Ico s.firstStart s.firstEnd, AkitaBinaryWeight.joint x y i) +
        (∑ i ∈ Finset.Ico s.secondStart s.secondEnd, AkitaBinaryWeight.joint x y i)) := by
  have ordered (r s) (hr : AkitaRecursiveSecondRange.shape row = some r) (hs : supports.lookup row = some s) :
      s.firstStart ≤ s.firstEnd ∧ s.secondStart ≤ s.secondEnd := by
    obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp hs
    have mem : (row,s) ∈ supports := by rw [eq]; simp
    have h := List.all_eq_true.mp registered_supports.2 (row,s) mem
    dsimp only at h
    rw [hr,Option.any_some,decide_eq_true_eq] at h
    exact ⟨h.1.le,h.2.2.1.le⟩
  constructor
  · intro h
    obtain ⟨r,hr,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨s,hs,h⟩ := Option.bind_eq_some_iff.mp h
    by_cases dims : x.length = r.rounds ∧ y.length = r.rounds
    · obtain ⟨a,z⟩ := ordered r s hr hs
      exact ⟨r,s,hr,hs,dims.1,dims.2,by simpa [guard,dims,s.eval_eq x y (dims.1.trans dims.2.symm) a z] using h.symm⟩
    · simp [guard,dims] at h
  · rintro ⟨r,s,hr,hs,lx,ly,rfl⟩
    obtain ⟨a,z⟩ := ordered r s hr hs
    simp [binary,hr,hs,lx,ly,s.eval_eq x y (lx.trans ly.symm) a z]

def packedNextArity : ℕ × ℕ → Option ℕ
  | (26,27) | (27,28) => some 21
  | _ => none

def preparePackedNext (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option AkitaRecursiveHandoff.Batch := do
  guard (packedNextArity row = some c.point.length)
  let commitment ← AkitaRecursiveHandoff.outer sw.1.successor sw.2.payload
  let (payload,tail) ← AkitaRootPayload.read c.remaining
  return ⟨⟨c.point,c.witness,commitment⟩,payload,AkitaRecursiveHandoff.batchCursor c payload,tail⟩

theorem preparePackedNext_iff (row : ℕ × ℕ) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) (b : AkitaRecursiveHandoff.Batch) :
    preparePackedNext row sw c = some b ↔
      packedNextArity row = some c.point.length ∧
      AkitaRecursiveHandoff.outer sw.1.successor sw.2.payload = some b.group.commitment ∧
      b.group.point = c.point ∧ b.group.claim = c.witness ∧
      c.remaining = CompressedProfile.coefficients.encode b.openingPayload ++ b.remaining ∧
      AkitaRecursiveHandoff.batchCursor c b.openingPayload = b.cursor := by
  rcases b with ⟨⟨point,w,cm⟩,payload,cursor,tail⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,fit,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,outer,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,parsed,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : packedNextArity row = some c.point.length := by by_contra h; simp [guard,h] at fit
    exact ⟨size,outer,rfl,rfl,(AkitaRootPayload.read_iff ..).mp parsed,rfl⟩
  · rintro ⟨fit,cm,rfl,rfl,bytes,rfl⟩
    simp [preparePackedNext,fit,cm,(AkitaRootPayload.read_iff ..).mpr bytes]

namespace Packed

open AkitaRecursivePacking
open AkitaCompressionLinear (sumRange)

def layout (row : ℕ × ℕ) : Option (Layout × AkitaRecursivePacking.Unit) := do
  let u ← match row with
    | (26,27) => some ⟨786432,0,1402880,0,24,11,43,⟨1,4⟩,3⟩
    | (27,28) => some ⟨786432,0,1417216,0,24,11,44,⟨1,4⟩,3⟩
    | (28,29) => some ⟨1048576,0,2507264,0,25,11,74,⟨1,3⟩,4⟩
    | (29,29) => some ⟨1048576,0,2526976,0,25,11,75,⟨1,3⟩,4⟩
    | (29,30) => some ⟨786432,0,1617920,0,24,11,58,⟨1,4⟩,3⟩
    | _ => none
  let opening := if u.witness.logBasis = 4 then ⟨16,4⟩ else ⟨22,3⟩
  return (⟨1,6,opening,u,u⟩,u)

/-- Akita d50f700 `WitnessUnitLayout::e_coefficient_index`: both 64-word
extension planes share one 128-word opening role at this level. -/
def eDigits (g : Layout) (u : AkitaRecursivePacking.Unit) (select : ℕ → E) (block : ℕ) : E :=
  sumRange g.opening.depth fun digit => g.opening.weight digit * sumRange 2 fun plane =>
    extensionPlane plane * select (u.eStart/64+2*(block*g.opening.depth+digit)+plane)

def ownE (g : Layout) (u : AkitaRecursivePacking.Unit) (axes : AkitaCoefficientPacking.Axes)
    (alpha consistency scalar : E) (point : List E) (supports : List AkitaRecursiveGroups.Support) : E :=
  let low := point.take 6
  let select := eqAt (point.drop 6)
  let alphaWeight := mle low (fun i => alpha^i)
  let openingWeight := eqEval axes.tail low
  sumRange u.liveBlocks fun block =>
    let support := (supports[block]?).getD []
    let coefficient := consistency * supportAt alpha support * alphaWeight +
      scalar * eqAt axes.block block * openingWeight
    coefficient * eDigits g u select block

def openingWeightAt (g : Layout) (u : AkitaRecursivePacking.Unit) (first : Nat) (b : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let [group] := signed.draws | none
  guard (u.matches g group b.group.point)
  guard (c.point.length = sw.1.tau0Vars ∧ sw.2.tau1.point.length = sw.1.tau1Vars ∧
    g.packBits+g.tailBits ≤ c.point.length)
  let tau := sw.2.tau1.point
  let scalar := eqAt tau (first+2)
  let consistency := eqAt tau u.consistencyRow
  let axes := (u.shape g).prepare b.group.point
  let alpha := sw.2.alpha
  let tail := fun t : AkitaRecursivePacking.Part =>
    mle (c.point.take (t.bits g)) (t.low g axes alpha) *
      u.high g t axes alpha consistency scalar group.supports.toList (eqAt (c.point.drop (t.bits g)))
  return ownE g u axes alpha consistency scalar c.point group.supports.toList + tail .quotient + tail .packingZ

def openingWeight (row : ℕ × ℕ) (b : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let (g,u) ← layout row
  let first ← rowStart row
  openingWeightAt g u first b signed sw c

def matrixWeightAt (g : Layout) (u : AkitaRecursivePacking.Unit) (rank width : Nat) (matrix : Array Field) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let [group] := signed.draws | none
  guard (matrix.size ≥ rank*width*128 ∧ c.point.length = sw.1.tau0Vars ∧
    sw.2.tau1.point.length = 4 ∧ group.group.count = u.liveBlocks)
  let alpha := sw.2.alpha
  let tau := sw.2.tau1.point
  let select := (AkitaRelationMatrix.selector (c.point.drop 6)).get
  let window := fun address => select (address/64)+alpha^64*select (address/64+1)
  let common := mle (c.point.take 6) (fun i => alpha^i)
  let depth := g.opening.depth
  let tStart := u.eStart+u.liveBlocks*depth*128
  let column := AkitaCompressionLinear.column matrix alpha 128
  let z := sumRange rank fun r => eqAt tau (1+r) * sumRange width fun i =>
    column (r*width+i) * sumRange u.foldDepth fun f =>
      -(g.opening.weight f) * window ((i*u.foldDepth+f)*128)
  let t := eqAt tau (rank+1) * sumRange (u.liveBlocks*rank*depth) fun i =>
    column i * window (tStart+128*i)
  let e := eqAt tau (rank+2) * sumRange (u.liveBlocks*depth) fun i =>
    column i * window (u.eStart+128*i)
  let structured := (group.supports.toList.zipIdx.map fun (s,i) =>
    supportAt alpha (group.group.ambient s) * sumRange rank fun r =>
      eqAt tau (1+r) * sumRange depth fun d =>
        g.opening.weight d * window (tStart+((rank*i+r)*depth+d)*128)).sum
  let q := -(alpha^128+1) * sumRange (rank+2) fun i => eqAt tau (1+i) * sumRange depth fun d =>
    g.opening.weight d * window (u.qStart+((i+1)*depth+d)*128)
  return common*(z+t+e+structured+q)

def matrixWeight (row : ℕ × ℕ) (matrix : Array Field) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let (g,u) ← layout row
  matrixWeightAt g u 6 2048 matrix signed sw c

def compressionWeightAt (g : Layout) (s : AkitaBinaryWeight.Support) (first : Nat) (matrix : Array Field) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  guard (matrix.size ≥ 8192 ∧ c.point.length = sw.1.tau0Vars ∧ sw.2.tau1.point.length = 4)
  let depth := g.opening.depth
  let rows : List AkitaCompressionLinear.Row :=
    [⟨first,s.firstStart,s.firstEnd,6,⟨first-2,1,128⟩⟩,
     ⟨first+1,s.firstStart+8192,s.firstEnd+64*depth,6,⟨first-1,1,128⟩⟩,
     ⟨first+2,s.secondStart,s.secondEnd,5,⟨first,1,64⟩⟩,
     ⟨first+3,s.secondStart+4096,s.secondEnd+32*depth,5,⟨first+1,1,64⟩⟩]
  return (rows.map fun r => r.evaluateGadget depth (2^g.opening.logBasis) matrix sw.2.alpha sw.2.tau1.point c.point).sum

def compressionWeight (row : ℕ × ℕ) (matrix : Array Field) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let (g,_) ← layout row
  let s ← supports.lookup row
  compressionWeightAt g s 9 matrix sw c

end Packed

namespace Trace

open AkitaCompressionLinear (sumRange)

/-- Akita d50f700 `field_reduction.rs::psi_embed` in dimension 128 and claim degree 2. -/
def embedded (weights : List E) (i : ℕ) : Field :=
  (weights.zipIdx.map fun (w,j) =>
    let shift := if j < 32 then j else j+32
    (if i = shift then w.re else 0) + (if i = shift+32 then w.im else 0) +
      if j < 32 then (if i = shift+96 then -w.im else 0) else (if i = shift-32 then w.im else 0)).sum

def conjugate (table : ℕ → Field) (i : ℕ) : Field :=
  if i = 0 then table 0 else -table (128-i)

def shiftCoeff (table : ℕ → Field) (shift target : ℕ) : Field :=
  if shift ≤ target then table (target-shift) else -table (128+target-shift)

/-- Akita d50f700 `trace_open_ring_row` on the unit ring. -/
def inner (opening : List E) : ℕ → E :=
  let weights := (List.range 64).map (eqAt (opening.take 6))
  let table := conjugate (embedded weights)
  fun i => ⟨shiftCoeff table i 0, (shiftCoeff table i 32 - shiftCoeff table i 96) * Fin.ofNat _ ((Params.v1Modulus+1)/2)⟩

def unscaled (opening point : List E) : E :=
  let lower := point.take 7
  let higher := point.drop 7
  let blockPoint := opening.drop 18
  let digit : AkitaStageTwoPacking.Gadget := ⟨16,4⟩
  mle lower (inner opening) * sumRange 61 fun block =>
    eqAt blockPoint block * sumRange digit.depth fun j =>
      digit.weight j * eqAt higher (786432/128+16*block+j)

/-- The singleton evaluation-trace contribution includes both the
relation-row weight and the factor from its checked extension reduction. -/
def openingWeight (b : AkitaRecursiveExtension.Batch) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let p := b.reduction.point
  guard (p.length = 24 ∧ p[6]? = some 0 ∧ c.point.length = 21 ∧ sw.2.tau1.point.length = 4)
  return eqAt sw.2.tau1.point 12 * b.reduction.weight * unscaled p c.point


def evalCoefficients (alpha : E) (weights : List E) : E :=
  weights.foldr (fun k acc => k + alpha*acc) 0

/-- Akita d50f700 `ring/residue.rs::ResidueKernelPoint::field_kernel`. -/
def residue (alpha : E) (weights : List E) : Array E :=
  let wrap := alpha^weights.length+1
  (weights.reverse.dropLast.scanl (fun prev last => alpha*prev-wrap*last)
    (evalCoefficients alpha weights)).toArray

def lowFunctional (alpha : E) (point : List E) : Array E :=
  residue alpha ((List.range (2^point.length)).map (eqAt point))

def matrixColumn (matrix : Array Field) (d c : ℕ) (functional : Array E) : E :=
  sumRange d fun j => functional[j]?.getD 0 * ⟨matrix[c*d+j]?.getD 0,0⟩

def compressionRow (r : AkitaCompressionLinear.Row) (matrix : Array Field) (alpha : E)
    (tau point : List E) : E :=
  let d := r.dimension
  let low := point.take r.ringBits
  let select := eqAt (point.drop r.ringBits)
  let functional := lowFunctional alpha low
  let maps := sumRange r.columns fun j => matrixColumn matrix d j functional * select (r.first/d+j)
  let recompose := sumRange r.source.count fun j => eqAt tau (r.source.firstRow+j) *
    sumRange 64 fun bit => (2:E)^bit * sumRange (r.source.dimension/d) fun k =>
      alpha^(k*d)*select ((r.first + bit*r.source.width + j*r.source.dimension)/d+k)
  eqAt tau r.index * maps - mle low (fun j => alpha^j) * recompose

def compression (matrix : Array Field) (alpha : E) (tau point : List E) : E :=
  let rows : List AkitaCompressionLinear.Row :=
    [⟨8,1536000,0,6,⟨6,1,128⟩⟩,⟨9,1544192,0,6,⟨7,1,128⟩⟩,
     ⟨10,1552384,0,5,⟨8,1,64⟩⟩,⟨11,1556480,0,5,⟨9,1,64⟩⟩]
  (rows.map fun r => compressionRow r matrix alpha tau point).sum

def compressionWeight (matrix : Array Field) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  guard (matrix.size ≥ 8192 ∧ c.point.length = 21 ∧ sw.2.tau1.point.length = 4)
  return compression matrix sw.2.alpha sw.2.tau1.point c.point


def structuredChallenge (functional : Array E) (support : AkitaRecursiveGroups.Support) : E :=
  (support.map fun (i,c) =>
    (if c < 0 then -(c.natAbs:E) else (c.natAbs:E))*functional[i]?.getD 0).sum

def matrixAtLayout (ringBits mapRows rank positionBits blocks foldDepth : Nat) (gadget : AkitaStageTwoPacking.Gadget)
    (matrix : Array Field) (alpha : E) (tau point opening : List E)
    (supports : List AkitaRecursiveGroups.Support) : E :=
  let functional := lowFunctional alpha (point.take ringBits)
  let select := (AkitaRelationMatrix.selector (point.drop ringBits)).get
  let dim := 2^ringBits
  let width := 2^positionBits
  let eStart := width*foldDepth
  let eColumns := blocks*gadget.depth
  let tStart := eStart+eColumns
  let d := fun i => matrixColumn matrix dim i functional
  let z := sumRange rank fun r => eqAt tau (1+r) * sumRange width fun i =>
    d (r*width+i) * sumRange foldDepth fun f => -gadget.weight f * select (foldDepth*i+f)
  let t := sumRange mapRows fun r => eqAt tau (rank+1+r) * sumRange (rank*eColumns) fun i =>
    d (r*rank*eColumns+i) * select (tStart+i)
  let e := sumRange mapRows fun r => eqAt tau (rank+1+mapRows+r) * sumRange eColumns fun i =>
    d (r*eColumns+i) * select (eStart+i)
  let structured := (supports.zipIdx.map fun (s,i) =>
    structuredChallenge functional s * sumRange gadget.depth fun j =>
      gadget.weight j*(eqAt tau 0*select (eStart+i*gadget.depth+j) +
        sumRange rank fun r => eqAt tau (1+r)*select (tStart+(rank*i+r)*gadget.depth+j))).sum
  let position := (opening.drop ringBits).take positionBits
  let openingZ := eqAt tau 0 * sumRange width fun i =>
    let w := eqAt position i
    (⟨w.re,0⟩*functional[0]?.getD 0 + ⟨w.im,0⟩*(functional[dim/4]?.getD 0-functional[3*(dim/4)]?.getD 0))
      * sumRange foldDepth (fun f => -gadget.weight f * select (foldDepth*i+f))
  z+t+e+structured+openingZ

abbrev matrixAt := matrixAtLayout 7 1

def matrixEval (matrix : Array Field) (alpha : E) (tau point opening : List E)
    (supports : List AkitaRecursiveGroups.Support) : E :=
  matrixAt 5 11 61 3 ⟨16,4⟩ matrix alpha tau point opening supports

def matrixWeight (matrix : Array Field) (b : AkitaRecursiveExtension.Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (c : AkitaStageTwoReplay.Checkpoint) : Option E := do
  let [group] := signed.draws | none
  let p := b.reduction.point
  guard (matrix.size ≥ 5*2048*128 ∧ p.length = 24 ∧ p[6]? = some 0 ∧ c.point.length = 21 ∧
    sw.2.tau1.point.length = 4 ∧ group.group.count = 61 ∧ group.group.ambientDimension = 128)
  return matrixEval matrix sw.2.alpha sw.2.tau1.point c.point p (group.supports.toList.map group.group.ambient)

end Trace

structure TerminalWeights where
  matrix : E
  compression : E
  opening : E

def checkTerminal (row : ℕ × ℕ) (weights : TerminalWeights) (range : AkitaRecursiveStageOne.Checkpoint)
    (draws : AkitaRecursiveSecondRange.Draws) (c : AkitaStageTwoReplay.Checkpoint) : Bool :=
  (binary row draws.binary.challenge range.point c.point).any fun binary =>
    decide (c.outputClaim = AkitaStageTwoRelation.output draws.batch.challenge (eqEval range.point c.point)
      (weights.matrix+weights.compression+weights.opening) binary c.witness)

theorem checkTerminal_iff (row : ℕ × ℕ) (weights : TerminalWeights) (range : AkitaRecursiveStageOne.Checkpoint)
    (draws : AkitaRecursiveSecondRange.Draws) (c : AkitaStageTwoReplay.Checkpoint) :
    checkTerminal row weights range draws c = true ↔
    ∃ b, binary row draws.binary.challenge range.point c.point = some b ∧
      c.outputClaim = AkitaStageTwoRelation.output draws.batch.challenge (eqEval range.point c.point)
        (weights.matrix+weights.compression+weights.opening) b c.witness := by
  unfold checkTerminal
  cases binary row draws.binary.challenge range.point c.point <;> simp


abbrev Resolved := AkitaStageTwoInput.Checkpoint × AkitaStageTwoReplay.Checkpoint × TerminalWeights

def packedWeights (row : ℕ × ℕ) (matrix : Array Field) (b : AkitaRecursiveHandoff.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option TerminalWeights := do
  return ⟨← Packed.matrixWeight row matrix signed sw c, ← Packed.compressionWeight row matrix sw c,
    ← Packed.openingWeight row b signed sw c⟩

def traceWeights (matrix : Array Field) (b : AkitaRecursiveExtension.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (c : AkitaStageTwoReplay.Checkpoint) : Option TerminalWeights := do
  return ⟨← Trace.matrixWeight matrix b signed sw c, ← Trace.compressionWeight matrix sw c,
    ← Trace.openingWeight b sw c⟩

def check (row : ℕ × ℕ) (claim : Claims) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws)
    (weight : AkitaStageTwoReplay.Checkpoint → Option TerminalWeights) : Option Resolved := do
  let (in_, c) ← replay row claim sw range draws
  let w ← weight c
  guard (checkTerminal row w range draws c)
  return (in_,c,w)

theorem check_iff (row : ℕ × ℕ) (claim : Claims) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws)
    (weight : AkitaStageTwoReplay.Checkpoint → Option TerminalWeights) (out : Resolved) :
    check row claim sw range draws weight = some out ↔
      replay row claim sw range draws = some (out.1,out.2.1) ∧
      weight out.2.1 = some out.2.2 ∧ checkTerminal row out.2.2 range draws out.2.1 = true := by
  rcases out with ⟨in_,c,w⟩
  constructor
  · intro h
    obtain ⟨⟨_,_⟩,parsed,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,hw,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,pass,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    refine ⟨parsed,hw,?_⟩
    by_contra bad
    simp [guard,bad] at pass
  · rintro ⟨parsed,hw,pass⟩
    simp [check,parsed,hw,guard,pass]

def checkedPacked (matrix : Array Field) (row : ℕ × ℕ) (b : AkitaRecursiveHandoff.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) : Option Resolved :=
  check row (.packed b) sw range draws (packedWeights row matrix b signed sw)

def checkedTrace (matrix : Array Field) (b : AkitaRecursiveExtension.Batch)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (range : AkitaRecursiveStageOne.Checkpoint) (draws : AkitaRecursiveSecondRange.Draws) : Option Resolved :=
  check (30,30) (.trace b) sw range draws (traceWeights matrix b signed sw)

abbrev OrdinaryNext := AkitaRecursiveSecondRange.OrdinaryNext
abbrev ExtensionNext := AkitaRecursiveSecondRange.ExtensionNext

abbrev PackedNext := CompressedTranscript.Key → (ℕ × ℕ) → AkitaRecursiveSecondSwitch.Switch →
  AkitaStageTwoReplay.Checkpoint → Bool
abbrev TraceNext := CompressedTranscript.Key → AkitaRecursiveSecondSwitch.Switch →
  AkitaStageTwoReplay.Checkpoint → Bool

def ordinary (next : PackedNext) : OrdinaryNext :=
  fun key row batch signed sw r d =>
    ((AkitaRecursiveMatrixSetup.derive 4096).bind fun matrix =>
      (checkedPacked matrix row batch signed sw r d).map fun out => next key row sw out.2.1).getD false

def extension (next : TraceNext) : ExtensionNext :=
  fun key batch signed sw r d =>
    ((AkitaRecursiveMatrixSetup.derive 4096).bind fun matrix =>
      (checkedTrace matrix batch signed sw r d).map fun out => next key sw out.2.1).getD false

theorem ordinary_iff (next : PackedNext) (key : CompressedTranscript.Key) (row : ℕ × ℕ)
    (batch : AkitaRecursiveHandoff.Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (r : AkitaRecursiveStageOne.Checkpoint)
    (d : AkitaRecursiveSecondRange.Draws) :
    ordinary next key row batch signed sw r d = true ↔ ∃ matrix out,
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      checkedPacked matrix row batch signed sw r d = some out ∧ next key row sw out.2.1 = true := by
  unfold ordinary
  cases AkitaRecursiveMatrixSetup.derive 4096 with
  | none => simp
  | some matrix =>
    cases hp : checkedPacked matrix row batch signed sw r d <;> simp [hp]
    rename_i out
    rcases out with ⟨_,_,_⟩
    simp

theorem extension_iff (next : TraceNext) (key : CompressedTranscript.Key)
    (batch : AkitaRecursiveExtension.Batch) (signed : AkitaRecursiveFold.Checkpoint)
    (sw : AkitaRecursiveSecondSwitch.Switch) (r : AkitaRecursiveStageOne.Checkpoint)
    (d : AkitaRecursiveSecondRange.Draws) :
    extension next key batch signed sw r d = true ↔ ∃ matrix out,
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      checkedTrace matrix batch signed sw r d = some out ∧ next key sw out.2.1 = true := by
  unfold extension
  cases AkitaRecursiveMatrixSetup.derive 4096 with
  | none => simp
  | some matrix =>
    cases hp : checkedTrace matrix batch signed sw r d <;> simp [hp]
    rename_i out
    rcases out with ⟨_,_,_⟩
    simp

def verify
    (regular : PackedNext) (trace : TraceNext) :
    CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveSecondRange.verify (ordinary regular) (extension trace)



def FileReplay (regular : PackedNext) (trace : TraceNext) (key : CompressedTranscript.Key)
    (row : ℕ × ℕ) (session : Bytes) (requests : Fin 3 → OpeningRequest) (proof : Bytes)
    (signed : AkitaRecursiveFold.Checkpoint) (sw : AkitaRecursiveSecondSwitch.Switch)
    (r : AkitaRecursiveStageOne.Checkpoint) (d : AkitaRecursiveSecondRange.Draws)
    (matrix : Array Field) (out : Resolved) : Prop := by
  classical
  exact AkitaRecursiveFile.Reached
    (fun key row batch response => decide (checkedPacked matrix row batch response sw r d = some out ∧
      regular key row sw out.2.1 = true))
    (fun key batch response => decide (checkedTrace matrix batch response sw r d = some out ∧
      trace key sw out.2.1 = true))
    key row session requests proof signed

open ProtogaLattice.Compression CompressedVerifiedFile

theorem file {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
    (four : S.lookups = 4) (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      CompressedTranscript.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st))) (key : CompressedTranscript.Key)
    (regular : PackedNext) (trace : TraceNext) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (verify regular trace) bs = some f) :
    ∃ signed sw r d matrix out,
      AkitaRecursiveSecondSwitch.read f.row signed = some sw ∧
      AkitaRecursiveSecondRange.readThrough f.row sw = some (r,d) ∧
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      FileReplay regular trace key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
        f.arg.opening.2.val signed sw r d matrix out := by
  obtain ⟨signed,_,_,_,reached,_,_⟩ := AkitaRecursiveSecondRange.file st h8 seed B spans S four span key
    (ordinary regular) (extension trace) bs f ok
  obtain ⟨request,root,draw,decoded,succ,points,rootRange,rootInput,two,three,first,response,firstSw,one,base,mix,c,b,l,
    hroot,hdraw,hdecoded,hsucc,hpoints,hrootRange,hrootInput,htwo,hthree,hfirst,hresponse,hfirstSw,hone,hbase,
    hmix,hc,hb,hl,terminal,handoff⟩ := reached
  have linked {sw r d matrix out}
      (h : AkitaRecursiveFile.Handoff
        (fun key row batch response => by
          classical
          exact decide (checkedPacked matrix row batch response sw r d = some out ∧ regular key row sw out.2.1 = true))
        (fun key batch response => by
          classical
          exact decide (checkedTrace matrix batch response sw r d = some out ∧ trace key sw out.2.1 = true)) key f.row firstSw.2 c signed) :
      FileReplay regular trace key f.row f.draws.sessionBytes (f.requests st h8 seed B spans S four span key)
        f.arg.opening.2.val signed sw r d matrix out :=
    ⟨request,root,draw,decoded,succ,points,rootRange,rootInput,two,three,first,response,firstSw,one,base,mix,c,b,l,
      hroot,hdraw,hdecoded,hsucc,hpoints,hrootRange,hrootInput,htwo,hthree,hfirst,hresponse,hfirstSw,hone,hbase,hmix,
      hc,hb,hl,terminal,h⟩
  rcases handoff with ⟨selected,batch,prepared,signedOk,pass⟩ | ⟨selected,batch,prepared,signedOk,pass⟩
  · obtain ⟨sw,switched,next⟩ := (AkitaRecursiveSecondSwitch.ordinary_iff ..).mp pass
    obtain ⟨r,d,parsed,next⟩ := (AkitaRecursiveSecondRange.ordinary_iff ..).mp next
    obtain ⟨matrix,out,setup,check,accept⟩ := (ordinary_iff ..).mp next
    exact ⟨signed,sw,r,d,matrix,out,switched,parsed,setup,linked
      (Or.inl ⟨selected,batch,prepared,signedOk,by simp [check,accept]⟩)⟩
  · obtain ⟨sw,switched,next⟩ := (AkitaRecursiveSecondSwitch.extension_iff ..).mp pass
    obtain ⟨r,d,parsed,next⟩ := (AkitaRecursiveSecondRange.extension_iff ..).mp next
    obtain ⟨matrix,out,setup,check,accept⟩ := (extension_iff ..).mp next
    exact ⟨signed,sw,r,d,matrix,out,selected ▸ switched,selected ▸ parsed,setup,linked
      (Or.inr ⟨selected,batch,prepared,signedOk,by simp [check,accept]⟩)⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveSecondCubic
