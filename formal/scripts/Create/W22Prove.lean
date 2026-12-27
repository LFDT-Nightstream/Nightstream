import scripts.Create.W22
import scripts.Create.AkitaStageTwo
import scripts.Create.AkitaTerminalRelation

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane Prover
open private W22.descriptor W22.Level W22.first W22.second W22.third
  W22.Level.unit W22.Level.rank W22.Level.slices W22.Level.ringBits W22.Level.tailBits
  W22.Level.switch W22.Level.support from scripts.Create.W22
open private commitWitnessFor from scripts.Create.AkitaMatrix
open private Relation.witnessFor from scripts.Create.AkitaWitness
open private stageOneFor from scripts.Create.AkitaRange
open private foldProjectedFor from scripts.Create.AkitaTerminalResponse
open private tailFor from scripts.Create.AkitaTerminalRelation

private def layout22 (l : W22.Level) : Layout :=
  let u := W22.Level.unit l
  let cols := 2^u.positionBits * u.witness.depth
  let s : Shape := ⟨2^(W22.Level.ringBits l),cols,W22.Level.rank l,u.liveBlocks,
    128,1,W22.Level.slices l,3⟩
  ⟨s,2^(W22.Level.tailBits l),u.witness.logBasis,u.witness.depth,u.foldDepth⟩

private def packedRuns22 (l : W22.Level) (level : Nat) : List AkitaGrindingSchedule.Run :=
  let g := layout22 l
  let layer : AkitaGrindingSchedule.Layer := ⟨[g.shape.blocks],g.shell.width,g.shape.d,
    (W22.Level.switch l).tau0Vars,(W22.Level.switch l).tau1Vars,[],false,none,true⟩
  layer.runs level

open AkitaGrindingSchedule in
private def runs22 : List Run :=
  let reduced : Layer := ⟨[11],128,64,18,5,[4],true,some 20,true⟩
  let raw : Layer := ⟨[7],128,64,17,4,[2,4],true,some 18,false⟩
  packedRuns22 W22.first 0 ++ packedRuns22 W22.second 1 ++ packedRuns22 W22.third 2 ++
    reduced.runs 3 ++ raw.runs 4 ++ {raw with eorArity := some 17}.runs 5 ++
    extension 6 17 ++ fold 6 [5] 128

-- W22.reduced and W22.replay use a wider first projected layer than the (28,29) tail.
private def tailShape22 (level : Nat) : Shape :=
  if level == 4 then {witnessShape 4 with cols := 1024, rank := 7, blocks := 11}
  else witnessShape level

private def cap22 (level : Nat) : Nat := #[370774647,1424196530,3029804899][level-4]!

private def fold22 (level : Nat) (witness : ByteArray) : Write Folded :=
  let s := tailShape22 level
  foldProjectedFor s [⟨.selective64,s.blocks,s.d⟩] level 2 (cap22 level) witness

private def packed22 (level : Nat) (l : W22.Level) (successor : Shape)
    (cm : Committed) (point : Table) (value : E) : Write (ByteArray × Committed × Table × E) := do
  let g ← preparePacked (layout22 l) cm point value
  for x in point do absorbE x
  absorbE value
  let y := openingPayload #[g]
  emitWords y.last.image
  let r : Relation := ⟨level,← foldPacked #[g],y,#[1]⟩
  let w := Relation.witnessFor r ((W22.Level.support l).secondEnd + 2*32*22 + successor.d) successor.d
  let input := if level == 2 then project successor.d w else w
  let next ← commitWitnessFor successor (level+1) input
  emitWords next.last.image
  let alpha ← drawOne .alpha
  let tau0 ← draw .tau0 (W22.Level.switch l).tau0Vars
  let tau1 ← draw .tau1 (W22.Level.switch l).tau1Vars
  let (x,image) ← stageOneFor (W22.Level.tailBits l) w tau0
  let (p,v) ← stageTwo r w alpha tau1 x image
  return (w,next,p,v)

private def prove22 (cm : Committed) (point : Table) (value : E) : Write ByteArray := do
  let (_,a,p,v) ← packed22 0 W22.first (layout22 W22.second).shape cm point value
  let (_,b,q,w) ← packed22 1 W22.second (layout22 W22.third).shape a p v
  let (z,c,t,y) ← packed22 2 W22.third (tailShape22 4) b q w
  tailFor 4 tailShape22 cap22 fold22 z c t y
  finish

private def open22 (cm : Committed) (session : List UInt8) (point : Table) (value : E) :
    IO (List UInt8) := do
  unless session.length == 64 && point.size == 22 do throw (IO.userError "invalid W22 request")
  let header := AkitaRootSponge.preamble session W22.descriptor ++ AkitaCommitmentDigest.digest cm.bytes
  let (_,start) ← (absorb ⟨header.toArray⟩).run ⟨⟨Array.replicate 25 0,0⟩,runs22,{}⟩
  let (proof,_) ← (prove22 cm point value).run start
  return proof.toList

private def innerMatrix22 : Array Nat :=
  let s := (layout22 W22.first).shape
  packedMatrix s.d s.cols

/-- Commit a W22 base table in evaluation order and return its encoded commitment
and single-claim opener. The opener takes a 64-byte session and 22 coordinates,
low bit first. Invalid dimensions, noncanonical table words and false evaluations fail. -/
def commitW22 (values : Array UInt64) :
    IO (List UInt8 × (List UInt8 → Table → E → IO (List UInt8))) := do
  unless values.size == 2^22 && values.all (·.toNat < Params.v1Modulus) do
    throw (IO.userError "invalid W22 table")
  let g := layout22 W22.first
  let s := g.shape
  let size := s.d*g.positions
  let tasks := arrayOf s.blocks fun b => Task.spawn fun _ =>
    let digits := digitRows s.d g.sourceBits g.depth (values.extract (size*b) (size*(b+1)))
    matrixRow s.d s.cols innerMatrix22 digits 0 digits.size 0
  let source := fun i => values.extract (64*i) (64*i+64)
  let cm := makeCommitted 0 source s (tasks.map (·.get))
  let bytes := CompressedProfile.encode DirectFile.w22 fun i =>
    Fin.ofNat Params.v1Modulus cm.last.image[i.val]!.toNat
  return (bytes,open22 {cm with bytes})

end CreateHistory.Akita
