import Batteries.Tactic.OpenPrivate
import scripts.Create.AkitaStageTwo
import scripts.Create.AkitaTerminalRelation
import scripts.Create.W23

namespace CreateHistory.Akita

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane Prover
open private innerBlock from scripts.Create.AkitaCommit
open private commitWitnessFor from scripts.Create.AkitaMatrix
open private Relation.witnessFor from scripts.Create.AkitaWitness
open private stageOneFor productRange from scripts.Create.AkitaRange
open private foldProjectedFor from scripts.Create.AkitaTerminalResponse
open private tailFor reducedOpening from scripts.Create.AkitaTerminalRelation

open private W23.descriptor from scripts.Create.W23

private def first : Layout := ⟨⟨2048,256,1,64,128,1,8,3⟩,128,16,4,9,128⟩
private def second : Layout := ⟨⟨1024,256,1,31,128,1,2,4⟩,128,3,1,3,128⟩
private def third : Layout := ⟨⟨128,512,5,23,128,1,1,4⟩,64,4,1,3,128⟩
private def projected : Shape := ⟨128,512,4,8,128,1,1,5⟩

private def packedRuns (g : Layout) (level vars : Nat) : List AkitaGrindingSchedule.Run :=
  let layer : AkitaGrindingSchedule.Layer := ⟨[g.shape.blocks],g.shell.width,g.shape.d,
    vars,4,if g.shape.width == 3 then [] else [2],false,none,true⟩
  layer.runs level

open AkitaGrindingSchedule in
private def runs23 : List Run :=
  let reduced : Layer := ⟨[8],129,128,18,4,[4],false,some 19,true⟩
  let raw : Layer := ⟨[7],128,64,17,4,[2,4],true,some 18,false⟩
  packedRuns first 0 23 ++ packedRuns second 1 21 ++ packedRuns third 2 19 ++
    reduced.runs 3 ++ raw.runs 4 ++ {raw with eorArity := some 17}.runs 5 ++
    extension 6 17 ++ fold 6 [5] 128

private def packed (g : Layout) (vars size : Nat) (successor : Shape) (projectNext : Bool)
    (cm : Committed) (point : Table) (value : E) : Write (ByteArray × Committed × Table × E) := do
  let input ← preparePacked g cm point value
  for x in point do absorbE x
  absorbE value
  let y := openingPayload #[input]
  emitWords y.last.image
  let r : Relation := ⟨0,← foldPacked #[input],y,#[1]⟩
  let w := Relation.witnessFor r size successor.d
  let next ← commitWitnessFor successor (if projectNext then 4 else 1)
    (if projectNext then project successor.d w else w)
  emitWords next.last.image
  let alpha ← drawOne .alpha
  let tau0 ← draw .tau0 vars
  let tau1 ← draw .tau1 4
  let (x,image) ← if g.shape.width == 3 then stageOneFor g.subring.log2 w tau0
    else productRange g.subring.log2 g.shape.width w tau0
  let (p,v) ← stageTwo r w alpha tau1 x image
  return (w,next,p,v)

private def cap23 (level : Nat) : Nat := #[1370973736,3029804899][level-5]!

private def fold23 (level : Nat) (witness : ByteArray) : Write Folded :=
  let s := witnessShape level
  foldProjectedFor s [⟨.selective64,s.blocks,s.d⟩] level 2 (cap23 level) witness

private def prove23 (cm : Committed) (point : Table) (value : E) : Write ByteArray := do
  let (_,a,p,v) ← packed first 23 8124800 second.shape false cm point value
  let (_,b,q,w) ← packed second 21 1483776 third.shape false a p v
  let (z,c,t,y) ← packed third 19 523264 projected true b q w
  let fold := foldProjectedFor projected [⟨.plain128,8,128⟩] 4 2 none
  let (witness,current,next,eval) ← reducedOpening projected fold z c t y
  tailFor 5 witnessShape cap23 fold23 witness current next eval
  finish

private def open23 (cm : Committed) (session : List UInt8) (point : Table) (value : E) :
    IO (List UInt8) := do
  unless session.length == 64 && point.size == 23 do throw (IO.userError "invalid W23 request")
  let header := AkitaRootSponge.preamble session W23.descriptor ++ AkitaCommitmentDigest.digest cm.bytes
  let (_,start) ← (absorb ⟨header.toArray⟩).run ⟨⟨Array.replicate 25 0,0⟩,runs23,{}⟩
  let (proof,_) ← (prove23 cm point value).run start
  return proof.toList

/-- Commit a W23 table in evaluation order. The returned opener checks the 64-byte session,
23 coordinates in low-bit-first order and claimed value. Reject noncanonical words. -/
def commitW23 (values : Array UInt64) :
    IO (List UInt8 × (List UInt8 → Table → E → IO (List UInt8))) := do
  unless values.size == 2^23 && values.all (·.toNat < Params.v1Modulus) do
    throw (IO.userError "invalid W23 table")
  let s := first.shape
  let source := fun i => values.extract (64*i) (64*i+64)
  let matrix := packedMatrix s.d s.cols
  let tasks := arrayOf s.blocks fun b => Task.spawn fun _ => innerBlock source matrix b
  let cm := makeCommitted 0 source s (tasks.map (·.get))
  let bytes := CompressedProfile.encode DirectFile.w23 fun i =>
    Fin.ofNat Params.v1Modulus cm.last.image[i.val]!.toNat
  return (bytes,open23 {cm with bytes})

end CreateHistory.Akita
