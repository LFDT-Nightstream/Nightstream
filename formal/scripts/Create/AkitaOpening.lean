import scripts.Create.AkitaStageTwo
import scripts.Create.AkitaSetupQuery
import scripts.Create.AkitaTerminalRelation

namespace CreateHistory.Akita

open Prover

private def successor (r : Relation) : Write (ByteArray × Committed × E × Table × Table × E) := do
  let w := r.witness
  let level := r.level
  let next ← if level == 2 then commitProjected 3 w else commitWitness (level+1) w
  emitWords next.last.image
  let (alpha,tau0,tau1) ← switch level
  let (x,image) ← stageOne level w tau0
  let (p,value) ← stageTwo r w alpha tau1 x image
  return (w,next,alpha,tau1,p,value)

private def prove (data : Fin 3 → Committed) (requests : Requests) : Write ByteArray := do
  let root ← prepareRoot data requests
  let (_,first,alpha,tau1,p,value) ← successor root
  let (setupPoint,setupValue) ← stageThree alpha tau1 p
  let child ← packedRelation 1 #[commitSetup,first] #[setupPoint,p] #[setupValue,value]
  let (_,second,_,_,q,v) ← successor child
  let grandchild ← packedRelation 2 #[second] #[q] #[v]
  let (w,third,_,_,z,y) ← successor grandchild
  tail w third z y
  finish

/-- Produce the standalone Akita opening proof for the key, witness and inverse
commitments in that order. The enclosing compression transcript supplies the
session bytes and the three evaluation claims. -/
def opening (data : Fin 3 → Committed) (requests : Requests) (session : List UInt8) :
    IO (List UInt8) := do
  let ch ← rootChannel requests session
  let (bytes,_) ← (prove data requests).run ch
  return bytes.toList

end CreateHistory.Akita
