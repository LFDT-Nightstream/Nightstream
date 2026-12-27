import scripts.Create.ProveWord
import ProtogaLattice.Implementation.Compression.Akita.Transcript.GrindingSchedule
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Openings.Check

namespace CreateHistory.Akita

open ProtogaLattice.Exec IVC.Lane
open AkitaGrindingSchedule AkitaRecursiveGroups Prover

structure Channel where
  cursor : AkitaOrdinaryChild.Cursor
  schedule : List Run
  proof : ByteArray

abbrev Write := StateT Channel IO

def encodeWords (xs : Array UInt64) : ByteArray := Id.run do
  let mut data := ByteArray.emptyWithCapacity (8 * xs.size)
  for x in xs do
    for j in [:8] do data := data.push ((x >>> (8*j).toUInt64).toUInt8)
  return data

def absorbWords (xs : Array UInt64) : Write Unit :=
  modify fun c => {c with cursor := xs.foldl AkitaOrdinaryChild.Cursor.word c.cursor}

def absorbE (x : E) : Write Unit := absorbWords #[x.re, x.im]

def absorb (bytes : ByteArray) : Write Unit := do
  unless bytes.size % 8 == 0 do throw (IO.userError "unaligned Akita transcript")
  absorbWords (arrayOf (bytes.size / 8) (fun i => Keccak.loadLane bytes.data (8*i)))

def emit (bytes : ByteArray) : Write Unit := do
  absorb bytes
  modify fun c => {c with proof := c.proof ++ bytes}

def emitWords (xs : Array UInt64) : Write Unit := do
  absorbWords xs
  modify fun c => {c with proof := c.proof ++ encodeWords xs}

def emitE (x : E) : Write Unit := emitWords #[x.re, x.im]

def emitDigest (xs : Array UInt64) : Write Unit :=
  emit ⟨(AkitaTerminalCheck.digest (encodeWords xs).toList).toArray⟩

def start (publicBytes : ByteArray) : IO Channel := do
  let some runs := build (28,29) | throw (IO.userError "missing Akita schedule")
  let (_, c) ← (absorb publicBytes).run ⟨⟨Array.replicate 25 0, 0⟩,runs,{}⟩
  return c

def finish : Write ByteArray := do
  let c ← get
  unless c.schedule.isEmpty do throw (IO.userError "incomplete Akita schedule")
  return c.proof

private def consume (site : Site) : Write Run := do
  let r :: rs := (← get).schedule | throw (IO.userError "exhausted Akita schedule")
  unless r.site = site do
    throw (IO.userError s!"Akita level {r.level} expected {repr r.site}, got {repr site}")
  modify fun c => {c with schedule := rs}
  return r

private def nonceBytes (i : Nat) : ByteArray :=
  ⟨(AkitaFoldResponseNonce.leb 3 i).toArray⟩

private def grind (cursor : AkitaOrdinaryChild.Cursor) (r : Run) :
    IO (ByteArray × AkitaFoldResponse.Stream) := do
  for i in [:2^r.nonceBits] do
    let state := Keccak.keccakF (cursor.word i.toUInt64).state
    if AkitaRingSwitch.workPasses r.bits state then return (nonceBytes i, ⟨state,8⟩)
  throw (IO.userError s!"exhausted Akita work nonces at {repr r.site}")

def draw (site : Site) (count : Nat := 1) : Write Table := do
  let run ← consume site
  let (nonce, stream) ← grind (← get).cursor run
  let some n := AkitaRingSwitch.poolWords count | throw (IO.userError "invalid Akita challenge count")
  let (bytes, last) := stream.take (8*n)
  let some point := AkitaRingSwitch.decodePoint count n bytes
    | throw (IO.userError "exhausted Akita challenge pool")
  modify fun c => {c with proof := c.proof ++ nonce, cursor := ⟨last.state,0⟩}
  return point.toArray.map fun x => ⟨x.re.val.toUInt64,x.im.val.toUInt64⟩

def drawOne (site : Site) : Write E := do
  return (← draw site)[0]!

abbrev Supports := Array (Array Support)

def selectResponse {α : Type} (groups : List Group) (accept : Supports → IO (Option α)) :
    Write (Supports × α) := do
  let request ← consume .response
  let work ← consume .foldWork
  for (g,i) in groups.zipIdx do
    let run ← consume (.group i)
    unless run.multiplicity == g.count+1 do throw (IO.userError "wrong Akita group count")
  let cursor := (← get).cursor
  for i in [:2^request.nonceBits] do
    let (nonce, state) ← grind (cursor.word i.toUInt64) work
    let some (groups,stream) := AkitaRecursiveFold.drawGroups groups state
      | throw (IO.userError "exhausted sparse Akita pool")
    let draws := groups.toArray.map fun g => g.supports.toArray
    if let some value ← accept draws then
      modify fun c => {c with proof := c.proof ++ nonceBytes i ++ nonce, cursor := ⟨stream.state,0⟩}
      return (draws,value)
  throw (IO.userError s!"exhausted Akita response nonces at level {request.level}")

def response (groups : List Group) (accept : Supports → IO Bool) : Write Supports := do
  let (draws,_) ← selectResponse groups fun xs => do
    return if ← accept xs then some () else none
  return draws

end CreateHistory.Akita
