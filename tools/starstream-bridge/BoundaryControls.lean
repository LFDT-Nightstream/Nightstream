import Boundaries
import scripts.Create.RegisteredReplay

open ProtogaLattice.Exec.Memory Joint Joint.Endpoints StarstreamCircuit
open CreateHistory CreateHistory.JointCircuit Lowering.Starstream Native

namespace JointBridge

open private Terminal Terminal.mk firstState lastRoot
  digestRoot initialDigest linkDigest checkBoundary from Boundaries
open private Plan program from scripts.Create.Starstream
open private terminalRam from scripts.Create.RegisteredReplay
open private word from scripts.Create.JointNative

private def publicLinks : IO (Root × Root) := do
  let some dir ← IO.getEnv "PROBE_OUTPUT" | throw (IO.userError "missing PROBE_OUTPUT")
  let file ← IO.FS.Handle.mk (dir ++ "/2-Ordered") .read
  let bytes ← file.read 64
  unless bytes.size == 64 && (List.range 8).all (fun i => word bytes i < fieldModulus) do
    throw (IO.userError "invalid public links")
  return (fun i => natWord (word bytes i.val), fun i => natWord (word bytes (4 + i.val)))

private def changed {n : Nat} (xs : Fin n → F) (index : Nat) : Fin n → F :=
  fun i => if i.val = index then xs i + 1 else xs i

private def checkCreate {l : Layout} {n : Nat} (p : Plan l n) (c : Capture)
    (size : c.rom.size = l.rom) : IO Unit := do
  let (prior, finish) ← publicLinks
  let ram ← terminalRam c l
  let state := c.values.extract c.app_out.1 c.app_out.2
  unless state.size == l.width && state.all (· < fieldModulus) && c.rom.all (· < 2^32) do
    throw (IO.userError "noncanonical create opening")
  let rom : Joint.Rom l.geometry := fun i => Fin.ofNat _ c.rom[i.val]!
  let finalRam := digestRoot (Joint.digest JointProgram.Domain.ram.tag (ram.toList.map natWord))
  let output : Fin l.width → F := fun i => natWord state[i.val]!
  let t : Terminal l := Terminal.mk finalRam output
  let start ← IO.monoNanosNow
  let check := checkBoundary p rom ⟨c.rom, size⟩
  unless check t prior finish do throw (IO.userError "public create boundary mismatch")
  IO.println s!"Verified ordered create boundaries in {(← IO.monoNanosNow) - start} ns"

  let opening := initialDigest p rom
  let relink := fun claim => digestRoot (linkDigest p rom opening claim)
  let initial := digestRoot opening
  let last := lastRoot p rom t
  let fakePrior := changed prior 0
  if check t fakePrior (Ordered.link fakePrior initial 1 last) then
    throw (IO.userError "accepted a nonzero start")
  if check t prior (Ordered.link prior initial 2 last) then
    throw (IO.userError "accepted a two-batch claim")
  let fakeRam := digestRoot (Joint.digest JointProgram.Domain.ram.tag
    ((c.ram.set! 0 1).toList.map natWord))
  let fromRam := Committed.opening (program p) rom fakeRam (firstState l)
  if check t prior (Ordered.link prior fromRam 1 last) then
    throw (IO.userError "accepted a different initial RAM")
  let zeroRam := digestRoot (Joint.digest JointProgram.Domain.ram.tag (c.ram.toList.map natWord))
  let fromState := Committed.opening (program p) rom zeroRam (changed (firstState l) 0)
  if check t prior (Ordered.link prior fromState 1 last) then
    throw (IO.userError "accepted a different initial carried state")
  let alt := (⟨c.rom, size⟩ : Vector Nat l.rom).set! 0 ((c.rom[0]! + 1) % 2^32)
  let altRom : Joint.Rom l.geometry := fun i => Fin.ofNat _ alt.toArray[i.val]!
  let altLink := digestRoot (linkDigest p altRom (initialDigest p altRom) t)
  if checkBoundary p altRom alt t prior altLink then
    throw (IO.userError "accepted a different registered ROM")
  if check (Terminal.mk (changed finalRam 0) output) prior finish then
    throw (IO.userError "accepted a different terminal RAM commitment")
  let other := Terminal.mk finalRam (changed output 0)
  if check other prior finish then throw (IO.userError "accepted a changed terminal word")
  unless check other prior (relink other) do
    throw (IO.userError "required the full captured output")
  let cols := (circuit.continuity.flatMap (·.links)).map Prod.fst
  let fields := ["COL_CURR_AFTER", "COL_CALL_SP_AFTER", "COL_INSTANCE_DEPTH_AFTER", "COL_TX_PHASE_AFTER"]
  for col in fields.map (fun name => CircuitRow.column name) ++
      (List.range 4).map (CircuitRow.column "COL_IO_AFTER") do
    let index := cols.idxOf col
    unless index < l.width do throw (IO.userError "missing terminal column")
    let altered := Terminal.mk finalRam (changed output index)
    if check altered prior (relink altered) then
      throw (IO.userError s!"accepted a recomputed link with changed terminal column {col}")
  IO.println "Checked ordered link, ROM, RAM, carried words, terminal conditions and I/O digest"

end JointBridge
