import W22AuthorizedTransaction
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes

open ProtogaLattice ProtogaLattice.Exec IVC.Lane CompressedTranscript
open ProtogaLattice.Akita.Automatic.Authorized
open ProtogaLattice.Akita.Automatic.Authorized.DirectReplay
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 Memory.fieldModulus 2

private def freshAgrees (f : File) (x : Draws) (g : Fin 2) (b : DirectFile.Batch) : Bool := Id.run do
  let (coeff, last) := batch f x g
  let mut claim : E := 0
  for i in List.finRange (width g) do
    let row := DirectFile.restore (tail f g i) (x.alpha g i) claim
    unless List.ofFn (coeff i) == row do return false
    claim := DirectFile.evaluate row (x.fresh g i)
  return claim == last && last == b.value

private def scalarAgrees (f : File) (x : Draws) (h : f.main.1.val = 22)
    (r : DirectFile.Replay) : Bool := Id.run do
  let (coeff, last) := scalarBatch f x h
  let mut claim := DirectFile.evaluate
    (List.ofFn fun c => DirectFile.evaluate (List.ofFn (f.named c)) x.omega) x.mu
  for i in List.finRange 22 do
    let m := f.main.2 (Fin.cast h.symm i)
    let row := [m 0, claim - (m 0 + m 0) - m 1, m 1]
    unless List.ofFn (coeff i) == row do return false
    claim := DirectFile.evaluate row (x.main i)
  return claim == last && last == r.mainValue

private def checkChanges (raw : List UInt8) (s : Decoded) : IO Unit := do
  let p := s.packet
  let inner := p.encode
  let send := Transaction.encode
  let n := Packet.envelope.length
  let altered := fun (bs : List UInt8) (i : ℕ) => bs.set i ((bs.getD i 0) ^^^ 1)
  let fields := Transaction.fields
  let h := Cbor.header (headers 1)
  let j := n - 1 - (Cbor.vector Cbor.method schedule.methods).length
  let wrongKind := { p with joint := altered p.joint 4 }
  let trailing := { p with joint := p.joint ++ [0] }
  let claims := inner.drop n
  let cases : List (String × List UInt8) := [
    ("output", altered raw (fields.length - 2)),
    ("trailing transaction byte", raw ++ [0]),
    ("contract", send (altered inner 5)),
    ("program", send (altered inner (j - h.length + 5))),
    ("entry", send (altered inner (j - 2))),
    ("profile", send (altered inner (j - 1))),
    ("method order", send (inner.take j ++ Cbor.vector Cbor.method schedule.methods.reverse ++
      inner.drop (n - 1))),
    ("step count", send (altered inner (n + 1))),
    ("noncanonical step", send (inner.take (n + 1) ++ [0x18, 1] ++ claims.drop 2)),
    ("schedule", send (altered inner (inner.length - 1))),
    ("kind", send wrongKind.encode),
    ("trailing proof byte", send trailing.encode)]
  for (label, bad) in cases do
    if bad == raw || (Transaction.read bad).isSome then
      throw <| IO.userError s!"invalid mutation or accepted {label}"
  IO.println s!"Rejected {cases.length} altered transactions"

private def readParameters (js : Lean.Json) : IO (Fin 3 → CompressedPrefix.State) := do
  let pp ← IO.ofExcept (js.getObjValAs? (Array (Array ℕ)) "pp")
  unless pp.size == 3 && pp.all (fun row => row.size == 4 && row.all (· < Params.v1Modulus)) do
    throw <| IO.userError "invalid parameter digests"
  return fun i j => Fin.ofNat _ (pp[i.val]!)[j.val]!

def main : IO Unit := do
  let root : System.FilePath := "../vectors/starstream"
  let raw := (← IO.FS.readBinFile (root / "create.bin")).data.toList
  let some s := Transaction.read raw | throw <| IO.userError "create transaction rejected"
  unless raw == Transaction.encode s.packet.encode do throw <| IO.userError "noncanonical transaction"
  checkChanges raw s
  let registration ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root / "registration.json")))
  let params ← readParameters registration
  let roots ← IO.ofExcept (registration.getObjValAs? (List (List (List ℕ))) "endpoints")
  let states := List.ofFn fun i =>
    let run := s.packet.state i
    [(List.ofFn run.z0).map Fin.val, (List.ofFn run.zn).map Fin.val]
  unless states == roots do throw <| IO.userError "wrong initial or final memory root"
  let golden ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (root / "golden.json")))
  let runs ← IO.ofExcept (golden.getObjValAs? (List (List Nat)) "runs")
  let session ← IO.ofExcept (golden.getObjValAs? (List Nat) "session")
  let keyBytes ← IO.ofExcept (golden.getObjValAs? (List Nat) "key")
  let vk ← IO.FS.readBinFile "../crates/protogalattice/artifacts/key30.vk"
  unless vk.data.toList == key30Bytes && keyBytes == key30Bytes.map UInt8.toNat do
    throw <| IO.userError "wrong key30 registration"
  let some key := Key.read key30Bytes | throw <| IO.userError "invalid key"
  let words := List.ofFn fun i =>
    (DirectFile.runWords (params i) (s.packet.state i) (s.file.input i)).map Fin.val
  unless words == runs do throw <| IO.userError "wrong registered statement words"
  let some r := s.replay key params | throw <| IO.userError "replay failed"
  let some x := Decoded.draws r | throw <| IO.userError "invalid challenge dimensions"
  let [u, v] := r.fresh | throw <| IO.userError "wrong number of batches"
  unless r.session.map UInt8.toNat == session && freshAgrees s.file x 0 u &&
      freshAgrees s.file x 1 v && scalarAgrees s.file x s.rounds r do
    throw <| IO.userError "W22 prefix mismatch"
  IO.println s!"Matched all six roots, 41 fresh rows, 22 scalar rows and the session in {raw.length} bytes"
  unless s.openingOK r x do throw <| IO.userError "W22 opening failed"
  IO.println s!"Accepted {s.opening.size} opening bytes in the {s.packet.joint.length}-byte joint proof"
