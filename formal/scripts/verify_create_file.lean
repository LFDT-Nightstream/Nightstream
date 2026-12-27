import scripts.Create.Counter
import scripts.Create.PublicRegistration
import scripts.Create.FPrime
import scripts.Create.Key
import scripts.Create.Prove
import ProtogaLattice.Implementation.Compression.Akita.Registered.Cubic
import ProtogaLattice.Implementation.Compression.Akita.Setup.Key30Bytes
import Lean.Data.Json

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix
open Compression.Algebra Compression.Lib
open CreateHistory (Assembly Cell)
open CreateHistory.Prover (toWord ofWord)
attribute [local instance] Circuit.fact_nonSquare_v1

open CreateHistory.PublicRegistration

private structure LaneData where
  circuit : Assembly
  pp : State
  statement : Statement

private def registration (dir : System.FilePath) : IO (Fin 3 → LaneData) := do
  let json ← IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (dir / "endpoints.json")))
  let endpoints ← IO.ofExcept (Lean.fromJson? (α := Array (Array Nat)) json)
  unless endpoints.size == 3 do throw (IO.userError "expected three create endpoints")
  let mut lanes := #[]
  for endpoint in endpoints, i in [:3] do
    let a ← IO.ofExcept (decode (← IO.FS.readBinFile (dir / s!"lane-{i}.bin")))
    let pp ← state (← CreateHistory.parameterDigest a.cells a.spans)
    lanes := lanes.push (⟨a, pp, ⟨3, 0, ← state endpoint⟩⟩ : LaneData)
  let #[a,b,c] := lanes | throw (IO.userError "incomplete registration")
  return ![a,b,c]

private def change (dir : System.FilePath) : IO (Fin 4 → LaneData) := do
  let fixture : System.FilePath := "../vectors/starstream/change"
  let read := fun name => do
    IO.ofExcept (Lean.Json.parse (← IO.FS.readFile (fixture / (name : String))))
  let digests ← IO.ofExcept (Lean.fromJson? (α := Array (Array Nat)) (← read "pp.json"))
  let histories ← IO.ofExcept ((← read "histories.json").getObjValAs?
    (Array (Array (Array Nat))) "histories")
  let #[wasm,b,c,interleaving] := digests | throw (IO.userError "expected four registered digests")
  unless b == wasm && c == wasm && histories.size == 4 do
    throw (IO.userError "expected three Coin lanes and one interleaving lane")
  let load := fun (digest : Array Nat) => do
    let pp ← state digest
    let path := dir / s!"{digest[0]!}.bin"
    let a ← IO.ofExcept (decode (← IO.FS.readBinFile path))
    unless (← CreateHistory.parameterDigest a.cells a.spans) == digest do
      throw (IO.userError "change circuit differs from the registered parameters")
    return (a,pp)
  let coin ← load wasm
  let joint ← load interleaving
  let mut lanes := #[]
  for history in histories, i in [:4] do
    let #[_,_,last] := history | throw (IO.userError "expected three spends")
    let (a,pp) := if i == 3 then joint else coin
    lanes := lanes.push (⟨a,pp,⟨3,0,← state last⟩⟩ : LaneData)
  let #[a,b,c,d] := lanes | throw (IO.userError "incomplete change registration")
  return ![a,b,c,d]

private abbrev Named := Fin 5 → Chunk 64

private def runningCheck (acc : Running) (constants : Fin 4 → E) (v : Named) : Bool :=
  let bits := CreateHistory.Shape.bits
  let g := Compress.Lane.laneScale (ℓ₀ := 6) (ℓ₁ := 19) bits acc
  let cs := laneCfOfC CreateHistory.Shape.idx (fun j => acc.r (Fin.castAdd 19 j)) acc.μ0 acc.K
  let coeff := fun (i : Fin 5) (j : Fin 64) =>
    if i == 0 then (if j == 0 then g else 0) else stackCfC bits cs acc.lam i j
  let values : Fin 5 → Fin 64 → E := fun (i : Fin 5) (j : Fin 64) =>
    Fin.cases (v 0 j) (fun m => v m.succ j + constants m * ⟨acc.u.coeff j,0⟩) i
  let x := fun (i : Fin 5) (a : Fin 2) => RqC.ofFn fun j : Fin 64 =>
    if a == 0 then (values i j).re else (values i j).im
  let rows := (∑ i, mulCoordC (withTab (coeff i) id) (x i)) - acc.Y
  decide ((∑ a : Fin 2, Relations.pow acc.β a * rows a) = acc.e)

private def freshValue (d : FreshDraws) (publicTerms : Fin 4 → E) (v : Named) : E :=
  let x := v 0 0
  let m := fun i : Fin 4 => v i.succ 0 + publicTerms i
  Protocols.eqVal d.alpha d.rho * (x^3 - x + d.gamma * (m 0 * m 1 - m 2 + m 3 ^ 7))

private def digits (spans : Array Nat) (blocks form : CreateHistory.Prover.Table) :
    CreateHistory.Prover.Table := Id.run do
  let mut weights := Array.emptyWithCapacity spans.size
  let mut pos := 0
  for width in spans do
    let mut value : CreateHistory.Prover.E := 0
    for i in [:width] do
      let k := pos + width - 1 - i
      value := value + value + value + blocks[k/64]! * form[k%64]!
    weights := weights.push value
    pos := pos + width
  return weights

private def project (a : Assembly) (columns : CreateHistory.Prover.Table)
    (point : Chunk 25) (publicWords : Array UInt64) : (Fin 4 → E) × (Fin 4 → E) := Id.run do
  let _ : Inhabited E := ⟨0⟩
  let rows := CreateHistory.Prover.equality ((Array.ofFn point).map toWord)
    (CreateHistory.Prover.endRow a.cells)
  let mut publicCoeffs := #[]
  let mut privateTerms := #[]
  for matrix in a.cells do
    let mut known : CreateHistory.Prover.E := 0
    let mut unknown : CreateHistory.Prover.E := 0
    for cell in matrix do
      let weight := rows[cell.row]!.scale cell.value.toUInt64
      if cell.col == 0 then known := known + weight
      else if cell.col ≤ 8 then known := known + weight.scale publicWords[cell.col-1]!
      else unknown := unknown + weight * columns[cell.col]!
    publicCoeffs := publicCoeffs.push (ofWord known)
    privateTerms := privateTerms.push (ofWord unknown)
  return (fun i => publicCoeffs[i.val]!, fun i => privateTerms[i.val]!)

private def claimedSum {k span : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}
    (arg : Argument steps valid) (parts : Fin k → CompressedPrefix.Part)
    (d : CompressedTranscript.Draws k (claimCount steps) span arg.rounds.1.val arg.keyRounds.1.val) : E :=
  let target := fun (i : Fin (claimCount steps)) =>
    let (c,running) := claimAt steps i
    let cm := if running then (parts c).running.cm else (parts c).commitment
    let rows := List.ofFn fun row : Fin 17 =>
      roundValue (fun j : Fin 64 => ⟨(cm row).coeff j,0⟩) d.delta
    let named := List.ofFn fun family : Fin 5 => roundValue (arg.named i family) d.delta
    UPoly.eval d.omega ⟨rows ++ named⟩
  UPoly.eval d.mu ⟨List.ofFn target⟩ + (List.ofFn d.psi).sum *
    (List.ofFn fun i => if (claimAt steps i).2 then d.xi i else 0).sum

private def countsAt (rho : List E) (offset steps : Nat) (tau : Fin 4 → Word)
    (psi : Chunk 4) : Except String E := do
  let bound := 128 * (steps - 1)
  let bits := Nat.clog 2 (2*bound + 1)
  let mut total : E := 0
  for i in [:2*bound+1] do
    let mut weight : E := 0
    for k in List.finRange 4 do
      let x := tau k + Fin.ofNat Params.v1Modulus bound - Fin.ofNat Params.v1Modulus i
      if x == 0 then throw "lookup challenge is a table entry"
      weight := weight + psi k / ⟨x,0⟩
    total := total + eqAt (rho.take bits) i * weight
  return total * eqAt (rho.drop bits) (offset >>> bits)

private def terminal {k : Nat} (lanes : Fin k → LaneData)
    (file : CompressedVerifiedFile.File (fun i => (lanes i).statement)) : Except String Unit := do
  let steps := fun i => (lanes i).statement.steps
  let d := file.draws
  let a := file.arg
  let some main := checkRounds a.rounds.2 d.rho (claimedSum a file.parts d)
    | throw "main sum-check rejected"
  let some key := checkRounds a.keyRounds.2 d.zeta a.keyPart
    | throw "key sum-check rejected"
  let rho := List.ofFn d.rho
  let zeta := List.ofFn d.zeta
  let scale := rowScale 5 d.omega
  if scale == 0 then throw "singular opening row"
  let form := withTab (fun j : Fin 64 => Compression.Algebra.lanes 64 d.delta
    (eqAt (rho.take 6)) j) id
  let projected := Array.ofFn (fun j : Fin 64 =>
    toWord (conjugate 64 (fun i => form (Fin.ofNat 64 i)) j))
  let high := (rho.drop 6).take 19
  let blocks := CreateHistory.Prover.equality (high.toArray.map toWord) (2^19)
  let coefficient := fun i : Fin (claimCount steps) => d.mu ^ i.val * eqAt (rho.drop 25) i
  let weight := (∑ j : Fin 64, eqAt (zeta.take 6) j * form j) *
    (∑ i, coefficient i) * eqEval high (zeta.drop 6)
  unless key == scale * a.keyValue * weight do throw "key terminal rejected"
  let mut check : E := 0
  let mut sum : E := 0
  let mut matrices : E := 0
  let mut closed : E := 0
  let mut cursor := claimCount steps * 2^25
  for i in List.finRange (claimCount steps) do
    let (c, running) := claimAt steps i
    let lane := lanes c
    let part := file.parts c
    let fresh := d.fresh c
    let point : Chunk 25 := if running then part.running.r else fresh.rho
    let output := LaneCost.UpdateInput.Fresh.hash lane.pp (steps c)
      lane.statement.z0 lane.statement.zn part.running
    let words := if running then Array.replicate 8 0 else
      (Array.ofFn (Fin.append part.input output)).map (·.val.toUInt64)
    let columns := digits lane.circuit.spans blocks projected
    let (known, privateTerms) := project lane.circuit columns point words
    if running then
      unless runningCheck part.running known (a.named i) do throw s!"running claim {c} rejected"
      let width := CompressedSchedule.tableWidth (steps c)
      cursor := CompressedSchedule.afterTable cursor width
      closed := closed - d.lambda i * (← countsAt rho (cursor-width) (steps c) d.tau d.psi)
      let selector := eqAt (rho.drop 25) i
      check := check + d.xi i * eqEval ((List.ofFn d.beta).take 25) (rho.take 25) * selector
      sum := sum + d.lambda i * selector
    else
      unless checkRounds (a.fresh c) fresh.rho 0 == some (freshValue fresh known (a.named i)) do
        throw s!"fresh claim {c} rejected"
    matrices := matrices + coefficient i * (∑ j : Fin 4, d.omega ^ (18+j.val) * privateTerms j)
    let lo := (List.ofFn point).take 6
    let evalK := ∑ j : Fin 64, form j * conjugate 64 (eqAt lo) j
    closed := closed + coefficient i * d.omega^17 * evalK * eqEval high ((List.ofFn point).drop 6)
  let low := eqAt (rho.drop (tableSpan (List.ofFn steps))) 0
  unless main == a.mainFinal d.psi (fun j => ⟨d.tau j,0⟩) low check sum matrices closed do
    throw "main terminal rejected"

private def verify {k : Nat} (lanes : Fin k → LaneData) (bytes : Bytes) : Except String Unit := do
  let some key := Key.read key30Bytes | throw "invalid registered key"
  let st := fun i => (lanes i).statement
  let some file := CompressedVerifiedFile.read st key (fun i => (lanes i).pp) bytes
    | throw "invalid framing, schedule or transcript"
  terminal lanes file
  let d := file.draws
  let span := tableSpan (List.ofFn fun i => (st i).steps)
  let requests := file.arg.openings key.commitment.2.val (rowPoint 5 d.omega) (List.ofFn d.rho)
    (List.ofFn d.zeta) d.column span (file.row.2 - span - 2)
  let plan := AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1)
  unless AkitaRegisteredCubic.verify false plan 0 AkitaSetupPage.pageSize key file.row
      d.sessionBytes requests file.arg.opening.2.val do
    throw "Akita opening rejected"

open Export.LanePackage Circuit in
set_option compiler.extract_closed false in
private def reference (_ : Unit) : IO (Fin 1 → LaneData) := do
  let block := chainApp.block
  let ops := lfOps lane_h8 block block.fields
  let rs := assemble (rows ops) (laneZiColumn CreateHistory.Shape)
    ((laneInSlot CreateHistory.Shape).width + width ops) block
  let cs := (xc lane_h8 block block.fields Export.Package.seed rs).dk.cs
  let cells := Array.ofFn fun i : Fin 4 =>
    (cs.mats i).toArray.map fun c => (⟨c.row.val, c.col.val, c.val.val⟩ : Cell)
  let spans := #[0] ++ Array.replicate (v1LaneFirstColumn + block.k - 1) 41
  let pp ← state (← CreateHistory.parameterDigest cells spans)
  let start := Export.Package.z0
  let mut last := start
  for _ in [:64] do last := withTab (chainF last) id
  return fun _ => ⟨⟨cells,spans⟩, pp, ⟨64,start,last⟩⟩

private def checkFile {k : Nat} (lanes : Fin k → LaneData) (path : String) (test : Bool) :
    IO Unit := do
  let bytes := (← IO.FS.readBinFile path).data.toList
  IO.ofExcept (verify lanes bytes)
  IO.println s!"Accepted kind-15 file with steps {List.ofFn fun i => (lanes i).statement.steps} including the registered Akita opening."
  if test then
    let changed := fun i => { lanes i with statement := { (lanes i).statement with
      zn := fun j => (lanes i).statement.zn j + 1 } }
    for (name, result) in [("truncated", verify lanes bytes.dropLast),
        ("trailing", verify lanes (bytes ++ [0])), ("wrong kind", verify lanes (bytes.set 3 17)),
        ("wrong endpoints", verify changed bytes),
        ("altered opening", verify lanes (bytes.modify (bytes.length-1) (· ^^^ 1)))] do
      let .error reason := result | throw (IO.userError s!"accepted {name}")
      IO.println s!"Rejected {name} ({reason})."

open CreateHistory in
private def counterLane (mode : JointProgram.Mode) : IO (Assembly × State) := do
  let r ← Counter.registration mode 2
  let a ← assembleBlock (circuitData ()) ⟨r.cells,r.spans,r.defines.size,Array.replicate r.spans.size 0⟩
  return (a, ← state (← parameterDigest a.cells a.spans))

open ProtogaLattice.Exec.Memory CreateHistory in
private def committed (path : String) (test : Bool) : IO Unit := do
  let (a, pp) ← counterLane .committedBoundary
  let roots ← Counter.roots "joint_committed"
  let start ← state roots[0]!
  let lane := fun (endState : State) => (⟨a, pp, ⟨2, start, endState⟩⟩ : LaneData)
  checkFile ![lane (← state roots[2]!)] path false
  if test then
    let bytes := (← IO.FS.readBinFile path).data.toList
    let rom := Joint.digest JointProgram.Domain.rom.tag [1,0]
    let ram := Joint.digest JointProgram.Domain.ram.tag [12,21]
    let words := [2,2,5,2,0] ++ rom ++ ram ++ [0,63]
    let altered ← state ((Joint.digest JointProgram.Domain.committed.tag words).toArray.map Fin.val)
    let .error reason := verify ![lane altered] bytes
      | throw (IO.userError "accepted changed committed RAM")
    IO.println s!"Rejected changed committed RAM ({reason})."

open ProtogaLattice.Exec.Memory CreateHistory in
private def mixed (path : String) (test : Bool) : IO Unit := do
  let (a, pp) ← counterLane .history
  let roots ← Counter.roots "joint_memory"
  let advance := fun (prior : Array Nat) (i j : Nat) (last : Array Nat) =>
    let tx := (Array.range 8).map fun k => 100*j + k + 1
    let words := JointProgram.historyWords prior tx roots[i]! last
    (Joint.digest JointProgram.Domain.history.tag (words.toList.map natWord)).toArray.map Fin.val
  let start := #[0,0,0,0]
  let first := advance start 0 0 roots[1]!
  let second := advance first 1 1 roots[2]!
  let third := advance second 2 2 roots[3]!
  let lane := fun n xs => do
    return (⟨a, pp, ⟨n, 0, ← state xs⟩⟩ : LaneData)
  let lanes := ![← lane 1 first, ← lane 2 second, ← lane 3 third]
  checkFile lanes path false
  if test then
    let bytes := (← IO.FS.readBinFile path).data.toList
    let swapped := advance (advance start 0 1 roots[1]!) 1 0 roots[2]!
    let altered := (Joint.root 5 0 [1,0] [12,22] [1,96]).toArray.map Fin.val
    for (name,n,xs) in [("transaction order",3,advance swapped 2 2 roots[3]!),
        ("step count",2,third), ("RAM",3,advance second 2 2 altered)] do
      let .error reason := verify ![lanes 0, lanes 1, ← lane n xs] bytes
        | throw (IO.userError s!"accepted altered {name}")
      IO.println s!"Rejected altered {name} ({reason})."

def main (args : List String) : IO Unit := do
  let test := args.head? == some "--test"
  let args := if test then args.drop 1 else args
  if let ["--change",dir,path] := args then
    return ← checkFile (← change dir) path test
  let [dir,path] := args
    | throw (IO.userError "expected [--test] (public directory, --reference, --mixed or --committed) proof.bin")
  if dir == "--mixed" then mixed path test
  else if dir == "--committed" then committed path test
  else if dir == "--reference" then checkFile (← reference ()) path test
  else checkFile (← registration dir) path test
