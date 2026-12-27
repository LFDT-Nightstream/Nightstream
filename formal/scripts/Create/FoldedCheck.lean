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

private def eqTable : List E → ℕ → Array E
  | [], n => Array.replicate n 1
  | r :: rest, n =>
    let tail := eqTable rest ((n+1)/2)
    Array.ofFn fun i : Fin n =>
      let w := tail[i.val / 2]?.getD 0
      if i.val % 2 = 1 then r * w else (1 - r) * w

private theorem tableSize (p : List E) (n : ℕ) : (eqTable p n).size = n := by
  cases p <;> simp [eqTable]

private theorem tableGet (p : List E) (n i : ℕ) (hi : i < (eqTable p n).size) :
    (eqTable p n)[i] = eqAt p i := by
  induction p generalizing n i with
  | nil => simp [eqTable, eqAt]
  | cons r t ih =>
    rw [tableSize] at hi
    have h : i / 2 < (eqTable t ((n+1)/2)).size := by rw [tableSize]; omega
    simp only [eqTable, Array.getElem_ofFn, Array.getElem?_eq_getElem h,
      Option.getD_some, ih _ _ h, eqAt]
    split <;> rfl

private structure CachedWeights where
  get : ℕ → E

private def weights (p : List E) (n : ℕ) : CachedWeights :=
  let a := eqTable p n
  ⟨fun i => if h : i < a.size then a[i] else eqAt p i⟩

private theorem weights_eq (p : List E) (n : ℕ) : (weights p n).get = eqAt p := by
  funext i
  dsimp only [weights]
  split
  · exact tableGet p n i _
  · rfl

private def positions (spans : Array Nat) : Array Nat :=
  (spans.foldl (fun (p : ℕ × Array Nat) w => (p.1 + w, p.2.push p.1)) (0,#[])).2

private def start (a : Assembly) (j : ℕ) : ℕ := (positions a.spans)[j]?.getD 0
private def width (a : Assembly) (j : ℕ) : ℕ := a.spans[j]?.getD 0

private def slot (blocks form : ℕ → E) (offset bits : ℕ) : E :=
  ∑ d ∈ Finset.range bits, (3 : E)^d *
    (if (offset+d)/64 < 2^19 then blocks ((offset+d)/64) * form ((offset+d)%64) else 0)

private def slotTable (a : Assembly) (blocks form : ℕ → E) : CachedWeights :=
  let offsets := positions a.spans
  withTab (fun i : Fin a.spans.size =>
    slot blocks form (offsets[i.val]?.getD 0) (width a i)) fun get =>
  ⟨fun c => if h : c < a.spans.size then get ⟨c,h⟩ else 0⟩

private def matrixCells (a : Assembly) (m : ℕ) := a.cells[m]?.getD #[]

private def coefficient (c : Cell) : E := Fq2.ofBase (Fin.ofNat Params.v1Modulus c.value)

private def publicWord (words : Array (Fin Params.v1Modulus)) (j : ℕ) : E :=
  if j = 0 then 1 else Fq2.ofBase (words[j-1]?.getD 0)

private def project (a : Assembly) (columns : ℕ → E) (point : Chunk 25)
    (words : Array (Fin Params.v1Modulus)) : (Fin 4 → E) × (Fin 4 → E) :=
  let rows := weights (List.ofFn point) (CreateHistory.Prover.endRow a.cells)
  withTab (fun m : Fin 4 =>
    (matrixCells a m).foldl (fun (p : E × E) c =>
      let w := rows.get c.row * coefficient c
      if c.col ≤ 8 then (p.1 + w * publicWord words c.col,p.2)
      else (p.1,p.2 + w * columns c.col)) (0,0)) fun get =>
  (fun i => (get i).1, fun i => (get i).2)

private def layout {k : Nat} (ns : Fin k → Nat) : Compress.Layout (claimCount ns) :=
  let steps := List.ofFn ns
  let row := (CompressedSchedule.pick steps).getD (0,0)
  { witness := fun i => ⟨i.val * 2^25,25⟩
    counts := fun i =>
      let cursor := CompressedSchedule.tableEnd (claimCount ns * 2^25)
        ((CompressedSchedule.longRuns steps).take i.val)
      let n := ns (claimAt ns i).1
      let width := CompressedSchedule.tableWidth n
      ⟨CompressedSchedule.afterTable cursor width - width, Nat.clog 2 (2 * (128 * (n-1)) + 1)⟩
    witnessVars := row.1
    spanVars := tableSpan steps
    keyBlockVars := 19 }

private def scalars {k : Nat} (ns : Fin k → Nat) : Compression.Verifier.Params Base E :=
  let l := layout ns
  { claims := claimCount ns
    shape := fun i =>
      let claim := claimAt ns i
      ⟨2^19, l.witness i, 0, claim.2, (ns claim.1 - 1) * 128 * (2-1), l.counts i⟩
    witnessVars := l.witnessVars
    spanVars := l.spanVars
    lookups := 4
    laneVars := 6
    rows := 17
    rowVars := 5
    keyBlockVars := l.keyBlockVars
    key := fun _ _ _ => 0
    matrices := 4
    matrixForm := fun _ _ _ _ _ => 0 }

private def publicClaim (p : Part) (fresh : FreshDraws) (running : Bool) : PublicClaim :=
  let cm := if running then p.running.cm else p.commitment
  ⟨fun i j => if h : i < 17 then
    if l : j < 64 then (cm ⟨i,h⟩).zcoeff ⟨j,l⟩ else 0 else 0,
   fun _ => 0, List.ofFn (if running then p.running.r else fresh.rho)⟩

section

variable {k : Nat} {st : Fin k → Statement} (file : CompressedVerifiedFile.File st)
local notation "ns" => (Statement.steps ∘ st)
local notation "P" => (scalars ns)

private def namedStatement : Compression.Verifier.Statement P :=
  file.arg.statement rfl fun i =>
    let c := claimAt ns i
    publicClaim (file.parts c.1) (file.draws.fresh c.1) c.2

private def words
    (lanes : Fin k → LaneData) (c : Fin k) (running : Bool) : Array (Fin Params.v1Modulus) :=
  if running then #[] else
    let output := LaneCost.UpdateInput.Fresh.hash (lanes c).pp (ns c)
      (st c).z0 (st c).zn (file.parts c).running
    Array.ofFn (Fin.append (file.parts c).input output)

private def projections (lanes : Fin k → LaneData) :
    Fin (claimCount ns) → (Fin 4 → E) × (Fin 4 → E) :=
  let d := file.draws
  let rho := List.ofFn d.rho
  let form := Compression.Algebra.lanes 64 d.delta (eqAt (rho.take 6))
  withTab (fun j : Fin 64 => conjugate 64 form j) fun conjugated =>
  let blocks := weights ((rho.take 25).drop 6) (2^19)
  fun i : Fin (claimCount ns) =>
    let (c, running) := claimAt ns i
    let a := (lanes c).circuit
    let point := if running then (file.parts c).running.r else (d.fresh c).rho
    let columns := slotTable a blocks.get (fun j => conjugated (Fin.ofNat 64 j))
    project a columns.get point (words file lanes c running)

private def freshRounds (c : Fin k) : Bool :=
  let msgs := file.arg.fresh c
  let rho := (file.draws.fresh c).rho
  checkRounds msgs rho 0 == some (CompressedVerifiedFile.lastRound msgs rho)

private def namedCheck (i : Fin (claimCount ns)) (terms : Fin 4 → E) : Bool :=
  let (c, running) := claimAt ns i
  if running then runningCheck (file.parts c).running terms (file.arg.named i)
  else
    let fresh := file.draws.fresh c
    CompressedVerifiedFile.lastRound (file.arg.fresh c) fresh.rho ==
      freshValue fresh terms (file.arg.named i)

private def matrixSum (terms : Fin (claimCount ns) → Fin 4 → E) : E :=
  let g := (file.draws.aggregate file.arg P rfl).challenges
  let rho := List.ofFn file.draws.rho
  ∑ i, (Compression.Verifier.uses P g rho i).coefficient *
    ∑ j : Fin 4, g.omega ^ (18+j.val) * terms i j

private def lookupOK (t : Fin 4 → Base) (i : Fin (claimCount ns)) : Bool :=
  let s := (P).shape i
  !s.lookup || (List.finRange 4).all fun k =>
    (List.range (2*s.bound+1)).all fun v => t k != Compression.Verifier.tableValue s.bound v

private def terminal (lanes : Fin k → LaneData) : Except String Unit :=
  let a := file.arg
  let s := namedStatement file
  let d := file.draws.aggregate a P rfl
  let g := d.challenges
  let rho := List.ofFn d.rho
  let zeta := List.ofFn d.zeta
  let main := CompressedVerifiedFile.lastRound a.rounds.2 d.rho
  let key := CompressedVerifiedFile.lastRound a.keyRounds.2 d.zeta
  if a.rounds.1.val != (P).witnessVars || a.keyRounds.1.val != 25 then .error "wrong round counts"
  else if checkRounds a.rounds.2 d.rho (Compression.Verifier.claimedSum P s g) != some main then
    .error "main sum-check rejected"
  else if checkRounds a.keyRounds.2 d.zeta a.keyPart != some key then .error "key sum-check rejected"
  else if !(List.range 5).all (fun i => 1 + g.omega ^ (2^i) != 0) then .error "singular opening row"
  else if key != rowScale 5 g.omega * a.keyValue *
      weightAt 64 6 (Compression.Verifier.laneForm P g rho) (Compression.Verifier.uses P g rho) zeta then
    .error "key terminal rejected"
  else if !(List.finRange k).all (freshRounds file) then .error "fresh sum-check rejected"
  else if !(List.finRange (claimCount ns)).all (lookupOK (st := st) d.tau) then
    .error "lookup challenge is a table entry"
  else
    withTab (projections file lanes) fun values =>
    if !(List.finRange (claimCount ns)).all (fun i => namedCheck file i (values i).1) then
      .error "named claim rejected"
    else if main != a.mainFinal g.psi (fun j => algebraMap Base E (d.tau j))
        (Compression.Verifier.lowAt P rho) (Compression.Verifier.checkAt P g rho)
        (Compression.Verifier.sumAt P g rho) (matrixSum file (fun i => (values i).2))
        (Compression.Verifier.closedPart P s d.tau g rho) then
      .error "main terminal rejected"
    else .ok ()

end

private def verify {k : Nat} (lanes : Fin k → LaneData) (bytes : Bytes) : Except String Unit := do
  let some key := Key.read key30Bytes | throw "invalid registered key"
  let st := fun i => (lanes i).statement
  let some file := CompressedVerifiedFile.read st key (fun i => (lanes i).pp) bytes
    | throw "invalid framing, schedule or transcript"
  terminal file lanes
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

def CreateHistory.verifyCreateFile (args : List String) : IO Unit := do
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
