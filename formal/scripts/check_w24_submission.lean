import W24CreateTargets
import W24Plan
import W24MediumMatrixRows

set_option autoImplicit false

open Lean (FromJson fromJson? Json toJson)
open ProtogaLattice.Akita.Fresh24
open ProtogaLattice.Akita.Fresh24.Transaction
open Wire.Native
open NightstreamFPrime.Spec.Compression.Akita.Replay (payloadCoefficients)
open ProtogaLattice.Exec.IVC.HeterogeneousCreate (Run)
open ProtogaLattice.Exec.Memory (F)

local instance {n : Nat} : FromJson (Fin n) where
  fromJson? j := do
    let x ← j.getNat?
    if h : x < n then return ⟨x, h⟩ else throw s!"out of range: {x}"

local instance : FromJson UInt32 where
  fromJson? j := do
    let n ← j.getNat?
    if n < UInt32.size then return n.toUInt32 else throw s!"invalid method word: {n}"

local instance {n : Nat} {α : Type} [FromJson α] : FromJson (Fin n → α) where
  fromJson? j := do
    let xs : Array α ← fromJson? j
    if h : xs.size = n then return fun i => xs[i.val]'(h.symm ▸ i.isLt)
    else throw s!"expected {n} elements"

private structure Start where
  key : Root
  initial : List F
  carry : Fin 42 → F
  geometry : Fin 7 → Nat
  deriving FromJson

private structure Fixture where
  script : Method
  arguments : Root
  storage : Root
  methods : List Method
  starts : Fin 3 → Start
  runs : Fin 3 → List Nat
  inputs : List Nat
  coordinator : Root
  utxo : Root
  io : Root
  deriving FromJson

private def ledger (f : Fixture) (linked : Bool := false) : Wire.Ledger where
  tx := ⟨f.script, f.arguments, f.storage, f.methods⟩
  contract := (#v[45, 177, 225, 63, 69, 223, 29, 177, 107, 224, 31, 83, 198, 190, 32, 218,
    47, 225, 66, 203, 40, 69, 57, 150, 19, 240, 75, 96, 115, 97, 166, 156] : Vector UInt8 32).get
  headers :=
    let program : Fin 4 → UInt64 := if linked then
      ![3450659881796079633, 1911399133127780618, 10339737861457262849, 17521508216330842079]
    else
      ![10790900446047506127, 12355204981384624509, 15169313720526496775, 7498621538293050330]
    let profile := if linked then 2 else 1
    ![⟨2, program, 30, profile⟩, ⟨1, program, 23, profile⟩]
  methods := f.script :: f.methods
  start i :=
    let s := f.starts i
    ⟨s.key, s.initial, s.carry, if i = 2 then 32 else 47,
      if linked && i != 2 then 1 else s.geometry 5, s.geometry 5, s.geometry 6⟩

private def reject (l : Wire.Ledger) (bytes : ByteArray) (label : String) : IO Unit := do
  if (Wire.select l bytes).isSome then throw (IO.userError s!"selected {label}")

private def registeredSchedule : IO Factored.Small.Ideal.Schedule := do
  let dir := "akita296/native/forks/input/"
  let plan ← IO.ofExcept (parsePlan (← IO.FS.readFile (dir ++ "plan.tsv")))
  let profile := NightstreamFPrime.Spec.Compression.Akita.Replay.Profile.ofShape (root.shape 0) (root.fold 0)
  return { plan
           descriptor := ← IO.FS.readBinFile (dir ++ "descriptor.bin")
           root := #[⟨profile.vars, profile.bytes, payloadCoefficients (root.shape 0)⟩]
           zMax := 24576
           rice := 8 }

private def cborRoot (words : Root) : ByteArray :=
  (List.ofFn words).foldl (fun out word =>
    (List.range 8).foldl (fun b i => b.push (word.val >>> (8 * (7 - i))).toUInt8) (out.push 27))
    ByteArray.empty

private def replace (raw : ByteArray) (offset : Nat) (before after : ByteArray) : IO ByteArray := do
  let stop := offset + before.size
  unless raw.extract offset stop == before do throw (IO.userError s!"unexpected bytes at {offset}")
  return raw.extract 0 offset ++ after ++ raw.extract stop raw.size

local notation "E" => ProtogaLattice.Exec.Fq2 ProtogaLattice.Exec.Memory.fieldModulus 2

local instance : FromJson E where
  fromJson? j := do
    let (x, y) : F × F ← fromJson? j
    return ⟨x, y⟩

private def coordinates {rounds : Fin 2 → Nat} (fresh : (g : Fin 2) → Fin (rounds g) → E)
    (main : Fin 24 → E) : Json :=
  let coords := fun x : E => [x.re.val, x.im.val]
  Json.mkObj [
    ("fresh", toJson (List.ofFn fun g => (List.ofFn (fresh g)).map coords)),
    ("main", toJson ((List.ofFn main).map coords))]

private def points (d : DirectBytes.Draws) : Json := coordinates d.fresh d.main

private def row (key : Root) (j : Json) : Except String MatrixRow := do
  let pp : Root ← j.getObjValAs? _ "pp"
  unless pp = key do throw "matrix registration mismatch"
  let terms : List (F × List (Fin 4)) ← j.getObjValAs? _ "terms"
  return {
    terms := terms.map fun t => (⟨t.1, 0⟩, t.2)
    mask := ← j.getObjValAs? _ "mask"
    columns := ← j.getObjValAs? _ "public"
    weights := ← j.getObjValAs? _ "private"
  }

private def matrices {l : Wire.Ledger} (d : DirectBytes.Draws) (e : Wire.Entry l)
    (fixture : Json) (label : String) : Except String Evaluations := do
  let observed ← fixture.getObjVal? label
  unless (← observed.getObjVal? "points") == points d do throw s!"{label} matrix points differ"
  let rows : Fin 3 → Json ← observed.getObjValAs? _ "rows"
  let readRow := fun i => row (l.start i).key (rows i)
  let data : Fin 3 → MatrixRow := ![← readRow 0, ← readRow 1, ← readRow 2]
  return evaluateRows data e

private def checkMatrices {l : Wire.Ledger} (o replacement : Opening l) : IO Unit := do
  let file ← IO.FS.readFile "akita296/fixtures/w24_matrices.json"
  let fixture ← IO.ofExcept (Json.parse file)
  let d := o.draws
  let v ← IO.ofExcept (matrices d o.packet.entry fixture "create")
  unless v.check o.body d do
    throw (IO.userError s!"terminal checks failed: {v.fresh o.body d 0}, {v.fresh o.body d 1}, {v.scalar o.body d}")
  for i in List.finRange 3 do
    let cols := Function.update (v.constant i) 2 (v.constant i 2 + 1)
    let changed := { v with constant := Function.update v.constant i cols }
    if changed.check o.body d then throw (IO.userError s!"accepted changed public column for run {i}")
    let weights := Function.update (v.weights i) 0 (v.weights i 0 + 1)
    let changed := { v with weights := Function.update v.weights i weights }
    if changed.check o.body d then throw (IO.userError s!"accepted changed scalar weight for run {i}")
  let d' := replacement.draws
  let w ← IO.ofExcept (matrices d' replacement.packet.entry fixture "rebound")
  if w.fresh replacement.body d' 0 then throw (IO.userError "Fresh accepted rebound roots")
  IO.println "Both Fresh batches and the weighted scalar check passed. Rebound roots failed Fresh."

private def checkFields {n : Nat} (f : Fixture) (l : Wire.Ledger) (p : Wire.Submission)
    (input : Fin n → Root) (linked : Bool) : IO (Roots × Root) := do
  for i in List.finRange 3 do
    let g := if linked && i != 2 then ProtogaLattice.Params.WasmSize.medium.geometry
      else Wire.measuredGeometry i
    unless List.ofFn (f.starts i).geometry == [g.r, g.μ, g.wTs, g.bOps, g.bScan, g.n, g.sMax] do
      throw (IO.userError s!"memory geometry {i} differs")
    let c := p.claims i
    let fields := List.ofFn c.z0 ++ List.ofFn c.zn ++ c.finalState ++ List.ofFn c.finalWords
    unless c.steps.toNat :: c.segments.toNat :: fields.map Fin.val == f.runs i do
      throw (IO.userError s!"run {i} differs")
  let inputs := (List.ofFn fun i => List.ofFn (input i)).flatten
  unless inputs.map Fin.val == f.inputs do throw (IO.userError "proof inputs differ")
  let e := Wire.endpoints l p
  let some (roots, io) := read e | throw (IO.userError "invalid endpoints")
  unless decide (roots.coordinator = f.coordinator ∧ roots.utxo = f.utxo ∧ io = f.io) do
    throw (IO.userError "native roots or IO differ")
  unless check l.tx e do throw (IO.userError "create commitment mismatch")
  return (roots, io)

private def small (args : List String) : IO Unit := do
  let json ← IO.FS.readFile "akita296/fixtures/w24_create.json"
  let f : Fixture ← IO.ofExcept (Lean.Json.parse json >>= fromJson?)
  let l := ledger f
  let raw ← IO.FS.readBinFile "akita296/fixtures/w24_create.cbor"
  let some o := readOpening l raw | throw (IO.userError "submission rejected")
  let packet := o.packet
  let p : Wire.Submission := ⟨packet.entry.claims, packet.bytes⟩
  unless raw.size == 82534 && p.joint.size == 80543 && p.joint == raw.extract 1990 82533 do
    throw (IO.userError "joint bytes differ")
  let (roots, io) ← checkFields f l p packet.entry.inputs false
  let e := Wire.endpoints l p
  reject l (raw.set! 67 0) "changed create label"
  reject l (raw.set! 167 1) "changed coordinator header"
  reject l (raw.push 0) "trailing byte"
  reject l (raw.set! 1993 16) "wrong joint kind"
  let changed := { l.start 0 with initial := (l.start 0).initial.set 0 1 }
  reject { l with start := Function.update l.start 0 changed } raw "changed initial state"
  let carry := { l.start 2 with initialCarry := Function.update (l.start 2).initialCarry 0 1 }
  reject { l with start := Function.update l.start 2 carry } raw "changed interleaving carry"
  if check { l.tx with script := Function.update l.tx.script 0 0 } e then
    throw (IO.userError "accepted changed script")
  let c := p.claims 0
  let state := c.finalState.set 22 0
  let stale := { c with finalState := state }
  if Wire.claimsOK l { p with claims := Function.update p.claims 0 stale } then
    throw (IO.userError "accepted stale final digest")
  let forged := { c with finalState := state, zn := Run.wireDigest state c.finalWords }
  let altered := { p with claims := Function.update p.claims 0 forged }
  unless Wire.claimsOK l altered do throw (IO.userError "failed to rebind forged claim")
  let forgedEndpoints := Wire.endpoints l altered
  unless (read forgedEndpoints).isSome do throw (IO.userError "invalid forged endpoints")
  if check l.tx forgedEndpoints then throw (IO.userError "accepted forged root")
  let some (newRoots, _) := read forgedEndpoints | throw (IO.userError "missing altered roots")
  let nextCommitment := commitment l.tx newRoots
  let inter := p.claims 2
  let newState := List.ofFn nextCommitment ++ inter.finalState.drop 4
  let lastDigest := Run.wireDigest newState inter.finalWords
  let rebased ← replace raw 1532 (cborRoot io) (cborRoot nextCommitment)
  let rebased ← replace rebased 1494 (cborRoot inter.zn) (cborRoot lastDigest)
  let rebased ← replace rebased 482 ((cborRoot roots.coordinator).extract 0 9) ⟨#[0]⟩
  let rebased ← replace rebased 415 (cborRoot c.zn) (cborRoot forged.zn)
  let some replacement := readOpening l rebased | throw (IO.userError "rebound statement did not parse")
  unless replacement.packet.bytes == packet.bytes && o.body.akita.payload.size == 74107 do
    throw (IO.userError "modified proof bytes")
  match args with
  | ["--points", dir] =>
    IO.FS.writeFile (System.FilePath.mk dir / "create.json") (points o.draws).compress
    IO.FS.writeFile (System.FilePath.mk dir / "rebound.json") (points replacement.draws).compress
    return
  | [] => pure ()
  | _ => throw (IO.userError "usage: check_w24_submission.lean [--points DIR]")
  checkMatrices o replacement
  let schedule ← registeredSchedule
  match replacement.replay schedule with
  | .verdict .accept => throw (IO.userError "accepted rebound roots")
  | .verdict v => IO.println s!"Rebound roots rejected at {repr v}"
  | v => throw (IO.userError s!"rebound proof was malformed {repr v}")
  unless o.replay schedule = .verdict .accept do throw (IO.userError "Akita opening rejected")
  IO.println "Verified the original Small create Akita opening"

private def linkedMatrices {l : Wire.Ledger} (name : String) (o : Wire.Medium.Native.Opening l)
    (d : Pieces.V2.Linked.Draws) : IO Unit := do
  let file ← IO.FS.readFile "akita296/fixtures/w24_medium_matrices.json"
  let fixture ← IO.ofExcept (Json.parse file)
  let observed ← IO.ofExcept (fixture.getObjVal? name)
  unless (← IO.ofExcept (observed.getObjVal? "points")) == coordinates d.fresh d.main do
    throw (IO.userError s!"{name} matrix points differ")
  let rows : Fin 5 → Json ← IO.ofExcept (observed.getObjValAs? _ "rows")
  let readRow := fun i => IO.ofExcept (row (l.start (Wire.Medium.laneRun i)).key (rows i))
  let data : Fin 5 → MatrixRow := ![← readRow 0, ← readRow 1, ← readRow 2, ← readRow 3, ← readRow 4]
  let v := Wire.Medium.Native.evaluateRows data o.packet.entry
  if name != "create" then
    if v.fresh o.body d 0 then throw (IO.userError s!"Fresh accepted the {name} midpoint change")
    return
  unless v.check o.body d do
    throw (IO.userError s!"linked terminal checks failed: {v.fresh o.body d 0}, {v.fresh o.body d 1}, {v.scalar o.body d}")
  for i in List.finRange 5 do
    let cols := Function.update (v.constant i) 2 (v.constant i 2 + 1)
    let changed := { v with constant := Function.update v.constant i cols }
    if changed.check o.body d then throw (IO.userError s!"accepted changed public column for piece {i}")
    let weights := Function.update (v.weights i) 0 (v.weights i 0 + 1)
    let changed := { v with weights := Function.update v.weights i weights }
    if changed.check o.body d then throw (IO.userError s!"accepted changed scalar weight for piece {i}")
  IO.println "Linked Fresh and scalar equations passed. Rejected ten per-piece changes."

private def linked (dir : Option System.FilePath) : IO Unit := do
  let json ← IO.ofExcept (Json.parse (← IO.FS.readFile "akita296/fixtures/w24_medium_create.json"))
  let f : Fixture ← IO.ofExcept (fromJson? json)
  let mids : Fin 2 → Root ← IO.ofExcept (json.getObjValAs? _ "midpoints")
  let l := ledger f true
  let raw ← IO.FS.readBinFile "akita296/fixtures/w24_medium_create.cbor"
  let some o := Wire.Medium.Native.readOpening l raw | throw (IO.userError "failed to read Medium")
  let p : Wire.Submission := ⟨o.packet.entry.claims, o.packet.bytes⟩
  unless raw.size == 82942 && p.joint.size == 80874 && p.joint == raw.extract 1992 82866 do
    throw (IO.userError "Medium joint bytes differ")
  let _ ← checkFields f l p o.packet.entry.inputs true
  unless decide (o.packet.entry.midpoints = mids) do throw (IO.userError "midpoints differ")
  for name in ["create", "coordinator", "utxo"] do
    let (j, offset) : Fin 2 × Nat := if name == "coordinator" then (0, 82869) else (1, 82906)
    let changed := Function.update (mids j) 0 (mids j 0 + 1)
    let edited ← if name == "create" then pure raw else replace raw offset (cborRoot (mids j)) (cborRoot changed)
    let some v := Wire.Medium.Native.readOpening l edited | throw (IO.userError s!"failed to parse {name}")
    unless v.packet.bytes == p.joint do throw (IO.userError "updated joint proof")
    let expected := if name == "create" then mids else Function.update mids j changed
    unless decide (v.packet.entry.midpoints = expected) do throw (IO.userError "unexpected midpoint")
    let d := (Wire.Medium.Native.transcript (Wire.Medium.Native.runWords l v.packet.entry) v.body).1
    if let some path := dir then
      IO.FS.writeFile (path / s!"{name}.json") (coordinates d.fresh d.main).compress
    else
      linkedMatrices name v d
      let verdict := v.replay (← registeredSchedule)
      match verdict with
      | .verdict .accept => if name != "create" then throw (IO.userError s!"accepted changed {name}")
      | .verdict other => if name == "create" then throw (IO.userError s!"linked opening rejected {repr other}")
      | other => throw (IO.userError s!"{name} replay failed {repr other}")
      IO.println s!"Linked Medium {name} returned {repr verdict}"

def main (args : List String) : IO Unit := do
  match args with
  | ["--medium-points", dir] => linked (some dir)
  | ["--medium"] => linked none
  | _ => small args
