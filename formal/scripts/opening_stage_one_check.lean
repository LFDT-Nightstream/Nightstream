import ProtogaLattice.Proofs.Compression.Opening.StageOne
import ProtogaLattice.Proofs.Compression.Opening.Pinned.Rows

/-!
# Lean's Stage 1 check on a real opening

The Lean side of the Stage 1 test of DR-053, section 12.

    lake env lean --run scripts/opening_stage_one_check.lean <map> <session> <opening> <log> <rows> <out> [<mutants>]

`<map>`, `<session>`, `<opening>` and `<log>` are those of `opening_channel_check.lean`.
`<rows>` is the verifier's own record of the transcript's entries, one line for each:
`record kind=<k> family=<f> invocation=<i> level=<l> stage=<s> round=<r> ... detail=<d> ...`,
with kind 1 a public string, 3 an item, 4 a challenge, 5 and 7 a nonce and 6 the word of a
proof of work. An item of no atoms is no item of the stream. The script uses it to name the transcript's entries.

For each fold level the script decodes the challenges with `OpeningStageOne.pool`, runs
`OpeningStageOne.productStages` and, on a level with a leaf stage, `OpeningStageOne.accepts`
at each number of ring coordinates, and writes which numbers accept. It compares the claim
that Lean computes before each stage with the public string that the verifier absorbed
there.

With `<mutants>`, lines of `<name> <offset> <removed bytes> <inserted hex or ->`, it reruns
the level's check on each mutant whose change lies in a Stage 1 item of children's claims or
in a range image, and writes `<name> accepts|rejects <items>`, `<items>` counting that item.
-/

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.IVC.Lane.OpeningStream
  ProtogaLattice.Exec.IVC.Lane.OpeningVerifier ProtogaLattice.Exec.IVC.Lane.OpeningPinned
  ProtogaLattice.Exec.IVC.Lane.OpeningKeccak ProtogaLattice.Exec.IVC.Lane.OpeningStageOne
  ProtogaLattice.Exec.IVC.Lane.CompressedArgument ProtogaLattice.Exec.IVC.Lane.CompressedPrefix

def hexDigit (c : Char) : ℕ :=
  if c.isDigit then c.toNat - 48 else c.toNat - 87

def hexBytes (text : String) : Bytes :=
  let rec go : List Char → Bytes
    | hi :: lo :: rest => UInt8.ofNat (16 * hexDigit hi + hexDigit lo) :: go rest
    | _ => []
  go text.toList

def stepsOf : String → Option (List Step)
  | "one_block" => some OneBlock.steps
  | "two_tables" => some TwoTables.steps
  | "one_accumulator" => some OneAccumulator.steps
  | _ => none

structure Entry where
  kind : ℕ
  family : ℕ
  invocation : ℕ
  level : ℕ
  stage : ℕ
  round : ℕ
  detail : ℕ
  atoms : ℕ
  deriving BEq

def entryOf (line : String) : Option Entry :=
  let value (name : String) : ℕ :=
    ((line.splitOn " ").filterMap fun part =>
      match part.splitOn "=" with
      | [key, number] => if key == name then number.toNat? else none
      | _ => none).headD 0
  if line.startsWith "record " then
    some ⟨value "kind", value "family", value "invocation", value "level", value "stage",
      value "round", value "detail", value "atoms"⟩
  else none

def publicStrings (log : Array String) : Array (List Bytes) × Array Bytes := Id.run do
  let mut publics : Array (List Bytes) := #[[]]
  let mut inOrder : Array Bytes := #[]
  let mut lengthBefore := false
  for line in log do
    let parts := line.splitOn " "
    let operation := parts.headD ""
    if operation == "absorb-public" then
      if inOrder.size > 0 then
        publics := publics.modify (publics.size - 1) (· ++ [hexBytes (parts.getD 1 "")])
      inOrder := inOrder.push (hexBytes (parts.getD 1 ""))
      lengthBefore := false
    else if operation == "absorb-item" && lengthBefore then
      lengthBefore := false
    else
      publics := publics.push []
      lengthBefore := operation == "absorb-length"
  return (publics, inOrder)

def finalState (ch : Channel OpeningKeccak.State) :
    (steps : List Step) → OpeningKeccak.State → Values (slots steps) → Option OpeningKeccak.State
  | [], st, _ => some st
  | .recv s :: rest, st, v => finalState ch rest (ch.absorb st s v.1) v.2
  | .grind bits s :: rest, st, v =>
      if grindAccepts bits (ch.work (ch.absorb st s v.1)).1 then
        finalState ch rest (ch.work (ch.absorb st s v.1)).2 v.2
      else none
  | .draw bytes :: rest, st, v => finalState ch rest (ch.squeeze st bytes).2 v

def elementsOf : Event → List E
  | .item (.fields _) value => paired (List.ofFn value)
  | _ => []

def messageOf : Event → Bytes
  | .challenge bytes tape => (List.finRange bytes).map fun i => UInt8.ofNat (tape i).val
  | _ => []

def elementBytes (x : E) : Bytes :=
  bytesOf (UInt64.ofNat x.re.val) ++ bytesOf (UInt64.ofNat x.im.val)

structure LevelRun where
  rounds : ℕ
  tau : ℕ
  basis : ℕ
  arities : List ℕ
  hasLeaf : Bool
  rings : List ℕ
  claims : List (ℕ × E)

/-- Stage 1 of a level on the named entries of a transcript, at each number of ring
coordinates. -/
def levelRun (named : Array (Entry × Event)) (level : ℕ) : LevelRun :=
  let events (keep : Entry → Bool) : List Event := (named.toList.filter fun pair => keep pair.1).map (·.2)
  let roundsOf (stage : ℕ) : List (List E × E) :=
    (events fun e => e.kind == 3 && e.family == 1 && e.invocation == 1 && e.level == level
        && e.stage == stage).map elementsOf |>.zip
      ((events fun e => e.kind == 4 && e.family == 103 && e.invocation == 1 && e.level == level
        && e.stage == stage).map fun event => ((pool 1 (messageOf event)).getD []).headD 0)
  let childrenOf (stage : ℕ) : List E :=
    (events fun e => e.kind == 3 && e.family == 4 && e.level == level && e.stage == stage
      && e.detail == 1).flatMap elementsOf
  let gammaOf (stage : ℕ) : E :=
    ((events fun e => e.kind == 4 && e.family == 109 && e.level == level && e.stage == stage).flatMap
      fun event => (pool 1 (messageOf event)).getD []).headD 0
  let stageCount := ((List.range 4).filter fun stage => (roundsOf stage).length > 0).length
  let productCount := ((List.range 4).filter fun stage => (childrenOf stage).length > 0).length
  let stages : List ProductStage := (List.range productCount).map fun stage =>
    ⟨(((roundsOf stage).headD ([], 0)).1).length, roundsOf stage, childrenOf stage, gammaOf stage⟩
  let basis := 8 * (stages.map (·.arity)).prod
  let rounds := (roundsOf 0).length
  let tau := ((events fun e => e.kind == 4 && e.family == 107 && e.level == level).flatMap
    fun event => (pool rounds (messageOf event)).getD [])
  let image := ((events fun e => e.kind == 3 && e.family == 4 && e.level == level
    && e.detail == 2 && e.stage == productCount).flatMap elementsOf).headD 0
  let hasLeaf : Bool := decide (stageCount > productCount)
  let rings := (List.range (rounds + 1)).filter fun ring =>
    if hasLeaf then accepts ring basis tau stages (roundsOf productCount) image
    else (productStages ⟨equalityPoint ring tau, 0, [1]⟩ stages).isSome
  let claims := (List.range stageCount).filterMap fun stage =>
    (productStages ⟨equalityPoint (rings.headD 0) tau, 0, [1]⟩ (stages.take stage)).map
      fun start => (stage, start.claim)
  ⟨rounds, tau.length, basis, stages.map (·.arity), hasLeaf, rings, claims⟩

def itemStarts : (items : List Slot) → Values items → ℕ → List ℕ
  | [], _, _ => []
  | s :: rest, v, start => start :: itemStarts rest v.2 (start + (s.codec.encode v.1).length)

def main (args : List String) : IO UInt32 := do
  let name :: session :: opening :: log :: rows :: out :: more := args
    | throw (IO.userError "usage: <map> <session> <opening> <log> <rows> <out> [<mutants>]")
  let some steps := stepsOf name | throw (IO.userError "no such map")
  let bytes := (← IO.FS.readBinFile opening).toList
  let (publics, inOrder) := publicStrings (← IO.FS.lines log)
  let binding := inOrder.getD 0 []
  let descriptor := (binding.drop 40).take (wordOf ((binding.drop 32).take 8)).toNat
  let preamble := AkitaRootSponge.preamble session.toUTF8.toList descriptor
  let between : List Event → List Bytes := fun events => publics.getD events.length []
  let ch := channel between
  let some values := (stream (slots steps)).exact bytes | throw (IO.userError "opening refused")
  let some final := finalState ch steps (start between preamble) values
    | throw (IO.userError "a proof of work fails")
  let entries := ((← IO.FS.lines rows).toList.filterMap entryOf).toArray
  let named := (entries.toList.filter fun e => e.kind != 1 && !(e.kind == 3 && e.atoms == 0)).toArray.zip final.events.reverse.toArray
  let publicNamed := (entries.toList.filter (·.kind == 1)).toArray.zip inOrder
  let handle ← IO.FS.Handle.mk out .write
  handle.putStrLn s!"entries {entries.size}, events {final.events.length}, named {named.size}, public strings {inOrder.size}, named {publicNamed.size}"
  let levels := ((entries.toList.filter fun e => e.kind == 4 && e.family == 107).map (·.level))
  let mut sameClaims := 0
  let mut claims := 0
  let mut accepted := 0
  let mut leafLevels := 0
  let mut productLevels := 0
  let mut ringOf : Array ℕ := #[]
  for level in levels do
    let run := levelRun named level
    ringOf := ringOf.push (run.rings.headD 0)
    for (stage, claim) in run.claims do
      let logged := (publicNamed.toList.filter fun pair => pair.1.family == 1
        && pair.1.invocation == 1 && pair.1.level == level && pair.1.stage == stage).map (·.2)
      claims := claims + 1
      if logged == [elementBytes claim] then sameClaims := sameClaims + 1
    if run.hasLeaf then leafLevels := leafLevels + 1 else if run.arities.length > 0 then productLevels := productLevels + 1
    if run.rings.length > 0 then accepted := accepted + 1
    handle.putStrLn s!"level {level}: rounds {run.rounds}, tau {run.tau}, basis {run.basis}, product stages {run.arities}, leaf stage {run.hasLeaf}, accepting ring coordinates {run.rings}"
  handle.putStrLn s!"levels {levels.length}, with a leaf stage {leafLevels}, product stages only {productLevels}, accepted {accepted}"
  handle.putStrLn s!"claims before a stage {sameClaims} of {claims} the same as the absorbed public string"
  let [mutants] := more | return 0
  let starts := (itemStarts (slots steps) values 0).toArray
  let itemEntries := (named.toList.zipIdx.filter fun pair => pair.1.1.kind != 4 && pair.1.1.kind != 6).toArray
  for line in (← IO.FS.lines mutants) do
    let [mutant, offset, removed, inserted] := line.splitOn " "
      | throw (IO.userError s!"no mutant: {line}")
    let offset := offset.toNat!
    let item := (starts.toList.filter (· ≤ offset)).length - 1
    let some ((entry, event), position) := itemEntries[item]? | continue
    if !(entry.kind == 3 && entry.family == 4 && (entry.detail == 1 || entry.detail == 2)) then continue
    let .item slot _ := event | continue
    let changed := bytes.take offset ++ hexBytes inserted ++ bytes.drop (offset + removed.toNat!)
    match slot.codec.read (changed.drop (starts.getD item 0)) with
    | none => handle.putStrLn s!"{mutant} refuses {item}"
    | some (value, _) =>
      let run := levelRun (named.set! position (entry, .item slot value)) entry.level
      let ring := ringOf.getD ((levels.idxOf entry.level)) 0
      handle.putStrLn s!"{mutant} {if run.rings.contains ring then "accepts" else "rejects"} {item + 1} level {entry.level} stage {entry.stage} {if entry.detail == 1 then "children" else "image"}"
  return 0
