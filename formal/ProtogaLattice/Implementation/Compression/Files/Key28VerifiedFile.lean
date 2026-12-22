import ProtogaLattice.Implementation.Compression.Argument.Key28Clear
import ProtogaLattice.Implementation.Compression.Files.VerifiedFile
import ProtogaLattice.Implementation.Compression.Key.Key28Bytes

/-! # Rank-16 kind-15 verification above the joint opening -/

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open Circuit Key28Transcript Compression.Algebra
open CompressedArgument (Bytes Base OpeningRequest)
open CompressedVerifiedFile (lastRound)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {k : ℕ} (st : Fin k → Statement) (key : Key) (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → State)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "width" => Key28Schedule.tableSpan (List.ofFn ns)

structure ReplayedFile where
  file : File st
  row : ℕ × ℕ
  draws : Draws k (claimCount ns) width file.main.1.val file.keyRounds.1.val

def File.runWords {st : Fin k → Statement} (f : File st) (pp : Fin k → State) (i : Fin k) :=
  registeredParts (pp i) (st i) (f.parts i)

def replayRead (bs : Bytes) : Option (ReplayedFile st) := do
  let f ← read st key vkBytes ranks pp bs
  let row ← Key28Schedule.pick (List.ofFn ns)
  guard (row.1 == key.mainRounds)
  let draws ← replay key (f.runWords pp) row f
  return ⟨f,row,draws⟩

variable {e : ℕ} (h8 : 4+4 < 2^e) (seed : Bytes) (B : Block Params.v1Modulus 4) (spans : List Span)
  (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 seed B spans) k))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
    Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))

local notation "X" => v2Key28LaneIVC h8 seed B spans
local notation "params" => S.argParams ns
local notation "vf" => S.vf ns

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

noncomputable def ReplayedFile.runs (rf : ReplayedFile st) : Runs (Key28.lanes X k) :=
  rf.file.runs h8 seed B spans

noncomputable def ReplayedFile.path (rf : ReplayedFile st) : Replay h8 seed B spans S rf.file :=
  let d := rf.draws
  let aggregate : AggregateDraws rf.file params := {
    tau := fun i => ((d.tau (Fin.cast four i)).val : Base)
    challenges := ((d.mu,d.omega,d.delta,0), (fun i => d.psi (Fin.cast four i)),
      (d.xi,d.lambda), fun i => d.beta (Fin.cast span i))
    rho := d.rho
    column := d.column
    zeta := d.zeta }
  ⟨d.fresh, fun c => lastRound (rf.file.fresh c) (d.fresh c).rho, aggregate,
    lastRound rf.file.main.2 d.rho, lastRound rf.file.keyRounds.2 d.zeta⟩

/-- Check the selected row, replayed session, ordered key, witness and inverse requests, and proof bytes. -/
abbrev VerifyOpening := Key → (ℕ × ℕ) → Bytes → (Fin 3 → OpeningRequest) → Bytes → Bool

variable (verifyOpening : VerifyOpening)

local notation "pathOf" => ReplayedFile.path st h8 seed B spans S four span
local notation "runsOf" => ReplayedFile.runs st h8 seed B spans

noncomputable def ReplayedFile.requests (rf : ReplayedFile st) : Fin 3 → OpeningRequest :=
  let d := (pathOf rf).aggregate
  rf.file.openings key.commitment (rowPoint 4 d.challenges.omega) (List.ofFn d.rho) (List.ofFn d.zeta)
    d.column width (vf).zeros

open Classical in
noncomputable def accepted (rf : ReplayedFile st) : Bool :=
  vkBytes == Key28Transcript.key28Bytes && seed == ScheduledFile.pinnedSeed && key.commitmentBytes == 471 &&
    S.rowVars == 4 && (vf).zeros == rf.row.2 - width - 2 &&
    decide (Passing h8 seed B spans S rf.file (pathOf rf) four) &&
    verifyOpening key rf.row rf.draws.sessionBytes (rf.requests st key h8 seed B spans S four span)
      rf.file.opening.2.val

noncomputable def checked (bs : Bytes) : Option (ReplayedFile st) :=
  (replayRead st key vkBytes ranks (fun _ => (X).ppElems) bs).filter
    (accepted st key vkBytes h8 seed B spans S four span verifyOpening)

noncomputable def verifyRegisteredBits (input : List Bool) : Option (Runs (Key28.lanes X k)) := do
  let bs ← AdaptiveFoldGame.readOctets input
  let rf ← checked st key vkBytes ranks h8 seed B spans S four span verifyOpening bs
  return runsOf rf

end ProtogaLattice.Exec.IVC.Lane.Key28File

namespace ProtogaLattice.Exec.IVC.Key28

open Circuit Lane Lane.CompressedArgument Compress Math
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {ℓz : ℕ}

structure Config (k : ℕ) where
  st : Fin k → Key28File.Statement
  vkBytes : Bytes
  ranks : Fin k → ℕ
  pp : Fin k → Key28File.State
  commitment : Bytes
  setupPrefixes : Bytes
  layout : (steps : Fin k → ℕ) → Layout (claimCount steps)
  zeros : (Fin k → ℕ) → ℕ
  commitmentBytes : ℕ

variable {k : ℕ} (X : Shape ℓz) (cfg : Config k) (wire : Bytes)

def Config.key (config : Config k) : Key28File.Key :=
  ⟨config.commitment, config.setupPrefixes, config.commitmentBytes,
    (config.layout (fun i => (config.st i).steps)).witnessVars⟩

def Gate (runs : Runs (lanes X k)) : Prop :=
  ∃ f, Key28File.read cfg.st cfg.key cfg.vkBytes cfg.ranks cfg.pp wire = some f ∧
    (∀ i, cfg.pp i = X.ppElems) ∧
    ∀ i, (runs i).steps = (cfg.st i).steps ∧
      List.ofFn (runs i).z0 = List.ofFn (cfg.st i).z0 ∧
      List.ofFn (runs i).zn = List.ofFn (cfg.st i).zn ∧
      (runs i).running = (f.parts i).running ∧ (runs i).fresh.1 = (f.parts i).commitment ∧
      (List.ofFn (runs i).fresh.2).take 4 = List.ofFn (f.parts i).input

def Config.pinned (config : Config k) (Y : Shape ℓz) : Config k :=
  { config with vkBytes := Key28Transcript.key28Bytes, pp := fun _ => Y.ppElems }

def runningBound (steps : Fin k → ℕ) (c : Fin k) : ℕ :=
  (steps c - 1) * 128 * (X.b - 1)

def setup (idx : X.idx = binEquiv 6) : RadixCompressSetup 7 (lanes X k) where
  A := X.key
  key := fun _ => rfl
  idx := fun _ => idx
  boundFn := runningBound X
  gate := Gate X cfg wire
  lookups := 4
  rowVars := 4
  layout := cfg.layout
  columnVars := fun _ => 2
  zeros := cfg.zeros

abbrev registeredLayout (row : ℕ × ℕ) (steps : Fin k → ℕ) := Key28Schedule.placedLayout row steps

def registered (st : Fin k → Key28File.Statement) (row : ℕ × ℕ)
    (commitment prefixes : Bytes) (size : ℕ) (vkBytes : Bytes) (ranks : Fin k → ℕ)
    (pp : Fin k → Key28File.State) : Config k where
  st := st
  vkBytes := vkBytes
  ranks := ranks
  pp := pp
  commitment := commitment
  setupPrefixes := prefixes
  commitmentBytes := size
  layout := registeredLayout row
  zeros steps := row.2 - (registeredLayout row steps).spanVars - 2

variable (h8 : 4 + 4 < 2^ℓz) (B : Block Params.v1Modulus 4) (spans : List Span) (raw : List Bool)
local notation "Y" => v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans

def registeredSetup : RadixCompressSetup 7 (lanes Y k) :=
  setup Y (cfg.pinned Y) ((AdaptiveFoldGame.readOctets raw).getD []) rfl

end ProtogaLattice.Exec.IVC.Key28

namespace ProtogaLattice.Exec.IVC.Lane.Key28File

open Circuit CompressedArgument
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

variable {k e : ℕ} (st : Fin k → Statement) (commitment prefixes : Bytes)
  (h8 : 4 + 4 < 2^e) (B : Block Params.v1Modulus 4) (spans : List Span)

local notation "X" => v2Key28LaneIVC h8 ScheduledFile.pinnedSeed B spans

def stockConfig (row : ℕ × ℕ) : Key28.Config k :=
  Key28.registered st row commitment prefixes 471 Key28Transcript.key28Bytes
    (fun _ => 16) (fun _ => (X).ppElems)

def stockSetup (row : ℕ × ℕ) (raw : List Bool) : RadixCompressSetup 7 (Key28.lanes X k) :=
  Key28.registeredSetup (stockConfig st commitment prefixes h8 B spans row) h8 B spans raw

/-- Verify a kind-15 file for the first fitting row and the registered recursive key. -/
noncomputable def verifyStockRegisteredBits (verifyOpening : VerifyOpening) (raw : List Bool) :
    Option (Runs (Key28.lanes X k)) := do
  let row ← Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st))
  let key : Key := ⟨commitment, prefixes, 471, row.1⟩
  let setup := stockSetup st commitment prefixes h8 B spans row raw
  verifyRegisteredBits st key Key28Transcript.key28Bytes (fun _ => 16)
    h8 ScheduledFile.pinnedSeed B spans setup rfl rfl verifyOpening raw

end ProtogaLattice.Exec.IVC.Lane.Key28File
