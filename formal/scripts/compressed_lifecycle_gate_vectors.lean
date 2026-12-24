import ProtogaLattice.Proofs.IVC.CompressedLifecycleGate
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-! # Compressed lifecycle gate vectors: wire dispatch, profile gates and statements -/

namespace CompressedLifecycleGateVectors

open Lean (Json)
open ProtogaLattice ProtogaLattice.Exec.WireEnvelope ProtogaLattice.Exec.CompressedLifecycleGate
open ProtogaLattice.Exec.IVC.Lane.CompressionKey

/-- A run's profile and blocks under the name `tests/compressed_lifecycle_gate_vectors.rs` builds
its `LaneIvcKey` from. -/
structure Lane where
  label : String
  profile : RunProfile
  blocks : ℕ

/-- `Profile::V1` at v1's `2^19` blocks. -/
def v1 : Lane := ⟨"v1", RunProfile.ofParams Params.v1, Params.v1.m⟩

/-- `Profile::V2_RADIX7_KEY28` at `2^18` blocks. -/
def key28 : Lane := ⟨"key28", RunProfile.ofParams Params.v2Key28, Params.v2Key28.m⟩

/-- `Profile::V2_TERNARY_KEY28` at `2^18` blocks. -/
def key28Ternary : Lane :=
  ⟨"key28_ternary", RunProfile.ofParams Params.v2Key28Ternary, Params.v2Key28Ternary.m⟩

/-- `Profile::V2_RADIX7_KEY28.with_op_bound(128)` at `2^18` blocks. -/
def key28Op128 : Lane := ⟨"key28_op128", RunProfile.mk 16 4 64 128, 2 ^ 18⟩

/-- `Profile::V1` at the tests' 512 blocks. -/
def v1Small : Lane := ⟨"v1_small", RunProfile.ofParams Params.v1, 512⟩

/-- `Profile::V1.with_max_folds(32)` at `2^19` blocks. -/
def v1Folds32 : Lane := ⟨"v1_folds32", RunProfile.mk 17 2 32 128, 2 ^ 19⟩

/-- `Profile::V1.with_kappa(16)` at `2^19` blocks (isolates rank rejection from block count). -/
def v1Kappa16 : Lane := ⟨"v1_kappa16", RunProfile.mk 16 2 64 128, 2 ^ 19⟩

/-- `Profile::V2_RADIX7_KEY28.with_kappa(17)` at `2^18` blocks (isolates rank rejection). -/
def key28Kappa17 : Lane := ⟨"key28_kappa17", RunProfile.mk 17 4 64 27, 2 ^ 18⟩

def lanes : List Lane :=
  [v1, key28, key28Ternary, key28Op128, v1Small, v1Folds32, v1Kappa16, key28Kappa17]

structure Statement where
  lane : Lane
  run : Run

def zeros : List ℕ := [0, 0, 0, 0]

def runOf (lane : Lane) (version : UInt8) (steps : ℕ) (z0 : List ℕ := zeros)
    (zn : List ℕ := zeros) : Statement :=
  ⟨lane, Run.mk lane.profile lane.blocks version 4 (lane.profile.ncB == 2) steps z0 zn⟩

def v1Run (steps : ℕ) : Statement := runOf v1 1 steps

def key28Run (steps : ℕ) : Statement := runOf key28 1 steps

/-- A verification key under the name the Rust replay loads its pinned key from. -/
structure VKey where
  label : String
  record : KeyRecord

/-- `key30.vk`. -/
def keyV1 : VKey := ⟨"v1", registeredKey Params.v1 [] []⟩

/-- `key28.vk`. -/
def keyKey28 : VKey := ⟨"key28", (Exec.IVC.Lane.Key28File.Key.mk [] [] 0 0).record⟩

/-- `key28_direct.vk`. -/
def keyKey28Direct : VKey := ⟨"key28_direct", KeyRecord.mk (2 ^ 18) 16 SetupMode.direct [] []⟩

/-- `key20.vk`, the tests' key of 512 blocks. -/
def keyTestSmall : VKey := ⟨"test_small", KeyRecord.mk 512 17 SetupMode.recursive [] []⟩

def keys : List VKey := [keyV1, keyKey28, keyKey28Direct, keyTestSmall]

structure GateCase where
  name : String
  entry : EntryPoint
  key : VKey
  runs : List Statement
  wire : List UInt8
  expected : String
  extra : List (String × Json)

def general (version : UInt8) : List UInt8 :=
  encodeEnvelope Kind.compressedFinalProof version []

def freshOnly (version : UInt8) : List UInt8 :=
  encodeEnvelope Kind.factoredFreshProof version []

def header (kind version : UInt8) : List UInt8 := [80, 71, 76, kind, version]

def onEntry (name : String) (entry : EntryPoint) (key : VKey) (runs : List Statement)
    (wire : List UInt8) (expected : String) : GateCase :=
  ⟨name, entry, key, runs, wire, expected, []⟩

def onDefault (name : String) (runs : List Statement) (wire : List UInt8) (expected : String) :
    GateCase :=
  onEntry name EntryPoint.defaultV1 keyV1 runs wire expected

def onKey28 (name : String) (runs : List Statement) (wire : List UInt8) (expected : String) :
    GateCase :=
  onEntry name EntryPoint.optInKey28 keyKey28 runs wire expected

def entryName : EntryPoint → String
  | EntryPoint.defaultV1 => "default_v1"
  | EntryPoint.optInKey28 => "opt_in_key28"

def modeName : ProofMode → String
  | ProofMode.general => "general"
  | ProofMode.freshOnly => "fresh_only"

def setupName : SetupMode → String
  | SetupMode.recursive => "recursive"
  | SetupMode.direct => "direct"

def statementName : StatementReject → String
  | StatementReject.stateWidth => "state_width"
  | StatementReject.steps => "steps"

def argumentName : ArgumentReject → String
  | ArgumentReject.keyMode => "key_mode"
  | ArgumentReject.keySize => "key_size"
  | ArgumentReject.runBlocks => "run_blocks"
  | ArgumentReject.runProfile => "run_profile"

def formatName : FormatError → String
  | FormatError.header => "header"
  | FormatError.version _ => "version"
  | FormatError.length => "length"
  | FormatError.nonCanonical => "non_canonical"

def codecName : CodecReject → String
  | CodecReject.format error => formatName error
  | CodecReject.invalid => "invalid"

def rejectClass : Reject → String
  | Reject.run index reason => s!"run/{index}/{statementName reason}"
  | Reject.encoding reason => s!"encoding/{codecName reason}"
  | Reject.argument reason => s!"argument/{argumentName reason}"

def verdictClass : Except Reject Admission → String
  | Except.ok _ => "accept"
  | Except.error reject => rejectClass reject

def nat (n : ℕ) : Json := Lean.toJson n

def text : Option String → Json
  | some value => Json.str value
  | none => Json.null

def profileFields (profile : RunProfile) (blocks : ℕ) : List (String × Json) :=
  [("kappa", nat profile.kappa), ("nc_b", nat profile.ncB), ("max_folds", nat profile.maxFolds),
    ("op_bound", nat profile.opBound), ("blocks", nat blocks)]

def runJson (statement : Statement) : Json :=
  Json.mkObj ([("profile", Json.str statement.lane.label)] ++
    profileFields statement.run.profile statement.run.blocks ++
    [("version", nat statement.run.version.toNat), ("state_width", nat statement.run.stateWidth),
      ("direct_layout", Json.bool statement.run.directLayout), ("steps", nat statement.run.steps),
      ("z0", Lean.toJson statement.run.z0), ("zn", Lean.toJson statement.run.zn)])

def keyJson (key : VKey) : Json :=
  Json.mkObj [("name", Json.str key.label), ("blocks", nat key.record.blocks),
    ("kappa", nat key.record.kappa), ("mode", Json.str (setupName key.record.mode))]

def envelopeJson (wire : List UInt8) : Json :=
  match decodeEnvelope wire with
  | some (kind, version, _) =>
    Json.mkObj [("kind", nat kind.byte.toNat), ("version", nat version.toNat)]
  | none => Json.null

def foundField : CodecReject → List (String × Json)
  | CodecReject.format (FormatError.version found) => [("found", nat found.toNat)]
  | _ => []

def dispatchJson : Except CodecReject Admission → Json
  | Except.ok admission =>
    Json.mkObj [("ok", Json.bool true), ("mode", Json.str (modeName admission.mode)),
      ("version", nat admission.version.toNat), ("body", Json.str (Export.hex admission.body))]
  | Except.error reason =>
    Json.mkObj ([("ok", Json.bool false), ("error", Json.str (codecName reason))] ++
      foundField reason)

def outcomeFields : Except Reject Admission → List (String × Json)
  | Except.ok admission =>
    [("accepted", Json.bool true), ("reject_class", Json.null),
      ("mode", Json.str (modeName admission.mode)), ("version", nat admission.version.toNat)]
  | Except.error reject =>
    [("accepted", Json.bool false), ("reject_class", Json.str (rejectClass reject))]

def check (ok : Bool) (what : String) : IO Unit :=
  unless ok do throw <| IO.userError what

def caseJson (c : GateCase) : IO Json := do
  let runs := c.runs.map fun statement => statement.run
  let verdict := lifecycleGate c.entry c.key.record runs c.wire
  check (verdictClass verdict == c.expected)
    s!"{c.name}: the gate gives {verdictClass verdict}, not {c.expected}"
  return Json.mkObj ([("name", Json.str c.name), ("entry_point", Json.str (entryName c.entry)),
    ("key", keyJson c.key), ("runs", Json.arr (c.runs.map runJson).toArray),
    ("wire", Json.str (Export.hex c.wire)), ("envelope", envelopeJson c.wire),
    ("statements", text ((checkStatementsGate runs).map rejectClass)),
    ("dispatch", dispatchJson (dispatch runs c.wire)),
    ("profile", text ((checkProfileGate c.entry c.key.record runs).map argumentName))] ++
    outcomeFields verdict ++ c.extra)

def dispatchCases : List GateCase :=
  [onDefault "kind15_v1" [v1Run 2] (encodeEnvelope Kind.compressedFinalProof 1 [1, 2, 3]) "accept",
    onKey28 "kind15_v2" [runOf key28 2 2] (general 2) "accept",
    onDefault "kind15_v1_one_step" [v1Run 1] (general 1) "accept",
    onDefault "kind17_v1" [v1Run 1] (freshOnly 1) "accept",
    onDefault "kind17_v2" [runOf v1 2 1] (freshOnly 2) "accept",
    onDefault "kind17_v1_two_runs" [v1Run 1, v1Run 1] (freshOnly 1) "accept",
    onDefault "kind15_no_runs" [] (general 1) "accept",
    onDefault "kind17_no_runs" [] (freshOnly 1) "encoding/invalid",
    onDefault "no_runs_version_2" [] (general 2) "encoding/version",
    onDefault "retired_kind16_v1" [v1Run 2] (header 16 1) "encoding/header",
    onKey28 "retired_kind16_v2" [runOf key28 2 2] (header 16 2) "encoding/header",
    onKey28 "retired_kind16_key28" [key28Run 2] (header 16 1) "encoding/header",
    onDefault "retired_kind16_one_step" [v1Run 1] (header 16 1) "encoding/header",
    onDefault "retired_kind10" [v1Run 2] (header 10 1) "encoding/header",
    onDefault "wrong_kind_3" [v1Run 2] (header 3 1) "encoding/header",
    onDefault "wrong_kind_11" [v1Run 2] (header 11 1) "encoding/header",
    onDefault "wrong_kind_12" [v1Run 2] (header 12 1) "encoding/header",
    onDefault "wrong_kind_13" [v1Run 2] (header 13 1) "encoding/header",
    onDefault "wrong_kind_14" [v1Run 2] (header 14 1) "encoding/header",
    onDefault "bad_magic_kind15" [v1Run 2] [81, 71, 76, 15, 1] "encoding/header",
    onDefault "bad_magic_kind17" [v1Run 1] [80, 71, 77, 17, 1] "encoding/header",
    onDefault "version_0" [v1Run 2] (general 0) "encoding/version",
    onDefault "version_3" [v1Run 2] (general 3) "encoding/version",
    onDefault "version_2_under_v1_runs" [v1Run 2] (general 2) "encoding/version",
    onKey28 "version_1_under_v2_runs" [runOf key28 2 2] (general 1) "encoding/version",
    onDefault "kind17_version_3" [v1Run 1] (freshOnly 3) "encoding/version",
    onKey28 "kind17_version_before_mode" [key28Run 1] (freshOnly 2) "encoding/version",
    onDefault "empty_wire" [v1Run 2] [] "encoding/header",
    onDefault "truncated_header_kind15" [v1Run 2] [80, 71, 76, 15] "encoding/header",
    onDefault "truncated_header_kind17" [v1Run 1] [80, 71, 76, 17] "encoding/header",
    onDefault "mixed_versions" [v1Run 2, runOf v1 2 2] (general 1) "encoding/invalid",
    onDefault "mixed_versions_before_header" [v1Run 2, runOf v1 2 2] (header 16 1)
      "encoding/invalid",
    onDefault "kind17_two_steps" [v1Run 2] (freshOnly 1) "encoding/invalid",
    onDefault "kind17_one_run_of_two_steps" [v1Run 1, v1Run 2] (freshOnly 1) "encoding/invalid",
    onKey28 "kind17_key28_run" [key28Run 1] (freshOnly 1) "encoding/invalid",
    onDefault "kind17_key28_run_default" [key28Run 1] (freshOnly 1) "encoding/invalid"]

def entryKey : EntryPoint → VKey
  | EntryPoint.defaultV1 => keyV1
  | EntryPoint.optInKey28 => keyKey28

def entryKappa : EntryPoint → ℕ
  | EntryPoint.defaultV1 => 17
  | EntryPoint.optInKey28 => 16

/-- The verdict `compress::verify` and `compress::verify_key28` give a cell, read from
`lifecycle/compressed/codec.rs` and `compress/mod.rs`. -/
def matrixExpected (entry : EntryPoint) (key : VKey) (kind : UInt8) (kappa : ℕ) : String :=
  if kind == 16 then "encoding/header"
  else if kind == 17 && kappa == 16 then "encoding/invalid"
  else if key.label != (entryKey entry).label then "argument/key_size"
  else if kappa != entryKappa entry then "argument/run_blocks"
  else "accept"

def matrixCase (entry : EntryPoint) (key : VKey) (kind : UInt8) (kappa : ℕ) : GateCase :=
  { name := s!"matrix_{entryName entry}_{key.label}_kind{kind}_kappa{kappa}",
    entry := entry,
    key := key,
    runs := [runOf (if kappa == 17 then v1 else key28) 1 (if kind == 17 then 1 else 2)],
    wire := header kind 1,
    expected := matrixExpected entry key kind kappa,
    extra := [("matrix", Json.mkObj [("key_profile", Json.str key.label),
      ("kind", nat kind.toNat), ("run_kappa", nat kappa)])] }

def matrix : List GateCase :=
  [EntryPoint.defaultV1, EntryPoint.optInKey28].flatMap fun entry =>
    [keyV1, keyKey28, keyTestSmall].flatMap fun key =>
      ([15, 16, 17] : List UInt8).flatMap fun kind =>
        ([16, 17] : List ℕ).map fun kappa => matrixCase entry key kind kappa

def profileCases : List GateCase :=
  [onEntry "default_direct_key" EntryPoint.defaultV1 keyKey28Direct [v1Run 2] (general 1)
      "argument/key_mode",
    onEntry "key28_direct_key" EntryPoint.optInKey28 keyKey28Direct [key28Run 2] (general 1)
      "argument/key_mode",
    onEntry "key_mode_before_runs" EntryPoint.optInKey28 keyKey28Direct [v1Run 2] (general 1)
      "argument/key_mode",
    onEntry "key_size_before_runs" EntryPoint.defaultV1 keyTestSmall [key28Run 2] (general 1)
      "argument/key_size",
    onDefault "v1_small_run" [runOf v1Small 1 2] (general 1) "argument/run_blocks",
    onDefault "v1_other_folds" [runOf v1Folds32 1 2] (general 1) "argument/run_profile",
    onDefault "v1_wrong_kappa_same_blocks" [runOf v1Kappa16 1 2] (general 1) "argument/run_profile",
    onKey28 "key28_wrong_kappa_same_blocks" [runOf key28Kappa17 1 2] (general 1) "argument/run_profile",
    onKey28 "key28_ternary_run" [runOf key28Ternary 1 2] (general 1) "argument/run_profile",
    onKey28 "key28_op128_run" [runOf key28Op128 1 2] (general 1) "argument/run_profile",
    onKey28 "key28_ternary_fresh_only" [runOf key28Ternary 1 1] (freshOnly 1)
      "argument/run_profile",
    onDefault "v1_then_key28_run" [v1Run 2, key28Run 2] (general 1) "argument/run_blocks",
    onKey28 "key28_then_v1_run" [key28Run 2, v1Run 2] (general 1) "argument/run_blocks",
    onDefault "blocks_before_profile" [runOf v1Folds32 1 2, key28Run 2] (general 1)
      "argument/run_blocks",
    onKey28 "profile_after_blocks" [key28Run 2, runOf key28Ternary 1 2] (general 1)
      "argument/run_profile",
    onDefault "two_v1_runs" [v1Run 2, v1Run 64] (general 1) "accept",
    onKey28 "two_key28_runs" [key28Run 1, key28Run 2] (general 1) "accept",
    onDefault "v1_fresh_only_two_runs" [v1Run 1, v1Run 1] (freshOnly 1) "accept"]

def statementCases : List GateCase :=
  [onDefault "zero_steps_same_endpoints" [v1Run 0] (general 1) "run/0/steps",
    onDefault "zero_steps_other_endpoint" [runOf v1 1 0 (zn := [1, 0, 0, 0])] (general 1)
      "run/0/steps",
    onDefault "steps_65" [v1Run 65] (general 1) "run/0/steps",
    onDefault "steps_64" [v1Run 64] (general 1) "accept",
    onDefault "steps_1" [v1Run 1] (general 1) "accept",
    onDefault "endpoints_differ" [runOf v1 1 2 (zn := [5, 6, 7, 8])] (general 1) "accept",
    onDefault "z0_short" [runOf v1 1 2 (z0 := [0, 0, 0])] (general 1) "run/0/state_width",
    onDefault "zn_long" [runOf v1 1 2 (zn := [0, 0, 0, 0, 0])] (general 1) "run/0/state_width",
    onDefault "z0_empty" [runOf v1 1 2 (z0 := [])] (general 1) "run/0/state_width",
    onDefault "width_before_steps" [runOf v1 1 0 (z0 := [0, 0, 0])] (general 1)
      "run/0/state_width",
    onDefault "second_run_steps" [v1Run 2, v1Run 65] (general 1) "run/1/steps",
    onDefault "third_run_width" [v1Run 2, v1Run 1, runOf v1 1 2 (zn := [0])] (general 1)
      "run/2/state_width",
    onDefault "first_failure_wins" [runOf v1 1 2 (zn := [0, 0, 0]), v1Run 0] (general 1)
      "run/0/state_width",
    onDefault "steps_before_later_width" [v1Run 2, v1Run 0, runOf v1 1 2 (z0 := [0])] (general 1)
      "run/1/steps",
    onDefault "statement_before_retired_kind" [v1Run 0] (header 16 1) "run/0/steps",
    onDefault "statement_before_bad_magic" [v1Run 65] [0, 0, 0, 0, 0] "run/0/steps",
    onDefault "statement_before_empty_wire" [runOf v1 1 2 (z0 := [0])] [] "run/0/state_width",
    onDefault "statement_before_mixed_versions" [v1Run 2, runOf v1 2 0] (general 1) "run/1/steps",
    onEntry "statement_before_key" EntryPoint.defaultV1 keyKey28Direct [v1Run 65] (general 1)
      "run/0/steps",
    onDefault "folds32_steps_33" [runOf v1Folds32 1 33] (general 1) "run/0/steps",
    onDefault "folds32_steps_32" [runOf v1Folds32 1 32] (general 1) "argument/run_profile",
    onKey28 "key28_zero_steps" [key28Run 0] (general 1) "run/0/steps",
    onKey28 "key28_steps_65" [key28Run 65] (general 1) "run/0/steps",
    onKey28 "key28_steps_64" [key28Run 64] (general 1) "accept",
    onKey28 "key28_zn_short" [runOf key28 1 2 (zn := [0, 0, 0])] (general 1) "run/0/state_width",
    onDefault "no_runs" [] (general 1) "accept"]

def onFixture (file : String) (c : GateCase) : GateCase :=
  { c with extra := [("fixture", Json.str file)] }

/-- The committed proofs under their runs' keys: `wire` replaces the first five bytes of the
file. -/
def fixtureCases : List GateCase :=
  ([onEntry "v1_final" EntryPoint.defaultV1 keyV1 [v1Run 64] (general 1) "accept",
    onEntry "v1_final_opt_in" EntryPoint.optInKey28 keyV1 [v1Run 64] (general 1)
      "argument/key_size",
    onEntry "v1_final_opt_in_key28_key" EntryPoint.optInKey28 keyKey28 [v1Run 64] (general 1)
      "argument/run_blocks",
    onEntry "v1_final_test_key" EntryPoint.defaultV1 keyTestSmall [v1Run 64] (general 1)
      "argument/key_size",
    onEntry "v1_final_direct_key" EntryPoint.defaultV1 keyKey28Direct [v1Run 64] (general 1)
      "argument/key_mode",
    onEntry "v1_final_kind16" EntryPoint.defaultV1 keyV1 [v1Run 64] (header 16 1)
      "encoding/header",
    onEntry "v1_final_kind17" EntryPoint.defaultV1 keyV1 [v1Run 64] (freshOnly 1)
      "encoding/invalid",
    onEntry "v1_final_version_2" EntryPoint.defaultV1 keyV1 [v1Run 64] (general 2)
      "encoding/version"].map (onFixture "compressed/final_v1.bin")) ++
  ([onEntry "key28_real" EntryPoint.optInKey28 keyKey28 [key28Run 2] (general 1) "accept",
    onEntry "key28_real_default" EntryPoint.defaultV1 keyKey28 [key28Run 2] (general 1)
      "argument/key_size",
    onEntry "key28_real_default_v1_key" EntryPoint.defaultV1 keyV1 [key28Run 2] (general 1)
      "argument/run_blocks",
    onEntry "key28_real_v1_key" EntryPoint.optInKey28 keyV1 [key28Run 2] (general 1)
      "argument/key_size",
    onEntry "key28_real_test_key" EntryPoint.optInKey28 keyTestSmall [key28Run 2] (general 1)
      "argument/key_size",
    onEntry "key28_real_direct_key" EntryPoint.optInKey28 keyKey28Direct [key28Run 2] (general 1)
      "argument/key_mode",
    onEntry "key28_real_kind16" EntryPoint.optInKey28 keyKey28 [key28Run 2] (header 16 1)
      "encoding/header",
    onEntry "key28_real_kind16_default" EntryPoint.defaultV1 keyKey28 [key28Run 2] (header 16 1)
      "encoding/header",
    onEntry "key28_real_kind17" EntryPoint.optInKey28 keyKey28 [key28Run 2] (freshOnly 1)
      "encoding/invalid"].map (onFixture "compression_v2_binding/kind15_key28_real.bin"))

def theorems : List Lean.Name :=
  [``gate_decision_iff, ``checkStatementsGate_eq_some_iff, ``dispatch_eq_ok_iff,
    ``dispatch_eq_error_iff, ``checkProfileGate_eq_some_iff, ``defaultV1_refuses_key28,
    ``defaultV1_refuses_key28_record, ``optInKey28_only_recursive_key28,
    ``retired_kind16_always_rejected, ``gate_admits_registered]

def emit : IO Unit := do
  let dispatched ← dispatchCases.mapM caseJson
  let profiled ← (matrix ++ profileCases).mapM caseJson
  let stated ← statementCases.mapM caseJson
  let fixed ← fixtureCases.mapM caseJson
  let data := Json.mkObj [
    ("schema", Json.str "pgl-vectors/compressed_lifecycle_gate/v1"),
    ("theorems", Lean.toJson (theorems.map toString)),
    ("profiles", Json.mkObj (lanes.map fun lane =>
      (lane.label, Json.mkObj (profileFields lane.profile lane.blocks)))),
    ("keys", Json.arr (keys.map keyJson).toArray),
    ("envelope_dispatch_cases", Json.arr dispatched.toArray),
    ("profile_gate_cases", Json.arr profiled.toArray),
    ("statement_gate_cases", Json.arr stated.toArray),
    ("fixture_cases", Json.arr fixed.toArray)]
  let dir : System.FilePath := "../vectors/compressed_lifecycle_gate"
  IO.FS.createDirAll dir
  IO.FS.writeFile (dir / "gates.json") (data.compress ++ "\n")

end CompressedLifecycleGateVectors

def main : IO Unit :=
  CompressedLifecycleGateVectors.emit
