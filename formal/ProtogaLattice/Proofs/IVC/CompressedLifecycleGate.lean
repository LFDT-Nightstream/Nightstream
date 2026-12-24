import ProtogaLattice.Implementation.Compression.Files.Key28File
import ProtogaLattice.Proofs.Compression.Key.Binding
import ProtogaLattice.Proofs.IVC.WireEnvelope
import ProtogaLattice.Spec.Parameters.V2Key28

/-!
# Compressed final proof lifecycle: entry points, wire dispatch and profile gates

`crates/protogalattice/src/lifecycle/compressed/verify.rs` exports two verifiers of a compressed
final proof.
`verify_lane_ivc_compressed` (`EntryPoint.defaultV1`) checks the argument with `compress::verify`.
`verify_lane_ivc_compressed_key28` (`EntryPoint.optInKey28`) checks it with
`compress::verify_key28`.

`lifecycleGate` is the part of `verify_with` that reads no proof body, in Rust's order.

1. `checkStatementsGate` is the loop over the runs' statements.
   It returns `CompressedReject::Run` at the first run whose endpoint widths differ from the state
   width (`IvcReject::StateWidth`) or whose step count is `0` or above `L` (`IvcReject::Steps`).
   It reads no endpoint value, so a run of no steps is refused whether or not `z0 = zn`.
2. `dispatch` is the head of `CompressedFinalProof::from_bytes` in `lifecycle/compressed/codec.rs`.
   The runs must share one protocol version (`FormatError::Invalid`).
   Byte 3 selects the kind: `17` is `Kind.factoredFreshProof` (`ProofMode.freshOnly`), and every
   other byte is read as `Kind.compressedFinalProof` (`ProofMode.general`).
   `WireEnvelope.openEnvelope` is `Reader::versioned` at the runs' version, so a retired kind such
   as `16` is `FormatError::Header`.
   A fresh-only proof needs every run to be a one-step direct-fresh run (`FormatError::Invalid`).
3. `checkProfileGate` is the head of `compress::verify` and `compress::verify_key28` in
   `compress/mod.rs`.
   The key must use Akita's recursive setup (`CompressError::Key`), have the entry point's blocks
   and rank (`CompressError::Key`), and each run must have the entry point's blocks and profile
   (`CompressError::Statement`).

The entry point's blocks, rank and profile are those of `Params.v1` and `Params.v2Key28`.
A key is a `CompressionKey.KeyRecord`, and `Key28File.Key.record` is the registered `key28` record.

`ProofMode` is the wire's axis: kind 15 carries the general argument and kind 17 the fresh-only
argument.
`CompressionKey.SetupMode` is the key's axis: Akita's recursive or direct commitment.
`optInKey28` refuses both a direct key and a fresh-only proof.
A direct-fresh run has `b = 2` (`folding/setup.rs`, `direct_fresh`), and `Params.v2Key28` has
`b = 4`.

Not modeled: the proof body's decoding, `Run::new`, and the argument's verifier, which run after
`dispatch` and around `checkProfileGate`.
Rust returns `lifecycleGate`'s reject when the gate refuses at `checkStatementsGate` or `dispatch`,
and when it refuses at `checkProfileGate` on bytes whose body decodes and whose runs assemble.
An admission is necessary for Rust's acceptance and does not imply it.
The argument's verifier bounds the number of runs (`compress::MAX_RUNS`) and refuses an empty run
list through its layout.
-/

namespace ProtogaLattice.Exec.CompressedLifecycleGate

open WireEnvelope
open IVC.Lane.CompressedArgument (Bytes)
open IVC.Lane.CompressionKey

/-! ## Entry points, profiles and runs -/

/-- The public verifiers of `lifecycle/compressed/verify.rs`. -/
inductive EntryPoint where
  | defaultV1
  | optInKey28
  deriving DecidableEq, Repr

/-- The registered parameters whose blocks, rank and profile an entry point requires. -/
def EntryPoint.params : EntryPoint → Params
  | .defaultV1 => Params.v1
  | .optInKey28 => Params.v2Key28

/-- `Profile` in `circuit/ccs/shape.rs`. -/
structure RunProfile where
  kappa : ℕ
  ncB : ℕ
  maxFolds : ℕ
  opBound : ℕ
  deriving DecidableEq, Repr

/-- `Profile::V1` is `ofParams Params.v1`, and `Profile::V2_RADIX7_KEY28` is
`ofParams Params.v2Key28`. -/
def RunProfile.ofParams (p : Params) : RunProfile :=
  RunProfile.mk p.κ p.bNC p.L p.T

/-- What `verify_with` reads of a `RunStatement` and its `LaneIvcKey` before the proof body.
`directLayout` is `widths_ok && cells_mapped` in `folding/setup.rs`. -/
structure Run where
  profile : RunProfile
  blocks : ℕ
  version : UInt8
  stateWidth : ℕ
  directLayout : Bool
  steps : ℕ
  z0 : List ℕ
  zn : List ℕ
  deriving DecidableEq, Repr

theorem v1_profile : RunProfile.ofParams Params.v1 = RunProfile.mk 17 2 64 128 :=
  rfl

theorem key28_profile : RunProfile.ofParams Params.v2Key28 = RunProfile.mk 16 4 64 27 :=
  rfl

theorem v1_blocks : Params.v1.m = 2 ^ 19 :=
  rfl

theorem key28_blocks : Params.v2Key28.m = 2 ^ 18 :=
  rfl

/-! ## The runs' statements -/

/-- `IvcReject` as `verify_with` returns it. -/
inductive StatementReject where
  | stateWidth
  | steps
  deriving DecidableEq, Repr

/-- `ArgumentReject` names the `CompressError` of each check in `compress::verify` and
`compress::verify_key28`, in their order. -/
inductive ArgumentReject where
  | keyMode
  | keySize
  | runBlocks
  | runProfile
  deriving DecidableEq, Repr

/-- `FormatError` of `CompressedFinalProof::from_bytes`: `WireEnvelope.FormatError`, or
`FormatError::Invalid`. -/
inductive CodecReject where
  | format (error : FormatError)
  | invalid
  deriving DecidableEq, Repr

/-- `CompressedReject` in `lifecycle/compressed/mod.rs`. -/
inductive Reject where
  | run (index : ℕ) (reason : StatementReject)
  | encoding (reason : CodecReject)
  | argument (reason : ArgumentReject)
  deriving DecidableEq, Repr

abbrev WidthOk (run : Run) : Prop :=
  run.z0.length = run.stateWidth ∧ run.zn.length = run.stateWidth

abbrev StepsOk (run : Run) : Prop :=
  1 ≤ run.steps ∧ run.steps ≤ run.profile.maxFolds

def checkStatement (run : Run) : Option StatementReject :=
  if WidthOk run then
    if StepsOk run then none else some StatementReject.steps
  else some StatementReject.stateWidth

theorem checkStatement_def (run : Run) :
    checkStatement run =
      if WidthOk run then
        if StepsOk run then none else some StatementReject.steps
      else some StatementReject.stateWidth :=
  rfl

theorem checkStatement_pass {run : Run} (width : WidthOk run) (steps : StepsOk run) :
    checkStatement run = none :=
  ((checkStatement_def run).trans (ite_eq_left width)).trans (ite_eq_left steps)

theorem checkStatement_steps {run : Run} (width : WidthOk run) (steps : ¬ StepsOk run) :
    checkStatement run = some StatementReject.steps :=
  ((checkStatement_def run).trans (ite_eq_left width)).trans (ite_eq_right steps)

theorem checkStatement_width {run : Run} (width : ¬ WidthOk run) :
    checkStatement run = some StatementReject.stateWidth :=
  (checkStatement_def run).trans (ite_eq_right width)

theorem checkStatement_eq_none_iff (run : Run) :
    checkStatement run = none ↔ WidthOk run ∧ StepsOk run := by
  constructor
  · intro pass
    by_cases width : WidthOk run
    · by_cases steps : StepsOk run
      · exact ⟨width, steps⟩
      · cases (checkStatement_steps width steps).symm.trans pass
    · cases (checkStatement_width width).symm.trans pass
  · intro ok
    exact checkStatement_pass ok.1 ok.2

theorem checkStatement_eq_some_iff (run : Run) (reason : StatementReject) :
    checkStatement run = some reason ↔
      (¬ WidthOk run ∧ reason = StatementReject.stateWidth) ∨
      (WidthOk run ∧ ¬ StepsOk run ∧ reason = StatementReject.steps) := by
  constructor
  · intro found
    by_cases width : WidthOk run
    · by_cases steps : StepsOk run
      · cases (checkStatement_pass width steps).symm.trans found
      · exact Or.inr ⟨width, steps,
          (Option.some.inj ((checkStatement_steps width steps).symm.trans found)).symm⟩
    · exact Or.inl ⟨width,
        (Option.some.inj ((checkStatement_width width).symm.trans found)).symm⟩
  · intro cause
    rcases cause with ⟨width, same⟩ | ⟨width, steps, same⟩
    · exact (checkStatement_width width).trans (congrArg some same.symm)
    · exact (checkStatement_steps width steps).trans (congrArg some same.symm)

/-- The verdict on one run, or the later runs' verdict. -/
def rejectOrLater (index : ℕ) (later : Option Reject) : Option StatementReject → Option Reject
  | some reason => some (Reject.run index reason)
  | none => later

/-- The first run from `index` on whose statement fails, in the runs' order. -/
def firstReject (index : ℕ) : List Run → Option Reject
  | [] => none
  | run :: rest => rejectOrLater index (firstReject (index + 1) rest) (checkStatement run)

/-- The statement loop of `verify_with`. -/
def checkStatementsGate (runs : List Run) : Option Reject :=
  firstReject 0 runs

theorem firstReject_cons (index : ℕ) (run : Run) (rest : List Run) :
    firstReject index (run :: rest) =
      rejectOrLater index (firstReject (index + 1) rest) (checkStatement run) :=
  rfl

theorem firstReject_cons_some {run : Run} {reason : StatementReject} (index : ℕ)
    (rest : List Run) (found : checkStatement run = some reason) :
    firstReject index (run :: rest) = some (Reject.run index reason) :=
  (firstReject_cons index run rest).trans
    (congrArg (rejectOrLater index (firstReject (index + 1) rest)) found)

theorem firstReject_cons_none {run : Run} (index : ℕ) (rest : List Run)
    (found : checkStatement run = none) :
    firstReject index (run :: rest) = firstReject (index + 1) rest :=
  (firstReject_cons index run rest).trans
    (congrArg (rejectOrLater index (firstReject (index + 1) rest)) found)

theorem firstReject_eq_none_iff (runs : List Run) (index : ℕ) :
    firstReject index runs = none ↔ ∀ run ∈ runs, checkStatement run = none := by
  induction runs generalizing index with
  | nil => exact ⟨(fun _ _ member => nomatch member), fun _ => rfl⟩
  | cons head rest ih =>
    constructor
    · intro pass
      cases verdict : checkStatement head with
      | some reason => cases (firstReject_cons_some index rest verdict).symm.trans pass
      | none =>
        intro other member
        rcases List.mem_cons.mp member with same | later
        · exact (congrArg checkStatement same).trans verdict
        · exact (ih (index + 1)).mp
            ((firstReject_cons_none index rest verdict).symm.trans pass) other later
    · intro clean
      exact (firstReject_cons_none index rest (clean head List.mem_cons_self)).trans
        ((ih (index + 1)).mpr fun other member => clean other (List.mem_cons_of_mem head member))

theorem firstReject_eq_some_iff (runs : List Run) (index : ℕ) (reject : Reject) :
    firstReject index runs = some reject ↔
      ∃ (before : List Run) (run : Run) (after : List Run) (reason : StatementReject),
        runs = before ++ run :: after ∧ (∀ earlier ∈ before, checkStatement earlier = none) ∧
        checkStatement run = some reason ∧ reject = Reject.run (index + before.length) reason := by
  induction runs generalizing index with
  | nil =>
    constructor
    · intro found
      have impossible : (none : Option Reject) = some reject := found
      cases impossible
    · intro cause
      obtain ⟨before, run, after, _, split, _⟩ := cause
      exact absurd split.symm
        (List.append_ne_nil_of_right_ne_nil before (List.cons_ne_nil run after))
  | cons head rest ih =>
    constructor
    · intro found
      cases verdict : checkStatement head with
      | some reason =>
        exact ⟨[], head, rest, reason, rfl, (fun _ member => nomatch member), verdict,
          (Option.some.inj ((firstReject_cons_some index rest verdict).symm.trans found)).symm⟩
      | none =>
        obtain ⟨before, run, after, reason, split, clean, failing, same⟩ :=
          (ih (index + 1)).mp ((firstReject_cons_none index rest verdict).symm.trans found)
        have count : index + 1 + before.length = index + (head :: before).length := by
          show index + 1 + before.length = index + (before.length + 1)
          omega
        refine ⟨head :: before, run, after, reason, congrArg (List.cons head) split, ?_, failing,
          same.trans (congrArg (fun n => Reject.run n reason) count)⟩
        intro earlier member
        rcases List.mem_cons.mp member with first | later
        · exact (congrArg checkStatement first).trans verdict
        · exact clean earlier later
    · intro cause
      obtain ⟨before, run, after, reason, split, clean, failing, same⟩ := cause
      cases before with
      | nil =>
        have heads : head = run ∧ rest = after := List.cons.inj split
        have failed : checkStatement head = some reason :=
          (congrArg checkStatement heads.1).trans failing
        exact (firstReject_cons_some index rest failed).trans (congrArg some same.symm)
      | cons first others =>
        have heads : head = first ∧ rest = others ++ run :: after := List.cons.inj split
        have passed : checkStatement head = none :=
          (congrArg checkStatement heads.1).trans (clean first List.mem_cons_self)
        have count : index + 1 + others.length = index + (first :: others).length := by
          show index + 1 + others.length = index + (others.length + 1)
          omega
        exact (firstReject_cons_none index rest passed).trans
          ((ih (index + 1)).mpr ⟨others, run, after, reason, heads.2,
            fun earlier member => clean earlier (List.mem_cons_of_mem first member), failing,
            same.trans (congrArg (fun n => Reject.run n reason) count.symm)⟩)

theorem checkStatementsGate_eq_none_iff (runs : List Run) :
    checkStatementsGate runs = none ↔ ∀ run ∈ runs, WidthOk run ∧ StepsOk run := by
  unfold checkStatementsGate
  exact (firstReject_eq_none_iff runs 0).trans
    ⟨fun pass run member => (checkStatement_eq_none_iff run).mp (pass run member),
      fun pass run member => (checkStatement_eq_none_iff run).mpr (pass run member)⟩

theorem checkStatementsGate_eq_some_iff (runs : List Run) (reject : Reject) :
    checkStatementsGate runs = some reject ↔
      ∃ (before : List Run) (run : Run) (after : List Run) (reason : StatementReject),
        runs = before ++ run :: after ∧ (∀ earlier ∈ before, checkStatement earlier = none) ∧
        checkStatement run = some reason ∧ reject = Reject.run before.length reason := by
  unfold checkStatementsGate
  constructor
  · intro found
    obtain ⟨before, run, after, reason, split, clean, failing, same⟩ :=
      (firstReject_eq_some_iff runs 0 reject).mp found
    exact ⟨before, run, after, reason, split, clean, failing,
      same.trans (congrArg (fun n => Reject.run n reason) (Nat.zero_add before.length))⟩
  · intro cause
    obtain ⟨before, run, after, reason, split, clean, failing, same⟩ := cause
    exact (firstReject_eq_some_iff runs 0 reject).mpr ⟨before, run, after, reason, split, clean,
      failing,
      same.trans (congrArg (fun n => Reject.run n reason) (Nat.zero_add before.length).symm)⟩

/-! ## Wire kind and mode dispatch -/

/-- The argument a compressed final proof carries: the general argument under kind 15, or the
fresh-only argument of one-step direct-fresh runs under kind 17. -/
inductive ProofMode where
  | general
  | freshOnly
  deriving DecidableEq, Repr

def ProofMode.kind : ProofMode → Kind
  | .general => Kind.compressedFinalProof
  | .freshOnly => Kind.factoredFreshProof

/-- `from_bytes` reads byte 3: `17` is the fresh-only proof, and any other byte, or none, is read
as kind 15. -/
def selectMode : Bytes → ProofMode
  | _ :: _ :: _ :: k :: _ =>
    if k = Kind.factoredFreshProof.byte then ProofMode.freshOnly else ProofMode.general
  | _ => ProofMode.general

/-- The protocol version the first run fixes, and `1` for no runs. -/
def runsVersion : List Run → UInt8
  | [] => 1
  | run :: _ => run.version

abbrev VersionsAgree (runs : List Run) : Prop :=
  ∀ run ∈ runs, run.version = runsVersion runs

/-- `steps == 1 && setup.is_direct_fresh()`, where `direct_fresh` is
`shape.b() == 2 && widths_ok && cells_mapped`. -/
abbrev DirectFresh (run : Run) : Prop :=
  run.steps = 1 ∧ run.profile.ncB = 2 ∧ run.directLayout = true

abbrev AllDirectFresh (runs : List Run) : Prop :=
  runs ≠ [] ∧ ∀ run ∈ runs, DirectFresh run

/-- What `from_bytes` fixes before it reads the body. -/
structure Admission where
  mode : ProofMode
  version : UInt8
  body : Bytes
  deriving DecidableEq, Repr

/-- The checks after `Reader::versioned`. -/
def admitBody (runs : List Run) (mode : ProofMode) (version : UInt8) :
    Except FormatError Bytes → Except CodecReject Admission
  | .error error => Except.error (CodecReject.format error)
  | .ok body =>
    if mode = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs then Except.error CodecReject.invalid
    else Except.ok (Admission.mk mode version body)

/-- The head of `CompressedFinalProof::from_bytes`. -/
def dispatch (runs : List Run) (wire : Bytes) : Except CodecReject Admission :=
  if VersionsAgree runs then
    admitBody runs (selectMode wire) (runsVersion runs)
      (openEnvelope (selectMode wire).kind (runsVersion runs) wire)
  else Except.error CodecReject.invalid

theorem admitBody_error (runs : List Run) (mode : ProofMode) (version : UInt8)
    (error : FormatError) :
    admitBody runs mode version (Except.error error) =
      Except.error (CodecReject.format error) :=
  rfl

theorem admitBody_ok (runs : List Run) (mode : ProofMode) (version : UInt8) (body : Bytes) :
    admitBody runs mode version (Except.ok body) =
      if mode = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs then
        Except.error CodecReject.invalid
      else Except.ok (Admission.mk mode version body) :=
  rfl

theorem admitBody_eq_ok_iff (runs : List Run) (mode : ProofMode) (version : UInt8)
    (opened : Except FormatError Bytes) (admission : Admission) :
    admitBody runs mode version opened = Except.ok admission ↔
      ∃ body, opened = Except.ok body ∧ (mode = ProofMode.freshOnly → AllDirectFresh runs) ∧
        admission = Admission.mk mode version body := by
  cases opened with
  | error error =>
    constructor
    · intro admitted
      cases (admitBody_error runs mode version error).symm.trans admitted
    · intro cause
      obtain ⟨_, impossible, _⟩ := cause
      cases impossible
  | ok body =>
    constructor
    · intro admitted
      by_cases refused : mode = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs
      · cases ((admitBody_ok runs mode version body).trans (ite_eq_left refused)).symm.trans
          admitted
      · refine ⟨body, rfl, fun fresh => ?_,
          (Except.ok.inj (((admitBody_ok runs mode version body).trans
            (ite_eq_right refused)).symm.trans admitted)).symm⟩
        by_cases direct : AllDirectFresh runs
        · exact direct
        · exact absurd ⟨fresh, direct⟩ refused
    · intro cause
      obtain ⟨inner, opened, fresh, same⟩ := cause
      have bodies : body = inner := Except.ok.inj opened
      exact ((admitBody_ok runs mode version body).trans
        (ite_eq_right fun refused => refused.2 (fresh refused.1))).trans
        (congrArg Except.ok ((congrArg (Admission.mk mode version) bodies).trans same.symm))

theorem admitBody_eq_error_iff (runs : List Run) (mode : ProofMode) (version : UInt8)
    (opened : Except FormatError Bytes) (reject : CodecReject) :
    admitBody runs mode version opened = Except.error reject ↔
      (∃ error, opened = Except.error error ∧ reject = CodecReject.format error) ∨
      ((∃ body, opened = Except.ok body) ∧ mode = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs ∧
        reject = CodecReject.invalid) := by
  cases opened with
  | error error =>
    constructor
    · intro refused
      exact Or.inl ⟨error, rfl,
        (Except.error.inj ((admitBody_error runs mode version error).symm.trans refused)).symm⟩
    · intro cause
      rcases cause with ⟨inner, same, reason⟩ | ⟨⟨_, impossible⟩, _⟩
      · have errors : error = inner := Except.error.inj same
        exact (admitBody_error runs mode version error).trans
          (congrArg Except.error ((congrArg CodecReject.format errors).trans reason.symm))
      · cases impossible
  | ok body =>
    constructor
    · intro refused
      by_cases direct : mode = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs
      · exact Or.inr ⟨⟨body, rfl⟩, direct.1, direct.2,
          (Except.error.inj (((admitBody_ok runs mode version body).trans
            (ite_eq_left direct)).symm.trans refused)).symm⟩
      · cases ((admitBody_ok runs mode version body).trans (ite_eq_right direct)).symm.trans
          refused
    · intro cause
      rcases cause with ⟨_, impossible, _⟩ | ⟨_, fresh, absent, reason⟩
      · cases impossible
      · exact ((admitBody_ok runs mode version body).trans (ite_eq_left ⟨fresh, absent⟩)).trans
          (congrArg Except.error reason.symm)

theorem dispatch_def (runs : List Run) (wire : Bytes) :
    dispatch runs wire =
      if VersionsAgree runs then
        admitBody runs (selectMode wire) (runsVersion runs)
          (openEnvelope (selectMode wire).kind (runsVersion runs) wire)
      else Except.error CodecReject.invalid :=
  rfl

theorem dispatch_agree {runs : List Run} (wire : Bytes) (agree : VersionsAgree runs) :
    dispatch runs wire =
      admitBody runs (selectMode wire) (runsVersion runs)
        (openEnvelope (selectMode wire).kind (runsVersion runs) wire) :=
  (dispatch_def runs wire).trans (ite_eq_left agree)

theorem dispatch_disagree {runs : List Run} (wire : Bytes) (disagree : ¬ VersionsAgree runs) :
    dispatch runs wire = Except.error CodecReject.invalid :=
  (dispatch_def runs wire).trans (ite_eq_right disagree)

theorem dispatch_of_mode {runs : List Run} {wire : Bytes} {mode : ProofMode}
    (agree : VersionsAgree runs) (selected : selectMode wire = mode) :
    dispatch runs wire =
      admitBody runs mode (runsVersion runs) (openEnvelope mode.kind (runsVersion runs) wire) :=
  (dispatch_agree wire agree).trans
    (congrArg (fun chosen : ProofMode => admitBody runs chosen (runsVersion runs)
      (openEnvelope chosen.kind (runsVersion runs) wire)) selected)

theorem selectMode_encodeEnvelope (mode : ProofMode) (version : UInt8) (body : Bytes) :
    selectMode (encodeEnvelope mode.kind version body) = mode := by
  cases mode <;> rfl

theorem encodeEnvelope_kind_byte (kind : Kind) (version : UInt8) (body : Bytes) :
    (encodeEnvelope kind version body)[3]? = some kind.byte :=
  rfl

theorem mode_kind_byte_ne_retired (mode : ProofMode) : mode.kind.byte ≠ 16 := by
  cases mode <;> decide

theorem dispatch_eq_ok_iff (runs : List Run) (wire : Bytes) (admission : Admission) :
    dispatch runs wire = Except.ok admission ↔
      VersionsAgree runs ∧ admission.version = runsVersion runs ∧
      wire = encodeEnvelope admission.mode.kind admission.version admission.body ∧
      (admission.mode = ProofMode.freshOnly → AllDirectFresh runs) := by
  constructor
  · intro admitted
    by_cases agree : VersionsAgree runs
    · obtain ⟨body, opened, fresh, same⟩ :=
        (admitBody_eq_ok_iff runs (selectMode wire) (runsVersion runs)
          (openEnvelope (selectMode wire).kind (runsVersion runs) wire) admission).mp
          ((dispatch_agree wire agree).symm.trans admitted)
      have framed : wire = encodeEnvelope (selectMode wire).kind (runsVersion runs) body :=
        (openEnvelope_eq_ok_iff (selectMode wire).kind (runsVersion runs) wire body).mp opened
      exact ⟨agree, congrArg Admission.version same,
        framed.trans (congrArg (fun fixed : Admission =>
          encodeEnvelope fixed.mode.kind fixed.version fixed.body) same.symm),
        fun chosen => fresh ((congrArg Admission.mode same).symm.trans chosen)⟩
    · cases (dispatch_disagree wire agree).symm.trans admitted
  · intro cause
    obtain ⟨agree, version, framed, fresh⟩ := cause
    have selected : selectMode wire = admission.mode :=
      (congrArg selectMode framed).trans
        (selectMode_encodeEnvelope admission.mode admission.version admission.body)
    have reframed : wire =
        encodeEnvelope admission.mode.kind (runsVersion runs) admission.body :=
      framed.trans
        (congrArg (fun v : UInt8 => encodeEnvelope admission.mode.kind v admission.body) version)
    have opened : openEnvelope admission.mode.kind (runsVersion runs) wire =
        Except.ok admission.body :=
      (openEnvelope_eq_ok_iff admission.mode.kind (runsVersion runs) wire admission.body).mpr
        reframed
    have same : admission = Admission.mk admission.mode (runsVersion runs) admission.body :=
      congrArg (fun v : UInt8 => Admission.mk admission.mode v admission.body) version
    exact (dispatch_of_mode agree selected).trans
      ((congrArg (admitBody runs admission.mode (runsVersion runs)) opened).trans
        ((admitBody_eq_ok_iff runs admission.mode (runsVersion runs)
          (Except.ok admission.body) admission).mpr ⟨admission.body, rfl, fresh, same⟩))

theorem dispatch_eq_error_iff (runs : List Run) (wire : Bytes) (reject : CodecReject) :
    dispatch runs wire = Except.error reject ↔
      (¬ VersionsAgree runs ∧ reject = CodecReject.invalid) ∨
      (VersionsAgree runs ∧ ∃ error,
        openEnvelope (selectMode wire).kind (runsVersion runs) wire = Except.error error ∧
        reject = CodecReject.format error) ∨
      (VersionsAgree runs ∧
        (∃ body, openEnvelope (selectMode wire).kind (runsVersion runs) wire = Except.ok body) ∧
        selectMode wire = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs ∧
        reject = CodecReject.invalid) := by
  by_cases agree : VersionsAgree runs
  · constructor
    · intro refused
      rcases (admitBody_eq_error_iff runs (selectMode wire) (runsVersion runs)
        (openEnvelope (selectMode wire).kind (runsVersion runs) wire) reject).mp
        ((dispatch_agree wire agree).symm.trans refused) with framing | direct
      · exact Or.inr (Or.inl ⟨agree, framing⟩)
      · exact Or.inr (Or.inr ⟨agree, direct⟩)
    · intro cause
      rcases cause with ⟨disagree, _⟩ | ⟨_, framing⟩ | ⟨_, direct⟩
      · exact absurd agree disagree
      · exact (dispatch_agree wire agree).trans
          ((admitBody_eq_error_iff runs (selectMode wire) (runsVersion runs)
            (openEnvelope (selectMode wire).kind (runsVersion runs) wire) reject).mpr
            (Or.inl framing))
      · exact (dispatch_agree wire agree).trans
          ((admitBody_eq_error_iff runs (selectMode wire) (runsVersion runs)
            (openEnvelope (selectMode wire).kind (runsVersion runs) wire) reject).mpr
            (Or.inr direct))
  · constructor
    · intro refused
      exact Or.inl ⟨agree,
        (Except.error.inj ((dispatch_disagree wire agree).symm.trans refused)).symm⟩
    · intro cause
      rcases cause with ⟨_, reason⟩ | ⟨agreed, _⟩ | ⟨agreed, _⟩
      · exact (dispatch_disagree wire agree).trans (congrArg Except.error reason.symm)
      · exact absurd agreed agree
      · exact absurd agreed agree

/-- A wire whose kind byte is the retired `16` is read as kind 15, and its header is refused. -/
theorem dispatch_retired (runs : List Run) (m₀ m₁ m₂ v : UInt8) (body : Bytes) :
    dispatch runs (m₀ :: m₁ :: m₂ :: 16 :: v :: body) =
      Except.error (if VersionsAgree runs then CodecReject.format FormatError.header
        else CodecReject.invalid) := by
  by_cases agree : VersionsAgree runs
  · have selected : selectMode (m₀ :: m₁ :: m₂ :: 16 :: v :: body) = ProofMode.general := rfl
    have mismatch : ¬ ([m₀, m₁, m₂] = magic ∧ (16 : UInt8) = ProofMode.general.kind.byte) :=
      fun both => absurd both.2 (by decide)
    have opened : openEnvelope ProofMode.general.kind (runsVersion runs)
        (m₀ :: m₁ :: m₂ :: 16 :: v :: body) = Except.error FormatError.header :=
      (openEnvelope_cons ProofMode.general.kind (runsVersion runs) m₀ m₁ m₂ 16 v body).trans
        (ite_eq_right mismatch)
    exact (dispatch_of_mode agree selected).trans
      ((congrArg (admitBody runs ProofMode.general (runsVersion runs)) opened).trans
        ((admitBody_error runs ProofMode.general (runsVersion runs) FormatError.header).trans
          (congrArg Except.error (ite_eq_left agree).symm)))
  · exact (dispatch_disagree (m₀ :: m₁ :: m₂ :: 16 :: v :: body) agree).trans
      (congrArg Except.error (ite_eq_right agree).symm)

/-! ## The profile gate -/

abbrev KeySizeOk (entry : EntryPoint) (key : KeyRecord) : Prop :=
  key.blocks = entry.params.m ∧ key.kappa = entry.params.κ

abbrev BlocksOk (entry : EntryPoint) (runs : List Run) : Prop :=
  ∀ run ∈ runs, run.blocks = entry.params.m

abbrev ProfilesOk (entry : EntryPoint) (runs : List Run) : Prop :=
  ∀ run ∈ runs, run.profile = RunProfile.ofParams entry.params

/-- The checks of `compress::verify` and `compress::verify_key28` before the argument's
verifier. -/
def checkProfileGate (entry : EntryPoint) (key : KeyRecord) (runs : List Run) :
    Option ArgumentReject :=
  if key.mode = SetupMode.recursive then
    if KeySizeOk entry key then
      if BlocksOk entry runs then
        if ProfilesOk entry runs then none else some ArgumentReject.runProfile
      else some ArgumentReject.runBlocks
    else some ArgumentReject.keySize
  else some ArgumentReject.keyMode

theorem checkProfileGate_def (entry : EntryPoint) (key : KeyRecord) (runs : List Run) :
    checkProfileGate entry key runs =
      if key.mode = SetupMode.recursive then
        if KeySizeOk entry key then
          if BlocksOk entry runs then
            if ProfilesOk entry runs then none else some ArgumentReject.runProfile
          else some ArgumentReject.runBlocks
        else some ArgumentReject.keySize
      else some ArgumentReject.keyMode :=
  rfl

theorem checkProfileGate_keyMode (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (mode : ¬ key.mode = SetupMode.recursive) :
    checkProfileGate entry key runs = some ArgumentReject.keyMode :=
  (checkProfileGate_def entry key runs).trans (ite_eq_right mode)

theorem checkProfileGate_keySize (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (mode : key.mode = SetupMode.recursive) (size : ¬ KeySizeOk entry key) :
    checkProfileGate entry key runs = some ArgumentReject.keySize :=
  ((checkProfileGate_def entry key runs).trans (ite_eq_left mode)).trans (ite_eq_right size)

theorem checkProfileGate_runBlocks (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (mode : key.mode = SetupMode.recursive) (size : KeySizeOk entry key)
    (blocks : ¬ BlocksOk entry runs) :
    checkProfileGate entry key runs = some ArgumentReject.runBlocks :=
  (((checkProfileGate_def entry key runs).trans (ite_eq_left mode)).trans
    (ite_eq_left size)).trans (ite_eq_right blocks)

theorem checkProfileGate_runProfile (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (mode : key.mode = SetupMode.recursive) (size : KeySizeOk entry key)
    (blocks : BlocksOk entry runs) (profiles : ¬ ProfilesOk entry runs) :
    checkProfileGate entry key runs = some ArgumentReject.runProfile :=
  ((((checkProfileGate_def entry key runs).trans (ite_eq_left mode)).trans
    (ite_eq_left size)).trans (ite_eq_left blocks)).trans (ite_eq_right profiles)

theorem checkProfileGate_pass (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (mode : key.mode = SetupMode.recursive) (size : KeySizeOk entry key)
    (blocks : BlocksOk entry runs) (profiles : ProfilesOk entry runs) :
    checkProfileGate entry key runs = none :=
  ((((checkProfileGate_def entry key runs).trans (ite_eq_left mode)).trans
    (ite_eq_left size)).trans (ite_eq_left blocks)).trans (ite_eq_left profiles)

theorem checkProfileGate_eq_none_iff (entry : EntryPoint) (key : KeyRecord) (runs : List Run) :
    checkProfileGate entry key runs = none ↔
      key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ BlocksOk entry runs ∧
        ProfilesOk entry runs := by
  constructor
  · intro pass
    by_cases mode : key.mode = SetupMode.recursive
    · by_cases size : KeySizeOk entry key
      · by_cases blocks : BlocksOk entry runs
        · by_cases profiles : ProfilesOk entry runs
          · exact ⟨mode, size, blocks, profiles⟩
          · cases (checkProfileGate_runProfile entry key runs mode size blocks
              profiles).symm.trans pass
        · cases (checkProfileGate_runBlocks entry key runs mode size blocks).symm.trans pass
      · cases (checkProfileGate_keySize entry key runs mode size).symm.trans pass
    · cases (checkProfileGate_keyMode entry key runs mode).symm.trans pass
  · intro ok
    exact checkProfileGate_pass entry key runs ok.1 ok.2.1 ok.2.2.1 ok.2.2.2

theorem checkProfileGate_eq_some_iff (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (reason : ArgumentReject) :
    checkProfileGate entry key runs = some reason ↔
      (¬ key.mode = SetupMode.recursive ∧ reason = ArgumentReject.keyMode) ∨
      (key.mode = SetupMode.recursive ∧ ¬ KeySizeOk entry key ∧
        reason = ArgumentReject.keySize) ∨
      (key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ ¬ BlocksOk entry runs ∧
        reason = ArgumentReject.runBlocks) ∨
      (key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ BlocksOk entry runs ∧
        ¬ ProfilesOk entry runs ∧ reason = ArgumentReject.runProfile) := by
  constructor
  · intro found
    by_cases mode : key.mode = SetupMode.recursive
    · by_cases size : KeySizeOk entry key
      · by_cases blocks : BlocksOk entry runs
        · by_cases profiles : ProfilesOk entry runs
          · cases (checkProfileGate_pass entry key runs mode size blocks profiles).symm.trans
              found
          · exact Or.inr (Or.inr (Or.inr ⟨mode, size, blocks, profiles,
              (Option.some.inj ((checkProfileGate_runProfile entry key runs mode size blocks
                profiles).symm.trans found)).symm⟩))
        · exact Or.inr (Or.inr (Or.inl ⟨mode, size, blocks,
            (Option.some.inj ((checkProfileGate_runBlocks entry key runs mode size
              blocks).symm.trans found)).symm⟩))
      · exact Or.inr (Or.inl ⟨mode, size,
          (Option.some.inj ((checkProfileGate_keySize entry key runs mode
            size).symm.trans found)).symm⟩)
    · exact Or.inl ⟨mode,
        (Option.some.inj ((checkProfileGate_keyMode entry key runs mode).symm.trans found)).symm⟩
  · intro cause
    rcases cause with ⟨mode, same⟩ | ⟨mode, size, same⟩ | ⟨mode, size, blocks, same⟩ |
      ⟨mode, size, blocks, profiles, same⟩
    · exact (checkProfileGate_keyMode entry key runs mode).trans (congrArg some same.symm)
    · exact (checkProfileGate_keySize entry key runs mode size).trans (congrArg some same.symm)
    · exact (checkProfileGate_runBlocks entry key runs mode size blocks).trans
        (congrArg some same.symm)
    · exact (checkProfileGate_runProfile entry key runs mode size blocks profiles).trans
        (congrArg some same.symm)

/-! ## The lifecycle gate -/

/-- The three stages' verdicts in `verify_with`'s order. -/
def combine (statements : Option Reject) (dispatched : Except CodecReject Admission)
    (profile : Option ArgumentReject) : Except Reject Admission :=
  match statements, dispatched, profile with
  | some reject, _, _ => Except.error reject
  | none, .error reason, _ => Except.error (Reject.encoding reason)
  | none, .ok _, some reason => Except.error (Reject.argument reason)
  | none, .ok admission, none => Except.ok admission

/-- `verify_with` up to the proof body: the runs' statements, the wire's kind and mode, and the
entry point's key and profile checks. -/
def lifecycleGate (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (wire : Bytes) :
    Except Reject Admission :=
  combine (checkStatementsGate runs) (dispatch runs wire) (checkProfileGate entry key runs)

theorem combine_eq_ok_iff (statements : Option Reject)
    (dispatched : Except CodecReject Admission) (profile : Option ArgumentReject)
    (admission : Admission) :
    combine statements dispatched profile = Except.ok admission ↔
      statements = none ∧ dispatched = Except.ok admission ∧ profile = none := by
  cases statements with
  | some first =>
    constructor
    · intro admitted
      have impossible : Except.error first = Except.ok admission := admitted
      cases impossible
    · intro passed
      cases passed.1
  | none =>
    cases dispatched with
    | error codec =>
      constructor
      · intro admitted
        have impossible : Except.error (Reject.encoding codec) = Except.ok admission := admitted
        cases impossible
      · intro passed
        cases passed.2.1
    | ok fixed =>
      cases profile with
      | some argument =>
        constructor
        · intro admitted
          have impossible : Except.error (Reject.argument argument) = Except.ok admission :=
            admitted
          cases impossible
        · intro passed
          cases passed.2.2
      | none =>
        constructor
        · intro admitted
          have same : Except.ok fixed = Except.ok admission := admitted
          exact ⟨rfl, congrArg Except.ok (Except.ok.inj same), rfl⟩
        · intro passed
          exact congrArg Except.ok (Except.ok.inj passed.2.1)

theorem combine_eq_error_iff (statements : Option Reject)
    (dispatched : Except CodecReject Admission) (profile : Option ArgumentReject)
    (reject : Reject) :
    combine statements dispatched profile = Except.error reject ↔
      statements = some reject ∨
      (statements = none ∧
        ∃ reason, dispatched = Except.error reason ∧ reject = Reject.encoding reason) ∨
      (statements = none ∧ (∃ admission, dispatched = Except.ok admission) ∧
        ∃ reason, profile = some reason ∧ reject = Reject.argument reason) := by
  cases statements with
  | some first =>
    constructor
    · intro refused
      have same : Except.error first = Except.error reject := refused
      exact Or.inl (congrArg some (Except.error.inj same))
    · intro cause
      rcases cause with same | ⟨impossible, _⟩ | ⟨impossible, _⟩
      · exact congrArg Except.error (Option.some.inj same)
      · cases impossible
      · cases impossible
  | none =>
    cases dispatched with
    | error codec =>
      constructor
      · intro refused
        have same : Except.error (Reject.encoding codec) = Except.error reject := refused
        exact Or.inr (Or.inl ⟨rfl, codec, rfl, (Except.error.inj same).symm⟩)
      · intro cause
        rcases cause with impossible | ⟨_, inner, same, reason⟩ | ⟨_, ⟨_, impossible⟩, _⟩
        · cases impossible
        · have codecs : codec = inner := Except.error.inj same
          exact congrArg Except.error ((congrArg Reject.encoding codecs).trans reason.symm)
        · cases impossible
    | ok fixed =>
      cases profile with
      | some argument =>
        constructor
        · intro refused
          have same : Except.error (Reject.argument argument) = Except.error reject := refused
          exact Or.inr (Or.inr ⟨rfl, ⟨fixed, rfl⟩, argument, rfl, (Except.error.inj same).symm⟩)
        · intro cause
          rcases cause with impossible | ⟨_, _, impossible, _⟩ | ⟨_, _, inner, same, reason⟩
          · cases impossible
          · cases impossible
          · have arguments : argument = inner := Option.some.inj same
            exact congrArg Except.error
              ((congrArg Reject.argument arguments).trans reason.symm)
      | none =>
        constructor
        · intro refused
          have impossible : Except.ok fixed = Except.error reject := refused
          cases impossible
        · intro cause
          rcases cause with impossible | ⟨_, _, impossible, _⟩ | ⟨_, _, _, impossible, _⟩
          · cases impossible
          · cases impossible
          · cases impossible

/-- The gate admits exactly when each stage passes, and it refuses with the first failing stage's
reason. `checkStatementsGate_eq_some_iff`, `dispatch_eq_error_iff` and
`checkProfileGate_eq_some_iff` state each stage's reasons. -/
theorem gate_decision_iff (entry : EntryPoint) (key : KeyRecord) (runs : List Run)
    (wire : Bytes) :
    (∀ admission : Admission,
      lifecycleGate entry key runs wire = Except.ok admission ↔
        (∀ run ∈ runs, WidthOk run ∧ StepsOk run) ∧
        (VersionsAgree runs ∧ admission.version = runsVersion runs ∧
          wire = encodeEnvelope admission.mode.kind admission.version admission.body ∧
          (admission.mode = ProofMode.freshOnly → AllDirectFresh runs)) ∧
        key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ BlocksOk entry runs ∧
          ProfilesOk entry runs) ∧
    ∀ reject : Reject,
      lifecycleGate entry key runs wire = Except.error reject ↔
        checkStatementsGate runs = some reject ∨
        (checkStatementsGate runs = none ∧
          ∃ reason, dispatch runs wire = Except.error reason ∧
            reject = Reject.encoding reason) ∨
        (checkStatementsGate runs = none ∧
          (∃ admission, dispatch runs wire = Except.ok admission) ∧
          ∃ reason, checkProfileGate entry key runs = some reason ∧
            reject = Reject.argument reason) := by
  unfold lifecycleGate
  refine ⟨fun admission => ?_, fun reject => ?_⟩
  · exact (combine_eq_ok_iff (checkStatementsGate runs) (dispatch runs wire)
      (checkProfileGate entry key runs) admission).trans
      ⟨fun passed => ⟨(checkStatementsGate_eq_none_iff runs).mp passed.1,
          (dispatch_eq_ok_iff runs wire admission).mp passed.2.1,
          (checkProfileGate_eq_none_iff entry key runs).mp passed.2.2⟩,
        fun passed => ⟨(checkStatementsGate_eq_none_iff runs).mpr passed.1,
          (dispatch_eq_ok_iff runs wire admission).mpr passed.2.1,
          (checkProfileGate_eq_none_iff entry key runs).mpr passed.2.2⟩⟩
  · exact combine_eq_error_iff (checkStatementsGate runs) (dispatch runs wire)
      (checkProfileGate entry key runs) reject

/-! ## What an admission fixes -/

theorem admitted_key {entry : EntryPoint} {key : KeyRecord} {runs : List Run} {wire : Bytes}
    {admission : Admission}
    (admitted : lifecycleGate entry key runs wire = Except.ok admission) :
    key.mode = SetupMode.recursive ∧ key.blocks = entry.params.m ∧
      key.kappa = entry.params.κ :=
  have passed := ((gate_decision_iff entry key runs wire).1 admission).mp admitted
  ⟨passed.2.2.1, passed.2.2.2.1.1, passed.2.2.2.1.2⟩

theorem admitted_runs {entry : EntryPoint} {key : KeyRecord} {runs : List Run} {wire : Bytes}
    {admission : Admission}
    (admitted : lifecycleGate entry key runs wire = Except.ok admission) :
    ∀ run ∈ runs, run.profile = RunProfile.ofParams entry.params ∧ run.blocks = entry.params.m ∧
      WidthOk run ∧ 1 ≤ run.steps ∧ run.steps ≤ entry.params.L :=
  have passed := ((gate_decision_iff entry key runs wire).1 admission).mp admitted
  fun run member =>
    have profile := passed.2.2.2.2.2 run member
    ⟨profile, passed.2.2.2.2.1 run member, (passed.1 run member).1, (passed.1 run member).2.1,
      Nat.le_trans (passed.1 run member).2.2
        (Nat.le_of_eq (congrArg RunProfile.maxFolds profile))⟩

theorem admitted_wire {entry : EntryPoint} {key : KeyRecord} {runs : List Run} {wire : Bytes}
    {admission : Admission}
    (admitted : lifecycleGate entry key runs wire = Except.ok admission) :
    wire = encodeEnvelope admission.mode.kind admission.version admission.body ∧
      (admission.mode = ProofMode.freshOnly → AllDirectFresh runs) :=
  have passed := ((gate_decision_iff entry key runs wire).1 admission).mp admitted
  ⟨passed.2.1.2.2.1, passed.2.1.2.2.2⟩

/-- An admitted batch passes `CompressionKey.checkKappa`, which the argument's verifier runs
(`compress::check_kappa`): each run's rank is the key's. -/
theorem admitted_checkKappa {entry : EntryPoint} {key : KeyRecord} {runs : List Run}
    {wire : Bytes} {admission : Admission}
    (admitted : lifecycleGate entry key runs wire = Except.ok admission) :
    checkKappa key.kappa (runs.map fun run => run.profile.kappa) = true :=
  (checkKappa_eq_true_iff key.kappa (runs.map fun run => run.profile.kappa)).mpr
    fun _ member => by
      obtain ⟨run, inRuns, same⟩ := List.mem_map.mp member
      have profile := ((admitted_runs admitted) run inRuns).1
      exact same.symm.trans
        ((congrArg RunProfile.kappa profile).trans (admitted_key admitted).2.2.symm)

/-- The default entry point admits no `key28` key, no run of `key28`'s rank and no kind 16
wire. -/
theorem defaultV1_refuses_key28 (key : KeyRecord) (runs : List Run) (wire : Bytes)
    (admission : Admission)
    (key28 : key.kappa = Params.v2Key28.κ ∨ key.blocks = Params.v2Key28.m ∨
      (∃ run ∈ runs, run.profile.kappa = Params.v2Key28.κ) ∨ wire[3]? = some 16) :
    lifecycleGate EntryPoint.defaultV1 key runs wire ≠ Except.ok admission := by
  intro admitted
  rcases key28 with kappa | blocks | ⟨run, member, kappa⟩ | retired
  · exact absurd (kappa.symm.trans (admitted_key admitted).2.2) (by decide)
  · exact absurd (blocks.symm.trans (admitted_key admitted).2.1) (by decide)
  · exact absurd (kappa.symm.trans
      (congrArg RunProfile.kappa ((admitted_runs admitted) run member).1)) (by decide)
  · exact mode_kind_byte_ne_retired admission.mode (Option.some.inj
      ((encodeEnvelope_kind_byte admission.mode.kind admission.version admission.body).symm.trans
        ((congrArg (fun bytes : Bytes => bytes[3]?) (admitted_wire admitted).1).symm.trans
          retired)))

/-- The default entry point refuses the registered `key28` record. -/
theorem defaultV1_refuses_key28_record (key28 : IVC.Lane.Key28File.Key) (runs : List Run)
    (wire : Bytes) (admission : Admission) :
    lifecycleGate EntryPoint.defaultV1 key28.record runs wire ≠ Except.ok admission :=
  defaultV1_refuses_key28 key28.record runs wire admission (Or.inl rfl)

/-- The opt-in entry point admits only a kind 15 wire under a recursive key of `key28`'s blocks and
rank, on runs of `key28`'s profile. It refuses v1's key and runs, a direct key, a fresh-only proof
and a kind 16 wire. -/
theorem optInKey28_only_recursive_key28 (key : KeyRecord) (runs : List Run) (wire : Bytes)
    (admission : Admission)
    (admitted : lifecycleGate EntryPoint.optInKey28 key runs wire = Except.ok admission) :
    key.mode = SetupMode.recursive ∧ key.blocks = 2 ^ 18 ∧ key.kappa = 16 ∧
    admission.mode = ProofMode.general ∧ wire[3]? = some 15 ∧
    ∀ run ∈ runs, run.profile = RunProfile.mk 16 4 64 27 ∧ run.blocks = 2 ^ 18 ∧
      1 ≤ run.steps ∧ run.steps ≤ 64 := by
  have fixed := admitted_key admitted
  have each := admitted_runs admitted
  have framed := admitted_wire admitted
  have general : admission.mode = ProofMode.general := by
    cases chosen : admission.mode with
    | general => rfl
    | freshOnly =>
      have direct := framed.2 chosen
      obtain ⟨run, member⟩ := List.exists_mem_of_ne_nil runs direct.1
      exact absurd ((direct.2 run member).2.1.symm.trans
        (congrArg RunProfile.ncB (each run member).1)) (by decide)
  exact ⟨fixed.1, fixed.2.1, fixed.2.2, general,
    (congrArg (fun bytes : Bytes => bytes[3]?) framed.1).trans
      ((encodeEnvelope_kind_byte admission.mode.kind admission.version admission.body).trans
        (congrArg (fun mode : ProofMode => some mode.kind.byte) general)),
    fun run member => ⟨(each run member).1.trans key28_profile, (each run member).2.1,
      (each run member).2.2.2.1, (each run member).2.2.2.2⟩⟩

/-- Neither entry point reaches its profile gate on a kind 16 wire: the refusal is the same for
every entry point and key, and it is a statement or an encoding refusal. -/
theorem retired_kind16_always_rejected (runs : List Run) (m₀ m₁ m₂ v : UInt8) (body : Bytes) :
    ∃ reject : Reject, (∀ reason, reject ≠ Reject.argument reason) ∧
      ∀ (entry : EntryPoint) (key : KeyRecord),
        lifecycleGate entry key runs (m₀ :: m₁ :: m₂ :: 16 :: v :: body) =
          Except.error reject := by
  cases statements : checkStatementsGate runs with
  | some first =>
    refine ⟨first, fun _ same => ?_, fun entry key => ?_⟩
    · obtain ⟨_, _, _, _, _, _, _, shape⟩ :=
        (checkStatementsGate_eq_some_iff runs first).mp statements
      cases shape.symm.trans same
    · exact ((gate_decision_iff entry key runs (m₀ :: m₁ :: m₂ :: 16 :: v :: body)).2 first).mpr
        (Or.inl statements)
  | none =>
    refine ⟨Reject.encoding (if VersionsAgree runs then CodecReject.format FormatError.header
      else CodecReject.invalid), fun _ same => ?_, fun entry key => ?_⟩
    · cases same
    · exact ((gate_decision_iff entry key runs (m₀ :: m₁ :: m₂ :: 16 :: v :: body)).2
        (Reject.encoding (if VersionsAgree runs then CodecReject.format FormatError.header
          else CodecReject.invalid))).mpr
        (Or.inr (Or.inl ⟨statements,
          if VersionsAgree runs then CodecReject.format FormatError.header
          else CodecReject.invalid,
          dispatch_retired runs m₀ m₁ m₂ v body, rfl⟩))

/-! ## Registered witnesses -/

/-- A recursive key of the parameters' blocks and rank. `Key28File.Key.record` is
`registeredKey Params.v2Key28` on its payloads. -/
def registeredKey (p : Params) (commitment setupPrefixes : Bytes) : KeyRecord :=
  KeyRecord.mk p.m p.κ SetupMode.recursive commitment setupPrefixes

/-- A run of the parameters' profile and blocks at state width `4` from zeros, on a layout that
takes direct assignments. -/
def registeredRun (p : Params) (version : UInt8) (steps : ℕ) : Run :=
  { profile := RunProfile.ofParams p, blocks := p.m, version := version, stateWidth := 4,
    directLayout := true, steps := steps, z0 := [0, 0, 0, 0], zn := [0, 0, 0, 0] }

theorem key28_record_registered (key : IVC.Lane.Key28File.Key) :
    key.record = registeredKey Params.v2Key28 key.commitment key.setupPrefixes :=
  rfl

/-- The gate admits a v1 general proof, a v1 fresh-only proof and a `key28` general proof. -/
theorem gate_admits_registered :
    lifecycleGate EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
        [registeredRun Params.v1 1 2] (encodeEnvelope Kind.compressedFinalProof 1 []) =
      Except.ok (Admission.mk ProofMode.general 1 []) ∧
    lifecycleGate EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
        [registeredRun Params.v1 1 1] (encodeEnvelope Kind.factoredFreshProof 1 []) =
      Except.ok (Admission.mk ProofMode.freshOnly 1 []) ∧
    lifecycleGate EntryPoint.optInKey28
        (IVC.Lane.Key28File.Key.record (IVC.Lane.Key28File.Key.mk [] [] 0 0))
        [registeredRun Params.v2Key28 1 2] (encodeEnvelope Kind.compressedFinalProof 1 []) =
      Except.ok (Admission.mk ProofMode.general 1 []) := by
  refine ⟨?_, ?_, ?_⟩
  · exact ((gate_decision_iff EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
      [registeredRun Params.v1 1 2] (encodeEnvelope Kind.compressedFinalProof 1 [])).1
      (Admission.mk ProofMode.general 1 [])).mpr
      ⟨by decide, ⟨by decide, rfl, rfl, by decide⟩, rfl, by decide, by decide, by decide⟩
  · exact ((gate_decision_iff EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
      [registeredRun Params.v1 1 1] (encodeEnvelope Kind.factoredFreshProof 1 [])).1
      (Admission.mk ProofMode.freshOnly 1 [])).mpr
      ⟨by decide, ⟨by decide, rfl, rfl, by decide⟩, rfl, by decide, by decide, by decide⟩
  · exact ((gate_decision_iff EntryPoint.optInKey28
      (IVC.Lane.Key28File.Key.record (IVC.Lane.Key28File.Key.mk [] [] 0 0))
      [registeredRun Params.v2Key28 1 2] (encodeEnvelope Kind.compressedFinalProof 1 [])).1
      (Admission.mk ProofMode.general 1 [])).mpr
      ⟨by decide, ⟨by decide, rfl, rfl, by decide⟩, rfl, by decide, by decide, by decide⟩

end ProtogaLattice.Exec.CompressedLifecycleGate
