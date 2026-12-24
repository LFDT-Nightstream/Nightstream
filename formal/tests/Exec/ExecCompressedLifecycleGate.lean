import ProtogaLattice.Proofs.IVC.Key28EndToEnd
import tests.Meta.AxiomAudit

/-! # Compressed final proof lifecycle: entry points, wire dispatch and profile gates -/

namespace ProtogaLattice.Tests.ExecCompressedLifecycleGate

open Exec.WireEnvelope Exec.CompressedLifecycleGate Exec.IVC.Lane.CompressionKey

/-- `lifecycleGate` is the head of `verify_lane_ivc_compressed` (`EntryPoint.defaultV1`) and of
`verify_lane_ivc_compressed_key28` (`EntryPoint.optInKey28`): the runs' statements, the wire's kind
and mode, then the entry point's key and profile checks.
It admits exactly when each stage passes, and it refuses with the first failing stage's reason; the
next three clauses state each stage's reasons.
The default entry point admits no `key28` key, no run of `key28`'s rank and no kind 16 wire.
The opt-in entry point admits only a kind 15 wire under a recursive key of `2^18` blocks and rank
16, on runs of `key28`'s profile.
A kind 16 wire is refused before either profile gate, with one reason for every entry point and
key.
The gate admits a v1 general proof, a v1 fresh-only proof and a `key28` general proof. -/
def CompressedLifecycleProfileGates : Prop :=
  (∀ (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (wire : List UInt8)
      (admission : Admission),
    lifecycleGate entry key runs wire = Except.ok admission ↔
      (∀ run ∈ runs, WidthOk run ∧ StepsOk run) ∧
      (VersionsAgree runs ∧ admission.version = runsVersion runs ∧
        wire = encodeEnvelope admission.mode.kind admission.version admission.body ∧
        (admission.mode = ProofMode.freshOnly → AllDirectFresh runs)) ∧
      key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ BlocksOk entry runs ∧
        ProfilesOk entry runs) ∧
  (∀ (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (wire : List UInt8)
      (reject : Reject),
    lifecycleGate entry key runs wire = Except.error reject ↔
      checkStatementsGate runs = some reject ∨
      (checkStatementsGate runs = none ∧
        ∃ reason, dispatch runs wire = Except.error reason ∧
          reject = Reject.encoding reason) ∨
      (checkStatementsGate runs = none ∧
        (∃ admission, dispatch runs wire = Except.ok admission) ∧
        ∃ reason, checkProfileGate entry key runs = some reason ∧
          reject = Reject.argument reason)) ∧
  (∀ (runs : List Run) (reject : Reject),
    checkStatementsGate runs = some reject ↔
      ∃ (before : List Run) (run : Run) (after : List Run) (reason : StatementReject),
        runs = before ++ run :: after ∧ (∀ earlier ∈ before, checkStatement earlier = none) ∧
        checkStatement run = some reason ∧ reject = Reject.run before.length reason) ∧
  (∀ (runs : List Run) (wire : List UInt8) (reject : CodecReject),
    dispatch runs wire = Except.error reject ↔
      (¬ VersionsAgree runs ∧ reject = CodecReject.invalid) ∨
      (VersionsAgree runs ∧ ∃ error,
        openEnvelope (selectMode wire).kind (runsVersion runs) wire = Except.error error ∧
        reject = CodecReject.format error) ∨
      (VersionsAgree runs ∧
        (∃ body, openEnvelope (selectMode wire).kind (runsVersion runs) wire = Except.ok body) ∧
        selectMode wire = ProofMode.freshOnly ∧ ¬ AllDirectFresh runs ∧
        reject = CodecReject.invalid)) ∧
  (∀ (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (reason : ArgumentReject),
    checkProfileGate entry key runs = some reason ↔
      (¬ key.mode = SetupMode.recursive ∧ reason = ArgumentReject.keyMode) ∨
      (key.mode = SetupMode.recursive ∧ ¬ KeySizeOk entry key ∧
        reason = ArgumentReject.keySize) ∨
      (key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ ¬ BlocksOk entry runs ∧
        reason = ArgumentReject.runBlocks) ∨
      (key.mode = SetupMode.recursive ∧ KeySizeOk entry key ∧ BlocksOk entry runs ∧
        ¬ ProfilesOk entry runs ∧ reason = ArgumentReject.runProfile)) ∧
  (∀ (key : KeyRecord) (runs : List Run) (wire : List UInt8) (admission : Admission),
    key.kappa = Params.v2Key28.κ ∨ key.blocks = Params.v2Key28.m ∨
      (∃ run ∈ runs, run.profile.kappa = Params.v2Key28.κ) ∨ wire[3]? = some 16 →
    lifecycleGate EntryPoint.defaultV1 key runs wire ≠ Except.ok admission) ∧
  (∀ (key28 : Exec.IVC.Lane.Key28File.Key) (runs : List Run) (wire : List UInt8)
      (admission : Admission),
    lifecycleGate EntryPoint.defaultV1 key28.record runs wire ≠ Except.ok admission) ∧
  (∀ (key : KeyRecord) (runs : List Run) (wire : List UInt8) (admission : Admission),
    lifecycleGate EntryPoint.optInKey28 key runs wire = Except.ok admission →
      key.mode = SetupMode.recursive ∧ key.blocks = 2 ^ 18 ∧ key.kappa = 16 ∧
      admission.mode = ProofMode.general ∧ wire[3]? = some 15 ∧
      ∀ run ∈ runs, run.profile = RunProfile.mk 16 4 64 27 ∧ run.blocks = 2 ^ 18 ∧
        1 ≤ run.steps ∧ run.steps ≤ 64) ∧
  (∀ (runs : List Run) (m₀ m₁ m₂ v : UInt8) (body : List UInt8),
    ∃ reject : Reject, (∀ reason, reject ≠ Reject.argument reason) ∧
      ∀ (entry : EntryPoint) (key : KeyRecord),
        lifecycleGate entry key runs (m₀ :: m₁ :: m₂ :: 16 :: v :: body) =
          Except.error reject) ∧
  lifecycleGate EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
      [registeredRun Params.v1 1 2] (encodeEnvelope Kind.compressedFinalProof 1 []) =
    Except.ok (Admission.mk ProofMode.general 1 []) ∧
  lifecycleGate EntryPoint.defaultV1 (registeredKey Params.v1 [] [])
      [registeredRun Params.v1 1 1] (encodeEnvelope Kind.factoredFreshProof 1 []) =
    Except.ok (Admission.mk ProofMode.freshOnly 1 []) ∧
  lifecycleGate EntryPoint.optInKey28
      (Exec.IVC.Lane.Key28File.Key.record (Exec.IVC.Lane.Key28File.Key.mk [] [] 0 0))
      [registeredRun Params.v2Key28 1 2] (encodeEnvelope Kind.compressedFinalProof 1 []) =
    Except.ok (Admission.mk ProofMode.general 1 [])

theorem compressedLifecycleProfileGates : CompressedLifecycleProfileGates :=
  ⟨fun entry key runs wire => (gate_decision_iff entry key runs wire).1,
    fun entry key runs wire => (gate_decision_iff entry key runs wire).2,
    checkStatementsGate_eq_some_iff,
    dispatch_eq_error_iff,
    checkProfileGate_eq_some_iff,
    defaultV1_refuses_key28,
    defaultV1_refuses_key28_record,
    optInKey28_only_recursive_key28,
    retired_kind16_always_rejected,
    gate_admits_registered⟩

private def v1Key : KeyRecord := registeredKey Params.v1 [] []

private def key28Key : KeyRecord := registeredKey Params.v2Key28 [] []

private def v1Run (steps : ℕ) : Run := registeredRun Params.v1 1 steps

private def key28Run (steps : ℕ) : Run := registeredRun Params.v2Key28 1 steps

private def general (version : UInt8) : List UInt8 :=
  encodeEnvelope Kind.compressedFinalProof version []

private def freshOnly (version : UInt8) : List UInt8 :=
  encodeEnvelope Kind.factoredFreshProof version []

private def refusal : Except Reject Admission → Option Reject
  | Except.error reject => some reject
  | Except.ok _ => none

private def admits (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (wire : List UInt8)
    (mode : ProofMode) (version : UInt8) : Bool :=
  (lifecycleGate entry key runs wire).toOption == some (Admission.mk mode version (wire.drop 5))

private def refuses (entry : EntryPoint) (key : KeyRecord) (runs : List Run) (wire : List UInt8)
    (reject : Reject) : Bool :=
  refusal (lifecycleGate entry key runs wire) == some reject

private def onDefault (runs : List Run) (wire : List UInt8) (reject : Reject) : Bool :=
  refuses EntryPoint.defaultV1 v1Key runs wire reject

private def onKey28 (runs : List Run) (wire : List UInt8) (reject : Reject) : Bool :=
  refuses EntryPoint.optInKey28 key28Key runs wire reject

private def badHeader : Reject := Reject.encoding (CodecReject.format FormatError.header)

private def badVersion (found : UInt8) : Reject :=
  Reject.encoding (CodecReject.format (FormatError.version found))

private def invalid : Reject := Reject.encoding CodecReject.invalid

#guard admits EntryPoint.defaultV1 v1Key [v1Run 2] (general 1) ProofMode.general 1
#guard admits EntryPoint.defaultV1 v1Key [v1Run 1] (general 1) ProofMode.general 1
#guard admits EntryPoint.defaultV1 v1Key [v1Run 64, v1Run 2] (general 1) ProofMode.general 1
#guard admits EntryPoint.defaultV1 v1Key [v1Run 1] (freshOnly 1) ProofMode.freshOnly 1
#guard admits EntryPoint.defaultV1 v1Key [v1Run 1, v1Run 1] (freshOnly 1) ProofMode.freshOnly 1
#guard admits EntryPoint.defaultV1 v1Key [registeredRun Params.v1 2 1] (freshOnly 2)
  ProofMode.freshOnly 2
#guard admits EntryPoint.defaultV1 v1Key [v1Run 2]
  (encodeEnvelope Kind.compressedFinalProof 1 [7, 8, 9]) ProofMode.general 1
#guard admits EntryPoint.defaultV1 v1Key [] (general 1) ProofMode.general 1
#guard admits EntryPoint.optInKey28 key28Key [key28Run 2] (general 1) ProofMode.general 1
#guard admits EntryPoint.optInKey28 key28Key [registeredRun Params.v2Key28 2 64] (general 2)
  ProofMode.general 2
#guard admits EntryPoint.optInKey28
  (Exec.IVC.Lane.Key28File.Key.record (Exec.IVC.Lane.Key28File.Key.mk [1] [2] 3 4))
  [key28Run 1, key28Run 2] (general 1) ProofMode.general 1

#guard onDefault [v1Run 0] (general 1) (Reject.run 0 StatementReject.steps)
#guard onDefault [{ v1Run 0 with zn := [1, 0, 0, 0] }] (general 1)
  (Reject.run 0 StatementReject.steps)
#guard onDefault [v1Run 65] (general 1) (Reject.run 0 StatementReject.steps)
#guard onDefault [v1Run 2, v1Run 65] (general 1) (Reject.run 1 StatementReject.steps)
#guard onDefault [{ v1Run 2 with z0 := [0, 0, 0] }] (general 1)
  (Reject.run 0 StatementReject.stateWidth)
#guard onDefault [{ v1Run 2 with zn := [0, 0, 0, 0, 0] }] (general 1)
  (Reject.run 0 StatementReject.stateWidth)
#guard onDefault [{ v1Run 0 with z0 := [] }, v1Run 0] (general 1)
  (Reject.run 0 StatementReject.stateWidth)
#guard onDefault [v1Run 2, v1Run 0, { v1Run 2 with zn := [] }] (general 1)
  (Reject.run 1 StatementReject.steps)
#guard onDefault [v1Run 0] [80, 71, 76, 16, 1] (Reject.run 0 StatementReject.steps)
#guard refuses EntryPoint.defaultV1 key28Key [v1Run 65] [] (Reject.run 0 StatementReject.steps)
#guard onKey28 [key28Run 65] (general 1) (Reject.run 0 StatementReject.steps)

#guard [EntryPoint.defaultV1, EntryPoint.optInKey28].all fun entry =>
  [v1Key, key28Key].all fun key =>
    [[v1Run 2], [key28Run 2], [v1Run 1], []].all fun runs =>
      ([1, 2] : List UInt8).all fun version =>
        refuses entry key runs [80, 71, 76, 16, version] badHeader
#guard ([1, 2, 3, 4, 10, 11, 12, 13, 14, 16] : List UInt8).all fun kind =>
  onDefault [v1Run 2] [80, 71, 76, kind, 1] badHeader
#guard onDefault [v1Run 2] [81, 71, 76, 15, 1] badHeader
#guard onDefault [v1Run 1] [80, 71, 77, 17, 1] badHeader
#guard onDefault [v1Run 2] [] badHeader
#guard onDefault [v1Run 2] [80, 71, 76, 15] badHeader
#guard onDefault [v1Run 1] [80, 71, 76, 17] badHeader
#guard onDefault [v1Run 2] (general 0) (badVersion 0)
#guard onDefault [v1Run 2] (general 2) (badVersion 2)
#guard onDefault [v1Run 2] (general 3) (badVersion 3)
#guard onDefault [v1Run 1] (freshOnly 3) (badVersion 3)
#guard onDefault [] (general 2) (badVersion 2)
#guard onKey28 [registeredRun Params.v2Key28 2 2] (general 1) (badVersion 1)
#guard onKey28 [key28Run 1] (freshOnly 2) (badVersion 2)
#guard onDefault [v1Run 2, registeredRun Params.v1 2 2] (general 1) invalid
#guard onDefault [v1Run 2, registeredRun Params.v1 2 2] [80, 71, 76, 16, 1] invalid
#guard onDefault [v1Run 2] (freshOnly 1) invalid
#guard onDefault [v1Run 1, v1Run 2] (freshOnly 1) invalid
#guard onDefault [{ v1Run 1 with directLayout := false }] (freshOnly 1) invalid
#guard onDefault [] (freshOnly 1) invalid
#guard onDefault [key28Run 1] (freshOnly 1) invalid
#guard onKey28 [key28Run 1] (freshOnly 1) invalid

#guard refuses EntryPoint.defaultV1 { v1Key with mode := SetupMode.direct } [v1Run 2] (general 1)
  (Reject.argument ArgumentReject.keyMode)
#guard refuses EntryPoint.optInKey28 { key28Key with mode := SetupMode.direct } [v1Run 2]
  (general 1) (Reject.argument ArgumentReject.keyMode)
#guard refuses EntryPoint.defaultV1 key28Key [v1Run 2] (general 1)
  (Reject.argument ArgumentReject.keySize)
#guard refuses EntryPoint.defaultV1 { v1Key with blocks := 512 } [v1Run 2] (general 1)
  (Reject.argument ArgumentReject.keySize)
#guard refuses EntryPoint.defaultV1 { v1Key with kappa := 16 } [v1Run 2] (general 1)
  (Reject.argument ArgumentReject.keySize)
#guard refuses EntryPoint.defaultV1 key28Key [v1Run 1] (freshOnly 1)
  (Reject.argument ArgumentReject.keySize)
#guard refuses EntryPoint.optInKey28 v1Key [key28Run 2] (general 1)
  (Reject.argument ArgumentReject.keySize)
#guard refuses EntryPoint.optInKey28 { key28Key with blocks := 512 } [key28Run 2] (general 1)
  (Reject.argument ArgumentReject.keySize)
#guard onDefault [key28Run 2] (general 1) (Reject.argument ArgumentReject.runBlocks)
#guard onDefault [v1Run 2, { v1Run 2 with blocks := 512 }] (general 1)
  (Reject.argument ArgumentReject.runBlocks)
#guard onDefault [{ v1Run 2 with profile := RunProfile.mk 17 2 32 128 }, key28Run 2] (general 1)
  (Reject.argument ArgumentReject.runBlocks)
#guard onDefault [{ v1Run 2 with profile := RunProfile.mk 17 2 32 128 }] (general 1)
  (Reject.argument ArgumentReject.runProfile)
#guard onDefault [{ v1Run 2 with profile := RunProfile.mk 17 2 64 27 }] (general 1)
  (Reject.argument ArgumentReject.runProfile)
#guard onKey28 [v1Run 2] (general 1) (Reject.argument ArgumentReject.runBlocks)
#guard onKey28 [v1Run 1] (freshOnly 1) (Reject.argument ArgumentReject.runBlocks)
#guard onKey28 [{ key28Run 2 with profile := RunProfile.mk 16 2 64 27 }] (general 1)
  (Reject.argument ArgumentReject.runProfile)
#guard onKey28 [{ key28Run 1 with profile := RunProfile.mk 16 2 64 27 }] (freshOnly 1)
  (Reject.argument ArgumentReject.runProfile)
#guard onKey28 [{ key28Run 2 with profile := RunProfile.mk 16 4 64 128 }] (general 1)
  (Reject.argument ArgumentReject.runProfile)

#guard checkStatementsGate [] == none && checkStatementsGate [v1Run 1, key28Run 64] == none
#guard checkProfileGate EntryPoint.defaultV1 v1Key [] == none &&
  checkProfileGate EntryPoint.optInKey28 key28Key [] == none
#guard selectMode (freshOnly 1) == ProofMode.freshOnly &&
  selectMode (general 1) == ProofMode.general &&
  selectMode [80, 71, 76, 16, 1] == ProofMode.general &&
  selectMode [0, 0, 0, 17] == ProofMode.freshOnly && selectMode [80, 71, 76] == ProofMode.general
#guard checkKappa v1Key.kappa ([v1Run 1, v1Run 2].map fun run => run.profile.kappa) &&
  !checkKappa v1Key.kappa ([v1Run 1, key28Run 2].map fun run => run.profile.kappa)
#guard RunProfile.ofParams Params.v1 == RunProfile.mk 17 2 64 128 &&
  RunProfile.ofParams Params.v2Key28 == RunProfile.mk 16 4 64 27 &&
  RunProfile.ofParams Params.v2Key28Ternary == RunProfile.mk 16 2 64 27

section EndToEnd
open ProtogaLattice.Compression
open Exec Exec.Circuit Exec.IVC Exec.IVC.Lane Exec.IVC.Key28EndToEnd
open CompressedArgument CompressionKey Key28File Key28Transcript Key28Checks
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] neZero_64

open Classical in
/-- End-to-end public entrypoint composition for `verify_lane_ivc_compressed_key28`
(`EntryPoint.optInKey28`) and `verify_lane_ivc_compressed` (`EntryPoint.defaultV1`) on the pinned
two-step `chainApp` stock setup: connects the lifecycle gate (`F3`), wire framing (`C7`),
VK2/`checkKappa` binding (`G14`), `Key28File.checked` and `verifyStockRegisteredBits` (`G12`),
`passingExec` → `Gate`/`Bound`/`S.Clear`/`AcceptsSplit` on `seedBits wire` (`G15`/`G2`),
`RunProof.Pre` and `stateHash_key28_eq` (`F1`), `twoStep_validRun_iff_chainF` (`D2`), and the
false-history event into conditional compressed knowledge soundness (`I3`, with `V2Key28LaneFits`
and `Key28.ReadyLayout` discharged, explicitly parameterized over `Assumption1`, `Closed`, and
`AdmittedOpeningKnowledge`). -/
def Key28PublicEntrypointEndToEnd : Prop :=
  (∀ (z0 zn : Key28File.State) (key : Key28File.Key) (vkBytes : Bytes) (ranks : Fin 1 → ℕ)
      (pp : Key28File.State) (verifyOpening : VerifyOpening) (wire : Bytes),
    verifyTwoStepChainExec EntryPoint.defaultV1 z0 zn key vkBytes ranks pp verifyOpening wire = none) ∧
  (∀ (entry : EntryPoint) (z0 zn : Key28File.State) (key : Key28File.Key) (vkBytes : Bytes)
      (ranks : Fin 1 → ℕ) (pp : Key28File.State) (verifyOpening : VerifyOpening)
      {b : UInt8} (_ : b ∈ Kind.retired) (v : UInt8) (body : Bytes),
    verifyTwoStepChainExec entry z0 zn key vkBytes ranks pp verifyOpening
      (80 :: 71 :: 76 :: b :: v :: body) = none) ∧
  (∀ (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State} (key : Key28File.Key)
      (_ : key.commitmentBytes = 471) (ranks : Fin 1 → ℕ)
      (rf : ReplayedFile (twoStep z0 zn))
      (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed
        chainApp.block chainApp.block.fields) 1))
      (four : S.lookups = 4)
      (span : (S.layout Key28Checks.steps).spanVars =
        Key28Schedule.tableSpan (List.ofFn Key28Checks.steps))
      (_ : S.layout Key28Checks.steps = Key28Schedule.placedLayout rf.row Key28Checks.steps)
      (_ : S.rowVars = 4)
      (_ : S.boundFn Key28Checks.steps 0 = 384)
      (_ : (S.vf Key28Checks.steps).zeros =
        rf.row.2 - Key28Schedule.tableSpan (List.ofFn Key28Checks.steps) - 2)
      (verifyOpening : VerifyOpening) (wire : Bytes),
    let lane := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
    verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn key key28Bytes ranks lane.ppElems
        verifyOpening wire = some rf ↔
      Key28File.checked (twoStep z0 zn) key key28Bytes ranks h8 ScheduledFile.pinnedSeed
        chainApp.block chainApp.block.fields S four span verifyOpening wire = some rf) ∧
  (∀ (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State} (commitment prefixes : Bytes)
      (verifyOpening : VerifyOpening) (wire : Bytes) (rf : ReplayedFile (twoStep z0 zn)),
    let lane := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
    let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chainApp.block
      chainApp.block.fields (26, 27)
    let runs := rf.runs (twoStep z0 zn) h8 ScheduledFile.pinnedSeed chainApp.block
      chainApp.block.fields
    verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn ⟨commitment, prefixes, 471, 26⟩ key28Bytes
        (fun _ => 16) lane.ppElems verifyOpening wire = some rf →
      decodeEnvelope wire =
        some (Kind.compressedFinalProof, 1, (Key28File.codec (twoStep z0 zn)).encode rf.file) ∧
      openEnvelope Kind.compressedFinalProof 1 wire =
        Except.ok ((Key28File.codec (twoStep z0 zn)).encode rf.file) ∧
      key28Bytes = encodeVK2 (Key28File.Key.record ⟨commitment, prefixes, 471, 26⟩) ∧
      checkKappa 16 (List.ofFn (fun _ : Fin 1 => 16)) = true ∧
      (∀ i, (runs i).Pre) ∧
      Key28.Gate lane cfg wire runs ∧
      Key28.Bound lane cfg wire ∧
      Key28File.verifyStockRegisteredBits (twoStep z0 zn) commitment prefixes h8
        chainApp.block chainApp.block.fields verifyOpening (AdaptiveFoldGame.seedBits wire) =
        some runs ∧
      (∀ n a b U, lane.stateHash ⟨lane.ppElems, n, a, b, U⟩ =
        key28StateHash lane.ppElems n a b U) ∧
      ((∃ ws : List lane.types.Witness, ws.length = 2 ∧
        (v2Key28LaneScheme h8 ScheduledFile.pinnedSeed chainApp.block
          chainApp.block.fields).ValidRun z0 ws ∧
        ws.foldl lane.F z0 = zn) ↔ zn = chainF (chainF z0))) ∧
  (∀ (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State} (commitment prefixes wire : Bytes)
      (rf : ReplayedFile (twoStep z0 zn)) (verifyOpening : VerifyOpening),
    verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn ⟨commitment, prefixes, 471, 26⟩ key28Bytes
        (fun _ => 16)
        (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields).ppElems
        verifyOpening wire = some rf →
      ∀ (W V : Table),
      (∀ i, let request := openingRequests rf commitment i
        let S := stockSetup (twoStep z0 zn) commitment prefixes h8 chainApp.block
          chainApp.block.fields rf.row (AdaptiveFoldGame.seedBits wire)
        request.value = Compression.Lib.mle request.point
          (openingTable (P := S.argParams Key28Checks.steps) W V i)) →
      Outside h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
        (stockSetup (twoStep z0 zn) commitment prefixes h8 chainApp.block
          chainApp.block.fields rf.row (AdaptiveFoldGame.seedBits wire))
        rf.file
        (ReplayedFile.path (twoStep z0 zn) h8 ScheduledFile.pinnedSeed chainApp.block
          chainApp.block.fields
          (stockSetup (twoStep z0 zn) commitment prefixes h8 chainApp.block
            chainApp.block.fields rf.row (AdaptiveFoldGame.seedBits wire))
          rfl rfl rf) rfl W V →
      let lane := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
      let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chainApp.block
        chainApp.block.fields (26, 27)
      let S := stockSetup (twoStep z0 zn) commitment prefixes h8 chainApp.block
        chainApp.block.fields rf.row (AdaptiveFoldGame.seedBits wire)
      let path := ReplayedFile.path (twoStep z0 zn) h8 ScheduledFile.pinnedSeed chainApp.block
        chainApp.block.fields S rfl rfl rf
      let o : Exec.IVC.Lane.Outcome (Key28.lanes lane 1) :=
        ⟨rf.file.runs h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields,
          Key28File.Replay.freshOutput h8 ScheduledFile.pinnedSeed chainApp.block
            chainApp.block.fields S rf.file path,
          Key28File.Replay.statement h8 ScheduledFile.pinnedSeed chainApp.block
            chainApp.block.fields S rf.file path, W⟩
      Key28.Gate lane cfg wire o.1 ∧ Key28.Bound lane cfg wire ∧ S.Clear o ∧
        (v2Key28LaneScheme h8 ScheduledFile.pinnedSeed chainApp.block
            chainApp.block.fields).AcceptsSplit
          (fun k U u p =>
            (v2Key28LaneRelations h8 ScheduledFile.pinnedSeed chainApp.block
                chainApp.block.fields).running (k - 1) U
              ((Key28.extractOf lane 0 S) k U u p).1 ∧
            (v2Key28LaneRelations h8 ScheduledFile.pinnedSeed chainApp.block
                chainApp.block.fields).fresh u
              ((Key28.extractOf lane 0 S) k U u p).2)
          (Key28.claimOf lane 0 (some (some o)))) ∧
  (∀ (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State} (commitment prefixes wire : Bytes)
      (rf : ReplayedFile (twoStep z0 zn)) (verifyOpening : VerifyOpening),
    verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn ⟨commitment, prefixes, 471, 26⟩ key28Bytes
        (fun _ => 16)
        (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields).ppElems
        verifyOpening wire = some rf →
      ∀ (o : Exec.IVC.Lane.Outcome (Key28.lanes (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed
          chainApp.block chainApp.block.fields) 1)),
        o.1 = rf.runs (twoStep z0 zn) h8 ScheduledFile.pinnedSeed chainApp.block
          chainApp.block.fields →
        zn ≠ chainF (chainF z0) →
        Key28.Gate (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block
            chainApp.block.fields)
          (stockConfig (twoStep z0 zn) commitment prefixes h8 chainApp.block
            chainApp.block.fields (26, 27)) wire o.1 ∧
        Key28.FalseHistory (v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block
          chainApp.block.fields) 0 (some (some o))) ∧
  (∀ (h8 : 4 + 4 < 2^17) (z0 zn : Key28File.State) (commitment prefixes wire : Bytes),
    let lane := v2Key28LaneIVC h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
    let S := v2Key28LaneScheme h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
    let R := v2Key28LaneRelations h8 ScheduledFile.pinnedSeed chainApp.block chainApp.block.fields
    let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chainApp.block
      chainApp.block.fields (26, 27)
    let G := Key28.setup lane cfg wire rfl
    let T := Key28.types lane
    let D := Key28.Result lane 1
    let accept := Key28.accepted lane 0 cfg wire
    let extract := Key28.extractOf lane 0 G
    ∀ {Admitted : Protocols.IVC.NifsAdversary T → Prop}
      {StageAdmitted : Protocols.IVC.Stage T D → Prop}
      {Efficient : (a : Protocols.IVC.NifsAdversary T) → Protocols.IVC.NifsExtractor a → Prop}
      {ε : ℝ},
      Protocols.IVC.Assumption1 S R Admitted Efficient ε →
      Protocols.IVC.Closed S R Admitted StageAdmitted Efficient →
      ∀ (queries : ℕ) (opening : ℝ) {Real : Type} (wins : Real → ℝ),
      Key28.AdmittedOpeningKnowledge G.game wins (Key28.FalseHistory lane 0)
        (fun sim => StageAdmitted ((Key28.adversary lane 0 G sim queries).stageSplit S R extract))
        queries opening →
      ∀ real : Real, ∃ sim : Compression.Game.Strategy D,
        ∃ ch : Protocols.IVC.Chain S R ((Key28.adversary lane 0 G sim queries).stageSplit S R extract) 63,
          ch.Efficient Efficient ∧
          ((ch.last.failuresOf S R (S.AcceptsSplit accept)).card : ℝ) ≤
            (63 * ε + queries * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape ∧
          wins real ≤ 63 * ε + queries * (1 / 2 ^ 120) + opening +
            ((Finset.univ.filter fun d : ch.last.Tape =>
              (∃ a b, ch.last.pending d = Protocols.IVC.Pending.done (Protocols.IVC.Extraction.collision a b)) ∨
                ∃ b, ch.last.pending d = Protocols.IVC.Pending.done (Protocols.IVC.Extraction.broken b)).card : ℝ) /
              Fintype.card ch.last.Tape)

set_option maxRecDepth 20000 in
theorem key28PublicEntrypointEndToEnd : Key28PublicEntrypointEndToEnd := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact defaultV1_refuses_twoStepChainExec
  · intro entry z0 zn key vkBytes ranks pp verifyOpening b ret v body
    exact retired_kind_refused_twoStepChainExec entry z0 zn key vkBytes ranks pp verifyOpening
      ret v body
  · intro h8 z0 zn key size ranks rf S four span layout rows bound zeros verifyOpening wire
    exact optInKey28_exec_iff_checked h8 key size ranks rf S four span layout rows bound zeros
      verifyOpening wire
  · intro h8 z0 zn commitment prefixes verifyOpening wire rf lane cfg runs ok
    exact optInKey28_exec_gate_and_boundaries h8 commitment prefixes verifyOpening wire rf ok
  · intro h8 z0 zn commitment prefixes wire rf verifyOpening ok W V opening outside
    exact optInKey28_exec_stock_clear h8 commitment prefixes wire rf verifyOpening ok W V opening
      outside
  · intro h8 z0 zn commitment prefixes wire rf verifyOpening ok o hruns wrong
    exact optInKey28_exec_falseHistory h8 commitment prefixes wire rf verifyOpening ok o hruns wrong
  · intro h8 z0 zn commitment prefixes wire
    exact optInKey28_stock_knowledgeSound h8 z0 zn commitment prefixes wire

end EndToEnd

end ProtogaLattice.Tests.ExecCompressedLifecycleGate

#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.defaultV1_refuses_twoStepChainExec
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.retired_kind_refused_twoStepChainExec
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_gate_admits_twoStep
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_exec_iff_checked
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.twoStep_validRun_iff_chainF
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_exec_implies_verifyStockRegisteredBits
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_exec_gate_and_boundaries
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_exec_stock_clear
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_exec_falseHistory
#audit_axioms ProtogaLattice.Exec.IVC.Key28EndToEnd.optInKey28_stock_knowledgeSound
#audit_axioms ProtogaLattice.Tests.ExecCompressedLifecycleGate.key28PublicEntrypointEndToEnd

#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.v1_profile
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.key28_profile
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.v1_blocks
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.key28_blocks
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_def
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_pass
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_steps
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_width
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_eq_none_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatement_eq_some_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.firstReject_cons
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.firstReject_cons_some
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.firstReject_cons_none
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.firstReject_eq_none_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.firstReject_eq_some_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatementsGate_eq_none_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkStatementsGate_eq_some_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitBody_error
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitBody_ok
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitBody_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitBody_eq_error_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_def
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_agree
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_disagree
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_of_mode
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.selectMode_encodeEnvelope
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.encodeEnvelope_kind_byte
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.mode_kind_byte_ne_retired
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_eq_error_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.dispatch_retired
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_def
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_keyMode
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_keySize
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_runBlocks
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_runProfile
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_pass
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_eq_none_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.checkProfileGate_eq_some_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.combine_eq_ok_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.combine_eq_error_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.gate_decision_iff
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitted_key
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitted_runs
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitted_wire
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.admitted_checkKappa
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.defaultV1_refuses_key28
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.defaultV1_refuses_key28_record
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.optInKey28_only_recursive_key28
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.retired_kind16_always_rejected
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.key28_record_registered
#audit_axioms ProtogaLattice.Exec.CompressedLifecycleGate.gate_admits_registered
#audit_axioms ProtogaLattice.Tests.ExecCompressedLifecycleGate.compressedLifecycleProfileGates
