import ProtogaLattice.Proofs.Circuits.Assembly.ReferenceApps
import ProtogaLattice.Proofs.Compression.Files.Key28Stock
import ProtogaLattice.Proofs.Folding.Lane.Key28Passing
import ProtogaLattice.Proofs.IVC.CompressedLifecycleGate
import ProtogaLattice.Proofs.IVC.LifecycleBoundary
import ProtogaLattice.Proofs.IVC.Scheme.V2Key28
import ProtogaLattice.Proofs.IVC.WireEnvelopeCodecs

/-!
# End-to-end key28 compressed public entrypoint composition

Composes the public Rust verifier entrypoint `verify_lane_ivc_compressed_key28`
(`EntryPoint.optInKey28`) and the default v1 entrypoint `verify_lane_ivc_compressed`
(`EntryPoint.defaultV1`) across all verified components on the pinned two-step `chainApp` stock
setup:

* `F3` (`CompressedLifecycleGate.lifecycleGate`), `C7` (`WireEnvelopeCodecs`), and `G14`
  (`CompressionKey.encodeVK2`, `checkKappa`);
* `G12` (`Key28File.replayRead`, `Key28File.checked`, `Key28File.verifyStockRegisteredBits`) and
  `G15` / `G2` (`Key28Checks.passingExec`, `Key28Checks.checked_iff`, `passingExec_clear`);
* `F1` (`Exec.IVC.stateHash_key28_eq`, `RunProof.Pre` on the returned runs) and `D2`
  (`AppCircuit.transition_iff chainApp`, `twoStep_validRun_iff_chainF` equating a valid two-step
  IVC history to `zn = chainF (chainF z0)`);
* `I3` (`key28_clear` and `v2Key28Lane_knowledgeSound_compressed` with `V2Key28LaneFits` and
  `Key28.ReadyLayout` discharged, explicitly parameterized over the open cryptographic and Akita
  opening hypotheses `Assumption1`, `Closed`, and `AdmittedOpeningKnowledge`).

`verifyTwoStepChainExec` is executable and is invoked directly by `scripts/kind15_key28_vector.lean`
on the committed 116,532-byte Rust proof `vectors/compression_v2_binding/kind15_key28_real.bin`.
-/

namespace ProtogaLattice.Exec.IVC.Key28EndToEnd

open ProtogaLattice.Compression
open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit ProtogaLattice.Exec.IVC
open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.CompressedLifecycleGate
open ProtogaLattice.Exec.WireEnvelope
open CompressedArgument CompressionKey Key28File Key28Transcript Key28Checks
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey Circuit.Key28.ops
  ScheduledFile.pinnedSeed
set_option maxRecDepth 20000
set_option maxHeartbeats 1000000

local notation "pinned" => ScheduledFile.pinnedSeed
local notation "chain" => chainApp.block
local notation "fields28" => chainApp.block.fields

/-- Lift a rank-16 compressed statement into the `CompressedLifecycleGate.Run` descriptor read by
`verify_lane_ivc_compressed{,_key28}` before decoding the proof body. `directLayout` is `false`
because key28 has `ncB = 4 ≠ 2`. -/
def key28RunOfStatement (s : Key28File.Statement) : Run where
  profile := RunProfile.ofParams Params.v2Key28
  blocks := Params.v2Key28.m
  version := 1
  stateWidth := 4
  directLayout := false
  steps := s.steps
  z0 := (List.ofFn s.z0).map Fin.val
  zn := (List.ofFn s.zn).map Fin.val

/-- Run the lifecycle gate (`F3`) on a batch of key28 statements and a registered `Key28File.Key`. -/
def publicEntrypointGate {k : ℕ} (entry : EntryPoint) (key : Key28File.Key)
    (st : Fin k → Key28File.Statement) (wire : Bytes) : Except Reject Admission :=
  lifecycleGate entry key.record (List.ofFn fun i => key28RunOfStatement (st i)) wire

/-- Executable composite verifier for the pinned two-step `chainApp` key28 public entrypoint:
first runs `lifecycleGate` (`F3`), then `Key28File.replayRead`, `Key28Checks.passingExec`, and
the delegated `verifyOpening` callback. -/
def verifyTwoStepChainExec (entry : EntryPoint) (z0 zn : Key28File.State)
    (key : Key28File.Key) (vkBytes : Bytes) (ranks : Fin 1 → ℕ) (pp : Key28File.State)
    (verifyOpening : Key28File.VerifyOpening) (wire : Bytes) :
    Option (Key28File.ReplayedFile (twoStep z0 zn)) := do
  let _ ← (publicEntrypointGate entry key (twoStep z0 zn) wire).toOption
  let rf ← Key28File.replayRead (twoStep z0 zn) key vkBytes ranks (fun _ => pp) wire
  guard (passingExec rf pp &&
    verifyOpening key rf.row rf.draws.sessionBytes (openingRequests rf key.commitment)
      rf.file.opening.2.val)
  return rf

/-- The default v1 public entrypoint refuses every key28 key/wire. In this Lean wrapper
`lifecycleGate` rejects before `replayRead`; in Rust `verify_with` decodes the proof body and
assembles runs before rejecting at the profile gate. -/
theorem defaultV1_refuses_twoStepChainExec (z0 zn : Key28File.State) (key : Key28File.Key)
    (vkBytes : Bytes) (ranks : Fin 1 → ℕ) (pp : Key28File.State)
    (verifyOpening : Key28File.VerifyOpening) (wire : Bytes) :
    verifyTwoStepChainExec EntryPoint.defaultV1 z0 zn key vkBytes ranks pp verifyOpening wire =
      none := by
  unfold verifyTwoStepChainExec publicEntrypointGate
  cases h : lifecycleGate EntryPoint.defaultV1 key.record
      (List.ofFn fun i => key28RunOfStatement (twoStep z0 zn i)) wire with
  | error e => rfl
  | ok admission =>
    exact False.elim (defaultV1_refuses_key28_record key _ wire admission h)

/-- Any byte stream with a retired wire kind (including retired kind 16) is rejected by
`verifyTwoStepChainExec` under every entry point, key, and payload. -/
theorem retired_kind_refused_twoStepChainExec (entry : EntryPoint) (z0 zn : Key28File.State)
    (key : Key28File.Key) (vkBytes : Bytes) (ranks : Fin 1 → ℕ) (pp : Key28File.State)
    (verifyOpening : Key28File.VerifyOpening) {b : UInt8} (ret : b ∈ Kind.retired) (v : UInt8)
    (body : Bytes) :
    verifyTwoStepChainExec entry z0 zn key vkBytes ranks pp verifyOpening
      (80 :: 71 :: 76 :: b :: v :: body) = none := by
  unfold verifyTwoStepChainExec
  have hread : Key28File.read (twoStep z0 zn) key vkBytes ranks (fun _ => pp)
      (80 :: 71 :: 76 :: b :: v :: body) = none :=
    (active_codecs_reject_retired ret v body).2.2.1 _ _ _ _ _
  cases (publicEntrypointGate entry key (twoStep z0 zn)
      (80 :: 71 :: 76 :: b :: v :: body)).toOption with
  | none => rfl
  | some _ =>
    simp only [Option.bind_eq_bind, Option.bind_some, Key28File.replayRead, hread, Option.bind_none]

/-- On a `Key28File.encode` wire, `publicEntrypointGate EntryPoint.optInKey28` admits the two-step
batch with `ProofMode.general` and version `1`. -/
theorem optInKey28_gate_admits_twoStep (z0 zn : Key28File.State) (key : Key28File.Key)
    (f : Key28File.File (twoStep z0 zn)) :
    publicEntrypointGate EntryPoint.optInKey28 key (twoStep z0 zn) (Key28File.encode f) =
      Except.ok (Admission.mk ProofMode.general 1 ((Key28File.codec (twoStep z0 zn)).encode f)) := by
  unfold publicEntrypointGate
  refine ((gate_decision_iff EntryPoint.optInKey28 key.record
    (List.ofFn fun i => key28RunOfStatement (twoStep z0 zn i))
    (Key28File.encode f)).1 _).mpr ?_
  have hwire : Key28File.encode f =
      encodeEnvelope Kind.compressedFinalProof 1 ((Key28File.codec (twoStep z0 zn)).encode f) := by
    rw [Key28File.encode, key28_header, encodeEnvelope_append_nil]
  refine ⟨?_, ?_, rfl, ⟨rfl, rfl⟩, ?_, ?_⟩
  · intro run hmem
    simp only [List.mem_ofFn] at hmem
    obtain ⟨i, rfl⟩ := hmem
    refine ⟨⟨by simp [key28RunOfStatement], by simp [key28RunOfStatement]⟩,
      by change 1 ≤ 2; decide, by change 2 ≤ 64; decide⟩
  · refine ⟨?_, rfl, hwire, fun h => nomatch h⟩
    intro run hmem
    simp only [List.mem_ofFn] at hmem
    obtain ⟨i, rfl⟩ := hmem
    rfl
  · intro run hmem
    simp only [List.mem_ofFn] at hmem
    obtain ⟨i, rfl⟩ := hmem
    rfl
  · intro run hmem
    simp only [List.mem_ofFn] at hmem
    obtain ⟨i, rfl⟩ := hmem
    rfl

/-- Exact equivalence between the executable public entrypoint `verifyTwoStepChainExec` under
`EntryPoint.optInKey28` and the spine's `Key28File.checked` on `rf.row`. -/
theorem optInKey28_exec_iff_checked (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State}
    (key : Key28File.Key) (size : key.commitmentBytes = 471) (ranks : Fin 1 → ℕ)
    (rf : Key28File.ReplayedFile (twoStep z0 zn))
    (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 pinned chain fields28) 1))
    (four : S.lookups = 4)
    (span : (S.layout Key28Checks.steps).spanVars =
      Key28Schedule.tableSpan (List.ofFn Key28Checks.steps))
    (layout : S.layout Key28Checks.steps = Key28Schedule.placedLayout rf.row Key28Checks.steps)
    (rows : S.rowVars = 4)
    (bound : S.boundFn Key28Checks.steps 0 = 384)
    (zeros : (S.vf Key28Checks.steps).zeros =
      rf.row.2 - Key28Schedule.tableSpan (List.ofFn Key28Checks.steps) - 2)
    (verifyOpening : Key28File.VerifyOpening) (wire : Bytes) :
    let lane := v2Key28LaneIVC h8 pinned chain fields28
    verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn key key28Bytes ranks lane.ppElems
        verifyOpening wire = some rf ↔
      Key28File.checked (twoStep z0 zn) key key28Bytes ranks h8 pinned chain fields28 S
        four span verifyOpening wire = some rf := by
  intro lane
  rw [Key28Checks.checked_iff h8 rf S four span layout rows bound key zeros verifyOpening
    size ranks wire]
  unfold verifyTwoStepChainExec
  constructor
  · intro ok
    obtain ⟨_, _, hrest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨rf', hrep, hguard⟩ := Option.bind_eq_some_iff.mp hrest
    obtain ⟨_, hcond, hret⟩ := Option.bind_eq_some_iff.mp hguard
    simp only [guard, Option.ite_none_right_eq_some, pure, failure, Bool.and_eq_true] at hcond
    cases Option.some.inj hret
    exact ⟨hrep, hcond.1.1, hcond.1.2⟩
  · rintro ⟨hrep, hpass, hopen⟩
    have hread : Key28File.read (twoStep z0 zn) key key28Bytes ranks (fun _ => lane.ppElems) wire =
        some rf.file :=
      ((Key28File.replayRead_iff (twoStep z0 zn) key key28Bytes ranks (fun _ => lane.ppElems) wire rf).mp
        hrep).1
    have hwire : wire = Key28File.encode rf.file :=
      ((Key28File.canonical (twoStep z0 zn) key key28Bytes ranks (fun _ => lane.ppElems) wire rf.file).mp
        hread).1
    have hgate : (publicEntrypointGate EntryPoint.optInKey28 key (twoStep z0 zn) wire).toOption =
        some (Admission.mk ProofMode.general 1 ((Key28File.codec (twoStep z0 zn)).encode rf.file)) := by
      rw [hwire, optInKey28_gate_admits_twoStep]
      rfl
    dsimp only [lane]
    rw [Option.bind_eq_bind, hgate, Option.bind_some, Option.bind_eq_bind, hrep, Option.bind_some]
    simp only [Option.bind_eq_bind, hpass, hopen, Bool.and_self, guard, ↓reduceIte,
      pure, Option.bind_some]

/-- For the two-step `chainApp` key28 IVC, a valid two-step witness history from `z0` to `zn`
exists if and only if `zn = chainF (chainF z0)`. -/
theorem twoStep_validRun_iff_chainF (h8 : 4 + 4 < 2^17) (z0 zn : Key28File.State) :
    let lane := v2Key28LaneIVC h8 pinned chain fields28
    (∃ ws : List lane.types.Witness, ws.length = 2 ∧
      (v2Key28LaneScheme h8 pinned chain fields28).ValidRun z0 ws ∧
      ws.foldl lane.F z0 = zn) ↔ zn = chainF (chainF z0) := by
  intro lane
  constructor
  · rintro ⟨ws, hlen, hvalid, hend⟩
    match ws with
    | [w, v] =>
      have h1 := chainApp.block_sound z0 w hvalid.1
      have h2 := chainApp.block_sound (chainApp.block.step z0 w) v hvalid.2.1
      exact hend.symm.trans (h2.trans (congrArg chainF h1))
    | [] | [_] | _ :: _ :: _ :: _ => simp at hlen
  · intro h
    obtain ⟨w, hw, he⟩ := (AppCircuit.transition_iff chainApp z0 (chainF z0)).mpr rfl
    obtain ⟨v, hv, hf⟩ := (AppCircuit.transition_iff chainApp (chainApp.block.step z0 w) zn).mpr
      (h.trans (congrArg chainF he.symm))
    exact ⟨[w, v], rfl, ⟨hw, hv, trivial⟩, hf⟩

/-- Connection to the rank-16 comparator entrypoint `Key28File.verifyStockRegisteredBits`
(`FrozenV2Key28.PinnedMultiRunFileAcceptance`): on `seedBits wire` with stock row `(26, 27)`
and `key.mainRounds = 26`, acceptance of the executable public entrypoint implies
`verifyStockRegisteredBits` returns the exact decoded `runs`. -/
theorem optInKey28_exec_implies_verifyStockRegisteredBits (h8 : 4 + 4 < 2^17)
    {z0 zn : Key28File.State} (commitment prefixes : Bytes)
    (verifyOpening : Key28File.VerifyOpening) (wire : Bytes)
    (rf : Key28File.ReplayedFile (twoStep z0 zn))
    (ok : verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn
      ⟨commitment, prefixes, 471, 26⟩ key28Bytes (fun _ => 16)
      (v2Key28LaneIVC h8 pinned chain fields28).ppElems verifyOpening wire = some rf) :
    Key28File.verifyStockRegisteredBits (twoStep z0 zn) commitment prefixes h8 chain fields28
      verifyOpening (AdaptiveFoldGame.seedBits wire) =
      some (rf.runs (twoStep z0 zn) h8 pinned chain fields28) := by
  have hpick : Key28Schedule.pick (List.ofFn Key28Checks.steps) = some (26, 27) := by decide
  have hrow : rf.row = (26, 27) := by
    unfold verifyTwoStepChainExec at ok
    obtain ⟨_, _, hrest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨rf', hrep, hguard⟩ := Option.bind_eq_some_iff.mp hrest
    obtain ⟨_, _, hret⟩ := Option.bind_eq_some_iff.mp hguard
    cases Option.some.inj hret
    have hp := ((Key28File.replayRead_iff (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩
      key28Bytes (fun _ => 16) _ wire rf).mp hrep).2.1
    exact Option.some.inj (hp.symm.trans hpick)
  let raw := AdaptiveFoldGame.seedBits wire
  let S := stockSetup (twoStep z0 zn) commitment prefixes h8 chain fields28 (26, 27) raw
  have hlayout : S.layout Key28Checks.steps = Key28Schedule.placedLayout rf.row Key28Checks.steps := by
    rw [hrow]
    rfl
  have hzeros : (S.vf Key28Checks.steps).zeros =
      rf.row.2 - Key28Schedule.tableSpan (List.ofFn Key28Checks.steps) - 2 := by
    rw [hrow]
    rfl
  have hchk : Key28File.checked (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩ key28Bytes
      (fun _ => 16) h8 pinned chain fields28 S rfl rfl verifyOpening wire = some rf :=
    (optInKey28_exec_iff_checked h8 ⟨commitment, prefixes, 471, 26⟩ rfl (fun _ => 16) rf S
      rfl rfl hlayout rfl rfl hzeros verifyOpening wire).mp ok
  unfold Key28File.verifyStockRegisteredBits Key28File.verifyRegisteredBits
  have hpick' : Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ twoStep z0 zn)) =
      some (26, 27) := hpick
  simp only [Option.bind_eq_bind, hpick', Option.bind_some, AdaptiveFoldGame.readOctets_seedBits]
  rw [hchk]
  rfl

/-- Acceptance of `verifyTwoStepChainExec EntryPoint.optInKey28` on the stock row `(26, 27)`
establishes the `C7` wire-envelope framing, `G14` VK2 + `checkKappa` binding, `F1` state-hash
identity and `RunProof.Pre` on the actual returned runs, `Key28.Gate` and `Key28.Bound` for
`wire`, and `D2`'s `twoStep_validRun_iff_chainF` history equivalence. -/
theorem optInKey28_exec_gate_and_boundaries (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State}
    (commitment prefixes : Bytes) (verifyOpening : Key28File.VerifyOpening) (wire : Bytes)
    (rf : Key28File.ReplayedFile (twoStep z0 zn))
    (ok : verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn
      ⟨commitment, prefixes, 471, 26⟩ key28Bytes (fun _ => 16)
      (v2Key28LaneIVC h8 pinned chain fields28).ppElems verifyOpening wire = some rf) :
    let lane := v2Key28LaneIVC h8 pinned chain fields28
    let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chain fields28 (26, 27)
    let runs := rf.runs (twoStep z0 zn) h8 pinned chain fields28
    decodeEnvelope wire =
      some (Kind.compressedFinalProof, 1, (Key28File.codec (twoStep z0 zn)).encode rf.file) ∧
    openEnvelope Kind.compressedFinalProof 1 wire =
      Except.ok ((Key28File.codec (twoStep z0 zn)).encode rf.file) ∧
    key28Bytes = encodeVK2 (Key28File.Key.record ⟨commitment, prefixes, 471, 26⟩) ∧
    checkKappa 16 (List.ofFn (fun _ : Fin 1 => 16)) = true ∧
    (∀ i, (runs i).Pre) ∧
    Key28.Gate lane cfg wire runs ∧
    Key28.Bound lane cfg wire ∧
    Key28File.verifyStockRegisteredBits (twoStep z0 zn) commitment prefixes h8 chain fields28
      verifyOpening (AdaptiveFoldGame.seedBits wire) = some runs ∧
    (∀ n a b U, lane.stateHash ⟨lane.ppElems, n, a, b, U⟩ =
      key28StateHash lane.ppElems n a b U) ∧
    ((∃ ws : List lane.types.Witness, ws.length = 2 ∧
      (v2Key28LaneScheme h8 pinned chain fields28).ValidRun z0 ws ∧
      ws.foldl lane.F z0 = zn) ↔ zn = chainF (chainF z0)) := by
  intro lane cfg runs
  have hvsb := optInKey28_exec_implies_verifyStockRegisteredBits h8 commitment prefixes
    verifyOpening wire rf ok
  obtain ⟨rf', hp, _, hgate, _⟩ := verifyStockRegisteredBits_witnesses (twoStep z0 zn) commitment
    prefixes h8 chain fields28 verifyOpening (AdaptiveFoldGame.seedBits wire) hvsb
  have hpick : Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ twoStep z0 zn)) =
      some (26, 27) := (by decide : Key28Schedule.pick (List.ofFn Key28Checks.steps) = some (26, 27))
  have hrow' : rf'.row = (26, 27) := Option.some.inj (hp.symm.trans hpick)
  rw [hrow', stockSetup, Key28.registeredSetup, AdaptiveFoldGame.readOctets_seedBits] at hgate
  have hgate' : Key28.Gate lane cfg wire runs := hgate
  have hbound : Key28.Bound lane cfg wire := Key28.gate_bound lane cfg wire hgate'
  unfold verifyTwoStepChainExec at ok
  obtain ⟨_, _, hrest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨rf'', hrep, hguard⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨_, _, hret⟩ := Option.bind_eq_some_iff.mp hguard
  cases Option.some.inj hret
  have hread : Key28File.read (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩ key28Bytes
      (fun _ => 16) (fun _ => lane.ppElems) wire = some rf.file :=
    ((Key28File.replayRead_iff (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩ key28Bytes
      (fun _ => 16) (fun _ => lane.ppElems) wire rf).mp hrep).1
  obtain ⟨hwire, hwf⟩ := (Key28File.canonical (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩
    key28Bytes (fun _ => 16) (fun _ => lane.ppElems) wire rf.file).mp hread
  refine ⟨?_, ?_, hwf.2.2.2.2.1, hwf.2.2.2.2.2.1, ?_, hgate', hbound, hvsb, ?_, ?_⟩
  · rw [hwire]
    exact decodeEnvelope_key28_encode rf.file
  · rw [hwire]
    exact openEnvelope_key28_encode rf.file
  · exact File.pre (twoStep z0 zn) h8 pinned chain fields28 rf.file
      (fun _ => by change 1 ≤ 2 ∧ 2 ≤ 64; decide)
  · intro n a b U
    exact stateHash_key28_eq h8 pinned chain fields28 lane.ppElems n a b U
  · exact twoStep_validRun_iff_chainF h8 z0 zn

/-- End-to-end acceptance bridge for the exact submitted `wire` (`raw := seedBits wire`):
acceptance of `verifyTwoStepChainExec EntryPoint.optInKey28` on the stock row `(26, 27)` together
with valid opened tables and `Outside` yields `Key28.Gate`, `Key28.Bound`, `S.Clear`, and
`v2Key28LaneScheme.AcceptsSplit` on the matching stock setup. -/
theorem optInKey28_exec_stock_clear (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State}
    (commitment prefixes : Bytes) (wire : Bytes) (rf : Key28File.ReplayedFile (twoStep z0 zn))
    (verifyOpening : Key28File.VerifyOpening)
    (ok : verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn
      ⟨commitment, prefixes, 471, 26⟩ key28Bytes (fun _ => 16)
      (v2Key28LaneIVC h8 pinned chain fields28).ppElems verifyOpening wire = some rf)
    (W V : Table)
    (opening : ∀ i, let request := openingRequests rf commitment i
      let S := stockSetup (twoStep z0 zn) commitment prefixes h8 chain fields28 rf.row
        (AdaptiveFoldGame.seedBits wire)
      request.value = Compression.Lib.mle request.point
        (openingTable (P := S.argParams Key28Checks.steps) W V i))
    (outside : Outside h8 pinned chain fields28
      (stockSetup (twoStep z0 zn) commitment prefixes h8 chain fields28 rf.row
        (AdaptiveFoldGame.seedBits wire))
      rf.file
      (ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28
        (stockSetup (twoStep z0 zn) commitment prefixes h8 chain fields28 rf.row
          (AdaptiveFoldGame.seedBits wire))
        rfl rfl rf) rfl W V) :
    let lane := v2Key28LaneIVC h8 pinned chain fields28
    let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chain fields28 (26, 27)
    let S := stockSetup (twoStep z0 zn) commitment prefixes h8 chain fields28 rf.row
      (AdaptiveFoldGame.seedBits wire)
    let path := ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28 S rfl rfl rf
    let o : Exec.IVC.Lane.Outcome (Key28.lanes lane 1) :=
      ⟨rf.file.runs h8 pinned chain fields28,
        Key28File.Replay.freshOutput h8 pinned chain fields28 S rf.file path,
        Key28File.Replay.statement h8 pinned chain fields28 S rf.file path, W⟩
    Key28.Gate lane cfg wire o.1 ∧ Key28.Bound lane cfg wire ∧ S.Clear o ∧
      (v2Key28LaneScheme h8 pinned chain fields28).AcceptsSplit
        (fun k U u p =>
          (v2Key28LaneRelations h8 pinned chain fields28).running (k - 1) U
            ((Key28.extractOf lane 0 S) k U u p).1 ∧
          (v2Key28LaneRelations h8 pinned chain fields28).fresh u
            ((Key28.extractOf lane 0 S) k U u p).2)
        (Key28.claimOf lane 0 (some (some o))) := by
  intro lane cfg S path o
  have hgb := optInKey28_exec_gate_and_boundaries h8 commitment prefixes verifyOpening wire rf ok
  unfold verifyTwoStepChainExec at ok
  obtain ⟨_, _, hrest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨rf', hrep, hguard⟩ := Option.bind_eq_some_iff.mp hrest
  obtain ⟨_, hcond, hret⟩ := Option.bind_eq_some_iff.mp hguard
  simp only [guard, Option.ite_none_right_eq_some, pure, failure, Bool.and_eq_true] at hcond
  cases Option.some.inj hret
  obtain ⟨_, hpick, _, hreplayed⟩ :=
    (Key28File.replayRead_iff (twoStep z0 zn) ⟨commitment, prefixes, 471, 26⟩ key28Bytes
      (fun _ => 16) _ wire rf).mp hrep
  have ready := Key28.readyLayout_stock lane
    ((AdaptiveFoldGame.readOctets (AdaptiveFoldGame.seedBits wire)).getD []) rfl rfl
    (by decide : 1 ≤ 1) (by decide : 1 ≤ 64) (twoStep z0 zn) rf.row commitment prefixes
    471 key28Bytes (fun _ => 16) (fun _ => lane.ppElems)
    (fun _ => (by decide : 0 < 2 ∧ 2 ≤ 64)) (Key28.pick_stockFits hpick)
  have hclear : S.Clear o :=
    Key28Checks.passingExec_clear h8 rf S rfl rfl rfl rfl rfl ⟨commitment, prefixes, 471, 26⟩
      hreplayed rfl rfl ready.fits.wf W V hcond.1.1 opening outside
  exact ⟨hgb.2.2.2.2.2.1, hgb.2.2.2.2.2.2.1, hclear,
    key28_clear h8 pinned chain fields28 0
      ((stockConfig (twoStep z0 zn) commitment prefixes h8 chain fields28 rf.row).pinned lane)
      ((AdaptiveFoldGame.readOctets (AdaptiveFoldGame.seedBits wire)).getD []) hclear⟩

/-- Any accepted `verifyTwoStepChainExec` outcome whose endpoints violate `zn = chainF (chainF z0)`
satisfies the key28 wire gate and triggers the ideal `Key28.FalseHistory` event bounded by
`optInKey28_stock_knowledgeSound`. -/
theorem optInKey28_exec_falseHistory (h8 : 4 + 4 < 2^17) {z0 zn : Key28File.State}
    (commitment prefixes wire : Bytes) (rf : Key28File.ReplayedFile (twoStep z0 zn))
    (verifyOpening : Key28File.VerifyOpening)
    (ok : verifyTwoStepChainExec EntryPoint.optInKey28 z0 zn
      ⟨commitment, prefixes, 471, 26⟩ key28Bytes (fun _ => 16)
      (v2Key28LaneIVC h8 pinned chain fields28).ppElems verifyOpening wire = some rf)
    (o : Exec.IVC.Lane.Outcome (Key28.lanes (v2Key28LaneIVC h8 pinned chain fields28) 1))
    (hruns : o.1 = rf.runs (twoStep z0 zn) h8 pinned chain fields28)
    (wrong : zn ≠ chainF (chainF z0)) :
    Key28.Gate (v2Key28LaneIVC h8 pinned chain fields28)
      (stockConfig (twoStep z0 zn) commitment prefixes h8 chain fields28 (26, 27)) wire o.1 ∧
    Key28.FalseHistory (v2Key28LaneIVC h8 pinned chain fields28) 0 (some (some o)) := by
  have hgb := optInKey28_exec_gate_and_boundaries h8 commitment prefixes verifyOpening wire rf ok
  refine ⟨by rw [hruns]; exact hgb.2.2.2.2.2.1, ⟨o, rfl, fun hvalid => wrong ?_⟩⟩
  rw [hruns] at hvalid
  exact (twoStep_validRun_iff_chainF h8 z0 zn).mp hvalid

open Classical in
/-- Conditional compressed knowledge soundness at the registered key28 two-step stock setup,
with `V2Key28LaneFits` (`v2Key28_chainApp_fits`) and `Key28.ReadyLayout` (`readyLayout_stock`)
discharged. Explicitly parameterized over the open cryptographic and Akita opening hypotheses
`Assumption1`, `Closed`, and `AdmittedOpeningKnowledge`. -/
theorem optInKey28_stock_knowledgeSound (h8 : 4 + 4 < 2^17) (z0 zn : Key28File.State)
    (commitment prefixes wire : Bytes) :
    let lane := v2Key28LaneIVC h8 pinned chain fields28
    let S := v2Key28LaneScheme h8 pinned chain fields28
    let R := v2Key28LaneRelations h8 pinned chain fields28
    let cfg := stockConfig (twoStep z0 zn) commitment prefixes h8 chain fields28 (26, 27)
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
              Fintype.card ch.last.Tape := by
  intro lane S R cfg G T D accept extract Admitted StageAdmitted Efficient ε
  have hfits : V2Key28LaneFits h8 chain fields28 := v2Key28_chainApp_fits h8 le_rfl
  have hpick : Key28Schedule.pick (List.ofFn Key28Checks.steps) = some (26, 27) := by decide
  have hready : Key28.ReadyLayout lane cfg wire rfl :=
    Key28.readyLayout_stock lane wire rfl rfl (by decide) (by decide) (twoStep z0 zn) (26, 27)
      commitment prefixes 471 key28Bytes (fun _ => 16) (fun _ => lane.ppElems)
      (fun _ => by change 0 < 2 ∧ 2 ≤ 64; decide) (Key28.pick_stockFits hpick)
  exact v2Key28Lane_knowledgeSound_compressed h8 pinned chain fields28 hfits 0 cfg wire hready

end ProtogaLattice.Exec.IVC.Key28EndToEnd
