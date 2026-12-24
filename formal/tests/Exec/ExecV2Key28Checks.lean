import ProtogaLattice.Proofs.Folding.Lane.Key28Passing
import ProtogaLattice.Proofs.IVC.Scheme.Key28Compression
import tests.Meta.AxiomAudit

/-!
# Execution witnesses and non-vacuity checks for key28 replay

Exercises positive and rejected mutations of `Key28Checks` and pins non-vacuity and axiom audits for `Key28Checks`, `Key28Matrix`, and `Key28Passing`.
-/

namespace ProtogaLattice.Tests.ExecV2Key28Checks

open Exec Exec.Circuit Exec.IVC Exec.IVC.Lane Compression
open CompressedArgument Key28File Key28Transcript Key28Checks
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey Circuit.Key28.ops ScheduledFile.pinnedSeed
local notation "Q" => Params.v1Modulus
local notation "pinned" => ScheduledFile.pinnedSeed
local notation "chain" => chainApp.block
local notation "fields28" => chainApp.block.fields

set_option autoImplicit false
set_option relaxedAutoImplicit false
set_option warningAsError true

#guard
  let r : Fin 2 → E := ![2, 3]
  let t := eqTable r
  t == #[2, -4, -3, 6] && eqVal t 1 == -4 &&
    (List.range 4).all fun i => eqVal t i == Lib.eqAt (List.ofFn r) i

#guard
  let r : Fin 24 → E := fun i => if i = 0 then 2 else if i = 13 then 3 else 0
  let w := rowWeights r
  w.1.size == 4096 && w.2.size == 4096 && eqVal w.1 1 == 2 && eqVal w.2 2 == 3 &&
    weightAt w 8193 == 6 && weightAt w 8192 == -3 &&
    [0, 1, 4096, 8192, 8193, 2^24 - 1].all fun y => weightAt w y == Lib.eqAt (List.ofFn r) y

private def keyLane (x : E) : Named := fun m h => if m = 0 ∧ h = 0 then x else 0

#guard
  let acc : Running := { laneInitAcc with e := 1 }
  claimCheck acc 0 (keyLane 1) && !claimCheck acc 0 (keyLane 2) &&
    !claimCheck { acc with e := 0 } 0 (keyLane 1)

#guard
  let cs := (publicAndConstantCCS []).val
  let d : FreshDraws24 := ⟨0, 2, 0⟩
  let offset : Fin 4 → E := ![2, 3, 1, 0]
  freshCheck cs d 5050 offset (keyLane 4) && !freshCheck cs d 5051 offset (keyLane 4) &&
    !freshCheck cs d 5050 offset (keyLane 3)

private def counts := (Key28Schedule.placedLayout (26, 27) steps).counts running

#guard
  let rho : List E := List.replicate 25 0 ++ [1]
  let term := histogramTerm counts 384 rho 2 (fun _ => 1)
  (term (fun _ => 385)).toOption == some (-8 / 769) &&
    match term ![385, 385, 385, 384] with
    | .error .lookup => true
    | _ => false

#guard
  claimAt steps running == (0, true) && claimAt steps fresh == (0, false) &&
    !(claimAt steps fresh == (0, true) && claimAt steps running == (0, false)) &&
    counts.vars == 10 &&
    (Key28Schedule.histogramSlice counts.offset 3).vars != 10

private def blob : Blob := ⟨471, ⟨List.replicate 471 0, List.length_replicate⟩⟩

private def sample : File (twoStep 0 0) where
  parts _ := ⟨(laneInitAcc : Running), 0, 0⟩
  fresh := 0
  named := 0
  witness := blob
  inverse := blob
  main := ⟨26, 0⟩
  witnessValue := 0
  inverseValues := 0
  keyPart := 0
  keyRounds := ⟨24, 0⟩
  keyValue := 0
  opening := blob

private def synthetic (tau : Fin 4 → Fin Q) (rounds : Fin Q := 26) : ReplayedFile (twoStep 0 0) :=
  ⟨{ sample with main := ⟨rounds, 0⟩ }, (26, 27), {
    fresh := fun _ => ⟨0, 0, 0⟩
    tau := tau
    omega := 1
    delta := 0
    mu := 1
    psi := 0
    xi := 0
    lambda := 0
    beta := 0
    rho := 0
    column := 0
    zeta := 0
    session := 0 }⟩

#guard
  let rf := synthetic (fun _ => 385)
  let checks := namedChecks [] (twoStep 0 0 0) 0 (rf.file.parts 0) (rf.draws.fresh 0) 0
    (uses rf running) (uses rf fresh)
  checks.running 0 && !checks.running (keyLane 1) &&
    checks.fresh 0 && !checks.fresh (keyLane 4) && checks.rowWeight 0 == 1

#guard
  let rf := synthetic ![385, 385, 385, 384]
  freshRounds rf == some 0 && mainRounds rf (claimedSum rf.file rf.draws) == some 0 &&
    keyRounds rf == some 0 && rowScale rf == 16 && !passingExec rf 0 &&
    match closedPart rf with
    | .error .lookup => true
    | _ => false

#guard
  match checkClaimsAndComputeMatrix (synthetic (fun _ => 385) 23) 0 0 with
  | .error .blockPoint => true
  | _ => false

#guard
  let rf := synthetic (fun _ => 385)
  (closedPart rf).toOption == some 1 && freshRounds rf == some 0 &&
    mainRounds rf (claimedSum rf.file rf.draws) == some 0 && keyRounds rf == some 0 &&
    rowScale rf == 16 && keyRounds rf == some (keyExpected rf (rowScale rf) (keyWeight rf))

private def stockKey : Key :=
  let record := (CompressionKey.decodeVK2 key28Bytes).getD ⟨0, 0, .recursive, [], []⟩
  ⟨record.commitment, record.setupPrefixes, 471, 26⟩

#guard CompressionKey.encodeVK2 stockKey.record == key28Bytes

private theorem stockWellFormed (h8 : 4 + 4 < 2^17) {z0 zn : State} (key : Key)
    (raw : List Bool) (row : ℕ × ℕ) (pick : Key28Schedule.pick (List.ofFn steps) = some row) :
    let S := stockSetup (twoStep z0 zn) key.commitment key.setupPrefixes h8 chain fields28 row raw
    Verifier.WellFormed (S.argParams steps) := by
  let lane := v2Key28LaneIVC h8 pinned chain fields28
  have ready := IVC.Key28.readyLayout_stock lane ((AdaptiveFoldGame.readOctets raw).getD []) rfl rfl
    (by decide : 1 ≤ 1) (by decide : 1 ≤ 64) (twoStep z0 zn) row key.commitment
    key.setupPrefixes 471 key28Bytes (fun _ => 16) (fun _ => lane.ppElems)
    (fun _ => (by decide : 0 < 2 ∧ 2 ≤ 64)) (IVC.Key28.pick_stockFits pick)
  exact ready.fits.wf

theorem pinnedSetupNonVacuous (raw : List Bool) :
    ∃ (h8 : 4 + 4 < 2^17) (rf : ReplayedFile (twoStep 0 0)),
      let S := stockSetup (twoStep 0 0) stockKey.commitment stockKey.setupPrefixes h8 chain fields28
        rf.row raw
      let lane := v2Key28LaneIVC h8 pinned chain fields28
      Key28Schedule.pick (List.ofFn steps) = some rf.row ∧ Verifier.WellFormed (S.argParams steps) ∧
      stockKey.commitmentBytes = 471 ∧
      Key28Transcript.replay stockKey (rf.file.runWords (fun _ => lane.ppElems)) rf.row rf.file =
        some rf.draws := by
  let h8 : 4 + 4 < 2^17 := by decide
  let lane := v2Key28LaneIVC h8 pinned chain fields28
  have pick : Key28Schedule.pick (List.ofFn steps) = some (26, 27) := by decide
  have available := replay_available stockKey (sample.runWords (fun _ => lane.ppElems)) (26, 27)
    sample pick ⟨rfl, rfl⟩ ⟨List.length_replicate, List.length_replicate⟩
  obtain ⟨draws, replayed⟩ := Option.isSome_iff_exists.mp available
  exact ⟨h8, ⟨sample, (26, 27), draws⟩, pick,
    stockWellFormed (z0 := 0) (zn := 0) h8 stockKey raw _ pick, rfl, replayed⟩

open Exec.Compress Exec.Compress.Lane in
/-- For four matrices and 64 lanes, the executable running and fresh checks agree with
`ClaimCheck` and `FreshCheck` when the commitment, point and named lanes match. -/
def CompressionNamedChecks : Prop :=
  ∀ {κ n z : ℕ} (cs : FqCCS Q (2^(6+n)) (2^z) 4)
    (acc : LaneAccC (RqC Q 64) E κ 6 n 4 3 1 64) (named : Named)
    (v : Verifier.ClaimValues Base E),
    (∀ j (hj : j < κ), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (acc.cm ⟨j,hj⟩)) h) →
    v.point = List.ofFn acc.r →
    (∀ h : Fin 64, v.evalK h = named 0 h) →
    (∀ (m : Fin 4) (h : Fin 64), v.evalA m h = named m.succ h) →
    let bits := Protocols.binBits (by decide : 4 + 2 ≤ 2^3)
    let constant := colWeightZero cs (Lib.eqAt (List.ofFn acc.r))
    (claimCheck acc constant named = true ↔
      ClaimCheck Fq2.basis (cs.toSpec.priv cs.pubSet) (toLaneAcc (binEquiv 6) bits acc)
        (laneScale (ℓ₀ := 6) bits acc) v) ∧
    (∀ (b : ℕ) (inputs : Fin (cs.w + cs.w) → Fin Q) (alpha : Fin (6+n) → E) (gamma value : E),
      let offset := fun m => constant m + pubValC (ℓn := 6+n) (ℓz := z) cs inputs acc.r m
      freshCheckFor b cs alpha gamma acc.r value offset named = true ↔
        FreshCheck (ℓ₀ := 6) (ℓ₁ := n) (ℓz := z) b cs.toSpec cs.pubSet (cs.pubVals inputs)
          (fun j => RqC.toRq (acc.cm j)) alpha gamma acc.r value v)

theorem compressionNamedChecks : CompressionNamedChecks := by
  intro κ n z cs acc named v commit r key matrix bits constant
  have column := fun m => colWeightZero_eq (n := n) (z := z) cs
    (Lib.eqAt (List.ofFn acc.r)) m acc.r (fun _ _ => rfl)
  refine ⟨claimCheck_iff acc constant named _ v commit r key matrix column, ?_⟩
  intro b inputs alpha gamma value offset
  exact freshCheckFor_iff b cs alpha gamma acc.r value offset named inputs acc.cm v commit r
    (key 0) (fun m => matrix m 0) fun m =>
      congrArg₂ (· + ·) (column m) (pubValC_eq cs inputs acc.r m)

/-- For the pinned two-step chain and a 471-byte commitment, `checked` requires successful
replay, `passingExec`, and opening verification. On the selected stock row, `passingExec` agrees
with `Passing` and yields `S.Clear` given correct opened values and `Outside`. -/
def V2Key28PassingExec : Prop :=
  ∀ (h8 : 4 + 4 < 2^17) {z0 zn : State} (rf : ReplayedFile (twoStep z0 zn)) (key : Key)
    (raw : List Bool),
    let pp28 := (v2Key28LaneIVC h8 pinned chain fields28).ppElems
    let S := stockSetup (twoStep z0 zn) key.commitment key.setupPrefixes h8 chain fields28 rf.row raw
    let path28 := ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28 S rfl rfl rf
    (∀ verifyOpening : VerifyOpening, key.commitmentBytes = 471 → ∀ bs,
      Key28File.checked (twoStep z0 zn) key key28Bytes (fun _ => 16) h8 pinned chain fields28 S
        rfl rfl verifyOpening bs = some rf ↔
      Key28File.replayRead (twoStep z0 zn) key key28Bytes (fun _ => 16) (fun _ => pp28) bs = some rf ∧
        passingExec rf pp28 = true ∧ verifyOpening key rf.row rf.draws.sessionBytes
          (openingRequests rf key.commitment) rf.file.opening.2.val = true) ∧
    (Key28Schedule.pick (List.ofFn steps) = some rf.row →
    Key28Transcript.replay key (rf.file.runWords (fun _ => pp28)) rf.row rf.file = some rf.draws →
    (passingExec rf pp28 = true ↔ Passing h8 pinned chain fields28 S rf.file path28 rfl) ∧
    (∀ verifyOpening : VerifyOpening, key.commitmentBytes = 471 →
      (Key28File.accepted (twoStep z0 zn) key key28Bytes h8 pinned chain fields28 S rfl rfl
        verifyOpening rf = true ↔
        passingExec rf pp28 = true ∧ verifyOpening key rf.row rf.draws.sessionBytes
          (openingRequests rf key.commitment) rf.file.opening.2.val = true)) ∧
    (∀ W V : Table, passingExec rf pp28 = true →
      (∀ i, let request := openingRequests rf key.commitment i
            request.value = Lib.mle request.point (openingTable (P := S.argParams steps) W V i)) →
      Outside h8 pinned chain fields28 S rf.file path28 rfl W V →
      S.Clear ⟨rf.file.runs h8 pinned chain fields28,
        Key28File.Replay.freshOutput h8 pinned chain fields28 S rf.file path28,
        Key28File.Replay.statement h8 pinned chain fields28 S rf.file path28, W⟩))

theorem v2Key28PassingExec : V2Key28PassingExec := by
  intro h8 z0 zn rf key raw pp28 S path28
  refine ⟨fun verifyOpening size =>
    checked_iff h8 rf S rfl rfl rfl rfl rfl key rfl verifyOpening size (fun _ => 16), ?_⟩
  intro pick replayed
  have wf := stockWellFormed (z0 := z0) (zn := zn) h8 key raw rf.row pick
  exact ⟨passingExec_iff h8 rf S rfl rfl rfl rfl rfl key replayed,
    accepted_iff h8 rf S rfl rfl rfl rfl rfl key replayed rfl,
    passingExec_clear h8 rf S rfl rfl rfl rfl rfl key replayed rfl rfl wf⟩

end ProtogaLattice.Tests.ExecV2Key28Checks

#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.any_ok private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.pinnedRows_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.block_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.by_claim private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.checked_matrix private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.checked_named private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.claimedSum_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.closedPart_iff private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.closed_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.closed_model private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.colWeightZero_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.compiled_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.constant_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.digitWeights_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.digitWeights_size
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.entries_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.eqTable_size
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.eqVal_eqTable
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.eval_ofFn private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.excludes_iff private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.fold_zero private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.freshRounds_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.fresh_full private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.fresh_iff private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.get_ofFn private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.histogramTerm_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.histogram_iff private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.histogram_loop private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.keyExpected_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.keyRounds_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.loop_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.lowCells private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.lowColumns private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.lowRows private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.mainExpected_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.mainRounds_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrixRows_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrixRows_sum private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrix_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrix_linked private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.namedChecks_claim_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.namedChecks_rowWeight_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.openingRequests_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.passingExec_iff_of_counts private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.passing_iff_exec_and_counts
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.place_fits private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.place_width private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.point_length private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.public_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.replay_counts private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.replay_points private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.rounds_any private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.running_iff private_in ProtogaLattice.Proofs.Folding.Lane.Key28Checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.scale_ne_zero private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.shaped private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.shared_point private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.shift_eval private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.sparse_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.sum_claims private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.sum_four private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.sum_two private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.table_map private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.table_slot private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.target_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.tau_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.uses_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.value_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Passing
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.weightAt_rowWeights
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.weight_sum private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.weighted_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.window_eq private_in ProtogaLattice.Proofs.Folding.Lane.Key28Matrix
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.evalKTerm_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.claimCheck_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.freshCheckFor_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.freshCheck_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.namedChecks_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.namedChecks_twoStep_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrixPart_eq_matrixPass
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.matrixPart_twoStep_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.passingExec_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.accepted_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.checked_iff
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28Checks.passingExec_clear
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Checks.stockWellFormed private_in tests.Exec.ExecV2Key28Checks
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Checks.pinnedSetupNonVacuous
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Checks.v2Key28PassingExec

#audit_axioms ProtogaLattice.Tests.ExecV2Key28Checks.compressionNamedChecks
