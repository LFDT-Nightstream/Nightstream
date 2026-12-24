import Check.Outcomes
import PGLApplication.CoreBridge

open test_fixture Check PGLApplication PGLApplication.Description
  ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.Memory.MemoryTrace

example : circuit.constraints.length = 65 := rfl
example : (circuit.constraints[63]?.map (fun r => r.row.a.terms)) = some [(2, 1)] := rfl
example : (circuit.constraints[64]?.map (fun r => r.row.a.terms)) = some [(1, 1)] := rfl
example : circuit.column? "bits" 3 = some 3 := rfl

private def witness : circuit.Assignment := fun i => if i.val = 2 then 9 else if i.val = 4 then 0 else 1

example : circuit.publicInputs witness = [1] := rfl
example : circuit.stateIn witness = [1] := rfl
example : circuit.stateOut witness = [9] := rfl
example : circuit.events witness = [.write 0 [1] 9 (some 1)] := rfl

example (env : Env ProtogaLattice.Params.v1Modulus) :
    let r := (rows1.head (by decide)).row
    r.Holds env ↔ r.a.eval env * r.b.eval env = r.c.eval env :=
  Row.product_holds _ _ _ _

example : circuit.Sat satisfyingWitness :=
  (circuit.checkSat_eq_true_iff _).mp satisfyingWitness_checkSat

example : ¬ circuit.Sat oneColumnNotOne := not_sat_of_checkSat_false oneColumnNotOne_checkSat
example : circuit.env oneColumnNotOne circuit.oneColumn = 2 := rfl
example : RowsHold (circuit.env oneColumnNotOne) (circuit.constraints.map TaggedRow.row) :=
  (circuit.firstFailingRow?_eq_none_iff _).mp oneColumnNotOne_firstFailingRow

example : ¬ circuit.Sat zeroTestInverseWrong :=
  not_sat_of_checkSat_false zeroTestInverseWrong_checkSat
example : ¬ (circuit.constraints[0]'(by decide)).row.Holds (circuit.env zeroTestInverseWrong) :=
  let ⟨_, fails, _⟩ :=
    (circuit.firstFailingRow?_eq_some_iff _ 0).mp zeroTestInverseWrong_firstFailingRow
  fails

example : ¬ circuit.Sat zeroTestFlagWrong := not_sat_of_checkSat_false zeroTestFlagWrong_checkSat
example : ¬ (circuit.constraints[1]'(by decide)).row.Holds (circuit.env zeroTestFlagWrong) :=
  let ⟨_, fails, _⟩ := (circuit.firstFailingRow?_eq_some_iff _ 1).mp zeroTestFlagWrong_firstFailingRow
  fails

example : ¬ circuit.Sat booleanViolated := not_sat_of_checkSat_false booleanViolated_checkSat
example : ¬ (circuit.constraints[2]'(by decide)).row.Holds (circuit.env booleanViolated) :=
  let ⟨_, fails, _⟩ := (circuit.firstFailingRow?_eq_some_iff _ 2).mp booleanViolated_firstFailingRow
  fails

example : ¬ circuit.Sat boundaryViolated := not_sat_of_checkSat_false boundaryViolated_checkSat
example : ¬ (circuit.constraints[64]'(by decide)).row.Holds (circuit.env boundaryViolated) :=
  let ⟨_, fails, _⟩ := (circuit.firstFailingRow?_eq_some_iff _ 64).mp boundaryViolated_firstFailingRow
  fails

private def finalMemory : MemoryState := update initialMemory 0 [1] 0

example : circuit.stateOut satisfyingWitness = circuit.stateIn idleStep := rfl
example : circuit.events satisfyingWitness = [.write 0 [1] 0 (some 1)] := rfl
example : circuit.events idleStep = [] := rfl
example : BoundedEvents (circuit.events satisfyingWitness) :=
  (checkBoundedEvents_eq_true_iff _).mp (by decide +kernel)

theorem Check.acceptedRun_valid :
    circuit.ValidRun [1] [1] initialMemory finalMemory acceptedRun :=
  validRun_iff_finalMemory?.mpr ⟨acceptedRun_checkValidRun, rfl⟩

example : Replay initialMemory [.write 0 [1] 0 (some 1)] finalMemory :=
  acceptedRun_valid.2.2.2.2
example : initialMemory 0 [1] = some 1 := rfl
example : finalMemory 0 [1] = some 0 := rfl

example (final : MemoryState) :
    ¬ circuit.ValidRun [1] [1] initialMemory final brokenContinuityRun :=
  not_validRun_of_checkValidRun_false brokenContinuityRun_checkValidRun
example (final : MemoryState) : ¬ circuit.ValidRun [1] [1] staleMemory final stalePriorRun :=
  not_validRun_of_checkValidRun_false stalePriorRun_checkValidRun
example (final : MemoryState) : ¬ circuit.ValidRun [1] [1] emptyMemory final uninitializedRun :=
  not_validRun_of_checkValidRun_false uninitializedRun_checkValidRun
example (final : MemoryState) : ¬ circuit.ValidRun [1] [0] initialMemory final finalCellProbeRun :=
  not_validRun_of_checkValidRun_false finalCellProbeRun_checkValidRun

/-- info: 'PGLApplication.Description.checkSat_eq_true_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms checkSat_eq_true_iff
/-- info: 'PGLApplication.Description.not_sat_of_checkSat_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms not_sat_of_checkSat_false
/-- info: 'PGLApplication.Description.firstFailingRow?_eq_some_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms firstFailingRow?_eq_some_iff
/-- info: 'PGLApplication.Description.replay?_eq_some_iff' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in #print axioms replay?_eq_some_iff
/-- info: 'PGLApplication.Description.validRun_iff_finalMemory?' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms validRun_iff_finalMemory?
/-- info: 'PGLApplication.Description.checkValidRun_eq_true_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms checkValidRun_eq_true_iff
/-- info: 'PGLApplication.Description.not_validRun_of_checkValidRun_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms not_validRun_of_checkValidRun_false
/-- info: 'Check.acceptedRun_valid' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms acceptedRun_valid

/-! ## Core CCS and Nebula bridge checks on `test_fixture.circuit` -/

theorem Check.circuit_canonicalStateLayout : circuit.HasCanonicalStateLayout := by
  refine ⟨rfl, by decide, fun i => ?_⟩
  fin_cases i
  exact ⟨rfl, rfl⟩

attribute [local semireducible] ProtogaLattice.Exec.Circuit.Row.DependsBelow in
theorem Check.circuit_rows_dependsBelow :
    ∀ r ∈ circuit.rows, r.DependsBelow circuit.columnCount := by
  have hTerms : ∀ f : ProtogaLattice.Exec.Circuit.Lin ProtogaLattice.Params.v1Modulus,
      (∀ t ∈ f.terms, t.1 < circuit.columnCount) → f.DependsBelow circuit.columnCount := by
    intro f hf env₁ env₂ hAgree
    simp only [ProtogaLattice.Exec.Circuit.Lin.eval]
    congr 1
    congr 1
    refine List.map_congr_left fun t ht => ?_
    rw [hAgree t.1 (hf t ht)]
  have hRowOk : ∀ r ∈ circuit.rows,
      (∀ t ∈ r.a.terms, t.1 < circuit.columnCount) ∧
      (∀ t ∈ r.b.terms, t.1 < circuit.columnCount) ∧
      (∀ t ∈ r.c.terms, t.1 < circuit.columnCount) ∧
      (∀ t ∈ r.s.terms, t.1 < circuit.columnCount) := by
    decide +kernel
  intro r hr
  obtain ⟨ha, hb, hc, hs⟩ := hRowOk r hr
  exact ⟨hTerms _ ha, hTerms _ hb, hTerms _ hc, hTerms _ hs⟩

theorem Check.satisfyingWitness_compileCCS_satC :
    (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).satC
      (circuit.padAssignment (2 ^ 3) satisfyingWitness) = true :=
  ((circuit.checkSat_iff_compileCCS_satC circuit.stateWidth rfl (by decide) (by decide)
    satisfyingWitness).mp satisfyingWitness_checkSat).2

theorem Check.satisfyingWitness_fieldCCS_sat :
    (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).toSpec.Sat
      (circuit.specAssignment 3 satisfyingWitness) :=
  ((circuit.sat_iff_fieldCCS_sat circuit.stateWidth rfl (by decide) (by decide)
    satisfyingWitness).mp ((circuit.checkSat_eq_true_iff _).mp satisfyingWitness_checkSat)).2

theorem Check.satisfyingWitness_restrict_roundtrip :
    circuit.Sat (circuit.restrictAssignment (by decide : circuit.columnCount ≤ 2 ^ 3)
      (circuit.padAssignment (2 ^ 3) satisfyingWitness)) :=
  circuit.sat_restrictAssignment_of_compileCCS circuit.stateWidth rfl (by decide) (by decide)
    (by decide) Check.circuit_rows_dependsBelow
    (circuit.padAssignment (2 ^ 3) satisfyingWitness) rfl Check.satisfyingWitness_compileCCS_satC

theorem Check.oneColumnNotOne_rowsHold_but_rejected_by_compileCCS_bridge :
    RowsHold (circuit.env oneColumnNotOne) circuit.rows ∧
      ProtogaLattice.Exec.Poseidon2.zAt (circuit.padAssignment (2 ^ 3) oneColumnNotOne) 0 = 2 ∧
      ¬ (ProtogaLattice.Exec.Poseidon2.zAt (circuit.padAssignment (2 ^ 3) oneColumnNotOne) 0 = 1 ∧
        (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).satC
          (circuit.padAssignment (2 ^ 3) oneColumnNotOne) = true) :=
  ⟨(circuit.firstFailingRow?_eq_none_iff _).mp oneColumnNotOne_firstFailingRow, rfl, fun h =>
    not_sat_of_checkSat_false oneColumnNotOne_checkSat
      ((circuit.sat_iff_compileCCS_satC circuit.stateWidth rfl (by decide) (by decide)
        oneColumnNotOne).mpr h)⟩

theorem Check.zeroTestInverseWrong_not_compileCCS_satC :
    (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).satC
      (circuit.padAssignment (2 ^ 3) zeroTestInverseWrong) = false := by
  cases h : (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).satC
      (circuit.padAssignment (2 ^ 3) zeroTestInverseWrong)
  · rfl
  · exfalso
    have h0 : ProtogaLattice.Exec.Poseidon2.zAt
        (circuit.padAssignment (2 ^ 3) zeroTestInverseWrong) 0 = 1 := rfl
    exact not_sat_of_checkSat_false zeroTestInverseWrong_checkSat
      ((circuit.sat_iff_compileCCS_satC circuit.stateWidth rfl (by decide) (by decide)
        zeroTestInverseWrong).mpr ⟨h0, h⟩)

theorem Check.boundaryViolated_not_fieldCCS_sat :
    ¬ (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).toSpec.Sat
        (circuit.specAssignment 3 boundaryViolated) := by
  intro hsat
  have h0 : ProtogaLattice.Exec.Poseidon2.zAt
      (circuit.padAssignment (2 ^ 3) boundaryViolated) 0 = 1 := rfl
  exact not_sat_of_checkSat_false boundaryViolated_checkSat
    ((circuit.sat_iff_fieldCCS_sat circuit.stateWidth rfl (by decide) (by decide)
      boundaryViolated).mpr ⟨h0, hsat⟩)

theorem Check.acceptedRun_canonical_ccs_and_state :
    let cs := circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth
    (∀ w ∈ acceptedRun,
      ProtogaLattice.Exec.Poseidon2.zAt (circuit.padAssignment (2 ^ 3) w) 0 = 1 ∧
      cs.toSpec.Sat (circuit.specAssignment 3 w) ∧
      List.ofFn (cs.inOf (circuit.padAssignment (2 ^ 3) w)) = circuit.stateIn w ∧
      List.ofFn (cs.outOf (circuit.padAssignment (2 ^ 3) w)) = circuit.stateOut w) ∧
    acceptedRun.IsChain (fun a b =>
      cs.outOf (circuit.padAssignment (2 ^ 3) a) = cs.inOf (circuit.padAssignment (2 ^ 3) b)) ∧
    circuit.finalMemory? initialMemory acceptedRun = some finalMemory :=
  circuit.validRun_to_canonical_ccs_and_state Check.circuit_canonicalStateLayout
    (by decide) (by decide) acceptedRun_valid

theorem Check.acceptedRun_finalMemory_unique (final : MemoryState)
    (h : circuit.ValidRun [1] [1] initialMemory final acceptedRun) :
    final = finalMemory :=
  validRun_finalMemory_unique h acceptedRun_valid

/-! ### Concrete nonempty Nebula `Unified.Run` witness for `acceptedRun` -/

private def fixturePlan : ProtogaLattice.Protocols.Memory.Plan where
  r := 0
  μ := 2
  wTs := 8
  bOps := 1
  bScan := 1
  n := 4
  sMax := 1
  rom := fun _ => 0
  ram := fun a => if a = 1 then 1 else 0

private def fixtureBinding : Binding where
  region := fun m => if m = 0 then some ⟨0, [2]⟩ else none

private def fixtureInitialState : MemoryState :=
  fun m addr =>
    if m = 0 then
      match addr with
      | [a] => if 0 ≤ a ∧ a < 4 then some (if a = 1 then 1 else 0) else none
      | _ => none
    else none

private def fixtureApp : ProtogaLattice.Protocols.Memory.Application fixturePlan.toGeometry Unit where
  Step := fun _ _ _ => True
  idle := fun _ => trivial

private def fixtureWriteAccess : ProtogaLattice.Protocols.Memory.PortAccess :=
  ⟨true, true, 1, 1, 0⟩

private def fixtureSteps : List (List (Option ProtogaLattice.Protocols.Memory.PortAccess)) :=
  [[some fixtureWriteAccess], [none]]

private def fixtureFinalMachine : ProtogaLattice.Protocols.Memory.Machine :=
  (ProtogaLattice.Protocols.Memory.initialMachine fixturePlan).apply
    fixturePlan.toGeometry fixtureWriteAccess

private theorem fixtureUnifiedRun :
    ProtogaLattice.Protocols.Memory.Unified.Run fixturePlan.toGeometry fixtureApp.Step
      () (ProtogaLattice.Protocols.Memory.initialMachine fixturePlan)
      fixtureSteps () fixtureFinalMachine := by
  refine .step (t := ()) trivial ?_ (.step (t := ()) trivial rfl (.nil () fixtureFinalMachine))
  change ProtogaLattice.Protocols.Memory.access fixturePlan.toGeometry
      (ProtogaLattice.Protocols.Memory.initialMachine fixturePlan) fixtureWriteAccess =
    some fixtureFinalMachine
  simp only [ProtogaLattice.Protocols.Memory.access, fixtureFinalMachine,
    ProtogaLattice.Protocols.Memory.initialMachine,
    ProtogaLattice.Protocols.Memory.initialMemory,
    ProtogaLattice.Protocols.Memory.PortAccess.globalIndex,
    ProtogaLattice.Protocols.Memory.PortAccess.Valid,
    ProtogaLattice.Protocols.Memory.Geometry.romSize,
    ProtogaLattice.Protocols.Memory.Geometry.ramSize,
    fixturePlan, fixtureWriteAccess]
  rw [ite_eq_left (by decide)]

private theorem fixtureDisjoint : fixtureBinding.Disjoint circuit.catalog := by
  intro i j ri rj hi hj hne _
  simp only [fixtureBinding] at hi hj
  split_ifs at hi hj with h1 h2
  · exact absurd (h1.trans h2.symm) hne

private theorem fixtureInRange :
    ∀ e ∈ eventsForTrace circuit.catalog (acceptedRun.map circuit.memoryWitness),
      fixtureBinding.InRange e.memory e.address := by
  have hev : eventsForTrace circuit.catalog (acceptedRun.map circuit.memoryWitness) =
      [.write 0 [1] 0 (some 1)] := rfl
  rw [hev]
  intro e he
  rcases List.mem_singleton.mp he with rfl
  exact ⟨⟨0, [2]⟩, rfl, List.Forall₂.cons ⟨by omega, by omega⟩ .nil⟩

private theorem fixtureStart :
    fixtureBinding.Initial circuit.catalog fixturePlan fixtureInitialState := by
  intro m r addr hr hfits
  simp only [fixtureBinding] at hr
  split_ifs at hr with hm
  cases hr
  subst hm
  cases hfits with
  | @cons a _ _ _ hx htail =>
    cases htail
    simp only [fixtureInitialState, Region.addr, packParts, fixturePlan, isRam,
      circuit, memories0, List.flatten] at *
    have hlt : 0 ≤ a ∧ a < 4 := by simpa using hx
    simp only [hlt, and_self, ↓reduceIte, Nat.zero_add, Nat.mul_zero, Nat.add_zero]
    by_cases h1 : a = 1
    · subst h1; rfl
    · have hne : a.toNat ≠ 1 := by omega
      simp [h1, hne]

private theorem fixtureReorders :
    Reorders (eventsForTrace circuit.catalog (acceptedRun.map circuit.memoryWitness))
      [.write 0 [1] 0 (some 1)] := by
  have hev : eventsForTrace circuit.catalog (acceptedRun.map circuit.memoryWitness) =
      [.write 0 [1] 0 (some 1)] := rfl
  rw [hev]
  exact ⟨[(.write 0 [1] 0 (some 1), 0)], List.Perm.refl _, List.pairwise_singleton _ _, rfl⟩

private theorem fixtureBound :
    List.Forall₂ (fixtureBinding.Binds circuit.catalog) [.write 0 [1] 0 (some 1)]
      (fixtureSteps.flatMap fun ports => ports.filterMap id) := by
  refine List.Forall₂.cons ?_ .nil
  refine ⟨⟨⟨0, [2]⟩, rfl, rfl, rfl⟩, rfl, rfl, fun v hv => ?_⟩
  cases Option.some.inj hv
  rfl

theorem Check.acceptedRun_from_unifiedRun :
    ∃ state,
      circuit.ValidRun [1] [1] fixtureInitialState state acceptedRun ∧
      circuit.finalMemory? fixtureInitialState acceptedRun = some state ∧
      Agrees fixturePlan.toGeometry circuit.catalog fixtureBinding state
        fixtureFinalMachine.memory := by
  refine circuit.validRun_of_unifiedRun_fieldCCS (ℓn := 7) (ℓz := 3) Check.circuit_canonicalStateLayout
    (by decide) (by decide) rfl rfl ?_ ?_ fixtureUnifiedRun
    fixtureDisjoint fixtureInRange fixtureStart fixtureReorders fixtureBound
  · intro w hw
    rcases List.mem_cons.mp hw with rfl | hw
    · exact ⟨rfl, Check.satisfyingWitness_fieldCCS_sat⟩
    · rcases List.mem_singleton.mp hw with rfl
      exact ((circuit.sat_iff_fieldCCS_sat circuit.stateWidth rfl (by decide) (by decide)
        idleStep).mp ((circuit.checkSat_eq_true_iff _).mp idleStep_checkSat))
  · exact List.IsChain.cons_cons (by decide) (List.isChain_singleton _)

theorem Check.acceptedRun_valid_iff_compileCCS_and_replay :
    circuit.ValidRun [1] [1] initialMemory finalMemory acceptedRun ↔
      acceptedRun.head?.map circuit.stateIn = some [1] ∧
      acceptedRun.getLast?.map circuit.stateOut = some [1] ∧
      (∀ w ∈ acceptedRun,
        ProtogaLattice.Exec.Poseidon2.zAt (circuit.padAssignment (2 ^ 3) w) 0 = 1 ∧
        (circuit.compileCCS (2 ^ 7) (2 ^ 3) circuit.stateWidth).satC
          (circuit.padAssignment (2 ^ 3) w) = true ∧
        BoundedEvents (circuit.events w)) ∧
      acceptedRun.IsChain (fun a b => circuit.stateOut a = circuit.stateIn b) ∧
      circuit.finalMemory? initialMemory acceptedRun = some finalMemory :=
  circuit.validRun_iff_compileCCS_and_replay circuit.stateWidth rfl (by decide) (by decide)

/-- info: 'PGLApplication.Description.compileCCS_eq_compile' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms compileCCS_eq_compile
/-- info: 'PGLApplication.Description.zAt_padAssignment' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms zAt_padAssignment
/-- info: 'PGLApplication.Description.env_restrictAssignment_eq_zAt' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in #print axioms env_restrictAssignment_eq_zAt
/-- info: 'PGLApplication.Description.compileCCS_padCols' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms compileCCS_padCols
/-- info: 'PGLApplication.Description.sat_iff_compileCCS_satC' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms sat_iff_compileCCS_satC
/-- info: 'PGLApplication.Description.checkSat_iff_compileCCS_satC' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms checkSat_iff_compileCCS_satC
/-- info: 'PGLApplication.Description.sat_iff_fieldCCS_sat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms sat_iff_fieldCCS_sat
/-- info: 'PGLApplication.Description.sat_restrictAssignment_of_compileCCS' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms sat_restrictAssignment_of_compileCCS
/-- info: 'PGLApplication.Description.sat_restrictAssignment_of_fieldCCS' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms sat_restrictAssignment_of_fieldCCS
/-- info: 'PGLApplication.Description.inOf_compileCCS_eq_stateIn' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms inOf_compileCCS_eq_stateIn
/-- info: 'PGLApplication.Description.outOf_compileCCS_eq_stateOut' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms outOf_compileCCS_eq_stateOut
/-- info: 'PGLApplication.Description.stateOut_eq_stateIn_iff_ccs' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms stateOut_eq_stateIn_iff_ccs
/-- info: 'PGLApplication.Description.boundedEvents_of_unifiedRun' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms boundedEvents_of_unifiedRun
/-- info: 'PGLApplication.Description.agrees_of_unifiedRun' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms agrees_of_unifiedRun
/-- info: 'PGLApplication.Description.validRun_finalMemory_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms validRun_finalMemory_unique
/-- info: 'PGLApplication.Description.validRun_iff_compileCCS_and_replay' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms validRun_iff_compileCCS_and_replay
/-- info: 'PGLApplication.Description.validRun_of_unifiedRun_fieldCCS' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms validRun_of_unifiedRun_fieldCCS
/-- info: 'PGLApplication.Description.validRun_to_canonical_ccs_and_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms validRun_to_canonical_ccs_and_state
/-- info: 'Check.circuit_canonicalStateLayout' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.circuit_canonicalStateLayout
/-- info: 'Check.circuit_rows_dependsBelow' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.circuit_rows_dependsBelow
/-- info: 'Check.satisfyingWitness_compileCCS_satC' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.satisfyingWitness_compileCCS_satC
/-- info: 'Check.satisfyingWitness_fieldCCS_sat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.satisfyingWitness_fieldCCS_sat
/-- info: 'Check.satisfyingWitness_restrict_roundtrip' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.satisfyingWitness_restrict_roundtrip
/-- info: 'Check.oneColumnNotOne_rowsHold_but_rejected_by_compileCCS_bridge' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.oneColumnNotOne_rowsHold_but_rejected_by_compileCCS_bridge
/-- info: 'Check.zeroTestInverseWrong_not_compileCCS_satC' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.zeroTestInverseWrong_not_compileCCS_satC
/-- info: 'Check.boundaryViolated_not_fieldCCS_sat' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.boundaryViolated_not_fieldCCS_sat
/-- info: 'Check.acceptedRun_canonical_ccs_and_state' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.acceptedRun_canonical_ccs_and_state
/-- info: 'Check.acceptedRun_finalMemory_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.acceptedRun_finalMemory_unique
/-- info: 'Check.acceptedRun_from_unifiedRun' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.acceptedRun_from_unifiedRun
/-- info: 'Check.acceptedRun_valid_iff_compileCCS_and_replay' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in #print axioms Check.acceptedRun_valid_iff_compileCCS_and_replay
