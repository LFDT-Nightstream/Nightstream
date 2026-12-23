import Check.Outcomes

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
