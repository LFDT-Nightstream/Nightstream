import test_fixture

open PGLApplication ProtogaLattice.Protocols.Memory.MemoryTrace «test_fixture»

namespace Check

def failingRows (w : circuit.Assignment) : List Nat :=
  (circuit.constraints.zipIdx.filter fun r => !r.1.check (circuit.env w)).map Prod.snd

def firstFailingLabel? (w : circuit.Assignment) : Option String :=
  (circuit.firstFailingRow? w).bind fun row => circuit.constraints[row]?.map (·.label)

def satisfyingWitness : circuit.Assignment := ![1, 1, 0, 18446744073709551556, 0]
theorem satisfyingWitness_checkSat : circuit.checkSat satisfyingWitness = true := by
  decide +kernel
theorem satisfyingWitness_firstFailingRow : circuit.firstFailingRow? satisfyingWitness = none := by
  decide +kernel
theorem satisfyingWitness_failingRows : failingRows satisfyingWitness = [] := by
  decide +kernel

def oneColumnNotOne : circuit.Assignment := ![2, 2, 0, 18446744073709551556, 0]
theorem oneColumnNotOne_checkSat : circuit.checkSat oneColumnNotOne = false := by
  decide +kernel
theorem oneColumnNotOne_firstFailingRow : circuit.firstFailingRow? oneColumnNotOne = none := by
  decide +kernel
theorem oneColumnNotOne_failingRows : failingRows oneColumnNotOne = [] := by
  decide +kernel

def zeroTestInverseWrong : circuit.Assignment := ![1, 1, 0, 0, 0]
theorem zeroTestInverseWrong_checkSat : circuit.checkSat zeroTestInverseWrong = false := by
  decide +kernel
theorem zeroTestInverseWrong_firstFailingRow : circuit.firstFailingRow? zeroTestInverseWrong = some 0 := by
  decide +kernel
theorem zeroTestInverseWrong_failingRows : failingRows zeroTestInverseWrong = [0] := by
  decide +kernel
theorem zeroTestInverseWrong_firstFailingLabel : firstFailingLabel? zeroTestInverseWrong = some "a \"quote\"\n" := by
  rw [firstFailingLabel?, zeroTestInverseWrong_firstFailingRow]
  rfl

def zeroTestFlagWrong : circuit.Assignment := ![1, 1, 0, 0, 1]
theorem zeroTestFlagWrong_checkSat : circuit.checkSat zeroTestFlagWrong = false := by
  decide +kernel
theorem zeroTestFlagWrong_firstFailingRow : circuit.firstFailingRow? zeroTestFlagWrong = some 1 := by
  decide +kernel
theorem zeroTestFlagWrong_failingRows : failingRows zeroTestFlagWrong = [1] := by
  decide +kernel
theorem zeroTestFlagWrong_firstFailingLabel : firstFailingLabel? zeroTestFlagWrong = some "a \"quote\"\n" := by
  rw [firstFailingLabel?, zeroTestFlagWrong_firstFailingRow]
  rfl

def booleanViolated : circuit.Assignment := ![1, 1, 2, 18446744073709551556, 0]
theorem booleanViolated_checkSat : circuit.checkSat booleanViolated = false := by
  decide +kernel
theorem booleanViolated_firstFailingRow : circuit.firstFailingRow? booleanViolated = some 2 := by
  decide +kernel
theorem booleanViolated_failingRows : failingRows booleanViolated = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63] := by
  decide +kernel
theorem booleanViolated_firstFailingLabel : firstFailingLabel? booleanViolated = some "a \"quote\"\n" := by
  rw [firstFailingLabel?, booleanViolated_firstFailingRow]
  rfl

def boundaryViolated : circuit.Assignment := ![1, 2, 0, 9223372036854775778, 0]
theorem boundaryViolated_checkSat : circuit.checkSat boundaryViolated = false := by
  decide +kernel
theorem boundaryViolated_firstFailingRow : circuit.firstFailingRow? boundaryViolated = some 64 := by
  decide +kernel
theorem boundaryViolated_failingRows : failingRows boundaryViolated = [64] := by
  decide +kernel
theorem boundaryViolated_firstFailingLabel : firstFailingLabel? boundaryViolated = some "boundary" := by
  rw [firstFailingLabel?, boundaryViolated_firstFailingRow]
  rfl

def idleStep : circuit.Assignment := ![1, 0, 1, 0, 1]
theorem idleStep_checkSat : circuit.checkSat idleStep = true := by
  decide +kernel
theorem idleStep_firstFailingRow : circuit.firstFailingRow? idleStep = none := by
  decide +kernel
theorem idleStep_failingRows : failingRows idleStep = [] := by
  decide +kernel

def writeOne : circuit.Assignment := ![1, 1, 1, 18446744073709551556, 0]
theorem writeOne_checkSat : circuit.checkSat writeOne = true := by
  decide +kernel
theorem writeOne_firstFailingRow : circuit.firstFailingRow? writeOne = none := by
  decide +kernel
theorem writeOne_failingRows : failingRows writeOne = [] := by
  decide +kernel

def emptyMemory : MemoryState := fun _ _ => none
def initialMemory : MemoryState := update emptyMemory 0 [1] 1
def staleMemory : MemoryState := update emptyMemory 0 [1] 0

def acceptedRun : List circuit.Assignment := [satisfyingWitness, idleStep]
theorem acceptedRun_checkContinuity : circuit.checkContinuity acceptedRun = true := by
  decide +kernel
theorem acceptedRun_replays : (circuit.finalMemory? initialMemory acceptedRun).isSome = true := by
  decide +kernel
theorem acceptedRun_checkValidRun : circuit.checkValidRun [1] [1] initialMemory acceptedRun = true := by
  decide +kernel

def brokenContinuityRun : List circuit.Assignment := [writeOne, idleStep]
theorem brokenContinuityRun_checkContinuity : circuit.checkContinuity brokenContinuityRun = false := by
  decide +kernel
theorem brokenContinuityRun_replays : (circuit.finalMemory? initialMemory brokenContinuityRun).isSome = true := by
  decide +kernel
theorem brokenContinuityRun_checkValidRun : circuit.checkValidRun [1] [1] initialMemory brokenContinuityRun = false := by
  decide +kernel

def stalePriorRun : List circuit.Assignment := [satisfyingWitness, idleStep]
theorem stalePriorRun_checkContinuity : circuit.checkContinuity stalePriorRun = true := by
  decide +kernel
theorem stalePriorRun_replays : (circuit.finalMemory? staleMemory stalePriorRun).isSome = false := by
  decide +kernel
theorem stalePriorRun_checkValidRun : circuit.checkValidRun [1] [1] staleMemory stalePriorRun = false := by
  decide +kernel

def uninitializedRun : List circuit.Assignment := [satisfyingWitness, idleStep]
theorem uninitializedRun_checkContinuity : circuit.checkContinuity uninitializedRun = true := by
  decide +kernel
theorem uninitializedRun_replays : (circuit.finalMemory? emptyMemory uninitializedRun).isSome = false := by
  decide +kernel
theorem uninitializedRun_checkValidRun : circuit.checkValidRun [1] [1] emptyMemory uninitializedRun = false := by
  decide +kernel

def finalCellProbeRun : List circuit.Assignment := [satisfyingWitness, idleStep, satisfyingWitness]
theorem finalCellProbeRun_checkContinuity : circuit.checkContinuity finalCellProbeRun = true := by
  decide +kernel
theorem finalCellProbeRun_replays : (circuit.finalMemory? initialMemory finalCellProbeRun).isSome = false := by
  decide +kernel
theorem finalCellProbeRun_checkValidRun : circuit.checkValidRun [1] [0] initialMemory finalCellProbeRun = false := by
  decide +kernel

end Check
