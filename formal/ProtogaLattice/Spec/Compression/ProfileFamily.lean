import ProtogaLattice.Implementation.Compression.Files.ScheduledFile

/-!
# Compression schedules indexed by key dimension and row variables
-/

namespace ProtogaLattice.Exec.IVC.Lane

open CompressedArgument CompressedPrefix

structure ScheduleFamily where
  keyVars : ℕ
  rowVars : ℕ
  keyRounds : ℕ
  partition : rowVars + keyRounds = keyVars
  catalog : List ((ℕ × ℕ) × (CompressedProfile.Profile × CompressedProfile.Profile))
  dimensions : ∀ e ∈ catalog, (e.2.1.numVars, e.2.2.numVars) = e.1

def v1Key30Family : ScheduleFamily where
  keyVars := CompressedProfile.key30.numVars
  rowVars := 5
  keyRounds := 25
  partition := rfl
  catalog := CompressedProfile.catalog
  dimensions := by simp [CompressedProfile.catalog]; decide

namespace ScheduleFamily

variable {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool}

def check (family : ScheduleFamily) (row : ℕ × ℕ) (arg : Argument steps valid) : Bool :=
  (family.catalog.lookup row).any fun (w,v) =>
    (CompressedProfile.read w arg.witnessCommitment.val.2.val).isSome &&
    (CompressedProfile.read v arg.inverseCommitment.val.2.val).isSome

def roundCounts (family : ScheduleFamily) (row : ℕ × ℕ) (arg : Argument steps valid) : Bool :=
  arg.rounds.1.val == row.1 && arg.keyRounds.1.val == family.keyRounds

theorem v1_check (row : ℕ × ℕ) (arg : Argument steps valid) :
    v1Key30Family.check row arg = CompressedProfile.check row arg := rfl

theorem v1_roundCounts (st : Fin k → Statement) (row : ℕ × ℕ)
    (arg : Argument (Statement.steps ∘ st) valid) :
    v1Key30Family.roundCounts row arg = ScheduledFile.roundCounts st valid row arg := rfl

end ScheduleFamily
end ProtogaLattice.Exec.IVC.Lane
