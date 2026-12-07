import ProtogaLattice.Proofs.History.Checkpoint.Reference.Files
import ProtogaLattice.Proofs.History.Checkpoint.Recovery.Rescued.Files

/-! # Replay losses outside the catalogue of files with an accepting reference seed -/

namespace ProtogaLattice.Exec.IVC.CheckpointReferenceReplay
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointHistoryReplay Finset Fintype
open scoped BigOperators Classical

variable {T : Type}
variable (files : Finset (List Bool)) (reference : List Bool → Seed) (attack : Seed → T → Raw)

noncomputable def bytes (r : T) (z : Seed) : List Bool := (attack z r).run CheckpointDeployedWorld.world

def eligible (bs : List Bool) := bs ∈ files ∧ ∃ s, Kind14Arguments.decode bs = some s ∧
  CheckpointReferenceFiles.accepted s (reference bs)

variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)

noncomputable def residual (r : T) (z : Seed) : ℝ :=
  if eligible files reference (bytes attack r z) then 0 else
    CheckpointRescuedFiles.replayLoss schedule cap z (attack z r) + CheckpointRescuedFiles.success schedule cap z (attack z r)

theorem split (r : T) (z : Seed) :
    (if FalseFile z (attack z r) then (1:ℝ) else 0) ≤
      (if CheckpointReferenceFiles.covered (bytes attack r) files reference z then 1 else 0) +
        residual files reference attack schedule cap r z := by
  by_cases known : eligible files reference (bytes attack r z)
  · rw [residual,ite_eq_left known,add_zero]
    have same : CheckpointReferenceFiles.covered (bytes attack r) files reference z ↔ FalseFile z (attack z r) :=
      ⟨And.left,fun h => ⟨h,known⟩⟩
    simp only [same,le_refl]
  · have absent : ¬CheckpointReferenceFiles.covered (bytes attack r) files reference z := fun h => known h.2
    rw [residual,ite_eq_right known,ite_eq_right absent,zero_add]
    by_cases bad : FalseFile z (attack z r)
    · exact (ite_eq_left bad).trans_le (CheckpointRescuedFiles.false_file schedule cap z _ bad)
    · exact (ite_eq_right bad).trans_le (CheckpointRescuedFiles.nonneg schedule cap z _)

theorem seeded [Fintype T] [Nonempty T] :
    (𝔼 z : Seed, 𝔼 r : T, if FalseFile z (attack z r) then (1:ℝ) else 0) ≤
      ((files.image reference).card : ℝ) * (1 / 2^256) +
        (𝔼 r : T, 𝔼 z : Seed, if CheckpointReferenceFiles.success (bytes attack r) reference z then (1:ℝ) else 0) +
        𝔼 r : T, 𝔼 z : Seed, residual files reference attack schedule cap r z := by
  rw [expect_comm]
  have row (r : T) := expect_le_expect (s := (univ : Finset Seed)) (fun z _ => split files reference attack schedule cap r z)
  simp only [expect_add_distrib] at row
  have total := expect_le_expect (s := (univ : Finset T)) fun r _ => (row r).trans
    (add_le_add_left (CheckpointReferenceFiles.rate (bytes attack r) files reference) _)
  simpa only [expect_add_distrib,Fintype.expect_const] using total

end ProtogaLattice.Exec.IVC.CheckpointReferenceReplay
