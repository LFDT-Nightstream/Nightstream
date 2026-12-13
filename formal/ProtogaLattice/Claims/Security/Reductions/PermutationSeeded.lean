import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededGap
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededExample

/-! # Loss when replay starts from the bytes of a machine fixed before setup -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC Protocols.IVC AdaptiveFoldGame LaneCost Kind14Work
  Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open Kind14History (Seed)
open CheckpointChosenTape (bytes)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local irreducible] Private.Seeded.pinned Private.Seeded.ideal Private.Seeded.gap
set_option maxRecDepth 4096

variable {bits : ℕ → ℕ} (A : Run bits)

theorem permutation_seeded_pinned (c : Private.Profile) :
    Private.Seeded.pinned A c = (evidenceChance 32 A falseFile : ℝ) :=
  Private.Seeded.pinned_eq A c

theorem permutation_seeded_gap :
    (1 - 1/2^100) * (evidenceChance 32 A falseFile : ℝ) ≤ Private.Seeded.gap A ∧
    Private.Seeded.gap A ≤ (evidenceChance 32 A falseFile : ℝ) :=
  Private.Seeded.comparison A

theorem permutation_seeded_upper (target : ℚ) :
    tableWorkFactor target ≤ Private.Seeded.gapWork target :=
  Private.Seeded.work_le_gap target

theorem permutation_seeded_lower (target : ℚ) :
    Private.Seeded.gapWork ((1 - 1/2^100) * target) ≤ tableWorkFactor target :=
  Private.Seeded.gap_le_work target

theorem permutation_seeded_transfer (target : ℚ) (W : ℕ)
    (transfer : ∀ w < W, ∀ (p : MachineProfile) (tape : ℕ → ℕ) (B : Run tape),
      fitsPrice w p → TabulatedControl.Admits p tape B →
      Private.Seeded.pinned B Private.long < Private.Seeded.ideal B + (1 - 1/2^100) * target) :
    (W : ℕ∞) ≤ tableWorkFactor target :=
  Private.Seeded.transfer_cost target W transfer

theorem permutation_seeded_accepted (z : Seed) :
    let s := Kind14Verifier.positiveSubmission z
    Kind14Arguments.decode (Kind14Verifier.positiveBytes z) = some s ∧ 0 < s.steps.toNat ∧
      Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () ∧ hasRun s z :=
  Kind14Verifier.positive_accepted z

theorem permutation_seeded_size (z : Seed) :
    (Kind14Verifier.positiveBytes z).length = 8205993688 :=
  Kind14Verifier.positive_size z

theorem permutation_seeded_lookup : 2^100 < tablePrice 8205993688 :=
  Private.Seeded.lookup_price

theorem permutation_seeded_example :
    ∃ (p : MachineProfile) (B : Run (fun _ => 0)),
      fitsPrice (tablePrice 8205993688) p ∧ TabulatedControl.Admits p (fun _ => 0) B ∧
      (∀ t z, bytes B t z = Kind14Verifier.positiveBytes z) ∧
      (∀ c, Private.Seeded.pinnedMiss B c = 1) ∧ Private.Seeded.idealMiss B ≤ 1/2^100 ∧
      evidenceChance 32 B falseFile = 0 :=
  Private.Seeded.priced_example

end ProtogaLattice.Claims.Security
