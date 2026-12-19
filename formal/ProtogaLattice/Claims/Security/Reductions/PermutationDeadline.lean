import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.DeadlineExample

/-! # Timed execution and one fixed tape for adaptive forward queries -/

namespace ProtogaLattice.Claims.Security

open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame Kind14Work Kind14Work.Producer
open Kind14Work.Deadline (device Device density widths win)
open Kind14History (Seed)
open CheckpointChosenTape (Tape)
open CheckpointChosenApplication (Raw)
open CheckpointBlockChosen (World)
open CheckpointPermutation (Block)
open Kind14Verifier (positiveBytes changedBytes)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] density evidenceChance falseFile Producer.execute positiveBytes changedBytes
set_option maxRecDepth 4096

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (C : ExpectedTime p.time bits A)

theorem permutation_deadline_tree (tape : ∀ j, bits j ≤ p.tape.eval j) (q T : ℕ) (z : Seed) :
    (𝔼 r : Tape bits, if (device (p := p) C q T).tree r z ≠ original A q z r then (1:ℝ) else 0) ≤
      p.time.eval 256 / (T+1:ℝ) :=
  Deadline.tree_error C tape q T z

theorem permutation_deadline_law (D : Device) (law : (Fin D.width → Bool) → ℝ)
    (nonneg : ∀ t, 0 ≤ law t) (total : ∑ t, law t = 1) (test : Seed → Raw → ℝ) :
    ∃ r, (∑ t, law t * density D t test) ≤ density D r test :=
  Deadline.independent_law D law nonneg total test

theorem permutation_deadline_loss (adm : TabulatedControl.Admits p bits A) (q T : ℕ) :
    ∃ (D : Device) (r : Fin D.width → Bool),
      D.bill + p.time.eval 256 ≤ cost p q + T ∧ D.replies = widths bits q 256 ∧
      (evidenceChance 32 (Producer.execute A q CheckpointDeployedWorld.world) falseFile : ℝ) ≤
        density D r win + p.time.eval 256 / (T+1:ℝ) :=
  Deadline.deadline adm q T

theorem permutation_deadline_half {q : ℕ} (adm : TabulatedControl.Admits p bits A)
    (success : 1/2 ≤ evidenceChance 32 (Producer.execute A q CheckpointDeployedWorld.world) falseFile) :
    ∃ (D : Device) (r : Fin D.width → Bool), D.bill ≤ 4 * cost p q ∧
      D.replies = widths bits q 256 ∧ 1/4 < density D r win :=
  Deadline.half adm success

theorem permutation_deadline_transfer (W : ℕ)
    (hard : ∀ D : Device, D.bill < 4 * W → ∀ r, density D r win ≤ 1/4) :
    (W : ℕ∞) ≤ Producer.minimum (1/2) :=
  Deadline.transfer W hard

theorem permutation_deadline_example (z : Seed) (ask : Block) :
    ∃ (D : Device) (r : Fin D.width → Bool) (P : World),
      D.bill < 2^100 ∧ D.width = 0 ∧ D.replies = [0] ∧ D.fuel = 1538 ∧
      (D.tree r z).trace CheckpointDeployedWorld.world = [(ask,CheckpointDeployedWorld.world ask)] ∧ (D.tree r z).run CheckpointDeployedWorld.world = positiveBytes z ∧
      (D.tree r z).trace P = [(ask,P ask)] ∧ (D.tree r z).run P = changedBytes z :=
  Deadline.clocked z ask

theorem permutation_deadline_zero (D : Device) (r : Fin D.width → Bool) (z : Seed) :
    ({D with fuel := 0} : Device).tree r z = .pure [] :=
  Deadline.no_time D r z

end ProtogaLattice.Claims.Security
