import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerExample

/-! # When can a private replay change the selected submission? -/

namespace ProtogaLattice.Claims.Security

open Exec Exec.IVC Protocols.IVC AdaptiveFoldGame Kind14Work Kind14Work.Producer
open CheckpointPermutation (Block)
open CheckpointChosenTape (Tape bytes)
open Kind14History (Seed)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive
open CheckpointBlockChosen (World)
open CheckpointChosenApplication (Raw)
open Kind14Arguments (Arguments)
open Kind14Verifier (changedBytes positiveBytes changedArguments positiveSubmission emptyArguments)
open Private.Responsive (Stable Fork Inert mean score awards gap blocked)
attribute [local irreducible] Private.Responsive.mean Private.Responsive.score evidenceChance positiveBytes changedBytes
variable {bits : ℕ → ℕ} (A : Run bits) (q : ℕ)

theorem permutation_responsive_fork (D : Raw) (v : Arguments) : Fork D v ↔ ¬Stable D v :=
  Private.Responsive.fork_iff D v

theorem permutation_responsive_loss (calls : q ≤ 853654) :
    (1 - 1/2^100) * (evidenceChance 32 (Kind14Work.Producer.execute A q CheckpointDeployedWorld.world) falseFile : ℝ) ≤ mean A q (score awards) + gap A q ∧
    mean A q blocked - 1/2^100 * (evidenceChance 32 (Kind14Work.Producer.execute A q CheckpointDeployedWorld.world) falseFile : ℝ) ≤ gap A q :=
  Private.Responsive.adaptive_loss A q calls

theorem permutation_responsive_zero : mean A 0 blocked = (evidenceChance 32 A Kind14Work.falseFile : ℝ) :=
  Private.Responsive.zero_inert A

theorem permutation_responsive_cost : Kind14Work.Producer.cost bitProfile 1 < 2^100 :=
  Kind14Work.Producer.bit_cost

theorem permutation_responsive_change (z : Seed) (ask : Block) :
    ∃ (A : Run (fun _ => 0)) (P : World),
      TabulatedControl.Admits bitProfile (fun _ => 0) A ∧
      ∀ t : Tape (fun _ => 0), let D := Kind14Work.Producer.original A 1 z t;
        D.trace CheckpointDeployedWorld.world = [(ask,CheckpointDeployedWorld.world ask)] ∧ D.run CheckpointDeployedWorld.world = positiveBytes z ∧
        D.trace P = [(ask,P ask)] ∧ D.run P = changedBytes z ∧
        Fork D (emptyArguments z (fun _ => 0)) :=
  Kind14Work.Producer.responsive z ask

theorem permutation_responsive_ignore (z : Seed) (ask : Block) :
    ∃ A : Run (fun _ => 0), TabulatedControl.Admits bitProfile (fun _ => 0) A ∧
      ∀ t : Tape (fun _ => 0), let D := Kind14Work.Producer.original A 1 z t;
        D.trace CheckpointDeployedWorld.world = [(ask,CheckpointDeployedWorld.world ask)] ∧ D.run CheckpointDeployedWorld.world = positiveBytes z ∧ Inert D :=
  Kind14Work.Producer.ignores_answer z ask

theorem permutation_responsive_decode (seed : Seed) :
    Kind14Arguments.decode (changedBytes seed) =
      some { positiveSubmission seed with file := (changedArguments seed).file } :=
  Kind14Verifier.changed_decode seed

end ProtogaLattice.Claims.Security
