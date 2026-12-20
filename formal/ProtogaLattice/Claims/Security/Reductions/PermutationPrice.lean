import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.TabulatedPrice
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.PresetFile

/-! # Output costs and the remaining price range for replay coverage -/

namespace ProtogaLattice.Claims.Security

open Exec.IVC Protocols.IVC AdaptiveFoldGame Kind14Work
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

theorem permutation_price_output {w : ℕ} {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} {target : ℚ}
    (fits : fitsPrice w p) (admitted : TabulatedControl.Admits p bits A)
    (success : target ≤ evidenceChance 32 A falseFile) :
    12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 :=
  Kind14Work.table_output_cost fits admitted success

theorem permutation_price_half : (221911 : ℕ∞) ≤ tableWorkFactor (1/2) :=
  Kind14Work.framed_half_success_floor

theorem permutation_price_replay (target : ℚ) (work : ℕ) (plan : ℕ → ReplayBudget) (loss : ℕ → LossBudget)
    (cover : ∀ w < work, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 →
      ∀ p : MachineProfile, fitsPrice w p → ∀ (bits : ℕ → ℕ) (run : Run bits),
      TabulatedControl.Admits p bits run → ∃ source : ReplaySource run, Covered (plan w) source (loss w))
    (small : ∀ w < work, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 → (loss w).total (plan w) < target) :
    (work : ℕ∞) ≤ tableWorkFactor target :=
  Kind14Work.framed_replay_floor target work plan loss cover small

theorem permutation_price_preset_target (z : Kind14History.Seed) (bs : List Bool)
    (hit : falseFile (List.ofFn z) bs) :
    tableWorkFactor (1/2^256) ≤ ((3 * bs.length + 290 : ℕ) : ℕ∞) :=
  Kind14Work.preset_target z bs hit

theorem permutation_price_preset_honest (z : Kind14History.Seed) :
    TabulatedControl.Admits (ConstantOutput.tabulated 8205993688) (fun _ => 0)
      (preset (Kind14Verifier.positiveBytes z)) ∧
    price (ConstantOutput.tabulated 8205993688) = 24617981354 ∧
    evidenceChance 32 (preset (Kind14Verifier.positiveBytes z)) falseFile = 0 :=
  Kind14Work.preset_honest z

end ProtogaLattice.Claims.Security
