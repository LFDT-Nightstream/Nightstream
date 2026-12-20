import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalIndexMean

/-! # Local selection from recorded forward calls and the cost of indexing stopped probes -/

namespace ProtogaLattice.Claims.Security
open Protocols.IVC Exec Exec.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open Exec.IVC.InteractiveGame Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open CheckpointBlockChosen (World Producer checkedProgram)
open CheckpointBlockExposure (forward verified)
open CheckpointBlockWork (MixedBound)
open CheckpointPermutation (Block)
open CheckpointFullOutput (Hist)
open CheckpointGamma (E)
open Restoration
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
variable (p : World)

theorem permutation_index_cost (row : Option (Submission a seed) × Hist Block) :
    (indexed a seed row).2 ≤ 5388 * row.2.length :=
  Restoration.indexed_cost a seed row

theorem permutation_index_observation :
    (indexed a seed ((CheckpointPairOracle.lower (forward (checkedProgram a seed A))).run p,
      RoK.OracleComp.trace (CheckpointPairOracle.lower (forward (checkedProgram a seed A))) p)).1 = Restoration.selected a seed A p ∧
    (selection a seed A).run p = Restoration.selected a seed A p ∧
    (Restoration.observed a seed A).run p = (result A (environment a seed p),Restoration.selected a seed A p) ∧
    (selection a seed A).trace p = RoK.OracleComp.trace (CheckpointPairOracle.lower (forward (checkedProgram a seed A))) p ∧
    (Restoration.observed a seed A).trace p = RoK.OracleComp.trace (CheckpointPairOracle.lower (forward (checkedProgram a seed A))) p :=
  Restoration.indexed_observation a seed A p

variable (s h : ℕ) (t : GammaWords s h)

theorem permutation_index_clock {β : Type} (next : Option E × ℕ → ℕ → Option β) :
    pay (programWork a seed A p h (decodeTape s h t)) (gammaClock a seed A s h p t next) =
      pay (indexedGammaTicks a seed A p s h t) (next ((program a seed A h (decodeTape s h t)).run p)) :=
  Restoration.index_clock a seed A p s h t next

theorem permutation_index_reserved {β : Type} (next : Option E × ℕ → ℕ → Option β) :
    reservedGamma a seed A p s h t next =
      pay (5389 * gammaTicks a seed A s h p t) (next ((program a seed A h (decodeTape s h t)).run p)) :=
  Restoration.reserved_clock a seed A p s h t next

theorem permutation_index_covers {β : Type} (next : Option E × ℕ → ℕ → Option β) (units : ℕ) (r : β) :
    reservedGamma a seed A p s h t next units = some r →
    indexedGammaTicks a seed A p s h t ≤ units :=
  Restoration.reserve_covers a seed A p s h t next units r

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem permutation_index_budget :
    indexWork a seed A p ≤ 5388 * N :=
  Restoration.index_budget a seed A p N budget

theorem permutation_index_worst :
    indexedGammaTicks a seed A p s h t ≤ 5389 * gammaLimit N s h :=
  Restoration.index_worst a seed A p s h t N budget

theorem permutation_index_mean (room : N < Params.v1Modulus^5) :
    (𝔼 w : World, 𝔼 u, (indexedGammaTicks a seed A w s h u:ℝ)) ≤ 5389 * gammaMean N s :=
  Restoration.index_mean a seed A s h N budget room

theorem permutation_index_reserve_mean (room : N < Params.v1Modulus^5) :
    (𝔼 w : World, 𝔼 u, (↑(5389 * gammaTicks a seed A s h w u) : ℝ)) ≤ 5389 * gammaMean N s :=
  Restoration.reserve_mean a seed A s h N budget room

omit budget in
theorem permutation_index_profile :
    5388 * (2^20:ℕ) = 5649727488 ∧ 5389 * gammaMean (2^20) 16 < 2^53 ∧
    5389 * gammaLimit (2^20) 16 (2^32) < 2^65 ∧ 5389 * gammaLimit (2^20) 16 (2^136) < 2^169 :=
  Restoration.index_profile

end ProtogaLattice.Claims.Security
