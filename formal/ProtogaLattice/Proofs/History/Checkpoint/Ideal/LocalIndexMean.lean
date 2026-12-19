import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalIndexPrice
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaClock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmGamma

/-! # Generated observations and the stopped gamma clock with local indexing -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointBlockExposure CheckpointBlockWork
open CheckpointBlockChosen (World Producer checkedProgram escape)
open CheckpointPairOracle (of_lowered lower_law)
open CheckpointInitialBlock (rawInput absorbedOps)
open RoK.PermQuery (answer)
open RoK.SelectedCheckpoint
open Lazy
open CheckpointFullOutput (Hist blockCodec)
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "P" => forward (checkedProgram a seed A)
local notation "B" => CheckpointPairOracle.lower P
variable (p : World)
local notation "history" => RoK.OracleComp.trace B p

open Finset Fintype
open CheckpointGamma (E)
open scoped BigOperators Classical

theorem indexed_observation :
    (indexed a seed ((B).run p,history)).1 = selected a seed A p ∧
    (selection a seed A).run p = selected a seed A p ∧
    (observed a seed A).run p = (result A (environment a seed p),selected a seed A p) ∧
    (selection a seed A).trace p = history ∧ (observed a seed A).trace p = history := by
  refine ⟨indexed_run a seed A p,selection_run a seed A p,observed_run a seed A p,?_,?_⟩
  · rw [selection,RoK.OracleComp.trace_map,(CheckpointReplayCache.recorded p B).2]
  · rw [observed,RoK.OracleComp.trace_map,(CheckpointReplayCache.recorded p B).2]

variable (s h : ℕ) (t : GammaWords s h)
local notation "tape" => decodeTape s h t

noncomputable def indexedGammaTicks :=
  programWork a seed A p h tape + gammaTicks a seed A s h p t

theorem index_clock {β : Type} (next : Option E × ℕ → ℕ → Option β) :
    pay (programWork a seed A p h tape) (gammaClock a seed A s h p t next) =
      pay (indexedGammaTicks a seed A p s h t) (next ((program a seed A h tape).run p)) := by
  rw [gamma_clock,pay_add,indexedGammaTicks]

theorem index_ticks :
    indexedGammaTicks a seed A p s h t ≤ 5389 * gammaTicks a seed A s h p t := by
  have bound := program_index a seed A p h tape
  unfold indexedGammaTicks gammaTicks
  omega

noncomputable def reservedGamma {β : Type} (next : Option E × ℕ → ℕ → Option β) (units : ℕ) :=
  gammaClock a seed A s h p t (fun z left => next z (5389*left + units%5389)) (units/5389)

theorem reserved_clock {β : Type} (next : Option E × ℕ → ℕ → Option β) :
    reservedGamma a seed A p s h t next =
      pay (5389 * gammaTicks a seed A s h p t) (next ((program a seed A h tape).run p)) := by
  funext units
  unfold reservedGamma
  rw [gamma_clock]
  unfold pay
  split_ifs
  · exact congrArg (next ((program a seed A h tape).run p)) (by omega)
  · omega
  · omega
  · rfl

theorem reserve_covers {β : Type} (next : Option E × ℕ → ℕ → Option β) (units : ℕ) (r : β) :
    reservedGamma a seed A p s h t next units = some r →
    indexedGammaTicks a seed A p s h t ≤ units := by
  rw [reserved_clock,pay]
  split
  · exact fun _ => (index_ticks a seed A p s h t).trans (by assumption)
  · simp

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem index_worst :
    indexedGammaTicks a seed A p s h t ≤ 5389 * gammaLimit N s h :=
  (index_ticks a seed A p s h t).trans (Nat.mul_le_mul_left _ (gamma_worst a seed A s h p t N budget))

theorem index_mean (room : N < Params.v1Modulus^5) :
    (𝔼 w : World, 𝔼 u, (indexedGammaTicks a seed A w s h u:ℝ)) ≤ 5389 * gammaMean N s := by
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (gamma_mean a seed A s h N budget room) (by norm_num : (0:ℝ) ≤ 5389))
  rw [Finset.mul_expect]
  refine expect_le_expect fun w _ => ?_
  rw [Finset.mul_expect]
  refine expect_le_expect fun u _ => ?_
  exact_mod_cast index_ticks a seed A w s h u

theorem reserve_mean (room : N < Params.v1Modulus^5) :
    (𝔼 w : World, 𝔼 u, (↑(5389 * gammaTicks a seed A s h w u) : ℝ)) ≤ 5389 * gammaMean N s := by
  simp only [Nat.cast_mul,Nat.cast_ofNat,← Finset.mul_expect]
  exact mul_le_mul_of_nonneg_left (gamma_mean a seed A s h N budget room) (by norm_num)

omit budget in
theorem index_profile :
    5388 * (2^20:ℕ) = 5649727488 ∧ 5389 * gammaMean (2^20) 16 < 2^53 ∧
    5389 * gammaLimit (2^20) 16 (2^32) < 2^65 ∧ 5389 * gammaLimit (2^20) 16 (2^136) < 2^169 := by
  norm_num [gammaMean,gammaLimit,inflation]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
