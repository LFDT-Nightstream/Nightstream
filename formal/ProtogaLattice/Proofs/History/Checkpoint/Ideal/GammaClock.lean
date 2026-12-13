import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockScan

/-! # Gamma timing from the actual query log and the number of reached words -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape capacityLoss)
open CheckpointGamma (E)
open CheckpointPermutation (Block)
open CheckpointInitialWalk (FreshProfile profile)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
local notation "pick" => selected a seed A
open Lazy.Clock (beforeSampler)
open CheckpointInitialUniform (pack)
open RoK (OracleComp)
variable (s n : ℕ) (p : World) (t : GammaWords s n) {β : Type}
local notation "raw" => program a seed A n (decodeTape s n t)
local notation "tries" => attempt a seed A n p (decodeTape s n t)

noncomputable def gammaClock (next : Option E × ℕ → ℕ → Option β) : ℕ → Option β :=
  beforeSampler p (fun
    | none => next (none,0)
    | some k => beforeSampler p (fun cache =>
      if FreshProfile k.2 k.1 (fun i => (cache i).2) then
        let g := (pack (fun i => (cache i).1)).2.2.1
        clockScan s (probe a seed A k cache) p n t (fun z => next (distinctReturn g z))
      else next (none,0)) (setup k.1)) (selection a seed A)

noncomputable def gammaTicks := ((raw).trace p).length + (128+s)*(tries).2

def gammaLimit (N s n : ℕ) := N + 6 + (N + (128+s))*n

noncomputable def gammaMean (N s : ℕ) : ℝ :=
  (N:ℝ) + 6 + (N + (128+(s:ℝ))) * (inflation s * N)

attribute [local irreducible] probe selection setup Finset.expect

theorem gamma_clock (next : Option E × ℕ → ℕ → Option β) :
    gammaClock a seed A s n p t next =
      pay (gammaTicks a seed A s n p t) (next ((raw).run p)) := by
  rw [gammaClock,gammaTicks,← program_run]
  simp only [program,OracleComp.trace_bind,OracleComp.run_bind,List.length_append,pay_queries]
  cases (selection a seed A).run p with
  | none =>
    simp only [OracleComp.trace,OracleComp.run,List.length_nil,Nat.add_zero,Nat.mul_zero]
  | some k =>
    simp only [resume,OracleComp.trace_bind,OracleComp.run_bind,List.length_append]
    split
    · simp only [clock_scan_cost,OracleComp.trace_map,OracleComp.run_map,distinctReturn,pay_add,Nat.add_assoc]
    · simp only [OracleComp.trace,OracleComp.run,List.length_nil,Nat.add_zero,Nat.mul_zero,pay_add]

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem gamma_ticks_le :
    gammaTicks a seed A s n p t ≤ N + 6 + (N + (128+s))*(tries).2 := by
  rw [gammaTicks,Nat.add_mul N (128+s),← Nat.add_assoc,Nat.mul_comm N]
  exact Nat.add_le_add_right (program_cost a seed A n _ p N budget) _

theorem gamma_worst :
    gammaTicks a seed A s n p t ≤ gammaLimit N s n :=
  (gamma_ticks_le a seed A s n p t N budget).trans
    (Nat.add_le_add_left (Nat.mul_le_mul_left _ (hard_limit a seed A n p _)) _)

theorem gamma_mean (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, 𝔼 t, (gammaTicks a seed A s n p t:ℝ)) ≤ gammaMean N s := by
  have fee := mul_le_mul_of_nonneg_left (finite_calls a seed A s n N budget room)
    (by positivity : (0:ℝ) ≤ N + (128+(s:ℝ)))
  refine le_trans ?_ (add_le_add le_rfl fee)
  rw [Finset.mul_expect,← Fintype.expect_const (ι := World) ((N:ℝ)+6),← expect_add_distrib]
  refine expect_le_expect fun w _ => ?_
  rw [Finset.mul_expect,← Fintype.expect_const (ι := GammaWords s n) ((N:ℝ)+6),← expect_add_distrib]
  refine expect_le_expect fun u _ => ?_
  exact_mod_cast gamma_ticks_le a seed A s n w u N budget

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
