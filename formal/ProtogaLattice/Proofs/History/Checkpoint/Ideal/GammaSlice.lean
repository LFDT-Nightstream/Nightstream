import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaOracle
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaWeight
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RestoredVisit

/-! # Acceptance-weighted retry statistics with the other five blocks held fixed -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open CheckpointPermutation (Block)
open CheckpointInitialWalk (FreshProfile)
open CheckpointRestoredInitial (splitCompletion withGamma)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open CheckpointInitialWalk (rates)
open CheckpointInitialUniform (pack)

def gammaAt (x : Block) (p : World) : E := (pack (rates p x)).2.2.1

def trial (test : World → Bool) (x : Block) (p : World) (g : E) := test (edit x p g)

def distinctReturn (g : E) (out : Option E × ℕ) : Option E × ℕ :=
  (out.1.filter (fun y => decide (g ≠ y)),out.2)

abbrev Statistic := Option E × ℕ → ℝ

variable (n : ℕ) (stat : Statistic)

noncomputable def average (test : E → Bool) (g : E) : ℝ :=
  𝔼 t : Retry.Tape E n, stat (distinctReturn g (Retry.search test n t))

def Rate (δ : ℝ) : Prop :=
  ∀ test : E → Bool, (𝔼 g, if test g then average n stat test g else 0) ≤ δ

noncomputable def failure : Statistic := fun out => indicator (out.1 = none)

noncomputable def calls : Statistic := fun out => out.2

theorem failure_rate : Rate n failure (1/((n:ℝ)+1) + 1/(Params.v1Modulus:ℝ)^2) := by
  intro test
  have eq (g : E) (out : Option E × ℕ) :
      failure (distinctReturn g out) = Retry.miss (fun y => decide (g = y)) out.1 := by
    rcases out with ⟨_|y,m⟩
    · simp [failure,distinctReturn,indicator,Retry.miss]
    · by_cases h : g = y <;> simp [failure,distinctReturn,indicator,Retry.miss,h]
  have h := weighted_miss test n
  rw [Fq2.card,Nat.cast_pow] at h
  refine le_trans (le_of_eq ?_) h
  refine expect_congr rfl fun g _ => ?_
  simp only [average,eq]

theorem calls_rate : Rate n calls 1 := fun test => weighted_work test n

variable {δ : ℝ} (rate : Rate n stat δ) (test : World → Bool)
  {h : CheckpointInitialWalk.History} {x : Block}

include rate in
theorem slice_mean {cs} (good : FreshProfile h x cs)
    (inh : Nonempty (CheckpointInitialResample.Completion h x cs)) :
    (𝔼 p : CheckpointInitialResample.Completion h x cs, if test p.val then
      average n stat (trial test x p.val) (gammaAt x p.val) else 0) ≤ δ := by
  let : Nonempty (CheckpointInitialResample.Reference h x cs) := inh.map fun w => (splitCompletion good w).1
  rw [CheckpointRestoredInitial.mean good]
  refine expect_le univ_nonempty fun ref _ => expect_le univ_nonempty fun α _ =>
    expect_le univ_nonempty fun β _ => ?_
  rw [Finset.expect_comm]
  refine expect_le univ_nonempty fun junk _ => ?_
  let world := fun g => CheckpointRestoredInitial.restore good ref (α,β,g,junk)
  refine le_trans (le_of_eq ?_) (rate (fun g => test (world g).val))
  refine expect_congr rfl fun g _ => ?_
  have eq : trial test x (world g).val = fun y => test (world y).val := by
    funext y
    rw [trial,edit_eq good]
    simp only [world,withGamma,CheckpointRestoredInitial.restore,Equiv.apply_symm_apply]
  have read : gammaAt x (world g).val = g := by
    change (splitCompletion good (world g)).2.2.2.1 = g
    simp only [world,CheckpointRestoredInitial.restore,Equiv.apply_symm_apply]
  change (if test (world g).val then average n stat (trial test x (world g).val)
    (gammaAt x (world g).val) else 0) = _
  rw [eq,read]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
