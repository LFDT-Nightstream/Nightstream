import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PrefixMean

/-! # Compiled readers charged by the mean length over the full trial space -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open SeededRecursiveUpdate (Seed)
open Rows.Sampler (randomWidth confirmedRun confirmedLimit confirmPlan forwardLimit confirmedRate)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open PhysicalBitProgram PhysicalTapeUpdate
attribute [local irreducible] Finset.expect Expr.cost

noncomputable def readCharge (e : Expr) (limit : ℕ) : Charge :=
  ⟨e.cost.control,e.cost.slope * limit + e.cost.fixed⟩

theorem compiled_read {τ : Type} [Fintype τ] [Nonempty τ] (xs : τ → List Bool) (limit : ℕ)
    (bound : (𝔼 x, ((xs x).length:ℝ)) ≤ limit) (e : Expr) :
    Nonempty (ObservedMachine (readCharge e limit) xs (e.eval ∘ xs)) := by
  obtain ⟨M⟩ := e.compileAtCost
  let time := fun t => e.cost.slope * (xs t).length + e.cost.fixed
  refine ⟨⟨M.machine,M.finiteAlphabet,M.controlBound,time,fun t => M.computes (xs t),?_⟩⟩
  have price : (𝔼 t, (time t:ℝ)) ≤ ((readCharge e limit).mean:ℝ) := by
    simp only [time,readCharge,Nat.cast_add,Nat.cast_mul,expect_add_distrib,← Finset.mul_expect,
      Fintype.expect_const]
    exact add_le_add (mul_le_mul_of_nonneg_left bound (Nat.cast_nonneg _)) le_rfl
  rw [Fintype.expect_eq_sum_div_card,div_le_iff₀ (by positivity)] at price
  exact_mod_cast price

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
local notation "used" => reads F slack m n N d L B s h
local notation "input" => prefixInput F slack m n N d L B s h

noncomputable def seedTapeLog (x : Trial b width) :=
  seedBits (List.ofFn x.1) ++ List.ofFn x.2.1 ++ logBits ((observer x.1 x.2.1 x.2.2.2).val.trace x.2.2.1)

theorem prefix_readers (limit : ℕ) (bound : prefixMean F slack m n N d L B s h ≤ limit) :
    Nonempty (ObservedMachine (readCharge (.fst .input) limit) input (Prod.fst ∘ used)) ∧
    Nonempty (ObservedMachine (readCharge (.fst (.snd .input)) limit) input (Prod.snd ∘ used)) ∧
    Nonempty (ObservedMachine (readCharge (.snd (.snd .input)) limit) input
      (seedTapeLog F slack m n N d L B s h)) := by
  have price : (𝔼 x, ((input x).length:ℝ)) ≤ limit := by
    unfold Trial
    rw [← univ_product_univ,expect_product]
    simp only [← univ_product_univ,expect_product]
    exact bound
  have read := compiled_read input limit price
  have g : (Prod.fst ∘ used) = (Expr.fst .input).eval ∘ input := by
    funext x
    simp only [Function.comp_apply,prefixInput,Expr.eval,Split.fst_frame]
  have r : (Prod.snd ∘ used) = (Expr.fst (.snd .input)).eval ∘ input := by
    funext x
    simp only [Function.comp_apply,prefixInput,Expr.eval,Split.snd_frame,Split.fst_frame]
  have y : seedTapeLog F slack m n N d L B s h = (Expr.snd (.snd .input)).eval ∘ input := by
    funext x
    simp only [Function.comp_apply,seedTapeLog,prefixInput,Expr.eval,Split.snd_frame]
  rw [g,r,y]
  exact ⟨read _,read _,read _⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
