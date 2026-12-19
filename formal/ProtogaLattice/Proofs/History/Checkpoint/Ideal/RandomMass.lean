import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RandomClock

/-! # Joint recovery loss on the original permutation without conditioning on acceptance -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointGamma (E)
open Lazy (Word Source)
open Restoration (GammaWords decodeTape gammaLimit gammaClock finiteLoss)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d L B s h : ℕ)

theorem meet_point {X Y : Type} (acc : Prop) (z : Option X) (u : Option (Option Y))
    (valid : ∀ y, u = some (some y) → acc) :
    indicator u.join.isSome ≤
      indicator (∃ g e, some (z,u) = some (some g,some (some e))) + indicator (acc ∧ z = none) := by
  rcases u with _ | (_ | y)
  · simp [indicator]; split <;> norm_num
  · simp [indicator]; split <;> norm_num
  · have yes := valid y rfl
    cases z <;> simp [indicator,yes]

theorem meet_word {X Y W U V : Type} [Fintype W] [Fintype U] [Fintype V] [Nonempty U] [Nonempty V]
    (split : W ≃ U × V) (acc : Prop) (g : U → Option X) (c : V → Option (Option Y))
    (run : W → Option (Option X × Option (Option Y)))
    (exactRun : ∀ w, run w = some (g (split w).1,c (split w).2))
    (valid : ∀ v y, c v = some (some y) → acc) :
    (𝔼 v, indicator (c v).join.isSome) ≤
      (𝔼 w, indicator (∃ x y, run w = some (some x,some (some y)))) +
      (𝔼 u, indicator (acc ∧ g u = none)) := by
  rw [Fintype.expect_equiv split _ (fun z => indicator (∃ x y,
    some (g z.1,c z.2) = some (some x,some (some y)))) (by intro w; rw [exactRun]),
    ← univ_product_univ,expect_product,← expect_add_distrib]
  refine le_expect univ_nonempty fun u _ => ?_
  rw [← Fintype.expect_const (ι := V) (indicator (acc ∧ g u = none)),← expect_add_distrib]
  exact expect_le_expect fun v _ => meet_point acc (g u) (c v) (valid v)

local notation "runBoth" => randomRun a seed A slack m n N d L B s h
local notation "short" => compact a seed A slack m n N d L
attribute [local irreducible] result Finset.expect randomRun compact Restoration.program randomSplit

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (room : N < Params.v1Modulus^5) (ticks : ℕ) (enough : randomLimit N n L B s h ≤ ticks)
include budget room enough

theorem random_mass :
    (𝔼 p : World, 𝔼 b, indicator (short p B b).join.isSome) - finiteLoss N s h ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, runBoth p w ticks = some (some g,some (some e))) := by
  rw [sub_le_iff_le_add]
  refine le_trans ?_ (add_le_add le_rfl (Restoration.finite_failure a seed A s h N budget room))
  rw [← expect_add_distrib]
  refine expect_le_expect fun p _ => ?_
  refine meet_word (randomSplit B s h) _ _ _ (fun w => runBoth p w ticks)
    (fun w => random_exact a seed A slack m n N d L B s h budget p w ticks enough) ?_
  intro v y eq
  obtain ⟨r,ok,_⟩ := compact_original a seed A slack m n N d L p B v y eq
  exact Option.isSome_iff_exists.mpr ⟨r,ok⟩

theorem random_success :
    (𝔼 p : World, indicator (result A (environment a seed p)).isSome) -
      (limitedLoss N slack m n d L B + finiteLoss N s h) ≤
      𝔼 p : World, 𝔼 w, indicator (∃ g e, runBoth p w ticks = some (some g,some (some e))) := by
  rw [← sub_sub]
  exact (sub_le_sub (limited_success a seed A slack m n N d L B budget room) le_rfl).trans
    (random_mass a seed A slack m n N d L B s h budget room ticks enough)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
