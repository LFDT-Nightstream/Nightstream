import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitProfile
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Depth

/-! # A single chosen reference fold under a binding bit limit and separate gamma retries -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
open Finset Fintype
open Rows.Sampler (compact limitedLoss)
open Kind14Verifier (reference)
attribute [local irreducible] result Finset.expect compact Restoration.program limitedLoss Restoration.gammaLoss

theorem joint_limit {x y z k l δ : ℝ} (hx : 1 - k ≤ x) (hy : 1 ≤ y + l)
    (hl : k+l < δ) (h : x + y ≤ 1 + z) : 1 - δ < z := by linarith

theorem pair_of_report {d : ℕ} (m n L B : ℕ) (ε : ℝ)
    (bound : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) - ε ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A 16 m n 135252 d L p B b).join.isSome)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - ε ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A 16 m n 135252 d L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w))))) := by
  have acc : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) = 1 := by
    simp only [ok,indicator,ite_true,Fintype.expect_const]
  rw [acc] at bound
  refine bound.trans (le_of_eq (expect_congr rfl fun p _ => expect_congr rfl fun b _ => ?_))
  exact report_indicator _ _ (evidence a seed ps 16 m n 135252 d L p B b)

theorem joint_of_pair {d : ℕ} (m n L B : ℕ) (ε δ : ℝ)
    (pair : 1 - ε ≤ 𝔼 p : World, 𝔼 b, indicator (compact a seed A 16 m n 135252 d L p B b =
      some (some (.inl (.inl (ps.run.w,ps.w))))))
    (price : ε + Restoration.gammaLoss 135252 n < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact a seed A 16 m n 135252 d L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w)))) ∧
        ((Restoration.program a seed A n t).run p).1.isSome) := by
  have r := Restoration.success_mass a seed A n 135252 (calls a seed ps) (by decide +kernel)
  have acc : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) = 1 := by
    simp only [ok,indicator,ite_true,Fintype.expect_const]
  rw [acc] at r
  exact joint_limit pair r price
    (intersection (fun p b => compact a seed A 16 m n 135252 d L p B b =
      some (some (.inl (.inl (ps.run.w,ps.w)))))
      (fun p t => ((Restoration.program a seed A n t).run p).1.isSome))

theorem limited_pair (m n L B : ℕ) (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - limitedLoss 135252 16 m n 3 L B ≤
      𝔼 p : World, 𝔼 b, indicator (compact a seed A 16 m n 135252 3 L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w))))) :=
  pair_of_report a seed ps m n L B _ (Rows.Sampler.limited_success a seed A 16 m n 135252 3 L B
    (calls a seed ps) (by decide +kernel)) ok

theorem limited_joint (m n L B : ℕ) (δ : ℝ)
    (price : limitedLoss 135252 16 m n 3 L B + Restoration.gammaLoss 135252 n < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact a seed A 16 m n 135252 3 L p B b =
        some (some (.inl (.inl (ps.run.w,ps.w)))) ∧
        ((Restoration.program a seed A n t).run p).1.isSome) :=
  joint_of_pair a seed ps m n L B _ δ (limited_pair a seed ps m n L B ok) price ok

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem selected_accept (p : World) :
    (result actor (environment reference s p)).isSome = true := by
  rw [result_eq reference s _ x (i+1) (after_honest salt x i hi) (by omega) hi]
  rfl

theorem selected_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^142) (2^142) 135252 3 (2^147) p (2^148) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^142) t).run p).1.isSome) :=
  limited_joint reference s state (2^142) (2^142) (2^147) (2^148) _
    Rows.Sampler.reference_threshold.1 (selected_accept salt x i hi)

theorem selected_small :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference s actor 16 (2^25) (2^25) 135252 3 (2^44) p (2^51) b =
        some (some (.inl (.inl ((state).run.w,(state).w)))) ∧
        ((Restoration.program reference s actor (2^25) t).run p).1.isSome) :=
  limited_joint reference s state (2^25) (2^25) (2^44) (2^51) _
    Rows.Sampler.reference_threshold.2 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
