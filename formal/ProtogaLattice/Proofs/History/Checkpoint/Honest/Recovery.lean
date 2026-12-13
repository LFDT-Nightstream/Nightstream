import ProtogaLattice.Proofs.History.Checkpoint.Honest.Join
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Reference
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitOutput
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowPackets

/-! # Probability of exact recovery from the bounded on-demand sampler -/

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
open Rows.Sampler (compact reserve)
open Finset Fintype
attribute [local irreducible] Rows.run Rows.pick Rows.within result compact Finset.expect
variable (slack m n N d L : ℕ)

theorem evidence (p : World) (B : ℕ) (t : Word B) (e : ReturnProof a seed)
    (out : compact a seed A slack m n N d L p B t = some (some e)) :
    e = .inl (.inl (ps.run.w,ps.w)) := by
  obtain ⟨b,z,h⟩ := Rows.Sampler.compact_support a seed A slack m n N d L p B t _ out
  obtain ⟨k,hit,u,ok⟩ := Rows.Sampler.lift_report a seed A slack m n N d (p,b) L z e h
  unfold Rows.within at ok
  split at ok
  · rw [Rows.run_eq a seed A slack m n k (p,b) u hit] at ok
    obtain ⟨j,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨x,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨y,_,ok⟩ := Option.bind_eq_some_iff.mp ok
    exact join_value a seed ps x y e ok
  · cases ok

local notation "size" => reserve 16 (2^142) 3 (2^147)
local notation "device" => compact a seed A 16 (2^142) (2^142) (2^20) 3 (2^147)

theorem subtract_fee {x y z : ℝ} (h : x < y) (b : 1-x ≤ z) : 1-y < z := by linarith

attribute [local irreducible] Rows.Sampler.total reserve

theorem report_indicator {T : Type} (x : Option (Option T)) (v : T)
    (fixed : ∀ e, x = some (some e) → e = v) :
    indicator x.join.isSome = indicator (x = some (some v)) := by
  rcases x with _ | (_ | e)
  · simp [indicator]
  · simp [indicator]
  · rw [fixed e rfl]
    simp [indicator]

open CheckpointBlockWork (MixedBound)
open CheckpointBlockExposure (verified)
open Rows Rows.Sampler

theorem exact_lower (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - total N slack m n d L ≤ 𝔼 p : World, 𝔼 t,
      indicator (compact a seed A slack m n N d L p (reserve slack m d L) t =
        some (some (.inl (.inl (ps.run.w,ps.w))))) := by
  have bound := compact_success a seed A slack m n N d L budget room
  have acc : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) = 1 := by
    simp only [ok,indicator,ite_true,Fintype.expect_const]
  rw [acc] at bound
  refine bound.trans (le_of_eq (expect_congr rfl fun p _ => expect_congr rfl fun t _ => ?_))
  exact report_indicator _ _ (evidence a seed ps slack m n N d L p _ t)

theorem exact_mass (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 t,
      indicator (device p size t = some (some (.inl (.inl (ps.run.w,ps.w))))) := by
  exact subtract_fee Rows.Sampler.profile.2.1 (exact_lower a seed ps 16 (2^142) (2^142) (2^20) 3 (2^147)
    (profile_budget a seed ps) (by decide +kernel) ok)

set_option exponentiation.threshold 1024 in
theorem smaller_fee :
    total 135252 16 (2^23) (2^23) 3 (2^41) < 1/10 := by
  unfold Rows.Sampler.total
  norm_num [Rows.Sampler.fee,Lazy.gap,fuel,CheckpointPairFuel.limit,Rows.charge,cost,Rows.loss,replayLoss,siteFee,inflation,replayAtom,
    predictionFee,frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

theorem smaller_mass (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 t,
      indicator (compact a seed A 16 (2^23) (2^23) 135252 3 (2^41) p (reserve 16 (2^23) 3 (2^41)) t =
        some (some (.inl (.inl (ps.run.w,ps.w))))) :=
  subtract_fee smaller_fee (exact_lower a seed ps 16 (2^23) (2^23) 135252 3 (2^41)
    (calls a seed ps) (by decide +kernel) ok)

end ProtogaLattice.Exec.IVC.HistoryHonest
