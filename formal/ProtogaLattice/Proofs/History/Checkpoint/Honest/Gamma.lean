import ProtogaLattice.Proofs.History.Checkpoint.Honest.Recovery
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaBudget

/-! # Common original permutation for two separate honest recovery procedures -/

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
open Rows.Sampler (compact reserve)
open CheckpointGamma (E)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open Restoration (edit)
attribute [local irreducible] result Finset.expect compact reserve Restoration.program

set_option maxHeartbeats 1000000 in
theorem changed (n : ℕ) (p : World) (t : Retry.Tape E n) (g : E)
    (hit : ((Restoration.program a seed A n t).run p).1 = some g) :
    ∃ r, result A (environment a seed p) = some r ∧
      let q := edit (rawInput a seed r.1 p) p g
      ∃ s, result A (environment a seed q) = some s ∧
        statement a seed r.1 = statement a seed s.1 ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) := by
  obtain ⟨r,hr,_,s,hs,_,_,_,_,h,_⟩ := Restoration.program_return a seed A n p t g hit
  refine ⟨r,hr,s,hs,?_,h⟩
  unfold result at hr hs
  exact same_statement a seed ps (environment a seed p)
    (environment a seed (edit (rawInput a seed r.1 p) p g)) r s hr hs

theorem intersection {X Y Z : Type} [Fintype X] [Nonempty X] [Fintype Y] [Nonempty Y]
    [Fintype Z] [Nonempty Z] (f : X → Y → Prop) (g : X → Z → Prop) :
    (𝔼 x, 𝔼 y, indicator (f x y)) + (𝔼 x, 𝔼 z, indicator (g x z)) ≤
      1 + 𝔼 x, 𝔼 y, 𝔼 z, indicator (f x y ∧ g x z) := by
  rw [← expect_add_distrib,← Fintype.expect_const (ι := X) (1:ℝ),← expect_add_distrib]
  refine expect_le_expect fun x _ => ?_
  rw [← Fintype.expect_const (ι := Y) (𝔼 z, indicator (g x z)),← expect_add_distrib,
    ← Fintype.expect_const (ι := Y) (1:ℝ),← expect_add_distrib]
  refine expect_le_expect fun y _ => ?_
  rw [← Fintype.expect_const (ι := Z) (indicator (f x y)),← expect_add_distrib,
    ← Fintype.expect_const (ι := Z) (1:ℝ),← expect_add_distrib]
  refine expect_le_expect fun z _ => ?_
  by_cases h : f x y <;> by_cases k : g x z <;> norm_num [indicator,h,k]

local notation "size" => reserve 16 (2^142) 3 (2^147)
local notation "device" => compact a seed A 16 (2^142) (2^142) (2^20) 3 (2^147)
local notation "restore" => Restoration.program a seed A (2^142)

open Rows Rows.Sampler in
set_option exponentiation.threshold 1024 in
theorem joint_fee :
    Rows.Sampler.total (2^20) 16 (2^142) (2^142) 3 (2^147) +
      Restoration.gammaLoss (2^20) (2^142) < 1/2^100 := by
  unfold Rows.Sampler.total
  norm_num [Restoration.gammaLoss,Rows.Sampler.fee,Lazy.gap,fuel,CheckpointPairFuel.limit,
    Rows.charge,cost,Rows.loss,replayLoss,siteFee,inflation,replayAtom,
    predictionFee,frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,replayCalls,replayDraws,Params.v1Modulus_eq]

theorem combine {x y z l k : ℝ} (hx : 1 - k ≤ x)
    (hy : 1 ≤ y + l) (hl : k + l < 1/2^100) (h : x + y ≤ 1 + z) : 1 - 1/2^100 < z := by
  linarith

attribute [local irreducible] Rows.Sampler.total Restoration.gammaLoss

theorem joint (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (device p size b = some (some (.inl (.inl (ps.run.w,ps.w)))) ∧
        (((restore) t).run p).1.isSome) := by
  have r := Restoration.success_mass a seed A (2^142) (2^20) (profile_budget a seed ps) (by decide +kernel)
  have acc : (𝔼 p : World, indicator (result A (environment a seed p)).isSome) = 1 := by
    simp only [ok,indicator,ite_true,Fintype.expect_const]
  rw [acc] at r
  have pair := exact_lower a seed ps 16 (2^142) (2^142) (2^20) 3 (2^147)
    (profile_budget a seed ps) (by decide +kernel) ok
  exact combine pair r joint_fee
    (intersection (fun p b => device p size b = some (some (.inl (.inl (ps.run.w,ps.w)))))
      (fun p t => (((restore) t).run p).1.isSome))

open Kind14Verifier (reference)
variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus)

theorem first_exact :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w))))) :=
  HistoryHonest.exact_mass reference (List.ofFn salt) (initialState salt x) (HistoryHonest.first_accept salt x)

theorem first_smaller :
    1 - (1:ℝ)/10 < 𝔼 p : World, 𝔼 b,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^23) (2^23)
        135252 3 (2^41) p (reserve 16 (2^23) 3 (2^41)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w))))) :=
  HistoryHonest.smaller_mass reference (List.ofFn salt) (initialState salt x) (HistoryHonest.first_accept salt x)

theorem first_joint :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b, 𝔼 t,
      indicator (compact reference (List.ofFn salt) (referenceProducer salt x) 16 (2^142) (2^142)
        (2^20) 3 (2^147) p (reserve 16 (2^142) 3 (2^147)) b =
          some (some (.inl (.inl ((initialState salt x).run.w,(initialState salt x).w)))) ∧
        (((Restoration.program reference (List.ofFn salt) (referenceProducer salt x) (2^142)) t).run p).1.isSome) :=
  HistoryHonest.joint reference (List.ofFn salt) (initialState salt x) (HistoryHonest.first_accept salt x)

end ProtogaLattice.Exec.IVC.HistoryHonest
