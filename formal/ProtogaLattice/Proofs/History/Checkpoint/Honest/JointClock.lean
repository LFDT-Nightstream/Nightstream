import ProtogaLattice.Proofs.History.Checkpoint.Honest.GammaLoss
import ProtogaLattice.Proofs.History.Checkpoint.Honest.Clock
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.JointClock

/-! # One sampler word and one deterministic gamma replay for a chosen reference fold -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open CheckpointPairFuel (limit)

set_option exponentiation.threshold 1024 in
theorem shift_threshold :
    siteLoss 1 135252 16 (2^25) (2^25) 1 (2^26) (2^34) 1 +
      HistoryHonest.shiftLoss 135252 < 17/200 ∧
    siteLoss 1 135252 16 (2^142) (2^142) 3 (2^124) (2^132) 1 +
      HistoryHonest.shiftLoss 135252 < 1/2^100 := by
  norm_num [siteLoss,siteQueries,siteBits,pricedMean,siteReads,HistoryHonest.shiftLoss,
    Restoration.entryLoss,fee,Lazy.gap,fuel,limit,loss,replayLoss,siteFee,inflation,replayAtom,
    predictionFee,frontFee,remainingFee,blockFee,ringFee,CheckpointBlockChosen.capacityLoss,
    CheckpointInitialAverage.capLoss,Params.v1Modulus_eq]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler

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
open Rows.Sampler (compact jointRun jointLimit siteLoss)
open Kind14Verifier (reference)
open CheckpointInitialBlock (rawInput)
open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)
open CheckpointGamma (E)
attribute [local irreducible] result Finset.expect compact Restoration.step jointRun siteLoss shiftLoss

theorem step_changed (p : World) (g : E) (hit : ((Restoration.step a seed A).run p).1 = some g) :
    ∃ r, result A (environment a seed p) = some r ∧
      let q := Restoration.edit (rawInput a seed r.1 p) p g
      ∃ s, result A (environment a seed q) = some s ∧
        statement a seed r.1 = statement a seed s.1 ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) := by
  have eq := congrArg Prod.fst (Restoration.step_view a seed A p)
  dsimp only at eq
  rw [eq] at hit
  exact changed a seed ps 1 p _ g hit

theorem fst_of_cutoff {X Y : Type} {x u : X} {y v : Y} {i j : ℕ}
    (hit : (if i ≤ j then some (x,y) else none) = some (u,v)) : x = u := by
  split at hit
  · exact congrArg Prod.fst (Option.some.inj hit)
  · contradiction

theorem joint_changed (slack m n d L : ℕ) (p : World) (B : ℕ) (b : Word B) (ticks : ℕ) (g : E)
    (out : Option (Option (ReturnProof a seed)))
    (hit : jointRun a seed A slack m n 135252 d L p B b ticks = some (some g,out)) :
    ∃ r, result A (environment a seed p) = some r ∧
      let q := Restoration.edit (rawInput a seed r.1 p) p g
      ∃ s, result A (environment a seed q) = some s ∧
        statement a seed r.1 = statement a seed s.1 ∧
        (let c := ch a seed (leafOracle a seed p) r.1
         let d := ch a seed (leafOracle a seed q) s.1
         d.α = c.α ∧ d.βlo = c.βlo ∧ d.γ = g ∧ c.γ ≠ g) := by
  obtain ⟨u,_,eq⟩ := Rows.Sampler.joint_cutoff a seed A slack m n 135252 d L p B b (calls a seed ps)
  rw [eq] at hit
  exact step_changed a seed ps p g (fst_of_cutoff hit)

theorem joint_event {X Y : Type} (x : Option X) (y z : Y) :
    (∃ g, some (x,y) = some (some g,z)) ↔ y = z ∧ x.isSome = true := by
  simp only [Option.some.injEq,Prod.mk.injEq,exists_and_right,Option.isSome_iff_exists]
  exact and_comm

theorem joint_recovery (m n d L B ticks : ℕ) (δ : ℝ)
    (enough : jointLimit 135252 n L B ≤ ticks)
    (price : siteLoss 1 135252 16 m n d L B 1 + shiftLoss 135252 < δ)
    (ok : ∀ p : World, (result A (environment a seed p)).isSome = true) :
    1 - δ < 𝔼 p : World, 𝔼 b,
      indicator (∃ g, jointRun a seed A 16 m n 135252 d L p B b ticks =
        some (some g,some (some (.inl (.inl (ps.run.w,ps.w)))))) := by
  have guard := calls a seed ps
  have room : 135252 < Params.v1Modulus^5 := by decide +kernel
  have pair := pair_of_report a seed ps m n L B _ (Rows.Sampler.site_success a seed A 16 m n 135252 d
    guard room 1 (final_draws a seed ps m 135252 guard room) 1 (support_one a seed ps 16 m) L B) ok
  have meet := intersection
    (fun p : World => fun b => compact a seed A 16 m n 135252 d L p B b =
      some (some (.inl (.inl (ps.run.w,ps.w)))))
    (fun p (_ : Unit) => ((Restoration.step a seed A).run p).1.isSome = true)
  simp only [Fintype.expect_const] at meet
  simp only [fun p b => Rows.Sampler.joint_exact a seed A 16 m n 135252 d L p B b guard ticks enough,
    joint_event]
  exact joint_limit pair (shift_success a seed ps 135252 guard room ok) price meet

variable (salt : Fin 32 → UInt8) (x : Fin 4 → Fin Params.v1Modulus) (i : ℕ) (hi : i < 64)
local notation "s" => List.ofFn salt
local notation "state" => stateAfter salt x i
local notation "actor" => producer reference s state
include hi

theorem shift_single :
    1 - (17:ℝ)/200 < 𝔼 p : World, 𝔼 b,
      indicator (∃ g, jointRun reference s actor 16 (2^25) (2^25) 135252 1 (2^26) p (2^34) b 172538044926 =
        some (some g,some (some (.inl (.inl ((state).run.w,(state).w)))))) :=
  joint_recovery reference s state (2^25) (2^25) 1 (2^26) (2^34) 172538044926 _
    (by decide +kernel) Rows.Sampler.shift_threshold.1 (selected_accept salt x i hi)

theorem shift_short :
    1 - (1:ℝ)/2^100 < 𝔼 p : World, 𝔼 b,
      indicator (∃ g, jointRun reference s actor 16 (2^142) (2^142) 135252 3 (2^124) p (2^132) b (2^143) =
        some (some g,some (some (.inl (.inl ((state).run.w,(state).w)))))) :=
  joint_recovery reference s state (2^142) (2^142) 3 (2^124) (2^132) (2^143) _
    (by decide +kernel) Rows.Sampler.shift_threshold.2 (selected_accept salt x i hi)

end ProtogaLattice.Exec.IVC.HistoryHonest
