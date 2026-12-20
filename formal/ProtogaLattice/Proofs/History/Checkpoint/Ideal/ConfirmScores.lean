import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportScores

/-! # The confirmed report rule and its deterministic recovery from the bounded observation -/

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

noncomputable def takeReport (slack m n N d L B s h ticks : ℕ)
    (a : Application) (seed : List UInt8) (A : Producer a seed) (p : World)
    (w : Word (randomWidth B s h)) :=
  (confirmedRun a seed A slack m n N d L B s h p w ticks).join.map Prod.snd

variable {b : ℕ} (F : Family b) (slack m n N d L B s h ticks : ℕ)
local notation "width" => randomWidth B s h
local notation "observer" => watchConfirmed F slack m n N d L B s h
local notation "selector" => takeReport slack m n N d L B s h ticks
local notation "reports" => entriesOf F selector
attribute [local irreducible] result confirmedRun digestBits Finset.expect

noncomputable def openings : ℝ :=
  average F fun a seed A => confirmedRate a seed A slack m n N d L B s h ticks
    (fun r e => Opens r (witnesses e))

theorem report_valid (a : Application) (seed : List UInt8) (A : Producer a seed)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (p : World) (w : Word width) :
    FromRow (result A (environment a seed p)) (selector a seed A p w) := by
  intro e hit
  rw [takeReport] at hit
  obtain ⟨⟨g,u⟩,got,eq⟩ := Option.map_eq_some_iff.mp hit
  change u = e at eq
  subst u
  obtain ⟨r,ok,_,proof,_⟩ := Rows.Sampler.confirmed_return a seed A
    slack m n N d L B s h budget p w ticks g e (Option.join_eq_some_iff.mp got)
  exact ⟨r,ok,proof⟩

theorem recovered (budget : Guarded F N) (enough : confirmedLimit N n L B s h ≤ ticks) :
    packed ∘ reports = (fun xs => ((recover F slack m n N d L B s h ticks xs).map
      (packed ∘ asEntry)).getD []) ∘ observed observer := by
  funext x
  rw [Function.comp_apply,Function.comp_apply,reconstruct F slack m n N d L B s h ticks budget enough]
  rfl

theorem confirmed_scores (budget : Guarded F N) :
    let K := takeReport slack m n N d L B s h ticks
    kernelOf F K = scoreBits F (randomWidth B s h) (vector ∘ entriesOf F K) VectorWin ∧
      digestOf F K = scoreBits F (randomWidth B s h) (digest ∘ entriesOf F K) DigestWin :=
  ⟨Confirmed.vector_score F _,Confirmed.digest_score F _ (fun z t p w =>
    Confirmed.report_valid slack m n N d L B s h ticks _ _ _ (budget z t) p w)⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Confirmed
