import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RingTest

/-! # The sigma test at the shared sigma and delta block -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2
open FoldSegment Finset Fintype
open scoped BigOperators
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointBlockExposure (verified)
local notation "R" => NegaQ Q 64

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

open CheckpointSigmaBlock (absorbedOps rawInput)

def sigmaTest (p : World) (r : Submission a seed) (b : Block) :=
  let z := candidateStackRows s w (physicalStack a seed p r)
  ringDraw b ∈ sigmaBad z.1 z.2 1 C

def SigmaHit := Fires a seed A s (absorbedOps a seed) (sigmaTest a seed s w)

theorem sigma_rare (p : World) (r : Submission a seed) :
    (𝔼 b, indicator (sigmaTest a seed s w p r b)) ≤ ringFee := by
  let z := candidateStackRows s w (physicalStack a seed p r)
  exact ring_rare _ (sigma_bound z.1 z.2 1 C separated le_rfl)

theorem sigma_fires (p : World) (r : Submission a seed)
    (ok : result A (environment a seed p) = some r) (st : statement a seed r.1 = s)
    (bad : let J := table a seed (environment a seed p) r.1
           let t := view a seed (environment a seed p) r.1 r.2
           let k := Key.sigma (claims t)
           fails s w (stage J k) (J k)) :
    SigmaHit a seed A s w p := by
  obtain ⟨σ,_,_⟩ := ring_eq a seed p r
  have actual : (ch a seed (leafOracle a seed p) r.1).σ = CheckpointFinalEntry.decode
      (alphaWords (p (rawInput a seed r.1 p))) := (CheckpointSigmaBlock.file_challenges a seed r.1 p).1
  dsimp only [stage,fails] at bad
  rw [stack_eq a seed p r,σ,actual] at bad
  exact ⟨r,ok,st,bad⟩

theorem sigma_frozen : Frozen a seed A s (absorbedOps a seed) (sigmaTest a seed s w) := by
  intro x site p r q t u v agree b
  have here := u.first
  rw [← u.input] at here
  have one := (original_result a seed A p).symm.trans u.original
  have two := (original_result a seed A q).symm.trans v.original
  have key := CheckpointSigmaBlock.compatible_sigma a seed A p q r t site one two u.clean v.clean here agree
    (u.input.trans v.input.symm)
  obtain ⟨_,fresh,running⟩ := CheckpointRingCausal.compatible a seed .sigma r.1 t.1 key
  obtain ⟨got,ok⟩ := (CheckpointBlockExposure.verified_row a seed p A r).mp one
  obtain ⟨site',found,_,_,logged,_⟩ := CheckpointSigmaBlock.accepted_history a seed p A r got ok u.clean
  have eq : site' = site := RoK.SelectedCheckpoint.Result.found.inj (found.symm.trans here)
  subst site'
  obtain ⟨β,ρ,lam⟩ := CheckpointSigmaBlock.fields_of_prefix a seed r.1 t.1 p q key
    (fun e he => agree e (logged e he))
  simp only [sigmaTest,physicalStack,β,ρ,lam,fresh,running]

theorem sigma_rate (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ SigmaHit a seed A s w p)) ≤ N * blockFee N ringFee :=
  frozen_rate a seed A s (absorbedOps a seed) (sigmaTest a seed s w)
    (CheckpointSigmaBlock.query a seed) (sigma_frozen a seed A s w) ringFee (by unfold ringFee; positivity)
    (sigma_rare a seed s w) N budget room

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
