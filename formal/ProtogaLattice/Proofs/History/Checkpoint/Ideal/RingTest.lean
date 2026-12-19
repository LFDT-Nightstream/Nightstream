import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FixedTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Residual
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Ring

/-! # Ring challenges read from the first five words of a shared block -/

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

noncomputable def ringFee : ℝ := (1+1/2^171)/5^64

noncomputable def ringDraw (b : Block) := RqC.toRq (CheckpointFinalEntry.decode (alphaWords b))

theorem ring_rare (bad : Finset R) (small : bad.card ≤ 1) :
    (𝔼 b, indicator (ringDraw b ∈ bad)) ≤ ringFee := by
  let score (x : CheckpointFinalEntry.Words) := indicator ((CheckpointFinalEntry.decode x).toRq ∈ bad)
  rw [show (𝔼 b, indicator (ringDraw b ∈ bad)) = _ from CheckpointPairRing.words_mean score]
  by_cases hit : ∃ x, (CheckpointFinalEntry.decode x).toRq ∈ bad
  · obtain ⟨x,hx⟩ := hit
    refine le_trans ?_ (CheckpointFinalEntry.atom x)
    refine expect_le_expect fun y _ => ?_
    unfold score indicator
    split
    next hy =>
      have eq := RqC.toRq_injective (Finset.card_le_one.mp small _ hy _ hx)
      rw [ite_eq_left eq]
    next => split <;> norm_num
  · refine expect_le univ_nonempty fun y _ => ?_
    have no : (CheckpointFinalEntry.decode y).toRq ∉ bad := fun h => hit ⟨y,h⟩
    simp only [score,indicator,ite_eq_right no]
    unfold ringFee
    positivity

variable (a : Application) (seed : List UInt8) (p : World) (r : Submission a seed)

noncomputable def physicalStack : Stacked :=
  let c := ch a seed (leafOracle a seed p) r.1
  ⟨c.βlo,c.ρ,c.lam,fun i => (r.1.proof.Y1 i).toRq,fun i => (r.1.proof.Y0 i).toRq⟩

theorem stack_eq :
    let J := table a seed (environment a seed p) r.1
    let t := view a seed (environment a seed p) r.1 r.2
    stack J (claims t) = physicalStack a seed p r := by
  intro J t
  let c := ch a seed (leafOracle a seed p) r.1
  have h := path_view a seed (environment a seed p) r.1 r.2
  have lo : low (J .running) = c.βlo := congrArg (fun z => z.1.1.1.2.1) h
  have pts : point J t.rounds = c.ρ := congrArg (fun z => z.1.1.1.2.2.2) h
  have mx : mix (J (.mix (claims t).reads)) = c.lam := congrArg (fun z => z.1.1.2) h
  unfold stack
  rw [lo,mx]
  change Stacked.mk c.βlo (point J t.rounds) c.lam _ _ = _
  rw [pts]
  rfl

theorem ring_eq :
    let J := table a seed (environment a seed p) r.1
    let t := view a seed (environment a seed p) r.1 r.2
    let c := ch a seed (leafOracle a seed p) r.1
    ringValue (J (.sigma (claims t))) = c.σ.toRq ∧
      ringValue (J (.delta (claims t))) = c.δ.toRq ∧
      ringValue (J (.alpha (claims t) t.foldCoefficients)) = c.αF.toRq := by
  have h := path_view a seed (environment a seed p) r.1 r.2
  exact ⟨congrArg (fun z => z.1.2) h,congrArg (fun z => z.2.1) h,congrArg (fun z => z.2.2.1) h⟩

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
