import ProtogaLattice.Proofs.History.Checkpoint.Ideal.FixedTest
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Residual
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Block

/-! # The sum-check input at the first visit to each round block -/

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

open CheckpointPermutation
open CheckpointBlockChosen (World Producer)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundBlock (absorbedOps rawInput)
open CheckpointRoundCausal (ch)
open RoK.SelectedCheckpoint

theorem same_round (J K : Answers) {n : ℕ} (p q : Past n)
    (g f : Fin n → Polynomial E) (j : Fin n) (pre : prior J p = prior K q)
    (rows : ∀ i ≤ j, g i = f i)
    (points : ∀ i < j, scalar (J (rounds p g i)) = scalar (K (rounds q f i))) :
    stage J (rounds p g j) = stage K (rounds q f j) := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    cases j using Fin.cases with
    | zero => simp only [rounds,Fin.cons_zero,stage,pre,rows 0 le_rfl]
    | succ j =>
      simp only [rounds,Fin.cons_succ]
      apply ih
      · have first := points 0 (Nat.zero_lt_succ j.val)
        simp only [rounds,Fin.cons_zero] at first
        rw [prior,prior,pre,first,rows 0 (Fin.zero_le _)]
      · exact fun i hi => rows i.succ (Nat.succ_le_succ hi)
      · intro i hi
        simpa only [rounds,Fin.cons_succ] using points i.succ (Nat.succ_lt_succ hi)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (j : Fin 25)

noncomputable def roundKey (p : World) (r : Submission a seed) :=
  rounds .start (view a seed (environment a seed p) r.1 r.2).rounds j

noncomputable def roundInput (p : World) (r : Submission a seed) :=
  stage (table a seed (environment a seed p) r.1) (roundKey a seed j p r)

theorem round_point (p : World) (r : Submission a seed) :
    scalar (table a seed (environment a seed p) r.1 (roundKey a seed j p r)) =
      (ch a seed (leafOracle a seed p) r.1).ρ j :=
  congrArg (fun z => z.1.1.1.2.2.2 j) (path_view a seed (environment a seed p) r.1 r.2)

theorem round_prefix (x : Block) (site : Site Block (Option (Submission a seed)))
    (p : World) (r : Submission a seed) (q : World) (t : Submission a seed)
    (u : Visit a seed A s (absorbedOps a seed j) x site p r)
    (v : Visit a seed A s (absorbedOps a seed j) x site q t)
    (agree : RoK.Agrees q site.before) :
    roundInput a seed j p r = roundInput a seed j q t := by
  have here := u.first
  rw [← u.input] at here
  obtain ⟨ops,α,β,γ,earlier,_⟩ := CheckpointRoundBlock.matching a seed j A p q r t site
    ((original_result a seed A p).symm.trans u.original)
    ((original_result a seed A q).symm.trans v.original)
    u.clean v.clean here agree (u.input.trans v.input.symm)
  have key : CheckpointRound.addr a seed r.1 j = CheckpointRound.addr a seed t.1 j := by
    rw [CheckpointRoundBlock.at_address,CheckpointRoundBlock.at_address,ops]
  have run : r.1.running = t.1.running := congrArg (fun z : Statement seed => z.2.running)
    (u.selected.trans v.selected.symm)
  apply same_round
  · let front (z : Path) := Prior.start z.1.1.1.1 z.1.1.1.2.1 z.1.1.1.2.2.1
    refine (congrArg front (leaf_eq a seed (environment a seed p) r.1)).trans
      (Eq.trans ?_ (congrArg front (leaf_eq a seed (environment a seed q) t.1)).symm)
    exact (congrArg (fun z => Prior.start z _ _) α).trans (congrArg₂ (Prior.start _) β γ)
  · intro i hi
    have rows := CheckpointRound.typed_messages a seed r.1 t.1 j key
    change (CheckpointRoundCausal.polynomial a seed (leafOracle a seed p) r.1 i) =
      (CheckpointRoundCausal.polynomial a seed (leafOracle a seed q) t.1 i)
    simp only [CheckpointRoundCausal.polynomial,laneRoundPolys,roundPolys,run,β,γ,rows i hi]
    apply congrArg (fun c => (roundPoly (t.1.proof.msgs i) c).toPoly)
    apply CheckpointRoundCausal.claim_prefix
    intro k lt
    exact ⟨rows k (le_trans (Fin.le_of_lt lt) hi),earlier k (lt_of_lt_of_le lt hi)⟩
  · intro i hi
    exact (round_point a seed i p r).trans ((earlier i hi).trans (round_point a seed i q t).symm)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
