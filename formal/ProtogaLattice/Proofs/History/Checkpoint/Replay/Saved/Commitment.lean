import ProtogaLattice.Proofs.History.Checkpoint.Replay.Digest.Projection
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Parent.Gate

/-! # Commitment of the computed fold on an eligible saved opening -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedCommitment
open scoped Matrix
open Protocols Protocols.IVC LaneCost AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation
  CheckpointSavedOpening CheckpointTargetCollision OracleComp OracleSpec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus HistoryChallengeSchedule.run

theorem zero_fresh (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (v : FramedStateHash.Running) (zero : f.fresh.1 = 0)
    (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v) :
    v.cm = f.running.cm := by
  rw [CheckpointSetupFold.compute,evalWithAnswerFn_bind,evalWithAnswerFn_bind,evalWithAnswerFn_map] at returned
  unfold CheckpointTargetFold.result at returned
  split at returned
  · rw [← Option.some.inj returned]
    funext i
    simp only [laneOut,withTab₂,execVerifier,pointFoldInput,fileStatement,Fin.sum_univ_one,zero,
      smul_zero,zero_add,add_zero]
  · contradiction

theorem eligible_commitment (k : KeyInput) (saved : Saved k) (p : Equiv.Perm Block)
    (v : FramedStateHash.Running)
    (source : saved.1.Extracted (k.app.relation (List.ofFn k.seed)) (.inl saved.2))
    (eligible : CheckpointParentGate.openingEligible k (CheckpointSavedSite.submission k saved))
    (returned : evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k (ofSaved k saved)) = some v) :
    (ofSaved k saved).folded.cm = v.cm := by
  have outer := (CheckpointAdaptiveRow.saved_opening k saved.1 saved.2.1 saved.2.2 source).1
  have inner := eligible.2.2.1
  let f := ofSaved k saved
  change k.lane.key *ᵥ saved.2.1 = f.running.cm at inner
  have zero : f.fresh.1 = 0 := eligible.2.1
  have out := zero_fresh k f p v zero returned
  change saved.1.running.cm = v.cm
  exact outer.symm.trans (inner.trans out.symm)
open CheckpointChainOrigin CheckpointPresetReturn CheckpointSetupProjection CheckpointRoundOrder Kind14History RoK PermQuery Finset
open scoped Classical BigOperators
local notation "Q" => Params.v1Modulus

def Mismatch {α : Type} (h : History) (z : Seed) (A : RoK.OracleComp (PermQuery Block) Block α)
    (p : Equiv.Perm Block) : Prop :=
  let table := known h (A.trace (answer p))
  ∃ a : Application, let k : KeyInput := ⟨z,a⟩
    (∀ e ∈ (Kind14RetryProgram.keyWords k).trace p, e ∈ table) ∧
    ∃ saved : Saved k, let f := ofSaved k saved
      saved.1.Extracted (k.app.relation (List.ofFn z)) (.inl saved.2) ∧
      CheckpointParentGate.openingEligible k (CheckpointSavedSite.submission k saved) ∧
      (∀ e ∈ foldTrace k f (roundSuffix k f) p, e ∈ table) ∧
      ∃ v, evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
        (∀ e ∈ (CheckpointTargetCheck.digest f.folded).trace p, e ∈ table) ∧
        (∀ e ∈ (CheckpointTargetCheck.digest v).trace p, e ∈ table) ∧
        (CheckpointTargetCheck.digest f.folded).run p = (CheckpointTargetCheck.digest v).run p ∧ f.folded ≠ v

theorem rate {α : Type} (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → RoK.OracleComp (PermQuery Block) Block α) (n : ℕ) (budget : ∀ z, (A z).QueryBound n)
    (room : (dom h).card + n < Q^16) :
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ Mismatch h z (A z) p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ ((P : ℚ)/2^256 +
      (permEscapeSum (fun k => (2*k+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) +
      (P^2 : ℕ) * ((n.choose 2 : ℚ) * ((Q^14 : ℕ) / ((Q^16-P-n : ℕ) : ℚ))^2)) +
      permEscapeSum (fun k => (3*k+1+1)*Q^12) M P n := by
  refine le_trans ?_ (CheckpointDigestProjection.equal_cm_rate h ref consistent A n budget room)
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,a,setup,saved,src,eligible,fold,v,out,ul,vl,eq,diff⟩ := (mem_filter.mp hp).2
  let k : KeyInput := ⟨z,a⟩
  exact mem_filter.mpr ⟨mem_univ _,agree,a,setup,ofSaved k saved,fold,v,out,ul,vl,eq,
    eligible_commitment k saved p v src eligible out,diff⟩
end ProtogaLattice.Exec.IVC.CheckpointSavedCommitment
