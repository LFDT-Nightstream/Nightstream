import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SharedFold

/-! # Disjoint stage keys for accepted rows with different fold counts -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Fin 64 → Producer a seed)

def IndexedRows := ∀ i p r, result (A i) (environment a seed p) = some r →
  ¬escape a seed (A i) p → r.1.folds = i.val

variable (ops : File a seed → Exec.Transcript)
local notation "keys" => fun i => stageKeys a seed (A i) ops
noncomputable def sharedKeys (p : World) := univ.biUnion fun i => (keys) i p

def StageBudget (N : ℕ) : Prop :=
  ∀ op, EligibleSite a seed op → (𝔼 p, ((sharedKeys a seed A op p).card : ℝ)) ≤ N

theorem stage_disjoint (indexed : IndexedRows a seed A) (site : EligibleSite a seed ops)
    (p : World) (i j : Fin 64) (ne : i ≠ j) :
    Disjoint ((keys) i p) ((keys) j p) := by
  refine Finset.disjoint_left.mpr ?_
  intro key first second
  obtain ⟨w,r,yes,clean,left⟩ := (mem_filter.mp first).2
  obtain ⟨v,t,ok,other,right⟩ := (mem_filter.mp second).2
  have same := shared_fold a seed ops site (A i) (A j) w v r t yes ok clean other (left.trans right.symm)
  exact ne (Fin.ext ((indexed i w r yes clean).symm.trans (same.trans (indexed j v t ok other))))

theorem stage_total (indexed : IndexedRows a seed A) (site : EligibleSite a seed ops) :
    (∑ i, stageMean a seed (A i) ops) = 𝔼 p, ((sharedKeys a seed A ops p).card : ℝ) := by
  unfold stageMean
  rw [← expect_sum_comm]
  apply expect_congr rfl
  intro p _
  unfold sharedKeys
  rw [card_biUnion (fun i _ j _ ne => stage_disjoint a seed A ops indexed site p i j ne),Nat.cast_sum]

theorem shared_stage (indexed : IndexedRows a seed A) (site : EligibleSite a seed ops)
    {N : ℕ} (cover : StageBudget a seed A N) {rate : ℝ} (pos : 0 ≤ rate)
    (pay : Fin 64 → ℝ) (one : ∀ i, pay i ≤ stageMean a seed (A i) ops * rate) :
    (∑ i, pay i) ≤ N * rate := by
  refine (sum_le_sum (s := univ) (fun i _ => one i)).trans ?_
  rw [← sum_mul,stage_total a seed A ops indexed site]
  exact mul_le_mul_of_nonneg_right (cover ops site) pos

theorem union_cover {X I : Type} [Fintype I] (f g : I → Finset X)
    (covers : ∀ i, f i ⊆ g i) : univ.biUnion f ⊆ univ.biUnion g := by
  intro x mem
  obtain ⟨i,ok,seen⟩ := mem_biUnion.mp mem
  exact mem_biUnion.mpr ⟨i,ok,covers i seen⟩

theorem cover_visits (N : ℕ)
    (size : ∀ p, (univ.biUnion fun i => visitSet a seed (A i) p).card ≤ N) :
    StageBudget a seed A N := by
  intro op _
  apply expect_le univ_nonempty
  intro p _
  apply Nat.cast_le.mpr
  refine le_trans (card_le_card ?_) (size p)
  exact union_cover (fun i => stageKeys a seed (A i) op p) _ (fun _ => filter_subset _ _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
