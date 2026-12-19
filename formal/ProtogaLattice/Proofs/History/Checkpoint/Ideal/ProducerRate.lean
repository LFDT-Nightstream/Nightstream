import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ProducerFork

/-! # Joint false-file loss with adaptive resubmission under the replay permutation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Responsive
open Protocols.IVC AdaptiveFoldGame LaneCost CheckpointBlockWork CheckpointVerifierBudget
  Finset Fintype
open CheckpointBlockChosen (World)
open Kind14History (Seed)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] drive Lost Reports Failed
set_option maxRecDepth 4096

open CheckpointChosenApplication (Raw replay_bound)
open Kind14Arguments (Arguments)
local notation "fixed" => CheckpointDeployedWorld.world

noncomputable def score (f : KeyInput → Submit → ℝ) (z : Seed) (D : Raw) : ℝ :=
  if Kind14Work.falseFile (List.ofFn z) (D.run fixed) then
    match Kind14Arguments.encoding.decode (D.run fixed) with
    | none => 0
    | some v => match v.check with
      | none => 0
      | some s => f (s.key z) (CheckpointChosenApplication.replay D v)
  else 0

noncomputable def awards (key : KeyInput) (B : Submit) := pinnedRate (Reports key long B)

noncomputable def dropped (key : KeyInput) (B : Submit) :=
  pinnedRate (Lost key long (root key B))

noncomputable def uniformDrop (key : KeyInput) (B : Submit) :=
  idealRate (Lost key long (root key B))

def Inert (D : Raw) :=
  ∀ v : Arguments, Kind14Arguments.encoding.decode (D.run fixed) = some v → ¬ Fork D v

noncomputable def blocked (z : Seed) (D : Raw) :=
  indicator (Kind14Work.falseFile (List.ofFn z) (D.run fixed) ∧ Inert D)

noncomputable def win (z : Seed) (D : Raw) :=
  indicator (Kind14Work.falseFile (List.ofFn z) (D.run fixed))

attribute [local irreducible] idealRate pinnedRate awards dropped uniformDrop

private theorem on_false (key : KeyInput) (B : Submit)
    (bad : FalseSubmission key (input key B fixed)) (calls : MixedBound B 853654) :
    1 ≤ awards key B + dropped key B ∧ uniformDrop key B ≤ 1/2^100 := by
  refine ⟨?_,by unfold uniformDrop; exact (long_loss key B calls).le⟩
  have h := false_pinned key long B
  have eq : pinnedRate (FalseLoss key long B) = dropped key B := by
    simp only [pinnedRate,FalseLoss,bad,true_and,dropped]
  rwa [indicator,ite_eq_left bad,eq,← awards] at h

variable (z : Seed) (D : Raw)

theorem row (calls : D.QueryBound 853654) :
    win z D ≤ score awards z D + score dropped z D ∧
    score uniformDrop z D ≤ 1/2^100 * win z D ∧
    blocked z D ≤ score dropped z D := by
  by_cases bad : Kind14Work.falseFile (List.ofFn z) (D.run fixed)
  swap
  · simp only [win,score,blocked,indicator,bad,false_and,ite_false,add_zero,mul_zero,le_refl,and_self]
  have witness := bad
  obtain ⟨k,s,salt,decoded,_⟩ := witness
  cases List.ofFn_injective salt
  obtain ⟨v,encoded,checked⟩ := (Kind14Arguments.decode_iff ..).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).mpr encoded
  let B := CheckpointChosenApplication.replay D v
  have falseInput := (selected_false D v z s read checked).mp bad
  have pair := on_false (s.key z) B falseInput (replay_bound D v _ calls)
  simp only [score,win,blocked,indicator,bad,read,checked,ite_true,mul_one,true_and]
  refine ⟨pair.1,pair.2,?_⟩
  by_cases inert : Inert D
  · rw [ite_eq_left inert]
    have silent : awards (s.key z) B = 0 := by
      unfold awards
      exact (silent_rates _ _ _ (stationary D v _ (not_not.mp (fun h => inert v read ((fork_iff D v).mpr h))))).2
    have h := pair.1
    rwa [silent,zero_add] at h
  · rw [ite_eq_right inert]
    unfold dropped pinnedRate
    apply expect_nonneg
    intro t _
    unfold indicator
    split <;> norm_num

open Kind14Work.Producer (original_eq original_bound no_queries)

variable {bits : ℕ → ℕ} (A : Run bits) (q : ℕ)

noncomputable def mean (f : Seed → Raw → ℝ) :=
  𝔼 u : Seed, 𝔼 t : CheckpointChosenTape.Tape bits, f u (Kind14Work.Producer.original A q u t)

noncomputable def gap := mean A q (score dropped) - mean A q (score uniformDrop)

local notation "hit" => (evidenceChance 32 (Kind14Work.Producer.execute A q fixed) Kind14Work.falseFile : ℝ)

theorem average_win : mean A q win = hit := by
  rw [CheckpointChosenTape.average,mean,expect_comm]
  simp only [CheckpointChosenTape.mass,win,indicator,original_eq]
  rfl

theorem mean_le {f g : Seed → Raw → ℝ}
    (le : ∀ u (R : Raw), R.QueryBound q → f u R ≤ g u R) :
    mean A q f ≤ mean A q g :=
  expect_le_expect fun u _ => expect_le_expect fun t _ =>
    le u _ (original_bound A q u t)

attribute [local irreducible] mean score evidenceChance

theorem adaptive_loss (calls : q ≤ 853654) :
    (1 - 1/2^100) * hit ≤ mean A q (score awards) + gap A q ∧
    mean A q blocked - 1/2^100 * hit ≤ gap A q := by
  have cover : mean A q win ≤ mean A q (score awards) + mean A q (score dropped) := by
    simp only [mean,← expect_add_distrib]
    exact expect_le_expect fun u _ => expect_le_expect fun t _ =>
      (row u _ ((original_bound A q u t).mono calls)).1
  have ideal : mean A q (score uniformDrop) ≤ 1/2^100 * mean A q win := by
    simp only [mean,mul_expect]
    exact expect_le_expect fun u _ => expect_le_expect fun t _ =>
      (row u _ ((original_bound A q u t).mono calls)).2.1
  have quiet : mean A q blocked ≤ mean A q (score dropped) :=
    mean_le A q fun u R b => (row u R (b.mono calls)).2.2
  rw [← average_win, gap]
  constructor
  · linarith only [ideal,cover]
  · exact sub_le_sub quiet ideal

theorem zero_inert : mean A 0 blocked = (evidenceChance 32 A Kind14Work.falseFile : ℝ) := by
  have same : mean A 0 blocked = mean A 0 win := by
    unfold mean
    refine expect_congr rfl fun u _ => expect_congr rfl fun t _ => ?_
    have inert : Inert (Kind14Work.Producer.original A 0 u t) := fun v _ =>
      fun fork => (fork_iff _ v).mp fork (fun _ => rfl)
    simp only [blocked,win,inert,and_true]
  rw [same,average_win,no_queries]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Recursive.Private.Responsive
