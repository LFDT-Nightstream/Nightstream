import ProtogaLattice.Proofs.History.Checkpoint.Sampling.LiveMass
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.ValidatedRetry
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.CoinWeight

/-! # Counting final-block replacements that validate the original predecessor -/

namespace ProtogaLattice.Exec.IVC.CheckpointWordCredit
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockFamily
  CheckpointSiteLaw CheckpointBlockVisit CheckpointUnusedSampler CheckpointNestedBlock Finset Fintype
open scoped BigOperators Classical

def credit {α : Type} (score : Option α → ℝ) (out : Option (Option α)) : ℝ :=
  (out.join.map (fun v => 1 - score (some v))).getD 0

theorem first_bound {S α : Type} [Fintype S] [Nonempty S] (one : S → Option (Option α))
    (score : Option α → ℝ) (upper : ∀ v, score v ≤ 1) (n : ℕ) :
    reject one ^ n * score none + contribution one score * Retry.calls (reject one) n ≤
      1 - (𝔼 s : S, credit score (one s)) * Retry.calls (reject one) n := by
  have row (s : S) : ((one s).map score).getD 0 + credit score (one s) ≤
      1 - (if (one s).isNone then (1:ℝ) else 0) := by
    cases one s with
    | none => norm_num [credit]
    | some o => cases o with
      | none => simpa [credit] using upper none
      | some v => simp [credit]
  have avg := expect_le_expect (s := univ) fun s _ => row s
  simp only [expect_add_distrib,expect_sub_distrib,Fintype.expect_const] at avg
  change contribution one score + _ ≤ 1 - reject one at avg
  have pos : 0 ≤ reject one := expect_nonneg fun _ _ => by split <;> norm_num
  have multi := mul_le_mul_of_nonneg_right avg (Retry.calls_nonneg pos n)
  have none := mul_le_mul_of_nonneg_left (upper none) (pow_nonneg pos n)
  have total := Retry.calls_times_success (reject one) n
  nlinarith only [multi,none,total]

open CheckpointBlockExposure CheckpointPermutation CheckpointFinalBlock CheckpointPhysicalPair
  CheckpointHistoryReplay CheckpointReachedPair LaneCost Protocols.IVC RoK.PermQuery RoK.SelectedCheckpoint
attribute [local instance] Circuit.fact_nonSquare_v1

section
variable (setup : KeyInput) (stage : Stage setup) (f : File setup.app (List.ofFn setup.seed))
local notation "world" => CheckpointDeployedWorld.world
local notation "original" => ((f,f.witness) : Row setup.app (List.ofFn setup.seed))
local notation "program" => forward (checkedProgram setup.app (List.ofFn setup.seed) (submit setup stage))
local notation "addr" => finalInput setup.app (List.ofFn setup.seed) f world

noncomputable def useful (out : Option (Option (World × Row setup.app (List.ofFn setup.seed)))) : Bool :=
  out.join.any (fun v => CheckpointValidatedRetry.valid setup f
    (recovered setup.app (List.ofFn setup.seed) world (original,v)).2)

noncomputable def missScore (out : Option (World × Row setup.app (List.ofFn setup.seed))) : ℝ :=
  CheckpointDeployedMass.score setup stage (out.map (fun v => recovered setup.app (List.ofFn setup.seed) world (original,v)))

variable (pending : (StageProjection.split (stateAt setup stage world).2).2 = some f)
  (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)))

include pending accepted in
theorem useful_credit (out) : credit (missScore setup stage f) out = if useful setup f out then 1 else 0 := by
  cases hit : out.join with
  | none => simp [credit,useful,hit]
  | some v =>
    let opening := (recovered setup.app (List.ofFn setup.seed) world (original,v)).2
    have eqn : (∃ g, (StageProjection.split (stateAt setup stage world).2).2 = some g ∧
        HistoryCheckpointBytes.checkedUnder setup.app (List.ofFn setup.seed)
          (LaneReplyFork.withOracle setup.lane.xof (CheckpointBlockLeaf.leafOracle setup.app (List.ofFn setup.seed) world))
          g g.witness ∧ ¬g.Extracted (setup.app.relation (List.ofFn setup.seed)) opening) ↔
          ¬f.Extracted (setup.app.relation (List.ofFn setup.seed)) opening := by
      constructor
      · rintro ⟨g,hg,_,bad⟩
        cases Option.some.inj (pending.symm.trans hg)
        exact bad
      · exact fun bad => ⟨f,pending,CheckpointDeployedWorld.checked _ _ f accepted,bad⟩
    simp only [credit,useful,hit,Option.map_some,Option.getD_some,Option.any_some,missScore,CheckpointDeployedMass.score]
    dsimp only [opening] at eqn
    rw [if_congr eqn rfl rfl]
    simp only [CheckpointValidatedRetry.valid_iff]
    change (1:ℝ) - (if ¬f.Extracted (setup.app.relation (List.ofFn setup.seed)) opening then 1 else 0) = if f.Extracted (setup.app.relation (List.ofFn setup.seed)) opening then 1 else 0
    split_ifs <;> norm_num

noncomputable abbrev checkedTrace := forward (checkedProgram setup.app (List.ofFn setup.seed) (submit setup stage))
noncomputable abbrev finalAddress := finalInput setup.app (List.ofFn setup.seed) f world

noncomputable def openingCredit (c : Limits) (s : Site Block (Option (Row setup.app (List.ofFn setup.seed))))
    (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5) : ℝ :=
  let read := report setup.app (List.ofFn setup.seed) addr s.next s.before
  let base : Completion s.before := ⟨world,agree⟩
  let hub := key addr s.before base
  let one := proposal base fresh room read c.slack
  let usable := fun y => useful setup f (fromWord base fresh room read y)
  let weight := CheckpointCoinWeight.tickets hub s.before (padding hub s.before c.slack) usable
  ((weight : ℝ) / 2^(320 + c.slack)) * Retry.calls (reject one) c.inner

include pending accepted in
theorem reached_bound (c : Limits) (L : ℕ) (space : ((program).trace (answer world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (inspect addr program []).run (answer world) = .found s ∧
      ∃ (agree : RoK.Agrees world s.before) (fresh : addr ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        CheckpointDeployedMass.stageMass setup c stage L ≤ 1 - openingCredit setup f c s agree fresh room +
          CheckpointDeployedMass.cutoffCorrection setup c stage L := by
  obtain ⟨s,site,agree,fresh,room,eqn⟩ := CheckpointLiveMass.live_mass setup stage f pending accepted c L space
  refine ⟨s,site,agree,fresh,room,?_⟩
  let read := report setup.app (List.ofFn setup.seed) addr s.next s.before
  let base : Completion s.before := ⟨world,agree⟩
  have ranges (o) : 0 ≤ missScore setup stage f o ∧ missScore setup stage f o ≤ 1 := by
    unfold missScore CheckpointDeployedMass.score
    dsimp only
    split <;> norm_num
  let hub := key addr s.before base
  let usable := fun y => useful setup f (fromWord base fresh room read y)
  let one := proposal base fresh room read c.slack
  have count := CheckpointCoinWeight.draw_mass hub s.before room (padding hub s.before c.slack) usable
  have coins (b) : credit (missScore setup stage f) (one b) =
      if usable (draw hub s.before room (padding hub s.before c.slack) b) then (1:ℝ) else 0 :=
    useful_credit setup stage f pending accepted (one b)
  have width := CheckpointNestedBlock.width_eq hub s.before room c.slack
  have weighted := (expect_congr rfl (fun b _ => coins b)).trans count
  have normalized := weighted.trans (congrArg (fun n : ℕ => (CheckpointCoinWeight.tickets hub s.before (padding hub s.before c.slack) usable : ℝ) / 2^n) width)
  have bound := first_bound one (missScore setup stage f) (fun o => (ranges o).2) c.inner
  rw [normalized] at bound
  dsimp only at eqn ⊢
  rw [eqn]
  exact add_le_add_left bound _

end
end ProtogaLattice.Exec.IVC.CheckpointWordCredit
