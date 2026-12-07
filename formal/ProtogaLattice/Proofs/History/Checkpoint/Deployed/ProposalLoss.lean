import ProtogaLattice.Proofs.History.Checkpoint.Deployed.Cutoff

/-! # Accepted replacement proposals at the deployed final checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointProposalLoss
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockFamily
  CheckpointBlockVisit CheckpointSiteLaw CheckpointUnusedSampler CheckpointNestedBlock CheckpointPermutation
  CheckpointBlockExposure CheckpointFinalBlock CheckpointHistoryReplay CheckpointReachedPair
  CheckpointPhysicalPair CheckpointWordCredit CheckpointDeployedCutoff LaneCost RoK.SelectedCheckpoint Finset Fintype
open scoped Classical BigOperators

variable {α : Type} {x : Block} {h : CheckpointBlockVisits.History}
  (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
  (read : World → Option α) (slack : ℕ)
local notation "hub" => key x h p
local notation "one" => proposal p fresh room read slack

noncomputable def repeatBound (b : Block) (history : List (Block × Block)) (pad : ℕ) : ℝ :=
  (1+1/2^171)/5^64 * ((Params.v1Modulus:ℝ)^5 / (available b history).card) + 1/2^pad

theorem repeat_mass :
    (𝔼 bits, if one bits = some none then (1:ℝ) else 0) ≤ repeatBound hub h slack := by
  let e := bins x hub h fresh (hub_free (p.val x) h room)
  let original := (e.symm (own x h p room)).2.val
  let same := fun y : ↥(available hub h) =>
    if CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode original then (1:ℝ) else 0
  let extra := padding hub h slack
  have point (bits) : (if one bits = some none then (1:ℝ) else 0) ≤ same (draw hub h room extra bits) := by
    let y := draw hub h room extra bits
    let q := (e ((e.symm (own x h p room)).1,y)).val
    change (if (read q).map (fun row => if decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode original)
      then none else some (q,row)) = some none then (1:ℝ) else 0) ≤ same y
    cases eqn : read q <;> by_cases d : CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode original <;>
      simp [same,d]
  have avg := expect_le_expect (s := univ) (fun bits _ => point bits)
  have bias := draw_bias hub h room extra same (fun _ => by dsimp [same]; split <;> norm_num)
    (fun _ => by dsimp [same]; split <;> norm_num)
  have atom := unused_atom (hub_free (p.val x) h room) original
  have pad := padBias hub h slack
  change (𝔼 y, same y) ≤ _ at atom
  unfold repeatBound
  exact avg.trans ((sub_le_iff_le_add'.mp (abs_le.mp bias).2).trans (add_le_add atom pad))

def invalid {β : Type} (good : β → Bool) (out : Option (Option β)) : Bool :=
  out.join.any (fun v => !(good v))

theorem useful_lower (good : World × α → Bool) :
    1 - reject one - repeatBound hub h slack - (𝔼 bits, if invalid good (one bits) then (1:ℝ) else 0) ≤
      𝔼 bits, if (one bits).join.any good then (1:ℝ) else 0 := by
  have each (bits) : (if (one bits).isNone then (1:ℝ) else 0) +
      (if one bits = some none then 1 else 0) + (if invalid good (one bits) then 1 else 0) +
      (if (one bits).join.any good then 1 else 0) = 1 := by
    cases h : one bits with
    | none => simp [invalid]
    | some v => cases v with
      | none => simp [invalid]
      | some v => cases g : good v <;> simp [invalid,g]
  have avg := expect_congr (s := univ) rfl (fun bits _ => each bits)
  simp only [expect_add_distrib,Fintype.expect_const] at avg
  unfold reject
  linarith only [avg,repeat_mass p fresh room read slack]

section
attribute [local instance] Circuit.fact_nonSquare_v1
variable (setup : KeyInput) (c : Limits) (f : File setup.app (List.ofFn setup.seed))
local notation "world" => CheckpointDeployedWorld.world
local notation "addr" => finalAddress setup f
local notation "seed" => List.ofFn setup.seed
variable (s : Site Block (Option (Row setup.app (List.ofFn setup.seed)))) (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
  (fresh : finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5)
local notation "base" => (Subtype.mk world agree : Completion s.before)
local notation "reader" => report setup.app seed addr s.next s.before
local notation "probe" => proposal base fresh room reader c.slack
local notation "valid" => fun v => CheckpointValidatedRetry.valid setup f (Prod.snd (recovered setup.app seed world ((f,f.witness),v)))

noncomputable def invalidRate : ℝ := 𝔼 bits, if invalid valid (probe bits) then (1:ℝ) else 0

noncomputable def creditLower : ℝ :=
  (1 - siteRate setup c f s agree fresh room - repeatBound (key addr s.before base) s.before c.slack -
    invalidRate setup c f s agree fresh room) * Retry.calls (siteRate setup c f s agree fresh room) c.inner

theorem credit_le : creditLower setup c f s agree fresh room ≤ openingCredit setup f c s agree fresh room := by
  let b := key addr s.before base
  let usable := fun y => useful setup f (fromWord base fresh room reader y)
  let extra := padding b s.before c.slack
  have count := CheckpointCoinWeight.draw_mass b s.before room extra usable
  conv_rhs at count => rw [width_eq b s.before room c.slack]
  have lower := useful_lower base fresh room reader c.slack valid
  have exactMass : (𝔼 bits, if (probe bits).join.any valid then (1:ℝ) else 0) =
      (CheckpointCoinWeight.tickets b s.before extra usable : ℝ) / 2^(320+c.slack) := count
  exact mul_le_mul_of_nonneg_right (lower.trans_eq exactMass) (Retry.calls_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) _)

end

open CheckpointLimitedPath CheckpointBlockWork Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
theorem reached (setup : KeyInput) (c : Limits) (stage : Stage setup) (L : ℕ) (f : File setup.app (List.ofFn setup.seed))
    (pending : (StageProjection.split (stateAt setup stage CheckpointDeployedWorld.world).2).2 = some f)
    (accepted : f.Accepted setup.lane.scheme (setup.app.relation (List.ofFn setup.seed))) (S r : ℕ) (budget : MixedBound stage S)
    (fits : CheckpointPairFuel.limit (checkedBudget setup S) r ≤ L) (tries : r ≤ c.inner)
    (space : ((checkedTrace setup stage).trace (RoK.PermQuery.answer CheckpointDeployedWorld.world)).length ≤ Params.v1Modulus^5) :
    ∃ s, (RoK.SelectedCheckpoint.inspect (finalAddress setup f) (checkedTrace setup stage) []).run
        (RoK.PermQuery.answer CheckpointDeployedWorld.world) = .found s ∧
      ∃ (agree : RoK.Agrees CheckpointDeployedWorld.world s.before)
        (fresh : finalAddress setup f ∉ s.before.map Prod.fst) (room : s.before.length < Params.v1Modulus^5),
        CheckpointDeployedMass.stageMass setup c stage L ≤ 1 - CheckpointProposalLoss.creditLower setup c f s agree fresh room +
          (if r = c.inner then 0 else CheckpointDeployedCutoff.siteRate setup c f s agree fresh room ^ r) := by
  obtain ⟨s,found,agree,fresh,room,bound⟩ := CheckpointDeployedCutoff.reached setup c stage f S L r budget fits tries pending accepted space
  refine ⟨s,found,agree,fresh,room,bound.trans (add_le_add_left ?_ _)⟩
  exact sub_le_sub_left (CheckpointProposalLoss.credit_le setup c f s agree fresh room) 1

end ProtogaLattice.Exec.IVC.CheckpointProposalLoss
