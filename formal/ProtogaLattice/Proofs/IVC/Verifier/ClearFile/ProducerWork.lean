import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.ProducerCost

/-! # Adaptive submission work and its relation to the original machine price -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer

open Protocols.IVC Kind14History CheckpointChosenApplication CheckpointChosenTape
open CheckpointPermutation (Block)
open CheckpointBlockChosen (World)
open scoped Classical BigOperators
local notation "fixed" => CheckpointDeployedWorld.world

open TabulatedControl

noncomputable def minimum (target : ℚ) : ℕ∞ :=
  ⨅ w : {w : ℕ // ∃ (p : MachineProfile) (bits : ℕ → ℕ) (A : Run bits) (q : ℕ),
    cost p q ≤ w ∧ TabulatedControl.Admits p bits A ∧
    target ≤ evidenceChance 32 (execute A q fixed) falseFile}, (w.val : ℕ∞)

theorem includes_original (target : ℚ) : minimum target ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨w,p,b,A,fit,adm,success⟩
  unfold minimum
  refine iInf_le_of_le ⟨w,p,b,A,0,fit,adm,?_⟩ le_rfl
  rwa [no_queries]

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} {q w : ℕ}

theorem capacity (adm : TabulatedControl.Admits p bits A) (P : Block → Block)
    (x : List Bool) (len : x.length = 256) :
    ∑ t, (execute A q P x t).length ≤
      outputRate p.control * (p.time.eval 256 + reserve p q 256) * 2 ^ bits x.length := by
  obtain ⟨tape,C,size⟩ := adm
  have h := expected_steps C q x P tape
  refine (Finset.sum_le_sum (fun t _ => emits C t q x P size)).trans ?_
  rw [←Finset.sum_mul]
  refine (Nat.mul_le_mul_right _ h).trans (le_of_eq ?_)
  rw [len]
  ac_rfl

theorem required_price {target : ℚ}
    (fit : cost p q ≤ w) (adm : TabulatedControl.Admits p bits A)
    (hit : target ≤ evidenceChance 32 (execute A q fixed) falseFile) :
    12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 := by
  have bound := evidence_of_output_capacity falseFile 8205993688 (by decide)
    Kind14OutputBudget.false_file_length_full _ _ (capacity (q := q) adm fixed)
  have space := (le_div_iff₀ (by positivity)).mp (hit.trans bound)
  apply capacity_price (ctrl := p.control) (ticks := p.time.eval 256 + reserve p q 256)
  · unfold cost price at fit
    omega
  · exact_mod_cast space

theorem half_floor : (221911 : ℕ∞) ≤ minimum (1/2) := by
  apply le_iInf
  rintro ⟨w,p,b,A,q,fit,adm,hit⟩
  exact_mod_cast half_price (required_price fit adm hit)

theorem charged_replay (b : ReplayBudget) (room : q ≤ b.queries) :
    (evidenceChance 32 (execute A q fixed) falseFile : ℝ) ≤
      missed b (source A q) + state b (source A q) +
        accumulator b (source A q) + kernel b (source A q) := by
  have h := submission_bound b (source A q)
  rwa [overrun_zero A q b room, zero_add] at h

theorem same_chance (b : ReplayBudget) (room : q ≤ b.queries) :
    cappedChance b (source A q) = (evidenceChance 32 (execute A q fixed) falseFile : ℝ) := by
  rw [average,cappedChance,Finset.expect_comm]
  simp only [mass,FalseFile,agree_through_cap A q b room,original_eq]

attribute [local irreducible] state accumulator kernel missed evidenceChance source RetryBound
set_option maxRecDepth 4096

theorem replay_floor (target : ℚ) (W : ℕ) (plan : ℕ → ℕ → ReplayBudget)
    (cover : ∀ w < W, 12 * 8205993688 * target ≤ ((w - 19 : ℕ) : ℚ)^2 →
      ∀ (p : MachineProfile) (bits : ℕ → ℕ) (A : Run bits) (q : ℕ),
      cost p q ≤ w → TabulatedControl.Admits p bits A →
      let b := plan w q
      let src := source A q
      q ≤ b.queries ∧ ∃ δ : ℝ, δ < 1 ∧ RetryBound b src δ ∧
        state b src + accumulator b src + kernel b src < target * (1 - δ)) :
    (W : ℕ∞) ≤ minimum target := by
  apply le_iInf
  rintro ⟨w,p,b,A,q,fit,adm,hit⟩
  suffices W ≤ w by exact_mod_cast this
  by_contra! lt
  obtain ⟨room,δ,small,retry,bound⟩ := cover w lt (required_price fit adm hit) p b A q fit adm
  have h : (target : ℝ) ≤ evidenceChance 32 (execute A q fixed) falseFile := by exact_mod_cast hit
  have miss := missed_le (plan w q) (source A q) retry
  rw [same_chance _ room] at miss
  have strict := bound.trans_le (mul_le_mul_of_nonneg_right h (sub_pos.mpr small).le)
  linarith only [strict,miss,charged_replay (A := A) _ room]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Producer
