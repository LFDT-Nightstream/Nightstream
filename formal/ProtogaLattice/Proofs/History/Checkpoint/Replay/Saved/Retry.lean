import ProtogaLattice.Proofs.History.Checkpoint.Replay.Saved.Site

/-! # Cost of retrying a failed predecessor row with its saved witness -/

namespace ProtogaLattice.Exec.IVC.CheckpointSavedRetry
open Math Protocols.IVC AdaptiveFoldGame LaneCost CheckpointFullOutput CheckpointPermutation
  CheckpointEmbeddedSite CheckpointPrefixProjection CheckpointBlockLeaf CheckpointRoundCausal
  HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed
local notation "pinned" => CheckpointDeployedWorld.world
local notation "Q" => Params.v1Modulus

private theorem first_hit {α : Type} [Fintype α] [Nonempty α] (test : α → Bool) (n : ℕ) :
    (𝔼 t : Retry.Tape α n, if (Retry.search test n t).1.isSome then (1:ℝ) else 0) ≤
      n*(𝔼 a : α, if test a then (1:ℝ) else 0) := by
  induction n with
  | zero => simp [Retry.search]
  | succ n ih =>
    rw [Retry.mean_step]
    have step (a : α) : (𝔼 t : Retry.Tape α n, if (Retry.search test (n+1) (a,t)).1.isSome then (1:ℝ) else 0) ≤
        (𝔼 t : Retry.Tape α n, if (Retry.search test n t).1.isSome then (1:ℝ) else 0) + if test a then 1 else 0 := by
      cases eq : test a
      · simp [Retry.search,eq]
      · simp [Retry.search,eq]
        apply expect_nonneg
        intro t _
        split <;> norm_num
    have h := expect_le_expect (fun a (_ : a ∈ (univ : Finset α)) => step a)
    rw [expect_add_distrib,Fintype.expect_const] at h
    exact h.trans (by rw [Nat.cast_succ,add_mul,one_mul]; exact add_le_add ih le_rfl)

theorem failed_witness_retries (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : (k.app.relation seed).fresh f.fresh w)
    (h : Hist Block) (old : RoK.Agrees pinned h) (n : ℕ) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := CheckpointFinalBlock.finalInput k.app seed (embeddedFile k i) pinned
    0 < i.iteration → CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    atSite k h x i pinned → x ∉ h.map Prod.fst → h.length < Q^16 →
    let test (q : Completion h) := decide (verifierRow k i W q.val)
    (𝔼 t : Retry.Tape (Completion h) n, if (Retry.search test n t).1.isSome then (1:ℝ) else 0) ≤
      n*(2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ))) := by
  intro io i x pos fail site fresh room test
  let p : Completion h := ⟨pinned,old⟩
  let : Nonempty (Completion h) := ⟨p⟩
  have bad := CheckpointSavedSite.failed_row k f W w opened pos fail
  let ch₀ := challenges k i pinned
  have st : CheckpointPrefixRow.transcript k i = HistoryFoldCollision.fileStatement k.app seed (embeddedFile k i) := by
    simp only [CheckpointPrefixRow.transcript,HistoryFoldCollision.fileStatement,embeddedFile,site.1]
  have same : ch₀ = ch k.app seed (leafOracle k.app seed p.val) (embeddedFile k i) := by
    unfold ch₀ challenges ch
    rw [st]
    rfl
  change CheckpointPrefixProjection.residual k i ch₀ W ch₀.αF ch₀.c ≠ 0 at bad
  have bad' := same ▸ bad
  have limit := logged_row_bound k i W site.1 h p _ _ site.2.2.2 fresh room bad'
  exact (first_hit test n).trans (mul_le_mul_of_nonneg_left (by simpa only [test,decide_eq_true_eq] using limit) (Nat.cast_nonneg n))
set_option maxRecDepth 4000 in
theorem retries_for_half {chance : ℝ} (n L : ℕ) (space : 2*L ≤ Q^16)
    (rate : chance ≤ n*(2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-L : ℕ)))) (half : 1/2 ≤ chance) :
    2^145 < n := by
  have left : L ≤ Q^16 := by omega
  have size : (0:ℝ) < (Q:ℝ)^16 := pow_pos (by exact_mod_cast (show 0 < Q by decide)) _
  have space' : (2:ℝ)*L ≤ (Q:ℝ)^16 := by exact_mod_cast space
  have denom : 0 < (Q:ℝ)^16 - (L:ℝ) := by linarith
  rw [Nat.cast_sub left,Nat.cast_pow] at rate
  have ratio : (Q:ℝ)^16 / ((Q:ℝ)^16 - L) ≤ 2 := (div_le_iff₀ denom).mpr (by linarith)
  by_contra! small
  have small' : (n:ℝ) ≤ 2^145 := by exact_mod_cast small
  have r := mul_le_mul_of_nonneg_left ratio (by positivity : 0 ≤ (2:ℝ)*((1+1/2^171)/5^64))
  have total := mul_le_mul small' r (by positivity) (by positivity)
  have below : (2:ℝ)^145 * (2*((1+1/2^171)/5^64)*2) < 1/2 := by norm_num
  exact (lt_irrefl (1/2 : ℝ)) ((half.trans (rate.trans total)).trans_lt below)
theorem fixed_witness_cost (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (w : k.lane.types.FreshWitness) (opened : (k.app.relation seed).fresh f.fresh w)
    (h : Hist Block) (old : RoK.Agrees pinned h) (n : ℕ) :
    let io := (k.app.relation seed).read w
    let i := io.1
    let x := CheckpointFinalBlock.finalInput k.app seed (embeddedFile k i) pinned
    0 < i.iteration → CheckpointInnerPrefix.rowSum k io.2.runningNext W ≠ io.2.runningNext.e →
    atSite k h x i pinned → x ∉ h.map Prod.fst → 2*h.length ≤ Q^16 →
    let test (q : Completion h) := decide (verifierRow k i W q.val)
    1/2 ≤ (𝔼 t : Retry.Tape (Completion h) n, if (Retry.search test n t).1.isSome then (1:ℝ) else 0) →
    2^145 < n := by
  intro io i x pos failed logged fresh space test half
  have nonzero : 0 < Q^16 := by decide
  exact retries_for_half n h.length space
    (failed_witness_retries k f W w opened h old n pos failed logged fresh (by omega)) half
end ProtogaLattice.Exec.IVC.CheckpointSavedRetry
