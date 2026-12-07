import ProtogaLattice.Proofs.History.Extraction.Stage.Closure.CoinLimit.Bound
import ProtogaLattice.Proofs.History.Extraction.Stage.Coins.Reporter
import Mathlib.Data.Nat.Choose.Sum

/-! # Costs of choosing the typed coins in recursive closure

DR-018 A4 and HyperNova Lemma 18. A two-report machine has finite control independent
of its random tape length. Unrestricted closure must nevertheless recognize every
balanced partition of the child tape when the coin equivalence is uncharged.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinBudget

open Protocols.IVC StageCoinClosureLimit

noncomputable def reporterProfile {T : Types} (wire : StageWire T) (k : ℕ) (lo hi : T.Break) :=
  StageCoinReporter.profile k (wire.opening.encode (.inr lo)) (wire.opening.encode (.inr hi))

theorem count {T : Types} (scheme : Scheme T) (relations : Relations T) (wire : StageWire T)
    (stage fold : MachineProfile) (c : Claim T T.RunningWitness) (f : FoldClaim T)
    (k : ℕ) (lo hi : T.Break) (different : lo ≠ hi)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (closed : Closed scheme relations (foldAdmitted fold wire) (stageAdmitted stage wire)
      (extractorEfficient (reporterProfile wire k lo hi) wire)) :
    (2^(k+1)).choose (2^k) ≤ (behaviors wire stage k c hi).card :=
  behavior_count scheme relations wire stage fold _ c f k lo hi different before
    (StageCoinReporter.admitted k _ _) closed

theorem description_bits (k b : ℕ) (fits : (2^(k+1)).choose (2^k) ≤ 2^b) : 2^(k+1) ≤ b+k+1 := by
  let n := 2^(k+1)
  have half : n / 2 = 2^k := by simp [n,pow_succ]
  have cardinal : 2^n ≤ (n+1)*2^b := by
    rw [← Nat.sum_range_choose]
    calc
      _ ≤ ∑ _ ∈ Finset.range (n+1), 2^b := Finset.sum_le_sum fun i _ =>
        (Nat.choose_le_middle i n).trans (half ▸ fits)
      _ = _ := by simp
  have pad : n+1 < 2^(k+2) := by
    have nonzero : 1 < n := Nat.one_lt_pow (by omega : k+1 ≠ 0) (by decide)
    rw [show 2^(k+2) = n*2 from pow_succ 2 (k+1)]
    linarith only [nonzero]
  have strict := cardinal.trans_lt (Nat.mul_lt_mul_of_pos_right pad (by positivity : 0 < 2^b))
  rw [← pow_add] at strict
  have := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp strict
  omega

theorem lower_bound (a : Application) (seed : List UInt8) (wire : StageWire (a.lane seed).types)
    (stage fold : MachineProfile) (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (f : FoldClaim (a.lane seed).types)
    (k : ℕ) (lo hi : (a.lane seed).types.Break) (different : lo ≠ hi)
    (before : stageAdmitted stage wire (StageIndexedClosureLimit.singleton c f))
    (closed : Closed (a.scheme seed) (a.relation seed) (foldAdmitted fold wire) (stageAdmitted stage wire)
      (extractorEfficient (reporterProfile wire k lo hi) wire)) :
    let m := (behaviors wire stage k c hi).card
    (2^(k+1)).choose (2^k) ≤ m ∧ ∀ b : ℕ, m ≤ 2^b → 2^(k+1) ≤ b+k+1 := by
  have bound := count (a.scheme seed) (a.relation seed) wire stage fold c f k lo hi different before closed
  exact ⟨bound,fun b fits => description_bits k b (bound.trans fits)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageCoinBudget
