import ProtogaLattice.Proofs.History.Checkpoint.Replay.Restart.Loss

/-! # Retry exhaustion tails at the actual length of a restarted file -/

namespace ProtogaLattice.Exec.IVC.CheckpointRetryTail
open Protocols.IVC AdaptiveFoldGame Kind14History LaneCost HistoryChainSoundness CheckpointPermutation
  CheckpointHistoryReplay CheckpointReachedPair CheckpointCheckedHistory CheckpointMissCount OracleSpec OracleComp Finset Fintype
open CheckpointChosenApplication (Raw replay)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput) (schedule : ℕ → Limits) (cap attempts : ℕ → ℕ)
local notation "world" => CheckpointDeployedWorld.world
local notation "next" => fun j s => CheckpointCheckedStage.next k s (schedule j) (cap j) (attempts j)
local notation "output" => fun j s => CheckpointCheckedStage.output k s (schedule j) (cap j) (attempts j)
local notation "coins" => Coins schedule attempts

def Rates (r : ℕ → ℝ) : (d : ℕ) → Stage k → Prop
  | 0,_ => True
  | j+1,s =>
    (∀ f, CheckpointCheckedStage.fileOf k (stateAt k s world).2 = some f →
      CheckpointCheckedStage.rate k s (schedule j) (cap j) f ≤ r j) ∧
    ∀ b, Rates r j (next j s b)

def tail (q : ℕ → ℝ) : ℕ → ℕ → ℝ
  | 0,m => if m = 0 then 1 else 0
  | j+1,m => (1-q j) * tail q j m + q j * tail q j (m-1)

private theorem at_zero (q : ℕ → ℝ) (d : ℕ) : tail q d 0 = 1 := by
  induction d with
  | zero => rfl
  | succ d ih => rw [tail,Nat.zero_sub,ih]; ring

private theorem above (q : ℕ → ℝ) (d m : ℕ) (h : d < m) : tail q d m = 0 := by
  induction d generalizing m with
  | zero => exact ite_eq_right (Nat.ne_of_gt h)
  | succ d ih => rw [tail,ih m (by omega),ih (m-1) (by omega)]; ring

theorem all_batches (q : ℕ → ℝ) (d : ℕ) : tail q d d = ∏ j ∈ range d, q j := by
  induction d with
  | zero => simp [tail]
  | succ j ih => rw [tail,above q j (j+1) (by omega),Nat.add_one_sub_one,ih,prod_range_succ]; ring

theorem one_batch (q : ℕ → ℝ) (d : ℕ) : tail q d 1 = 1 - ∏ j ∈ range d, (1-q j) := by
  induction d with
  | zero => simp [tail]
  | succ j ih => rw [tail,ih,Nat.sub_self,at_zero,prod_range_succ]; ring

private theorem monotone_threshold (q : ℕ → ℝ) (lo : ∀ i, 0 ≤ q i) (hi : ∀ i, q i ≤ 1) (d : ℕ) :
    Antitone (tail q d) := by
  induction d with
  | zero =>
    intro a b hab; simp only [tail]; split_ifs <;> norm_num
    omega
  | succ j ih =>
    intro a b hab
    apply add_le_add (mul_le_mul_of_nonneg_left (ih hab) (sub_nonneg.mpr (hi j)))
    exact mul_le_mul_of_nonneg_left (ih (Nat.sub_le_sub_right hab 1)) (lo j)

theorem distribution (r : ℕ → ℝ) (lo : ∀ j, 0 ≤ r j) (hi : ∀ j, r j ≤ 1)
    (d m : ℕ) (s : Stage k) (rates : Rates k schedule cap attempts r d s) :
    (𝔼 t : coins d, if m ≤ misses k schedule cap attempts d s t then (1:ℝ) else 0) ≤
      tail (fun j => r j ^ attempts j) d m := by
  let q := fun j => r j ^ attempts j
  induction d generalizing s m with
  | zero =>
    simp only [misses,tail,Nat.le_zero,Fintype.expect_const,le_refl]
  | succ j ih =>
    let good := tail q j m
    let bad := tail q j (m-1)
    have order : good ≤ bad := monotone_threshold q (fun i => pow_nonneg (lo i) _)
      (fun i => pow_le_one₀ (lo i) (hi i)) j (Nat.sub_le ..)
    let p := CheckpointCheckedStage.loss k s (schedule j) (cap j) (attempts j)
    have batch : p ≤ q j := by
      unfold p CheckpointCheckedStage.loss
      cases hit : CheckpointCheckedStage.fileOf k (stateAt k s world).2 with
      | none => exact pow_nonneg (lo j) _
      | some f =>
        have lower : 0 ≤ CheckpointCheckedStage.rate k s (schedule j) (cap j) f :=
          expect_nonneg fun _ _ => by split <;> norm_num
        exact pow_le_pow_left₀ lower (rates.1 f hit) _
    let stat := fun t => if m ≤ misses k schedule cap attempts (j+1) s t then (1:ℝ) else 0
    have separate : (𝔼 t, stat t) = 𝔼 b, 𝔼 rest, stat (b,rest) :=
      (congrArg (fun S => S.expect stat) univ_product_univ.symm).trans (expect_product _ _ stat)
    change (𝔼 t, stat t) ≤ (1-q j)*good + q j*bad
    rw [separate]
    calc
      _ ≤ 𝔼 b, (good + (bad-good)*(if (output j s b).isNone then (1:ℝ) else 0)) := by
        apply expect_le_expect; intro b _
        cases h : output j s b with
        | none =>
          have eqn (v : ℕ) : m ≤ 1+v ↔ m-1 ≤ v := by omega
          simp only [stat,misses,h,Option.isNone_none,ite_true,eqn,mul_one,add_sub_cancel]
          exact ih (m-1) (next j s b) (rates.2 b)
        | some o =>
          simpa only [stat,misses,h,Option.isNone_some,Bool.false_eq_true,ite_false,zero_add,mul_zero,add_zero] using
            ih m (next j s b) (rates.2 b)
      _ = good + (bad-good)*p := by rw [expect_add_distrib,Fintype.expect_const,←Finset.mul_expect,CheckpointCheckedStage.exhaustion]
      _ ≤ _ := by nlinarith [mul_nonneg (sub_nonneg.mpr order) (sub_nonneg.mpr batch)]

theorem stalled (r : ℕ → ℝ) (lo : ∀ j, 0 ≤ r j) (hi : ∀ j, r j ≤ 1)
    (A : CheckpointClearHistory.Producer k)
    (inv : Invariant (CheckpointClearHistory.original k A world).steps
      (InitialHistoryRecord.record ⟨k,CheckpointClearHistory.original k A world⟩))
    (rates : Rates k schedule cap attempts r 64 (CheckpointClearHistory.start k A)) :
    (𝔼 t : coins 64, if (evalWithAnswerFn (answers world) (simulateQ (lower k.app (List.ofFn k.seed))
      (CheckpointCheckedHistory.run k schedule cap attempts A t))).isNone then (1:ℝ) else 0) ≤
      tail (fun j => r j ^ attempts j) 64 (65-(CheckpointClearHistory.original k A world).steps) := by
  apply le_trans _ (distribution k schedule cap attempts r lo hi 64 _ _ rates)
  apply expect_le_expect; intro t _
  cases h : evalWithAnswerFn (answers world) (simulateQ (lower k.app (List.ofFn k.seed))
      (CheckpointCheckedHistory.run k schedule cap attempts A t)) with
  | none => simp [CheckpointMissCount.stalled_from k schedule cap attempts A inv t h]
  | some e => simp only [Option.isNone_some,Bool.false_eq_true,ite_false]; split <;> norm_num

theorem replay (z : Seed) (A : Raw) (v : Kind14Arguments.Arguments) (s : Submission)
    (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (raw : Kind14Arguments.encoding.decode (A.run world) = some v) (checked : v.check = some s)
    (parsed : s.read z = some c) (accept : (s.key z).lane.scheme.Accepts (s.app.relation (List.ofFn z)).running c)
    (r : ℕ → ℝ) (lo : ∀ j, 0 ≤ r j) (hi : ∀ j, r j ≤ 1)
    (rates : Rates (s.key z) schedule cap attempts r 64 (CheckpointClearHistory.start (s.key z)
      (CheckpointClearFileProducer.producer (s.key z) (replay A v)))) :
    CheckpointRestartLoss.replayMass schedule cap attempts z A ≤
      tail (fun j => r j ^ attempts j) 64 (65-s.steps.toNat) := by
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (CheckpointChosenApplication.replay A v)
  have root := CheckpointInnerPrefix.original_read z A v s c raw checked parsed
  have inv : Invariant c.steps (InitialHistoryRecord.record ⟨k,c⟩) :=
    ⟨.start,Pending.good_start (S := k.lane.scheme) (R := s.app.relation (List.ofFn z))
      (ext := fun _ _ w => w) accept (le_refl _)⟩
  have bound := stalled k schedule cap attempts r lo hi P (root.symm ▸ inv) rates
  have count := ((Kind14History.read_iff s z c).mp parsed).1
  rw [root,←count] at bound
  unfold CheckpointRestartLoss.replayMass
  simp only [raw,checked,Id.run,pure]
  exact bound

end ProtogaLattice.Exec.IVC.CheckpointRetryTail
