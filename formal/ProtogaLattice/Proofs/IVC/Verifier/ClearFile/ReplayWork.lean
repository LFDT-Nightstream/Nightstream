import ProtogaLattice.Proofs.History.Checkpoint.Replay.RetryLimits
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Price
import ProtogaLattice.Proofs.History.Checkpoint.Selection.Tape
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Length

/-! # From seeded machine submissions to bounded clear-file replay and primitive reports -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointChosenTape CheckpointPrimitiveReports CheckpointReachedAccumulator CheckpointPairFuel
  Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

structure ReplayBudget where
  queries : ℕ
  limits : ℕ → Limits
  cap : ℕ → ℕ
  attempts : ℕ → ℕ

def ReplayBudget.targetCalls (b : ReplayBudget) : ℕ :=
  b.queries + (b.queries + ∑ j ∈ range 64, b.attempts j * b.cap j)

def ReplayBudget.primitiveCalls (b : ReplayBudget) : ℕ := b.targetCalls + 330

def capped (q : ℕ) (a : Raw) : Raw :=
  (fun x => x.getD []) <$> cutoff q (some <$> a)

theorem capped_bound (q : ℕ) (a : Raw) : (capped q a).QueryBound q :=
  (cutoff_bound q (some <$> a)).map

theorem capped_eq (q : ℕ) (a : Raw) (fits : (a.trace pinned).length ≤ q) :
    (capped q a).run pinned = a.run pinned := by
  rw [capped, RoK.OracleComp.run_map, cutoff_value pinned q _ (by simpa using fits),
    RoK.OracleComp.run_map]
  rfl

variable (b : ReplayBudget)

theorem reporter_calls (z : Seed) (a : Raw) (h : CheckpointCheckedSeeded.Coins b.limits b.attempts) :
    (∀ encode, (program b.limits b.cap b.attempts z (capped b.queries a) encode h).QueryBound
      b.primitiveCalls) ∧
    (CheckpointBlockExposure.forward (CheckpointTargetCollision.program b.limits b.cap b.attempts
      h z (capped b.queries a))).QueryBound b.targetCalls := by
  constructor
  · intro encode
    unfold ReplayBudget.primitiveCalls ReplayBudget.targetCalls
    rw [Nat.add_assoc b.queries]
    exact calls _ _ _ _ _ encode h _ (capped_bound _ _)
  · exact CheckpointTargetCollision.program_calls _ _ _ _ _ _ _ (capped_bound _ _)

variable {a : ℕ → ℕ} (A : Run a)

/-- Every seed and original tape must yield the submitted bytes when run without truncation.
This requires no agreement on other permutations. -/
structure ReplaySource where
  produce : Seed → Tape a → Raw
  same : ∀ z t, (produce z t).run pinned = bytes A t z

def recorded : ReplaySource A where
  produce z t := pure (bytes A t z)
  same _ _ := rfl

variable {A} (src : ReplaySource A)

noncomputable def meanQueries : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, (((src.produce z t).trace pinned).length : ℝ)

def boundedSource (z : Seed) (t : Tape a) := capped b.queries (src.produce z t)

noncomputable def missed : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, CheckpointTargetCollision.falseEmpty b.limits b.cap b.attempts z (boundedSource b src z t)

noncomputable def state : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, chance b.limits b.cap b.attempts z (boundedSource b src z t) hashBytes (atDomain .state)

noncomputable def accumulator : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, frequency b.limits b.cap b.attempts z (boundedSource b src z t) 2

noncomputable def kernel : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, chance b.limits b.cap b.attempts z (boundedSource b src z t)
    vectorBytes (keySolutionWins 17 (2^19) Params.v1.chainMSIS)

noncomputable def overrun : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, if b.queries < ((src.produce z t).trace pinned).length then (1:ℝ) else 0

theorem overrun_le : overrun b src ≤ meanQueries src / (b.queries + 1 : ℝ) := by
  unfold meanQueries overrun
  rw [Finset.expect_div]
  apply expect_le_expect
  intro z _
  rw [Finset.expect_div]
  apply expect_le_expect
  intro t _
  split
  next big =>
    rw [le_div_iff₀ (by positivity), one_mul]
    exact_mod_cast big
  next => positivity

theorem within_cutoff (fits : ∀ z t, ((src.produce z t).trace pinned).length ≤ b.queries) :
    overrun b src = 0 := by
  simp [overrun, Nat.not_lt.mpr (fits _ _)]

theorem recorded_overrun_zero : overrun b (recorded A) = 0 := by
  apply within_cutoff
  intros
  exact Nat.zero_le _

noncomputable def cappedChance : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, if FalseFile z (boundedSource b src z t) then (1:ℝ) else 0

theorem cutoff_loss :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun b src + cappedChance b src := by
  unfold cappedChance
  rw [average]
  unfold mass overrun
  rw [Finset.expect_comm, ← expect_add_distrib]
  apply expect_le_expect
  intro z _
  rw [← expect_add_distrib]
  apply expect_le_expect
  intro t _
  by_cases fit : ((src.produce z t).trace pinned).length ≤ b.queries
  · simp only [FalseFile, boundedSource, capped_eq _ _ fit, src.same, Nat.not_lt.mpr fit,
      ite_false, zero_add, le_refl]
  · rw [ite_eq_left (Nat.lt_of_not_ge fit)]
    split <;> split <;> norm_num

theorem submission_bound :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun b src +
      (missed b src + state b src + accumulator b src + kernel b src) :=
  (cutoff_loss b src).trans (add_le_add le_rfl
    (CheckpointTargetCollision.seeded_empty b.limits b.cap b.attempts (boundedSource b src)))

/-- For each false accepted capped submission, the same batch error ceiling holds on every
reachable history prefix. The ceiling may depend on the submitted statement. -/
def RetryBound (δ : ℝ) : Prop :=
  0 ≤ δ ∧ ∀ (z : Seed) (t : Tape a) (v : Kind14Arguments.Arguments) (s : Submission),
    let raw := boundedSource b src z t
    FalseFile z raw →
    Kind14Arguments.encoding.decode (raw.run pinned) = some v →
    v.check = some s →
    Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some () →
    let P := CheckpointClearFileProducer.producer (s.key z) (replay raw v)
    let m := 65 - s.steps.toNat
    ∃ p : ℝ, 0 ≤ p ∧
      CheckpointMissCount.ReachedBound (s.key z) b.limits b.cap b.attempts p 64
        (CheckpointClearHistory.start (s.key z) P) ∧ (Nat.choose 64 m : ℝ) * p ^ m ≤ δ

theorem missed_le {δ : ℝ} (h : RetryBound b src δ) : missed b src ≤ δ * cappedChance b src := by
  unfold missed cappedChance
  rw [Finset.mul_expect]
  apply expect_le_expect
  intro z _
  rw [Finset.mul_expect]
  apply expect_le_expect
  intro t _
  let raw := boundedSource b src z t
  unfold CheckpointTargetCollision.falseEmpty
  by_cases bad : FalseFile z raw
  swap
  · rw [ite_eq_right bad, ite_eq_right bad, mul_zero]
  rw [ite_eq_left bad, ite_eq_left bad, mul_one]
  unfold CheckpointTargetCollision.emptySubmission
  cases read : Kind14Arguments.encoding.decode (raw.run pinned) with
  | none => exact h.1
  | some v =>
    dsimp only
    cases check : v.check with
    | none => exact h.1
    | some s =>
      dsimp only
      split
      · exact h.1
      next yes =>
        have ok := Classical.not_not.mp yes
        obtain ⟨p,hp,reach,small⟩ := h.2 z t v s bad read check ok
        let k := s.key z
        let B := replay raw v
        let P := CheckpointClearFileProducer.producer k B
        obtain ⟨same,valid⟩ := submission_value z raw v s read check ok
        have root := CheckpointClearFileProducer.original_claim k B
        have accepted := root.symm ▸ CheckpointClearFileProducer.accepted k _ valid
        have len : (CheckpointClearHistory.original k P pinned).steps = s.steps.toNat := by
          rw [root,(CheckpointClearFileProducer.endpoints k _ valid).1]
          exact congrArg (fun q : Submission => q.steps.toNat) same
        have bound := CheckpointMissCount.loss_tail k b.limits b.cap b.attempts p hp P accepted reach
        rw [len] at bound
        exact bound.trans small

/-- Upper bounds at the selected work limit. The arguments of the last three functions
are reporter query caps. Any machine cost in addition to calls must be covered when
establishing the bounds for the selected producer. -/
structure LossBudget where
  overflow : ℝ
  retry : ℝ
  stateAt : ℕ → ℝ
  accumulatorAt : ℕ → ℝ
  kernelAt : ℕ → ℝ

noncomputable def LossBudget.total (l : LossBudget) (b : ReplayBudget) : ℝ :=
  l.overflow + (l.stateAt b.primitiveCalls +
    l.accumulatorAt b.targetCalls + l.kernelAt b.primitiveCalls) / (1 - l.retry)

def Covered (l : LossBudget) : Prop :=
  overrun b src ≤ l.overflow ∧ l.retry < 1 ∧ RetryBound b src l.retry ∧
  state b src ≤ l.stateAt b.primitiveCalls ∧ accumulator b src ≤ l.accumulatorAt b.targetCalls ∧
  kernel b src ≤ l.kernelAt b.primitiveCalls

theorem covered_bound {l : LossBudget} (h : Covered b src l) :
    (evidenceChance 32 A falseFile : ℝ) ≤ l.total b := by
  obtain ⟨overflow,small,retry,hash,acc,sis⟩ := h
  apply (cutoff_loss b src).trans
  refine add_le_add overflow ((le_div_iff₀ (sub_pos.mpr small)).2 ?_)
  have split : cappedChance b src ≤ missed b src + state b src + accumulator b src + kernel b src :=
    CheckpointTargetCollision.seeded_empty b.limits b.cap b.attempts (boundedSource b src)
  linarith only [split, missed_le b src retry, hash, acc, sis]

/-- The coverage obligation only starts where the output length permits the target.
Each machine chooses one producer for all four events before the seed is sampled. -/
theorem replay_work_floor (target : ℚ) (work : ℕ) (plan : ℕ → ReplayBudget) (loss : ℕ → LossBudget)
    (cover : ∀ w < work, 4 * 8205980991 * target ≤ (w : ℚ)^2 →
      ∀ p : MachineProfile, fitsPrice w p → ∀ (bits : ℕ → ℕ) (run : Run bits),
      TabulatedControl.Admits p bits run → ∃ source : ReplaySource run, Covered (plan w) source (loss w))
    (small : ∀ w < work, 4 * 8205980991 * target ≤ (w : ℚ)^2 → (loss w).total (plan w) < target) :
    (work : ℕ∞) ≤ tableWorkFactor target := by
  apply le_iInf
  rintro ⟨w,p,bits,run,fit,admitted,success⟩
  suffices work ≤ w by exact_mod_cast this
  by_contra! short
  have cost := output_cost fit (TabulatedControl.structural_of_admits admitted) success
  obtain ⟨source,covered⟩ := cover w short cost p fit bits run admitted
  have hit : (target : ℝ) ≤ evidenceChance 32 run falseFile := by exact_mod_cast success
  exact (small w short cost).not_ge (hit.trans (covered_bound (plan w) source covered))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
