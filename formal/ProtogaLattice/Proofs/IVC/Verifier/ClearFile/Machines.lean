import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Seven

/-! # Pricing deterministic reporters after fixing the attacker and replay tapes -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointChosenTape CheckpointPrimitiveReports CheckpointReachedAccumulator
  CheckpointPermutation OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

abbrev Report := Seed → List Bool
abbrev Test := Seed → List Bool → Prop

def Writes (w : ℕ) (out : Report) : Prop :=
  ∃ (p : MachineProfile) (run : Run (fun _ => 0)),
    fitsPrice w p ∧ TabulatedControl.Admits p (fun _ => 0) run ∧
    ∀ z, run (seedBits (List.ofFn z)) default = out z

def Hard (test : Test) (w : ℕ) (δ : ℝ) : Prop :=
  ∀ out, Writes w out → (𝔼 z : Seed, if test z (out z) then (1:ℝ) else 0) ≤ δ

def stateTest : Test := fun z => atDomain .state (List.ofFn z)

def accumulatorTest : Test := fun z out =>
  CheckpointTargetCollision.wins z out ∧ ∃ header, CheckpointTargetCollision.acceptedHeader z header out

def kernelTest : Test := fun z => keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z)

theorem fixed_tapes {α β : Type} [Fintype α] [Fintype β] [Nonempty α] [Nonempty β]
    (out : α → β → Report) (test : Test) {w : ℕ} {δ : ℝ}
    (machine : ∀ t h, Writes w (out t h)) (hard : Hard test w δ) :
    (𝔼 z : Seed, 𝔼 t : α, 𝔼 h : β, if test z (out t h z) then (1:ℝ) else 0) ≤ δ := by
  rw [Finset.expect_comm]
  refine Finset.expect_le univ_nonempty fun t _ => ?_
  rw [Finset.expect_comm]
  exact Finset.expect_le univ_nonempty fun h _ => hard _ (machine t h)

structure ReporterPrices where
  state : ℕ → ℕ
  accumulator : ℕ → ℕ
  kernel : ℕ → ℕ

variable {a : ℕ → ℕ} {A : Run a} (b : ReplayBudget) (src : ReplaySource A)
local notation "coins" => CheckpointCheckedSeeded.Coins b.limits b.attempts

noncomputable def primitiveOutput (encode : Option Evidence → List Bool)
    (t : Tape a) (h : coins) : Report := fun z =>
  (program b.limits b.cap b.attempts z (boundedSource b src z t) encode h).run
    (RoK.PermQuery.answer pinned)

noncomputable def accumulatorOutput (t : Tape a) (h : coins) : Report := fun z =>
  evalWithAnswerFn (answers pinned) (CheckpointTargetCollision.program b.limits b.cap b.attempts h z
    (boundedSource b src z t))

/-- For each original tape and replay tape, the machine must work at every seed.
Its control budget includes any retained advice about the two tapes. -/
def Machines (p : ReporterPrices) : Prop :=
  (∀ t h, Writes (p.state b.primitiveCalls) (primitiveOutput b src hashBytes t h)) ∧
  (∀ t h, Writes (p.accumulator b.targetCalls) (accumulatorOutput b src t h)) ∧
  (∀ t h, Writes (p.kernel b.primitiveCalls) (primitiveOutput b src vectorBytes t h))

def PrimitiveBounds (p : ReporterPrices) (l : LossBudget) : Prop :=
  Hard stateTest (p.state b.primitiveCalls) (l.stateAt b.primitiveCalls) ∧
  Hard accumulatorTest (p.accumulator b.targetCalls) (l.accumulatorAt b.targetCalls) ∧
  Hard kernelTest (p.kernel b.primitiveCalls) (l.kernelAt b.primitiveCalls)

theorem reporter_bounds {p : ReporterPrices} {l : LossBudget} (machines : Machines b src p)
    (bounds : PrimitiveBounds b p l) :
    state b src ≤ l.stateAt b.primitiveCalls ∧ accumulator b src ≤ l.accumulatorAt b.targetCalls ∧
    kernel b src ≤ l.kernelAt b.primitiveCalls := by
  obtain ⟨hash,acc,sis⟩ := machines
  obtain ⟨h₁,h₂,h₃⟩ := bounds
  refine ⟨fixed_tapes _ _ hash h₁,?_,fixed_tapes _ _ sis h₃⟩
  apply le_trans _ (fixed_tapes _ _ acc h₂)
  unfold accumulator frequency
  apply expect_le_expect
  intro z _
  apply expect_le_expect
  intro t _
  apply expect_le_expect
  intro h _
  split
  next event =>
    obtain ⟨win,header⟩ := CheckpointTargetCollision.reached_report b.limits b.cap b.attempts
      z (boundedSource b src z t) h event
    rw [ite_eq_left (show accumulatorTest z (accumulatorOutput b src t h z) from ⟨win,_,header⟩)]
  next => split <;> norm_num

theorem physical_coverage {p : ReporterPrices} {l : LossBudget} (machines : Machines b src p)
    (bounds : PrimitiveBounds b p l) (overflow : overrun b src ≤ l.overflow)
    (small : l.retry < 1) (retry : RetryBound b src l.retry) : Covered b src l := by
  exact ⟨overflow,small,retry,reporter_bounds b src machines bounds⟩

def SevenMachines (w : ℕ) (c : Limits) (p : ReporterPrices) : Prop :=
  ∀ (profile : MachineProfile), fitsPrice w profile →
    ∀ (bits : ℕ → ℕ) (run : Run bits), TabulatedControl.Admits profile bits run →
    ∃ source : ReplaySource run, (∀ z t, ((source.produce z t).trace pinned).length ≤ w) ∧
      HalfAttempts (seven w c) source ∧ Machines (seven w c) source p

theorem seven_work (w : ℕ) (c : Limits) (p : ReporterPrices) (target : ℚ) (hash acc sis : ℝ)
    (machines : SevenMachines w c p)
    (hs : Hard stateTest (p.state (450*w + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*w)) acc)
    (hk : Hard kernelTest (p.kernel (450*w + 330)) sis)
    (small : 2 * (hash + acc + sis) < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target := by
  let b := seven w c
  let l : LossBudget := ⟨0,1/2,fun _ => hash,fun _ => acc,fun _ => sis⟩
  have bounds : PrimitiveBounds b p l := by
    unfold PrimitiveBounds b
    rw [(seven_calls w c).1,(seven_calls w c).2]
    exact ⟨hs,ha,hk⟩
  apply replay_work_floor target (w+1) (fun _ => b) (fun _ => l)
  · intro i hi _ profile fits bits run admitted
    obtain ⟨source,limit,half,realized⟩ :=
      machines profile (fits.trans (Nat.le_of_lt_succ hi)) bits run admitted
    exact ⟨source,physical_coverage b source realized bounds (within_cutoff b source limit).le
      (by norm_num [l]) (half_retries _ _ (fun _ _ => le_rfl) half)⟩
  · intro i hi _
    dsimp [LossBudget.total,l]
    exact lt_of_eq_of_lt (by ring) small

theorem hundred_bit_conditions (c : Limits) (p : ReporterPrices) (hash acc sis : ℝ)
    (machines : SevenMachines (2^100-1) c p)
    (hs : Hard stateTest (p.state (450*(2^100-1) + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*(2^100-1))) acc)
    (hk : Hard kernelTest (p.kernel (450*(2^100-1) + 330)) sis)
    (small : hash + acc + sis < 1/4) :
    ((2^100 : ℕ) : ℕ∞) ≤ tableWorkFactor (1/2) :=
  seven_work (2^100-1) c p (1/2) hash acc sis machines hs ha hk (by push_cast; linarith)

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
