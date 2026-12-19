import ProtogaLattice.Proofs.History.Checkpoint.Replay.Excess
import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Sites

/-! # Average replay loss for the capped clear-file producer -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work

open Protocols.IVC Kind14History CheckpointHistoryReplay CheckpointChosenApplication
  CheckpointChosenTape CheckpointReachedAccumulator CheckpointUniformWords
  HistoryChainSoundness Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "pinned" => CheckpointDeployedWorld.world

variable (w : ℕ)
local notation "budget" => seven w single

noncomputable def fileExcess (z : Seed) (raw : Raw) : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode (raw.run pinned) | return 0
  let some s := v.check | return 0
  let k := s.key z
  let P := CheckpointClearFileProducer.producer k (replay raw v)
  return surcharge k single w 64 (CheckpointClearHistory.start k P)

theorem file_miss (z : Seed) (raw : Raw) (bad : FalseFile z raw) :
    CheckpointTargetCollision.emptySubmission (budget).limits (budget).cap (budget).attempts z raw ≤
      2/5 + fileExcess w z raw := by
  obtain ⟨_,s,hz,decoded,ok,_⟩ := bad
  cases List.ofFn_injective hz
  obtain ⟨v,enc,check⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let B := replay raw v
  let P := CheckpointClearFileProducer.producer k B
  obtain ⟨_,valid⟩ := submission_value z raw v s read check ok
  have accepted := (CheckpointClearFileProducer.original_claim k B).symm ▸
    CheckpointClearFileProducer.accepted k _ valid
  have len := ClearVerifierDepth.accepted_steps k.app (List.ofFn k.seed) _ accepted
  have inv : Invariant 64 (CheckpointReachedPair.stateAt k (CheckpointClearHistory.start k P) pinned) := by
    rw [CheckpointClearHistory.start_value]
    exact initial _ len accepted
  simp only [CheckpointTargetCollision.emptySubmission,fileExcess,read,check,ok,ne_eq,
    not_true_eq_false,ite_false,Id.run]
  refine (CheckpointCheckedHistory.no_output k (budget).limits (budget).cap (budget).attempts P accepted).trans ?_
  exact (mass_bound k single w rfl 64 _ inv).trans (add_le_add (by linarith only [retained]) le_rfl)

variable {a : ℕ → ℕ} {A : Run a} (src : ReplaySource A)

noncomputable def averageExcess : ℝ :=
  𝔼 z : Seed, 𝔼 t : Tape a, let raw := boundedSource budget src z t
    if FalseFile z raw then fileExcess w z raw else 0

theorem average_miss :
    missed budget src ≤ (2/5) * cappedChance budget src + averageExcess w src := by
  unfold missed cappedChance averageExcess
  rw [Finset.mul_expect,← expect_add_distrib]
  apply expect_le_expect
  intro z _
  rw [Finset.mul_expect,← expect_add_distrib]
  apply expect_le_expect
  intro t _
  let raw := boundedSource budget src z t
  unfold CheckpointTargetCollision.falseEmpty
  by_cases bad : FalseFile z raw
  · rw [ite_eq_left bad,ite_eq_left bad,ite_eq_left bad,mul_one]
    exact file_miss w z raw bad
  · rw [ite_eq_right bad,ite_eq_right bad,ite_eq_right bad,mul_zero,add_zero]

theorem from_average :
    (evidenceChance 32 A falseFile : ℝ) ≤ overrun budget src +
      5/3 * (averageExcess w src + state budget src + accumulator budget src + kernel budget src) := by
  apply (cutoff_loss budget src).trans
  apply add_le_add le_rfl
  have events : cappedChance budget src ≤ missed budget src + state budget src +
      accumulator budget src + kernel budget src :=
    CheckpointTargetCollision.seeded_empty (budget).limits (budget).cap (budget).attempts (boundedSource budget src)
  linarith only [events,average_miss w src]

def AverageMachines (p : ReporterPrices) (δ : ℝ) : Prop :=
  ∀ profile : MachineProfile, fitsPrice w profile →
    ∀ (bits : ℕ → ℕ) (run : Run bits), TabulatedControl.Admits profile bits run →
    ∃ source : ReplaySource run, overrun budget source + 5/3 * averageExcess w source ≤ δ ∧
      Machines budget source p

theorem average_work (p : ReporterPrices) (target : ℚ) (δ hash acc sis : ℝ)
    (machines : AverageMachines w p δ)
    (hs : Hard stateTest (p.state (450*w + 330)) hash)
    (ha : Hard accumulatorTest (p.accumulator (450*w)) acc)
    (hk : Hard kernelTest (p.kernel (450*w + 330)) sis)
    (small : δ + 5/3 * (hash + acc + sis) < target) :
    ((w+1 : ℕ) : ℕ∞) ≤ tableWorkFactor target := by
  let l : LossBudget := ⟨0,0,fun _ => hash,fun _ => acc,fun _ => sis⟩
  have bounds : PrimitiveBounds budget p l := by
    unfold PrimitiveBounds
    rw [(seven_calls w single).1,(seven_calls w single).2]
    exact ⟨hs,ha,hk⟩
  apply le_iInf
  rintro ⟨i,profile,bits,run,fit,admitted,success⟩
  suffices w+1 ≤ i by exact_mod_cast this
  by_contra! short
  obtain ⟨source,excess,realized⟩ :=
    machines profile (fit.trans (Nat.le_of_lt_succ short)) bits run admitted
  obtain ⟨stateBound,accBound,kernelBound⟩ := reporter_bounds budget source realized bounds
  dsimp only [l] at stateBound accBound kernelBound
  have hit : (target : ℝ) ≤ evidenceChance 32 run falseFile := by exact_mod_cast success
  linarith only [small,hit,from_average w source,excess,stateBound,accBound,kernelBound]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work
