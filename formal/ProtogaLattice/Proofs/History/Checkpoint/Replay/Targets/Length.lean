import ProtogaLattice.Proofs.History.Checkpoint.Replay.ExhaustionTail
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Collision

/-! # Exact empty-output event and length-sensitive bounds on a seeded submission -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetCollision
open AdaptiveFoldGame Kind14History CheckpointHistoryReplay LaneCost CheckpointPermutation
  CheckpointPrimitiveReports CheckpointReachedAccumulator CheckpointChosenApplication
  OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1

variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ)
local notation "pinned" => CheckpointDeployedWorld.world

noncomputable def emptyRate (k : KeyInput) (P : CheckpointClearHistory.Producer k) : ℝ :=
  𝔼 t : CheckpointCheckedSeeded.Coins limits tries,
    if (evalWithAnswerFn (answers pinned) (simulateQ (lower k.app (List.ofFn k.seed))
        (CheckpointCheckedHistory.run k limits caps tries P t))).isNone then 1 else 0

theorem empty_rate_bound (k : KeyInput) (P : CheckpointClearHistory.Producer k)
    (accepted : clearAccepts k.app (List.ofFn k.seed) (CheckpointClearHistory.original k P pinned))
    (p : ℝ) (hp : 0 ≤ p)
    (reached : CheckpointMissCount.ReachedBound k limits caps tries p 64 (CheckpointClearHistory.start k P)) :
    let m := 65 - (CheckpointClearHistory.original k P pinned).steps
    let start := CheckpointClearHistory.start k P
    emptyRate limits caps tries k P ≤ min ((Nat.choose 64 m : ℝ) * p ^ m)
      (min (CheckpointCheckedHistory.mass k limits caps tries 64 start)
        (CheckpointMissCount.meanMisses k limits caps tries 64 start / m)) :=
  le_min (CheckpointMissCount.loss_tail k limits caps tries p hp P accepted reached)
    (le_min (CheckpointCheckedHistory.no_output k limits caps tries P accepted)
      (CheckpointMissCount.loss k limits caps tries P accepted))

variable (z : Seed) (A : Raw)

noncomputable def emptySubmission : ℝ := Id.run do
  let some v := Kind14Arguments.encoding.decode (A.run pinned) | return 0
  let some s := v.check | return 0
  let k := s.key z
  if Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file ≠ some () then return 0
  return emptyRate limits caps tries k (CheckpointClearFileProducer.producer k (replay A v))

noncomputable def falseEmpty : ℝ :=
  if FalseFile z A then emptySubmission limits caps tries z A else 0

attribute [local irreducible] CheckpointCheckedFiles.report in
theorem empty_or_report (bad : FalseFile z A) :
    1 ≤ emptySubmission limits caps tries z A +
      CheckpointCheckedSeeded.success z limits caps tries A := by
  obtain ⟨_,s,hz,decoded,ok,absent⟩ := bad
  cases List.ofFn_injective hz
  obtain ⟨v,enc,check⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
  have read := (Kind14Arguments.encoding.canonical _ v).2 enc
  let k := s.key z
  let B := replay A v
  obtain ⟨same,valid⟩ := submission_value z A v s read check ok
  have noHistory : ¬Kind14Work.hasRun (CheckpointClearFileProducer.submission s.app
      (CheckpointClearFileProducer.original k B)) z := same.symm ▸ absent
  simp only [emptySubmission,read,check,ok,ne_eq,not_true_eq_false,ite_false,Id.run,
    CheckpointCheckedSeeded.success,CheckpointCheckedSeeded.selected_value z limits caps tries A v s read check]
  exact CheckpointCheckedFiles.false_file_outcome k B limits caps tries valid noHistory

theorem seeded_empty {Tape : Type} [Fintype Tape] (attack : Seed → Tape → Raw) :
    (𝔼 u : Seed, 𝔼 t : Tape, if FalseFile u (attack u t) then (1:ℝ) else 0) ≤
      (𝔼 u : Seed, 𝔼 t : Tape, falseEmpty limits caps tries u (attack u t)) +
      (𝔼 u : Seed, 𝔼 t : Tape, chance limits caps tries u (attack u t) hashBytes (atDomain .state)) +
      (𝔼 u : Seed, 𝔼 t : Tape, frequency limits caps tries u (attack u t) 2) +
      𝔼 u : Seed, 𝔼 t : Tape, chance limits caps tries u (attack u t) vectorBytes
        (keySolutionWins 17 (2^19) Params.v1.chainMSIS) := by
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro u _
  apply expect_le_expect
  intro t _
  let R := attack u t
  by_cases bad : FalseFile u R
  · rw [ite_eq_left bad, falseEmpty, ite_eq_left bad]
    have h := (empty_or_report limits caps tries u R bad).trans
      (add_le_add le_rfl (split_false limits caps tries u R bad))
    have later := false_frequency limits caps tries u R bad
    obtain ⟨_,s,hz,decoded,ok,_⟩ := bad
    cases List.ofFn_injective hz
    obtain ⟨v,enc,check⟩ := (Kind14Arguments.decode_iff _ _).mp decoded
    rw [hash_split limits caps tries u R v s ((Kind14Arguments.encoding.canonical _ _).2 enc) check ok,later] at h
    simp only [add_assoc] at h ⊢
    exact h
  · rw [ite_eq_right bad, falseEmpty, ite_eq_right bad]
    have nn (encode win) : 0 ≤ chance limits caps tries u R encode win :=
      expect_nonneg fun _ _ => by split <;> norm_num
    exact add_nonneg (add_nonneg (add_nonneg le_rfl (nn ..))
      (expect_nonneg fun _ _ => by split <;> norm_num)) (nn ..)

end ProtogaLattice.Exec.IVC.CheckpointTargetCollision
