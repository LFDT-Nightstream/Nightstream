import ProtogaLattice.Proofs.History.Checkpoint.Reference.Work

/-! # Selecting a reference file by running the producer at an independent seed -/

namespace ProtogaLattice.Exec.IVC.CheckpointSampledReference
open AdaptiveFoldGame Kind14History CheckpointChosenApplication CheckpointPermutation CheckpointHistoryReplay
  CheckpointBlockWork CheckpointBlockExposure OracleComp OracleSpec Finset Fintype
open scoped Classical BigOperators
variable (schedule : ℕ → Limits) (cap : ℕ → ℕ)
local notation "world" => CheckpointDeployedWorld.world
local notation "O" => RoK.PermQuery.answer world

noncomputable def report (w z : Seed) (referenceRun original : Raw) (bits : CheckpointRescuedFiles.Tape schedule) := do
  let bytes ← lift referenceRun
  CheckpointReferenceReporter.report {bytes} (fun _ => w) schedule cap z original bits

noncomputable def success (w z : Seed) (referenceRun original : Raw) : ℝ :=
  𝔼 t : CheckpointBaseDriver.Coins schedule, 𝔼 b : (schedule 63).Tape,
    if CheckpointReferenceReporter.Wins z (evalWithAnswerFn (answers world)
      (report schedule cap w z referenceRun original (t,b))) then 1 else 0

noncomputable def miss (w z : Seed) (referenceRun original : Raw) : ℝ :=
  CheckpointReferenceReporter.miss {referenceRun.run world} (fun _ => w) schedule cap z original

theorem seeded {T : Type} [Fintype T] [Nonempty T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤ 1 / 2^256 +
      (𝔼 w : Seed, 𝔼 z : Seed, 𝔼 t : T, miss schedule cap w z (attack w t) (attack z t)) +
      (𝔼 w : Seed, 𝔼 z : Seed, 𝔼 t : T, success schedule cap w z (attack w t) (attack z t)) := by
  have point (w z : Seed) (t : T) := CheckpointReferenceReporter.point
    {((attack w t).run world)} (fun _ => w) schedule cap z (attack z t)
  simp only [image_singleton,mem_singleton] at point
  have bound := expect_le_expect (s := univ) fun w _ => expect_le_expect (s := univ) fun z _ =>
    expect_le_expect (s := univ) fun t _ => point w z t
  simp only [Fintype.expect_const,expect_add_distrib] at bound
  have atom (w : Seed) : (𝔼 z : Seed, if z = w then (1:ℝ) else 0) = 1/2^256 := by
    simpa only [eq_comm] using CheckpointSeedBinding.seed_atom w
  simp_rw [atom,Fintype.expect_const] at bound
  simpa only [success,report,evalWithAnswerFn_bind,lift_value,CheckpointReferenceReporter.success,miss,add_assoc] using bound

noncomputable def coverage (referenceRun : Seed → Raw) (original : Raw) : ℝ :=
  𝔼 w : Seed, if (referenceRun w).run world = original.run world ∧
    ∃ s, Kind14Arguments.decode (original.run world) = some s ∧ CheckpointReferenceFiles.accepted s w
    then (1:ℝ) else 0

theorem residual (z : Seed) (referenceRun : Seed → Raw) (original : Raw) :
    (𝔼 w : Seed, miss schedule cap w z (referenceRun w) original) =
      (1 - coverage referenceRun original) * CheckpointRescuedFiles.replayLoss schedule cap z original := by
  let loss := CheckpointRescuedFiles.replayLoss schedule cap z original
  have each (w : Seed) :
      miss schedule cap w z (referenceRun w) original =
        (1 - (if (referenceRun w).run world = original.run world ∧
            ∃ s, Kind14Arguments.decode (original.run world) = some s ∧ CheckpointReferenceFiles.accepted s w
          then (1:ℝ) else 0)) * loss := by
    unfold miss CheckpointReferenceReporter.miss
    cases hit : CheckpointReferenceReporter.lookup {(referenceRun w).run world} (fun _ => w) (original.run world) with
    | some s =>
      obtain ⟨mem,read,ok⟩ := (CheckpointReferenceReporter.lookup_iff _ _ _ s).mp hit
      simp only [mem_singleton] at mem
      simp only [Option.isSome_some,ite_true]
      rw [ite_eq_left ⟨mem.symm,s,read,ok⟩]
      simp
    | none =>
      have absent : ¬((referenceRun w).run world = original.run world ∧
          ∃ s, Kind14Arguments.decode (original.run world) = some s ∧ CheckpointReferenceFiles.accepted s w) := by
        rintro ⟨same,s,read,ok⟩
        have found := (CheckpointReferenceReporter.lookup_iff {(referenceRun w).run world} (fun _ => w) _ s).2
          ⟨mem_singleton.mpr same.symm,read,ok⟩
        simp [hit] at found
      simp [absent,loss]
  simp_rw [each]
  rw [←expect_mul,expect_sub_distrib,Fintype.expect_const]
  rfl

theorem seeded_loss {T : Type} [Fintype T] [Nonempty T] (attack : Seed → T → Raw) :
    (𝔼 z : Seed, 𝔼 t : T, if FalseFile z (attack z t) then (1:ℝ) else 0) ≤ 1 / 2^256 +
      (𝔼 z : Seed, 𝔼 t : T, (1 - coverage (fun w => attack w t) (attack z t)) *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t)) +
      (𝔼 w : Seed, 𝔼 z : Seed, 𝔼 t : T, success schedule cap w z (attack w t) (attack z t)) := by
  have average : (𝔼 w : Seed, 𝔼 z : Seed, 𝔼 t : T, miss schedule cap w z (attack w t) (attack z t)) =
      𝔼 z : Seed, 𝔼 t : T, (1 - coverage (fun w => attack w t) (attack z t)) *
        CheckpointRescuedFiles.replayLoss schedule cap z (attack z t) := by
    rw [expect_comm]
    apply expect_congr rfl
    intro z _
    rw [expect_comm]
    exact expect_congr rfl fun t _ => residual schedule cap z (fun w => attack w t) (attack z t)
  rw [←average]
  exact seeded schedule cap attack


theorem calls (w z : Seed) (referenceRun original : Raw) (R S : ℕ)
    (first : referenceRun.QueryBound R) (second : original.QueryBound S) (bits : CheckpointRescuedFiles.Tape schedule) :
    ((forward (report schedule cap w z referenceRun original bits)).trace O).length ≤
      R + CheckpointReferenceWork.limit {referenceRun.run world} (fun _ => w) cap z S (original.run world) := by
  rw [report,forward_bind,RoK.OracleComp.trace_bind,forward_run,lift_value,List.length_append]
  apply Nat.add_le_add _ (CheckpointReferenceWork.calls _ _ schedule cap z original bits S second)
  rw [forward_lift]
  exact trace_bound _ (first.mapQuery _)

end ProtogaLattice.Exec.IVC.CheckpointSampledReference
