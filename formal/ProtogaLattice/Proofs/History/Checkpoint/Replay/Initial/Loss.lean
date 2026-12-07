import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Loss

/-! # Incorrect initial sums in the joint ideal fold experiment -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialLoss
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointRingFork CheckpointJointSum
  CheckpointEndRead CheckpointNestedPair CheckpointPairLoss Finset Fintype
open CheckpointFinalEntry (Words)
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

theorem ring_round (p : Point) : Disjoint (keys a seed p) (CheckpointRound.roundKeys a seed) := by
  apply Finset.disjoint_left.mpr
  intro tr ring round
  obtain ⟨⟨g,ms,j⟩,_,e⟩ := Finset.mem_image.mp round
  have last := CheckpointFoldTree.round_end g.val ((CheckpointRound.roundBytes ms).take (j.val+1))
    (show (CheckpointRound.roundBytes ms).take (j.val+1) ≠ [] by simp [CheckpointRound.roundBytes])
  have eq := Option.some.inj (last.symm.trans ((congrArg List.getLast? e).trans (Finset.mem_filter.mp ring).2))
  exact (by cases p <;> decide +kernel : (HistoryAddressPrefixes.squeeze "sum/r" kindE 1).label ≠ p.request.label) (congrArg Op.label eq)

theorem ring_stack (p : Point) : Disjoint (keys a seed p) (CheckpointValueAddress.keys a seed) := by
  apply Finset.disjoint_left.mpr
  intro tr ring stack
  obtain ⟨⟨k,v,w⟩,_,e⟩ := Finset.mem_image.mp stack
  have last : (CheckpointValueAddress.appendValues k.val v w).getLast? = some (HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3) := by
    simp [CheckpointValueAddress.appendValues]
  have eq := Option.some.inj (last.symm.trans ((congrArg List.getLast? e).trans (Finset.mem_filter.mp ring).2))
  exact (by cases p <;> decide +kernel : (HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3).label ≠ p.request.label) (congrArg Op.label eq)

noncomputable def sample {T : Type} [Fintype T] (put : Oracle → T → Oracle) (stat : Oracle → ℝ) (H : Oracle) := 𝔼 t, stat (put H t)

theorem sample_comm {S T : Type} [Fintype S] [Fintype T] (x : Oracle → S → Oracle) (y : Oracle → T → Oracle)
    (comm : ∀ H s t, y (x H s) t = x (y H t) s) (stat : Oracle → ℝ) :
    sample x (sample y stat) = sample y (sample x stat) := by
  funext H
  unfold sample
  simp_rw [comm]
  exact expect_comm _ _ _

theorem tables_comm {S T : Type} (u v : Finset Transcript) (one : ↥u → S → ℕ → List UInt8)
    (two : ↥v → T → ℕ → List UInt8) (disj : Disjoint u v) (H : Oracle) (s : ↥u → S) (t : ↥v → T) :
    CheckpointTableRetry.oracle v (CheckpointTableRetry.oracle u H one s) two t =
      CheckpointTableRetry.oracle u (CheckpointTableRetry.oracle v H two t) one s := by
  funext tr i
  by_cases mem : tr ∈ u
  · have no := Finset.disjoint_left.mp disj mem
    simp [CheckpointTableRetry.oracle,mem,no]
  · simp [CheckpointTableRetry.oracle,mem]

theorem means (stat : Oracle → ℝ) :
    (fun H => CheckpointRingLoss.mean a seed H (fun G => mean a seed G stat)) =
    (fun H => mean a seed H (fun G => CheckpointRingLoss.mean a seed G stat)) := by
  let σ := field a seed .sigma
  let α := field a seed .alpha
  let stackTable := CheckpointValueLoss.field a seed
  let rounds := CheckpointRoundRoots.field a seed
  have stack (p : Point) (f : Oracle → ℝ) : sample (field a seed p) (sample stackTable f) = sample stackTable (sample (field a seed p) f) :=
    sample_comm _ _ (tables_comm _ _ _ _ (ring_stack a seed p)) f
  have round (p : Point) (f : Oracle → ℝ) : sample (field a seed p) (sample rounds f) = sample rounds (sample (field a seed p) f) :=
    sample_comm _ _ (tables_comm _ _ _ _ (ring_round a seed p)) f
  change sample σ (sample α (sample stackTable (sample rounds stat))) = sample stackTable (sample rounds (sample σ (sample α stat)))
  rw [stack .alpha,round .alpha,stack .sigma,round .sigma]

variable (A : Submitter a seed) (n : ℕ) (xs : Tape Words n)

noncomputable def scalarLoss (H : Oracle) (m k : ℕ) :=
  (𝔼 t : CheckpointReportFork.Table a seed, stackingLoss a seed A n xs k (CheckpointRoundRoots.field a seed H t)) +
  (𝔼 s : CheckpointValueLoss.Table a seed, roundLoss a seed A n xs m (CheckpointValueLoss.field a seed H s))

theorem initial (base : Oracle) (m k mSigma mAlpha : ℕ) :
    CheckpointRingLoss.mean a seed base (fun H => mean a seed H (reported a seed A n xs (WrongStart a seed))) ≤
      mean a seed base (fun H => CheckpointRingLoss.total a seed A n xs H mSigma mAlpha) +
        CheckpointRingLoss.mean a seed base (fun H => scalarLoss a seed A n xs H m k) := by
  have one := expect_le_expect (s := univ) fun s _ => expect_le_expect (s := univ) fun t _ =>
    combined a seed (field a seed .alpha (field a seed .sigma base s) t) A n xs m k
  simp only [expect_add_distrib] at one
  have two := expect_le_expect (s := univ) fun s _ => expect_le_expect (s := univ) fun t _ =>
    CheckpointRingLoss.rows a seed A n xs (CheckpointRoundRoots.field a seed (CheckpointValueLoss.field a seed base s) t) mSigma mAlpha
  have swap := congrFun (means a seed (reported a seed A n xs (NonzeroRow a seed))) base
  change CheckpointRingLoss.mean _ _ _ _ = mean _ _ _ _ at swap
  change mean a seed base (fun H => CheckpointRingLoss.mean _ _ H _) ≤ _ at two
  rw [← swap] at two
  unfold CheckpointRingLoss.mean mean scalarLoss at *
  simp only [expect_add_distrib] at *
  linarith only [one,two]

end ProtogaLattice.Exec.IVC.CheckpointInitialLoss
