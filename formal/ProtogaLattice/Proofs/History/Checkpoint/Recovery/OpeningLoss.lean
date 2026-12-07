import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Retry

/-! # Failed predecessor openings under the seven pre-final ideal tables -/

namespace ProtogaLattice.Exec.IVC.CheckpointOpeningLoss
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission CheckpointSupport CheckpointInitialFork CheckpointInitialSelection
  CheckpointNestedPair CheckpointJointSum CheckpointInitialLoss HistoryFoldCollision Finset Fintype
open HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open CheckpointFinalEntry (Words)
open scoped BigOperators
variable (a : Application) (seed : List UInt8)

theorem key_last (p : Point) {tr : Transcript} (k : tr ∈ keys a seed p) : tr.getLast? = some p.request := by
  obtain ⟨t,_,rfl⟩ := Finset.mem_image.mp k
  cases p <;> simp [Point.ops]

theorem apart (p q : Point) (ne : p ≠ q) : Disjoint (keys a seed p) (keys a seed q) := by
  apply Finset.disjoint_left.mpr; intro tr l r
  have h := congrArg Op.label (Option.some.inj ((key_last a seed p l).symm.trans (key_last a seed q r)))
  cases p <;> cases q <;> first | exact ne rfl | exact (by decide +kernel : _ ≠ _) h

theorem apart_ring (p : Point) (r : CheckpointRingFork.Point) : Disjoint (keys a seed p) (CheckpointRingFork.keys a seed r) := by
  apply Finset.disjoint_left.mpr; intro tr l h
  have neq : p.request.label ≠ r.request.label := by cases p <;> cases r <;> decide +kernel
  exact neq (congrArg Op.label (Option.some.inj ((key_last a seed p l).symm.trans (Finset.mem_filter.mp h).2)))

theorem apart_round (p : Point) : Disjoint (keys a seed p) (CheckpointRound.roundKeys a seed) := by
  apply Finset.disjoint_left.mpr; intro tr l r
  obtain ⟨⟨g,ms,j⟩,_,e⟩ := Finset.mem_image.mp r
  have last := CheckpointFoldTree.round_end g.val ((CheckpointRound.roundBytes ms).take (j.val+1))
    (show (CheckpointRound.roundBytes ms).take (j.val+1) ≠ [] by simp [CheckpointRound.roundBytes])
  have neq : p.request.label ≠ (HistoryAddressPrefixes.squeeze "sum/r" kindE 1).label := by cases p <;> decide +kernel
  exact neq (congrArg Op.label (Option.some.inj ((key_last a seed p l).symm.trans ((congrArg List.getLast? e.symm).trans last))))

theorem apart_stack (p : Point) : Disjoint (keys a seed p) (CheckpointValueAddress.keys a seed) := by
  apply Finset.disjoint_left.mpr; intro tr l s
  obtain ⟨⟨k,v,w⟩,_,rfl⟩ := Finset.mem_image.mp s
  have last : (CheckpointValueAddress.appendValues k.val v w).getLast? = some (HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3) := by simp [CheckpointValueAddress.appendValues]
  have neq : p.request.label ≠ (HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3).label := by cases p <;> decide +kernel
  exact neq (congrArg Op.label (Option.some.inj ((key_last a seed p l).symm.trans last)))

abbrev Stat := Oracle → ℝ
noncomputable abbrev stageMean (p : Point) := sample (field a seed p)
noncomputable def early (f : Stat) := stageMean a seed .alpha (stageMean a seed .beta (stageMean a seed .gamma f))
noncomputable def laterMean (f : Stat) : Stat := fun H => CheckpointRingLoss.mean a seed H (fun G => CheckpointJointSum.mean a seed G f)
noncomputable def other (pt : Point) (f : Stat) : Stat :=
  match pt with
  | .alpha => stageMean a seed .beta (stageMean a seed .gamma f)
  | .beta => stageMean a seed .alpha (stageMean a seed .gamma f)
  | .gamma => stageMean a seed .alpha (stageMean a seed .beta f)

theorem innermost (pt : Point) (f : Stat) : early a seed f = other a seed pt (stageMean a seed pt f) := by
  have swap (p q : Point) (ne : p ≠ q) (g : Stat) : stageMean a seed p (stageMean a seed q g) = stageMean a seed q (stageMean a seed p g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (apart a seed p q ne)) g
  cases pt <;> simp only [early,other]
  · rw [swap .alpha .beta (by decide),swap .alpha .gamma (by decide)]
  · rw [swap .beta .gamma (by decide)]

theorem swap_later (p : Point) (f : Stat) : stageMean a seed p (laterMean a seed f) = laterMean a seed (stageMean a seed p f) := by
  let ring := fun r => sample (CheckpointRingFork.field a seed r)
  let stack := sample (CheckpointValueLoss.field a seed)
  let rounds := sample (CheckpointRoundRoots.field a seed)
  have r (q : CheckpointRingFork.Point) (g : Stat) : stageMean a seed p (ring q g) = ring q (stageMean a seed p g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (apart_ring a seed p q)) g
  have s (g : Stat) : stageMean a seed p (stack g) = stack (stageMean a seed p g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (apart_stack a seed p)) g
  have t (g : Stat) : stageMean a seed p (rounds g) = rounds (stageMean a seed p g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (apart_round a seed p)) g
  change stageMean a seed p (ring .sigma (ring .alpha (stack (rounds f)))) = _
  rw [r,r,s,t]
  rfl

theorem swap_all (f : Stat) : early a seed (laterMean a seed f) = laterMean a seed (early a seed f) := by
  unfold early
  rw [swap_later,swap_later,swap_later]

theorem monotone_sample {T : Type} [Fintype T] (put : Oracle → T → Oracle) : Monotone (sample put) :=
  fun _ _ h H => expect_le_expect fun t _ => h (put H t)

theorem monotone_other (p : Point) : Monotone (other a seed p) := by
  cases p <;> exact (monotone_sample _).comp (monotone_sample _)

theorem monotone_later : Monotone (laterMean a seed) := by
  intro f g eq H
  unfold laterMean CheckpointRingLoss.mean CheckpointJointSum.mean
  repeat' (apply expect_le_expect; intro _ _)
  exact eq _

variable (A : Submitter a seed) (n : ℕ) (xs : Tape Words n)
noncomputable abbrev stat := reported a seed A n xs
def Miss (H : Oracle) (p : Pair a seed) := ¬ CheckpointRingLoss.Collision a seed p ∧
  ¬ p.1.1.Extracted (a.relation seed) (asOpening (witnesses a seed H p))

theorem point (H : Oracle) :
    stat a seed A n xs (Miss a seed) H ≤ stat a seed A n xs (CheckpointEndRead.WrongStart a seed) H + (stat a seed A n xs (Vanishes a seed .alpha) H +
        stat a seed A n xs (Vanishes a seed .beta) H + stat a seed A n xs (Vanishes a seed .gamma) H) := by
  classical
  let P := CheckpointPairLoss.original a seed A n xs H
  change CheckpointPairLoss.mass (∃ p, P = some p ∧ _) ≤ _
  cases h : P with
  | none => simp [stat,reported,← show P = CheckpointPairLoss.original a seed A n xs H from rfl,h,CheckpointPairLoss.mass]
  | some p =>
    simp only [stat,reported,← show P = CheckpointPairLoss.original a seed A n xs H from rfl,h,Option.some.injEq,exists_eq_left']
    by_cases bad : Miss a seed H p
    · have split := CheckpointInitialSelection.split a seed H A n xs p h bad.2
      rcases split.resolve_left bad.1 with e|e|e|e <;> simp only [CheckpointPairLoss.mass,e,bad,ite_true] <;> repeat' split <;> norm_num
    · simp only [CheckpointPairLoss.mass,bad,ite_false]; repeat' split <;> norm_num

noncomputable def laterLoss (m k s t : ℕ) (H : Oracle) :=
  mean a seed H (fun G => CheckpointRingLoss.total a seed A n xs G s t) +
    CheckpointRingLoss.mean a seed H (fun G => scalarLoss a seed A n xs G m k)

noncomputable def rootLoss (p : Point) (m : ℕ) := other a seed p (CheckpointInitialRetry.loss a seed p A n xs m)

theorem charged (p : Point) (m : ℕ) : early a seed (stat a seed A n xs (Vanishes a seed p)) ≤ rootLoss a seed A n xs p m := by
  rw [innermost a seed p]
  exact monotone_other a seed p (fun H => (CheckpointInitialRetry.charged a seed p A n xs m H).1)

theorem early_mono : Monotone (early a seed) :=
  (monotone_sample (field a seed .alpha)).comp ((monotone_sample (field a seed .beta)).comp (monotone_sample (field a seed .gamma)))

theorem sample_add {T : Type} [Fintype T] (put : Oracle → T → Oracle) (f g : Stat) :
    sample put (fun H => f H+g H) = fun H => sample put f H + sample put g H := by
  funext H
  exact expect_add_distrib _ _ _

theorem early_add (f g : Stat) : early a seed (fun H => f H+g H) = fun H => early a seed f H + early a seed g H := by
  unfold early stageMean
  rw [sample_add,sample_add,sample_add]

theorem later_add (f g : Stat) : laterMean a seed (fun H => f H+g H) = fun H => laterMean a seed f H + laterMean a seed g H := by
  funext H
  simp only [laterMean,CheckpointRingLoss.mean,mean,expect_add_distrib]

noncomputable def allTables (f : Stat) := early a seed (laterMean a seed f)
noncomputable def loss (m : Point → ℕ) (rounds stack sigma alpha : ℕ) (H : Oracle) :=
  early a seed (laterLoss a seed A n xs rounds stack sigma alpha) H +
    laterMean a seed (fun G => rootLoss a seed A n xs .alpha (m .alpha) G +
      rootLoss a seed A n xs .beta (m .beta) G + rootLoss a seed A n xs .gamma (m .gamma) G) H

theorem failed_pair (m : Point → ℕ) (rounds stack sigma alpha : ℕ) :
    allTables a seed (stat a seed A n xs (Miss a seed)) ≤ loss a seed A n xs m rounds stack sigma alpha := by
  let err := stat a seed A n xs (CheckpointEndRead.WrongStart a seed)
  let root := fun pt => stat a seed A n xs (Vanishes a seed pt)
  have total := early_mono a seed (monotone_later a seed (point a seed A n xs))
  have main := early_mono a seed (show laterMean a seed err ≤ laterLoss a seed A n xs rounds stack sigma alpha from
    fun H => initial a seed A n xs H rounds stack sigma alpha)
  let subtotal := fun H => root .alpha H + root .beta H + root .gamma H
  have rest := monotone_later a seed (show early a seed subtotal ≤ _ from fun H => by
    simp only [subtotal,early_add]
    exact add_le_add (add_le_add (charged a seed A n xs .alpha (m .alpha) H) (charged a seed A n xs .beta (m .beta) H))
      (charged a seed A n xs .gamma (m .gamma) H))
  intro H
  apply (total H).trans
  change early a seed (laterMean a seed (fun G => err G + subtotal G)) H ≤ _
  rw [later_add,early_add,swap_all a seed subtotal]
  exact add_le_add (main H) (rest H)

end ProtogaLattice.Exec.IVC.CheckpointOpeningLoss
