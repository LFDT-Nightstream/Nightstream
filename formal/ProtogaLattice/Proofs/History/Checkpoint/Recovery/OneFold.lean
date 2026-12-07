import ProtogaLattice.Proofs.History.Checkpoint.Recovery.OpeningLoss

/-! # Recovering a predecessor from a checked submission under independent ideal tables -/

namespace ProtogaLattice.Exec.IVC.CheckpointOneFold
open AdaptiveFoldGame HistoryAddressResume CheckpointSupport CheckpointOpeningLoss CheckpointInitialFork CheckpointInitialLoss HistoryFoldCollision Finset Fintype
open scoped BigOperators
variable (a : Application) (seed : List UInt8)
noncomputable abbrev finalField (base : Oracle) := CheckpointTableRetry.oracle _ base (CheckpointFinalEntry.entry a seed)
noncomputable abbrev finalMean := sample (finalField a seed)
theorem final_key {tr : Transcript} (k : tr ∈ CheckpointFinalEntry.keys a seed) :
    tr.getLast? = some LaneFinalFork.request := by
  obtain ⟨⟨g,p⟩,_,rfl⟩ := Finset.mem_image.mp k
  simp [CheckpointFinalEntry.suffix,HistoryAddressPrefixes.blocks,LaneFinalFork.request,
    HistoryAddressPrefixes.squeeze]
theorem separate (u : Finset Transcript) (op : Op) (last : ∀ x ∈ u, x.getLast? = some op)
    (ne : op.label ≠ LaneFinalFork.request.label) : Disjoint u (CheckpointFinalEntry.keys a seed) := by
  apply Finset.disjoint_left.mpr; intro tr l r
  exact ne (congrArg Op.label (Option.some.inj ((last tr l).symm.trans (final_key a seed r))))
theorem final_all (f : Stat) : allTables a seed (finalMean a seed f) = finalMean a seed (allTables a seed f) := by
  let ring := fun r => sample (CheckpointRingFork.field a seed r)
  let stack := sample (CheckpointValueLoss.field a seed)
  let rounds := sample (CheckpointRoundRoots.field a seed)
  have e (p : Point) (g : Stat) : stageMean a seed p (finalMean a seed g) = finalMean a seed (stageMean a seed p g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (separate a seed _ _ (fun _ => key_last a seed p) (by cases p <;> decide +kernel))) g
  have r (q : CheckpointRingFork.Point) (g : Stat) : ring q (finalMean a seed g) = finalMean a seed (ring q g) :=
    sample_comm _ _ (tables_comm _ _ _ _ (separate a seed _ q.request (fun _ h => (Finset.mem_filter.mp h).2) (by cases q <;> decide +kernel))) g
  have s (g : Stat) : stack (finalMean a seed g) = finalMean a seed (stack g) := by
    refine sample_comm _ _ (tables_comm _ _ _ _ ?_) g
    refine separate a seed _ (HistoryAddressPrefixes.squeeze "sum/lambda" kindE 3) ?_ (by decide +kernel)
    intro tr h; obtain ⟨⟨k,v,w⟩,_,rfl⟩ := Finset.mem_image.mp h
    simp [CheckpointValueAddress.appendValues]
  have t (g : Stat) : rounds (finalMean a seed g) = finalMean a seed (rounds g) := by
    refine sample_comm _ _ (tables_comm _ _ _ _ ?_) g
    refine separate a seed _ (HistoryAddressPrefixes.squeeze "sum/r" kindE 1) ?_ (by decide +kernel)
    intro tr h; obtain ⟨⟨k,ms,j⟩,_,eq⟩ := Finset.mem_image.mp h
    exact (congrArg List.getLast? eq.symm).trans (CheckpointFoldTree.round_end k.val ((CheckpointRound.roundBytes ms).take (j.val+1)) (by simp [CheckpointRound.roundBytes]))
  change stageMean a seed .alpha (stageMean a seed .beta (stageMean a seed .gamma (ring .sigma (ring .alpha (stack (rounds (finalMean a seed f))))))) = _
  rw [t,s,r,r,e,e,e]
  rfl

theorem sample_avg {T X : Type} [Fintype T] [Fintype X] (put : Oracle → T → Oracle) (g : X → Stat) :
    sample put (fun H => 𝔼 x, g x H) = fun H => 𝔼 x, sample put (g x) H := by
  funext H
  exact expect_comm _ _ _

theorem all_avg {X : Type} [Fintype X] (g : X → Stat) :
    allTables a seed (fun H => 𝔼 x, g x H) = fun H => 𝔼 x, allTables a seed (g x) H := by
  let ring := fun r => CheckpointRingFork.field a seed r
  let stack := CheckpointValueLoss.field a seed
  let rounds := CheckpointRoundRoots.field a seed
  change sample (CheckpointInitialSelection.field a seed .alpha) (sample (CheckpointInitialSelection.field a seed .beta) (sample (CheckpointInitialSelection.field a seed .gamma) (sample (ring .sigma) (sample (ring .alpha) (sample stack (sample rounds (fun H => 𝔼 x, g x H))))))) = _
  iterate 7 rw [sample_avg]
  rfl
open AdaptiveFoldGame HistoryAddressResume HistoryByteSubmission HistoryJointOracle CheckpointSupport CheckpointOpeningLoss
  CheckpointNestedPair CheckpointPairLoss CheckpointJointSum CheckpointInitialLoss HistoryFoldCollision OracleComp Finset Fintype
open _root_.ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile.Retry (Tape)
open CheckpointFinalEntry (Words)
open scoped BigOperators
variable (A : Submitter a seed) (b : HistoryRawPath.Blocks)
noncomputable def accepted (H : Oracle) :=
  mass (evalWithAnswerFn (answer H) (CheckpointReportFork.validate a seed id A)).isSome
noncomputable def recovered (n : ℕ) (xs : Tape Words n) (H : Oracle) :=
  let original := evalWithAnswerFn (answer H) (CheckpointReportFork.validate a seed id A)
  let out := evalWithAnswerFn (answer H) (CheckpointPredecessor.extract a seed A b n xs 0 0 PUnit.unit)
  CheckpointPredecessor.credit a seed original out.1

theorem rejected (H : Oracle) (n : ℕ) (xs : Tape Words n) :
    mass (original a seed A n xs H).isSome ≤ recovered a seed A b n xs H + reported a seed A n xs (Miss a seed) H := by
  classical
  let out := (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1
  have pairEq : original a seed A n xs H = out := by
    simp only [original,reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map,out]
  have per := CheckpointPredecessor.per_run a seed A b H n xs 0 0
  change (if out.isSome then (1:ℝ) else 0) - CheckpointPredecessor.pathCharge a seed A b H 0 0 out =
    𝔼 bits, CheckpointPredecessor.credit a seed _ (evalWithAnswerFn (answer H) (CheckpointPredecessor.extract a seed A b n xs 0 0 bits)).1 at per
  have same (bits : Tape (HistoryAdaptiveFork.ChosenFile.Retry.Bits 0) 0) : bits = PUnit.unit := by cases bits; rfl
  simp only [same,Fintype.expect_const] at per
  change _ - _ = recovered a seed A b n xs H at per
  rw [reported,pairEq,← per,mass_bool]
  suffices h : CheckpointPredecessor.pathCharge a seed A b H 0 0 out ≤ mass (∃ p, out = some p ∧ Miss a seed H p) by linarith
  cases h : out with
  | none => simp [CheckpointPredecessor.pathCharge,mass]
  | some p =>
    obtain ⟨r,x,s⟩ := p
    simp only [CheckpointPredecessor.pathCharge,Option.some.injEq,exists_eq_left',pow_zero]
    split
    · rename_i need
      apply le_of_eq
      symm
      apply ite_eq_left
      have key := (CheckpointFinalFork.row_evidence a seed id A H n xs r s x h).2.2.1
      refine ⟨fun col => col.1 need.1,?_⟩
      let k := HistoryAdaptiveFork.checkpoint a seed r.1
      let G := CheckpointFinalFork.replace H k x
      let l := CheckpointPredecessor.leafOf a seed (sampleChallenge Params.v1Modulus 64 (H k 40)) r
      let v := CheckpointPredecessor.leafOf a seed (CheckpointFinalEntry.decode x) s
      have orig : CheckpointLeaf.read a seed H r = l := by simp [l,k,CheckpointPredecessor.leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value]
      have alt : CheckpointLeaf.read a seed G s = v := by
        simp only [v,CheckpointPredecessor.leafOf,CheckpointLeaf.read,CheckpointFinalEntry.value,show HistoryAdaptiveFork.checkpoint a seed s.1 = k from key]
        have val : G k 40 = Duplex.bytesOfElems (List.ofFn x) := by
          simp [G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry,CheckpointFinalFork.bytes,Circuit.length_bytesOfElems]
        rw [val,show sampleChallenge Params.v1Modulus 64 (Duplex.bytesOfElems (List.ofFn x)) = CheckpointFinalEntry.decode x from sampleChallenge_elems (by decide) x]
      intro opened
      have uv : witnesses a seed H (r,x,s) = CheckpointPredecessor.candidate l v :=
        congrArg₂ CheckpointPredecessor.candidate orig alt
      rw [uv] at opened
      exact Bool.noConfusion (((CheckpointPredecessor.accepts_iff a seed r.1 l v).2 opened).symm.trans need.2)
    · unfold mass; split <;> norm_num

set_option maxHeartbeats 1200000 in
theorem missing (base : Oracle) (n : ℕ) :
    finalMean a seed (accepted a seed A) base ≤
      finalMean a seed (fun H => (𝔼 xs : Tape Words n, (recovered a seed A b n xs H + reported a seed A n xs (Miss a seed) H))) base +
        CheckpointFinalFork.readBound a seed id A base * CheckpointFinalFork.loss n := by
  have p := expect_le_expect (s := univ) fun (t : CheckpointFinalFork.Table a seed) _ =>
    expect_le_expect (s := univ) fun (xs : Tape Words n) _ => rejected a seed A b (finalField a seed base t) n xs
  simp only [mass_bool] at p
  simp only [original,reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] at p
  unfold finalMean sample accepted
  simp only [mass_bool]
  exact sub_le_iff_le_add.mp ((CheckpointFinalFork.bounded a seed id A base n).1.trans p)

noncomputable def finalReadLoss (n : ℕ) (H : Oracle) :=
  CheckpointFinalFork.readBound a seed id A H * CheckpointFinalFork.loss n

noncomputable def runMean {n : ℕ} (g : Tape Words n → Stat) := finalMean a seed (fun H => 𝔼 xs, allTables a seed (g xs) H)

attribute [local irreducible] CheckpointOpeningLoss.loss finalReadLoss recovered accepted reported
  CheckpointFinalEntry.keys CheckpointRingFork.keys CheckpointRound.roundKeys CheckpointValueAddress.keys
set_option maxRecDepth 3000 in
theorem extraction (base : Oracle) (n : ℕ) (m : CheckpointInitialFork.Point → ℕ)
    (rounds stack sigma alpha : ℕ) :
    allTables a seed (finalMean a seed (accepted a seed A)) base ≤
      runMean a seed (recovered a seed A b n) base +
      finalMean a seed (fun H => 𝔼 xs : Tape Words n, CheckpointOpeningLoss.loss a seed A n xs m rounds stack sigma alpha H) base +
      allTables a seed (finalReadLoss a seed A n) base := by
  let bad := fun xs : Tape Words n => reported a seed A n xs (Miss a seed)
  let both := fun xs : Tape Words n => fun H => recovered a seed A b n xs H + bad xs H
  have add (f g : Stat) : allTables a seed (fun H => f H + g H) = fun H => allTables a seed f H + allTables a seed g H := by
    unfold allTables
    rw [later_add,early_add]
  have initial : finalMean a seed (accepted a seed A) ≤ fun H =>
      finalMean a seed (fun G => 𝔼 xs, both xs G) H + finalReadLoss a seed A n H :=
    fun H => by simpa only [finalReadLoss] using missing a seed A b H n
  have h := early_mono a seed (monotone_later a seed initial) base
  apply h.trans
  change allTables a seed (fun H => finalMean a seed (fun G => 𝔼 xs, both xs G) H + finalReadLoss a seed A n H) base ≤ _
  rw [add,final_all,all_avg]
  refine add_le_add_left ?_ _
  have bound (xs : Tape Words n) : allTables a seed (both xs) ≤ fun H =>
      allTables a seed (recovered a seed A b n xs) H + CheckpointOpeningLoss.loss a seed A n xs m rounds stack sigma alpha H := by
    unfold both
    rw [add]
    exact fun H => add_le_add_right (failed_pair a seed A n xs m rounds stack sigma alpha H) _
  unfold runMean
  unfold finalMean
  unfold sample
  rw [← expect_add_distrib]
  apply expect_le_expect
  intro table _
  let H := finalField a seed base table
  rw [← expect_add_distrib]
  exact expect_le_expect fun xs _ => bound xs H

noncomputable def attempts (n : ℕ) (xs : Tape Words n) (H : Oracle) : ℝ :=
  let out := evalWithAnswerFn (answer H) (CheckpointPredecessor.extract a seed A b n xs 0 0 PUnit.unit)
  (out.2.1 : ℝ) + out.2.2

theorem attempts_bound (base : Oracle) (n : ℕ) :
    runMean a seed (attempts a seed A b n) base ≤ allTables a seed (CheckpointFinalFork.readBound a seed id A) base := by
  have point (H : Oracle) : finalMean a seed (fun G => 𝔼 xs, attempts a seed A b n xs G) H ≤ CheckpointFinalFork.readBound a seed id A H := by
    have w := CheckpointPredecessor.work a seed A b H n 0 0
    have zero (G : Oracle) (p) : CheckpointPredecessor.pathWork a seed A b G 0 0 p = 0 := by
      cases p with
      | none => rfl
      | some p => rcases p with ⟨r,x,s⟩; simp [CheckpointPredecessor.pathWork,HistoryAdaptiveFork.ChosenFile.Retry.calls]
    have same (bits : Tape (HistoryAdaptiveFork.ChosenFile.Retry.Bits 0) 0) : bits = PUnit.unit := by cases bits; rfl
    simpa only [same,zero,Fintype.expect_const,add_zero,finalMean,sample,attempts] using w
  have h := early_mono a seed (monotone_later a seed point) base
  change allTables a seed (finalMean a seed (fun G => 𝔼 xs, attempts a seed A b n xs G)) base ≤ _ at h
  rw [final_all,all_avg] at h
  exact h

end ProtogaLattice.Exec.IVC.CheckpointOneFold
