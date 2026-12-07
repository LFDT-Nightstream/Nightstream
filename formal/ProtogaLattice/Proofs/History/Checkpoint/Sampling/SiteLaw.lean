import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Opening

/-! # Exact fixed-permutation recovery at the selected final checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointSiteLaw
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockSampling
  CheckpointNestedBlock CheckpointBlockFamily CheckpointBlockVisit CheckpointUnusedSampler Finset Fintype
open scoped BigOperators

variable {S V : Type} [Fintype S] [Nonempty S]

noncomputable def reject (probe : S → Option (Option V)) : ℝ :=
  𝔼 s, if (probe s).isNone then (1:ℝ) else 0

noncomputable def contribution (probe : S → Option (Option V)) (score : Option V → ℝ) : ℝ :=
  𝔼 s, ((probe s).map score).getD 0

theorem first_score (probe : S → Option (Option V)) (score : Option V → ℝ) (n : ℕ) :
    (𝔼 bits : Retry.Tape S n, score (CheckpointPathProbe.firstValue probe n bits).1.join) =
      reject probe ^ n * score none + contribution probe score * Retry.calls (reject probe) n := by
  induction n with
  | zero => simp [CheckpointPathProbe.firstValue,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have split (s : S) : (𝔼 rest : Retry.Tape S n, score (CheckpointPathProbe.firstValue probe (n+1) (s,rest)).1.join) =
        ((probe s).map score).getD 0 + (if (probe s).isNone then (1:ℝ) else 0) *
        (𝔼 rest : Retry.Tape S n, score (CheckpointPathProbe.firstValue probe n rest).1.join) := by
      cases hs : probe s <;> simp [hs,CheckpointPathProbe.firstValue]
    simp_rw [split,expect_add_distrib,←expect_mul,ih]
    change contribution probe score + reject probe * _ = _
    rw [pow_succ,Retry.calls]
    ring

omit [Fintype S] [Nonempty S] in
theorem mapped {T : Type} (probe : T → Option V) (draw : S → T) (n : ℕ) (xs : Retry.Tape S n) :
    (CheckpointPathProbe.firstValue probe n (mapTape draw n xs)).1 =
      (CheckpointPathProbe.firstValue (probe ∘ draw) n xs).1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨s,ss⟩ := xs
    cases h : probe (draw s) <;> simp [mapTape,CheckpointPathProbe.firstValue,Function.comp_apply,h,ih]

variable {α : Type} {x : CheckpointPermutation.Block} {h : CheckpointBlockVisits.History}
  (p : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
  (read : World → Option α) (slack : ℕ)

noncomputable def fromWord (y : ↥(available (key x h p) h)) : Option (Option (World × α)) :=
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  let base := e.symm (own x h p room)
  let q := (e (base.1,y)).val
  (read q).map fun row => if decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode base.2.val) then none else some (q,row)

noncomputable def proposal (coin : BitTrial (key x h p) h (padding (key x h p) h slack)) : Option (Option (World × α)) :=
  fromWord p fresh room read (draw (key x h p) h room (padding (key x h p) h slack) coin)

attribute [local irreducible] key bins padding proposal trial

theorem trial_score (score : Option (World × α) → ℝ) (n : ℕ) :
    (𝔼 bits, score (trial p fresh room read slack n bits).1) =
      let one := proposal p fresh room read slack
      reject one ^ n * score none + contribution one score * Retry.calls (reject one) n := by
  let b := key x h p
  let extra := padding b h slack
  let drawOne := draw b h room extra
  let one := proposal p fresh room read slack
  have law := Fintype.expect_equiv (coinsEquiv b h room slack n)
    (fun bits => score (trial p fresh room read slack n bits).1)
    (fun raw => score (attemptRun p fresh room read n (mapTape drawOne n raw)).1) (fun _ => by unfold trial; rfl)
  rw [law]
  refine Eq.trans ?_ (first_score one score n)
  apply congrArg (fun fn => (univ : Finset (Retry.Tape (BitTrial b h extra) n)).expect fn)
  funext raw
  apply congrArg score
  apply congrArg Option.join
  unfold one proposal
  exact mapped _ drawOne n raw

end ProtogaLattice.Exec.IVC.CheckpointSiteLaw
