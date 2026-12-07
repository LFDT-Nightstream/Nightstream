import ProtogaLattice.Proofs.History.Checkpoint.Replay.Probes.Capture

/-! # Stage-address support charged to the original verifier and prover log

Akita Appendix E.1, equation (283), charges each selectable key to a query of the original run.
[Akita](https://eprint.iacr.org/2026/1983.pdf#page=143) -/

namespace ProtogaLattice.Exec.IVC.CheckpointSupport

open OracleComp OracleSpec HistoryAddressResume AdaptiveFoldGame HistoryFoldCollision HistoryJointOracle HistoryByteSubmission
open HistoryAdaptiveFork.ChosenFile (File Submission)

abbrev Oracle := Transcript → ℕ → List UInt8

def reads {α : Type} (H : Oracle) (A : OracleComp Spec α) := (runLog (answer H) A).map (fun e => e.1.1)

theorem same_until_read {α : Type} (H G : Oracle) (A : OracleComp Spec α) (key : Transcript)
    (outside : ∀ tr n, tr ≠ key → G tr n = H tr n) (seen : key ∈ reads G A) : key ∈ reads H A := by
  by_contra miss
  have eq : runLog (answer H) A = runLog (answer G) A := by
    apply runLog_eq_of_forall_mem_runLog
    intro t mem
    apply Eq.symm
    apply outside
    intro hit
    apply miss
    exact List.mem_map.mpr ⟨_,mem,hit⟩
  apply miss
  unfold reads at seen ⊢
  rw [eq]; exact seen

variable (a : Application) (seed : List UInt8)

theorem base_eq (f : File a seed) : HistoryRawRoute.base a seed f = if (a.lane seed).dk.cs.w = 0 then 4 else 5 := by
  unfold HistoryRawRoute.base laneStatementTranscript laneStatementAbsorbs
  split <;> rfl

def stageDepth (i : Fin 33) := (if (a.lane seed).dk.cs.w = 0 then 4 else 5) +
    (HistoryChallengeSchedule.offsets 25)[i.val]'(by exact i.isLt)

theorem verifier_depth (f : File a seed) (i : Fin 33) (tr : Transcript)
    (atSlot : (HistoryRawRoute.addresses a seed f)[i.val]? = some tr) : tr.length = stageDepth a seed i := by
  have same := congrArg (fun xs : List ℕ => xs[i.val]?) (HistoryRawRoute.schedule_depths a seed f)
  simp only [List.getElem?_map,atSlot,Option.map_some] at same
  have bound : i.val < (HistoryChallengeSchedule.offsets 25).length := i.isLt
  simp only [List.getElem?_eq_getElem bound,Option.map_some,Option.some.injEq,base_eq] at same
  exact same

def atDepth (d : ℕ) (xs : List Transcript) := xs.filter fun tr => tr.length == d

theorem single (xs : List Transcript) (d : ℕ) (unique : (xs.map List.length).Nodup) :
    (atDepth d xs).length ≤ 1 := by
  induction xs with
  | nil => simp [atDepth]
  | cons x xs ih =>
    simp only [List.map_cons,List.nodup_cons] at unique
    by_cases equal : x.length = d
    · have empty : atDepth d xs = [] := by
        apply List.filter_eq_nil_iff.mpr
        intro y mem found
        exact unique.1 (List.mem_map.mpr ⟨y,mem,(beq_iff_eq.mp found).trans equal.symm⟩)
      simpa [atDepth,equal] using congrArg List.length empty |>.le
    · simpa [atDepth,equal] using ih unique.2

theorem verifier_count (f : File a seed) (d : ℕ) : (atDepth d (HistoryRawRoute.addresses a seed f)).length ≤ 1 := by
  apply single
  rw [HistoryRawRoute.schedule_depths]
  exact (show (HistoryChallengeSchedule.offsets 25).Nodup by decide).map (fun _ _ h => Nat.add_left_cancel h)

theorem log_count (H : Oracle) (A : Submitter a seed) (d : ℕ) :
    (atDepth d (reads H (checked a seed A))).length ≤ (atDepth d (reads H A)).length+1 := by
  cases got : evalWithAnswerFn (answer H) A with
  | none =>
    have log : runLog (answer H) (checked a seed A) = runLog (answer H) A := by
      simp [checked,runLog_bind,got]
    simp [reads,log]
  | some row =>
    have eq := congrArg (List.map Prod.fst) (verifier_reads a seed H A row got)
    simp only [List.map_append,List.map_map,Function.comp_def] at eq
    change reads H (checked a seed A) = reads H A ++ HistoryRawRoute.addresses a seed row.1 at eq
    rw [eq,atDepth,List.filter_append,List.length_append]
    exact Nat.add_le_add_left (verifier_count a seed row.1 d) _

def selectable (H : Oracle) (A : Submitter a seed) (i : Fin 33) (key : Transcript) : Prop :=
  ∃ (G : Oracle) (row : Submission a seed),
    (∀ tr n, tr ≠ key → G tr n = H tr n) ∧
    evalWithAnswerFn (answer G) (checked a seed A) = some row ∧
    (HistoryRawRoute.addresses a seed row.1)[i.val]? = some key

theorem support_mem (H : Oracle) (A : Submitter a seed) (i : Fin 33) (key : Transcript)
    (supported : selectable a seed H A i key) :
    key ∈ atDepth (stageDepth a seed i) (reads H (checked a seed A)) := by
  obtain ⟨G,row,other,ok,slot⟩ := supported
  have raw := ((returned a seed G A row).mp ok).1
  have log := congrArg (List.map Prod.fst) (verifier_reads a seed G A row raw)
  simp only [List.map_append,List.map_map,Function.comp_def] at log
  change reads G (checked a seed A) = reads G A ++ HistoryRawRoute.addresses a seed row.1 at log
  have seen : key ∈ reads G (checked a seed A) := by
    rw [log]; exact List.mem_append_right _ (List.mem_of_getElem? slot)
  exact List.mem_filter.mpr ⟨same_until_read H G _ key other seen,beq_iff_eq.mpr (verifier_depth a seed row.1 i key slot)⟩

open Classical in
noncomputable def support (H : Oracle) (A : Submitter a seed) (i : Fin 33) :=
  (atDepth (stageDepth a seed i) (reads H (checked a seed A))).toFinset.filter (selectable a seed H A i)

theorem index_support (H : Oracle) (A : Submitter a seed) (i : Fin 33) :
    (∀ key, key ∈ support a seed H A i ↔ selectable a seed H A i key) ∧
      (support a seed H A i).card ≤ (atDepth (stageDepth a seed i) (reads H A)).length+1 := by
  classical
  constructor
  · intro key
    simp only [support,Finset.mem_filter,List.mem_toFinset]
    exact ⟨And.right,fun h => ⟨support_mem a seed H A i key h,h⟩⟩
  · exact (Finset.card_filter_le ..).trans ((List.toFinset_card_le _).trans (log_count a seed H A _))

theorem support_invariant (H G : Oracle) (A : Submitter a seed) (i : Fin 33) (key : Transcript)
    (outside : ∀ tr n, tr ≠ key → G tr n = H tr n) :
    selectable a seed H A i key ↔ selectable a seed G A i key := by
  constructor
  · rintro ⟨K,row,eq,ok,slot⟩
    exact ⟨K,row,fun tr n ne => (eq tr n ne).trans (outside tr n ne).symm,ok,slot⟩
  · rintro ⟨K,row,eq,ok,slot⟩
    exact ⟨K,row,fun tr n ne => (eq tr n ne).trans (outside tr n ne),ok,slot⟩

open Finset Fintype
open scoped BigOperators

theorem mean_support {τ : Type} [Fintype τ] [Nonempty τ] (oracle : τ → Oracle)
    (submit : τ → Submitter a seed) (i : Fin 33) :
    (𝔼 t, ((support a seed (oracle t) (submit t) i).card : ℝ)) ≤
      (𝔼 t, ((atDepth (stageDepth a seed i) (reads (oracle t) (submit t))).length : ℝ)) + 1 := by
  have bound := expect_le_expect (s := univ) fun t _ =>
    (show ((support a seed (oracle t) (submit t) i).card : ℝ) ≤
        ((atDepth (stageDepth a seed i) (reads (oracle t) (submit t))).length : ℝ)+1 by
      exact_mod_cast (index_support a seed (oracle t) (submit t) i).2)
  simpa only [expect_add_distrib,Fintype.expect_const] using bound

end ProtogaLattice.Exec.IVC.CheckpointSupport
