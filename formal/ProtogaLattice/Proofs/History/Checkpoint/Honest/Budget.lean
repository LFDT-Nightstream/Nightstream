import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.VerifierBudget

/-! # Worst-case query cost from adaptive traces without repeated byte addresses -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open OracleComp CheckpointBlockWork CheckpointBlockExposure CheckpointPermutation
  CheckpointVerifierBudget HistoryAddressResume HistoryChallengeSchedule

theorem adaptive_budget {α : Type} (P : Program α) (n : ℕ)
    (cost : ∀ H : Request → List UInt8, let qs := addresses (runLog (answers H) P)
      qs.Nodup ∧ listCost qs ≤ n) :
    MixedBound (simulateQ byteCalls P) n := by
  classical
  induction P using OracleComp.inductionOn generalizing n with
  | pure v =>
    rw [simulateQ_pure]
    exact isQueryBound_pure ..
  | query_bind t next ih =>
    have step (H : Request → List UInt8) :
        let rest := addresses (runLog (answers H) (next (H t)))
        t ∉ rest ∧ rest.Nodup ∧ callBound (.inl t) + listCost rest ≤ n := by
      have h := cost H
      rw [runLog_query_bind] at h
      exact ⟨(List.nodup_cons.mp h.1).1,(List.nodup_cons.mp h.1).2,h.2⟩
    rw [simulateQ_bind,simulateQ_spec_query]
    change MixedBound (liftM (Mixed.query (.inl t)) >>= fun u => simulateQ byteCalls (next u)) n
    apply (isQueryBound_query_bind_iff ..).mpr
    have first := (step (fun _ => [])).2.2
    refine ⟨(Nat.le_add_right _ _).trans first,fun u => ih u _ fun H => ?_⟩
    let G := fun q => if q=t then u else H q
    have info := step G
    have ht : G t = u := ite_eq_left rfl
    simp only [ht] at info
    have eq : runLog (answers G) (next u) = runLog (answers H) (next u) := by
      apply runLog_eq_of_forall_mem_runLog
      intro e he
      have ne : e.1 ≠ t := fun same => info.1 (same ▸ List.mem_map_of_mem he)
      exact ite_eq_right ne
    rw [eq] at info
    exact ⟨info.2.1,Nat.le_sub_of_add_le' info.2.2⟩

end ProtogaLattice.Exec.IVC.HistoryHonest
