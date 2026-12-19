import ProtogaLattice.Proofs.History.Checkpoint.Honest.Lane

/-! # Agreement with the DR-030 prover, challenges and verifier transcript -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open OracleComp HistoryAddressResume HistoryChallengeSchedule Protocols Relations

variable {q r N M κ l h s k t w : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]
variable (X : LaneHash q r N κ l h s k t) (b deg : ℕ)
  (idx : (Fin l → Bool) ≃ Fin M) (bits : Fin (s+2) ↪ (Fin k → Bool))
  (st : LaneStatement q r N κ l h s k t w)
  (P : StackClaimsProverC q r N l (l+h) k ((s+1)*2) t)
local notation "Q" => P.toLaneC idx bits st.acc
local notation "π₀" => laneFsProof X b deg idx bits st P
local notation "H" => X.toFS.oracle
local notation "oracle" => answer H

set_option maxHeartbeats 1800000 in
theorem lane_agrees :
    let live := lane X b deg idx bits st P
    evalWithAnswerFn oracle live = (π₀,laneChallenges X st π₀) ∧
      runLog oracle live = runLog oracle (HistoryChallengeSchedule.run X st π₀) := by
  intro live
  obtain ⟨hv,hl⟩ := play_agrees X b deg idx bits st P
  obtain ⟨hlo,hhi,h1,h0,hy1,hy0,hf⟩ := laneFsProof_spec X b deg idx bits st P
  simp only [initial] at hv hl
  simp only [laneChallenges] at hlo hhi h1 h0 hy1 hy0 hf
  simp only [live,lane,prepare,HistoryChallengeSchedule.run,evalWithAnswerFn_bind,evalWithAnswerFn_pure,
    runLog_bind,runLog_pure,List.append_assoc,List.nil_append,read_eq,hl,hv,rounds_eq,laneChallenges]
  simp only [StackProof.valueBytes,StackProof.claimBytes] at hy1 hy0 hf ⊢
  rw [← h1,← h0,← hy1,← hy0,← hf]
  simp only [StackClaimsProverC.toLaneC] at hlo hhi
  rw [← hlo,← hhi]
  exact ⟨rfl,rfl⟩

end ProtogaLattice.Exec.IVC.HistoryHonest
