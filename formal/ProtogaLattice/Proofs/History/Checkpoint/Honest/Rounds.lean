import ProtogaLattice.Proofs.History.Checkpoint.Addresses.ChallengeSchedule
import ProtogaLattice.Implementation.Folding.Lane.Computation.StepSpec

/-! # Adaptive sum-check requests in the verifier's log order -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open OracleComp HistoryAddressResume HistoryChallengeSchedule

variable {q r ℓ : ℕ} [NeZero q] (K : Fin ℓ → ℕ) (P : SumcheckProverC (Fq2 q r) ℓ)

def play : ℕ → Transcript → List (Fq2 q r) → Program (List (Fq2 q r) × Transcript)
  | 0,tr,pre => pure (pre,tr)
  | n+1,tr,pre =>
    if h : pre.length < ℓ then do
      let msg := encodeRound (compress (K ⟨pre.length,h⟩)
        (P ⟨pre.length,h⟩ fun j => pre.getD j.val 0))
      let (bs,tail) ← read (tr.absorb "sum/round" msg) "sum/r" kindE 1 16
      play n tail (pre ++ [sampleE q r bs])
    else pure (pre,tr)

variable (H : Transcript → ℕ → List UInt8)
local notation "oracle" => answer H
local notation "sc" => scRoundsProve H "sum/round" "sum/r" K P

theorem play_value (n : ℕ) (tr : Transcript) (pre : List (Fq2 q r)) :
    evalWithAnswerFn oracle (play K P n tr pre) = sc n tr pre := by
  induction n generalizing tr pre with
  | zero => rfl
  | succ n ih =>
    rw [play,scRoundsProve]
    split
    · simp only [evalWithAnswerFn_bind,read_eq,ih]
    · rfl

theorem play_log (n : ℕ) (tr : Transcript) (pre : List (Fq2 q r)) (size : pre.length+n = ℓ) :
    let rs := (sc n tr pre).1
    let msgs := List.ofFn fun i => encodeRound (compress (K i) (P.msgs (fun j => rs.getD j.val 0) i))
    runLog oracle (play K P n tr pre) =
      runLog oracle (rounds q r tr (msgs.drop pre.length)) := by
  induction n generalizing tr pre with
  | zero =>
    dsimp only
    rw [List.drop_eq_nil_of_le (by simp; omega)]
    rfl
  | succ n ih =>
    have h : pre.length < ℓ := by omega
    let msg := encodeRound (compress (K ⟨pre.length,h⟩) (P ⟨pre.length,h⟩ fun j => pre.getD j.val 0))
    let step := (tr.absorb "sum/round" msg).squeeze H "sum/r" kindE 1 16
    let rest := pre ++ [sampleE q r step.1]
    have size' : rest.length+n = ℓ := by simp [rest]; omega
    let rs := (sc n step.2 rest).1
    obtain ⟨suffix,eq,_⟩ := scRoundsProve_spec H "sum/round" "sum/r" K P n step.2 rest size'
    have prior (j : Fin pre.length) : rs.getD j.val 0 = pre.getD j.val 0 := by
      unfold rs
      rw [eq]
      unfold rest
      rw [List.append_assoc,List.getD_append _ _ _ _ j.isLt]
    let rows := List.ofFn fun i => encodeRound (compress (K i) (P.msgs (fun j => rs.getD j.val 0) i))
    have full : pre.length < rows.length := by simpa [rows]
    have head : rows[pre.length] = msg := by
      unfold rows msg
      rw [List.getElem_ofFn,SumcheckProverC.msgs]
      congr 3
      exact funext prior
    change runLog oracle (play K P (n+1) tr pre) = _
    rw [play,dite_eq_left h,runLog_bind,read_eq]
    simp only [scRoundsProve,dite_eq_left h]
    change _ = runLog oracle (rounds q r tr (rows.drop pre.length))
    rw [List.drop_eq_getElem_cons full,head,rounds,runLog_bind,read_eq]
    rw [show pre.length+1 = rest.length by simp [rest]]
    simp only [runLog_bind,runLog_pure,List.append_nil]
    exact congrArg (_ ++ ·) (ih step.2 rest size')

end ProtogaLattice.Exec.IVC.HistoryHonest
