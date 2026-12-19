import ProtogaLattice.Proofs.History.Checkpoint.Honest.Rounds

/-! # A lane prover that queries the byte oracle as each message becomes available -/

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

def prepare :
    Program (StackProof q r N l h (mergedKh b deg) (mergedKh b deg) (s+2) t ×
      Transcript × (List UInt8 → List UInt8 → StackChallenges q r N l (l+h) k)) := do
  let (ab,tr₁) ← read (laneStatementTranscript X.digest st) "sum/alpha" kindE (l+h) (16*(l+h))
  let (bb,tr₂) ← read tr₁ "sum/beta" kindE l (16*l)
  let (gb,tr₃) ← read tr₂ "sum/gamma" kindE 1 16
  let α := sampleEs q r (l+h) ab
  let β := sampleEs q r l bb
  let γ := sampleE q r gb
  let SC := (P.sc α β γ).run
  let (rs,tr₄) ← play (laneDeg (l+h) b deg) SC (l+h) tr₃ []
  let ρ := fun i : Fin (l+h) => rs.getD i.val 0
  let v1 := (Q).v1 α β γ ρ
  let v0 := (Q).v0 α β γ ρ
  let (lb,tr₅) ← read (tr₄.absorb "sum/values" (encodeRound v1 ++ encodeRound v0)) "sum/lambda" kindE k (16*k)
  let lam := sampleEs q r k lb
  let Y1 := (Q).Y1 α β γ ρ lam
  let Y0 := (Q).Y0 α β γ ρ lam
  let (sb,tr₆) ← read (tr₅.absorb "sum/claims" (RqC.encodeVec Y1 ++ RqC.encodeVec Y0)) "fold/sigma" kindC 1 40
  let (db,tr₇) ← read tr₆ "fold/delta" kindC 1 40
  let σ := sampleChallenge q N sb
  let δ := sampleChallenge q N db
  let F := (Q).F ((α,β,γ,ρ),lam) σ δ
  let lo := fun j => compress (mergedKh b deg) (SC.msgs ρ (Fin.castAdd h j))
  let hi := fun j => compress (mergedKh b deg) (SC.msgs ρ (Fin.natAdd l j))
  return (⟨lo,hi,v1,v0,Y1,Y0,F⟩,tr₇.absorb "fold/F" (RqC.encodeVec F),
    fun fb cb => ⟨α,β,γ,ρ,lam,σ,δ,sampleChallenge q N fb,sampleChallenge q N cb⟩)

def lane :
    Program (StackProof q r N l h (mergedKh b deg) (mergedKh b deg) (s+2) t ×
      StackChallenges q r N l (l+h) k) := do
  let (π,tr,finish) ← prepare X b deg idx bits st P
  let (fb,tr₈) ← read tr "fold/alpha" kindC 1 40
  let (cb,_) ← read tr₈ "fold/c" kindC 1 40
  return (π,finish fb cb)

def initial :=
  let (ab,tr₁) := (laneStatementTranscript X.digest st).squeeze H "sum/alpha" kindE (l+h) (16*(l+h))
  let (bb,tr₂) := tr₁.squeeze H "sum/beta" kindE l (16*l)
  let (gb,tr₃) := tr₂.squeeze H "sum/gamma" kindE 1 16
  ((P.sc (sampleEs q r (l+h) ab) (sampleEs q r l bb) (sampleE q r gb)).run,tr₃)

theorem play_agrees :
    let start := initial X st P
    let live := play (laneDeg (l+h) b deg) start.1 (l+h) start.2 []
    let fixed := rounds q r start.2 (π₀).roundBytes
    evalWithAnswerFn oracle live = evalWithAnswerFn oracle fixed ∧
      runLog oracle live = runLog oracle fixed := by
  intro start live fixed
  let K := laneDeg (l+h) b deg
  let out := scRoundsProve H "sum/round" "sum/r" K start.1 (l+h) start.2 []
  have eq : (π₀).roundBytes = List.ofFn fun i =>
      encodeRound (compress (K i) (start.1.msgs (fun j => out.1.getD j.val 0) i)) := by
    unfold K
    rw [laneRoundBytes_eq]
    simp only [StackProof.roundBytes,laneFsProof,withTab,withTab₂,withTabBy,out,K,start,initial]
  obtain ⟨suffix,h1,h2⟩ := scRoundsProve_spec H "sum/round" "sum/r" K start.1 (l+h) start.2 [] (by simp)
  simp only [List.nil_append,List.length_nil,List.drop_zero] at h1 h2
  unfold fixed live
  rw [eq,play_value,rounds_eq,h2,← h1]
  exact ⟨rfl,play_log K start.1 H (l+h) start.2 [] (by simp)⟩

end ProtogaLattice.Exec.IVC.HistoryHonest
