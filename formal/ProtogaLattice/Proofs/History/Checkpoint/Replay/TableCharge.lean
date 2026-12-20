import ProtogaLattice.Proofs.History.Checkpoint.Replay.StageCoverage
import ProtogaLattice.Proofs.History.Checkpoint.Replay.CertificateRetry
import ProtogaLattice.Proofs.Security.Oracle.AddressCharge

/-! # Fixed-candidate failure under arbitrary query order

Akita (ePrint 2026/1983), Appendix E.2, Claim 1. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry Protocols.IVC Finset Fintype RoK
  ChallengeWords AddressCharge
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet Hit fails

abbrev Book (K : Type) := ∀ k : K, ({j : K // j ≠ k} → Word) → Input

variable {K α : Type} {seed : List UInt8} {s : Statement seed}
  (book : Book K) (A : OracleComp K Word α)

def atKey (J : K → Word) (k : K) : Input := book k fun j => J j.val

theorem at_update (J : K → Word) (k : K) (b : Word) :
    atKey book (Function.update J k b) k = atKey book J k := by
  unfold atKey
  congr 1
  funext j
  exact Function.update_of_ne j.property _ _

def originalLog (J : K → Word) : Log :=
  fun i b => ∃ k ∈ visited A J, atKey book J k = i ∧ J k = b

variable (draw : (K → Word) → Option (Certificate seed s))

def Recorded : Prop := ∀ J y, draw J = some y → Covered (originalLog book A J) y

noncomputable def bill (J : K → Word) : ℝ := ∑ k ∈ visited A J, fee (atKey book J k)

theorem table_hits [Fintype K] (observed : Recorded book A draw) (w : Openings) :
    fixedHit draw w ≤ 𝔼 J, bill book A J := by
  have bound := AddressCharge.charge A (fun J k => fails s w (atKey book J k) (J k))
    (fun J k => fee (atKey book J k)) (by
      intro J k
      simp only [at_update, Function.update_self, Fintype.expect_const]
      exact failure_rate s w _)
  unfold fixedHit
  refine le_trans (expect_le_expect fun J _ => ?_) bound
  split
  · next h =>
    obtain ⟨y,hy,hit⟩ := h
    obtain ⟨i,b,⟨k,hk,hi,hb⟩,bad⟩ := hit_marked _ y w (observed _ _ hy) hit
    subst i
    subst b
    rw [ite_eq_left (show ∃ k ∈ visited A J, fails s w (atKey book J k) (J k) from ⟨k,hk,bad⟩)]
  · split <;> norm_num

theorem bill_le (J : K → Word) (Q : ℕ) (h : A.QueryBound Q) :
    bill book A J ≤ Q * (25/(Params.v1Modulus:ℝ)^2) := by
  unfold bill
  refine le_trans (sum_le_sum fun k _ => fee_bound (atKey book J k)) ?_
  rw [sum_const,nsmul_eq_mul]
  exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (AddressCharge.card_le A J Q h)) (by positivity)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
