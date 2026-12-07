import ProtogaLattice.Proofs.History.Checkpoint.Tree.EndRead

import ProtogaLattice.Proofs.History.Checkpoint.Replay.Value.Address

/-! # Stacking-check discrepancies on the terminal lane readings -/

namespace ProtogaLattice.Exec.IVC.CheckpointValueMix

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork HistoryFoldCollision OracleComp CheckpointNestedPair CheckpointPairSum
  CheckpointTrueRound CheckpointEndRead CheckpointRoundCausal RoK Math Protocols Finset Fintype
open CheckpointGamma (E)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

def mix (lam : Fin 3 → E) (v : Fin 6 → E) : E :=
  ∑ k, eqVal lam (cube ((a.lane seed).bits k)) * v k

open Classical in
theorem mix_bound {F : Type} [Field F] [Fintype F] (bits : Fin 6 ↪ (Fin 3 → Bool)) (v w : Fin 6 → F) (ne : v ≠ w) :
    (𝔼 x : Fin 3 → F, if (∑ k, eqVal x (cube (bits k)) * v k) = ∑ k, eqVal x (cube (bits k)) * w k then (1:ℝ) else 0) ≤
      3/(Fintype.card F : ℝ) := by
  classical
  have card := card_stack_zeros_le bits (univ : Finset F) ne
  rw [Fintype.expect_eq_sum_div_card,Finset.sum_boole]
  simp only [Fintype.piFinset_univ,Finset.card_univ] at card
  have cast := (Nat.cast_le (α := ℝ)).mpr card
  simp only [Nat.cast_pow,Nat.cast_mul,Nat.cast_ofNat] at cast
  simp only [Fintype.card_fun,Fintype.card_fin,Nat.cast_pow]
  refine (div_le_div_of_nonneg_right cast (by positivity)).trans_eq ?_
  norm_num
  field_simp

open Classical in
theorem uniform (v w : Fin 6 → E) (different : v ≠ w) :
    (𝔼 x : Fin 3 → E, if mix a seed x v = mix a seed x w then (1:ℝ) else 0) ≤ 3/(Params.v1Modulus:ℝ)^2 := by
  have h := mix_bound (a.lane seed).bits v w different
  simpa only [mix,E,Fq2.card,Nat.cast_pow] using h

def Revealed (H : Oracle) (p : Pair a seed) :=
  let f := p.1.1
  let w := witnesses a seed H p
  let x := (ch a seed H f).lam
  ctRC f.proof.Y1 ≠ mix a seed x (readings a seed H f 1 w.2) ∨
    ctRC f.proof.Y0 ≠ mix a seed x (readings a seed H f (RqC.toRq f.running.u) w.1)

theorem checked (H : Oracle) (p : Pair a seed) (ok : evalWithAnswerFn (answer H) (check a seed p.1) = true)
    (wrong : WrongRead a seed H p) :
    let f := p.1.1
    let w := witnesses a seed H p
    let x := (ch a seed H f).lam
    Revealed a seed H p ∨
      (f.proof.v1 ≠ readings a seed H f 1 w.2 ∧ mix a seed x f.proof.v1 = mix a seed x (readings a seed H f 1 w.2)) ∨
      (f.proof.v0 ≠ readings a seed H f (RqC.toRq f.running.u) w.1 ∧ mix a seed x f.proof.v0 = mix a seed x (readings a seed H f (RqC.toRq f.running.u) w.1)) := by
  classical
  intro f w x
  have valid := (decision_iff a seed f p.1.2 _).2 ((checked_row a seed H p.1).1 ok)
  simp only [decision,laneHolds,Bool.and_eq_true,decide_eq_true_eq] at valid
  by_cases shown : Revealed a seed H p
  · exact Or.inl shown
  right
  rcases wrong with ⟨i,ne⟩ | ne
  · exact Or.inl ⟨fun same => ne (congrFun same i.castSucc),valid.1.2.1.2.symm.trans (Classical.not_not.mp fun bad => shown (Or.inl bad))⟩
  · exact Or.inr ⟨fun same => ne (congrFun same (Fin.last 5)),valid.1.2.2.symm.trans (Classical.not_not.mp fun bad => shown (Or.inr bad))⟩

end ProtogaLattice.Exec.IVC.CheckpointValueMix
