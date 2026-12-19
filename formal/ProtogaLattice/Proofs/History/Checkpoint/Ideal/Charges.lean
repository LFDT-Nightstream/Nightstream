import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Address

/-! # The v1 verifier makes thirty-three challenge queries -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile.Retry
  Finset Fintype RoK ChallengeWords AddressCharge FinalResponse
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64

variable (J : Answers)

theorem round_fees {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) :
    (List.ofFn (rounds p g)).map (fun k => fee (stage J k)) =
      List.replicate n (8/(Q:ℝ)^2) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ,List.map_cons,List.replicate_succ]
    simp only [rounds,Fin.cons_zero,Fin.cons_succ]
    exact congrArg (List.cons _) (ih (.step p (g 0)) (Fin.tail g))

theorem schedule_length (t : Transcript) : (schedule t).length = 33 := by
  simp [schedule,before]

theorem schedule_prices (t : Transcript) :
    (((schedule t).map fun k => fee (stage J k)).filter (· ≠ 0)).Sublist prices := by
  simp only [schedule,before,List.map_append,round_fees]
  simp only [List.map_cons,List.map_nil,
    lastKey,stage,fee,List.filter_append]
  have tail : ([3/(Q:ℝ)^2,1/5^64,0,1/5^64].filter (· ≠ 0)).Sublist
      [3/(Q:ℝ)^2,1/5^64,1/5^64] := by
    have pos : (3:ℝ)/(Q:ℝ)^2 ≠ 0 := by norm_num [Params.v1Modulus_eq]
    simp [pos]
  rw [show ([(0:ℝ)].filter (· ≠ 0)) = [] by simp,List.append_nil]
  exact ((List.filter_sublist).append List.filter_sublist).append tail

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal
