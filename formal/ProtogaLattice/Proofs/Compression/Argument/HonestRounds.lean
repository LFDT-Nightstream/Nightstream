import ProtogaLattice.Proofs.Compression.Argument.Rounds

/-! # Running the decoded round verifier on a prover's exact messages -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compression.Lib
attribute [local instance] fact_nonSquare_v1

theorem ofFn_take {K : Type} {n : ℕ} (draws : Fin n → K) (i : Fin n) :
    List.ofFn (Fin.take i i.isLt.le draws) = (List.ofFn draws).take i.val := by
  refine List.ext_getElem (by simp) fun j h₁ h₂ => ?_
  rw [List.getElem_take, List.getElem_ofFn, List.getElem_ofFn]
  rfl

theorem toPoly_ofFn {K : Type} [Field K] {n : ℕ} (m : Fin n → K) :
    (UPoly.mk (List.ofFn m)).toPoly = coeffPoly m := by
  induction n with
  | zero => simp [coeffPoly]
  | succ n ih =>
    rw [List.ofFn_succ, UPoly.toPoly_cons, ih]
    simp only [coeffPoly, Fin.sum_univ_succ, Fin.val_zero, pow_zero, mul_one, Fin.val_succ,
      pow_succ, Finset.mul_sum]
    apply congrArg (_ + ·)
    exact Finset.sum_congr rfl fun i _ => by ring

/-- A prover that emits the reference polynomial at every challenge prefix takes the
decoded verifier from the true initial sum to the true final evaluation. -/
theorem checkRounds_honest {d n bound : ℕ} (messages : Fin n → Chunk (d+1)) (draws : Fin n → E)
    {truth : List E → E} {round : List E → Polynomial E} (honest : RoundTruth d bound truth round)
    (startPoint : List E) (fits : startPoint.length + n ≤ bound)
    (correct : ∀ i, coeffPoly (messages i) = round (startPoint ++ (List.ofFn draws).take i.val)) :
    checkRounds messages draws (truth startPoint) = some (truth (startPoint ++ List.ofFn draws)) := by
  induction n generalizing startPoint with
  | zero => simp [checkRounds]
  | succ n ih =>
    have short : startPoint.length < bound := by omega
    have first := correct 0
    simp only [Fin.val_zero, List.take_zero, List.append_nil] at first
    have ok := honest.halves startPoint short
    rw [← first, coeffPoly_check, ← List.sum_ofFn] at ok
    rw [checkRounds, ite_eq_left ok, roundValue_eq, first, honest.binds _ _ short]
    have next := ih (fun i => messages i.succ) (fun i => draws i.succ) (startPoint ++ [draws 0])
      (by simp only [List.length_append, List.length_singleton]; omega) (by
        intro i
        simpa only [List.ofFn_succ (f := draws), Fin.val_succ, List.take_succ_cons,
          List.append_assoc, List.singleton_append] using correct i.succ)
    simpa only [List.ofFn_succ (f := draws), List.append_assoc, List.singleton_append] using next

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
