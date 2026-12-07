import ProtogaLattice.Spec.Compression.Argument.Syntax
import ProtogaLattice.Proofs.Compression.Game.SumCheck
import ProtogaLattice.Foundations.Polynomials.Computation.UPoly

/-!
# Sum-checks on the decoded kind-15 argument

`compress/sumcheck.rs::check` reads coefficients constant first, checks the sum at zero and one,
and evaluates the message at the next transcript challenge. `compress/verifier.rs::draws`
produces one challenge per message. The degree is 8 for fresh runs, 3 for the main argument
and 2 for the key.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument

open Circuit Compression Compression.Lib
attribute [local instance] fact_nonSquare_v1

/-- Evaluate the constant-first coefficients using the verifier's Horner recurrence. -/
def roundValue {w : ℕ} (message : Chunk w) (challenge : E) : E :=
  UPoly.eval challenge ⟨List.ofFn message⟩

theorem roundValue_eq {w : ℕ} (message : Chunk w) (challenge : E) :
    roundValue message challenge = (coeffPoly message).eval challenge := by
  rw [coeffPoly_eval]
  induction w with
  | zero => simp [roundValue, UPoly.eval]
  | succ w ih =>
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ, ← mul_assoc,
      ← Finset.sum_mul]
    simp only [roundValue, UPoly.eval, List.ofFn_succ, List.foldr_cons]
    rw [← ih (fun i => message i.succ)]
    exact congrArg (message 0 + ·) (mul_comm ..)

/-- Run `compress::sumcheck::check` on equally many decoded messages and replayed challenges. -/
def checkRounds {d : ℕ} : {n : ℕ} → (Fin n → Chunk (d+1)) → (Fin n → E) → E → Option E
  | 0, _, _, claim => some claim
  | n+1, messages, draws, claim =>
    let message := messages 0
    if message 0 + (List.ofFn message).sum = claim then
      checkRounds (n := n) (fun i => messages i.succ) (fun i => draws i.succ)
        (roundValue message (draws 0))
    else none

/-- Every end condition of the ideal sum-check holds for the result on these exact wire messages
and draws, including rejection. The hypothesis concerns all paths of the existing ideal game. -/
theorem checkRounds_ends {d n : ℕ} (messages : Fin n → Chunk (d+1)) (draws : Fin n → E)
    (round : List E → Polynomial E) (startPoint : List E) (claim : E) (Q : Option (List E × E) → Prop)
    (ends : (Game.sumcheck d round n startPoint claim).Ends Q) :
    Q ((checkRounds messages draws claim).map (fun v => (startPoint ++ List.ofFn draws, v))) := by
  induction n generalizing startPoint claim with
  | zero => simpa [checkRounds, Game.sumcheck, Game.Ends] using ends
  | succ n ih =>
    specialize ends (messages 0)
    simp only [coeffPoly_check, ← List.sum_ofFn] at ends
    rw [checkRounds]
    split
    · rename_i ok
      rw [ite_eq_left ok] at ends
      have next := ih (fun i => messages i.succ) (fun i => draws i.succ) (startPoint ++ [draws 0])
        (roundValue (messages 0) (draws 0)) (by rw [roundValue_eq]; exact ends (draws 0))
      simpa only [List.ofFn_succ (f := draws), List.append_assoc, List.singleton_append] using next
    · rename_i bad
      rw [ite_eq_right bad] at ends
      exact ends

/-- Transfer an ideal sum-check postcondition to a wire transcript whose draws avoid the
annotated roots at their respective message prefixes. -/
theorem checkRounds_avoids {d n : ℕ} (messages : Fin n → Chunk (d+1)) (draws : Fin n → E)
    (round : List E → Polynomial E) (startPoint : List E) (claim : E) (Q : Option (List E × E) → Prop)
    (avoids : (Game.sumcheck d round n startPoint claim).Avoids Q)
    (outside : ∀ i : Fin n, draws i ∉ zeros (coeffPoly (messages i) -
      round (startPoint ++ (List.ofFn draws).take i.val))) :
    Q ((checkRounds messages draws claim).map (fun v => (startPoint ++ List.ofFn draws, v))) := by
  induction n generalizing startPoint claim with
  | zero => simpa [checkRounds, Game.sumcheck, Game.Avoids] using avoids
  | succ n ih =>
    specialize avoids (messages 0)
    simp only [coeffPoly_check, ← List.sum_ofFn] at avoids
    rw [checkRounds]
    split
    · rename_i ok
      rw [ite_eq_left ok] at avoids
      have first := outside 0
      simp only [Fin.val_zero, List.take_zero, List.append_nil] at first
      have next := ih (fun i => messages i.succ) (fun i => draws i.succ) (startPoint ++ [draws 0])
        (roundValue (messages 0) (draws 0)) (by rw [roundValue_eq]; exact avoids (draws 0) first) (by
          intro i
          simpa only [List.ofFn_succ (f := draws), Fin.val_succ, List.take_succ_cons,
            List.append_assoc, List.singleton_append] using outside i.succ)
      simpa only [List.ofFn_succ (f := draws), List.append_assoc, List.singleton_append] using next
    · rename_i bad
      rw [ite_eq_right bad] at avoids
      exact avoids

/-- If a false starting sum reaches the true final value, one of the supplied challenges is
a root of a nonzero round difference at its actual prefix. This statement is deterministic. -/
theorem checkRounds_collision {d n bound : ℕ} (messages : Fin n → Chunk (d+1)) (draws : Fin n → E)
    {truth : List E → E} {round : List E → Polynomial E} (honest : RoundTruth d bound truth round)
    (startPoint : List E) (claim : E) (fits : startPoint.length + n ≤ bound)
    (falseClaim : claim ≠ truth startPoint)
    (finish : checkRounds messages draws claim = some (truth (startPoint ++ List.ofFn draws))) :
    ∃ i : Fin n, draws i ∈ zeros (coeffPoly (messages i) -
      round (startPoint ++ (List.ofFn draws).take i.val)) := by
  by_contra! missed
  have avoids := Game.sumcheck_avoids d bound truth round honest n startPoint claim fits
  have result := checkRounds_avoids messages draws round startPoint claim _ avoids missed
  rw [finish, Option.map_some] at result
  exact result _ _ rfl falseClaim rfl

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument
