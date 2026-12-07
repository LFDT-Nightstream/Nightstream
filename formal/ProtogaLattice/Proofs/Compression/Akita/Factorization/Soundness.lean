import ProtogaLattice.Spec.Compression.Akita.Factorization.Relation
import ProtogaLattice.Proofs.Compression.Game.SumCheck

/-!
# Soundness of the normalized equality-factored rounds

Akita d50f700 `verify_eq_factored_sumcheck_rounds` receives the nonconstant coefficients
before drawing each challenge and compares the final claim against its oracle. The trajectory
result uses the supplied challenges. The probability bound uses sequential uniform draws.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFactored

open Polynomial Compression Compression.Lib Compression.Game

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {d : ℕ}

theorem false_continues (terminal : List K → K) (honest : List K → K[X])
    (tau : K) (rest point : List K) (claim : K) (message : Fin d → K) (r : K)
    (model : Models d terminal honest (tau :: rest) point)
    (wrong : claim ≠ truth terminal (tau :: rest) point)
    (outside : r ∉ zeros (recovered claim tau message - honest point)) :
    advance claim tau message r ≠ truth terminal rest (point ++ [r]) := by
  obtain ⟨_,evals,_⟩ := model
  have differ : recovered claim tau message ≠ honest point := by
    intro eq
    apply wrong
    rw [← recovered_weighted claim tau message,eq]
    exact congrArg₂ (weighted tau) (evals 0) (evals 1)
  rw [advance_eq,← evals r]
  exact eval_ne_of_not_mem_zeros differ outside

/-- A round changes an incorrect claim to the correct value at a root of the nonzero discrepancy polynomial.
The degree bound and oracle are fixed by the stage; the challenge sequence is unrestricted. -/
def Repair (terminal : List K → K) (honest : List K → K[X]) :
    List (Step K d) → List K → K → Prop
  | [], _, _ => False
  | (tau,message,r) :: rest, point, claim =>
    (claim ≠ truth terminal (tau :: rest.map Prod.fst) point ∧
     advance claim tau message r = truth terminal (rest.map Prod.fst) (point ++ [r]) ∧
     r ∈ zeros (recovered claim tau message - honest point)) ∨
    Repair terminal honest rest (point ++ [r]) (advance claim tau message r)

theorem trajectory (terminal : List K → K) (honest : List K → K[X])
    (steps : List (Step K d)) (point : List K) (claim : K)
    (model : Models d terminal honest (steps.map Prod.fst) point)
    (wrong : claim ≠ truth terminal (steps.map Prod.fst) point) :
    Repair terminal honest steps point claim ∨
      finish steps claim ≠ terminal (point ++ steps.map (fun s => s.2.2)) := by
  induction steps generalizing point claim with
  | nil => exact Or.inr (by simpa [truth,finish] using wrong)
  | cons head steps ih =>
    obtain ⟨tau,msg,r⟩ := head
    by_cases correct : advance claim tau msg r = truth terminal (steps.map Prod.fst) (point ++ [r])
    · refine Or.inl (Or.inl ⟨wrong,correct,?_⟩)
      by_contra outside
      exact false_continues terminal honest tau _ point claim msg r model wrong outside correct
    · rcases ih (point ++ [r]) _ (model.2.2 r) correct with repaired | final
      · exact Or.inl (Or.inr repaired)
      · exact Or.inr (by simpa only [finish,List.map_cons,List.append_assoc,List.cons_append,List.nil_append] using final)

noncomputable def game (d : ℕ) (honest : List K → K[X]) :
    List K → List K → K → Game (List K × K)
  | [], point, claim => .pure (point,claim)
  | tau :: rest, point, claim =>
    .recv (Fin d → K) fun message =>
      .draw K (zeros (recovered claim tau message - honest point)) fun r =>
        game d honest rest (point ++ [r]) (advance claim tau message r)

theorem avoids (terminal : List K → K) (honest : List K → K[X])
    (taus point : List K) (claim : K) (model : Models d terminal honest taus point)
    (wrong : claim ≠ truth terminal taus point) :
    (game d honest taus point claim).Avoids (fun out => out.2 ≠ terminal out.1) := by
  induction taus generalizing point claim with
  | nil => exact wrong
  | cons tau rest ih =>
    intro msg r outside
    exact ih _ _ (model.2.2 r) (false_continues terminal honest _ _ _ _ msg r model wrong outside)

theorem cost (terminal : List K → K) (honest : List K → K[X])
    (taus point : List K) (claim : K) (model : Models d terminal honest taus point) :
    (game d honest taus point claim).CostLe (taus.length * ((d : ℝ) / Fintype.card K)) := by
  induction taus generalizing point claim with
  | nil => simp [game,Game.CostLe]
  | cons tau rest ih =>
    intro msg
    refine ⟨rest.length * ((d : ℝ) / Fintype.card K),?_,fun r => ih _ _ (model.2.2 r)⟩
    have degree := (natDegree_sub_le (recovered claim tau msg) (honest point)).trans
      (max_le (coeffPoly_natDegree _) model.1)
    have charge := density_zeros_le degree
    unfold density at charge
    rw [List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm]
    exact add_le_add_right charge _

theorem uniform_sound (terminal : List K → K) (honest : List K → K[X])
    (taus point : List K) (claim : K) (model : Models d terminal honest taus point)
    (wrong : claim ≠ truth terminal taus point) (s : Strategy (List K × K)) :
    prob s (game d honest taus point claim) (fun out => out.2 = terminal out.1) ≤
      taus.length * ((d : ℝ) / Fintype.card K) := by
  simpa only [ne_eq,not_not] using
    prob_not_le s _ _ _ (avoids terminal honest taus point claim model wrong)
      (cost terminal honest taus point claim model)

end ProtogaLattice.Exec.IVC.Lane.AkitaFactored
