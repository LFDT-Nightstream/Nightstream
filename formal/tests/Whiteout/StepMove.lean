import tests.Whiteout.StepFused

/-! # Both integer shifts preserve the running mask at the pivot -/

namespace Whiteout.StepMove
open Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepSpin,`StepFactor,`StepPlan,`StepRange,`StepCuts,
      `CoinGate,`CoinRows,`CoinBudget,`CoinTape,`CoinStage,`LawNonce,`StepFused,`StepMass] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepFused `Whiteout.StepFused
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `startLift (ns ++ `initial) :: s.openDecls }

private def write (u : Lifts) (t : Ticket) (j : Index) (b : ℤ) :=
  Function.update u j ((axis t j).val - 4*b)

private theorem extend {t : Ticket} {n : ℕ} {u : Lifts} (h : Prefix t n u) (hn : n < 64)
    (b : ℤ) (hb : b = 0 ∨ b = 1) : Prefix t (n+1) (write u t (idx n) b) := by
  intro i
  have e : (idx n).val = n := Nat.mod_eq_of_lt hn
  delta write
  by_cases a : i = idx n
  · subst i
    rw [Function.update_self,ite_eq_left (by omega)]
    omega
  · have ne : i.val ≠ n := fun hh => a (Fin.ext (hh.trans e.symm))
    rw [Function.update_of_ne a]
    have hi := h i
    split at hi
    · rw [ite_eq_left (by omega)]; exact hi
    · rw [ite_eq_right (by omega)]; exact hi

private theorem finish {t : Ticket} {n : ℕ} {u : Lifts} (h : Prefix t n u) (hn : 64 ≤ n)
    (w : Witness) (x : Space) :
    actual (axis t) 64 (current w x u) = startLift x + u := by
  funext i
  have e := h i
  rw [ite_eq_left (by omega)] at e
  delta actual offsets startLift current
  dsimp only [Pi.add_apply]
  rw [ite_eq_left i.isLt]
  omega

private theorem moved (w : Witness) (x : Space) (u : Lifts) (t : Ticket) (j : Index)
    (hj : u j = 0) (b : ℤ) :
    let s := stage w t j
    s.dest.symm ((s.source (current w x u)).1, (current w x u).1 j-b) =
      current w x (write u t j b) := by
  change (chart (rot (Witness.s w) j) (j) (axis t j).val).symm
    ((chart (rot (Witness.s w) j) j 0 (current w x u)).1,_) = _
  rw [move]
  refine Prod.ext ?_ (shifted_update _ _ _ _ _ hj).symm
  funext i
  dsimp only [current,write]
  by_cases a : i = j
  · subst i
    rw [Function.update_self,Function.update_self,hj]
    omega
  · rw [Function.update_of_ne a,Function.update_of_ne a]

private theorem choose {X L : Type} (s : Stage X L) (g : X → Gates (2^192)) (x : X)
    (p : Words) :
    resolve s g (some x) p =
      if survives (fields (g x)) p then
        some (s.dest.symm ((s.source x).1,(s.source x).2 - borrow (fields (g x)) p))
      else none := by
  delta resolve survives borrow scaled fields
  dsimp only
  simp only [decide_eq_true_eq]
  conv => lhs; arg 1; rw [and_comm]
  split
  · delta nextDown nextStay
    split
    · rfl
    · rw [sub_zero]; rfl
  · rfl

private theorem single (rust : Bool) (w : Witness) (t : Ticket) (x : Space) (u : Lifts)
    (n : ℕ) (hn : n < 64) (hu : Prefix t n u) (ready : rust = true → Ready x) (p : Words) :
    let a := direct rust w t x u (idx n)
    resolve (stage w t (idx n)) (perLine w t n) (some (current w x u)) p =
      if survives a p then some (current w x (write u t (idx n) (borrow a p))) else none := by
  dsimp only
  rw [choose,direct_eq _ _ _ _ _ _ hn hu ready]
  have hj := unvisited hu (idx n) (Nat.mod_eq_of_lt hn).symm.le
  split
  · exact congrArg some (moved w x u t (idx n) hj _)
  · rfl

end
end Whiteout.StepMove
