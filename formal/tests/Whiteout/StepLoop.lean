import tests.Whiteout.StepMove
import tests.Whiteout.StepSupport

/-! # A constant-length shift loop with an accumulated survival bit -/

namespace Whiteout.StepLoop
open Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepSpin,`StepFactor,`StepPlan,`StepRange,`StepCuts,
      `CoinGate,`CoinRows,`CoinTape,`CoinStage,`LawNonce,`LawTransport,`StepFused,`StepMass,
      `StepMove,`StepSupport] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.StepFused `Whiteout.StepFused
  Lean.Elab.Command.modifyScope fun s =>
    { s with openDecls := .explicit `startLift (ns ++ `initial) :: s.openDecls }

private abbrev State := ℕ × Lifts × Bool
variable (rust : Bool) (w : Witness) (t : Ticket) (x : Space)

private def stepAt (r : State) (p : Words) : State :=
  let j := idx r.1
  let a := direct rust w t x r.2.1 j
  (r.1+1, if r.1 < 64 then (write r.2.1 t j (borrow a p), r.2.2 && survives a p) else r.2)

private def project (r : State) : ℕ × Option Space :=
  (r.1, if r.2.2 then some (current w x r.2.1) else none)

private def advanceAt :=
  advance (Plan.steps (plan w) t) (perLine w t) 64

private theorem invariant (r : State) (h : Prefix t r.1 r.2.1) (p : Words) :
    Prefix t (stepAt rust w t x r p).1 (stepAt rust w t x r p).2.1 := by
  delta stepAt
  dsimp only
  split
  · next hn => apply extend h hn; delta borrow; split <;> simp
  · next hn =>
    intro i
    have e := h i
    rw [ite_eq_left (by omega)] at e
    rw [ite_eq_left (by omega)]
    exact e

private theorem commute (readyX : rust = true → Ready x)
    (r : State) (h : Prefix t r.1 r.2.1) (p : Words) :
    advanceAt w t (project w x r) p = project w x (stepAt rust w t x r p) := by
  rcases r with ⟨n,u,ok⟩
  by_cases hn : n < 64
  · delta advanceAt advance project stepAt
    dsimp only
    simp only [ite_eq_left hn]
    cases ok
    · rfl
    · change (n+1,resolve (stage w t (idx n)) (perLine w t n) (some (current w x u)) p) = _
      rw [Bool.true_and]
      exact congrArg (Prod.mk (n+1)) (single rust w t x u n hn h readyX p)
  · delta advanceAt advance project stepAt
    dsimp only
    simp only [ite_eq_right hn]

private def run (ps : List Words) : State :=
  ps.foldl (stepAt rust w t x) (0,0,true)

private theorem loop (readyX : rust = true → Ready x) (ps : List Words) :
    let r := run rust w t x ps
    r.1 = ps.length ∧ Prefix t r.1 r.2.1 ∧
      evaluate (Plan.steps (plan w) t) (perLine w t) 64 place (x,ps) = project w x r := by
  induction ps using List.reverseRecOn with
  | nil =>
    refine ⟨rfl,?_,?_⟩
    · intro i
      change if i.val < 0 then _ else _
      rw [ite_eq_right (Nat.not_lt_zero _)]
      rfl
    · change (0,place x) = (0,some (current w x 0))
      delta place current shifted
      simp only [Pi.zero_apply,Int.zero_ediv,add_zero,zero_mul,Finset.sum_const_zero]
  | append_singleton ps p ih =>
    obtain ⟨len,h,eq⟩ := ih
    have next : run rust w t x (ps ++ [p]) = stepAt rust w t x (run rust w t x ps) p := by
      delta run
      rw [List.foldl_append]
      rfl
    dsimp only
    rw [next,List.length_append,List.length_singleton]
    refine ⟨congrArg Nat.succ len,invariant rust w t x _ h p,?_⟩
    delta evaluate
    dsimp only
    rw [List.foldl_append]
    change advanceAt w t (evaluate (Plan.steps (plan w) t) (perLine w t) 64 place (x,ps)) p = _
    rw [eq]
    exact commute rust w t x readyX _ h p

private def output (ps : List Words) : Option Space :=
  let r := run rust w t x ps
  if 64 ≤ r.1 ∧ r.2.2 then some (current w x r.2.1) else none

private theorem exact_loop (readyX : rust = true → Ready x) (ps : List Words) :
    response (plan w) (data w) (x,ps) t = output rust w t x ps := by
  have e := (loop rust w t x readyX ps).2.2
  delta response
  change (let r := evaluate (Plan.steps (plan w) t) (perLine w t) 64 place (x,ps)
          if 64 ≤ r.1 then r.2 else none) = _
  rw [e]
  delta project output
  dsimp only
  rw [ite_and]

end
end Whiteout.StepLoop
