import tests.Whiteout.CoinKernel

/-! # One starting pair and a fixed transport tape before the nonce search -/

namespace Whiteout.CoinTape
open Whiteout.Sampler
open Whiteout.Privacy hiding step
noncomputable section

run_cmd do
  for m in [`CoinGate,`CoinStage,`CoinTransport,`CoinVector,`LawTransport,`CoinShared,
      `CoinRows,`CoinBudget,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hide := if m == `LawTransport then [`draw] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hide :: s.openDecls }

private abbrev Words := Fin (2^192) × Fin (2^192)
private abbrev Pair := C × Z
private abbrev Tape := Pair × List Words
private def words : Game Words := Game.uniform fun z => Game.uniform fun i => Game.pure (z,i)

private def sampleTape : ℕ → Game Tape :=
  Nat.rec (motive := fun _ => Game Tape) (initialPair.map fun p => (p,[]))
    fun _ d => d.bind fun c => words.map fun w => (c.1,c.2 ++ [w])

variable {X L : Type}

private def resolve (s : Stage X L) (g : X → Gates (2^192)) (o : Option X) (w : Words) :
    Option X :=
  match o with
  | none => none
  | some x =>
    let t := g x
    let u := w.2.val * Gates.scale t / 2^192
    if w.1.val < Gates.dummy t ∧ u < Gates.keep t then
      if u < Gates.minus t then some (nextDown s x) else some (nextStay s x)
    else none

private theorem resolve_mean (s : Stage X L) (g : X → Gates (2^192)) (o : Option X)
    (f : Option X → ℝ) :
    words.mean (fun w => f (resolve s g o w)) = (step s g o).mean f := by
  cases o with
  | none => exact (words.mean_const (f none)).trans (Game.mean_pure none f).symm
  | some x =>
    delta words step
    dsimp only
    delta draw
    rw [Game.mean_uniform,Game.mean_uniform]
    apply congrArg average
    funext z
    rw [Game.mean_uniform,Game.mean_uniform]
    apply congrArg average
    funext i
    rw [Game.mean_pure,Game.mean_pure]
    rfl

variable (s : ℕ → Stage X L) (g : ℕ → X → Gates (2^192)) (n : ℕ) (place : Pair → Option X)

private def advance (r : ℕ × Option X) (w : Words) :=
  (r.1+1,if r.1 < n then resolve (s r.1) (g r.1) r.2 w else r.2)

private def evaluate (t : Tape) := t.2.foldl (advance s g n) (0,place t.1)

private theorem tape_mean (m : ℕ) (f : ℕ × Option X → ℝ) :
    (sampleTape m).mean (fun c => f (evaluate s g n place c)) =
      (finiteRun s g (initialPair.map place) (min m n)).mean (fun x => f (m,x)) := by
  induction m generalizing f with
  | zero =>
    change (initialPair.map fun p => (p,([] : List Words))).mean _ = _
    rw [Nat.zero_min]
    change _ = (initialPair.map place).mean _
    rw [Game.map,Game.map,Game.mean_bind,Game.mean_bind]
    apply congrArg initialPair.mean
    funext _
    rw [Game.mean_pure,Game.mean_pure]
    rfl
  | succ m ih =>
    let test := fun r => words.mean fun w => f (advance s g n r w)
    have peel (c : Tape) :
        (words.map (fun w => (c.1,c.2 ++ [w]))).mean (fun t => f (evaluate s g n place t)) =
        test (evaluate s g n place c) := by
      rw [Game.map,Game.mean_bind]
      apply congrArg words.mean
      funext w
      rw [Game.mean_pure,evaluate,List.foldl_append]
      rfl
    change ((sampleTape m).bind fun c => words.map fun w => (c.1,c.2 ++ [w])).mean _ = _
    rw [Game.mean_bind,funext peel,ih test]
    by_cases h : m < n
    · rw [min_eq_left h.le,min_eq_left h]
      change _ = ((finiteRun s g (initialPair.map place) m).bind (step (s m) (g m))).mean _
      rw [Game.mean_bind]
      apply congrArg (finiteRun s g (initialPair.map place) m).mean
      funext x
      dsimp only [test,advance]
      conv => lhs; simp only [ite_eq_left h]
      exact resolve_mean (s m) (g m) x (fun y => f (m+1,y))
    · rw [min_eq_right (le_of_not_gt h),min_eq_right (by omega : n ≤ m+1)]
      apply congrArg (finiteRun s g (initialPair.map place) n).mean
      funext x
      dsimp only [test,advance]
      simp only [ite_eq_right h]
      exact words.mean_const _

variable {count : Ticket → ℕ} {target : Ticket → X → ℝ}
    (p : Plan L count target) (d : Data p)

private def response (c : Tape) (t : Ticket) :=
  let r := evaluate (Plan.steps p t) (Coins.g (coins p d) t) (count t) (Data.place d t) c
  if count t ≤ r.1 then r.2 else none

private theorem realize (limit : ∀ t, count t ≤ 64) (t : Ticket) (f : Option X → ℝ) :
    (sampleTape 64).mean (fun c => f (response p d c t)) = (out p d t).mean f := by
  have e := tape_mean (Plan.steps p t) (Coins.g (coins p d) t) (count t) (Data.place d t)
    64 (fun r => f (if count t ≤ r.1 then r.2 else none))
  rw [min_eq_right (limit t)] at e
  have trim : (fun x : Option X => f (if count t ≤ 64 then x else none)) = f := by
    funext x
    rw [ite_eq_left (limit t)]
  rw [trim] at e
  exact e

end
end Whiteout.CoinTape
