import K30ChangeWalk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Rom.Origin

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

private theorem advance_read {T : Types} {S : Scheme T} {R : Relations T}
    {i j : ℕ} {z0 zi z0' zj : T.State} {ws ws' : List T.Witness} {c g : FoldClaim T}
    {W : T.RunningWitness} {v : T.FreshWitness}
    (step : (Pending.fold i z0 zi ws c).advance S R (.inl (W, v)) = .fold j z0' zj ws' g) :
    j + 1 = i ∧ g.folds = j - 1 ∧ g.running = (R.read v).1.running := by
  simp only [Pending.advance] at step
  split at step
  · rename_i eq
    split at step
    · cases step
    · cases step
      exact ⟨congrArg HashInput.iteration eq, rfl, rfl⟩
  · cases step

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation a seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (a.lane seed)

theorem prior (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) (steps : terminal.steps = 3)
    (produces : ∀ g ans, solver g = some ans → g.folds = 1 →
      ∃ Wr v, ans = .inl (Wr, v) ∧ ((R).read v).1.running.cm = 0)
    {f : FoldClaim T} (hit : Walk.reached a seed 2 terminal W w solver 0 = some f) :
    f.running.cm = 0 := by
  unfold Walk.reached Walk.run at hit
  split at hit
  next _ failed =>
    split at hit
    next index =>
      cases Option.some.inj hit
      cases start : Pending.startSplit (P := Unit) (Core.scheme a seed) R
          (fun _ _ _ _ => (W, w)) (terminal.claim ()) with
      | done e => simp only [start, Core.loop, reduceCtorEq] at failed
      | fold i z0 zi ws g =>
        simp only [start, Core.loop] at failed
        simp only [Pending.startSplit, RunProof.claim] at start
        obtain ⟨count, folds, _⟩ := advance_read start
        have one : g.folds = 1 := by omega
        have distinct : g ≠ f := fun eq => by cases eq; omega
        simp only [one, Nat.zero_lt_one, ↓reduceIte] at failed
        split at failed
        · exact (distinct (Sum.inl.inj failed)).elim
        next ans reply =>
          split at failed
          case isFalse => exact (distinct (Sum.inl.inj failed)).elim
          obtain ⟨Wr, v, rfl, zero⟩ := produces g ans reply one
          cases step : (Pending.fold i z0 zi ws g).advance (Core.scheme a seed) R (.inl (Wr, v)) with
          | done e => simp only [step, Core.loop, reduceCtorEq] at failed
          | fold j z0' zj ws' h =>
            obtain ⟨count', folds', running⟩ := advance_read step
            have base : h.folds = 0 := by omega
            simp only [step, Core.loop, base, Nat.not_lt_zero, ↓reduceIte, Sum.inl.injEq] at failed
            rw [← failed, running]
            exact zero
    · cases hit
  · cases hit

end ProtogaLattice.Akita.K30.Change.Rom.Origin

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Origin.prior
