import K30ChangeWalk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Rom

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

private theorem advance_fold {T : Types} {S : Scheme T} {R : Relations T}
    {i j : ℕ} {z0 zi z0' zj : T.State} {ws ws' : List T.Witness} {c g : FoldClaim T}
    {ans : Answer T}
    (step : (Pending.fold i z0 zi ws c).advance S R ans = .fold j z0' zj ws' g) :
    j + 1 = i ∧ g.folds = j - 1 ∧ g.folded = c.running := by
  rcases ans with ⟨W, w⟩ | b
  · simp only [Pending.advance] at step
    split at step
    · rename_i eq
      split at step
      · cases step
      · cases step
        exact ⟨congrArg HashInput.iteration eq, rfl, rfl⟩
    · cases step
  · cases step

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation a seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (a.lane seed)

theorem reached_provenance (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness)
    (solver : Solver T) (steps : terminal.steps = 3)
    (guard : ∀ g ans, solver g = some ans → g.Accepted (a.scheme seed) R)
    {k : ℕ} {f : FoldClaim T} (hit : Walk.reached a seed 2 terminal W w solver k = some f) :
    f.folds = k ∧ ((k = 1 ∧ f.folded = terminal.running) ∨
      (k = 0 ∧ ∃ g, Walk.reached a seed 2 terminal W w solver 1 = some g ∧
        g.folds = 1 ∧ g.folded = terminal.running ∧ g.Accepted (a.scheme seed) R ∧
        f.folded = g.running)) := by
  unfold Walk.reached Walk.run at hit ⊢
  split at hit
  next _ failed =>
    split at hit
    next index =>
      cases Option.some.inj hit
      refine ⟨index, ?_⟩
      cases start : Pending.startSplit (P := Unit) (Core.scheme a seed) R
          (fun _ _ _ _ => (W, w)) (terminal.claim ()) with
      | done e => simp only [start, Core.loop, reduceCtorEq] at failed
      | fold i z0 zi ws g =>
        simp only [start] at failed
        simp only [Pending.startSplit, RunProof.claim] at start
        obtain ⟨count, folds, folded⟩ := advance_fold start
        have one : g.folds = 1 := by omega
        have same (eq : Sum.inl (β := Extraction T) g = .inl f) :
            k = 1 ∧ f.folded = terminal.running := by
          cases Sum.inl.inj eq
          exact ⟨index.symm.trans one, folded⟩
        rw [Core.loop] at failed
        split at failed
        · exact .inl (same failed)
        next ans reply =>
          split at failed
          case isFalse => exact .inl (same failed)
          split at reply
          case isFalse => cases reply
          have zero : k = 0 := by omega
          refine .inr ⟨zero, g, ?_, one, folded, guard g ans reply, ?_⟩
          · simp only [Core.loop, one, Nat.lt_irrefl, ↓reduceIte]
          cases step : (Pending.fold i z0 zi ws g).advance (Core.scheme a seed) R ans with
          | done e => simp only [step, Core.loop, reduceCtorEq] at failed
          | fold j z0' zj ws' h =>
            obtain ⟨count', folds', folded'⟩ := advance_fold step
            have base : h.folds = 0 := by omega
            simp only [step, Core.loop, base, Nat.not_lt_zero, ↓reduceIte, Sum.inl.injEq] at failed
            exact failed ▸ folded'
    · cases hit
  · cases hit

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.reached_provenance
