import K30JointWalk

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Joint.Walk

open Protocols.IVC Exec Exec.IVC Exec.IVC.Lane AdaptiveFoldGame
open JointHistory K30.Walk

attribute [local instance] Circuit.fact_nonSquare_v1

variable {e : ℕ} (r : RunSpec e) (seed : List UInt8) (prior : ℕ)
local notation "T" => LaneIVC.types (r.app.lane seed)
local notation "R" => AdaptiveFoldGame.Application.relation r.app seed
local notation "Terminal" => RunProof (ℓ₀ := 6) (r.app.lane seed)

def reached (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (k : ℕ) : Option (FoldClaim T) :=
  match run r seed prior terminal W w (fun g => if k < g.folds then solver g else none) with
  | .inl f => if f.folds = k then some f else none
  | .inr _ => none

theorem reached_congr (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (other : Solver T) (k : ℕ)
    (agree : ∀ g, k < g.folds → other g = solver g) :
    reached r seed prior terminal W w other k = reached r seed prior terminal W w solver k := by
  have eq : (fun g => if k < g.folds then other g else none) =
      (fun g => if k < g.folds then solver g else none) := by
    funext g
    split
    · exact agree g ‹_›
    · rfl
  unfold reached
  rw [eq]

theorem reached_accepted (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {k : ℕ} {f : FoldClaim T} (hit : reached r seed prior terminal W w solver k = some f) :
    f.folds = k ∧ k < prior ∧ f.Accepted (r.app.scheme seed) R := by
  unfold reached at hit
  split at hit
  · split at hit
    · cases Option.some.inj hit
      obtain ⟨lt, _, accepted, _⟩ := failure r seed prior terminal W w _ steps pre running fresh ‹_›
      exact ⟨‹_›, by omega, accepted⟩
    · cases hit
  · cases hit

theorem stopped_at (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = prior + 1) (pre : terminal.Pre)
    (running : (R).running prior terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run r seed prior terminal W w solver = .inl f) :
    reached r seed prior terminal W w solver f.folds = some f := by
  have same := replay r seed prior terminal W w solver steps pre running fresh failed
    (fun g => if f.folds < g.folds then solver g else none) (fun _ h => ite_eq_left h)
    (ite_eq_right (Nat.lt_irrefl _))
  simp only [reached, same, ite_true]

theorem three_step (terminal : Terminal) (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Solver T)
    (steps : terminal.steps = 3) (pre : terminal.Pre)
    (running : (R).running 2 terminal.running W) (fresh : (R).fresh terminal.fresh w)
    {f : FoldClaim T} (failed : run r seed 2 terminal W w solver = .inl f) :
    (f.folds = 0 ∨ f.folds = 1) ∧ reached r seed 2 terminal W w solver f.folds = some f ∧
      f.Accepted (r.app.scheme seed) R ∧ (∀ ans, solver f = some ans → ¬ f.Extracted R ans) ∧
      ∀ other : Solver T, reached r seed 2 terminal W w other 1 = reached r seed 2 terminal W w solver 1 := by
  obtain ⟨lt, _, accepted, miss⟩ := failure r seed 2 terminal W w solver steps pre running fresh failed
  refine ⟨by omega, stopped_at r seed 2 terminal W w solver steps pre running fresh failed,
    accepted, miss, ?_⟩
  have bound (g : FoldClaim T) (h : run r seed 2 terminal W w (fun _ => none) = .inl g) :=
    (failure r seed 2 terminal W w _ steps pre running fresh h).1
  intro other
  unfold reached run
  unfold run at bound
  dsimp only at bound ⊢
  generalize Pending.startSplit (Core.scheme r.app seed) R (fun _ _ _ _ => (W, w))
    (terminal.claim ()) = p at bound ⊢
  cases p with
  | done e => rfl
  | fold _ _ _ _ g =>
    have low : g.folds < 2 := bound g rfl
    simp only [Core.loop, ite_eq_right (show ¬ 1 < g.folds by omega)]

end ProtogaLattice.Akita.K30.Joint.Walk

#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.reached
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.reached_congr
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.reached_accepted
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.stopped_at
#audit_axioms ProtogaLattice.Akita.K30.Joint.Walk.three_step
