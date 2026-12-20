import K30RomSealBase

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1100000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC Math Relations
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

def answer (u : Unmix.Vector) (i : Raw.Input a seed) : Raw.Pair :=
  if i.pre.folds = 0 then (Raw.actual a seed i, ⟨0, 0⟩) else Raw.fromFresh a seed i u

def collision (x : Header a seed) (slot : Option (Gate.Claim a seed)) : Prop :=
  ∃ f, slot = some f ∧ value a seed (actual a seed f) = value a seed x ∧
    Fresh.target a seed f.fresh ≠ image a seed x

def zero (slot : Option (Gate.Claim a seed)) : Prop :=
  ∃ f, slot = some f ∧ (Raw.actual a seed (Raw.input a seed f)).c = 0

def missed (u : Unmix.Vector) (slot : Option (Gate.Claim a seed)) : Prop :=
  ∃ f, slot = some f ∧ f.Accepted (a.scheme seed) (a.relation seed) ∧
    ¬ Raw.Good a seed (Raw.input a seed f).pre (answer a seed u (Raw.input a seed f))

variable (x : Header a seed) (v : Unmix.Vector)
local notation "u" => Origin.restore x.edge v

theorem reduce (terminal : RunProof (ℓ₀ := 6) (a.lane seed))
    (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Walk.Solver T) (k : ℕ)
    (steps : terminal.steps = 3)
    (guard : ∀ g ans, solver g = some ans → g.Accepted (a.scheme seed) (a.relation seed))
    (produces : ∀ g ans, solver g = some ans → g.folds = 1 →
      ∃ Wr, ans = .inl (Wr, fun j => RqC.ofRq (u j)))
    (edge : negaInfNorm x.edge ≤ 1)
    (pin : terminal.running.r 0 = value a seed x)
    (solved : Fresh.solves (Origin.key (Fresh.key a seed))
      (Origin.shift (Fresh.key a seed) (image a seed x) x.edge) v)
    (miss : missed a seed u (Walk.reached a seed 2 terminal W w solver k)) :
    let reach := Walk.reached a seed 2 terminal W w solver
    collision a seed x (reach 1) ∨
      (¬ minor a seed terminal.running (image a seed x) ∧ zero a seed (reach 0)) := by
  obtain ⟨f, hit, accepted, absent⟩ := miss
  obtain ⟨pos, path⟩ := reached_provenance a seed terminal W w solver steps guard hit
  let reach := Walk.reached a seed 2 terminal W w solver
  by_cases conflict : collision a seed x (reach 1)
  · exact .inl conflict
  have same (g : Gate.Claim a seed) (here : reach 1 = some g) (one : g.folds = 1)
      (valid : g.Accepted (a.scheme seed) (a.relation seed)) (eq : g.folded = terminal.running) :
      Fresh.target a seed g.fresh = image a seed x := by
    by_contra different
    exact conflict ⟨g, here, (bound_value a seed g one valid).symm.trans
      ((congrArg (fun U : (T).Running => U.r 0) eq).trans pin), different⟩
  rcases path with ⟨rfl, eq⟩ | ⟨rfl, g, parent, one, eq, valid, prev⟩
  · apply False.elim
    apply absent
    rw [answer, ite_eq_right (show (Raw.input a seed f).pre.folds ≠ 0 by change f.folds ≠ 0; omega)]
    apply Raw.good_fromFresh _ _ _ _ (Raw.ready_of_accepted _ _ _ accepted)
    have short := Origin.recovers _ _ _ _ edge solved
    exact ⟨short.1, short.2.trans (same f hit pos accepted eq).symm⟩
  · have base := Origin.prior a seed terminal W w solver steps (fun q ans reply index => by
      obtain ⟨Wr, he⟩ := produces q ans reply index
      exact ⟨Wr, _, he, Origin.decode a seed _ (Origin.empty x.edge v)⟩) hit
    have z : (Raw.actual a seed (Raw.input a seed f)).c = 0 := by
      by_contra nz
      apply absent
      rw [answer, ite_eq_left (show (Raw.input a seed f).pre.folds = 0 from pos)]
      exact Raw.good_zero_running _ _ _ (Raw.ready_of_accepted _ _ _ accepted) base nz
    refine .inr ⟨fun check => ?_, f, hit, z⟩
    apply nonzero a seed f accepted base g valid prev _ z
    rw [eq, same g parent one valid eq]
    exact check

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.answer
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.collision
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.zero
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.missed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.reduce
