import K30RomGate
import K30RomWalk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Gate

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC
open Fresh
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)

def conflict (k : ℕ) (expected : Frame a seed) (slot : Option (Claim a seed)) : Prop :=
  ∃ f, slot = some f ∧ Frame.collision a seed k (Frame.fromClaim a seed f) expected

private theorem transfer (f : Claim a seed) (expected : Frame a seed) (v : Unmix.Vector)
    (same : Frame.agrees a seed (Frame.fromClaim a seed f) expected)
    (solved : solves (key a seed) (target a seed expected.fresh) v) :
    Raw.ShortFresh a seed (Raw.input a seed f).pre v := by
  refine ⟨solved.1, solved.2.trans ?_⟩
  exact funext fun j => congrArg RqC.toRq (congrFun same.2.symm j)

variable {Root Proof Link : Type} (ω : Advice a seed)
  (P : PCS.Commitment Root Proof Link) (scope : Scope)
  (h : Table Root Proof Link) (log : List (Ticket Root Proof Link))
  (x : Extra a seed Root Proof Link)

theorem reduce (terminal : RunProof (ℓ₀ := 6) (a.lane seed))
    (W : (T).RunningWitness) (w : (T).FreshWitness) (solver : Walk.Solver T) (k : ℕ)
    (steps : terminal.steps = 3)
    (guard : ∀ g ans, solver g = some ans → g.Accepted (a.scheme seed) (a.relation seed))
    (ok : check a seed ω P scope h terminal.running x)
    (miss : missing a seed (read a seed ω P scope log x)
      (Walk.reached a seed 2 terminal W w solver k)) :
    let reach := Walk.reached a seed 2 terminal W w solver
    let V := target a seed x.fresh
    let A := key a seed
    let e := Tickets.evidence P scope A log V x.receipt
    conflict a seed 1 (latest a seed ω x) (reach 1) ∨
    conflict a seed 0 (Frame.first a seed ω) (reach 0) ∨
    Tickets.sparse P scope A h log V x.receipt ∨
    PCS.duplicates P e.1 e.2 ∨ PCS.altered P e.1 e.2 ∨ PCS.mismatch P e.1 e.2 A := by
  obtain ⟨f, hit, accepted, absent⟩ := miss
  obtain ⟨pos, path⟩ := reached_provenance a seed terminal W w solver steps guard hit
  have compareLatest (g : Claim a seed) (one : g.folds = 1)
      (valid : g.Accepted (a.scheme seed) (a.relation seed)) (eq : g.folded = terminal.running) :=
    Frame.compare a seed 1 (latest a seed ω x) g one valid (by rw [eq]; exact ok.2.1)
  rcases path with ⟨rfl, eq⟩ | ⟨rfl, g, parent, one, eq, valid, prev⟩
  · rcases compareLatest f pos accepted eq with same | clash
    · rcases Tickets.solve_or_report P scope (key a seed) h log (target a seed x.fresh)
          x.receipt ok.2.2.1 ok.2.2.2 with solved | report
      · apply False.elim
        apply absent
        simp only [read, pos, Nat.one_ne_zero, ↓reduceIte]
        exact transfer a seed f (latest a seed ω x) _ same solved
      · exact .inr (.inr report)
    · exact .inl ⟨f, hit, clash⟩
  · rcases compareLatest g one valid eq with same | clash
    · have pin : f.folded.r 0 = Frame.value a seed 0 (Frame.first a seed ω) := by
        rw [prev]
        exact same.1.trans ok.1.2
      rcases Frame.compare a seed 0 (Frame.first a seed ω) f pos accepted pin with agree | collision
      · apply False.elim
        apply absent
        simp only [read, pos, ↓reduceIte]
        exact transfer a seed f (Frame.first a seed ω) _ agree ok.1.1
      · exact .inr (.inl ⟨f, hit, collision⟩)
    · exact .inl ⟨g, parent, clash⟩

end ProtogaLattice.Akita.K30.Change.Rom.Gate

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.conflict
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.reduce
