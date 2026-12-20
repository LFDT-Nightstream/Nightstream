import K30JointReports

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint

open Exec
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
open Fresh24.Transaction
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Histories (d : Deployment) := ∀ c, List (d.run c).Witness

variable (d : Deployment)

def Realizes (a : PublicState d) (ws : Histories d) : Prop :=
  (∀ c, a.Matches c) ∧ ExecutesCreate d.tx a.endpoints fun boundary =>
    ∀ c, boundary.initial c = List.ofFn (d.run c).initial ∧
      boundary.final c = List.ofFn (a.output c).final ∧
      (ws c).length = (a.steps c).toNat ∧
      ((d.run c).statement (a.steps c).toNat (a.output c)).Executes ((d.run c).trace (ws c))

def Statement (a : PublicState d) : Prop := ∃ ws, Realizes d a ws

variable {Msg Tape : Type} (parse : Reader Msg) (p : Family d Msg Tape)
  (plan : Stage.Plan d Msg Tape) (s : Supply) (z : Tape) (t : Coins d Msg)

noncomputable def histories : Histories d := fun c =>
  Walk.history (d.run c) d.seed (Stage.outcome d parse p plan s z t c)

def Receipt : Prop :=
  Openings d parse s (p s z) t ∧
    Realizes d (original d (p s z) t).state (histories d parse p plan s z t)

def failure : Event d Msg Tape := fun a b u =>
  Accepted d parse a (p a b) u ∧ ¬ Receipt d parse p plan a b u

def forgery : Event d Msg Tape := fun a b u =>
  Accepted d parse a (p a b) u ∧ ¬ Statement d (original d (p a b) u).state

theorem false_implies_failure (bad : forgery d parse p s z t) :
    failure d parse p plan s z t :=
  ⟨bad.1, fun proof => bad.2 ⟨_, proof.2⟩⟩

theorem receipt (accepted : Accepted d parse s (p s z) t)
    (success : Success d parse s (p s z) t)
    (done : ∀ c, Walk.Recovered (d.run c) d.seed (d.prior c)
      ((original d (p s z) t).state.output c) (Stage.outcome d parse p plan s z t c)) :
    Receipt d parse p plan s z t := by
  refine ⟨success.1, accepted.1.1, ?_, (check_iff _ _).mp accepted.1.2⟩
  intro c
  refine ⟨rfl, rfl, ?_⟩
  rw [(accepted.1.1 c).1]
  exact done c

abbrev Position := Σ c, Fin (d.prior c)

def count := ∑ c, d.prior c

theorem positions : Fintype.card (Position d) = count d := by
  simp only [Position, count, Fintype.card_sigma, Fintype.card_fin]

def gap (i : Position d) : Event d Msg Tape :=
  Stage.queryGap d parse p plan i.1 i.2 (plan i.1 i.2)

theorem reduce (bad : failure d parse p plan s z t) :
    Miss d parse s (p s z) t ∨ Stage.collision d parse p plan s z t ∨
    Stage.kernel d parse p plan s z t ∨ Stage.root d parse p plan s z t ∨
    ∃ i, gap d parse p plan i s z t := by
  by_cases ok : Success d parse s (p s z) t
  · right
    rcases Stage.classify d parse p plan s z t bad.1 ok with h | e | f | g | ⟨c, k, miss⟩
    · exact (bad.2 (receipt d parse p plan s z t bad.1 ok h)).elim
    · exact .inl e
    · exact .inr (.inl f)
    · exact .inr (.inr (.inl g))
    · exact .inr (.inr (.inr ⟨⟨c, k⟩, miss⟩))
  · exact .inl ⟨bad.1, ok⟩

end
end ProtogaLattice.Akita.K30.Joint

#audit_axioms ProtogaLattice.Akita.K30.Joint.false_implies_failure
#audit_axioms ProtogaLattice.Akita.K30.Joint.receipt
#audit_axioms ProtogaLattice.Akita.K30.Joint.positions
#audit_axioms ProtogaLattice.Akita.K30.Joint.reduce
