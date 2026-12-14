import K30ChangeApplied
import K30ChangeClassification

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 850000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open Exec.IVC.Lane.Change (Ends Lanes laneEnd)
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

noncomputable section

abbrev Histories (r : Programs) := ∀ c, List (Witness (r.app c))

namespace Registration

variable {r : Programs} (u : Registration r)

def guard : Filter r Ends := fun _ state =>
  Ledger.Check u.ledger state.output ∧ ∀ c, (state.header c).initial = 0 ∧
    (state.header c).final = Ledger.finish u.ledger state.output c

def read (ws : Histories r) : Lanes :=
  fun c j => (u.role c).read (prior (r.app c) (ws c) j) (atStep (a := r.app c) (ws c) j)

def Traces (a : Seed) (last : Ends) (ws : Histories r) : Prop :=
  ∀ c, Trace (r.app c) (List.ofFn a) (ws c) (Ledger.finish u.ledger last c)

structure Receipt (a : Seed) (last : Ends) (ws : Histories r) : Prop where
  ledger : Ledger.Effects u.ledger last
  traces : u.Traces a last ws
  executed : ∀ c j, Applied (u.role c) (prior (r.app c) (ws c) j) (atStep (a := r.app c) (ws c) j)
    (Ledger.lanes u.ledger last c j)

def Hit (last : Ends) (ws : Histories r) : Prop :=
  ∃ pair, Ledger.report u.ledger last (u.read ws) = some pair ∧ pair.Valid

theorem delivery {a : Seed} {last : Ends} {ws : Histories r}
    (ok : Ledger.Check u.ledger last) (steps : u.Traces a last ws) :
    u.Receipt a last ws ∨ u.Hit last ws := by
  have ends : ∀ i, laneEnd (u.ledger.g i) (u.read ws i) = Ledger.finish u.ledger last i := by
    intro i
    rw [← u.layouts i]
    exact (steps i).root (u.role i)
  rcases Ledger.binding u.ledger last (u.read ws) ends with same | clash
  · refine .inl ⟨Ledger.effects ok, steps, fun c j => ?_⟩
    rw [← same]
    exact (steps c).applied (u.role c) (u.words c) j
  · exact .inr clash

end Registration

namespace Fold

variable (r : Programs) (u : Registration r) {Msg Tape Coin : Type} (parse : Reader Msg)
  (p : Producer r Ends Msg Tape) (P : Extractors r Msg Tape Coin) (x : Plan P)
  (d : Draw Coin) (a : Seed) (s : Supply) (z : Tape) (t : Coins (r.deploy a) Msg)
local notation "D" => r.deploy a
local notation "q" => p a s z
local notation "out" => original D q t

theorem traces (guard : u.guard a (out).state)
    (done : ∀ c, complete r parse p P x d a s z t c) :
    u.Traces a (out).state.output (histories r parse p P x d a s z t) := by
  intro c
  have ⟨len, valid, terminal⟩ := done c
  have ⟨start, last⟩ := guard.2 c
  have zero : ((out).state.names c).z0 = 0 := start
  rw [zero] at valid terminal
  exact ⟨len, valid, terminal.trans last⟩

def Delivered : Prop :=
  Success D parse s q t ∧ calls r parse p P x d a s z t = 8 ∧
    u.Receipt a (out).state.output (histories r parse p P x d a s z t)

def endpoint : Trial r Msg Tape := fun b y v o =>
  u.Hit (original (r.deploy b) (p b y v) o).state.output (histories r parse p P x d b y v o)

def failure : Trial r Msg Tape := fun b y v o =>
  Accepted (r.deploy b) parse (u.guard b) y (p b y v) o ∧ ¬ Delivered r u parse p P x d b y v o

def forgery : Trial r Msg Tape := fun b y v o =>
  Accepted (r.deploy b) parse (u.guard b) y (p b y v) o ∧
    ¬ ∃ ws, u.Receipt b (original (r.deploy b) (p b y v) o).state.output ws

theorem forgery_failure (bad : forgery r u parse p a s z t) :
    failure r u parse p P x d a s z t :=
  ⟨bad.1, fun good => bad.2 ⟨_, good.2.2⟩⟩

theorem reduce (bad : failure r u parse p P x d a s z t) :
    Miss D parse (u.guard a) s q t ∨ endpoint r u parse p P x d a s z t ∨
    collision r parse p P x d a s z t ∨ binding r parse p P x d a s z t ∨
    anyFailure r parse u.guard p P x d a s z t := by
  by_cases success : Success D parse s q t
  · right
    rcases classify r parse u.guard p P x d a s z t bad.1 success with done | rest
    · rcases u.delivery bad.1.1.1 (traces r u parse p P x d a s z t bad.1.1 done) with got | hit
      · exact (bad.2 ⟨success, calls_eq r parse p P x d a s z t done, got⟩).elim
      · exact .inl hit
    · exact .inr rest
  · exact .inl ⟨bad.1, success⟩

end Fold

end
end ProtogaLattice.Akita.K30.Change

#audit_axioms ProtogaLattice.Akita.K30.Change.Registration.guard
#audit_axioms ProtogaLattice.Akita.K30.Change.Registration.read
#audit_axioms ProtogaLattice.Akita.K30.Change.Registration.Receipt
#audit_axioms ProtogaLattice.Akita.K30.Change.Registration.delivery
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.traces
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.Delivered
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.forgery
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.forgery_failure
#audit_axioms ProtogaLattice.Akita.K30.Change.Fold.reduce
