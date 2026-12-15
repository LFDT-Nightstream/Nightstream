import W24ShortRun

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Change.Rom

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)

inductive Script (I B D H T X : Type) where
  | done (output : X)
  | challenge (point : I) (next : B → Script I B D H T X)
  | digest (message : D) (next : H → Script I B D H T X)
  | ticket (address : T) (next : Fin (2 ^ 20) → Script I B D H T X)

namespace Script

variable {I B D H T X : Type}

inductive Bound : Script I B D H T X → ℕ → ℕ → ℕ → Prop
  | done (output : X) (q d t : ℕ) : Bound (done output) q d t
  | challenge (point : I) (next : B → Script I B D H T X)
      (q d t : ℕ) (each : ∀ b, Bound (next b) q d t) :
      Bound (challenge point next) (q + 1) d t
  | digest (message : D) (next : H → Script I B D H T X)
      (q d t : ℕ) (each : ∀ a, Bound (next a) q d t) :
      Bound (digest message next) q (d + 1) t
  | ticket (address : T) (next : Fin (2 ^ 20) → Script I B D H T X)
      (q d t : ℕ) (each : ∀ a, Bound (next a) q d t) :
      Bound (ticket address next) q d (t + 1)

def freeze (p : Script I B D H T X) (h : T → Fin (2 ^ 20)) : Run I B D H (X × List T) :=
  match p with
  | .done x => .done (x, [])
  | .challenge i k => .challenge i fun b => (k b).freeze h
  | .digest m k => .digest m fun a => (k a).freeze h
  | .ticket u k => ((k (h u)).freeze h).follow fun z => .done (z.1, u :: z.2)

def ticketRun (p : Script I B D H T X) (fs : I → B) (hash : D → H) :
    OracleComp T (Fin (2 ^ 20)) X :=
  match p with
  | .done x => .done x
  | .challenge i k => (k (fs i)).ticketRun fs hash
  | .digest m k => (k (hash m)).ticketRun fs hash
  | .ticket u k => .query u fun a => (k a).ticketRun fs hash

theorem eval_freeze (p : Script I B D H T X) (h : T → Fin (2 ^ 20)) (fs : I → B) (hash : D → H) :
    (p.freeze h).eval fs hash = ((p.ticketRun fs hash).run h, (p.ticketRun fs hash).queries h) := by
  induction p with
  | done => rfl
  | challenge i _ ih => exact ih (fs i)
  | digest m _ ih => exact ih (hash m)
  | ticket u _ ih =>
    rw [freeze, Run.eval_follow, ih (h u)]
    rfl

variable {p : Script I B D H T X} {q d t : ℕ}

theorem Bound.freeze (bounded : p.Bound q d t) (h : T → Fin (2 ^ 20)) :
    (p.freeze h).Bound q d := by
  induction bounded with
  | done => exact .done _ _ _
  | challenge _ _ _ _ _ _ ih => exact .challenge _ _ _ _ ih
  | digest _ _ _ _ _ _ ih => exact .digest _ _ _ _ ih
  | ticket u _ _ _ _ _ ih =>
    rw [Script.freeze]
    exact (ih (h u)).follow (r := 0) (s := 0) fun _ => .done _ _ _

theorem Bound.ticketRun (bounded : p.Bound q d t) (fs : I → B) (hash : D → H) :
    (p.ticketRun fs hash).QueryBound t := by
  induction bounded with
  | done => exact .done _ _
  | challenge i _ _ _ _ _ ih => exact ih (fs i)
  | digest m _ _ _ _ _ ih => exact ih (hash m)
  | ticket _ _ _ _ _ _ ih => exact .query _ _ _ ih

end Script

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.ticketRun
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.eval_freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound.freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound.ticketRun
