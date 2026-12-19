import W24ShortRun

set_option autoImplicit false

namespace ProtogaLattice.Akita.K30.Change.Rom

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)

inductive Script (I B D H T R X : Type) where
  | done (output : X)
  | challenge (point : I) (next : B → Script I B D H T R X)
  | digest (message : D) (next : H → Script I B D H T R X)
  | external (address : T) (next : R → Script I B D H T R X)

namespace Script

variable {I B D H T R X : Type}

inductive Bound : Script I B D H T R X → ℕ → ℕ → ℕ → Prop
  | done (output : X) (q d t : ℕ) : Bound (done output) q d t
  | challenge (point : I) (next : B → Script I B D H T R X)
      (q d t : ℕ) (each : ∀ b, Bound (next b) q d t) :
      Bound (challenge point next) (q + 1) d t
  | digest (message : D) (next : H → Script I B D H T R X)
      (q d t : ℕ) (each : ∀ a, Bound (next a) q d t) :
      Bound (digest message next) q (d + 1) t
  | external (address : T) (next : R → Script I B D H T R X)
      (q d t : ℕ) (each : ∀ a, Bound (next a) q d t) :
      Bound (external address next) q d (t + 1)

def freeze (p : Script I B D H T R X) (h : T → R) : Run I B D H (X × List T) :=
  match p with
  | .done x => .done (x, [])
  | .challenge i k => .challenge i fun b => (k b).freeze h
  | .digest m k => .digest m fun a => (k a).freeze h
  | .external u k => ((k (h u)).freeze h).follow fun z => .done (z.1, u :: z.2)

def externalRun (p : Script I B D H T R X) (fs : I → B) (hash : D → H) :
    OracleComp T R X :=
  match p with
  | .done x => .done x
  | .challenge i k => (k (fs i)).externalRun fs hash
  | .digest m k => (k (hash m)).externalRun fs hash
  | .external u k => .query u fun a => (k a).externalRun fs hash

theorem eval_freeze (p : Script I B D H T R X) (h : T → R) (fs : I → B) (hash : D → H) :
    (p.freeze h).eval fs hash = ((p.externalRun fs hash).run h, (p.externalRun fs hash).queries h) := by
  induction p with
  | done => rfl
  | challenge i _ ih => exact ih (fs i)
  | digest m _ ih => exact ih (hash m)
  | external u _ ih =>
    rw [freeze, Run.eval_follow, ih (h u)]
    rfl

variable {p : Script I B D H T R X} {q d t : ℕ}

theorem Bound.freeze (bounded : p.Bound q d t) (h : T → R) :
    (p.freeze h).Bound q d := by
  induction bounded with
  | done => exact .done _ _ _
  | challenge _ _ _ _ _ _ ih => exact .challenge _ _ _ _ ih
  | digest _ _ _ _ _ _ ih => exact .digest _ _ _ _ ih
  | external u _ _ _ _ _ ih =>
    rw [Script.freeze]
    exact (ih (h u)).follow (r := 0) (s := 0) fun _ => .done _ _ _

theorem Bound.externalRun (bounded : p.Bound q d t) (fs : I → B) (hash : D → H) :
    (p.externalRun fs hash).QueryBound t := by
  induction bounded with
  | done => exact .done _ _
  | challenge i _ _ _ _ _ ih => exact ih (fs i)
  | digest m _ _ _ _ _ ih => exact ih (hash m)
  | external _ _ _ _ _ _ ih => exact .query _ _ _ ih

end Script

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.externalRun
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.eval_freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound.freeze
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Script.Bound.externalRun
