import NightstreamFPrime.Spec.RandomOracle

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle.OracleComp

variable {P A X Y S T : Type*}

def bind (c : OracleComp P A X) (next : X → OracleComp P A Y) : OracleComp P A Y :=
  match c with
  | .done x => next x
  | .query p k => .query p fun a => (k a).bind next

def map (f : X → Y) (c : OracleComp P A X) : OracleComp P A Y :=
  c.bind fun x => .done (f x)

theorem bind_assoc {Z : Type*} (c : OracleComp P A X) (f : X → OracleComp P A Y)
    (g : Y → OracleComp P A Z) : (c.bind f).bind g = c.bind fun x => (f x).bind g := by
  induction c with
  | done => rfl
  | query p k ih => exact congrArg (OracleComp.query p) (funext ih)

@[simp] theorem run_bind (c : OracleComp P A X) (next : X → OracleComp P A Y) (o : P → A) :
    (c.bind next).run o = (next (c.run o)).run o := by
  induction c with
  | done => rfl
  | query p _ ih => exact ih (o p)

@[simp] theorem run_map (f : X → Y) (c : OracleComp P A X) (o : P → A) :
    (c.map f).run o = f (c.run o) := by simp [map, run]

theorem queries_bind (c : OracleComp P A X) (next : X → OracleComp P A Y) (o : P → A) :
    (c.bind next).queries o = c.queries o ++ (next (c.run o)).queries o := by
  induction c with
  | done => rfl
  | query p _ ih => exact congrArg (p :: ·) (ih (o p))

@[simp] theorem queries_map (f : X → Y) (c : OracleComp P A X) (o : P → A) :
    (c.map f).queries o = c.queries o := by simp [map, queries_bind, queries]

theorem QueryBound.weaken {c : OracleComp P A X} {n m : ℕ}
    (h : c.QueryBound n) (le : n ≤ m) : c.QueryBound m := by
  induction h generalizing m with
  | done => exact .done _ _
  | query p k n _ ih =>
    cases m with
    | zero => omega
    | succ m => exact .query p k m fun a => ih a (by omega)

theorem QueryBound.bind {c : OracleComp P A X} {next : X → OracleComp P A Y} {n m : ℕ}
    (h : c.QueryBound n) (each : ∀ x, (next x).QueryBound m) : (c.bind next).QueryBound (n+m) := by
  induction h with
  | done x n => exact (each x).weaken (by omega)
  | query p k n _ ih => simpa only [OracleComp.bind, Nat.succ_add] using QueryBound.query p _ (n+m) ih

theorem QueryBound.map {c : OracleComp P A X} {n : ℕ} (h : c.QueryBound n) (f : X → Y) :
    (c.map f).QueryBound n := by
  simpa only [OracleComp.map, Nat.add_zero] using h.bind (next := fun x => OracleComp.done (f x)) (fun _ => QueryBound.done _ 0)

def interpret (read : P → OracleComp S T A) (c : OracleComp P A X) : OracleComp S T X :=
  match c with
  | .done x => .done x
  | .query p k => (read p).bind fun a => (k a).interpret read

theorem interpret_bind (read : P → OracleComp S T A) (c : OracleComp P A X)
    (f : X → OracleComp P A Y) :
    (c.bind f).interpret read = (c.interpret read).bind fun x => (f x).interpret read := by
  induction c with
  | done => rfl
  | query p k ih => simp only [bind, interpret, bind_assoc, ih]

theorem interpret_map (read : P → OracleComp S T A) (c : OracleComp P A X) (f : X → Y) :
    (c.map f).interpret read = (c.interpret read).map f := by
  simp only [map, interpret_bind, interpret]

theorem interpret_interpret {U V : Type*} (first : P → OracleComp S T A)
    (second : S → OracleComp U V T) (c : OracleComp P A X) :
    (c.interpret first).interpret second = c.interpret fun p => (first p).interpret second := by
  induction c with
  | done => rfl
  | query p k ih => simp only [interpret, interpret_bind, ih]

@[simp] theorem run_interpret (read : P → OracleComp S T A) (c : OracleComp P A X) (o : S → T) :
    (c.interpret read).run o = c.run (fun p => (read p).run o) := by
  induction c with
  | done => rfl
  | query p k ih => simpa only [interpret, run_bind, run] using ih ((read p).run o)

theorem queries_interpret (read : P → OracleComp S T A) (c : OracleComp P A X) (o : S → T) :
    (c.interpret read).queries o =
      (c.queries (fun p => (read p).run o)).flatMap fun p => (read p).queries o := by
  induction c with
  | done => rfl
  | query p k ih => simp only [interpret, queries_bind, queries, List.flatMap_cons, ih]

theorem QueryBound.interpret {read : P → OracleComp S T A} {c : OracleComp P A X} {n m : ℕ}
    (h : c.QueryBound n) (each : ∀ p, (read p).QueryBound m) :
    (c.interpret read).QueryBound (n*m) := by
  induction h with
  | done => exact .done _ _
  | query p k n _ ih => simpa only [OracleComp.interpret, Nat.succ_mul, Nat.add_comm] using (each p).bind ih

end NightstreamFPrime.Spec.RandomOracle.OracleComp
