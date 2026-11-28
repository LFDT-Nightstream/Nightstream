import NightstreamFPrime.Spec.RandomOracle.Program

set_option autoImplicit false

namespace NightstreamFPrime.Spec.RandomOracle.Joint

variable {P A E B X : Type*}

abbrev Program (P A E B X : Type*) := OracleComp (P ⊕ E) (A ⊕ B) X

def answers (left : P → A) (right : E → B) : P ⊕ E → A ⊕ B :=
  Sum.elim (.inl ∘ left) (.inr ∘ right)

def leftRead (right : E → B) : P ⊕ E → OracleComp P A (A ⊕ B)
  | .inl p => .query p fun a => .done (.inl a)
  | .inr e => .done (.inr (right e))

def rightRead (left : P → A) : P ⊕ E → OracleComp E B (A ⊕ B)
  | .inl p => .done (.inl (left p))
  | .inr e => .query e fun b => .done (.inr b)

def leftProgram (right : E → B) (c : Program P A E B X) := c.interpret (leftRead right)
def rightProgram (left : P → A) (c : Program P A E B X) := c.interpret (rightRead left)

@[simp] theorem left_run (right : E → B) (c : Program P A E B X) (left : P → A) :
    (leftProgram right c).run left = c.run (answers left right) := by
  rw [leftProgram, OracleComp.run_interpret]
  exact congrArg (fun f => c.run f) (funext fun p => by cases p <;> rfl)

@[simp] theorem right_run (left : P → A) (c : Program P A E B X) (right : E → B) :
    (rightProgram left c).run right = c.run (answers left right) := by
  rw [rightProgram, OracleComp.run_interpret]
  exact congrArg (fun f => c.run f) (funext fun p => by cases p <;> rfl)

theorem left_queries (right : E → B) (c : Program P A E B X) (left : P → A) :
    (leftProgram right c).queries left = (c.queries (answers left right)).filterMap Sum.getLeft? := by
  induction c with
  | done => rfl
  | query p k ih => cases p with
    | inl p => exact congrArg (p :: ·) (ih (.inl (left p)))
    | inr p => exact ih (.inr (right p))

theorem right_queries (left : P → A) (c : Program P A E B X) (right : E → B) :
    (rightProgram left c).queries right = (c.queries (answers left right)).filterMap Sum.getRight? := by
  induction c with
  | done => rfl
  | query p k ih => cases p with
    | inl p => exact ih (.inl (left p))
    | inr p => exact congrArg (p :: ·) (ih (.inr (right p)))

theorem shared_clock (c : Program P A E B X) (left : P → A) (right : E → B) :
    ((leftProgram right c).queries left).length + ((rightProgram left c).queries right).length =
      (c.queries (answers left right)).length := by
  rw [left_queries, right_queries]
  generalize c.queries (answers left right) = trace
  induction trace with
  | nil => rfl
  | cons p tail ih =>
    cases p with
    | inl p =>
      change (tail.filterMap Sum.getLeft?).length + 1 + (tail.filterMap Sum.getRight?).length = tail.length + 1
      omega
    | inr p =>
      change (tail.filterMap Sum.getLeft?).length + ((tail.filterMap Sum.getRight?).length + 1) = tail.length + 1
      omega

theorem left_bound {c : Program P A E B X} {n : ℕ} (h : c.QueryBound n) (right : E → B) :
    (leftProgram right c).QueryBound n := by
  have one (p : P ⊕ E) : (leftRead (P := P) (A := A) right p).QueryBound 1 := by
    cases p with
    | inl p => exact .query _ _ 0 fun _ => .done _ 0
    | inr p => exact .done _ 1
  simpa [leftProgram] using h.interpret one

theorem right_bound {c : Program P A E B X} {n : ℕ} (h : c.QueryBound n) (left : P → A) :
    (rightProgram left c).QueryBound n := by
  have one (p : P ⊕ E) : (rightRead (E := E) (B := B) left p).QueryBound 1 := by
    cases p with
    | inl p => exact .done _ 1
    | inr p => exact .query _ _ 0 fun _ => .done _ 0
  simpa [rightProgram] using h.interpret one

end NightstreamFPrime.Spec.RandomOracle.Joint
