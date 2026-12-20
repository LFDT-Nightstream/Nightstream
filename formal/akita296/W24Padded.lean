import W24EnvelopeReduction

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Block := W24Link.PrefixLaw.Y × W24Link.Coupling.Y
abbrev Tape (Id : Type) := Key Id → Block

def read : (d : Draw) → Block → d.Values
  | .early k, v => v.1 k
  | .opening i, v => v.2 i
  | .endOfProof, _ => ()

def replace : (d : Draw) → Block → d.Values → Block
  | .early k, v, x => (Function.update v.1 k x, v.2)
  | .opening i, v, x => (v.1, Function.update v.2 i x)
  | .endOfProof, v, _ => v

theorem read_replace (d : Draw) (v : Block) (x : d.Values) : read d (replace d v x) = x := by
  cases d with
  | early k => exact Function.update_self k x v.1
  | opening i => exact Function.update_self i x v.2
  | endOfProof => rfl

theorem restore (d : Draw) (v : Block) (x : d.Values) :
    replace d (replace d v x) (read d v) = v := by
  cases d <;> simp only [Draw.Values] at x <;> simp [replace, read]

variable {Id Output : Type}

def project (table : Tape Id) : Source Id := fun a => read (draw a) (table a)

def fill (aux : Tape Id) (fs : Source Id) : Tape Id :=
  fun a => replace (draw a) (aux a) (fs a)

theorem read_fill (aux : Tape Id) (fs : Source Id) (a : Key Id) :
    read (draw a) (fill aux fs a) = fs a :=
  read_replace _ _ _

theorem project_fill (aux : Tape Id) (fs : Source Id) : project (fill aux fs) = fs :=
  funext (read_fill aux fs)

private def swap (p : Tape Id × Source Id) : Tape Id × Source Id := (fill p.1 p.2, project p.1)

private theorem swap_twice : Function.Involutive (swap (Id := Id)) := by
  rintro ⟨aux, fs⟩
  exact Prod.ext (funext fun a => restore (draw a) (aux a) (fs a)) (project_fill aux fs)

theorem law [Finite Id] (score : Tape Id → ℝ) :
    (𝔼 aux : Tape Id, 𝔼 fs : Source Id, score (fill aux fs)) = 𝔼 table, score table := by
  rw [← expect_pair (fun p : Tape Id × Source Id => score (fill p.1 p.2))]
  refine (Fintype.expect_equiv swap_twice.toPerm _ (fun p => score p.1) (fun _ => rfl)).trans ?_
  rw [expect_pair]
  simp

def compile : OracleComp (Key Id) Block Output → Tape Id → Adaptive.Run (Key Id) Values Output
  | .done out, _ => .done out
  | .query a next, aux => .query a fun x => compile (next (replace (draw a) (aux a) x)) aux

theorem compile_run (p : OracleComp (Key Id) Block Output) (aux : Tape Id) (fs : Source Id) :
    (compile p aux).run fs = p.run (fill aux fs) := by
  induction p with
  | done => rfl
  | query a _ ih => exact ih (fill aux fs a)

theorem compile_queries (p : OracleComp (Key Id) Block Output) (aux : Tape Id) (fs : Source Id) :
    (compile p aux).queries fs = p.queries (fill aux fs) := by
  induction p with
  | done => rfl
  | query a _ ih => exact congrArg (a :: ·) (ih (fill aux fs a))

theorem compile_bound (aux : Tape Id) {p : OracleComp (Key Id) Block Output} {n : ℕ}
    (h : p.QueryBound n) : (compile p aux).Bound n := by
  induction h with
  | done => exact .done _ _
  | query a _ _ _ ih => exact .query _ _ _ fun x => ih (replace (draw a) (aux a) x)

theorem adaptive [Finite Id] (p : OracleComp (Key Id) Block Output)
    (score : Tape Id → Source Id → Output → ℝ) :
    (𝔼 aux : Tape Id, 𝔼 fs : Source Id, score (fill aux fs) fs ((compile p aux).run fs)) =
      𝔼 table : Tape Id, score table (project table) (p.run table) := by
  rw [← law (fun table => score table (project table) (p.run table))]
  simp only [project_fill, compile_run]

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.read_replace
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.restore
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.read_fill
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.project_fill
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.law
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.compile_run
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.compile_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.compile_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded.adaptive

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Padded
