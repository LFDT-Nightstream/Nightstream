import NightstreamFPrime.Spec.Compression.Akita.Replay.SpongeModel
import NightstreamFPrime.Spec.Compression.Akita.Extract.Recursion
import tests.Meta.AxiomAudit

/-! Coordinate queries in the classical random-oracle model of SuperNeo #296,
`Replay.expect_curry`. The root address and coordinate are separate inputs. -/

namespace ProtogaLattice.Akita.IndexedQueries

open NightstreamFPrime.Spec.RandomOracle
open scoped BigOperators

variable {A I V R : Type}

def grouped : OracleComp (A × I) V R → OracleComp A (I → V) R
  | .done r => .done r
  | .query (a,i) next => .query a fun values => grouped (next (values i))

theorem run (p : OracleComp (A × I) V R) (table : A → I → V) :
    (grouped p).run table = p.run (Function.uncurry table) := by
  induction p with
  | done => rfl
  | query x next ih => exact ih _

theorem queries (p : OracleComp (A × I) V R) (table : A → I → V) :
    (grouped p).queries table = (p.queries (Function.uncurry table)).map Prod.fst := by
  induction p with
  | done => rfl
  | query x next ih => exact congrArg (x.1 :: ·) (ih _)

theorem queryBound {p : OracleComp (A × I) V R} {Q : ℕ} (h : p.QueryBound Q) :
    (grouped p).QueryBound Q := by
  induction h with
  | done => exact .done _ _
  | query x next bound _ ih => exact .query _ _ _ fun values => ih (values x.2)

theorem uniformRun [Fintype A] [DecidableEq A] [Fintype I] [DecidableEq I] [Fintype V]
    (p : OracleComp (A × I) V R) (score : R → ℝ) :
    (𝔼 table : A → I → V, score ((grouped p).run table)) =
      𝔼 table : A × I → V, score (p.run table) := by
  simp only [run]
  exact NightstreamFPrime.Spec.Compression.Akita.Replay.Sponge.expect_curry
    (fun table => score (p.run table))

theorem uniformTable [Fintype A] [DecidableEq A] [Fintype I] [DecidableEq I] [Fintype V]
    (score : (A → I → V) → ℝ) :
    (𝔼 table : A × I → V, score (Function.curry table)) = 𝔼 table, score table :=
  (NightstreamFPrime.Spec.Compression.Akita.Replay.Sponge.expect_curry
    (fun table => score (Function.curry table))).symm

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance low] Classical.propDecidable

theorem acceptedMiss {Wire Coord Slot Inner BreakT CandT KeyT Wit : Type} {total start : ℕ}
    [Fintype Slot] [Nonempty Slot] [Fintype Coord] [DecidableEq Coord] [Finite Wire]
    {accept : Prefix Wire (Option Coord → Slot) total → Prop}
    {opens : Prefix Wire (Option Coord → Slot) total → Wit → Prop}
    {body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total)
      (Option Coord) Slot (ℕ → Wire) Inner BreakT CandT KeyT Wit}
    {error : ℝ} {loops tree : ℕ} (suffix : Tier.Suffix accept start opens body error loops tree)
    (initial : start = 0) (prover : OracleComp (Address Wire total × Option Coord) Slot (ℕ → Wire))
    {queries budget : ℕ} (bounded : prover.QueryBound queries) (positive : 0 < budget) :
    (𝔼 table : Address Wire total × Option Coord → Slot,
      𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget body.protocol.stages,
      if accept (body.protocol.path (prover.run table) (Function.curry table) body.protocol.stages) ∧
        NightstreamFPrime.Spec.Checkpoint.extract body (grouped prover) budget
          (Function.curry table) tape = none then (1 : ℝ) else 0) ≤
      (queries + 1) * error + (queries + 1) * loops / budget := by
  classical
  let score := fun table => 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget body.protocol.stages,
    if accept (body.protocol.final (grouped prover) table) ∧
      NightstreamFPrime.Spec.Checkpoint.extract body (grouped prover) budget table tape = none
      then (1 : ℝ) else 0
  have path (table : Address Wire total × Option Coord → Slot) :
      body.protocol.final (grouped prover) (Function.curry table) =
        body.protocol.path (prover.run table) (Function.curry table) body.protocol.stages :=
    congrArg (fun wires => body.protocol.path wires (Function.curry table) body.protocol.stages)
      (run prover (Function.curry table))
  simp_rw [← path]
  calc
    _ = 𝔼 table, score table := uniformTable score
    _ ≤ _ := by
      have bound := suffix.extraction_le initial (grouped prover) (queryBound bounded) positive
      rw [congrArg Protocol.accept suffix.protocol] at bound
      exact bound

#audit_axioms ProtogaLattice.Akita.IndexedQueries.acceptedMiss
#audit_axioms ProtogaLattice.Akita.IndexedQueries.queryBound
#audit_axioms ProtogaLattice.Akita.IndexedQueries.queries
#audit_axioms ProtogaLattice.Akita.IndexedQueries.uniformRun

end ProtogaLattice.Akita.IndexedQueries
