import W24Budget

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.Starstream.Work

open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open W24 (SetupVector Index Challenge)
open W24Link (Coord)

noncomputable section

/-- The registrant supplies worst-case charges in work units. Each oracle call
costs at least one unit. The other entries are declared charges, with no claim
that Lean evaluates the program or measures its physical execution time. -/
structure Ledger where
  preparation : ℕ
  retainedInput : ℕ
  advice : ℕ
  onlineQueries : ℕ
  onlineOther : ℕ

def Ledger.W (l : Ledger) : ℕ :=
  l.preparation + l.retainedInput + l.advice + l.onlineQueries + l.onlineOther

theorem Ledger.eligible (l : Ledger) {limit : ℕ} (h : l.W < limit + 1) : l.onlineQueries ≤ limit := by
  unfold Ledger.W at h
  omega

theorem query_mono {Point Answer Output : Type} {p : OracleComp Point Answer Output}
    {q k : ℕ} (bound : p.QueryBound q) (le : q ≤ k) : p.QueryBound k := by
  induction bound generalizing k with
  | done => exact .done _ _
  | query point next n each ih =>
    cases k with
    | zero => omega
    | succ k => exact .query point next k fun answer => ih answer (Nat.le_of_succ_le_succ le)

variable {Id Seed : Type} {program : Program Id Seed}

/-- Registration covers every setup and seed, and every branch of the prover
for those inputs. A budget averaged over successful transcripts is insufficient. -/
structure Registration (program : Program Id Seed) where
  ledger : SetupVector → Seed → Ledger
  worst : ∀ setup seed, (ledger setup seed).W < 2 ^ 10
  charged : ∀ setup seed, (program setup seed).QueryBound (ledger setup seed).onlineQueries

theorem Registration.limited (r : Registration program) : Limited program 1023 :=
  fun setup seed => query_mono (r.charged setup seed)
    ((r.ledger setup seed).eligible (r.worst setup seed))

theorem Registration.trace (r : Registration program) (s : SetupVector) (seed : Seed) :
    ∀ oracle, let l := r.ledger s seed
              l.preparation + l.retainedInput + l.advice +
                ((program s seed).queries oracle).length + l.onlineOther < 2 ^ 10 := by
  intro oracle
  dsimp only
  exact lt_of_le_of_lt
    (Nat.add_le_add_right (Nat.add_le_add_left ((r.charged s seed).queries_length_le oracle) _) _)
    (r.worst s seed)

variable (stream : W24.Lazy.StreamFees)

def budget : Budget := ⟨1023, by decide, stream⟩

theorem samplerCap :
    W24.Priced.cap (budget stream).queries = 1561321841059734218604544 ∧
    W24.Priced.cap (budget stream).queries < 2 ^ 81 :=
  W24.Priced.ten_bit

def time : ℕ :=
  stream.setup + 1 + ((stream.request + 1) * 1561321841059734218604544 + (stream.output + 1))

theorem budget_time : (budget stream).time = time stream := by
  unfold Budget.time W24.Priced.time time
  rw [(samplerCap stream).1]
  rfl

variable (family : ∀ s, W24.Experiment (Message Id) Coord 568 s)

theorem sampler_bound (s : SetupVector) (seed : Seed) :
    (W24.Priced.query (budget stream).queries family program s seed).QueryBound
      1561321841059734218604544 := by
  rw [← (samplerCap stream).1]
  exact W24.Lazy.limit_bound _ _

theorem sampler_cost (s : SetupVector) (coins : W24.Raw.Coins Seed) :
    (W24.Priced.run (budget stream).queries stream family program s coins).cost ≤ time stream := by
  rw [← budget_time]
  exact (W24.Priced.run_within (budget stream).queries stream family program s coins).2

theorem solver_cost (fees : W24.SolverFees) (i : Index) (matrix : Challenge i)
    (coins : MatrixCoins Seed) :
    (W24.strictSolver fees (W24.Priced.run (budget stream).queries stream family program)
      (budget stream).time i matrix coins).cost ≤
      fees.embed i + 1 + (fees.report i + 1 + time stream) := by
  rw [← budget_time]
  exact (W24.strictSolver_within fees _ _ i matrix coins).2

theorem Registration.transfer [Finite Id] [Fintype Seed] [Nonempty Seed]
    (r : Registration program) (event : ∀ s, Seed → W24.Lazy.Observation (family s) → Prop) :
    W24.Raw.chance family program event ≤ 1 / 2 ^ 14 +
      (1 / 2 ^ 16 + W24.Priced.rawChance (budget stream).queries stream family program event) :=
  W24.Priced.transfer_event _ stream family program event (budget stream).upper r.limited
    (Fintype.card_fin _) rfl Moments.filtered64 Moments.filtered128

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Ledger.eligible
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.query_mono
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Registration.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Registration.trace
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.samplerCap
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.budget_time
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.sampler_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.sampler_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.solver_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.Work.Registration.transfer

end
end ProtogaLattice.Akita.Fresh24.Starstream.Work
