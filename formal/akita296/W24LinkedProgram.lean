import W24LinkedVerifier
import W24ShortProgram

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Factored.Small (Submission project project_bound project_output)
open Factored.Small.Ideal.Short (Hash resolve select)
open Factored.Small.Ideal
open W24 (SetupVector)

attribute [local instance low] Classical.propDecidable

noncomputable section

structure Producer (Id Seed : Type) where
  run : SetupVector → Seed → Experiment Id (Raw.Packet Id)
  ledger : SetupVector → Seed → Starstream.Work.Ledger
  worst : ∀ s seed, (ledger s seed).W < 2 ^ 10
  bound : ∀ s seed, ∃ q h, q + h ≤ (ledger s seed).onlineQueries ∧ (run s seed).Bound q h

abbrev Coins (Id Seed : Type) := Seed × Hash × Oracle Id

variable {Id Seed : Type} (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

theorem Producer.limit (seed : Seed) : (a.run s seed).Bound 1023 1023 := by
  obtain ⟨q, h, paid, bounded⟩ := a.bound s seed
  have le := paid.trans ((a.ledger s seed).eligible (a.worst s seed))
  exact bounded.mono (by omega) (by omega)

theorem Producer.charged (seed : Seed) (fs : Oracle Id) (hash : Hash) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((a.run s seed).trace fs hash).length + l.onlineOther < 2 ^ 10 := by
  obtain ⟨q, h, paid, bounded⟩ := a.bound s seed
  exact lt_of_le_of_lt
    (Nat.add_le_add_right (Nat.add_le_add_left ((Short.trace_length bounded fs hash).trans paid) _) _)
    (a.worst s seed)

def run (seed : Seed) := check cfg (a.run s seed)

def channel (c : Coins Id Seed) (fs : Paired.Tape Id) : Oracle Id :=
  oracle resolve select fs c.2.2 c.2.1 (run cfg a s c.1) []

def trial (c : Coins Id Seed) (fs : Paired.Tape Id) :=
  (run cfg a s c.1).eval (channel cfg a s c fs) c.2.1

section
variable {P Y A B : Type} (f : A → B)

private def adapt : OracleComp P Y A → Adaptive.Run P (fun _ => Y) B
  | .done x => .done (f x)
  | .query k next => .query k fun y => adapt (next y)

private theorem adapt_bound {p : OracleComp P Y A} {n : ℕ}
    (bound : p.QueryBound n) : (adapt f p).Bound n := by
  induction bound with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

private theorem adapt_run (p : OracleComp P Y A) (fs : P → Y) :
    (adapt f p).run fs = f (p.run fs) := by
  induction p with
  | done => rfl
  | query k _ ih => exact ih (fs k)
end

variable [Nonempty Id]

def output {cfg : Protocol Id} : Option (Result cfg) → Submission Id
  | some v => v.submission
  | none => Raw.Packet.fallback ⟨Classical.arbitrary Id, ByteArray.empty⟩

private def pairedProgram (c : Coins Id Seed) : Paired.Program Id (Submission Id) :=
  adapt (fun result => output result.1)
    (comp resolve select c.2.2 c.2.1 (run cfg a s c.1) (fun _ => none) [])

def reduction : Starstream.Program Id (Coins Id Seed × Paired.Tape Id) :=
  fun setup coins => project ((pairedProgram cfg a setup coins.1).compile Paired.emit coins.2)

theorem limited : Starstream.Limited (reduction cfg a) 1591 := by
  intro setup coins
  apply project_bound
  apply Paired.compile_bound
  exact adapt_bound _ (comp_bound resolve select coins.1.2.2 coins.1.2.1
    (check_bound cfg (a.limit setup coins.1.1)) (fun _ => none) [])

theorem observed (c : Coins Id Seed) (aux : Paired.Tape Id) (table : Starstream.Oracle Id) :
    (reduction cfg a s (c, aux)).run table =
      (output (trial cfg a s c (Paired.feed aux table))).pages := by
  simp only [reduction, project_output, Paired.compile_run, pairedProgram, adapt_run, comp_run,
    simulate_oracle, trial, channel]

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Producer.limit
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.Producer.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.observed

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
