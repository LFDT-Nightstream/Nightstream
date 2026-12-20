import W24Auxiliary
import W24ByteLinked

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary.Medium

open Factored.Small.Ideal
open Short (encoding resolve select)
open Starstream.Work.Bytes (play compile)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Replay.Simulate (comp)
open Pieces.V2.Linked
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type}

abbrev Cell (_ : Key Id) := Paired.Block

def decode (k : Key Id) (reply : Reply) (v : Cell k) : Paired.Block :=
  Paired.emit k (reply, v)

variable (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed) (s : W24.SetupVector)

noncomputable def call (seed : Seed) (table : Starstream.Oracle Id) :=
  replay encoding resolve decode table (play encoding a (Verifier.verify cfg) s seed) (fun _ => none) []

theorem cost (seed : Seed) (table : Starstream.Oracle Id) :
    (call cfg a s seed table).Bound (submittedQueries + 570) :=
  bound encoding resolve decode table
    (play_total encoding ((a.bound s seed).mono ((a.ledger s seed).eligible (a.worst s seed)))
      (Verifier.verify_bound cfg)) _ _

variable [Fintype Seed]

abbrev Coins := Verifier.Coins Id (Starstream.Work.Bytes.Coins encoding a) × Paired.Tape Id

noncomputable def shared (c : Coins a) :=
  tape (Cell := Cell) (Starstream.Work.Bytes.rawHash encoding a c.1.1 c.1.2.1)
    c.1.2.2 c.2

private theorem replay_queries {O : Type} (p : Verifier.Experiment Id O)
    (out : O → Factored.Small.Submission Id) (hash : Short.Hash)
    (aux : Verifier.Oracle Id) (t : Paired.Tape Id) (table : Starstream.Oracle Id) :
    (Paired.replay p out hash aux t).queries table =
      (comp resolve select aux hash p (fun _ => none) []).queries (Paired.feed t table) := by
  simp only [Paired.replay, Factored.Small.project_queries, Paired.compile_queries]
  generalize comp resolve select aux hash p (fun _ => none) [] = q
  induction q with
  | done => rfl
  | query k _ ih => exact congrArg (k :: ·) (ih (Paired.feed t table k))

variable [Nonempty Id]

theorem exact_call (c : Coins a) (table : Starstream.Oracle Id) :
    let p := Verifier.reduction cfg (compile encoding a) s c
    let seen := observe (call cfg a s c.1.1.1 table) (shared a c)
    ((Verifier.output seen.1).pages, seen.2) = (p.run table, p.queries table) := by
  have h := agrees encoding resolve decode table (Digest.ByteOracle.frozen c.1.1.2)
    c.1.2.1 c.1.2.2 c.2 (play encoding a (Verifier.verify cfg) s c.1.1.1) (fun _ => none) []
  rw [play, supply_play] at h
  dsimp only
  refine (congrArg (fun x : Option (Verifier.Result cfg) × List (Key Id) =>
    ((Verifier.output x.1).pages, x.2)) h).trans ?_
  simp only [Verifier.reduction, Paired.replay_run, replay_queries,
    Replay.Simulate.comp_run, Replay.Simulate.simulate_oracle]
  rfl

end
end ProtogaLattice.Akita.Fresh24.Auxiliary.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.exact_call
