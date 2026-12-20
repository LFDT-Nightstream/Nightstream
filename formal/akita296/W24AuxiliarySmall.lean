import W24Auxiliary
import W24ByteShort
import W24ReplayPass

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary.Small

open Factored.Small.Ideal
open Short (encoding resolve select)
open Starstream.Work.Bytes (play compile)
open NightstreamFPrime.Spec.Compression.Akita
open Replay.Simulate (comp)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed : Type}

abbrev Cell (k : Key Id) := Padded.Block × Values k

def decode (k : Key Id) (reply : Reply) (v : Cell k) : Padded.Block :=
  Padded.replace (draw k) v.1 (emit k (reply, v.2))

variable (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector)

noncomputable def call (seed : Seed) (table : Starstream.Oracle Id) :=
  replay encoding resolve decode table (play encoding a (Short.verify cfg) s seed) (fun _ => none) []

theorem cost (seed : Seed) (table : Starstream.Oracle Id) :
    (call cfg a s seed table).Bound (submittedQueries + 570) :=
  bound encoding resolve decode table
    (play_total encoding ((a.bound s seed).mono ((a.ledger s seed).eligible (a.worst s seed)))
      (Short.verify_bound cfg)) _ _

variable [Fintype Seed]

abbrev Coins := Short.Coins Id (Starstream.Work.Bytes.Coins encoding a) × Source Id

noncomputable def shared (c : Coins a) :=
  tape (Cell := Cell) (Starstream.Work.Bytes.rawHash encoding a c.1.1 c.1.2.1)
    c.1.2.2.1 (fun k => (c.1.2.2.2 k, c.2 k))

variable [Nonempty Id]

theorem exact_call (c : Coins a) (table : Starstream.Oracle Id) :
    let p := Short.reduction cfg (compile encoding a) s c
    let seen := observe (call cfg a s c.1.1.1 table) (shared a c)
    ((Short.output seen.1).pages, seen.2) = (p.run table, p.queries table) := by
  have h := agrees encoding resolve decode table (Digest.ByteOracle.frozen c.1.1.2)
    c.1.2.1 c.1.2.2.1 (fun k => (c.1.2.2.2 k, c.2 k))
    (play encoding a (Short.verify cfg) s c.1.1.1) (fun _ => none) []
  rw [play, supply_play] at h
  dsimp only
  refine (congrArg (fun x : Option (Short.Result cfg) × List (Key Id) =>
    ((Short.output x.1).pages, x.2)) h).trans ?_
  simp only [Short.reduction, Factored.Small.program, Factored.Small.project_output,
    Factored.Small.project_queries, compiled, Adaptive.Run.compile_run, Adaptive.Run.compile_queries,
    Short.meter, Adaptive.Run.run_bind, Adaptive.Run.queries_bind, Adaptive.Run.queries,
    List.append_nil, Padded.compile_run, Padded.compile_queries, Adaptive.Run.run]
  rfl

end
end ProtogaLattice.Akita.Fresh24.Auxiliary.Small

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.exact_call
