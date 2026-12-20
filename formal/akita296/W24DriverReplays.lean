import W24DriverExtract
import W24AuxiliaryReplays

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (compile)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Pieces.V2.Linked
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Id Seed K : Type} {V : K → Type} {b : ℕ} {s : W24.SetupVector}

abbrev Experiment (Id : Type) (s : W24.SetupVector) :=
  W24.Experiment (Starstream.Message Id) W24Link.Coord 568 s

variable (x : Experiment Id s) (p : Starstream.Producer Id)
  (coins : Starstream.Coins Id b)

noncomputable def checkpoint :
    Driver Id (Starstream.Transcript Id × Option (x.Inner ⊕ W24.Break s)) :=
  W24.Driver.extraction x.create.row.checkpoint coins.1 (x.tapeEquiv b coins.2)

structure Accounted {T U Z : Type} (reply : T → U) (driver : OracleComp T U Z)
    (out : Z) (runs limit : ℕ) (call : T → Adaptive.Run K V U)
    (seed : Adaptive.Table V) [DecidableEq K] : Prop where
  faithful : Faithful call seed reply driver limit
  output : (sparse call driver).run seed = out
  executions : (driver.queries reply).length ≤ runs
  lookups : ((execute call driver).queries seed).length ≤ runs * limit
  entries : ((sparse call driver).queries seed).length ≤ runs * limit

abbrev Extraction (call : Starstream.Oracle Id → Adaptive.Run K V (Response Id))
    (seed : Adaptive.Table V) [DecidableEq K] :=
  Accounted (response p) (checkpoint x coins)
    (x.create.row.checkpoint.protocol.final p coins.1, x.output p coins)
    (x.runs p coins) (submittedQueries + 570) call seed

theorem extraction [DecidableEq K] {call : Starstream.Oracle Id → Adaptive.Run K V (Response Id)}
    {seed : Adaptive.Table V}
    (h : Faithful call seed (response p) (checkpoint x coins) (submittedQueries + 570)) :
    Extraction x p coins call seed := by
  have reads := W24.Driver.extraction_reads x.create.row.checkpoint p x.create.locality
    coins.1 (x.tapeEquiv b coins.2)
  have count : ((checkpoint x coins).queries (response p)).length ≤ x.runs p coins := reads.2
  have bound := h.lookups.trans (Nat.mul_le_mul_right _ count)
  exact ⟨h, h.output.trans reads.1, count, bound, h.entries.trans bound⟩

variable [Nonempty Id] [Fintype Seed]

namespace Small

theorem extraction (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector)
    (c : Coins a) (coins : Starstream.Coins Id b) :
    Extraction (Starstream.experiment cfg.registry s)
      (Short.reduction cfg (compile encoding a) s c) coins
      (invocation cfg a s c.1.1.1) (shared a c) :=
  Auxiliary.extraction _ _ _ (replays cfg a s c _)

end Small

namespace Medium

theorem extraction (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed) (s : W24.SetupVector)
    (c : Coins a) (coins : Starstream.Coins Id b) :
    Extraction (Starstream.experiment cfg.registry s)
      (Verifier.reduction cfg (compile encoding a) s c) coins
      (invocation cfg a s c.1.1.1) (shared a c) :=
  Auxiliary.extraction _ _ _ (replays cfg a s c _)

end Medium

end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.extraction
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.extraction
