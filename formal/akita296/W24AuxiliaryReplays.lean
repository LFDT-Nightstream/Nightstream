import W24AuxiliarySmall
import W24AuxiliaryMedium
import W24AuxiliaryDriver

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 450000

namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Factored.Small.Ideal
open Short (encoding)
open Starstream.Work.Bytes (compile)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Pieces.V2.Linked
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Response (Id : Type) := (ℕ → Starstream.Message Id) × List (Key Id)
abbrev Driver (Id Z : Type) := OracleComp (Starstream.Oracle Id) (Response Id) Z

variable {Id Seed Z : Type} [Nonempty Id] [Fintype Seed]

def response (p : Starstream.Producer Id) (table : Starstream.Oracle Id) : Response Id :=
  (p.run table, p.queries table)

namespace Small

variable (cfg : Protocol Id) (a : Short.ByteProducer Id Seed) (s : W24.SetupVector)

noncomputable def invocation (seed : Seed) (table : Starstream.Oracle Id) :=
  report (fun v => (Short.output v).pages) (call cfg a s seed table)

theorem replays (c : Coins a) (driver : Driver Id Z) :
    Faithful (invocation cfg a s c.1.1.1) (shared a c)
      (response (Short.reduction cfg (compile encoding a) s c)) driver (submittedQueries + 570) := by
  refine faithful _ _ _ ?_ ?_ driver
  · intro t
    rw [invocation, report_run]
    exact exact_call cfg a s c t
  · exact fun t => report_bound _ (cost cfg a s _ t)

end Small

namespace Medium

variable (cfg : Verifier.Protocol Id) (a : Verifier.ByteProducer Id Seed) (s : W24.SetupVector)

noncomputable def invocation (seed : Seed) (table : Starstream.Oracle Id) :=
  report (fun v => (Verifier.output v).pages) (call cfg a s seed table)

theorem replays (c : Coins a) (driver : Driver Id Z) :
    Faithful (invocation cfg a s c.1.1.1) (shared a c)
      (response (Verifier.reduction cfg (compile encoding a) s c)) driver (submittedQueries + 570) := by
  refine faithful _ _ _ ?_ ?_ driver
  · intro t
    rw [invocation, report_run]
    exact exact_call cfg a s c t
  · exact fun t => report_bound _ (cost cfg a s _ t)

end Medium

end
end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Small.replays
#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.Medium.replays
