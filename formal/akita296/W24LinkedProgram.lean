import W24QueryLedger
import W24PairedReplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open Factored.Small (Submission)
open Factored.Small.Ideal.Short (Hash resolve select)
open Factored.Small.Ideal
open W24 (SetupVector)

attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Producer (Id Seed : Type) :=
  Starstream.Work.Producer Seed (Short.Point Id) Paired.Block Short.Input Short.DigestValue (Raw.Packet Id) submittedQueries

abbrev Coins (Id Seed : Type) := Seed × Hash × Oracle Id

variable {Id Seed : Type} (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def run (seed : Seed) := check cfg (a.run s seed)

def channel (c : Coins Id Seed) (fs : Paired.Tape Id) : Oracle Id :=
  oracle resolve select fs c.2.2 c.2.1 (run cfg a s c.1) []

def trial (c : Coins Id Seed) (fs : Paired.Tape Id) :=
  (run cfg a s c.1).eval (channel cfg a s c fs) c.2.1

variable [Nonempty Id]

def output {cfg : Protocol Id} : Option (Result cfg) → Submission Id
  | some v => v.submission
  | none => Raw.Packet.fallback ⟨Classical.arbitrary Id, ByteArray.empty⟩

def reduction : Starstream.Program Id (Coins Id Seed × Paired.Tape Id) :=
  fun setup coins => Paired.replay (run cfg a setup coins.1.1) output coins.1.2.1 coins.1.2.2 coins.2

theorem limited : Starstream.Limited (reduction cfg a) 66103 :=
  fun setup coins => Paired.replay_bound _ _ _ _ _ (check_bound cfg (a.limit setup coins.1.1))

theorem observed (c : Coins Id Seed) (aux : Paired.Tape Id) (table : Starstream.Oracle Id) :
    (reduction cfg a s (c, aux)).run table =
      (output (trial cfg a s c (Paired.feed aux table))).pages :=
  Paired.replay_run (run cfg a s c.1) output c.2.1 c.2.2 aux table

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.observed

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
