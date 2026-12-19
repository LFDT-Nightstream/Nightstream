import W24HistoryCost
import W24QueryLedger
import W24HistoryBundle
import W24PairedReplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

open Replay.Simulate
open W24 (SetupVector)

abbrev Producer (Id Seed : Type) (n : ℕ) :=
  Starstream.Work.Producer Seed (Point (SlotId Id n)) Paired.Block Input DigestValue (Bundle Id n)

abbrev Coins (Id Seed : Type) (n : ℕ) := Seed × Hash × Oracle (SlotId Id n)

variable {Id Seed : Type} {n : ℕ} (cfg : Policy Id n) (a : Producer Id Seed n) (s : SetupVector)

def run (seed : Seed) := check cfg (a.run s seed)

def channel (c : Coins Id Seed n) (fs : Paired.Tape (SlotId Id n)) : Oracle (SlotId Id n) :=
  oracle resolve select fs c.2.2 c.2.1 (run cfg a s c.1) []

def trial (c : Coins Id Seed n) (fs : Paired.Tape (SlotId Id n)) :=
  (run cfg a s c.1).eval (channel cfg a s c fs) c.2.1

abbrev Tape (Id Seed : Type) (n : ℕ) := Coins Id Seed n × Paired.Tape (SlotId Id n)
abbrev Sample (Id Seed : Type) (n : ℕ) := Starstream.Randomness (SlotId Id n) (Tape Id Seed n)

def output {cfg : Policy Id n} (i : Fin n) (x : Outcome cfg) : Submission (SlotId Id n) :=
  match x.readings i with
  | some v => v.submission
  | none => Raw.Packet.fallback (x.bundle.piece i)

def reduction (i : Fin n) : Starstream.Program (SlotId Id n) (Tape Id Seed n) :=
  fun setup coins => Paired.replay (run cfg a setup coins.1.1) (output i) coins.1.2.1 coins.1.2.2 coins.2

theorem limited (i : Fin n) : Starstream.Limited (reduction cfg a i) (W24.HistoryCost.queries n) := by
  rw [W24.HistoryCost.counted n cfg.length_le]
  exact fun setup coins => Paired.replay_bound _ _ _ _ _ (check_counts cfg _ (a.limit setup coins.1.1))

theorem observed (i : Fin n) (c : Coins Id Seed n) (aux : Paired.Tape (SlotId Id n))
    (table : Starstream.Oracle (SlotId Id n)) :
    (reduction cfg a i s (c, aux)).run table =
      (output i (trial cfg a s c (Paired.feed aux table))).pages :=
  Paired.replay_run (run cfg a s c.1) (output i) c.2.1 c.2.2 aux table

#audit_axioms ProtogaLattice.Akita.Fresh24.History.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.History.observed
end
end ProtogaLattice.Akita.Fresh24.History
