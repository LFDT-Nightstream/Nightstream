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

structure Producer (Id Seed : Type) where
  run : SetupVector → Seed → Experiment (SlotId Id) (Bundle Id)
  ledger : SetupVector → Seed → Starstream.Work.Ledger
  worst : ∀ s seed, (ledger s seed).W < 2 ^ 10
  bound : ∀ s seed, ∃ q h, q + h ≤ (ledger s seed).onlineQueries ∧ (run s seed).Bound q h

abbrev Coins (Id Seed : Type) := Seed × Hash × Oracle (SlotId Id)

variable {Id Seed : Type} (cfg : Policy Id) (a : Producer Id Seed) (s : SetupVector)

theorem Producer.limit (seed : Seed) : (a.run s seed).Bound 1023 1023 := by
  obtain ⟨q, h, paid, bounded⟩ := a.bound s seed
  have le := paid.trans ((a.ledger s seed).eligible (a.worst s seed))
  exact bounded.mono (by omega) (by omega)

theorem Producer.charged (seed : Seed) (fs : Oracle (SlotId Id)) (hash : Hash) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((a.run s seed).trace fs hash).length + l.onlineOther < 2 ^ 10 := by
  obtain ⟨q, h, paid, bounded⟩ := a.bound s seed
  exact lt_of_le_of_lt
    (Nat.add_le_add_right (Nat.add_le_add_left ((Short.trace_length bounded fs hash).trans paid) _) _)
    (a.worst s seed)

def run (seed : Seed) := check cfg (a.run s seed)

def channel (c : Coins Id Seed) (fs : Paired.Tape (SlotId Id)) : Oracle (SlotId Id) :=
  oracle resolve select fs c.2.2 c.2.1 (run cfg a s c.1) []

def trial (c : Coins Id Seed) (fs : Paired.Tape (SlotId Id)) :=
  (run cfg a s c.1).eval (channel cfg a s c fs) c.2.1

abbrev Tape (Id Seed : Type) := Coins Id Seed × Paired.Tape (SlotId Id)
abbrev Sample (Id Seed : Type) := Starstream.Randomness (SlotId Id) (Tape Id Seed)

def output {cfg : Policy Id} (i : Fin 64) (x : Outcome cfg) : Submission (SlotId Id) :=
  match x.readings i with
  | some v => v.submission
  | none => Raw.Packet.fallback (x.bundle.piece i)

def reduction (i : Fin 64) : Starstream.Program (SlotId Id) (Tape Id Seed) :=
  fun setup coins => Paired.replay (run cfg a setup coins.1.1) (output i) coins.1.2.1 coins.1.2.2 coins.2

theorem limited (i : Fin 64) : Starstream.Limited (reduction cfg a i) 37375 :=
  fun setup coins => Paired.replay_bound _ _ _ _ _ (check_bound cfg _ (a.limit setup coins.1.1))

theorem observed (i : Fin 64) (c : Coins Id Seed) (aux : Paired.Tape (SlotId Id))
    (table : Starstream.Oracle (SlotId Id)) :
    (reduction cfg a i s (c, aux)).run table =
      (output i (trial cfg a s c (Paired.feed aux table))).pages :=
  Paired.replay_run (run cfg a s c.1) (output i) c.2.1 c.2.2 aux table

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Producer.limit
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Producer.charged
#audit_axioms ProtogaLattice.Akita.Fresh24.History.limited
#audit_axioms ProtogaLattice.Akita.Fresh24.History.observed
end
end ProtogaLattice.Akita.Fresh24.History
