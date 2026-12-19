import W24HistoryMemory
import W24HistoryObserver
import W24Projection
import W24Budget

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 240000

namespace ProtogaLattice.Akita.Fresh24.History.Global

open ProtogaLattice.Exec
open W24
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

variable {Id Seed : Type} {n : ℕ} (registry : Id → Registered n)
  (program : Fin n → Starstream.Program (Id × Fin n) Seed)
  (stream : W24.Lazy.StreamFees) (s : SetupVector)

abbrev slices (p : Id × Fin n) : Slice n := (registry p.1, p.2)
abbrev Packet := (entry : Id) × (registry entry).Report
abbrev Observations := HistoryObserver.Observations (Starstream.experiment (slices registry) s) n

def StateWin (pkt : Packet registry) := (registry pkt.1).StateWin pkt.2
def ChainWin (pkt : Packet registry) := (registry pkt.1).ChainWin pkt.2
def RoundWin (pkt : Packet registry) := (registry pkt.1).RoundWin pkt.2
def Win (pkt : Packet registry) :=
  StateWin registry pkt ∨ ChainWin registry pkt ∨ RoundWin registry pkt

def collect (f : Fin n → Option root.Weak) : Option (Fin n → root.Weak) :=
  if h : ∀ i, (f i).isSome then some (fun i => (f i).get (h i)) else none

theorem collect_eq (f : Fin n → Option root.Weak) (ω : Fin n → root.Weak)
    (found : ∀ i, f i = some (ω i)) : collect f = some ω := by
  have same : f = fun i => some (ω i) := funext found
  subst f
  unfold collect
  rw [dite_eq_left (by intro i; rfl)]
  rfl

def packet (entry : Id) (ω : Fin n → root.Weak) : Packet registry :=
  ⟨entry, (registry entry).report (fun i => Starstream.source (ω i))⟩

variable [NeZero n]

def project (obs : Observations registry s) : Option (Packet registry) :=
  (collect (fun i => Starstream.rootOpening (slices registry) s (obs i).2)).map
    (packet registry ((obs 0).1.wire 0).data.1.1.1)

def Reported (obs : Observations registry s) : Prop :=
  ∃ pkt, project registry s obs = some pkt ∧ Win registry pkt

def Hit (sample : Starstream.Randomness (Id × Fin n) Seed) : Prop :=
  Reported registry s (HistoryObserver.observe (Starstream.experiment (slices registry) s)
    (fun i => program i s sample.1) sample.2)

theorem hit_of_report (sample : Starstream.Randomness (Id × Fin n) Seed)
    (entry : Id) (ω : Fin n → root.Weak)
    (first : ((Starstream.original (slices registry) s (program 0 s sample.1) sample.2.1).wire 0).data.1.1 =
      (entry, 0))
    (found : ∀ i, Starstream.recover (slices registry) s (program i s sample.1) sample.2 = some (ω i))
    (hit : let r := registry entry
           let pkt := r.report (fun i => Starstream.source (ω i))
           r.StateWin pkt ∨ r.ChainWin pkt ∨ r.RoundWin pkt) :
    Hit registry program s sample := by
  refine ⟨packet registry entry ω, ?_, hit⟩
  unfold project HistoryObserver.observe
  simp only [Starstream.observed, first]
  unfold Starstream.recover at found
  rw [collect_eq _ ω found]
  rfl

def reporter (coins : W24.Raw.Coins Seed) : W24.Steps (Option (Packet registry)) :=
  HistoryObserver.action (Output := fun _ => Packet registry) stream
    (Starstream.experiment (slices registry)) program (fun setup _ => project registry setup) s coins

theorem reporter_within (coins : W24.Raw.Coins Seed) :
    (reporter registry program stream s coins).Within
      ((HistoryObserver.observed stream (Starstream.experiment (slices registry)) program s coins).bind
        (project registry s)) (HistoryObserver.time stream n) :=
  HistoryObserver.action_within (Output := fun _ => Packet registry) stream
    (Starstream.experiment (slices registry)) program (fun setup _ => project registry setup) s coins

variable [Fintype Seed]

def game (win : Packet registry → Prop) : ℝ :=
  𝔼 coins : W24.Raw.Coins Seed,
    if ∃ pkt, (reporter registry program stream s coins).runFor (HistoryObserver.time stream n) =
        some (some pkt) ∧ win pkt then (1 : ℝ) else 0

theorem union_three {u v w z : Prop} [Decidable u] [Decidable v] [Decidable w] [Decidable z]
    (cases : u → v ∨ w ∨ z) :
    (if u then (1 : ℝ) else 0) ≤
      (if v then 1 else 0) + (if w then 1 else 0) + (if z then 1 else 0) := by
  split_ifs <;> norm_num
  rcases cases (by assumption) with _ | _ | _ <;> contradiction

theorem game_le :
    game registry program stream s (Win registry) ≤
      game registry program stream s (StateWin registry) +
      game registry program stream s (ChainWin registry) +
      game registry program stream s (RoundWin registry) := by
  unfold game
  simp only [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => union_three ?_
  rintro ⟨pkt, out, state | chain | round⟩
  · exact .inl ⟨pkt, out, state⟩
  · exact .inr (.inl ⟨pkt, out, chain⟩)
  · exact .inr (.inr ⟨pkt, out, round⟩)

variable [Finite Id] [Nonempty Seed]

theorem bounded (length_le : n ≤ 64)
    (limited : ∀ i seed, (program i s seed).QueryBound (HistoryCost.queries n))
    (state : game registry program stream s (StateWin registry) ≤ 1 / 2 ^ 13)
    (chain : game registry program stream s (ChainWin registry) ≤ 1 / 2 ^ 13)
    (round : game registry program stream s (RoundWin registry) ≤ 1 / 2 ^ 13) :
    (𝔼 sample : Starstream.Randomness (Id × Fin n) Seed,
      if Hit registry program s sample then (1 : ℝ) else 0) ≤ 2 / 2 ^ 20 + 3 / 2 ^ 13 := by
  have transfer := HistoryObserver.transfer_action (Output := fun _ => Packet registry) stream
    (Starstream.experiment (slices registry)) program (fun setup _ => Reported registry setup)
    (fun setup _ => project registry setup) s (fun _ _ => Win registry) (fun _ _ => id)
    length_le limited (Fintype.card_fin _) rfl
  have hashes := (game_le registry program stream s).trans (add_le_add (add_le_add state chain) round)
  refine transfer.trans ((add_le_add le_rfl (add_le_add le_rfl hashes)).trans ?_)
  norm_num

end
end ProtogaLattice.Akita.Fresh24.History.Global

#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.collect_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.hit_of_report
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.reporter_within
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.union_three
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.game_le
#audit_axioms ProtogaLattice.Akita.Fresh24.History.Global.bounded
