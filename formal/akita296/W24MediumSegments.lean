import W24MediumRegistration
import W24PieceSecurity
import W24Round
import W24Joint

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open NightstreamFPrime.Spec.Compression.Akita (Table)
open Fin.CommRing
open Starstream (Program Budget Packet reporter project experiment)
open Exec.IVC.HeterogeneousCreate (Run)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

def targets {C : Exec.IVC.HeterogeneousCreate.Create} {I : Fin 5 → Type}
    (p : Pieces.Packet C I) : Fin 3 → List Round.View :=
  ![p.coordinator.targets, p.utxo.targets, p.interleaving.targets]

namespace Registration

variable {l : Ledger} (r : Registration l) (e : Entry l)

private theorem segment_pos {i : Fin 3} {cols : ℕ} {x : Run cols} {seed : List UInt8}
    (h : Matches l seed i x) : 0 < (l.start i).segmentSteps := by
  rw [h]
  exact x.planValid.positive.2.2.1

include r in
theorem claim_segments (c : Fin 3) : (e.claims c).segments.toNat = 1 := by
  apply e.valid.claim_segments r.ready
  fin_cases c
  · exact segment_pos r.coord
  · exact segment_pos r.utxo
  · exact segment_pos r.interleaving

theorem targets_le_one {I : Fin 5 → Type} (ev : Pieces.Evidence r.C I) (c : Fin 3) :
    (targets (Pieces.reports r.C (r.assemble e) ev) c).length ≤ 1 := by
  fin_cases c
  · change (Pieces.reports r.C (r.assemble e) ev).coordinator.targets.length ≤ 1
    simp only [Pieces.reports]
    split
    · rw [Pieces.report, List.length_map, List.length_range]
      exact (r.claim_segments e 0).le
    · exact Nat.zero_le _
  · change (Pieces.reports r.C (r.assemble e) ev).utxo.targets.length ≤ 1
    simp only [Pieces.reports]
    split
    · rw [Pieces.report, List.length_map, List.length_range]
      exact (r.claim_segments e 1).le
    · exact Nat.zero_le _
  · change (Pieces.reports r.C (r.assemble e) ev).interleaving.targets.length ≤ 1
    simp only [Pieces.reports]
    split
    · rw [Pieces.report, List.length_map, List.length_range]
      exact (r.claim_segments e 2).le
    · exact Nat.zero_le _

private theorem three_lanes (f : Fin 3 → ℕ) (bound : ∀ c, f c ≤ 1) : ∑ c, f c ≤ 3 := by
  exact (Finset.sum_le_sum (s := Finset.univ) fun c _ => bound c).trans (by simp)

theorem targets_le_three {I : Fin 5 → Type} (ev : Pieces.Evidence r.C I) :
    ∑ c, (targets (Pieces.reports r.C (r.assemble e) ev) c).length ≤ 3 :=
  three_lanes _ (r.targets_le_one e ev)

variable {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget)
  (s : W24.SetupVector) (coins : W24.Raw.Coins Seed) (packet : Packet r.protocol.registry)
  (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
    some (some packet))

include returned

theorem reporter_observe :
    ∃ w : Table, packet.2 = Pieces.reports r.C (r.assemble packet.1)
      ((r.statement packet.1).evidence w) := by
  have act := W24.Priced.action_within (Output := fun _ => Packet r.protocol.registry)
    prices.queries prices.work (experiment r.protocol.registry) program
    (fun t _ => project r.protocol.registry t) s coins
  unfold reporter Budget.time at returned
  rw [W24.Steps.runFor_eq, ite_eq_left act.2, act.1, Option.some.injEq] at returned
  obtain ⟨obs, _, found⟩ := Option.bind_eq_some_iff.mp returned
  unfold project at found
  obtain ⟨opening, _, rfl⟩ := Option.map_eq_some_iff.mp found
  exact ⟨Starstream.source opening, rfl⟩

theorem reporter_targets_le_one (c : Fin 3) :
    (targets packet.2 c).length ≤ 1 := by
  obtain ⟨w, observed⟩ := r.reporter_observe program prices s coins packet returned
  rw [observed]
  exact r.targets_le_one packet.1 ((r.statement packet.1).evidence w) c

theorem reporter_targets_le_three :
    ∑ c, (targets packet.2 c).length ≤ 3 :=
  three_lanes _ (r.reporter_targets_le_one program prices s coins packet returned)

end Registration
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.claim_segments
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.targets_le_one
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.targets_le_three
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.reporter_observe
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.reporter_targets_le_one
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Registration.reporter_targets_le_three
