import W24CreateRegistry
import W24Joint

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration

open NightstreamFPrime.Spec.Compression.Akita (Table)
open Fin.CommRing
open Starstream (Program Budget Packet reporter project experiment)

variable {l : Ledger} (r : Registration l) (e : Entry l)

include r in
theorem claim_segments (c : Fin 3) : (e.claims c).segments.toNat = 1 := by
  have equal := (r.ready c).2.1
  rw [r.starts c] at equal
  change (r.run c).n = (r.run c).plan.n at equal
  obtain ⟨_, _, _, _, _, _, _, count, _⟩ := (r.whole e).checked c
  change (e.claims c).steps.toNat * (r.run c).n =
    (e.claims c).segments.toNat * (r.run c).plan.n at count
  rw [(e.valid c).1, ← equal] at count
  exact Nat.eq_of_mul_eq_mul_right (r.run c).slot count.symm

theorem targets_le_one (w : Table) (c : Fin 3) :
    (Round.targets (Compact.reports (r.statement e).registered w c)).length ≤ 1 := by
  unfold Compact.reports
  cases (r.statement e).registered.evidence w c with
  | inl witness =>
    rw [Application.report, Round.targets, List.length_map, List.length_range]
    exact (r.claim_segments e c).le
  | inr pair =>
    obtain ⟨a, b⟩ := pair
    exact Nat.zero_le _

private theorem three_lanes (f : Fin 3 → ℕ) (bound : ∀ c, f c ≤ 1) : ∑ c, f c ≤ 3 := by
  exact (Finset.sum_le_sum (s := Finset.univ) fun c _ => bound c).trans (by simp)

theorem targets_le_three (w : Table) :
    ∑ c, (Round.targets (Compact.reports (r.statement e).registered w c)).length ≤ 3 :=
  three_lanes _ (r.targets_le_one e w)

variable {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget)
  (s : W24.SetupVector) (coins : W24.Raw.Coins Seed) (packet : Packet r.protocol.registry)
  (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
    some (some packet))

include returned

theorem reporter_observe :
    ∃ w : Table, packet.2 = Compact.reports (r.statement packet.1).registered w := by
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
    (Round.targets (packet.2 c)).length ≤ 1 := by
  obtain ⟨w, observed⟩ := r.reporter_observe program prices s coins packet returned
  rw [observed]
  exact r.targets_le_one packet.1 w c

theorem reporter_targets_le_three :
    ∑ c, (Round.targets (packet.2 c)).length ≤ 3 :=
  three_lanes _ (r.reporter_targets_le_one program prices s coins packet returned)

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.claim_segments
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.targets_le_one
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.targets_le_three
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_observe
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_targets_le_one
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_targets_le_three
