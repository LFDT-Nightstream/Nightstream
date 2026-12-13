import W24CreateTargets

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration

open Fin.CommRing
open Protocols.Memory
open Starstream (Program Budget Packet reporter chains)

private theorem one_segment_inputs {E Digest σ : Type} [CommRing E]
    (ctx : Context E Digest) (run : List (Invocation σ Digest)) :
    (runInputs ctx run 1).length ≤ 4 * (ctx.plan.n + 1) := by
  simp [runInputs, show List.range 1 = [0] from rfl, SegmentView.chainInputs, chainInputs,
    memoryLanes, SegmentView.opsLanes, SegmentView.initialLanes, SegmentView.finalLanes,
    segmentView, segmentRun]
  omega

variable {l : Ledger} (r : Registration l) (measured : r.toPrograms.Measured)
  {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget)
  (s : W24.SetupVector) (coins : W24.Raw.Coins Seed) (packet : Packet r.protocol.registry)
  (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
    some (some packet))

include measured returned

theorem reporter_chain_count (c : Fin 3) :
    (chains (packet.2 c)).length ≤ if c = 2 then 36 else 8 := by
  obtain ⟨w, observed⟩ := r.reporter_observe program prices s coins packet returned
  rw [observed]
  change (chains (Compact.reports (r.statement packet.1).registered w c)).length ≤ _
  unfold Compact.reports
  cases (r.statement packet.1).registered.evidence w c with
  | inl witness =>
    rw [Application.report, chains, List.length_map]
    have segments : (Compact.memory (r.statement packet.1).registered c).claim.segments = 1 :=
      r.claim_segments packet.1 c
    rw [segments]
    refine (one_segment_inputs _ _).trans ?_
    change 4 * ((r.run c).plan.n + 1) ≤ _
    rw [measured c, measuredGeometry]
    split <;> decide
  | inr pair =>
    obtain ⟨a, b⟩ := pair
    exact Nat.zero_le _

theorem reporter_chain_pairs :
    (∑ c : Fin 3, (chains (packet.2 c) ×ˢ chains (packet.2 c)).length) ≤ 1424 := by
  refine le_trans (b := ∑ c : Fin 3, (if c = 2 then 36 else 8 : ℕ) ^ 2) ?_ ?_
  · refine Finset.sum_le_sum fun c _ => ?_
    have count := r.reporter_chain_count measured program prices s coins packet returned c
    rw [List.length_product, pow_two]
    exact Nat.mul_le_mul count count
  · rw [Fin.sum_univ_three]
    decide

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_chain_count
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Registration.reporter_chain_pairs
