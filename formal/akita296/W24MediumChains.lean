import W24MediumTargets
import W24PoseidonPair
import W24CreateChainCount

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 480000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

open Exec.Memory
open Exec.IVC.HeterogeneousCreate (Run)
open Starstream (Program Budget Packet reporter Blocks ChainBreak)
open Fin.CommRing
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

def chains (r : Pieces.V2.Registered) (z : Pieces.V2.Report r) : Fin 3 → List Blocks :=
  ![z.coordinator.chain.map blocks, z.utxo.chain.map blocks, z.interleaving.chain.map blocks]

private theorem run_hit {cols steps : ℕ} (x : Run cols) (seed : List UInt8)
    (m : x.Checked steps) (z : Pieces.RunReport x)
    (hit : Pieces.ChainHit (x.memoryData seed m) z) : ChainBreak (z.chain.map blocks) := by
  obtain ⟨canonical, pair⟩ := hit
  obtain ⟨a, ha, b, hb, collision⟩ :=
    collision_transcript (ctx := context x.plan) rfl x.planValid x.fieldValid.toFitsField
      canonical canonical pair
  exact ⟨blocks a, List.mem_map.mpr ⟨a, ha, rfl⟩, blocks b, List.mem_map.mpr ⟨b, hb, rfl⟩, collision⟩

theorem chain_hit (r : Pieces.V2.Registered) (z : Pieces.V2.Report r)
    (h : Pieces.ChainWin r.C r.m z) : ∃ c, ChainBreak (chains r z c) := by
  rcases h with coord | utxo | interleaving
  · exact ⟨0, run_hit r.C.coord r.C.seed r.m.coord z.coordinator coord⟩
  · exact ⟨1, run_hit r.C.utxo r.C.seed r.m.utxo z.utxo utxo⟩
  · exact ⟨2, run_hit r.C.interleaving r.C.seed r.m.interleaving z.interleaving interleaving⟩

variable {l : Ledger} (r : Registration l) (measured : r.Measured)
  {Seed : Type} (program : Program (Entry l) Seed) (prices : Budget)
  (s : W24.SetupVector) (coins : W24.Raw.Coins Seed) (packet : Packet r.protocol.registry)
  (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
    some (some packet))

private theorem segment_count {E Digest σ : Type} [CommRing E]
    (ctx : Protocols.Memory.Context E Digest) (run : List (Protocols.Memory.Invocation σ Digest))
    (n : ℕ) (single : n = 1) :
    (Protocols.Memory.runInputs ctx run n).length ≤ 4 * (ctx.plan.n + 1) := by
  subst n
  exact Wire.Registration.one_segment_inputs ctx run

include returned

private theorem chain_count (c : Fin 3) :
    (chains (r.statement packet.1) packet.2 c).length ≤ 4 * ((r.plan c).n + 1) := by
  obtain ⟨w, observed⟩ := r.reporter_observe program prices s coins packet returned
  rw [observed]
  have segments := r.claim_segments packet.1 c
  generalize (r.statement packet.1).evidence w = ev
  let z := Pieces.reports r.C (r.assemble packet.1) ev
  fin_cases c
  · change (z.coordinator.chain.map blocks).length ≤ _
    simp only [z, Pieces.reports, List.length_map]
    cases ev 0 <;> cases ev 1 <;> first | exact Nat.zero_le _ | exact segment_count _ _ _ segments
  · change (z.utxo.chain.map blocks).length ≤ _
    simp only [z, Pieces.reports, List.length_map]
    cases ev 2 <;> cases ev 3 <;> first | exact Nat.zero_le _ | exact segment_count _ _ _ segments
  · change (z.interleaving.chain.map blocks).length ≤ _
    simp only [z, Pieces.reports, List.length_map]
    cases ev 4 <;> first | exact Nat.zero_le _ | exact segment_count _ _ _ segments

include measured in
theorem reporter_chain_pairs :
    (∑ c : Fin 3, (chains (r.statement packet.1) packet.2 c ×ˢ
      chains (r.statement packet.1) packet.2 c).length) ≤ 1584 := by
  refine le_trans (b := ∑ c : Fin 3, (4 * ((r.plan c).n + 1)) ^ 2) ?_ ?_
  · refine Finset.sum_le_sum fun c _ => ?_
    have count := chain_count r program prices s coins packet returned c
    rw [List.length_product, pow_two]
    exact Nat.mul_le_mul count count
  · rw [Fin.sum_univ_three, measured 0, measured 1, measured 2]
    decide

theorem reporter_states :
    packet.2.coordinator.states.length + packet.2.utxo.states.length +
      packet.2.interleaving.states.length ≤ 8 := by
  obtain ⟨w, observed⟩ := r.reporter_observe program prices s coins packet returned
  rw [observed]
  generalize (r.statement packet.1).evidence w = ev
  refine Nat.add_le_add (Nat.add_le_add (b := 3) (d := 3) ?_ ?_) (d := 2) ?_
  all_goals simp only [Pieces.reports]
  · cases ev 0 <;> cases ev 1 <;> first | exact Nat.le_refl _ | exact Nat.zero_le _
  · cases ev 2 <;> cases ev 3 <;> first | exact Nat.le_refl _ | exact Nat.zero_le _
  · cases ev 4 <;> first | exact Nat.le_refl _ | exact Nat.zero_le _

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.chain_hit
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.reporter_chain_pairs
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.reporter_states
