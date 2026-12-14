import W24CompactExecutionHash
import W24Chain
import W24Round

set_option autoImplicit false
set_option maxRecDepth 16000
set_option maxHeartbeats 500000

namespace ProtogaLattice.Akita.Fresh24.Compact

open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.CompactLane.Direct.ThreeRun (Registered)
open Fin.CommRing

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn
attribute [local irreducible] Circuit.CompactLane.slotFC

noncomputable section

variable (r : Registered) (w : NightstreamFPrime.Spec.Compression.Akita.Table) (c : Fin 3)

open ProtogaLattice.Exec.Memory
open ProtogaLattice.Protocols.Memory (RoundBad)
open Starstream (chains chainPair chainPair_sound chainPair_iff)

def ChainWin (pkt : Reports r) : Prop :=
  ∃ i, (chainPair (chains (pkt i))).isSome

theorem chainHit (pkt : Reports r) (hit : Application.ChainHit (memory r c) (pkt c)) :
    ChainWin r pkt := by
  refine ⟨c, (chainPair_iff _).mpr ?_⟩
  generalize pkt c = a at *
  cases a with
  | lane => exact False.elim hit
  | memory first last xs targets =>
    obtain ⟨canonical, pair⟩ := hit
    have fits := (r.claims.run c).fieldValid.toFitsField
    obtain ⟨a, ha, b, hb, collision⟩ :=
      collision_transcript (ctx := (memory r c).ctx) rfl (memory r c).planValid fits canonical canonical pair
    exact ⟨blocks a, List.mem_map.mpr ⟨a, ha, rfl⟩, blocks b, List.mem_map.mpr ⟨b, hb, rfl⟩, collision⟩

theorem chainCollision (pkt : Reports r) (win : ChainWin r pkt) :
    ∃ i p, chainPair (chains (pkt i)) = some p ∧ TranscriptCollision p.1 p.2 := by
  obtain ⟨i, found⟩ := win
  obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp found
  exact ⟨i, p, hp, chainPair_sound _ hp⟩

def etaPairs (pkt : Reports r) : List (Round.View × Round.Draw) :=
  (Round.targets (pkt c)).map fun v => (v, v.eta (memory r c).ctx)

def RoundWin (pkt : Reports r) : Prop :=
  ∃ i, Application.RoundHit (memory r i) (pkt i)

theorem etaHit (pkt : Reports r) (win : RoundWin r pkt) :
    ∃ i, ∃ v : Round.View, (v, v.eta (memory r i).ctx) ∈ etaPairs r i pkt ∧
      Round.Eligible (memory r i).ctx v ∧ RoundBad (memory r i).ctx v (v.eta (memory r i).ctx) := by
  obtain ⟨i, bad⟩ := win
  refine ⟨i, ?_⟩
  unfold etaPairs
  generalize pkt i = a at *
  cases a with
  | lane => exact False.elim bad
  | memory first last chain vs =>
    obtain ⟨v, inside, closes, unequal⟩ := bad
    exact ⟨v, List.mem_map.mpr ⟨v, inside, rfl⟩,
      ⟨unequal, closes.length, closes.rows, closes.opsRoot, closes.initialRoot, closes.finalRoot⟩,
      closes, unequal⟩

def Hit (pkt : Reports r) : Prop :=
  LaneWin r pkt ∨ StateWin r pkt ∨ ChainWin r pkt ∨ RoundWin r pkt

theorem executes_or_hit (cleared : ClearedRows r w) :
    Executes r w ∨ Hit r (reports r w) := by
  by_cases bad : Hit r (reports r w)
  · exact .inr bad
  refine .inl fun i => (lane_or_hit r w i cleared).resolve_right ?_
  rintro (lane | state | chain | eta)
  · exact bad (.inl (laneHit r i _ (counterBound r w i cleared) lane))
  · exact bad (.inr (.inl (stateHit r i _ state)))
  · exact bad (.inr (.inr (.inl (chainHit r i _ chain))))
  · exact bad (.inr (.inr (.inr ⟨i, eta⟩)))

#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.chainHit
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.chainCollision
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.etaHit
#audit_axioms ProtogaLattice.Akita.Fresh24.Compact.executes_or_hit
end
end ProtogaLattice.Akita.Fresh24.Compact
