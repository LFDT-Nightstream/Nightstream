import W24MediumPairs
import W24MediumChains
import W24PoseidonSearch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 550000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

open Starstream (Packet Program Budget reporter HasHit)
open Compact.Collision (Pair raw raw_wins firstWinner scan scan_within)
open W24 (Steps)
open Fin.CommRing
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

section

variable (r : Pieces.V2.Registered) (z : Pieces.V2.Report r)

def chainPairs : List Pair :=
  (List.finRange 3).flatMap fun c =>
    ((chains r z c) ×ˢ (chains r z c)).map (Pair.nebula ∘ raw)

def candidates : List Pair :=
  lanePairs r z ++ (statePairs r z ++ chainPairs r z)

theorem chainPairs_length :
    (chainPairs r z).length = ∑ c : Fin 3, (chains r z c ×ˢ chains r z c).length := by
  simp only [chainPairs, List.length_flatMap, List.length_map, List.finRange, List.map_ofFn,
    Function.comp_def, List.sum_ofFn]

theorem chainPairs_hit (h : Pieces.ChainWin r.C r.m z) : ∃ p ∈ chainPairs r z, p.Wins := by
  obtain ⟨c, x, hx, y, hy, win⟩ := chain_hit r z h
  refine ⟨.nebula (raw (x, y)), List.mem_flatMap.mpr ⟨c, List.mem_finRange c, ?_⟩, raw_wins win⟩
  exact List.mem_map.mpr ⟨(x, y), List.mem_product.mpr ⟨hx, hy⟩, rfl⟩

end

variable {l : Ledger} (r : Registration l)

def solve (p : Packet r.protocol.registry) : Option Pair :=
  firstWinner (candidates (r.statement p.1) p.2)

theorem solve_or_eta (p : Packet r.protocol.registry) (hit : HasHit r.protocol.registry p) :
    (∃ q, solve r p = some q ∧ q.Wins) ∨ Pieces.V2.eta r.protocol.registry p := by
  have bounded : LaneBounded (r.statement p.1) p.2 := by
    obtain ⟨w, cleared, observed, _⟩ := hit
    rw [observed]
    exact laneBounded_of_cleared _ w cleared
  unfold solve firstWinner
  unfold candidates
  rw [Compact.Collision.found, Compact.Collision.append_iff, Compact.Collision.append_iff]
  rcases Pieces.V2.primitive_cases r.protocol.registry p hit with lane | state | chain | eta
  · exact Or.inl (Or.inl (lane_hit _ _ bounded lane))
  · exact Or.inl (Or.inr (Or.inl (state_hit _ _ state)))
  · exact Or.inl (Or.inr (Or.inr (chainPairs_hit _ _ chain)))
  · exact Or.inr eta

/-- The construction fee covers collecting and encoding the compact lane and
Nebula state pairs and all ordered pairs of chain inputs from each run. -/
structure PairFees where
  construct : ℕ
  test : ℕ
  output : ℕ

def PairFees.time (f : PairFees) : ℕ :=
  f.construct + 1 + (1597 * (f.test + 1) + (f.output + 1))

def search (f : PairFees) (p : Packet r.protocol.registry) : Steps (Option Pair) :=
  (Steps.paid f.construct (fun _ => candidates (r.statement p.1) p.2)).bind fun xs =>
  (scan f.test (fun q => decide q.Wins) xs).bind fun out =>
  Steps.paid f.output (fun _ => out)

variable (f : PairFees) (measured : r.Measured) {Seed : Type}
  (program : Program (Entry l) Seed) (prices : Budget) (s : W24.SetupVector)
  (coins : W24.Raw.Coins Seed) (p : Packet r.protocol.registry)
  (returned : (reporter r.protocol.registry program prices s coins).runFor prices.time =
    some (some p))

include measured returned

theorem candidates_length : (candidates (r.statement p.1) p.2).length ≤ 1597 := by
  unfold candidates
  rw [List.length_append, List.length_append, chainPairs_length (r.statement p.1) p.2]
  exact Nat.add_le_add (lanePairs_length (r.statement p.1) p.2) (Nat.add_le_add
    ((statePairs_length (r.statement p.1) p.2).trans (reporter_states r program prices s coins p returned))
    (reporter_chain_pairs r measured program prices s coins p returned))

theorem search_within : (search r f p).Within (solve r p) f.time := by
  unfold search PairFees.time
  refine (Steps.paid_within _ _).bind ?_
  have cap := candidates_length r measured program prices s coins p returned
  exact ((scan_within f.test (fun q : Pair => decide q.Wins) _).mono
    (Nat.mul_le_mul_right _ cap)).bind (Steps.paid_within _ _)

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.solve_or_eta
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.candidates_length
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Primitive.search_within
