import W24LinkedGame
import W24LinkedLawCells

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Link (Coord)
open W24Link.PrefixLaw (K)

attribute [local instance] Circuit.fact_nonSquare_v1
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

noncomputable section

variable {raw : ByteArray} {ws : Fin 5 → ℕ}
  (a : Argument raw ws) (r : Registered) (d : Draws)

theorem prefixSamples {Wire : Type} (p : W24Link.Path K Wire) (ok : a.Checked r d)
    (seen : ∀ k : Fin 75, ∃ reply, p.reply k.val = some reply ∧ read k reply = expected d k) :
    Samples (Coord → CodeSlot K) (a.game r d) (a.transcript r d).path
      ((Early.prefixMoves p).map Prod.fst) :=
  samples_of_reads d (drawList_transcript a r d) (a.plays r d ok) p seen

theorem presented_of_reads {D : Type} (p : W24Link.Path K (Factored.Message D))
    (ok : a.Checked r d)
    (seen : ∀ k : Fin 75, ∃ reply, p.reply k.val = some reply ∧ read k reply = expected d k)
    (cells : ∀ j ≤ 75, (p.wire j).cells = cellsOf (a.transcript r d).path j) :
    a.Presented r d p := by
  obtain ⟨packs, count⟩ := (layout (CodeSlot K) (a.transcript r d)).packs_count
  refine pathOf_of_samples (prefixSamples a r d p ok seen) packs (cells 0 (by decide)) ?_
  intro j lt move found
  rw [count] at lt
  rw [Early.prefixMoves, List.getElem?_map, List.getElem?_take_of_lt lt] at found
  obtain ⟨x, h, rfl⟩ := Option.map_eq_some_iff.mp found
  have after : p.wire (j + 1) = x.2 := by rw [Prefix.wire, h]; rfl
  exact after ▸ cells (j + 1) lt

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.prefixSamples
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law.presented_of_reads

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Law
