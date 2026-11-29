import MatrixGroupBounds
import RowWeights
import LayoutWidth

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.MatrixDispatch

theorem publicRowWeight {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out)
    {blocks shape} (valid : ns_compress.layout out.deref blocks = .ok (.Ok shape))
    {u : weights.Uses} {gs : alloc.vec.Vec Group} (grouped : weights.matrix.groups out.deref u = .ok gs)
    {g : Batch} (member : g ∈ gs.val.map batch) {terms : Slice weights.matrix.Term}
    (items : terms.val.map readTerm = g.2) {tables : weights.RowWeights} {row : Usize} {x : ClaimRows.Coord}
    (cache : weights.RowWeights.from_terms terms = .ok tables) (read : weights.RowWeights.at tables row = .ok x) :
    decodeNative x = Verifier.rowWeight g.2 row.val := by
  obtain ⟨group, hm, rfl⟩ := List.mem_map.mp member
  change terms.val.map readTerm = group.terms.val.map readTerm at items
  have len : terms.val.length = group.terms.val.length := by simpa using congrArg List.length items
  have few := publicGroupLength checked built grouped hm
  have short (t : weights.matrix.Term) (ht : t ∈ terms.val) : t.point.val.length < UScalarTy.Usize.numBits := by
    have seen := List.mem_map_of_mem (f := readTerm) ht
    rw [items] at seen
    obtain ⟨s, hs, eq⟩ := List.mem_map.mp seen
    have size := congrArg (fun p : Payload => p.2.length) eq
    simp only [readTerm, List.length_map] at size
    exact size ▸ termPoints grouped (fun _ h => LayoutWidth.pointBits valid h) hm hs
  rw [RowWeight.atFromTerms cache read (by omega) short, Verifier.rowWeight_eq]
  change _ = ((group.terms.val.map readTerm).map _).sum
  rw [← items, List.map_map]
  rfl

end Nightstream.MatrixDispatch
