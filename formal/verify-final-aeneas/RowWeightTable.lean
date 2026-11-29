import TerminalCountEquality

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.RowWeight

abbrev Words := alloc.vec.Vec akita.requests.Word

def Table (table : Words) (xs : List K) (scale : K) : Prop :=
  ∀ i w, table.val[i]? = some w → decode w = scale * Lib.eqAt xs i

theorem fill {p : Slice ClaimRows.Coord} {n : Usize} {a b : Words} {scale : akita.requests.Word}
    (read : weights.counts.equalities p p.len n scale a = .ok b) (empty : a.val = []) :
    Table b (p.val.map decodeNative) (decode scale) := by
  have eq := TerminalCounts.scaledEqualities read empty
  have len := congrArg List.length eq
  simp only [List.length_map, List.length_take, List.length_range] at len
  intro i w atI
  have inside := (List.getElem?_eq_some_iff.mp atI).1
  have room : i < n.val := by omega
  have cube : i < 2 ^ p.val.length := by omega
  have hv := congrArg (fun x : List K => x[i]?) eq
  simp only [List.getElem?_map, atI, Option.map_some, List.getElem?_take_of_lt room,
    List.getElem?_eq_getElem (by simpa using cube : i < (List.range (2 ^ p.val.length)).length),
    List.getElem_range, Option.some.injEq] at hv
  exact hv

theorem coordinateCanonical {w : akita.requests.Word} {x : ClaimRows.Coord}
    (h : key.Word.coordinate w = .ok x) : x.value.val[1]!.val < fieldModulus := by
  unfold key.Word.coordinate at h
  obtain ⟨a, _, h⟩ := returned h
  obtain ⟨b, hb, h⟩ := returned h
  simp only [p3_field.extension.binomial_extension.BinomialExtensionField.new, massert,
    show 2#usize > 1#usize by decide, ite_true, bind_ok] at h
  cases Result.ok.injEq.mp h
  change (Array.make 2#usize [a,b]).val[1]!.val < fieldModulus
  rw [Array.make_val]
  change b.val < fieldModulus
  rw [fq_new_value hb]
  exact Nat.mod_lt _ (by decide)

end Nightstream.RowWeight
