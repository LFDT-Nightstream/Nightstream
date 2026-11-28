import MatrixRowIdentity

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec

noncomputable section
namespace Nightstream.MatrixDispatch

private theorem ofSingletons (xs : List Payload) :
    (xs.map (fun t => ({t} : Multiset Payload))).sum = (xs : Multiset Payload) := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [ih]

theorem termsPerm {st : Slice Statement} {u : weights.Uses} {gs : alloc.vec.Vec Group}
    (run : weights.matrix.groups st u = .ok gs) :
    ((gs.val.flatMap (fun g => g.terms.val.map readTerm))).Perm (List.zipWith payload st.val u.claims.val) := by
  have h := coverage (fun t => ({t} : Multiset Payload)) st u
  rw [← groups run] at h
  have left (xs : List Group) :
      (((xs.map batch).map (fun b => (b.2.map (fun t => ({t} : Multiset Payload))).sum)).sum) =
      (xs.flatMap (fun g => g.terms.val.map readTerm) : Multiset Payload) := by
    induction xs with
    | nil => rfl
    | cons g xs ih =>
      simp only [List.map_cons, List.sum_cons, List.flatMap_cons]
      rw [ih, ofSingletons]
      rfl
  rw [left] at h
  apply Multiset.coe_eq_coe.mp
  refine h.trans ?_
  rw [← ofSingletons]
  apply congrArg List.sum
  apply List.ext_getElem
  · simp
  · intro i hi _
    simp only [List.length_map, List.length_range, Nat.lt_min] at hi
    simp [pairAt, List.getElem?_eq_getElem hi.1, List.getElem?_eq_getElem hi.2]

theorem atMostTwo {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out) :
    slots.val.length ≤ 2 := by
  by_contra! gt
  obtain ⟨size, indices⟩ := TerminalMatrix.fromStatements checked built
  let i : Fin (slots.val.length + 1) := ⟨2, by omega⟩
  obtain ⟨j, index, read⟩ := indices i
  have jval : j.val = 2 := by simpa [TerminalMatrix.which, i, gt] using index
  obtain ⟨_, r, lookup, _⟩ := selectedAddress read
  have outside : self.relations.val[j.val]? = none := List.getElem?_eq_none (by simp [jval])
  unfold Array.index_usize at lookup
  simp [outside] at lookup

theorem groupLength {st : Slice Statement} {u : weights.Uses} {gs : alloc.vec.Vec Group}
    (run : weights.matrix.groups st u = .ok gs) {g : Group} (member : g ∈ gs.val) :
    g.terms.val.length ≤ st.val.length := by
  have bound (xs : List Group) (hm : g ∈ xs) :
      g.terms.val.length ≤ (xs.flatMap (fun a => a.terms.val.map readTerm)).length := by
    induction xs with
    | nil => simp at hm
    | cons a xs ih =>
      simp only [List.mem_cons] at hm
      simp only [List.flatMap_cons, List.length_append, List.length_map]
      rcases hm with rfl | member
      · omega
      · exact le_trans (ih member) (Nat.le_add_left _ _)
  exact (bound _ member).trans (by rw [(termsPerm run).length_eq, List.length_zipWith]; exact Nat.min_le_left _ _)

theorem publicGroupLength {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out)
    {u : weights.Uses} {gs : alloc.vec.Vec Group} (run : weights.matrix.groups out.deref u = .ok gs)
    {g : Group} (member : g ∈ gs.val) : g.terms.val.length ≤ 3 := by
  obtain ⟨size, _⟩ := TerminalMatrix.fromStatements checked built
  have two := atMostTwo checked built
  have bound := groupLength run member
  simp only [alloc.vec.Vec.deref, Slice.from_val] at bound
  omega

theorem termPoints {st : Slice Statement} {u : weights.Uses} {gs : alloc.vec.Vec Group}
    (run : weights.matrix.groups st u = .ok gs)
    (short : ∀ s ∈ st.val, s.claim.r.val.length < UScalarTy.Usize.numBits)
    {g : Group} (member : g ∈ gs.val) {t : weights.matrix.Term} (term : t ∈ g.terms.val) :
    t.point.val.length < UScalarTy.Usize.numBits := by
  have item : readTerm t ∈ (gs.val.flatMap (fun a => a.terms.val.map readTerm)) :=
    List.mem_flatMap.mpr ⟨g, member, List.mem_map_of_mem term⟩
  have src := (termsPerm run).mem_iff.mp item
  obtain ⟨i, hi, eq⟩ := List.mem_iff_getElem.mp src
  have inside : i < st.val.length ∧ i < u.claims.val.length := by simpa using hi
  rw [List.getElem_zipWith] at eq
  have len := congrArg (fun b : Payload => b.2.length) eq
  simp only [payload, readTerm, List.length_map] at len
  exact len ▸ short st.val[i] (List.getElem_mem _)

end Nightstream.MatrixDispatch
