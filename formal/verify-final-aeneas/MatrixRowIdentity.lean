import TerminalMatrix
import MatrixDispatch

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.MatrixDispatch

theorem selectedAddress {self : BoundedDepth} {j : Usize} {s : StatementRows}
    (read : BoundedDepth.statement_rows self j = .ok s) :
    j = s.index ∧ ∃ r, self.relations.index_usize j = .ok r ∧ Relation.physical_rows r = .ok s.physical := by
  unfold BoundedDepth.statement_rows at read
  obtain ⟨r, hr, read⟩ := returned read
  obtain ⟨p, hp, read⟩ := returned read
  obtain ⟨fr, _, read⟩ := returned read
  cases Result.ok.injEq.mp read
  exact ⟨rfl, r, hr, hp⟩

def Selected (self : BoundedDepth) (st : Slice Statement) : Prop :=
  ∀ s ∈ st.val, BoundedDepth.statement_rows self s.rows.index = .ok s.rows

theorem selected_of_public {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out) :
    Selected self out.deref := by
  obtain ⟨size, indices⟩ := TerminalMatrix.fromStatements checked built
  intro s hs
  simp only [alloc.vec.Vec.deref, Slice.from_val] at hs
  obtain ⟨i, rfl⟩ := List.mem_iff_get.mp hs
  obtain ⟨j, _, read⟩ := indices (i.cast size)
  simp only [Fin.cast_cast, Fin.cast_refl] at read
  exact (selectedAddress read).1 ▸ read

theorem circuitRows {self : BoundedDepth} {iteration steps slots fresh out}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (built : BoundedDepth.compression_statements self steps.pc slots.deref fresh = .ok out) :
    ∃ size : out.val.length = slots.val.length + 1, ∀ i : Fin (slots.val.length + 1),
      let s := out.val.get (i.cast size.symm)
      s.rows.index.val = TerminalMatrix.which steps.pc i ∧ ∃ r,
        self.relations.index_usize s.rows.index = .ok r ∧ Relation.physical_rows r = .ok s.rows.physical := by
  obtain ⟨size, indices⟩ := TerminalMatrix.fromStatements checked built
  refine ⟨size, fun i => ?_⟩
  obtain ⟨j, ij, read⟩ := indices i
  obtain ⟨rfl, physical⟩ := selectedAddress read
  exact ⟨ij, physical⟩

theorem pairMember {st : Slice Statement} {u : weights.Uses} {i : ℕ} {s c}
    (atRow : pairAt st u i = some (s,c)) : s ∈ st.val := by
  unfold pairAt at atRow
  cases hs : st.val[i]? <;> simp [hs] at atRow
  rename_i t
  cases hc : u.claims.val[i]? <;> simp [hc] at atRow
  obtain ⟨rfl, rfl⟩ := atRow
  exact List.mem_of_getElem? hs

def physicalWeight {M : Type} [Zero M] (st : Slice Statement) (u : weights.Uses)
    (f : StatementRows → List K → Payload → M) (i : ℕ) (t : Payload) : M :=
  (pairAt st u i).elim 0 (fun (s,c) => f s.rows (c.point.val.map decodeNative) t)

theorem groupedPhysicalRows {self : BoundedDepth} {st : Slice Statement} {u : weights.Uses}
    {gs : alloc.vec.Vec Group} (selected : Selected self st) (run : weights.matrix.groups st u = .ok gs)
    {M : Type} [AddCommMonoid M] (f : StatementRows → List K → Payload → M) :
    tally (physicalWeight st u f) (gs.val.map batch) =
      ((List.range (min st.val.length u.claims.val.length)).map fun i =>
        (pairAt st u i).elim 0 (fun (s,c) => f s.rows (c.point.val.map decodeNative) (payload s c))).sum := by
  rw [groups run]
  have compatible (row : ℕ) (s : Statement) (c : weights.Use) (g : Batch)
      (current : pairAt st u row = some (s,c)) (yes : sameSource st u s c g) :
      physicalWeight st u f g.1 (payload s c) = physicalWeight st u f row (payload s c) := by
    unfold sameSource at yes
    cases hx : pairAt st u g.1 with
    | none => simp [hx] at yes
    | some p =>
      obtain ⟨l,a⟩ := p
      simp only [hx, decide_eq_true_eq] at yes
      obtain ⟨address, point⟩ := sameRowsAndPoint yes
      unfold weights.matrix.same_rows at address
      split at address
      next h =>
        have left := selected l (pairMember hx)
        have right := selected s (pairMember current)
        rw [h, right] at left
        have eq := (Result.ok.injEq.mp left).symm
        simp [physicalWeight, hx, current, eq, point]
      next => simp at address
  rw [keyedCoverage _ _ _ compatible]
  apply congrArg List.sum
  apply List.map_congr_left
  intro i _
  cases hx : pairAt st u i with
  | none => rfl
  | some pair => rcases pair with ⟨s,c⟩; simp [physicalWeight, hx]

def itemWeight (f : StatementRows → List K → Payload → K) (s : Statement) (c : weights.Use) : K :=
  f s.rows (c.point.val.map decodeNative) (payload s c)

private theorem allItems (f : StatementRows → List K → Payload → K) (st : Slice Statement) (u : weights.Uses) :
    ((List.range (min st.val.length u.claims.val.length)).map fun i =>
      (pairAt st u i).elim 0 (fun (s,c) => f s.rows (c.point.val.map decodeNative) (payload s c))) =
    List.zipWith (itemWeight f) st.val u.claims.val := by
  apply List.ext_getElem
  · simp
  · intro i hi _
    simp only [List.length_map, List.length_range, Nat.lt_min] at hi
    simp [pairAt, List.getElem?_eq_getElem hi.1, List.getElem?_eq_getElem hi.2, itemWeight]

def PhysicalPass (st : Slice Statement) (u : weights.Uses) (ch : weights.Challenges) (out : ClaimRows.Coord) : Prop :=
  st.val.length = u.claims.val.length ∧
  ∃ (gs : alloc.vec.Vec Group) (vs : List K), weights.matrix.groups st u = .ok gs ∧
    List.Forall₂ (computed st u ch) (gs.val.map batch) vs ∧ decodeNative out = vs.sum ∧
    ∀ f : StatementRows → List K → Payload → K, tally (physicalWeight st u f) (gs.val.map batch) =
      (List.zipWith (itemWeight f) st.val u.claims.val).sum

theorem physicalPass {self : BoundedDepth} {st : Slice Statement} {u ch out shape rho blocks}
    (selected : Selected self st) (layoutOk : ns_compress.layout st blocks = .ok (.Ok shape))
    (usesOk : weights.Uses.new shape ch rho = .ok u) (run : weights.matrix_part st ch u = .ok (.Ok out)) :
    PhysicalPass st u ch out := by
  have count := congrArg List.length (TerminalKey.uses_claims usesOk)
  simp only [List.length_map, List.length_ofFn] at count
  have ⟨vs, outputs, total⟩ := fromSource run
  unfold weights.matrix_part at run
  obtain ⟨gs, built, _⟩ := returned run
  refine ⟨(TerminalLayout.ordered layoutOk).length_eq.trans count.symm, gs, vs, built,
    groups built ▸ outputs, total, fun f => ?_⟩
  rw [groupedPhysicalRows selected built f, allItems]

end Nightstream.MatrixDispatch
