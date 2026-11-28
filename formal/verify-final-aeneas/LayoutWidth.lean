import SourceResult
import MatrixWidth

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace

namespace Nightstream.LayoutWidth

private theorem validFrom {T : Type} (check : CheckClaim T) (xs : Slice T) (i : Usize)
    (h : valid_shapes_loop check xs i = .ok true) :
    ∀ x ∈ xs.val.drop i.val, check.has_valid_shape x = .ok true := by
  unfold valid_shapes_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold valid_shapes_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    change i.val < xs.val.length at hi
    obtain ⟨x, read, body⟩ := returned body
    obtain ⟨accepted, tested, body⟩ := returned body
    cases accepted with
    | false =>
      cases Result.ok.injEq.mp body
      simp at go
    | true =>
      simp only [ite_true, lift, bind_ok] at body
      cases Result.ok.injEq.mp body
      have tail := validFrom check xs _ go
      rw [sliceNextIndex _ _ hi] at tail
      have atIndex := Slice.index_usize_spec xs i hi
      rw [read, WP.spec_ok] at atIndex
      rw [List.drop_eq_getElem_cons hi, ← atIndex]
      intro y mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact tested
      · exact tail _ mem
  next hi =>
    change ¬ i.val < xs.val.length at hi
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt hi)]
termination_by xs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ hi]; omega

private theorem acceptedShape {s : Statement} {c} (claim : Statement.impl.claim s = .ok c)
    (tested : Statement.Insts.Ns_compressCheckClaim.has_valid_shape s = .ok true) :
    c.X.rows = neo_math.ring.D ∧ c.X.cols.wrapping_mul neo_math.ring.D = c.m_in ∧ c.r.val.length < UScalarTy.Usize.numBits ∧
      ∃ shape, Statement.shape s = .ok shape ∧ c.m_in.val ≤ shape.columns.val ∧
        (c.r.val.length = 28 → shape.rows.val ≤ 2^28) := by
  unfold Statement.Insts.Ns_compressCheckClaim.has_valid_shape at tested
  rw [claim, bind_ok] at tested
  obtain ⟨shape, observed, tested⟩ := returned tested
  obtain ⟨_, _, tested⟩ := returned tested
  obtain ⟨_, _, tested⟩ := returned tested
  obtain ⟨_, _, tested⟩ := returned tested
  split at tested <;> try simp at tested
  obtain ⟨_, _, tested⟩ := returned tested
  split at tested <;> try simp at tested
  split at tested <;> try simp at tested
  obtain ⟨_, rows, tested⟩ := returned tested
  split at tested <;> try simp at tested
  rename_i rowCount
  obtain ⟨cols, read, tested⟩ := returned tested
  simp only [lift, bind_ok] at tested
  split at tested <;> try simp at tested
  rename_i prod
  split at tested <;> try simp at tested
  rename_i bits
  split at tested <;> try simp at tested
  rename_i capacity
  cases Result.ok.injEq.mp rows
  cases Result.ok.injEq.mp read
  obtain ⟨valid, _, tested⟩ := returned tested
  cases valid with
  | false => cases Result.ok.injEq.mp tested
  | true =>
    simp only [ite_true, Result.ok.injEq, decide_eq_true_eq] at tested
    change shape.rows.val ≤ (Usize.wrapping_shl 1#usize (UScalar.cast .U32 c.r.len)).val at tested
    refine ⟨rowCount, prod, bits, shape, observed, capacity, ?_⟩
    intro dimensions
    have n : c.r.len = 28#usize := UScalar.eq_of_val_eq dimensions
    rw [n] at tested
    have limit : (Usize.wrapping_shl 1#usize (UScalar.cast .U32 (28#usize))).val = 2^28 := by
      change (Usize.wrapping_shl _ _).bv.toNat = _
      rw [Usize.wrapping_shl_bv_eq]
      change ((1#usize).bv <<< ((UScalar.cast .U32 (28#usize)).val % UScalarTy.Usize.numBits)).toNat = _
      rw [BitVec.toNat_shiftLeft, Nat.shiftLeft_eq]
      simp only [UScalar.cast_val_eq, UScalarTy.U32_numBits_eq, UScalarTy.Usize_numBits_eq]
      rcases System.Platform.numBits_eq with p | p <;> simp [p]
    exact le_trans tested limit.le

private theorem acceptedShapes {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) :
    ∀ s ∈ st.val, Statement.Insts.Ns_compressCheckClaim.has_valid_shape s = .ok true := by
  unfold ns_compress.layout at h
  obtain ⟨accepted, result, h⟩ := returned h
  cases accepted with
  | false => simp at h
  | true => simpa using validFrom _ st 0#usize result

theorem pointBits {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) {s : Statement} (member : s ∈ st.val) :
    s.claim.r.val.length < UScalarTy.Usize.numBits :=
  (acceptedShape (s := s) rfl (acceptedShapes h s member)).2.2.1

theorem publicFits {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) {s : Statement} (member : s ∈ st.val) :
    ∃ dims, Statement.shape s = .ok dims ∧ s.claim.m_in.val ≤ dims.columns.val :=
  let ⟨dims, found, enough, _⟩ := (acceptedShape (s := s) rfl (acceptedShapes h s member)).2.2.2
  ⟨dims, found, enough⟩

theorem rowCube {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) {s : Statement} (member : s ∈ st.val)
    (point : s.claim.r.val.length = 28) :
    ∃ dims, Statement.shape s = .ok dims ∧ dims.rows.val ≤ 2^28 :=
  let ⟨dims, found, _, extent⟩ := (acceptedShape (s := s) rfl (acceptedShapes h s member)).2.2.2
  ⟨dims, found, extent point⟩

theorem fiveColumns {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) {s : Statement} (member : s ∈ st.val)
    {c} (claim : Statement.impl.claim s = .ok c) (width : c.m_in.val = 320)
    (bound : c.X.cols.val ≤ 5) : c.X.cols.val = 5 := by
  obtain ⟨_, size, _⟩ := acceptedShape claim (acceptedShapes h s member)
  have eq := congrArg UScalar.val size
  rw [Usize.wrapping_mul_val_eq, width] at eq
  unfold neo_math.ring.D at eq
  change c.X.cols.val * 64 % UScalar.size .Usize = 320 at eq
  have fits : 320 < UScalar.size .Usize := (320#usize).hSize
  rw [Nat.mod_eq_of_lt (by omega)] at eq
  omega

theorem cellWidths {st : Slice Statement} {blocks : Usize} {shape : layout.Layout}
    (h : ns_compress.layout st blocks = .ok (.Ok shape)) :
    ∀ s ∈ st.val, ∀ c cells, Statement.impl.claim s = .ok c →
      neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok cells →
      cells.val.length = c.m_in.val := by
  intro s member c cells claim dense
  obtain ⟨rows, width, _⟩ := acceptedShape claim (acceptedShapes h s member)
  rw [MatrixWidth.denseLength _ _ dense, rows, ← width]
  simp only [Usize.wrapping_mul_val_eq, Nat.mul_comm]

end Nightstream.LayoutWidth
