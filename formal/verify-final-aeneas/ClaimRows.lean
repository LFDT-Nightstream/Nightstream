import NightstreamFPrime.Export.BoundedDepth.CompressionSponge
import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace

namespace Nightstream.ClaimRows

private theorem indexed {α : Type} (xs : Slice α) (i : Usize) (hi : i.val < xs.val.length)
    {v : α} (hv : xs.index_usize i = .ok v) : v = xs.val[i.val] := by
  have eq := Slice.index_usize_spec xs i hi
  rw [hv] at eq
  simpa only [WP.spec_ok] using eq


abbrev Words := alloc.vec.Vec U64
abbrev Rows := alloc.vec.Vec Words
abbrev Coord := p3_field.extension.binomial_extension.BinomialExtensionField U64 U64 2#usize

private theorem orderLoop {T : Type} (code : EncodeClaim T) (xs : Slice T) (p : Rows)
    (i : Usize) (out : Rows) (h : ordered_messages_loop code xs p i = .ok out) :
    ∃ tail, out.val = p.val ++ tail ∧
      List.Forall₂ (fun x row => code.words x = .ok row) (xs.val.drop i.val) tail := by
  unfold ordered_messages_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold ordered_messages_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    change i.val < xs.val.length at hi
    obtain ⟨x, read, body⟩ := returned body
    obtain ⟨word, encoded, body⟩ := returned body
    obtain ⟨p', hp, body⟩ := returned body
    simp only [lift, bind_ok, Result.ok.injEq] at body
    subst_vars
    obtain ⟨tail, eq, rel⟩ := orderLoop code xs p' _ out go
    rw [sliceNextIndex _ _ hi] at rel
    refine ⟨word :: tail, ?_, ?_⟩
    · simp only [eq, pushValue hp, List.append_assoc, List.singleton_append]
    · rw [List.drop_eq_getElem_cons hi, ← indexed _ _ hi read]
      exact .cons encoded rel
  next hi =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬i.val < xs.val.length at hi
    exact ⟨[], by simp, by simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt hi)]⟩
termination_by xs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ hi]; omega

theorem ordered (xs : Slice Statement) (out : Rows) (h : claim_messages xs = .ok out) :
    List.Forall₂ (fun x row => claim_words x = .ok row) xs.val out.val := by
  unfold claim_messages ordered_messages at h
  obtain ⟨tail, eq, rel⟩ := orderLoop _ _ _ _ _ h
  change out.val = [] ++ tail at eq
  simpa [eq, Statement.Insts.Ns_compressEncodeClaim.words] using rel

theorem extended (v : Words) (s : Slice U64) (out : Words)
    (h : alloc.vec.Vec.extend_from_slice neo_math.field.Fq.Insts.CoreCloneClone v s = .ok out) :
    out.val = v.val ++ s.val := by
  unfold alloc.vec.Vec.extend_from_slice at h
  split at h
  · obtain ⟨s', hs, hf⟩ := returned h
    have hc := List.clone_spec (l := s.val) (clone := neo_math.field.Fq.Insts.CoreCloneClone.clone) (by intros; rfl)
    rw [hs, WP.spec_ok] at hc
    cases Result.ok.injEq.mp hf
    simp [hc.1]
  · exact (fail_not_ok h).elim

private theorem coordLoop (xs : Slice Coord) (p : Words) (i : Usize) (out : Words)
    (h : append_coordinates_loop p xs i = .ok out) :
    out.val = p.val ++ (xs.val.drop i.val).flatMap (fun x => x.value.val) := by
  unfold append_coordinates_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold append_coordinates_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    change i.val < xs.val.length at hi
    obtain ⟨x, read, body⟩ := returned body
    obtain ⟨a, ha, body⟩ := returned body
    simp only [lift, bind_ok] at body
    obtain ⟨p', hp, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have size := x.value.property
    have value : a.val = x.value.val := by
      simp [neo_math.field.coefficients, Std.Array.index_usize, size] at ha
      subst a
      apply List.ext_getElem (by simp)
      intro n valid _
      have two : n < 2 := by simpa using valid
      interval_cases n <;> rfl
    rw [coordLoop xs p' _ out go, extended _ _ _ hp, sliceNextIndex _ _ hi, List.drop_eq_getElem_cons hi,
      ← indexed _ _ hi read]
    simp [Array.to_slice, Slice.from_val, value]
  next hi =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬i.val < xs.val.length at hi
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt hi)]
termination_by xs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ hi]; omega

private theorem coord (xs : Slice Coord) (p out : Words)
    (h : append_coordinates p xs = .ok out) :
    out.val = p.val ++ xs.val.flatMap (fun x => x.value.val) := by
  simpa using coordLoop xs p 0#usize out h


abbrev Family := alloc.vec.Vec Coord
abbrev CE := neo_ccs.relations.CeClaim neo_ajtai.types.Commitment U64 Coord

def familyWords (family : Family) := (family.val.take 64).flatMap (fun x => x.value.val)

private theorem sliced (family : Family) (s : Slice Coord)
    (h : alloc.vec.Vec.index (core.slice.index.SliceIndexRangeToUsizeSlice Coord) family
      ⟨neo_math.ring.D⟩ = .ok s) : s.val = family.val.take 64 ∧ 64 ≤ family.val.length := by
  change core.slice.index.SliceIndexRangeToUsizeSlice.index ⟨neo_math.ring.D⟩ family.slice = _ at h
  unfold core.slice.index.SliceIndexRangeToUsizeSlice.index at h
  split at h
  next ok =>
    cases Result.ok.injEq.mp h
    exact ⟨by simp [List.slice, alloc.vec.Vec.val, neo_math.ring.D], by simpa [neo_math.ring.D, alloc.vec.Vec.val] using ok⟩
  · exact (fail_not_ok h).elim

private theorem familiesLoop (xs : Slice Family) (p : Words) (i : Usize) (out : Words)
    (h : append_families_loop p xs i = .ok out) :
    out.val = p.val ++ (xs.val.drop i.val).flatMap familyWords ∧
      ∀ family ∈ xs.val.drop i.val, 64 ≤ family.val.length := by
  unfold append_families_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold append_families_loop.body at body
  dsimp only at body
  split at body
  next hi =>
    change i.val < xs.val.length at hi
    obtain ⟨x, read, body⟩ := returned body
    obtain ⟨s, hs, body⟩ := returned body
    obtain ⟨p', hp, body⟩ := returned body
    simp only [lift, bind_ok, Result.ok.injEq] at body
    subst_vars
    obtain ⟨outEq, sizes⟩ := familiesLoop xs p' _ out go
    rw [sliceNextIndex _ _ hi] at sizes outEq
    rw [List.drop_eq_getElem_cons hi, ← indexed _ _ hi read]
    constructor
    · rw [outEq, coord _ _ _ hp, (sliced _ _ hs).1]
      simp [familyWords]
    · simpa only [List.mem_cons, forall_eq_or_imp] using And.intro (sliced _ _ hs).2 sizes
  next hi =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬i.val < xs.val.length at hi
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt hi)]
termination_by xs.val.length - i.val
decreasing_by rw [sliceNextIndex _ _ hi]; omega

def normHeader : Norm → U64
  | .Table bound => bound.wrapping_add 1#u64
  | .BoundByCaller => 0#u64

private theorem normOk (n : Norm) : norm_word n = .ok (normHeader n) := by cases n <;> rfl

def fieldHeader (x : U64) := if x ≥ neo_math.field.Q then x.wrapping_sub neo_math.field.Q else x

private theorem headerOk (x : U64) : neo_math.field.Fq.new x = .ok (fieldHeader x) := by
  unfold neo_math.field.Fq.new fieldHeader
  split <;> simp [lift]

def words (claim : CE) (blocks : Usize) (norm : Norm) (cells : Words) : List U64 :=
  [blocks.cast .U64, normHeader norm, claim.m_in.cast .U64,
    claim.r.len.cast .U64, claim.eval_a.len.cast .U64].map fieldHeader ++
    claim.c.data.val ++ cells.val ++ claim.r.val.flatMap (fun x => x.value.val) ++
    familyWords claim.eval_k ++ claim.eval_a.val.flatMap familyWords

def Framed (st : Statement) (row : Words) : Prop :=
  ∃ claim blocks norm cells, Statement.impl.claim st = .ok claim ∧ Statement.blocks st = .ok blocks ∧
    Statement.impl.norm st = .ok norm ∧
    neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone claim.X = .ok cells ∧
    row.val = words claim blocks norm cells ∧ 64 ≤ claim.eval_k.val.length ∧
    ∀ family ∈ claim.eval_a.val, 64 ≤ family.val.length

theorem framed (st : Statement) (row : Words) (h : claim_words st = .ok row) : Framed st row := by
  unfold claim_words at h
  simp only [normOk, headerOk, neo_ajtai.types.Commitment.impl.data, lift, bind_ok] at h
  obtain ⟨n, hn, h⟩ := returned h
  obtain ⟨c, hc, h⟩ := returned h
  obtain ⟨b, hb, h⟩ := returned h
  obtain ⟨sz, hsz, h⟩ := returned h
  obtain ⟨cm, hcm, h⟩ := returned h
  obtain ⟨cells, cellsOk, h⟩ := returned h
  obtain ⟨pubCells, hpub, h⟩ := returned h
  obtain ⟨point, hpoint, h⟩ := returned h
  obtain ⟨k, hk, h⟩ := returned h
  obtain ⟨ev, hev, h⟩ := returned h
  refine ⟨c, b, n, cells, hc, hb, hn, cellsOk, ?_⟩
  have last := familiesLoop c.eval_a.deref ev 0#usize row h
  refine ⟨?_, (sliced _ _ hk).2, ?_⟩
  · simpa [words, List.append_assoc, alloc.vec.Vec.deref, Slice.from_val, Array.to_slice, Array.make,
    coord _ _ _ hev, (sliced _ _ hk).1, coord _ _ _ hpoint, extended _ _ _ hpub, extended _ _ _ hcm,
    extended _ _ _ hsz, familyWords] using last.1
  · simpa [alloc.vec.Vec.deref, Slice.from_val] using last.2

theorem framedInOrder (st : Slice Statement) (rows : Rows) (h : claim_messages st = .ok rows) :
    List.Forall₂ Framed st.val rows.val :=
  (ordered st rows h).imp framed


open NightstreamFPrime.Spec NightstreamFPrime.Export.BoundedDepth.CompressionSponge

def lane (x : U64) : F := Poseidon2.ofNat x.val

private theorem headerLane (x : U64) : Poseidon2.ofNat (fieldHeader x).val = Poseidon2.ofNat x.val := by
  unfold fieldHeader
  split
  next hi =>
    have hq : neo_math.field.Q.val = fieldModulus := by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide
    change neo_math.field.Q.val ≤ x.val at hi
    rw [hq] at hi
    apply Fin.ext
    simp only [Poseidon2.ofNat, U64.wrapping_sub_val_eq, UScalar.size_def, UScalarTy.U64_numBits_eq, hq]
    have bound := U64.le_max x
    change x.val ≤ 18446744073709551615 at bound
    unfold fieldModulus at *
    omega
  next => rfl

private theorem matrixLength (xs : List Family) (sizes : ∀ v ∈ xs, 64 ≤ v.val.length) :
    (xs.flatMap familyWords).length = xs.length * 128 := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hx := sizes x (by simp)
    have ht := ih (fun v hv => sizes v (by simp [hv]))
    simp [familyWords, Nat.min_eq_left hx, ht, Nat.add_mul, Nat.add_comm]

def asClaim (c : CE) (blocks : Usize) (n : Norm) (cells : Words) : Claim where
  blocks := blocks.val
  norm := (normHeader n).val
  commitment := c.c.data.val.map lane
  cells := cells.val.map lane
  point := (c.r.val.flatMap (fun x => x.value.val)).map lane
  evalK := (familyWords c.eval_k).map lane
  evalA := (c.eval_a.val.flatMap familyWords).map lane

theorem protocolWords (c : CE) (blocks : Usize) (n : Norm) (cells : Words)
    (cellCount : cells.val.length = c.m_in.val) (families : ∀ v ∈ c.eval_a.val, 64 ≤ v.val.length) :
    (words c blocks n cells).map lane = (asClaim c blocks n cells).words := by
  simp [words, asClaim, Claim.words, Claim.sizes, headerLane, matrixLength _ families,
    cellCount, lane, alloc.vec.Vec.len, List.append_assoc]

theorem acceptedProtocolWords (st : Statement) (row : Words) (h : claim_words st = .ok row) :
    ∃ c blocks n cells, Statement.impl.claim st = .ok c ∧ Statement.blocks st = .ok blocks ∧
      Statement.impl.norm st = .ok n ∧ neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone
        c.X = .ok cells ∧ (cells.val.length = c.m_in.val →
        row.val.map (fun w => Poseidon2.ofNat w.val) = (asClaim c blocks n cells).words) := by
  obtain ⟨c, b, n, cells, hc, hb, hn, cellsOk, wordsOk, _, lengths⟩ := framed st row h
  exact ⟨c, b, n, cells, hc, hb, hn, cellsOk, fun size => wordsOk ▸ protocolWords c b n cells size lengths⟩

end Nightstream.ClaimRows
