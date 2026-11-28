import FreshSlotReads

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.BoundedDepth
open NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

noncomputable section
namespace Nightstream.FreshStateSlots

open nightstream_fprime.package.v1_2
private abbrev NativeSlot := nightstream_fprime.bounded_depth.words.Slot

private theorem comSize {v : Usize} (read : COMMITMENT_WORDS = .ok v) : v.val = 1152 := by
  unfold COMMITMENT_WORDS RING_DEGREE neo_params.nightstream_p64_k14.KAPPA at read
  simp only [lift, bind_ok] at read
  have cast : UScalar.cast .Usize 18#u32 = 18#usize := by
    apply UScalar.eq_of_val_eq
    rw [UScalar.cast_val_eq]
    have sz := (18#usize).hSize
    rw [UScalar.size_def] at sz
    exact Nat.mod_eq_of_lt sz
  rw [cast] at read
  have spec := UScalar.mul_spec (x := 18#usize) (y := 64#usize) (by scalar_tac)
  rw [read, WP.spec_ok] at spec
  simpa using spec

private theorem evalSize {v : Usize} (read : EVALUATIONS = .ok v) : v.val = 320 := by
  unfold EVALUATIONS RING_DEGREE PI_CCS_V1_2_MATRIX_COUNT at read
  obtain ⟨n, added, read⟩ := returned read
  have spec := UScalar.add_spec (x := 4#usize) (y := 1#usize) (by scalar_tac)
  rw [added, WP.spec_ok] at spec
  have size : n = 5#usize := UScalar.eq_of_val_eq (by simpa using spec)
  subst n
  have prod := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
  rw [read, WP.spec_ok] at prod
  simpa using prod

private theorem repeated {α : Type} {clone : core.clone.Clone α} {x : α} {n : Usize} {v : alloc.vec.Vec α}
    (same : clone.clone x = .ok x) (made : alloc.vec.from_elem_global clone x n = .ok v) :
    v.val = List.replicate n.val x := by
  have spec := alloc.vec.from_elem_global_spec clone x n same
  rw [made, WP.spec_ok] at spec
  exact spec.1

private theorem defaultWords {s : NativeSlot} (made : nightstream_fprime.bounded_depth.words.Slot.default_slot = .ok s) :
    FreshStateHash.slotFields s = List.replicate 2169 0 := by
  unfold nightstream_fprime.bounded_depth.words.Slot.default_slot at made
  have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
    unfold neo_math.field.Fq.new
    rw [ite_eq_right (by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide)]
  rw [zero, bind_ok] at made
  obtain ⟨n, hn, made⟩ := returned made
  obtain ⟨c, cc, made⟩ := returned made
  obtain ⟨m, hm, made⟩ := returned made
  obtain ⟨e, ee, made⟩ := returned made
  obtain ⟨r, rr, made⟩ := returned made
  obtain ⟨p, hp, made⟩ := returned made
  obtain ⟨x, xx, made⟩ := returned made
  cases Result.ok.injEq.mp made
  let pair := Aeneas.Std.Array.repeat 2#usize 0#u64
  have clone : (core.clone.CloneArray 2#usize neo_math.field.Fq.Insts.CoreCloneClone).clone pair = .ok pair := by
    have spec := core.array.CloneArray.clone_spec neo_math.field.Fq.Insts.CoreCloneClone pair (by intros; rfl)
    change core.array.CloneArray.clone _ _ = _
    cases run : core.array.CloneArray.clone neo_math.field.Fq.Insts.CoreCloneClone pair with
    | ret v => rw [run, WP.spec_ok] at spec; rw [spec]
    | div => simp [run] at spec
    | vis e k => simp [run] at spec
  have publicSize := FreshSlotReads.pubSize hp
  have double (n : ℕ) : (List.replicate n pair).flatMap (fun p => SpongeAbsorb.decode p.val) =
      List.replicate (n*2) (0 : F) := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [List.replicate_succ, List.flatMap_cons, ih, Nat.succ_mul, Nat.add_comm, List.replicate_add]
      congr 1
  simp only [FreshStateHash.slotFields, repeated rfl cc, repeated clone ee, repeated clone rr, repeated rfl xx,
    comSize hn, evalSize hm, publicSize, double]
  simp only [nightstream_fprime.bounded_depth.words.POINT_COORDINATES, SpongeAbsorb.decode, List.map_replicate]
  change List.replicate 1152 (0 : F) ++ List.replicate 640 0 ++ List.replicate 56 0 ++ List.replicate 320 0 ++ List.replicate 1 0 = _
  rw [← List.replicate_add, ← List.replicate_add, ← List.replicate_add, ← List.replicate_add]

variable {logicalWidth : ℕ}
  {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}

private theorem active {self : BoundedDepth} {steps : Steps} {slots} {cl : Claims logicalWidth publicFits} {iteration}
    (checked : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (envelope : Admission.FromEnvelope self steps cl)
    (i : Fin 2) (inside : i.val < (Admission.mode self.compression).slots) {c depth state}
    (read : slots.val[i.val]? = some (c,depth))
    (made : words.final_slot c depth = .ok state) (commit : state.commitment.val.length = 1152) :
    FreshStateHash.slotFields state = serializeSlot (cl.running i) := by
  obtain ⟨same, dims⟩ := FinalClaimDimensions.slotDetails checked
  let j : Fin (Admission.mode self.compression).slots := ⟨i.val, inside⟩
  obtain ⟨_,_,act⟩ := envelope
  obtain ⟨cc, dd, cells, atIndex, dense, _, _, depthCopy, vals⟩ := act j
  change steps.slots.val[i.val]? = some (cc, dd) at atIndex
  rw [← same, read] at atIndex
  cases Option.some.inj atIndex
  have mem := List.mem_of_getElem? read
  have geometry := (dims _ mem).1.1
  change (cl.running i).2 = _ at depthCopy
  change CompressionSlot.claimValues (cl.running i).1 = _ at vals
  rw [FreshSlotEncoding.ofClaim, vals, FreshSlotEncoding.ofPadded, depthCopy]
  exact FreshSlotReads.slotWords dense made commit geometry.2

private theorem readSlot {α : Type} {xs : alloc.vec.Vec α} {i : Usize} {x : α}
    (read : xs.deref.index_usize i = .ok x) : xs.val[i.val]? = some x := by
  unfold Slice.index_usize at read
  cases h : xs.val[i.val]? <;> simp_all [alloc.vec.Vec.deref, Slice.from_val]

private theorem pairFirst (x y : NativeSlot) :
    (Aeneas.Std.Array.make 2#usize [x,y]).index_usize 0#usize = .ok x := by
  simp [Aeneas.Std.Array.index_usize, Aeneas.Std.Array.make]

private theorem pairSecond (x y : NativeSlot) :
    (Aeneas.Std.Array.make 2#usize [x,y]).index_usize 1#usize = .ok y := by
  simp [Aeneas.Std.Array.index_usize, Aeneas.Std.Array.make]

theorem of_success {self : BoundedDepth} {steps : Steps} {slots native} {iter}
    {cl : Claims logicalWidth publicFits} {statement}
    (envelope : Admission.FromEnvelope self steps cl)
    (checks : Checks (Admission.mode self.compression) statement cl)
    (hs : BoundedDepth.final_slots self iter steps = .ok (.Ok slots))
    (state : BoundedDepth.state_slots self slots.deref = .ok (.Ok native)) :
    ∀ i : Fin 2, FreshStateHash.slotFields (native.val.get ⟨i.val, by simpa using i.isLt⟩) =
      serializeSlot (cl.running i) := by
  unfold BoundedDepth.state_slots at state
  cases mode : self.compression with
  | Both =>
    rw [mode] at state
    obtain ⟨⟨c,d⟩, h0, state⟩ := returned state
    obtain ⟨s0, m0, state⟩ := returned state
    obtain ⟨⟨c',d'⟩, h1, state⟩ := returned state
    obtain ⟨s1, m1, state⟩ := returned state
    simp only [pairFirst, pairSecond, bind_ok] at state
    obtain ⟨n, hn, state⟩ := returned state
    split at state
    · cases Result.ok.injEq.mp state
    rename_i a
    split at state
    · cases Result.ok.injEq.mp state
    rename_i b
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp state)
    have cap := comSize hn
    have len0 : s0.commitment.val.length = n.val := by simpa using a
    have len1 : s1.commitment.val.length = n.val := by simpa using b
    intro i
    fin_cases i
    · exact active hs envelope 0 (by rw [mode]; decide) (readSlot h0) m0 (len0.trans cap)
    · exact active hs envelope 1 (by rw [mode]; decide) (readSlot h1) m1 (len1.trans cap)
  | Light =>
    rw [mode] at state
    obtain ⟨_, _, state⟩ := returned state
    obtain ⟨_, _, state⟩ := returned state
    obtain ⟨_, _, state⟩ := returned state
    obtain ⟨r, _, state⟩ := returned state
    cases r with
    | Err e => cases Result.ok.injEq.mp state
    | Ok _ =>
      obtain ⟨⟨c,d⟩, h0, state⟩ := returned state
      obtain ⟨s0, m0, state⟩ := returned state
      obtain ⟨s1, m1, state⟩ := returned state
      simp only [pairFirst, pairSecond, bind_ok] at state
      obtain ⟨n, hn, state⟩ := returned state
      split at state
      · cases Result.ok.injEq.mp state
      rename_i a
      split at state
      · cases Result.ok.injEq.mp state
      cases core.result.Result.Ok.inj (Result.ok.injEq.mp state)
      have len0 : s0.commitment.val.length = n.val := by simpa using a
      intro i
      fin_cases i
      · exact active hs envelope 0 (by rw [mode]; decide) (readSlot h0) m0 (len0.trans (comSize hn))
      · have one := checks.2.2.2.2
        rw [mode] at one
        change FreshStateHash.slotFields s1 = serializeSlot (cl.running 1)
        rw [one.2, FreshSlotEncoding.zeroWords]
        exact defaultWords m1

end Nightstream.FreshStateSlots
