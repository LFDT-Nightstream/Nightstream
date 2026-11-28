import CompressionDraws

open Aeneas Aeneas.Std Result ControlFlow Error nightstream
open CompressionTrace (returned pushValue)
set_option maxHeartbeats 1000000
set_option maxRecDepth 2048
noncomputable section

open Aeneas Aeneas.Std nightstream

namespace CompressionTrace

open ns_compress akita.requests

private theorem words_loop (p : Slice Scalar) (ws out : alloc.vec.Vec Word)
    (h : akita.verifier.point_words_loop p ws = .ok out) :
    out.val = ws.val ++ (p.val.drop ws.val.length).map coordinateWord := by
  unfold akita.verifier.point_words_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold akita.verifier.point_words_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change ws.val.length < p.val.length at guard
    obtain ⟨x, hx, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨next, pushed, body⟩ := returned body
    cases Result.ok_injective body
    have atIndex := Slice.index_usize_spec p ws.len guard
    rw [hx, WP.spec_ok] at atIndex
    have v := pushValue pushed
    have len : next.val.length = ws.val.length + 1 := by simp [v]
    rw [words_loop p next out tail, len, v, List.drop_eq_getElem_cons guard, List.map_cons,
      List.append_assoc, List.singleton_append]
    simp only [atIndex, alloc.vec.Vec.len_val]
  next guard =>
    cases Result.ok_injective body
    cases Result.ok_injective tail
    change ¬ ws.val.length < p.val.length at guard
    rw [List.drop_eq_nil_of_le (by omega), List.map_nil, List.append_nil]
termination_by p.val.length - ws.val.length

theorem point_projection (p : Slice Scalar) (out : alloc.vec.Vec Word)
    (h : akita.verifier.point_words p = .ok out) : out.val = p.val.map coordinateWord := by
  exact words_loop p _ _ h

def WordRequests (vk : key.VerificationKey) (p : Proof) (e : verifier.Evaluations)
    (shape : layout.Layout) (out : Array Opening 3#usize) : Prop :=
  ∃ keyBytes kp row rho,
    key.VerificationKey.impl.commitment vk = .ok keyBytes ∧
    kp.val = e.key_point.val.map coordinateWord ∧ row.val = e.row_point.val.map coordinateWord ∧
    rho.val = e.rho.val.map coordinateWord ∧
    akita.requests.requests (keyBytes, coordinateWord p.key_polynomial_value)
      (p.witness_commitment.deref, coordinateWord p.witness_value)
      (p.inverse_commitment.deref, coordinateWord p.shared_inverse)
      kp (alloc.vec.Vec.deref row) rho
      shape.table_witness_vars shape.inverse_vars = .ok out

theorem actual_word_requests (vk : key.VerificationKey) (p : Proof) (e : verifier.Evaluations) (shape : layout.Layout)
    (out : Array Opening 3#usize) (h : akita.verifier.opening_requests vk p e.key_point e.row_point.to_slice
      e.rho shape = .ok out) : WordRequests vk p e shape out := by
  unfold akita.verifier.opening_requests at h
  simp only [coordinate_projection, bind_ok] at h
  obtain ⟨bytes, hbytes, h⟩ := returned h
  obtain ⟨kp, hkp, h⟩ := returned h
  obtain ⟨row, hrow, h⟩ := returned h
  obtain ⟨rho, hrho, h⟩ := returned h
  exact ⟨bytes, kp, row, rho, hbytes,
    by simpa [alloc.vec.Vec.deref] using point_projection _ _ hkp,
    by simpa [Array.to_slice] using point_projection _ _ hrow,
    by simpa [alloc.vec.Vec.deref] using point_projection _ _ hrho, h⟩

end CompressionTrace

namespace CompressionTrace

open Aeneas.Std ns_compress
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

private theorem decodeCoordinate (x : p3_field.extension.binomial_extension.BinomialExtensionField
    neo_math.field.Fq neo_math.field.Fq 2#usize) : decode (coordinateWord x) = decodeNative x := rfl

def IdealRow (e : verifier.Evaluations) : Prop :=
  (∀ i < 5, 1 + (decodeNative e.challenges.omega) ^ (2 ^ i) ≠ 0) ∧
    e.row_point.val.map decodeNative = Algebra.rowPoint 5 (decodeNative e.challenges.omega) ∧
    decodeNative e.scale = Algebra.rowScale 5 (decodeNative e.challenges.omega)

theorem idealRow_of_success (e : verifier.Evaluations)
    (ok : key.row_point e.challenges.omega = .ok (.Ok (e.row_point, e.scale))) : IdealRow e := by
  obtain ⟨w, hw, row, scale⟩ := native_row_point _ _ _ ok
  rw [coordinate_projection, Result.ok.injEq] at hw
  subst w
  refine ⟨?_, row, scale⟩
  intro i bound pole
  obtain ⟨result, ran, rejects⟩ := row_rejection (coordinateWord e.challenges.omega)
  have bad := rejects.mpr ⟨i, bound, pole⟩
  subst result
  unfold key.row_point at ok
  simp [coordinate_projection, ran, core.option.Option.ok_or, core.result.Result.Insts.CoreOpsTry.branch,
    core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at ok

def CheckedRequests (vk : key.VerificationKey) (p : Proof) (e : verifier.Evaluations)
    (shape : layout.Layout) (out : Aeneas.Std.Array akita.requests.Opening 3#usize) : Prop :=
  Verifier.checkOpeningRequests (out.val.map observe) vk.commitment.val p.witness_commitment.val
      p.inverse_commitment.val 5 shape.table_witness_vars.val
      (shape.inverse_vars.val - shape.table_witness_vars.val)
      (decodeNative e.challenges.omega) (e.key_point.val.map decodeNative)
      (e.rho.val.map decodeNative)
      (decodeNative p.key_polynomial_value) (decodeNative p.witness_value)
      (decodeNative p.shared_inverse) = true

theorem checked_requests (vk : key.VerificationKey) (p : Proof) (e : verifier.Evaluations)
    (shape : layout.Layout) (out : Aeneas.Std.Array akita.requests.Opening 3#usize)
    (words : WordRequests vk p e shape out)
    (rowOk : key.row_point e.challenges.omega = .ok (.Ok (e.row_point, e.scale))) : CheckedRequests vk p e shape out := by
  obtain ⟨kb, kp, row, rho, hkb, hkp, hrow, hrho, assembled⟩ := words
  simp only [key.VerificationKey.impl.commitment, Result.ok.injEq] at hkb
  subst kb
  unfold CheckedRequests
  obtain ⟨w, hw, actualRow, _⟩ := native_row_point _ _ _ rowOk
  rw [coordinate_projection, Result.ok.injEq] at hw
  subst w
  rw [Verifier.checkOpeningRequests_iff]
  have result := successful_requests _ _ _ _ _ _ _ _ _ assembled
  have rowEq : (e.row_point.val.map coordinateWord).map decode =
      Algebra.rowPoint 5 (decodeNative e.challenges.omega) := by
    simpa only [List.map_map, Function.comp_def, decodeCoordinate] using actualRow
  simp only [alloc.vec.Vec.deref, Slice.from_val, hkp, hrow, hrho, Array.make, Array.from_val] at result
  rw [rowEq] at result
  simpa only [List.map_map, Function.comp_def, decodeCoordinate] using result

end CompressionTrace

open Lean Elab Command in
run_cmd do
  let foundations := [``propext, ``Classical.choice, ``Quot.sound]
  let allowed := foundations ++
    [``nightstream.alloc.sync.Arc, ``nightstream.std.sync.once_lock.OnceLock,
     ``nightstream.ns_compress.akita.Schedules, ``nightstream.ns_compress.akita.verifier.Verifier,
     ``nightstream.ns_compress.layout.Cells]
  let proofs := [(``CompressionTrace.checked_requests, allowed), (``CompressionTrace.idealRow_of_success, foundations),
    (``NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust.row_rejection, foundations)]
  for entry in proofs do
    let axioms ← liftCoreM <| collectAxioms entry.1
    let extra := axioms.toList.filter (fun decl => !entry.2.contains decl)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {entry.1}: {extra}"
