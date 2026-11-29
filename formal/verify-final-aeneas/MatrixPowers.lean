import MatrixKernelCall

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

namespace Nightstream.MatrixKernel

private abbrev Native := ClaimRows.Coord
private abbrev W := akita.requests.Word

private theorem powerLoop (base : W) (count : Usize) (acc : alloc.vec.Vec Native) (next : W)
    {out : alloc.vec.Vec Native} (bound : acc.val.length ≤ count.val)
    (initEq : acc.val.map decodeNative = (List.range acc.val.length).map fun i => decode base ^ i)
    (power : decode next = decode base ^ acc.val.length)
    (run : weights.powers_loop count base acc next = .ok out) :
    out.val.map decodeNative = (List.range count.val).map fun i => decode base ^ i := by
  unfold weights.powers_loop loop at run
  obtain ⟨_, body, more⟩ := returned run
  unfold weights.powers_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < count.val at room
    obtain ⟨v, hv, body⟩ := returned body
    obtain ⟨acc', pushed, body⟩ := returned body
    obtain ⟨next', multiplied, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have len : acc'.val.length = acc.val.length + 1 := by simp [pushValue pushed]
    apply powerLoop base count acc' next' (by omega) _ _ more
    · rw [len, List.range_succ, pushValue pushed, List.map_append, initEq, List.map_append]
      simp [decode_coordinate hv, power]
    · rw [len, pow_succ, decode_word_mul multiplied, power]
  next stop =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp more
    change ¬ acc.val.length < count.val at stop
    rwa [show count.val = acc.val.length by omega]
termination_by count.val - acc.val.length

theorem powers {b : Native} {n : Usize} {out : alloc.vec.Vec Native}
    (run : weights.powers b n = .ok out) :
    out.val.map decodeNative = (List.range n.val).map fun i => decodeNative b ^ i := by
  unfold weights.powers at run
  simp only [coordinate_projection, bind_ok] at run
  apply powerLoop _ _ _ _ (Nat.zero_le _) (by rfl) _ run
  change decode akita.requests.Word.ONE = _ ^ 0
  rw [pow_zero]
  unfold akita.requests.Word.ONE
  rfl

private theorem omegaValues {s : Statement} {b : Native} {ps : alloc.vec.Vec Native}
    (run : weights.omega_powers s b = .ok ps) :
    ps.val.map decodeNative = (List.range ps.val.length).map fun i => decodeNative b ^ i := by
  unfold weights.omega_powers at run
  obtain ⟨k, _, run⟩ := returned run
  simp only [lift, bind_ok] at run
  have h := powers run
  have size := congrArg List.length h
  simp only [List.length_map, List.length_range] at size
  rwa [size]

theorem matrixPower {s : Statement} {b : Native} {ps : alloc.vec.Vec Native} {ws : Slice Native}
    (run : weights.omega_powers s b = .ok ps)
    (slice : ws.val = (ps.val.drop 19).take s.claim.eval_a.val.length)
    {i : ℕ} (inside : i < ws.val.length) :
    decodeNative ws.val[i] = decodeNative b ^ (19+i) := by
  rw [slice] at inside
  simp only [List.length_take, List.length_drop, Nat.lt_min] at inside
  have room : 19+i < ps.val.length := by omega
  have eq := congrArg (fun xs => xs[19+i]?) (omegaValues run)
  simp only [List.getElem?_map, List.getElem?_eq_getElem room, List.getElem?_range, room,
    Option.map_some, Option.some.injEq] at eq
  simpa [slice, List.getElem_take, List.getElem_drop] using eq

end Nightstream.MatrixKernel
