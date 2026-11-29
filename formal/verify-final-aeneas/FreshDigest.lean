import PriorDigest

open nightstream Aeneas Aeneas.Std Result ControlFlow
open NightstreamFPrime.Spec NightstreamFPrime.Lifecycle NightstreamFPrime.Lifecycle.PaperAlgebra
open NightstreamFPrime.Spec.Folding.PiCCS.PaperJoint
open Nightstream.PoseidonReplay CompressionTrace neo_math.field
open nightstream_fprime.bounded_depth.words

namespace Nightstream.FreshDigest

private def cell (d : Array U64 4#usize) : Nat → Nat
  | 0 => 1
  | i+1 => if i < 256 then ((d.val.getD (i/64) 0#u64).val / 2^(i%64)) % 2 else 0

private theorem bitValue (x : U64) (s : Usize) (small : s.val < 64) :
    ((x.wrapping_shr (UScalar.cast .U32 s)) &&& 1#u64).val = (x.val / 2^s.val) % 2 := by
  have cast : (UScalar.cast .U32 s).val = s.val := by
    rw [UScalar.cast_val_eq, Nat.mod_eq_of_lt]
    change s.val < 2^32
    omega
  change (((x.wrapping_shr _).bv &&& (1 : BitVec 64)).toNat) = _
  rw [BitVec.toNat_and, U64.wrapping_shr_bv_eq, cast, Nat.mod_eq_of_lt small]
  change (x.bv >>> s.val).toNat &&& 1 = _
  rw [BitVec.toNat_ushiftRight]
  change ((x.val >>> s.val) &&& 1) = _
  rw [Nat.shiftRight_eq_div_pow, Nat.and_one_is_mod]

private theorem smallNew {x y : U64} (small : x.val < 2) (h : Fq.new x = .ok y) :
    y.val = x.val := by
  have low : ¬ x ≥ Q := by
    unfold Q neo_params.nightstream_p64_k14.Q
    change ¬ x.val ≥ 18446744073709551557
    omega
  simp only [Fq.new, low, ite_false, Result.ok.injEq] at h
  exact congrArg UScalar.val h.symm

private theorem publicWords {w : Usize} (run : nightstream_fprime.package.v1_2.PUBLIC_WORDS = .ok w) :
    w.val = 320 := by
  unfold nightstream_fprime.package.v1_2.PUBLIC_WORDS nightstream_fprime.package.v1_2.PUBLIC_RING_COLUMNS
    nightstream_fprime.package.v1_2.RING_DEGREE at run
  have mul := UScalar.mul_spec (x := 5#usize) (y := 64#usize) (by scalar_tac)
  rw [run, WP.spec_ok] at mul
  simpa using mul

private theorem valueAt {d : Array U64 4#usize} {out : alloc.vec.Vec U64}
    (raw : out.val.map UScalar.val = (List.range 320).map (cell d)) (i : Nat) (hi : i < 320) :
    (out.val.getD i 0#u64).val = cell d i := by
  have size : out.val.length = 320 := by simpa using congrArg List.length raw
  have read := congrArg (fun l : List Nat => l[i]?) raw
  simpa only [List.getD_eq_getElem (hn := size ▸ hi), List.getElem?_map, List.getElem?_range,
    hi, ite_true, List.getElem?_eq_getElem (size ▸ hi), Option.map_some, Option.some.injEq] using read

private theorem idealCell {logicalWidth : Nat}
    {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    (d : Array U64 4#usize) (ideal : Digest) (words : d.val = ideal.map word)
    (j : Fin (ringDegree * publicRingColumns)) :
    Poseidon2.ofNat (cell d j.val) = encHash (publicFits := publicFits) ideal j := by
  cases j with
  | mk n size =>
    cases n with
    | zero => rfl
    | succ i =>
      by_cases active : i < 256
      · let idx : Fin 4 := ⟨i/64, by omega⟩
        have inside : i/64 < ideal.length := by
          have len : d.val.length = 4 := by simp
          rw [words, List.length_map] at len
          change ideal.length = 4 at len
          omega
        have atWord : (d.val.getD (i/64) 0#u64).val = (ideal.getD (i/64) 0).val := by
          rw [words, List.getD_eq_getElem (hn := by simpa only [List.length_map] using inside),
            List.getElem_map, List.getD_eq_getElem (hn := inside)]
          rfl
        have atBit : (⟨i+1, size⟩ : Fin (ringDegree * publicRingColumns)) =
            digestBitIndexNat (logicalWidth := logicalWidth) idx (i%64) := by
          apply Fin.ext
          change i+1 = 1+(i/64)*64+(i%64)%64
          omega
        have result := encHash_digestBitNat (publicFits := publicFits) ideal idx (i%64) (Nat.mod_lt _ (by decide))
        rw [← atBit] at result
        rw [result]
        simp only [cell, active, ite_true, digestBitWord, idx, atWord]
      · rw [encHash_tail ideal _ (by change 257 ≤ i+1; omega)]
        simp [cell, active, Poseidon2.ofNat]

private theorem encodeBits (d : Array U64 4#usize) (n : Usize) (acc out : alloc.vec.Vec U64)
    (width : n.val = 320) (positive : 0 < acc.val.length) (room : acc.val.length ≤ 320)
    (initialCells : acc.val.map UScalar.val = (List.range acc.val.length).map (cell d))
    (run : encode_digest_loop n d acc = .ok out) :
    out.val.map UScalar.val = (List.range 320).map (cell d) := by
  unfold encode_digest_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold encode_digest_loop.body at body
  dsimp only at body
  split at body
  next active =>
    change acc.val.length < n.val at active
    simp only [lift, bind_ok] at body
    obtain ⟨v, read, body⟩ := returned body
    obtain ⟨f, made, body⟩ := returned body
    obtain ⟨next, pushed, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have previous : (acc.len.wrapping_sub 1#usize).val = acc.val.length - 1 := by
      rw [Usize.wrapping_sub_val_eq]
      have limit := acc.len.hSize
      change (acc.val.length + (UScalar.size .Usize - 1)) % _ = _
      rw [show acc.val.length + (UScalar.size .Usize - 1) =
        (acc.val.length - 1) + UScalar.size .Usize by omega, Nat.add_mod_right, Nat.mod_eq_of_lt]
      change acc.val.length < UScalar.size .Usize at limit
      omega
    have total : (Usize.wrapping_mul 4#usize 64#usize).val = 256 := by
      rw [Usize.wrapping_mul_val_eq]
      exact Nat.mod_eq_of_lt (256#usize).hSize
    have isCell : v.val = cell d acc.val.length ∧ v.val < 2 := by
      split at read
      next h =>
        have inData : acc.val.length - 1 < 256 := by rwa [← previous, ← total]
        obtain ⟨index, di, read⟩ := returned read
        obtain ⟨item, hi, read⟩ := returned read
        simp only [Fq.canonical_word, bind_ok] at read
        obtain ⟨bit, rem, read⟩ := returned read
        cases Result.ok.injEq.mp read
        obtain ⟨i, ok, value⟩ := UScalar.div_spec (acc.len.wrapping_sub 1#usize) (y := 64#usize) (by decide)
        rw [di] at ok
        cases Result.ok.injEq.mp ok
        have hv := UScalar.rem_spec (acc.len.wrapping_sub 1#usize) (y := 64#usize) (by decide)
        rw [rem, WP.spec_ok] at hv
        rw [previous] at value hv
        change index.val = (acc.val.length - 1) / 64 at value
        change bit.val = (acc.val.length - 1) % 64 at hv
        have ib : index.val < 4 := by omega
        have get := Array.index_usize_spec d index (by simpa using ib)
        rw [hi, WP.spec_ok] at get
        have x : d.val.getD ((acc.val.length - 1) / 64) 0#u64 = item := by
          rw [← value, List.getD_eq_getElem (hn := by simpa using ib)]
          exact get.symm
        rw [bitValue _ _ (by omega), hv]
        refine ⟨?_, Nat.mod_lt _ (by decide)⟩
        cases len : acc.val.length with
        | zero => omega
        | succ i =>
          simp only [len, Nat.succ_sub_one] at x inData
          simp only [cell, Nat.succ_sub_one, ite_eq_left inData, x]
      next h =>
        cases Result.ok.injEq.mp read
        have past : ¬ acc.val.length - 1 < 256 := by rwa [← previous, ← total]
        cases len : acc.val.length with
        | zero => omega
        | succ k =>
          simp only [len, Nat.succ_sub_one] at past
          simp [cell, past]
    have en := smallNew isCell.2 made
    have more := pushValue pushed
    have len : next.val.length = acc.val.length + 1 := by simp [more]
    apply encodeBits d n next out width (by omega) (by omega) _ go
    rw [len, more, List.map_append, List.range_succ, List.map_append, initialCells]
    simp only [List.map_cons, List.map_nil, en, isCell.1]
  next stop =>
    change ¬ acc.val.length < n.val at stop
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    simpa only [show acc.val.length = 320 by omega] using initialCells
termination_by 320 - acc.val.length
decreasing_by omega

theorem encoded {logicalWidth : Nat}
    {publicFits : ringDegree * publicRingColumns ≤ RingCarrierLayout.carrierWidth logicalWidth}
    {digest : Array U64 4#usize} {out : alloc.vec.Vec U64} (ideal : Digest)
    (represented : digest.val = ideal.map word) (run : encode_digest digest = .ok out) :
    out.val.length = 320 ∧ ∀ j, FreshReplay.Prior.cell out.val j.val =
      encHash (publicFits := publicFits) ideal j := by
  unfold encode_digest at run
  obtain ⟨n, hn, run⟩ := returned run
  obtain ⟨one, init, run⟩ := returned run
  obtain ⟨start, pushed, looped⟩ := returned run
  have first := smallNew (by decide : (1#u64).val < 2) init
  have initialCells : start.val = [one] := pushValue pushed
  have result := encodeBits digest n start out (publicWords hn) (by simp [initialCells]) (by simp [initialCells])
    (by simp [initialCells, first, List.range_succ, cell]) looped
  exact ⟨by simpa using congrArg List.length result, fun j => by
    have bound : j.val < 320 := j.isLt
    rw [FreshReplay.Prior.cell, valueAt result _ bound]
    exact idealCell digest ideal represented j⟩

end Nightstream.FreshDigest

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``Nightstream.FreshDigest.encoded
  let extra := deps.toList.filter fun n => !([``propext, ``Classical.choice, ``Quot.sound].contains n)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in fresh digest encoding: {extra}"
