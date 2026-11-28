import ClaimRows
import AkitaOpeningRequests

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress
open CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust (decode decodeNative decode_word_add decode_word_mul)
open scoped NightstreamFPrime.Spec.Compression.Production

noncomputable section
namespace Nightstream.PerClaimTarget

abbrev W := akita.requests.Word
open ClaimRows (CE Coord)

def baseAt (xs : List U64) (i : ℕ) : F := ((xs[i]?).map ClaimRows.lane).getD 0
def extAt (xs : List Coord) (i : ℕ) : K := ((xs[i]?).map decodeNative).getD 0

def values (c : CE) (cells : List U64) : Verifier.ClaimValues F K where
  commitment e l := baseAt c.c.data.val (e * 64 + l)
  publicInput y := baseAt cells ((y % 64) * c.X.cols.val + y / 64)
  point := c.r.val.map decodeNative
  evalK := extAt c.eval_k.val
  evalA e l := ((c.eval_a.val[e]?).map (fun row => extAt row.val l)).getD 0

def right (v : Verifier.ClaimValues F K) (e : ℕ) : ℕ → K :=
  if e < 18 then fun l => algebraMap F K (v.commitment e l)
  else if e = 18 then v.evalK else v.evalA (e - 18 - 1)

def rhs (c : CE) (cells : List U64) (omega delta gamma : K) : K :=
  Algebra.claimTarget 64 (18 + 1 + c.eval_a.val.length) c.m_in.val
    (right (values c cells)) (fun y => algebraMap F K ((values c cells).publicInput y)) omega delta gamma

private abbrev series (f : ℕ → K) (x : K) (n : ℕ) :=
  ∑ i ∈ Finset.range n, x ^ i * f i

private theorem predecessor (i : Usize) (positive : 0 < i.val) :
    (i.wrapping_sub 1#usize).val + 1 = i.val := by
  rw [Usize.wrapping_sub_val_eq]
  have sz := i.hSize
  rw [show (1#usize).val = 1 by rfl,
    show i.val + (UScalar.size .Usize - 1) = (i.val - 1) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  omega

private theorem horner_step (f : ℕ → K) (x v : K) (j : ℕ) :
    series f x j + x ^ j * (v * x + f j) = series f x (j+1) + x ^ (j+1) * v := by
  rw [series, series, Finset.sum_range_succ, pow_succ]
  ring

private theorem checkedAdd {a b c : Usize} (ok : a.checked_add b = some c) :
    c.val = a.val + b.val := by
  have h := Usize.checked_add_bv_spec a b
  rw [ok] at h
  exact h.2.1

private theorem checkedMul {a b c : Usize} (ok : a.checked_mul b = some c) :
    c.val = a.val * b.val := by
  have h := Usize.checked_mul_bv_spec a b
  rw [ok] at h
  exact h.2.1

private theorem slice_read {α : Type} {s : Slice α} {i : Usize} {v : α}
    (ok : s.index_usize i = .ok v) : s.val[i.val]? = some v := by
  unfold Slice.index_usize at ok
  cases eq : s.val[i.val]? <;> simp_all

private theorem zeroWord : decode ⟨0#u64, 0#u64⟩ = 0 := rfl

private theorem baseWord (v : U64) : decode ⟨v, 0#u64⟩ = algebraMap F K (ClaimRows.lane v) := rfl

private theorem kappa : weights.KAPPA = .ok 18#usize := by
  unfold weights.KAPPA neo_ajtai.nightstream_fprime_setup.PRODUCTION_VERIFIER_ROWS
    neo_params.nightstream_p64_k14.KAPPA
  simp only [bind_ok, Result.ok.injEq, UScalar.eq_equiv, UScalar.cast_val_eq]
  have sz := (18#usize).hSize
  rw [UScalar.size_def] at sz
  change 18 < 2 ^ UScalarTy.Usize.numBits at sz
  change (18 % 2^64) % 2^UScalarTy.Usize.numBits = 18
  exact Nat.mod_eq_of_lt sz

private theorem base_coefficient (v : U64) :
    (do let z ← neo_math.field.Fq.new 0#u64
        let e ← p3_field.extension.binomial_extension.BinomialExtensionField.new U64
          (Array.make 2#usize [v,z])
        akita.verifier.Word.from_coordinate e) = .ok ⟨v, 0#u64⟩ := by
  have zero : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
    unfold neo_math.field.Fq.new
    rw [ite_eq_right (by unfold neo_math.field.Q neo_params.nightstream_p64_k14.Q; decide)]
  rw [zero]
  simp only [bind_ok, p3_field.extension.binomial_extension.BinomialExtensionField.new, coordinate_projection,
    massert, show (2#usize > 1#usize) from by decide, ↓reduceIte, Bind.bind]
  rfl

private theorem value_series (f : ℕ → K) (x : K) : Algebra.value 64 x f = series f x 64 := by
  unfold Algebra.value series
  exact Finset.sum_congr rfl (fun _ _ => mul_comm _ _)

open weights.target

private def position : Source → ℕ → ℕ
  | .Commitment row, i => row.val * 64 + i
  | .Public columns, i => (i % 64) * columns.val + i / 64

private def valid : Source → ℕ → Prop
  | .Commitment row, n => row.val < 18 ∧ n ≤ 64
  | .Public _, _ => True

private theorem address_eq {src : Source} {i result : Usize} (bound : valid src (i.val + 1))
    (h : address src i = .ok result) : result.val = position src i.val := by
  cases src with
  | Commitment row =>
    simp only [address, lift, bind_ok, Result.ok.injEq] at h
    rw [← h, Usize.wrapping_add_val_eq, Usize.wrapping_mul_val_eq]
    change row.val < 18 ∧ i.val + 1 ≤ 64 at bound
    have sz := (2048#usize).hSize
    change 2048 < UScalar.size .Usize at sz
    unfold neo_math.ring.D
    change ((row.val * 64) % _ + i.val) % _ = row.val * 64 + i.val
    rw [Nat.mod_eq_of_lt (show row.val * 64 < UScalar.size .Usize by omega), Nat.mod_eq_of_lt (by omega)]
  | Public cols =>
    unfold address at h
    obtain ⟨rem, hr, h⟩ := returned h
    simp only [lift, bind_ok] at h
    cases hm : Usize.checked_mul rem cols with
    | none => simp [hm] at h
    | some offset =>
      rw [hm] at h
      obtain ⟨quot, hd, h⟩ := returned h
      cases ha : Usize.checked_add offset quot with
      | none => simp [ha] at h
      | some j =>
        simp only [ha, Result.ok.injEq] at h
        subst result
        have r := UScalar.rem_spec i (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
        rw [hr, WP.spec_ok] at r
        obtain ⟨q, hq, val⟩ := UScalar.div_spec i (y := neo_math.ring.D) (by unfold neo_math.ring.D; decide)
        rw [hd] at hq
        cases Result.ok.injEq.mp hq
        rw [checkedAdd ha, checkedMul hm, r, val]
        unfold neo_math.ring.D
        rfl

private theorem bound_le {src : Source} {n m : ℕ} (h : valid src n) (le : m ≤ n) : valid src m := by
  cases src with
  | Commitment row => exact ⟨h.1, le.trans h.2⟩
  | Public _ => trivial

private theorem base_loop (data : Slice U64) (src : Source) (n : Usize) (x a out : W)
    (fits : valid src n.val) (run : base_value_loop data src n x a = .ok out) :
    decode out = series (fun i => algebraMap F K (baseAt data.val (position src i))) (decode x) n.val +
      decode x ^ n.val * decode a := by
  unfold base_value_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold base_value_loop.body at body
  dsimp only at body
  split at body
  next yes =>
    change 0 < n.val at yes
    have pred := predecessor n yes
    let j := n.wrapping_sub 1#usize
    have decr : j.val < n.val := by dsimp [j]; omega
    simp only [lift, bind_ok] at body
    obtain ⟨addr, atAddr, body⟩ := returned body
    obtain ⟨v, indexed, body⟩ := returned body
    obtain ⟨z, hz, body⟩ := returned body
    obtain ⟨e, he, body⟩ := returned body
    obtain ⟨coef, hc, body⟩ := returned body
    obtain ⟨mul, hm, body⟩ := returned body
    obtain ⟨sum, hs, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have comp := base_coefficient v
    simp only [hz, he, hc, Bind.bind, bind_ok, Result.ok.injEq] at comp
    have pos := address_eq (pred.symm ▸ fits) atAddr
    have coeff : algebraMap F K (baseAt data.val (position src j.val)) = decode coef := by
      rw [← pos]
      simp only [baseAt, slice_read indexed, Option.map_some, Option.getD_some, comp, baseWord]
    rw [base_loop data src j x sum out (bound_le fits decr.le) go,
      decode_word_add hs, decode_word_mul hm, ← coeff, horner_step, pred]
  next no =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬ n.val > 0 at no
    simp [show n.val = 0 by omega, series]
termination_by n.val
decreasing_by exact decr

private theorem extension_loop (data : Slice Coord) (x : W) (n : Usize) (a out : W)
    (run : extension_value_loop data x n a = .ok out) :
    decode out = series (extAt data.val) (decode x) n.val + decode x ^ n.val * decode a := by
  unfold extension_value_loop loop at run
  obtain ⟨_, body, go⟩ := returned run
  unfold extension_value_loop.body at body
  dsimp only at body
  split at body
  next yes =>
    change 0 < n.val at yes
    have pred := predecessor n yes
    let j := n.wrapping_sub 1#usize
    have decr : j.val < n.val := by dsimp [j]; omega
    simp only [lift, bind_ok] at body
    obtain ⟨mul, hm, body⟩ := returned body
    obtain ⟨v, indexed, body⟩ := returned body
    simp only [coordinate_projection, bind_ok] at body
    obtain ⟨sum, hs, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have coeff : extAt data.val j.val = decode (coordinateWord v) := by
      simp only [extAt, slice_read indexed, Option.map_some, Option.getD_some, j]
      rfl
    rw [extension_loop data x j sum out go, decode_word_add hs, decode_word_mul hm,
      ← coeff, horner_step, pred]
  next no =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬ n.val > 0 at no
    simp [show n.val = 0 by omega, series]
termination_by n.val
decreasing_by exact decr

private theorem extensions (s : Slice Coord) (x out : W) (run : extension_value s x = .ok out) :
    decode out = Algebra.value 64 (decode x) (extAt s.val) := by
  rw [value_series]
  simpa only [zeroWord, mul_zero, add_zero, neo_math.ring.D, show (64#usize).val = 64 by rfl] using extension_loop s x _ _ out run

private theorem vector_read {α : Type} {xs : alloc.vec.Vec α} {i : Usize} {v : α}
    (h : xs.index (core.slice.index.SliceIndexUsizeSlice α) i = .ok v) : xs.val[i.val]? = some v := by
  rw [alloc.vec.Vec.index_slice_index] at h
  change (match xs.val[i.val]? with | none => fail .arrayOutOfBounds | some x => ok x) = _ at h
  cases eq : xs.val[i.val]? <;> simp_all

private theorem sub_val (i j : Usize) (le : j.val ≤ i.val) :
    (i.wrapping_sub j).val = i.val - j.val := by
  rw [Usize.wrapping_sub_val_eq]
  have sz := i.hSize
  have sy := j.hSize
  rw [show i.val + (UScalar.size .Usize - j.val) = (i.val - j.val) + UScalar.size .Usize by omega,
    Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

private theorem equation_eq (c : CE) (cells : List U64) (i : Usize) (d out : W)
    (run : equation c i d = .ok out) :
    decode out = Algebra.value 64 (decode d) (right (values c cells) i.val) := by
  unfold equation at run
  simp only [kappa, bind_ok] at run
  split at run
  next low =>
    change i.val < 18 at low
    simp only [neo_ajtai.types.Commitment.impl.data, bind_ok] at run
    rw [right, ite_eq_left low, value_series]
    have fits : valid (.Commitment i) neo_math.ring.D.val :=
      ⟨low, by unfold neo_math.ring.D; decide⟩
    simpa only [zeroWord, mul_zero, add_zero, position, values, alloc.vec.Vec.deref, Slice.from_val,
      neo_math.ring.D, show (64#usize).val = 64 by rfl] using base_loop _ _ _ _ _ _ fits run
  next high =>
    change ¬i.val < 18 at high
    split at run
    next same =>
      subst i
      simpa only [right, values, show (18#usize).val = 18 by rfl, Nat.lt_irrefl,
        ↓reduceIte, alloc.vec.Vec.deref, Slice.from_val] using extensions _ _ _ run
    next diff =>
      have eighteen : (18#usize).val = 18 := rfl
      have one : (1#usize).val = 1 := rfl
      have ne : i.val ≠ 18 := by simpa only [UScalar.eq_equiv, eighteen] using diff
      simp only [lift, bind_ok] at run
      obtain ⟨row, read, ok⟩ := returned run
      have sel := vector_read read
      have a := sub_val i 18#usize (by rw [eighteen]; omega)
      have b := sub_val (i.wrapping_sub 18#usize) 1#usize (by rw [a, eighteen, one]; omega)
      rw [b, a, eighteen, one] at sel
      rw [right, ite_eq_right high, ite_eq_right ne]
      simp only [values, sel, Option.map_some, Option.getD_some]
      simpa only [alloc.vec.Vec.deref, Slice.from_val] using extensions row.deref d out ok

private theorem batch_loop_eq (c : CE) (cells : List U64) (omega delta a : W) (count : Usize) (out : W)
    (h : batch_loop c.c c.X c.r c.eval_k c.eval_a c.m_in c.fold_digest c.adv omega delta a count = .ok out) :
    decode out = series (fun i => Algebra.value 64 (decode delta) (right (values c cells) i)) (decode omega) count.val +
      decode omega ^ count.val * decode a := by
  unfold batch_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold batch_loop.body at body
  dsimp only at body
  split at body
  next yes =>
    change 0 < count.val at yes
    have pred := predecessor count yes
    let j := count.wrapping_sub 1#usize
    have decr : j.val < count.val := by dsimp [j]; omega
    simp only [lift, bind_ok] at body
    obtain ⟨mul, hm, body⟩ := returned body
    obtain ⟨term, ht, body⟩ := returned body
    obtain ⟨sum, hs, body⟩ := returned body
    cases Result.ok.injEq.mp body
    rw [batch_loop_eq c cells omega delta sum j out go, decode_word_add hs, decode_word_mul hm,
      equation_eq c cells j delta term ht, horner_step, pred]
  next no =>
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    change ¬ count.val > 0 at no
    simp [show count.val = 0 by omega, series]
termination_by count.val
decreasing_by exact decr

theorem claim_eq {s : Statement} {c : CE} {cells : alloc.vec.Vec U64} {omega delta gamma out : W}
    (claim : ns_compress.Statement.impl.claim s = .ok c)
    (dense : neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok cells)
    (success : weights.target.claim s omega delta gamma = .ok out) :
    decode out = rhs c cells.val (decode omega) (decode delta) (decode gamma) := by
  unfold weights.target.claim at success
  simp only [claim, dense, neo_ccs.matrix.Mat.impl.cols, bind_ok] at success
  obtain ⟨pub, read, run⟩ := returned success
  have pubEq := base_loop cells.deref (.Public c.X.cols) c.m_in gamma ⟨0#u64, 0#u64⟩ pub (by trivial) read
  simp only [zeroWord, mul_zero, add_zero] at pubEq
  unfold batch at run
  simp only [kappa, lift, bind_ok] at run
  cases hc : Usize.checked_add c.eval_a.len (Usize.wrapping_add 18#usize 1#usize) with
  | none => simp [hc] at run
  | some count =>
    rw [hc] at run
    have countEq := checkedAdd hc
    have nineteen : (Usize.wrapping_add 18#usize 1#usize).val = 19 := by
      rw [Usize.wrapping_add_val_eq]
      exact Nat.mod_eq_of_lt (19#usize).hSize
    rw [nineteen, alloc.vec.Vec.len_val, Nat.add_comm] at countEq
    rw [batch_loop_eq c cells.val omega delta pub count out run, countEq, pubEq]
    simp only [rhs, Algebra.claimTarget, series, position, values, alloc.vec.Vec.deref, Slice.from_val]

theorem columns_le {s : Statement} {c : CE} {cells : alloc.vec.Vec U64} {omega delta gamma out : W}
    (claim : ns_compress.Statement.impl.claim s = .ok c)
    (dense : neo_ccs.matrix.Mat.to_dense_vec neo_math.field.Fq.Insts.CoreCloneClone c.X = .ok cells)
    (success : weights.target.claim s omega delta gamma = .ok out)
    (width : c.m_in.val = 320) (length : cells.val.length = 320) : c.X.cols.val ≤ 5 := by
  unfold weights.target.claim at success
  simp only [claim, dense, neo_ccs.matrix.Mat.impl.cols, bind_ok] at success
  obtain ⟨_, read, _⟩ := returned success
  unfold base_value base_value_loop loop at read
  obtain ⟨_, body, _⟩ := returned read
  unfold base_value_loop.body at body
  dsimp only at body
  have pos : c.m_in > 0#usize := by change 0 < c.m_in.val; omega
  rw [ite_eq_left pos] at body
  simp only [lift, bind_ok] at body
  obtain ⟨addr, atAddr, body⟩ := returned body
  obtain ⟨_, indexed, _⟩ := returned body
  have index := address_eq (by trivial) atAddr
  have last := predecessor c.m_in (by omega)
  have j : (c.m_in.wrapping_sub 1#usize).val = 319 := by omega
  rw [j] at index
  change addr.val = 63 * c.X.cols.val + 4 at index
  obtain ⟨inside, _⟩ := List.getElem?_eq_some_iff.mp (slice_read indexed)
  simp only [alloc.vec.Vec.deref, Slice.from_val] at inside
  omega

open Lean Elab Command in
run_cmd do
  let foundations := [``propext, ``Classical.choice, ``Quot.sound]
  let shape ← liftCoreM <| collectAxioms ``ns_compress.Statement.impl.claim
  let matrix ← liftCoreM <| collectAxioms ``neo_ccs.matrix.Mat.to_dense_vec
  let allowed := foundations ++ shape.toList ++ matrix.toList
  for thm in [``claim_eq, ``columns_le] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"
  for (thm, allowed) in [(``address_eq, foundations), (``base_loop, foundations),
      (``extension_loop, foundations), (``equation_eq, ``alloc.rcs.arc.Arc :: foundations),
      (``batch_loop_eq, ``alloc.rcs.arc.Arc :: foundations)] do
    let deps ← liftCoreM <| collectAxioms thm
    let extra := deps.toList.filter (!allowed.contains ·)
    unless extra.isEmpty do throwError m!"Unexpected assumptions in {thm}: {extra}"


end Nightstream.PerClaimTarget
