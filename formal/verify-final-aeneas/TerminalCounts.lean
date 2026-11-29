import TerminalCountEquality
import TerminalWeight
import TerminalCountFraction
import TerminalCountModel

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.TerminalCounts

private abbrev W := akita.requests.Word
private abbrev Coord := ClaimRows.Coord

private def atWeight (ws : List W) (v : ℕ) := ((ws[v]?).map decode).getD 0

private def term (ch : weights.Challenges) (ws : List W) (bound k : ℕ) : K :=
  TerminalFactors.ext ch.psi.val k * ∑ v ∈ Finset.range ws.length, atWeight ws v * algebraMap F K
    (TerminalClosed.fieldReciprocal (TerminalFactors.tau ch.taus.val k - Verifier.tableValue bound v))

private theorem fold (s : layout.CellSlice) (bound : U64) (lam : Coord) (ch : weights.Challenges)
    (rho : Slice Coord) (ws : alloc.vec.Vec W) (acc : W) (k : Usize) {out : Coord} (le : k.val ≤ 4)
    (run : weights.counts.evaluate_loop s.offset s.vars bound lam ch rho ws acc k = .ok (.Ok out)) :
    decodeNative out = -((TerminalLayout.slice s).selector (rho.val.map decodeNative) * decodeNative lam) *
      (decode acc + (∑ j ∈ Finset.range 4, term ch ws.val bound.val j) -
        ∑ j ∈ Finset.range k.val, term ch ws.val bound.val j) ∧
      ∀ j : Fin 4, k.val ≤ j.val → ∀ v < ws.val.length, TerminalFactors.tau ch.taus.val j.val ≠
        Verifier.tableValue (F := F) bound.val v := by
  unfold weights.counts.evaluate_loop loop at run
  obtain ⟨_, head, tail⟩ := returned run
  unfold weights.counts.evaluate_loop.body at head
  dsimp only at head
  split at head
  next room =>
    unfold layout.LOOKUPS at room
    change k.val < 4 at room
    obtain ⟨t, ht, head⟩ := returned head
    obtain ⟨b, hb, head⟩ := returned head
    obtain ⟨start, startAt, head⟩ := returned head
    obtain ⟨res, hr, head⟩ := returned head
    cases res with
    | Err err =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual, Bind.bind, bind_ok] at head
      cases Result.ok.injEq.mp head
      cases Result.ok.injEq.mp tail
    | Ok sum =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at head
      obtain ⟨psi, hp, head⟩ := returned head
      simp only [coordinate_projection, bind_ok] at head
      obtain ⟨p, prod, head⟩ := returned head
      obtain ⟨a, add, head⟩ := returned head
      simp only [lift, bind_ok] at head
      cases Result.ok.injEq.mp head
      have next := sliceNextIndex ch.psi.to_slice k (by simpa [Array.to_slice, Slice.from_val] using room)
      have dec : 4 - (k.wrapping_add 1#usize).val < 4 - k.val := by omega
      obtain ⟨tailValue, tailPoles⟩ := fold s bound lam ch rho ws a _ (by omega) tail
      have spec := startValue hb startAt
      obtain ⟨weight, poles⟩ := lookup spec.1 hr
      simp only [alloc.vec.Vec.deref, Slice.from_val] at weight
      have denominator (v : ℕ) : ClaimRows.lane start - (v : F) =
          TerminalFactors.tau ch.taus.val k.val - Verifier.tableValue (F := F) bound.val v := by
        simp only [spec.2, TerminalFactors.tau, TerminalFactors.arrayRead _ k room ht, Option.map_some, Option.getD_some,
          Verifier.tableValue]
        ring
      have factor : decodeNative psi * decode sum = term ch ws.val bound.val k.val := by
        rw [weight, term]
        simp only [TerminalFactors.ext, TerminalFactors.arrayRead _ k room hp, Option.map_some, Option.getD_some,
          denominator, atWeight]
      rw [next, Finset.sum_range_succ (n := k.val), decode_word_add add, decode_word_mul prod] at tailValue
      change decodeNative out = _ * ((decode acc + (decodeNative psi * decode sum) + _) - _) at tailValue
      rw [factor] at tailValue
      refine ⟨tailValue.trans (by ring), ?_⟩
      intro j ge v hv
      by_cases ix : j.val = k.val
      · rw [ix]
        apply sub_ne_zero.mp
        rw [← denominator v]
        exact poles v (by simpa only [alloc.vec.Vec.deref, Slice.from_val] using hv)
      · exact tailPoles j (by omega) v hv
  next stop =>
    unfold layout.LOOKUPS at stop
    change ¬k.val < 4 at stop
    obtain ⟨sel, took, head⟩ := returned head
    simp only [coordinate_projection, bind_ok] at head
    obtain ⟨_, scale, head⟩ := returned head
    obtain ⟨_, scaled, head⟩ := returned head
    obtain ⟨_, neg, head⟩ := returned head
    obtain ⟨_, convert, head⟩ := returned head
    cases Result.ok.injEq.mp head
    cases core.result.Result.Ok.inj (Result.ok.injEq.mp tail)
    constructor
    · rw [decode_coordinate convert, decode_word_sub neg, decode_word_mul scaled, decode_word_mul scale]
      rw [show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl]
      change 0 - decodeNative sel * decodeNative lam * decode acc = _
      rw [TerminalFactors.selector took, show k.val = 4 by omega]
      change 0 - (TerminalLayout.slice s).selector _ * decodeNative lam * decode acc = _
      ring
    · intro j ge
      omega
termination_by 4 - k.val
decreasing_by exact dec

private theorem transpose (n : ℕ) (w : ℕ → K) (p : Fin 4 → K) (a : Fin 4 → ℕ → K) (sel lam : K) :
    -(sel * lam) * (∑ k, p k * ∑ v ∈ Finset.range n, w v * a k v) =
      sel * ∑ v ∈ Finset.range n, w v * (-(lam * ∑ k, p k * a k v)) := by
  have swap : (∑ k, p k * ∑ v ∈ Finset.range n, w v * a k v) =
      ∑ v ∈ Finset.range n, w v * ∑ k, p k * a k v := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun k _ => ?_
    ring
  rw [swap, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun v _ => ?_
  ring

private theorem size (b : U64) (small : b.val ≤ 32767) :
    (Usize.wrapping_add (Usize.wrapping_mul 2#usize (UScalar.cast .Usize b)) 1#usize).val = 2 * b.val + 1 := by
  have room : 65535 < UScalar.size .Usize := by
    rw [UScalar.size_def, UScalarTy.Usize_numBits_eq]
    rcases System.Platform.numBits_eq with bits | bits <;> rw [bits] <;> decide
  rw [Usize.wrapping_add_val_eq, Usize.wrapping_mul_val_eq, UScalar.cast_val_eq,
    show (2#usize).val = 2 by rfl, show (1#usize).val = 1 by rfl, ← UScalar.size_def,
    Nat.mod_eq_of_lt (by omega : b.val < UScalar.size .Usize),
    Nat.mod_eq_of_lt (by omega : 2 * b.val < UScalar.size .Usize),
    Nat.mod_eq_of_lt (by omega)]

theorem checked {s : layout.CellSlice} {bound : U64} {lam : Coord} {ch : weights.Challenges} {rho : Slice Coord} {out : Coord}
    (run : weights.closed_counts s bound lam ch rho = .ok (.Ok out)) :
    decodeNative out = TerminalClosed.tableAt ch (rho.val.map decodeNative) (decodeNative lam) bound s ∧
      ∀ k : Fin 4, ∀ v < 2 * bound.val + 1, TerminalFactors.tau ch.taus.val k.val ≠
        Verifier.tableValue (F := F) bound.val v := by
  unfold weights.closed_counts weights.counts.evaluate at run
  simp only [lift, bind_ok] at run
  obtain ⟨max, bounded, run⟩ := returned run
  have limit := U64.div_spec (core.convert.num.FromU64U16.from core.num.U16.MAX) (y := 2#u64) (by decide)
  rw [bounded, WP.spec_ok] at limit
  have mx : max.val = 32767 := limit.trans (by decide)
  split at run
  · cases Result.ok.injEq.mp run
  rename_i small
  change ¬bound.val > max.val at small
  have bnd : bound.val ≤ 32767 := by omega
  let n := Usize.wrapping_add (Usize.wrapping_mul 2#usize (UScalar.cast .Usize bound)) 1#usize
  have num : n.val = 2*bound.val+1 := size bound bnd
  obtain ⟨low, cut, run⟩ := returned run
  obtain ⟨ws, filled, run⟩ := returned run
  obtain ⟨_, checked, run⟩ := returned run
  have same : ws.len = n := by
    unfold massert at checked
    split at checked
    next eq => exact eq
    next => exact (fail_not_ok checked).elim
  have len : ws.val.length = n.val := congrArg UScalar.val same
  have eqs := equalities filled rfl len
  change ws.val.map decode = (List.range n.val).map (Lib.eqAt (low.val.map decodeNative)) at eqs
  have pt := TerminalKey.takePoint (p := rho) (s := low) (n := s.vars) cut
  have weights (v : ℕ) (below : v < n.val) : atWeight ws.val v = Lib.eqAt ((rho.val.map decodeNative).take s.vars.val) v := by
    have ew := congrArg (fun xs : List K => xs[v]?) eqs
    simp only [List.getElem?_map, List.getElem?_range below, Option.map_some] at ew
    simp only [atWeight, ew, Option.getD_some, pt, List.map_take]
  obtain ⟨result, poles⟩ := fold s bound lam ch rho ws akita.requests.Word.ZERO 0#usize (by decide) run
  simp only [show decode akita.requests.Word.ZERO = 0 by unfold akita.requests.Word.ZERO; rfl,
    show (0#usize).val = 0 by rfl, Finset.range_zero, Finset.sum_empty, sub_zero, zero_add] at result
  refine ⟨?_, fun k v hv => poles k (Nat.zero_le _) v (by rw [len, num]; exact hv)⟩
  rw [result, ← Fin.sum_univ_eq_sum_range]
  unfold term TerminalClosed.tableAt
  rw [len, num, transpose]
  apply congrArg (_ * ·)
  refine Finset.sum_congr rfl fun v hv => ?_
  have w : atWeight ws.val v = Lib.eqAt ((rho.val.map decodeNative).take s.vars.val) v :=
    weights v (by rw [num]; exact Finset.mem_range.mp hv)
  rw [w]

open Lean Elab Command in
run_cmd do
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let axioms ← liftCoreM <| collectAxioms ``checked
  let extra := axioms.toList.filter (!allowed.contains ·)
  unless extra.isEmpty do throwError m!"Unexpected assumptions in closed_counts: {extra}"

end Nightstream.TerminalCounts
