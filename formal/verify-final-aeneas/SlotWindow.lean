import SlotCells
import SlotEvaluation

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open scoped Production

noncomputable section
namespace Nightstream.SlotEvaluation

def Represents (rows : List Row) (f : ℕ → ℕ → K) : Prop :=
  ∀ t r, rows[t]? = some r → ∀ h x, r.val[h]? = some x →
    canonicalCoordinate x ∧ decodeNative x = f t h

private def phase (base : ℕ → ℕ → K) (form : Row) (p : U64) (k done t h : ℕ) : K :=
  if h < done ∧ (k+h)/64 = t then
    base t h + PerClaimTarget.extAt form.val ((k+h)%64) * algebraMap F K (ClaimRows.lane p)
  else base t h

private theorem readArray {T : Type} {a : Array T 64#usize} {i : Usize} {x : T}
    (ok : a.index_usize i = .ok x) : a.val[i.val]? = some x := by
  unfold Array.index_usize at ok
  cases h : a.val[i.val]? <;> simp_all

private theorem updateRep (w : Slice Row) (f : ℕ → ℕ → K) (good : Represents w.val f)
    (t l : Usize) (r : Row) (x : ClaimRows.Coord) (was : w.val[t.val]? = some r)
    (hl : l.val < 64) (valid : canonicalCoordinate x) :
    Represents (w.set t (r.set l x)).val
      (fun u h => if t.val = u ∧ l.val = h then decodeNative x else f u h) := by
  intro u row here h v lane
  rw [Slice.set_val_eq] at here
  by_cases tu : t.val = u
  · subst u
    rw [List.getElem?_set_self (List.getElem?_eq_some_iff.mp was).1] at here
    cases Option.some.inj here
    rw [Array.set_val_eq] at lane
    by_cases lh : l.val = h
    · subst h
      rw [List.getElem?_set_self (by rw [r.property]; exact hl)] at lane
      cases Option.some.inj lane
      simpa using valid
    · rw [List.getElem?_set_ne lh] at lane
      simpa [lh] using good _ _ was _ _ lane
  · rw [List.getElem?_set_ne tu] at here
    simpa [tu] using good _ _ here _ _ lane

private theorem advanceTail (form : Row) (p : U64) (k lane : Usize) (base : ℕ → ℕ → K)
    (initial out : Slice Row) (limit : k.val ≤ 255) (le : lane.val ≤ 64)
    (good : Represents initial.val (phase base form p k.val lane.val))
    (run : weights.advance_window_loop initial form p k lane = .ok out) :
    out.val.length = initial.val.length ∧ Represents out.val (phase base form p k.val 64) := by
  unfold weights.advance_window_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold weights.advance_window_loop.body at step
  dsimp only at step
  split at step
  next inside =>
    have d : neo_math.ring.D = 64#usize := by unfold neo_math.ring.D; rfl
    have hl : lane.val < 64 := by change lane.val < neo_math.ring.D.val at inside; rwa [d] at inside
    have cn : (k.wrapping_add lane).val = k.val + lane.val := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      have h := (319#usize).hSize
      change 319 < _ at h
      omega
    simp only [lift, bind_ok] at step
    obtain ⟨t, div, step⟩ := returned step
    obtain ⟨r, getR, step⟩ := returned step
    obtain ⟨v, getV, step⟩ := returned step
    obtain ⟨j, rem, step⟩ := returned step
    obtain ⟨b, getB, step⟩ := returned step
    obtain ⟨x, put, step⟩ := returned step
    obtain ⟨⟨r', back⟩, borrow, step⟩ := returned step
    obtain ⟨upd, changeCell, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have nz : neo_math.ring.D.val ≠ 0 := by rw [d]; decide
    have hd := Usize.div_spec (k.wrapping_add lane) (y := neo_math.ring.D) nz
    have hm := Usize.rem_spec (k.wrapping_add lane) (y := neo_math.ring.D) nz
    rw [div, WP.spec_ok, cn, d] at hd
    rw [rem, WP.spec_ok, cn, d] at hm
    change t.val = (k.val + lane.val) / 64 at hd
    change j.val = (k.val + lane.val) % 64 at hm
    unfold Slice.index_mut_usize at borrow
    obtain ⟨z, zr, borrow⟩ := returned borrow
    rw [getR, Result.ok.injEq] at zr
    subst z
    rw [Result.ok.injEq, Prod.mk.injEq] at borrow
    obtain ⟨rfl, rfl⟩ := borrow
    have eu := Array.update_spec r lane x (by simpa using hl)
    rw [changeCell, WP.spec_ok] at eu
    subst upd
    have hr := MatrixDispatch.readSlice getR
    have hv := readArray getV
    have hb := readArray getB
    obtain ⟨valid, prev⟩ := good _ _ hr _ _ hv
    obtain ⟨cx, next⟩ := extend valid put
    have g := updateRep initial _ good t lane r x hr hl cx
    have inc : (lane.wrapping_add 1#usize).val = lane.val + 1 := by
      rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
      · rfl
      · have h := (65#usize).hSize; change 65 < _ at h; change lane.val + 1 < _; omega
    have gen : Represents (initial.set t (r.set lane x)).val
        (phase base form p k.val (lane.wrapping_add 1#usize).val) := by
      intro u z hz h y hy
      obtain ⟨cy, hy'⟩ := g _ _ hz _ _ hy
      refine ⟨cy, ?_⟩
      rw [hy', inc, hd]
      unfold phase at prev ⊢
      rw [hd] at prev
      dsimp only
      by_cases hit : (k.val + lane.val) / 64 = u ∧ lane.val = h
      · obtain ⟨rfl,rfl⟩ := hit
        rw [next, prev, ← hm, PerClaimTarget.extAt, hb]
        simp
      · rw [ite_eq_right hit]
        by_cases keep : h < lane.val ∧ (k.val + h)/64 = u
        · rw [ite_eq_left keep, ite_eq_left ⟨by omega, keep.2⟩]
        · have miss : ¬(h < lane.val + 1 ∧ (k.val+h)/64 = u) := by
            intro ⟨h1, h2⟩
            have eq : h = lane.val := by by_contra ne; exact keep ⟨by omega,h2⟩
            subst h
            exact hit ⟨h2,rfl⟩
          rw [ite_eq_right keep, ite_eq_right miss]
    obtain ⟨len, close⟩ := advanceTail form p k (lane.wrapping_add 1#usize) base
      _ _ limit (by rw [inc]; omega) gen tail
    exact ⟨by simpa [Slice.set_val_eq] using len, close⟩
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬lane.val < neo_math.ring.D.val at stop
    have exit : lane.val = 64 := by unfold neo_math.ring.D at stop; change ¬lane.val < 64 at stop; omega
    exact ⟨rfl, exit ▸ good⟩
termination_by 64 - lane.val
decreasing_by rw [inc]; omega

def rowCount : ℕ → ℕ
  | 0 => 0
  | k+1 => (k+63)/64+1

def ideal (form : Row) (ratio : F) (k t h : ℕ) : K :=
  Verifier.window 64 ratio (PerClaimTarget.extAt form.val) k t h

theorem outside (form : Row) (ratio : F) {k t h : ℕ} (far : rowCount k ≤ t) (lane : h < 64) :
    ideal form ratio k t h = 0 := by
  unfold ideal
  rw [Verifier.window_eq]
  apply Finset.sum_eq_zero
  intro j hj
  have room := Finset.mem_range.mp hj
  cases k with
  | zero => omega
  | succ k =>
    simp only [rowCount] at far
    rw [ite_eq_right (by omega : (h+j)/64 ≠ t)]

private def zero : ClaimRows.Coord := ⟨Array.repeat 2#usize 0#u64, ()⟩

private theorem appendRow {f : ℕ → ℕ → K} {rs : List Row} {r : Row} (good : Represents rs f)
    (last : ∀ h x, r.val[h]? = some x → canonicalCoordinate x ∧ decodeNative x = f rs.length h) :
    Represents (rs ++ [r]) f := by
  intro t y yr h x hx
  by_cases room : t < rs.length
  · rw [List.getElem?_append_left room] at yr
    exact good _ _ yr _ _ hx
  · have b := (List.getElem?_eq_some_iff.mp yr).1
    simp only [List.length_append, List.length_cons, List.length_nil] at b
    have eq : t = rs.length := by omega
    subst t
    simp at yr
    subst y
    exact last _ _ hx

private theorem padTail (previous : Slice Row) (count : Usize) (w out : Window) (form : Row) (ratio : F) (k : ℕ)
    (sized : previous.val.length = rowCount k) (good : Represents previous.val (ideal form ratio k))
    (le : w.val.length ≤ count.val) (kept : Represents w.val (ideal form ratio k))
    (ok : weights.next_window_loop previous count w = .ok out) :
    out.val.length = count.val ∧ Represents out.val (ideal form ratio k) := by
  unfold weights.next_window_loop loop at ok
  obtain ⟨_, step, tail⟩ := returned ok
  unfold weights.next_window_loop.body at step
  dsimp only at step
  split at step
  next room =>
    change w.val.length < count.val at room
    obtain ⟨row, rowOk, step⟩ := returned step
    obtain ⟨next, push, step⟩ := returned step
    cases Result.ok.injEq.mp step
    have app := pushValue push
    have rowGood : ∀ h x, row.val[h]? = some x →
        canonicalCoordinate x ∧ decodeNative x = ideal form ratio k w.val.length h := by
      split at rowOk
      next => exact good _ _ (MatrixDispatch.readSlice rowOk)
      next far =>
        change ¬ w.val.length < previous.val.length at far
        obtain ⟨f, getF, rowOk⟩ := returned rowOk
        obtain ⟨v, getV, rowOk⟩ := returned rowOk
        have fz : neo_math.field.Fq.new 0#u64 = .ok 0#u64 := by
          unfold neo_math.field.Fq.new neo_math.field.Q neo_params.nightstream_p64_k14.Q
          rw [ite_eq_right (by decide)]
        rw [fz, Result.ok.injEq] at getF
        subst f
        unfold p3_field.extension.binomial_extension.BinomialExtensionField.new at getV
        simp only [massert, show 2#usize > 1#usize by decide, ↓reduceIte, bind_ok] at getV
        cases Result.ok.injEq.mp getV
        cases Result.ok.injEq.mp rowOk
        intro h x hx
        rw [Array.repeat_val] at hx
        have hl := (List.getElem?_eq_some_iff.mp hx).1
        simp only [List.length_replicate] at hl
        rw [List.getElem?_replicate_of_lt hl] at hx
        cases Option.some.inj hx
        rw [outside _ _ (by omega) hl]
        exact ⟨⟨by decide, by decide⟩, rfl⟩
    apply padTail _ _ next _ _ _ _ sized good _ _ tail
    · rw [app]; simp; omega
    · rw [app]; exact appendRow kept rowGood
  next stop =>
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    change ¬w.val.length < count.val at stop
    exact ⟨by omega, kept⟩
termination_by count.val - w.val.length
decreasing_by rw [app]; simp; omega

def correctWindow (form : Row) (ratio : F) (k : ℕ) (w : Window) : Prop :=
  w.val.length = rowCount k ∧ Represents w.val (ideal form ratio k)

theorem nextWindow {form : Row} {ratio : F} {k : Usize} {previous out : Window} {p : U64}
    (limit : k.val < 255) (power : ClaimRows.lane p = ratio ^ k.val)
    (prev : correctWindow form ratio k.val previous)
    (ok : weights.next_window previous.slice form p k = .ok out) :
    correctWindow form ratio (k.val+1) out := by
  unfold weights.next_window at ok
  obtain ⟨ceil, div, ok⟩ := returned ok
  simp only [lift, bind_ok] at ok
  obtain ⟨padded, fill, ok⟩ := returned ok
  obtain ⟨newRows, advance, ok⟩ := returned ok
  cases Result.ok.injEq.mp ok
  have d : neo_math.ring.D = 64#usize := by unfold neo_math.ring.D; rfl
  have dc := UScalar.div_ceil.spec k neo_math.ring.D (by rw [d]; decide)
  change UScalar.div_ceil k neo_math.ring.D = .ok ceil at div
  rw [div, WP.spec_ok, d, Nat.ceilDiv_eq_add_pred_div] at dc
  change ceil.val = (k.val + 64 - 1)/64 at dc
  have count : (ceil.wrapping_add 1#usize).val = rowCount (k.val+1) := by
    rw [Usize.wrapping_add_val_eq, Nat.mod_eq_of_lt]
    · simp only [rowCount, dc, show (1#usize).val = 1 by decide]
      omega
    · have lim := (7#usize).hSize; change 7 < _ at lim; change ceil.val + 1 < _; omega
  obtain ⟨len, table⟩ := padTail previous.slice _ _ padded form ratio k.val prev.1 prev.2
    (Nat.zero_le _) (by intro t r read; simp [alloc.vec.Vec.with_capacity] at read) fill
  unfold weights.advance_window at advance
  have start : Represents padded.val (phase (ideal form ratio k.val) form p k.val 0) := by
    intro t r get h x val
    simpa only [phase, Nat.not_lt_zero, false_and, ↓reduceIte] using table t r get h x val
  obtain ⟨size, set⟩ := advanceTail form p k 0#usize (ideal form ratio k.val)
    padded.slice newRows (by omega) (by decide) start advance
  refine ⟨size.trans (len.trans count), ?_⟩
  intro t r get h v val
  obtain ⟨c, data⟩ := set _ _ get _ _ val
  refine ⟨c, ?_⟩
  have hl := (List.getElem?_eq_some_iff.mp val).1
  rw [r.property] at hl
  change h < 64 at hl
  rw [data]
  simp only [phase, hl, true_and, power, ideal, Verifier.window, Nat.add_comm k.val h]
  split <;> simp_all

#print axioms nextWindow
end Nightstream.SlotEvaluation
