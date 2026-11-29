import PackageChunks
import SlotDispatch

open Aeneas Aeneas.Std Result nightstream ns_compress CompressionTrace
open NightstreamFPrime.Spec NightstreamFPrime.Spec.Compression
open NightstreamFPrime.Export.BoundedDepth.OpeningRequestsRust
open Finset
open scoped Production

noncomputable section
namespace Nightstream.MatrixDelivery

abbrev W := akita.requests.Word

inductive Tree (leaf : Usize → W → Prop) (initial : W → Prop) (merge : W → W → W → Prop) :
    List ℕ → W → Prop where
  | empty {w} : initial w → Tree leaf initial merge [] w
  | item {j w} : leaf j w → Tree leaf initial merge [j.val] w
  | joined {xs ys a b w} : Tree leaf initial merge xs a → Tree leaf initial merge ys b →
      merge a b w → Tree leaf initial merge (xs ++ ys) w

def Reduce : Prop :=
  ∀ {A B C : Type} (visit : core.ops.function.Fn A Usize W) (zero : core.ops.function.Fn B Unit W)
    (add : core.ops.function.Fn C (W × W) W) n a b c value,
    weights.matrix.map_reduce visit zero add n a b c = .ok value →
    ∃ indices, indices.Perm (List.range n.val) ∧
      Tree (fun j w => visit.call a j = .ok w) (fun w => zero.call b () = .ok w)
        (fun x y w => add.call c (x,y) = .ok w) indices value

private theorem reducePrefix {A C : Type} (visit : core.ops.function.Fn A Usize W)
    (add : core.ops.function.Fn C (W × W) W) (n : Usize) (a : A) (c : C) (initial : W → Prop)
    (acc : W) (i : Usize) (out : W) (bound : i.val ≤ n.val)
    (earlier : Tree (fun j w => visit.call a j = .ok w) initial
      (fun x y w => add.call c (x,y) = .ok w) (List.range i.val) acc)
    (run : weights.matrix.map_reduce_loop visit add n a c acc i = .ok out) :
    Tree (fun j w => visit.call a j = .ok w) initial
      (fun x y w => add.call c (x,y) = .ok w) (List.range n.val) out := by
  unfold weights.matrix.map_reduce_loop loop at run
  obtain ⟨_, step, tail⟩ := returned run
  unfold weights.matrix.map_reduce_loop.body at step
  dsimp only at step
  split at step
  next active =>
    change i.val < n.val at active
    obtain ⟨v, read, step⟩ := returned step
    obtain ⟨next, merged, step⟩ := returned step
    simp only [lift, bind_ok] at step
    cases Result.ok.injEq.mp step
    have advance : (i.wrapping_add 1#usize).val = i.val + 1 := by
      rw [Usize.wrapping_add_val_eq]
      exact Nat.mod_eq_of_lt (lt_of_le_of_lt active n.hSize)
    apply reducePrefix visit add n a c initial next _ out (by rw [advance]; omega) _ tail
    rw [advance, List.range_succ]
    exact .joined earlier (.item read) merged
  next stopped =>
    change ¬ i.val < n.val at stopped
    cases Result.ok.injEq.mp step
    cases Result.ok.injEq.mp tail
    simpa only [show i.val = n.val by omega] using earlier
termination_by n.val - i.val
decreasing_by omega

theorem orderedReduce {A B C : Type} (visit : core.ops.function.Fn A Usize W)
    (zero : core.ops.function.Fn B Unit W) (add : core.ops.function.Fn C (W × W) W)
    (n : Usize) (a : A) (b : B) (c : C) (out : W)
    (run : weights.matrix.map_reduce visit zero add n a b c = .ok out) :
    Tree (fun j w => visit.call a j = .ok w) (fun w => zero.call b () = .ok w)
      (fun x y w => add.call c (x,y) = .ok w) (List.range n.val) out := by
  unfold weights.matrix.map_reduce at run
  obtain ⟨acc, init, looped⟩ := returned run
  exact reducePrefix visit add n a c _ acc 0#usize out (Nat.zero_le _) (.empty init) looped

theorem completeReduce : Reduce := by
  intro A B C visit zero add n a b c out run
  exact ⟨List.range n.val, .refl _, orderedReduce visit zero add n a b c out run⟩

def Collect : Prop :=
  ∀ {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord) starts widths arg out,
    weights.map_slots op starts widths arg = .ok out → ∀ (i : ℕ) v, out.val[i]? = some v →
      ∃ start width, starts.val[i]? = some start ∧ widths.val[i]? = some width ∧ op.call arg (start,width) = .ok v

def CompleteCollect : Prop :=
  ∀ {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord) starts widths arg out,
    weights.map_slots op starts widths arg = .ok out →
      List.Forall₂ (fun pair v => op.call arg pair = .ok v) (starts.val.zip widths.val) out.val

private theorem collectSlots {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord)
    (s : Slice U32) (w : Slice U8) (a : A) (n : Usize) (acc out : alloc.vec.Vec ClaimRows.Coord)
    (size : n.val = (s.val.zip w.val).length)
    (h : weights.map_slots_loop op s w a n acc = .ok out) :
    ∃ tail, out.val = acc.val ++ tail ∧
      List.Forall₂ (fun p t => op.call a p = .ok t) ((s.val.zip w.val).drop acc.val.length) tail := by
  unfold weights.map_slots_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold weights.map_slots_loop.body at body
  dsimp only at body
  split at body
  next active =>
    change acc.val.length < n.val at active
    have inside : acc.val.length < (s.val.zip w.val).length := size ▸ active
    obtain ⟨ls, lw⟩ := Nat.lt_min.mp (List.length_zip ▸ inside)
    obtain ⟨start, hs, body⟩ := returned body
    obtain ⟨width, hw, body⟩ := returned body
    obtain ⟨v, call, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have is := Slice.index_usize_spec s acc.len ls
    have iw := Slice.index_usize_spec w acc.len lw
    rw [hs, WP.spec_ok] at is
    rw [hw, WP.spec_ok] at iw
    change start = s.val[acc.val.length] at is
    change width = w.val[acc.val.length] at iw
    have add := pushValue push
    have progress : next.val.length = acc.val.length + 1 := by simp [add]
    obtain ⟨tail, eq, others⟩ := collectSlots op s w a n next out size go
    rw [progress] at others
    refine ⟨v :: tail, by simp [eq, add], ?_⟩
    rw [List.drop_eq_getElem_cons inside]
    exact .cons (by simpa [List.getElem_zip, is, iw] using call) others
  next stopped =>
    change ¬ acc.val.length < n.val at stopped
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    exact ⟨[], by simp, by simp [List.drop_eq_nil_of_le (by omega : (s.val.zip w.val).length ≤ acc.val.length)]⟩
termination_by n.val - acc.val.length
decreasing_by omega

theorem completeCollect : CompleteCollect := by
  intro A op s w a out h
  unfold weights.map_slots at h
  simp only [lift, bind_ok] at h
  have minVal (x y : Usize) : (core.cmp.impls.OrdUsize.min x y).val = min x.val y.val := by
    simp [core.cmp.impls.OrdUsize.min]
    split <;> simp_all
    omega
  obtain ⟨tail, eq, others⟩ := collectSlots op s w a _ _ out (by rw [minVal, List.length_zip]; rfl) h
  simpa [eq, alloc.vec.Vec.with_capacity] using others

theorem completeCollect_iff : CompleteCollect ↔ Collect ∧
    (∀ {A : Type} (op : core.ops.function.Fn A (U32 × U8) ClaimRows.Coord) starts widths arg out,
      weights.map_slots op starts widths arg = .ok out →
        out.val.length = min starts.val.length widths.val.length) := by
  constructor
  · intro complete
    constructor
    · intro A op starts widths arg out run i v read
      have paired := complete op starts widths arg out run
      obtain ⟨bound, hv⟩ := List.getElem?_eq_some_iff.mp read
      have within : i < (starts.val.zip widths.val).length := paired.length_eq.symm ▸ bound
      obtain ⟨left, right⟩ := Nat.lt_min.mp (List.length_zip ▸ within)
      refine ⟨starts.val[i], widths.val[i], List.getElem?_eq_getElem left, List.getElem?_eq_getElem right, ?_⟩
      simpa only [List.get_eq_getElem, List.getElem_zip, hv] using paired.get within bound
    · intro A op starts widths arg out run
      simpa only [List.length_zip] using (complete op starts widths arg out run).length_eq.symm
  · rintro ⟨reads, size⟩ A op starts widths arg out run
    apply List.forall₂_of_length_eq_of_get (by simpa only [List.length_zip] using (size op starts widths arg out run).symm)
    intro i within bound
    obtain ⟨start, width, hs, hw, call⟩ := reads op starts widths arg out run i _ (List.getElem?_eq_getElem bound)
    obtain ⟨left, eqL⟩ := List.getElem?_eq_some_iff.mp hs
    obtain ⟨right, eqR⟩ := List.getElem?_eq_some_iff.mp hw
    simpa only [List.get_eq_getElem, List.getElem_zip, eqL, eqR] using call

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``completeCollect_iff
  let proof ← liftCoreM <| collectAxioms ``completeCollect
  let rows ← liftCoreM <| collectAxioms ``completeReduce
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let extra := (deps.toList ++ proof.toList ++ rows.toList).filter (fun d => !allowed.contains d)
  unless extra.isEmpty do throwError "Unexpected matrix delivery assumptions: {extra}"

private theorem treeSum {leaf initial merge} {xs : List ℕ} {w : W}
    (tree : Tree leaf initial merge xs w) (f : ℕ → K)
    (items : ∀ (j : Usize) v, j.val ∈ xs → leaf j v → decode v = f j.val)
    (zero : ∀ v, initial v → decode v = 0)
    (add : ∀ x y v, merge x y v → decode v = decode x + decode y) :
    decode w = (xs.map f).sum := by
  induction tree with
  | empty hz => simpa using zero _ hz
  | item h => simpa using items _ _ (by simp) h
  | joined t₁ t₂ merged ih₁ ih₂ =>
    rw [add _ _ _ merged, ih₁ (fun j v mem => items j v (List.mem_append_left _ mem)),
      ih₂ (fun j v mem => items j v (List.mem_append_right _ mem)), List.map_append, List.sum_append]

theorem fromChunks {s c ch form terms out g slot} (w : MatrixKernel.Inputs s c ch form terms out)
    (checked : MatrixStorage.Chunks w g slot) :
    decodeNative out = ∑ i ∈ range w.rows.shape.rows.val, MatrixStorage.sourceRow w g slot i := by
  obtain ⟨n,result,number,run,project,each,cover⟩ := checked
  have tree := orderedReduce _ _ _ _ _ _ _ _ run
  let f (j : ℕ) := ∑ i ∈ Ico (min w.rows.shape.rows.val (j*4096))
    (min w.rows.shape.rows.val ((j+1)*4096)), MatrixStorage.sourceRow w g slot i
  have leaf (j : Usize) word (member : j.val ∈ List.range n.val) (done : MatrixStorage.visit.call (w.rows.shape.rows, w.rowWeights, w.rows, w.omega, w.slots.deref) j = .ok word) :
      decode word = f j.val := by
    have inside := List.mem_range.mp member
    have info := core.num.Usize.div_ceil.spec_bounds w.rows.shape.rows 4096#usize (by decide)
    rw [number, WP.spec_ok] at info
    change _ ≤ n.val * 4096 ∧ n.val * 4096 < w.rows.shape.rows.val + 4096 at info
    have first : j.val * 4096 ≤ w.rows.shape.rows.val := by omega
    simpa only [f, min_eq_right first] using each j word inside done
  have total := treeSum tree f leaf (fun _ h => MatrixChunk.initial_word h) (fun _ _ _ h => MatrixChunk.merge_words h)
  rw [project, total]
  rw [← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
  exact cover

def SlotInputs {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out) (rho : List K) : Prop :=
  w.blockWeights.val.length = w.rows.shape.columns.val / 64 ∧
  (∀ j < w.blockWeights.val.length, PerClaimTarget.extAt w.blockWeights.val j = Lib.eqAt (c.point.val.map decodeNative) j) ∧
  ∀ j < 64, PerClaimTarget.extAt w.laneWeights.val j =
    Algebra.conjugate 64 (Algebra.lanes 64 (decodeNative ch.delta) (Lib.eqAt (rho.take 6))) j

private theorem windowCongr (ratio : F) {a b : ℕ → K} (eq : ∀ h < 64, a h = b h) (n t h : ℕ) :
    Verifier.window 64 ratio a n t h = Verifier.window 64 ratio b n t h := by
  induction n with
  | zero => rfl
  | succ k ih => simp only [Verifier.window, ih, eq _ (Nat.mod_lt _ (by decide))]

theorem slotReads {s c ch form terms out rho} (w : MatrixKernel.Inputs s c ch form terms out)
    (inputs : SlotInputs w rho) :
    ∀ (i : ℕ) v, w.slots.val[i]? = some v →
      decodeNative v = MatrixDispatch.idealSlot (PhysicalRows.matrix w.rows) (decodeNative ch.delta) rho
        (c.point.val.map decodeNative) i := by
  obtain ⟨tables, _, mapped, ideal⟩ := SlotEvaluation.dispatch w
  intro i v hv
  obtain ⟨start,width,located,sized,hit⟩ := (completeCollect_iff.mp completeCollect).1 _ _ _ _ _ mapped i v hv
  obtain ⟨blocks, values, lanes⟩ := inputs
  rw [ideal values _ _ _ _ located sized hit, blocks]
  unfold MatrixDispatch.idealSlot Verifier.slotValue
  apply sum_congr rfl
  intro j _
  rw [windowCongr _ lanes]
  rfl

theorem group {s c ch form terms out} (w : MatrixKernel.Inputs s c ch form terms out)
    (g : MatrixDispatch.Batch) (rho : List K) (inputs : SlotInputs w rho) (width : w.omega.val.length = 4)
    (weight : ∀ j v, weights.RowWeights.at w.rowWeights j = .ok v →
      decodeNative v = Verifier.rowWeight g.2 j.val)
    (fits : ∀ j : Usize, j.val < w.rows.shape.rows.val →
      w.rows.shape.matrices.val * j.val + w.omega.val.length ≤ UScalar.size .Usize) :
    decodeNative out = ∑ i ∈ range w.rows.shape.rows.val, Verifier.rowWeight g.2 i *
      MatrixDispatch.matrixRow (PhysicalRows.matrix w.rows) (decodeNative ch.omega) (decodeNative ch.delta)
        rho (c.point.val.map decodeNative) i := by
  let slot := MatrixDispatch.idealSlot (PhysicalRows.matrix w.rows) (decodeNative ch.delta) rho (c.point.val.map decodeNative)
  apply fromChunks (slot := slot) w
  apply MatrixStorage.chunks w g slot width weight
  intro j v bound run
  have project : ∀ (i : ℕ) a, w.slots.deref.val[i]? = some a → decodeNative a = slot i := by
    simpa only [alloc.vec.Vec.deref, Slice.from_val, slot] using slotReads w inputs
  simpa only [width] using PhysicalRows.weightedRowReads w.rows j w.omega w.slots.deref v
    slot project (by omega) (fits j bound) run

end Nightstream.MatrixDelivery
