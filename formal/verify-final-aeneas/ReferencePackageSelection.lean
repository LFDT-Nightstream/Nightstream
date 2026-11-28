import CompilePackages
import SourceResult

open Aeneas Aeneas.Std Result compiler_packages nightstream_fprime bounded_depth CompressionTrace

namespace Nightstream.ReferencePackage

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

theorem okBind {α β : Type} {x : Result (core.result.Result α package.PackageError)}
    {k : core.result.Result α package.PackageError → Result (core.result.Result β package.PackageError)}
    {b : β} (h : (x >>= k) = .ok (.Ok b))
    (onError : ∀ e, k (.Err e) = .ok (.Err e)) :
    ∃ a, x = .ok (.Ok a) ∧ k (.Ok a) = .ok (.Ok b) := by
  obtain ⟨r, hx, hk⟩ := returned h
  cases r with
  | Ok a => exact ⟨a, hx, hk⟩
  | Err e => rw [onError] at hk; cases Result.ok.injEq.mp hk

theorem loaded {light refresh : Slice U8} {pinned : Array U64 4#usize} {out : BoundedDepthPackages}
    (h : load_pinned_bounded_depth_packages light refresh pinned = .ok (.Ok out)) :
    out.identity = pinned ∧ out.light.circuit = 0#usize ∧ out.refresh.circuit = 1#usize ∧
    ∃ l r, atoms.parse light = .ok (.Ok l) ∧ atoms.parse refresh = .ok (.Ok r) ∧
      StepPackage.decode l = .ok (.Ok out.light) ∧ StepPackage.decode r = .ok (.Ok out.refresh) := by
  unfold load_pinned_bounded_depth_packages at h
  obtain ⟨⟨pair, left, right⟩, readPair, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  cases Result.ok.injEq.mp h
  unfold decode_pair at readPair
  obtain ⟨l, readLight, readPair⟩ := okBind readPair (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at readPair
  obtain ⟨r, readRefresh, readPair⟩ := okBind readPair (by intro e; simp)
  simp only [bind_ok] at readPair
  obtain ⟨p, decodeLight, readPair⟩ := okBind readPair (by intro e; simp)
  simp only [bind_ok] at readPair
  obtain ⟨q, decodeRefresh, readPair⟩ := okBind readPair (by intro e; simp)
  simp only [bind_ok] at readPair
  split at readPair
  · obtain ⟨_, _, readPair⟩ := returned readPair
    cases Result.ok.injEq.mp readPair
  rename_i lightIndex
  split at readPair
  · obtain ⟨_, _, readPair⟩ := returned readPair
    cases Result.ok.injEq.mp readPair
  rename_i refreshIndex
  cases Result.ok.injEq.mp readPair
  exact ⟨rfl, by apply UScalar.eq_of_val_eq; simpa using lightIndex,
    by apply UScalar.eq_of_val_eq; simpa using refreshIndex,
    l, r, readLight, readRefresh, decodeLight, decodeRefresh⟩

theorem readAt {α : Type} {xs : Slice α} {i : Usize} {v : α}
    (h : xs.index_usize i = .ok v) : xs.val[i.val]? = some v := by
  unfold Slice.index_usize at h
  cases eq : xs.val[i.val]? <;> simp_all

private theorem fieldsLength {v : atoms.AtomValue} {fields : Slice atoms.AtomValue}
    (h : package.json.exact_array v 9#usize (toStr "bounded-depth package") = .ok (.Ok fields)) :
    package.json.array v (toStr "bounded-depth package") = .ok (.Ok fields) ∧ fields.val.length = 9 := by
  unfold package.json.exact_array at h
  obtain ⟨xs, hxs, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  split at h
  · cases Result.ok.injEq.mp h
  rename_i length
  cases Result.ok.injEq.mp h
  exact ⟨hxs, by simpa [Slice.len] using length⟩

def HeaderAt (fields : Slice atoms.AtomValue) (index : Nat) (loc : Str) (n : Usize) : Prop :=
  ∃ v, fields.val[index]? = some v ∧ package.json.usize_atom v loc = .ok (.Ok n)

def Routed (v : atoms.AtomValue) (out : StepPackage) : Prop :=
  ∃ fields pieces slots width, package.json.array v (toStr "bounded-depth package") = .ok (.Ok fields) ∧
    fields.val.length = 9 ∧ fields.val[5]? = some pieces ∧ fields.val[7]? = some slots ∧
    decode_pieces pieces = .ok (.Ok out.pieces) ∧ decode_slots slots = .ok (.Ok out.slots) ∧
    fields.val[2]? = some width ∧ package.json.usize_atom width (toStr "bounded-depth width") = .ok (.Ok out.width) ∧
    out.native = none ∧
    HeaderAt fields 0 (toStr "bounded-depth circuit") out.circuit ∧
    HeaderAt fields 1 (toStr "bounded-depth public columns") out.public_columns ∧
    HeaderAt fields 3 (toStr "bounded-depth first fresh column") out.first_fresh ∧
    HeaderAt fields 4 (toStr "bounded-depth S-box start") out.sbox_start

theorem routed {v : atoms.AtomValue} {out : StepPackage}
    (h : StepPackage.decode v = .ok (.Ok out)) : Routed v out := by
  unfold StepPackage.decode at h
  obtain ⟨fields, hFields, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  obtain ⟨pieces, readPieces, h⟩ := returned h
  obtain ⟨parts, decodeParts, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨region, readRegion, h⟩ := returned h
  obtain ⟨application, decodeApplication, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨fresh, readFresh, h⟩ := returned h
  obtain ⟨firstFresh, decodeFirstfresh, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨witness, readWitness, h⟩ := returned h
  obtain ⟨batches, decodeBatches, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨kind, readKind, h⟩ := returned h
  obtain ⟨circuit, decodeCircuit, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨publicCols, readPubliccols, h⟩ := returned h
  obtain ⟨cols, decodeCols, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨width, readWidth, h⟩ := returned h
  obtain ⟨w, decodeW, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨sbox, readSbox, h⟩ := returned h
  obtain ⟨start, decodeStart, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨slots, readSlots, h⟩ := returned h
  obtain ⟨runs, decodeRuns, h⟩ := okBind h (by intro e; simp)
  simp only [bind_ok] at h
  obtain ⟨pb, _, h⟩ := returned h
  obtain ⟨fl, _, h⟩ := returned h
  obtain ⟨gf, _, h⟩ := returned h
  obtain ⟨wp, _, h⟩ := returned h
  cases Result.ok.injEq.mp h
  obtain ⟨array, length⟩ := fieldsLength hFields
  exact ⟨fields, pieces, slots, width, array, length, readAt readPieces, readAt readSlots,
    decodeParts, decodeRuns, readAt readWidth, decodeW, rfl,
    ⟨_,readAt readKind,decodeCircuit⟩,⟨_,readAt readPubliccols,decodeCols⟩,
    ⟨_,readAt readFresh,decodeFirstfresh⟩,⟨_,readAt readSbox,decodeStart⟩⟩

theorem embedded {light refresh : Slice U8} {out : artifacts.Embedded}
    (h : artifacts.from_bytes light refresh = .ok out) :
    let packages := out.packages
    packages.identity = BOUNDED_DEPTH_PACKAGES_IDENTITY ∧
    packages.light.circuit = 0#usize ∧ packages.refresh.circuit = 1#usize ∧
    ∃ l r, atoms.parse light = .ok (.Ok l) ∧ atoms.parse refresh = .ok (.Ok r) ∧
      StepPackage.decode l = .ok (.Ok packages.light) ∧ StepPackage.decode r = .ok (.Ok packages.refresh) ∧
      Routed l packages.light ∧ Routed r packages.refresh := by
  unfold artifacts.from_bytes at h
  obtain ⟨outcome, load, h⟩ := returned h
  cases outcome with
  | Err e => simp [core.result.Result.expect] at h
  | Ok p =>
    simp only [core.result.Result.expect, bind_ok] at h
    cases Result.ok.injEq.mp h
    obtain ⟨pin, lightIndex, refreshIndex, l, r, readLight, readRefresh, left, right⟩ := loaded load
    exact ⟨pin, lightIndex, refreshIndex, l, r, readLight, readRefresh, left, right, routed left, routed right⟩

end Nightstream.ReferencePackage
