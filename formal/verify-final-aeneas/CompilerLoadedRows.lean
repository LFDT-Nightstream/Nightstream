import CompilerTraversal

open Aeneas Aeneas.Std Result CompressionTrace
open nightstream_fprime bounded_depth

namespace Nightstream.CompilerLoadedRows

private theorem okBind {α β : Type} {x : Result (core.result.Result α package.PackageError)}
    {k : core.result.Result α package.PackageError → Result (core.result.Result β package.PackageError)}
    {b : β} (h : (x >>= k) = .ok (.Ok b)) (bad : ∀ e, k (.Err e) = .ok (.Err e)) :
    ∃ a, x = .ok (.Ok a) ∧ k (.Ok a) = .ok (.Ok b) := by
  obtain ⟨r, source, tail⟩ := returned h
  cases r with
  | Ok a => exact ⟨a, source, tail⟩
  | Err e => rw [bad] at tail; cases Result.ok.injEq.mp tail

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem decoded {v : bounded_depth.atoms.AtomValue} {p : StepPackage}
    (h : StepPackage.decode v = .ok (.Ok p)) : p.native = none := by
  unfold StepPackage.decode at h
  repeat first
    | obtain ⟨_, _, h⟩ := okBind h (by intro e; simp)
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    | obtain ⟨_, _, h⟩ := returned h
  cases Result.ok.injEq.mp h
  rfl

private theorem loaded {light refresh : Slice U8} {pin : Array U64 4#usize} {out : BoundedDepthPackages}
    (h : load_pinned_bounded_depth_packages light refresh pin = .ok (.Ok out)) :
    out.light.native = none ∧ out.refresh.native = none := by
  unfold load_pinned_bounded_depth_packages at h
  obtain ⟨⟨_, left, right⟩, both, h⟩ := okBind h (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
  cases Result.ok.injEq.mp h
  unfold decode_pair at both
  obtain ⟨l, _, both⟩ := okBind both (by intro e; simp)
  simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at both
  obtain ⟨r, _, both⟩ := okBind both (by intro e; simp)
  simp only [bind_ok] at both
  obtain ⟨a, decodeA, both⟩ := okBind both (by intro e; simp)
  simp only [bind_ok] at both
  obtain ⟨b, decodeB, both⟩ := okBind both (by intro e; simp)
  simp only [bind_ok] at both
  split at both
  · obtain ⟨_, _, both⟩ := returned both; cases Result.ok.injEq.mp both
  split at both
  · obtain ⟨_, _, both⟩ := returned both; cases Result.ok.injEq.mp both
  cases Result.ok.injEq.mp both
  exact ⟨decoded decodeA, decoded decodeB⟩

structure Expansion (p : StepPackage) (expanded : ExpandedPackage) : Prop where
  traversal : CompilerTraversal.Traversal p expanded.rows
  ordinary : ∀ {edits b i out rows}, CompilerTraversal.PieceAction p edits b i out (.Rows rows) →
    CompilerOrdinaryRows.RowPorts b rows.val out

private theorem expansion {p : StepPackage} {out : ExpandedPackage} (reference : p.native = none)
    (h : p.expand = .ok (.Ok out)) : Expansion p out :=
  ⟨CompilerTraversal.expandedRows h, fun action => by simpa [CompilerTraversal.PieceAction, reference] using action⟩

theorem pinned {light refresh : Slice U8} {pin : Array U64 4#usize}
    {packages : BoundedDepthPackages} {l r : ExpandedPackage}
    (load : load_pinned_bounded_depth_packages light refresh pin = .ok (.Ok packages))
    (left : packages.light.expand = .ok (.Ok l)) (right : packages.refresh.expand = .ok (.Ok r)) :
    Expansion packages.light l ∧ Expansion packages.refresh r :=
  ⟨expansion (loaded load).1 left, expansion (loaded load).2 right⟩

open Lean Elab Command in
run_cmd do
  let traversal ← liftCoreM <| collectAxioms ``CompilerTraversal.expandedRows
  let parser := [``bounded_depth.atoms.parse, ``bounded_depth.decode_pieces, ``bounded_depth.decode_region,
    ``bounded_depth.decode_slots, ``bounded_depth.decode_witness, ``bounded_depth.INVALID_CIRCUIT_INDICES,
    ``package.json.exact_array, ``package.json.usize_atom, ``bounded_depth.atoms.AtomValue,
    ``nightstream_fprime.alloc.vec.Vec.Insts.CoreDefaultDefault.default,
    ``nightstream_fprime.alloc.collections.btree.map.BTreeMapKVGlobal.Insts.CoreDefaultDefault.default,
    ``nightstream_fprime.alloc.collections.btree.set.BTreeSetTGlobal.Insts.CoreDefaultDefault.default]
  let deps ← liftCoreM <| collectAxioms ``pinned
  let unexpected := deps.toList.filter fun d => !traversal.contains d && !parser.contains d
  unless unexpected.isEmpty do throwError "unexpected compiler dependencies {unexpected}"

end Nightstream.CompilerLoadedRows
