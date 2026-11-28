import CompilerTraversal
import ReferencePackageSelection

open compiler_delivery
open Aeneas Aeneas.Std Result CompressionTrace
open nightstream_fprime bounded_depth

namespace Nightstream.CompilerLoadedRows

private theorem loaded {light refresh : Slice U8} {pin : Array U64 4#usize} {out : BoundedDepthPackages}
    (load : load_pinned_bounded_depth_packages light refresh pin = .ok (.Ok out)) :
    out.light.native = none ∧ out.refresh.native = none := by
  obtain ⟨_, _, _, _, _, _, _, left, right⟩ := ReferencePackage.loaded load
  have native {v p} (decode : StepPackage.decode v = .ok (.Ok p)) : p.native = none := by
    obtain ⟨_, _, _, _, _, _, _, _, _, _, _, _, result, _⟩ := ReferencePackage.routed decode
    exact result
  exact ⟨native left, native right⟩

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
  let parser ← liftCoreM <| collectAxioms ``load_pinned_bounded_depth_packages
  let deps ← liftCoreM <| collectAxioms ``pinned
  let unexpected := deps.toList.filter fun d => !traversal.contains d && !parser.contains d
  unless unexpected.isEmpty do throwError "unexpected compiler dependencies {unexpected}"

end Nightstream.CompilerLoadedRows
