import DeliverySource
import SourceResult
import CompilerTraversal

open Aeneas Aeneas.Std Result CompressionTrace compiler_delivery
open compiler_delivery.nightstream_fprime.bounded_depth
open compiler_delivery.lifecycle.bounded_depth

namespace Nightstream.CompilerDelivery

attribute [local simp] core.result.Result.Insts.CoreOpsTry.branch
  core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual

private theorem residual {α β γ : Type} {convert : core.convert.From β γ} {error : γ}
    {x : α} (h : core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual
      α convert (.Err error) = .ok (.Ok x)) : False := by
  unfold core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual at h
  obtain ⟨_, _, h⟩ := returned h
  cases Result.ok.injEq.mp h

theorem initializer {out : artifacts.Embedded}
    (h : artifacts.embedded.closure.Insts.CoreOpsFunctionFnOnceTupleEmbedded.call_once () () = .ok out) :
    ∃ light refresh lightBytes refreshBytes,
      artifacts.LIGHT = .ok light ∧ artifacts.REFRESH = .ok refresh ∧
      artifacts.unpack light = .ok lightBytes ∧ artifacts.unpack refresh = .ok refreshBytes ∧
      load_pinned_bounded_depth_packages lightBytes.deref refreshBytes.deref BOUNDED_DEPTH_PACKAGES_IDENTITY =
        .ok (.Ok out.packages) := by
  unfold artifacts.embedded.closure.Insts.CoreOpsFunctionFnOnceTupleEmbedded.call_once at h
  obtain ⟨pair, copies, h⟩ := returned h
  unfold artifacts.copies at copies
  obtain ⟨l, left, copies⟩ := returned copies
  obtain ⟨x, unpackLeft, copies⟩ := returned copies
  obtain ⟨r, right, copies⟩ := returned copies
  obtain ⟨y, unpackRight, copies⟩ := returned copies
  cases Result.ok.injEq.mp copies
  simp [Array.index_usize, Array.make, bind_ok] at h
  unfold artifacts.from_bytes at h
  obtain ⟨result, read, h⟩ := returned h
  cases result with
  | Err e => simp [core.result.Result.expect] at h
  | Ok p =>
    simp only [core.result.Result.expect, bind_ok] at h
    cases Result.ok.injEq.mp h
    exact ⟨l, r, x, y, left, right, unpackLeft, unpackRight, read⟩

def Allocated (a : Array (alloc.rcs.arc.Arc relation.CompiledStep) 2#usize)
    (light refresh : ExpandedPackage) : Prop :=
  ∃ left right lightPtr refreshPtr, left.expanded = light ∧ right.expanded = refresh ∧
    alloc.rcs.arc.Arc.new left = .ok lightPtr ∧ alloc.rcs.arc.Arc.new right = .ok refreshPtr ∧
    a.val = [lightPtr, refreshPtr]

private theorem pair {light refresh ptrs} (h : relation.CompiledStep.pair light refresh = .ok (.Ok ptrs)) :
    Allocated ptrs light refresh := by
  unfold relation.CompiledStep.pair at h
  obtain ⟨l, left, h⟩ := returned h
  obtain ⟨r, right, h⟩ := returned h
  unfold relation.CompiledStep.pair.closure.Insts.CoreOpsFunctionFnTupleExpandedPackageCompiledStep.call
    at left right
  obtain ⟨_, _, left⟩ := returned left
  obtain ⟨_, _, right⟩ := returned right
  cases Result.ok.injEq.mp left
  cases Result.ok.injEq.mp right
  obtain ⟨⟨s,t⟩, _, h⟩ := returned h
  cases s <;> cases t <;> simp at h
  obtain ⟨lp, allocateLeft, h⟩ := returned h
  obtain ⟨rp, allocateRight, h⟩ := returned h
  cases Result.ok.injEq.mp h
  exact ⟨_, _, _, _, rfl, rfl, allocateLeft, allocateRight, rfl⟩

theorem compiled {packages steps} (h : CompiledSteps.from_expanded packages = .ok (.Ok steps)) :
    steps.identity = packages.identity ∧ Allocated steps.steps packages.light packages.refresh := by
  unfold CompiledSteps.from_expanded at h
  obtain ⟨s, built, h⟩ := returned h
  cases s with
  | Err e =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    exact False.elim (residual h)
  | Ok ptrs =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    cases Result.ok.injEq.mp h
    exact ⟨rfl, pair built⟩

structure FromTemplate (p : StepPackage) (out : ExpandedPackage) : Prop where
  rows : expand.StepPackage.plan_rows p = .ok (.Ok out.rows)
  layout : layout.StepPackage.layout p = .ok (.Ok out.layout)
  witness : out.package = .Embedded p

private theorem fromTemplate {p out} (h : StepPackage.expand_embedded p = .ok (.Ok out)) : FromTemplate p out := by
  unfold StepPackage.expand_embedded at h
  obtain ⟨r, compile, h⟩ := returned h
  cases r with
  | Err e => simp at h
  | Ok data =>
    obtain ⟨rows, products, slots⟩ := data
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    cases Result.ok.injEq.mp h
    unfold StepPackage.compiled_rows at compile
    obtain ⟨r, buildRows, compile⟩ := returned compile
    obtain ⟨l, buildLayout, compile⟩ := returned compile
    cases r <;> cases l <;> simp at compile
    obtain ⟨_, _, compile⟩ := returned compile
    cases Result.ok.injEq.mp compile
    exact ⟨buildRows, buildLayout, rfl⟩

theorem templates {p out} (h : BoundedDepthPackages.expand_embedded p = .ok (.Ok out)) :
    out.identity = p.identity ∧ FromTemplate p.light out.light ∧ FromTemplate p.refresh out.refresh := by
  unfold BoundedDepthPackages.expand_embedded at h
  obtain ⟨l, left, h⟩ := returned h
  cases l with
  | Err e => simp at h
  | Ok l =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨r, right, h⟩ := returned h
    cases r with
    | Err e => simp at h
    | Ok r =>
      simp only [bind_ok] at h
      cases Result.ok.injEq.mp h
      exact ⟨rfl, fromTemplate left, fromTemplate right⟩

private theorem bytesRefl (s : Slice U8) {b : Bool}
    (got : core.slice.cmp.PartialEqSlice.eq core.cmp.PartialEqU8 s s = .ok b) : b = true := by
  have spec := core.slice.cmp.PartialEqSlice.eq_homo_spec core.cmp.PartialEqU8 s s (by
    intro x y
    change WP.spec (Result.ok (decide (x ≠ y))) _
    simp)
  rw [got, WP.spec_ok] at spec
  exact spec.mpr rfl

private theorem countsRefl (a : Array Usize 4#usize) :
    core.array.equality.PartialEqArray.ne core.cmp.PartialEqUsize a a = .ok false := by
  have self : ∀ (xs : List Usize),
      (xs.zip xs).allM (m := Result) (fun p => ok (decide (p.1.val = p.2.val))) = .ok true := by
    intro xs
    induction xs with
    | nil => rfl
    | cons x xs ih => simp [ih]
  simp [core.array.equality.PartialEqArray.ne, core.array.equality.PartialEqArray.eq, self]

private theorem isReference {app b} (source : application.poseidon2.poseidon2_hash_chain_v1 = .ok (.Ok app))
    (checked : circuit.reference_application app = .ok (.Ok b)) : b = true := by
  unfold circuit.reference_application at checked
  simp only [source, bind_ok, core.result.Result.Insts.CoreOpsTry.branch] at checked
  obtain ⟨shape, size, checked⟩ := returned checked
  simp only [size, countsRefl, bind_ok, Bool.false_eq_true, ↓reduceIte] at checked
  obtain ⟨encoding, encode, checked⟩ := returned checked
  cases encoding with
  | Err e => simp at checked
  | Ok v =>
    simp only [bind_ok, encode] at checked
    obtain ⟨slice, get, checked⟩ := returned checked
    simp only [get, bind_ok] at checked
    obtain ⟨same, cmp, checked⟩ := returned checked
    cases Result.ok.injEq.mp checked
    exact bytesRefl slice cmp

theorem publicReference {app out} (source : application.poseidon2.poseidon2_hash_chain_v1 = .ok (.Ok app))
    (built : circuit.Circuit.compile app = .ok (.Ok out)) :
    out.application = some app ∧ out.needs_memory_terminal = false ∧
    ∃ cached light refresh, artifacts.embedded = .ok cached ∧
      out.steps.identity = cached.packages.identity ∧ FromTemplate cached.packages.light light ∧
      FromTemplate cached.packages.refresh refresh ∧ Allocated out.steps.steps light refresh := by
  unfold circuit.Circuit.compile at built
  obtain ⟨cached, readCache, built⟩ := returned built
  obtain ⟨branch, tested, built⟩ := returned built
  cases branch with
  | Err error =>
    obtain ⟨r, _, built⟩ := returned built
    cases r with
    | Ok _ => simp at built
    | Err _ =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at built
      exact False.elim (residual built)
  | Ok ref =>
    have same := isReference source tested
    subst ref
    simp only [↓reduceIte] at built
    obtain ⟨r, _, built⟩ := returned built
    cases r with
    | Err _ =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at built
      exact False.elim (residual built)
    | Ok _ =>
      simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at built
      obtain ⟨r, get, built⟩ := returned built
      cases r with
      | Err _ =>
        simp only [bind_ok] at built
        exact False.elim (residual built)
      | Ok x =>
        simp only [bind_ok] at built
        obtain ⟨s, steps, built⟩ := returned built
        cases s with
        | Err _ =>
          simp only [bind_ok] at built
          exact False.elim (residual built)
        | Ok _ =>
          simp only [bind_ok] at built
          cases Result.ok.injEq.mp built
          obtain ⟨id, l, r⟩ := templates get
          obtain ⟨id', allocated⟩ := compiled steps
          exact ⟨rfl, rfl, cached, x.light, x.refresh, readCache, id'.trans id, l, r, allocated⟩

theorem publicRows {app out}
    (source : application.poseidon2.poseidon2_hash_chain_v1 = .ok (.Ok app))
    (built : circuit.Circuit.compile app = .ok (.Ok out)) :
    ∃ cached light refresh, artifacts.embedded = .ok cached ∧
      Allocated out.steps.steps light refresh ∧
      CompilerTraversal.Traversal cached.packages.light light.rows ∧
      CompilerTraversal.Traversal cached.packages.refresh refresh.rows := by
  obtain ⟨_, _, cached, light, refresh, loaded, _, left, right, allocated⟩ := publicReference source built
  exact ⟨cached, light, refresh, loaded, allocated, CompilerTraversal.planRows left.rows,
    CompilerTraversal.planRows right.rows⟩

open Lean Elab Command in
run_cmd do
  for (claim, source) in [
    (``initializer, ``artifacts.embedded.closure.Insts.CoreOpsFunctionFnOnceTupleEmbedded.call_once),
    (``compiled, ``CompiledSteps.from_expanded),
    (``publicReference, ``circuit.Circuit.compile),
    (``publicRows, ``circuit.Circuit.compile)] do
    let deps ← liftCoreM <| collectAxioms claim
    let sourceDeps ← liftCoreM <| collectAxioms source
    let core := [``propext, ``Classical.choice, ``Quot.sound]
    let extra := deps.toList.filter fun d => !core.contains d && !sourceDeps.contains d
    unless extra.isEmpty do throwError "{claim} uses axioms outside the extracted constructor: {extra}"

end Nightstream.CompilerDelivery
