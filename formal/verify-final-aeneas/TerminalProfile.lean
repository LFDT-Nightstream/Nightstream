import VerifyFinal
import SourceResult
import NightstreamFPrime.Spec.Compression.Production

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open lifecycle.bounded_depth
open NightstreamFPrime.Spec

namespace Nightstream.TerminalProfile

private def Pinned (p : neo_params.NeoParams) : Prop :=
  p.b = 2#u32 ∧ p.k_rho = 14#u32 ∧ p.T = 128#u32

private theorem fields {q eta d kappa m b k t s out}
    (h : neo_params.NeoParams.new q eta d kappa m b k t s = .ok (.Ok out)) :
    out.b = b ∧ out.k_rho = k ∧ out.T = t := by
  unfold neo_params.NeoParams.new at h
  iterate 9
    rcases ite_eq_iff.mp h with ⟨_, h⟩ | ⟨_, h⟩
    · cases Result.ok.injEq.mp h
  simp only [lift, bind_ok] at h
  obtain ⟨r, _, h⟩ := returned h
  cases r with
  | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok v =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    iterate 2
      split at h
      · cases Result.ok.injEq.mp h
    cases Result.ok.injEq.mp h
    exact ⟨rfl, rfl, rfl⟩

private theorem production {p} (h : neo_params.NeoParams.nightstream_p64_k14 = .ok p) : Pinned p := by
  unfold neo_params.NeoParams.nightstream_p64_k14 at h
  simp only [lift, bind_ok] at h
  obtain ⟨_, _, h⟩ := returned h
  obtain ⟨r, made, h⟩ := returned h
  cases r with
  | Err e => simp [core.result.Result.expect] at h
  | Ok v =>
    cases Result.ok.injEq.mp h
    simpa only [Pinned, neo_params.nightstream_p64_k14.B_BASE, neo_params.nightstream_p64_k14.K_RHO,
      neo_params.nightstream_p64_k14.T] using fields made

private theorem parameters {r c m d bits p} (h : folding.params.Params.for_ccs_shape r c m d bits = .ok (.Ok p)) :
    Pinned p.inner := by
  unfold folding.params.Params.for_ccs_shape at h
  split at h
  · cases Result.ok.injEq.mp h
  obtain ⟨inner, fixed, h⟩ := returned h
  simp only [lift, bind_ok] at h
  obtain ⟨summary, _, h⟩ := returned h
  cases summary with
  | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok v =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    split at h
    · cases Result.ok.injEq.mp h
    unfold neo_params.NeoParams.with_certified_lambda at h
    split at h <;> simp [core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    subst p
    exact (production fixed : Pinned inner)

def Header (r : relation.Relation) : Prop :=
  ∃ step n, alloc.rcs.arc.Arc.Insts.CoreOpsDerefDeref.deref alloc.alloc.Global r.step = .ok step ∧
    step.expanded.rows.row_count = .ok n ∧
    relation.verifier_structure n step.expanded.layout.width = .ok (.Ok r.«structure»)

private theorem relation {step bits r} (h : relation.Relation.new step bits = .ok (.Ok r)) :
    Pinned r.params.inner ∧ Header r ∧
      alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone alloc.alloc.Global.Insts.CoreAllocAllocatorClone step = .ok r.step := by
  unfold relation.Relation.new at h
  simp only [nightstream_fprime.bounded_depth.ExpandedPackage.impl.rows,
    nightstream_fprime.bounded_depth.ExpandedPackage.impl.layout,
    nightstream_fprime.bounded_depth.layout.LogicalLayout.impl.width, bind_ok] at h
  obtain ⟨_, cloned, h⟩ := returned h
  obtain ⟨s, deref, h⟩ := returned h
  obtain ⟨n, rows, h⟩ := returned h
  obtain ⟨result, header, h⟩ := returned h
  cases result with
  | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
  | Ok cs =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨⟨_,_,_,_⟩, _, h⟩ := returned h
    obtain ⟨params, made, h⟩ := returned h
    cases params with
    | Err e =>
      simp only [bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      obtain ⟨_, _, h⟩ := returned h
      cases Result.ok.injEq.mp h
    | Ok p =>
      simp only [bind_ok] at h
      obtain ⟨_, _, h⟩ := returned h
      obtain ⟨_, _, h⟩ := returned h
      cases Result.ok.injEq.mp h
      exact ⟨parameters made, ⟨s, n, deref, rows, header⟩, cloned⟩

noncomputable def keyDigests (steps : CompiledSteps) :=
  core.array.Array.map BoundedDepth.new.closure.Insts.CoreOpsFunctionFnMutTupleU64ArrayFq4
    (Array.make 2#usize [0#u64, 1#u64]) steps.identity

def Constructed (steps : CompiledSteps) (bits : U32) (self : BoundedDepth) : Prop :=
  keyDigests steps = .ok self.keys ∧
  ∀ i r, self.relations.index_usize i = .ok r →
    ∃ step, steps.steps.index_usize i = .ok step ∧ relation.Relation.new step bits = .ok (.Ok r)

private theorem configured {steps bits backend self} (h : BoundedDepth.new steps bits backend = .ok (.Ok self)) :
    Constructed steps bits self := by
  unfold BoundedDepth.new at h
  obtain ⟨_, source0, h⟩ := returned h
  obtain ⟨one, made, h⟩ := returned h
  cases one with
  | Err _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    obtain ⟨_, _, h⟩ := returned h
    cases Result.ok.injEq.mp h
  | Ok r =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨_, source1, h⟩ := returned h
    obtain ⟨two, madeTwo, h⟩ := returned h
    cases two with
    | Err _ =>
      simp only [bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      obtain ⟨_, _, h⟩ := returned h
      cases Result.ok.injEq.mp h
    | Ok r' =>
      simp only [bind_ok] at h
      obtain ⟨_, digests, h⟩ := returned h
      cases Result.ok.injEq.mp h
      refine ⟨digests, ?_⟩
      intro i x read
      have found : [r, r'][i.val]? = some x := by
        unfold Array.index_usize at read
        cases hx : (Array.make 2#usize [r,r']).val[i.val]? <;> simp_all [Array.make]
      have bound : i.val < 2 := by
        by_contra outside
        rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_gt outside)] at found
        contradiction
      have either : i.val = 0 ∨ i.val = 1 := by omega
      rcases either with i0 | i1
      · have zero : i = 0#usize := UScalar.eq_of_val_eq i0
        rw [i0] at found
        exact ⟨_, zero ▸ source0, (Option.some.inj found) ▸ made⟩
      · have one : i = 1#usize := UScalar.eq_of_val_eq i1
        rw [i1] at found
        exact ⟨_, one ▸ source1, (Option.some.inj found) ▸ madeTwo⟩

private theorem stage {c engine bits v} (h : circuit.Circuit.stage1_verifier c engine bits = .ok (.Ok v)) :
    Constructed c.steps bits v.lifecycle := by
  unfold circuit.Circuit.stage1_verifier at h
  obtain ⟨r, _, h⟩ := returned h
  cases r with
  | Err _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    obtain ⟨_, _, h⟩ := returned h
    cases Result.ok.injEq.mp h
  | Ok _ =>
    simp only [core.result.Result.Insts.CoreOpsTry.branch, bind_ok] at h
    obtain ⟨r, made, h⟩ := returned h
    cases r with
    | Err _ =>
      simp only [bind_ok, core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
      obtain ⟨_, _, h⟩ := returned h
      cases Result.ok.injEq.mp h
    | Ok _ =>
      simp only [bind_ok] at h
      cases Result.ok.injEq.mp h
      exact configured made

theorem constructed {c engine bits v} (setup : circuit.Circuit.verifier c engine bits = .ok (.Ok v)) :
    Constructed c.steps bits v.lifecycle := by
  unfold circuit.Circuit.verifier at setup
  split at setup
  · cases Result.ok.injEq.mp setup
  exact stage setup

theorem header {c engine bits v i r} (setup : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (read : v.lifecycle.relations.index_usize i = .ok r) : Header r ∧
      ∃ ptr, c.steps.steps.index_usize i = .ok ptr ∧
        alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone alloc.alloc.Global.Insts.CoreAllocAllocatorClone ptr = .ok r.step := by
  obtain ⟨ptr, picked, made⟩ := (constructed setup).2 i r read
  exact ⟨(relation made).2.1, ptr, picked, (relation made).2.2⟩

theorem accumulator_bound {c engine bits v} {depth bound : U64}
    (setup : circuit.Circuit.verifier c engine bits = .ok (.Ok v))
    (limit : depth.val ≤ 64) (read : BoundedDepth.accumulator_bound v.lifecycle depth = .ok bound) :
    bound.val = productionGlobalParams.accumulatorBound depth.val := by
  unfold BoundedDepth.accumulator_bound at read
  obtain ⟨r, atZero, read⟩ := returned read
  obtain ⟨_, _, made⟩ := (constructed setup).2 _ r atZero
  obtain ⟨base, kr, expansion⟩ := (relation made).1
  simp only [relation.Relation.impl.params, folding.params.Params.k_rho, folding.params.Params.b,
    folding.params.Params.impl.inner, neo_params.NeoParams.impl.k_rho, neo_params.NeoParams.impl.b,
    neo_params.NeoParams.impl.T, lift, bind_ok, base, kr, expansion] at read
  cases Result.ok.injEq.mp read
  change (((((1#u64).wrapping_add depth).wrapping_add 14#u64).wrapping_mul 128#u64).wrapping_mul 1#u64).val =
    (1 + depth.val + 14) * 128 * (2 - 1)
  have arithmetic (a b c d x : U64) :
      ((((a.wrapping_add x).wrapping_add b).wrapping_mul c).wrapping_mul d).val =
        ((((a.val + x.val) % 2^64 + b.val) % 2^64 * c.val) % 2^64 * d.val) % 2^64 := by
    rw [U64.wrapping_mul_val_eq, U64.wrapping_mul_val_eq, U64.wrapping_add_val_eq, U64.wrapping_add_val_eq]
    simp only [UScalar.size_U64_eq]
    rfl
  refine (arithmetic 1#u64 14#u64 128#u64 1#u64 depth).trans ?_
  simp only [show (1#u64).val = 1 by decide, show (14#u64).val = 14 by decide,
    show (128#u64).val = 128 by decide, Nat.mul_one, Nat.reduceSub]
  change ((((1 + depth.val) % 18446744073709551616 + 14) % 18446744073709551616 * 128) % 18446744073709551616) % 18446744073709551616 = (1 + depth.val + 14) * 128
  omega

end Nightstream.TerminalProfile

open Lean Elab Command in
run_cmd do
  let deps ← liftCoreM <| collectAxioms ``Nightstream.TerminalProfile.accumulator_bound
  let setup ← liftCoreM <| collectAxioms ``circuit.Circuit.verifier
  let bound ← liftCoreM <| collectAxioms ``BoundedDepth.accumulator_bound
  let verifier ← liftCoreM <| collectAxioms ``circuit.Verifier.verify_final
  let allowed := [
    ``alloc.rcs.arc.Arc.Insts.CoreCloneClone.clone,
    ``application.builder.ApplicationCircuit,
    ``circuit.Error.Insts.CoreConvertFromEngineError.from,
    ``core.array.Array.map,
    ``engine.Backend.new,
    ``engine.Engine,
    ``lifecycle.bounded_depth.BoundedDepthError.Insts.CoreConvertFromRelationError.from,
    ``lifecycle.bounded_depth.circuit_key,
    ``lifecycle.bounded_depth.relation.RelationError.Insts.CoreConvertFromParamsError.from,
    ``lifecycle.bounded_depth.relation.profile_shape,
    ``lifecycle.bounded_depth.relation.verifier_structure,
    ``neo_params.NeoParams.padded_row_security_summary_for_shape,
    ``neo_params.ParamsError.Insts.CoreFmtDebug.fmt,
    ``neo_params.pow_u64_checked,
    ``neo_reductions.superneo_eval.matrix_window.RetainedMatrixWindow.Insts.CoreDefaultDefault.default,
    ``num_bigint.biguint.BigUint,
    ``std.sync.poison.mutex.Mutex.new]
  let unexpected := setup.toList.filter fun n => !verifier.contains n && !allowed.contains n
  unless unexpected.isEmpty do throwError m!"Unexpected public constructor operations: {unexpected}"
  let extra := deps.toList.filter fun n => !setup.contains n && !bound.contains n
  unless extra.isEmpty do throwError m!"Unexpected assumptions in accumulator_bound: {extra}"
