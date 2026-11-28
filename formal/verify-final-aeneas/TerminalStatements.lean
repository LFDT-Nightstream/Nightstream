import ClaimRows

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression

namespace Nightstream.TerminalStatements

private noncomputable abbrev builder :=
  SharedABoundedDepth.Insts.NightstreamLifecycleBounded_depthCompressionSlotStatementPairSharedACeClaimCommitmentFqBinomialExtensionFieldFqFq2U64Statement

def Slot (self : BoundedDepth) (indexed : (ClaimRows.CE × U64) × ℕ) (row : Statement) : Prop :=
  ∃ i bound, i.val = indexed.2 ∧ BoundedDepth.statement_rows self i = .ok row.rows ∧
    BoundedDepth.accumulator_bound self indexed.1.2 = .ok bound ∧
    row.claim = indexed.1.1 ∧ row.norm = .Table bound

private theorem one {self i slot row} (h : builder.slot_statement self i slot = .ok row) :
    Slot self (slot, i.val) row := by
  rcases slot with ⟨c, depth⟩
  simp only [SharedABoundedDepth.Insts.NightstreamLifecycleBounded_depthCompressionSlotStatementPairSharedACeClaimCommitmentFqBinomialExtensionFieldFqFq2U64Statement.slot_statement] at h
  obtain ⟨_, rows, h⟩ := returned h
  obtain ⟨bound, value, h⟩ := returned h
  cases Result.ok.injEq.mp h
  exact ⟨i, bound, rfl, rows, value, rfl, rfl⟩

private theorem collect {self : BoundedDepth} (slots : Slice (ClaimRows.CE × U64))
    (acc out : alloc.vec.Vec Statement) (h : collect_statements_loop builder self slots acc = .ok out) :
    ∃ tail, out.val = acc.val ++ tail ∧ List.Forall₂ (Slot self)
      ((slots.val.drop acc.val.length).zipIdx acc.val.length) tail := by
  unfold collect_statements_loop loop at h
  obtain ⟨_, body, go⟩ := returned h
  unfold collect_statements_loop.body at body
  dsimp only at body
  split at body
  next room =>
    change acc.val.length < slots.val.length at room
    obtain ⟨slot, read, body⟩ := returned body
    obtain ⟨s, made, body⟩ := returned body
    obtain ⟨next, push, body⟩ := returned body
    cases Result.ok.injEq.mp body
    have ix := Slice.index_usize_spec slots acc.len room
    rw [read, WP.spec_ok] at ix
    change slot = slots.val[acc.val.length] at ix
    have add := pushValue push
    have progress : next.val.length = acc.val.length + 1 := by simp [add]
    obtain ⟨tail, eq, others⟩ := collect slots next out go
    rw [progress] at others
    refine ⟨s :: tail, by simp [eq, add], ?_⟩
    rw [List.drop_eq_getElem_cons room, List.zipIdx_cons, ← ix]
    exact .cons (one made) others
  next stopped =>
    change ¬ acc.val.length < slots.val.length at stopped
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp go
    exact ⟨[], by simp, by simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt stopped)]⟩
termination_by slots.val.length - acc.val.length

def Rows (self : BoundedDepth) (pc : U64) (slots : Slice (ClaimRows.CE × U64)) (fresh : ClaimRows.CE)
    (statements : alloc.vec.Vec Statement) : Prop :=
  ∃ running last, statements.val = running ++ [last] ∧ List.Forall₂ (Slot self) slots.val.zipIdx running ∧
    BoundedDepth.statement_rows self ((pc.wrapping_sub 1#u64).cast .Usize) = .ok last.rows ∧
    last.claim = fresh ∧ last.norm = .BoundByCaller

theorem of_source {self pc slots fresh out} (h : BoundedDepth.compression_statements self pc slots fresh = .ok out) :
    Rows self pc slots fresh out := by
  unfold BoundedDepth.compression_statements at h
  simp only [lift, bind_ok] at h
  obtain ⟨rows, read, h⟩ := returned h
  unfold collect_statements at h
  obtain ⟨before, made, push⟩ := returned h
  obtain ⟨running, eq, slotsOk⟩ := collect slots _ _ made
  refine ⟨running, ⟨fresh, rows, .BoundByCaller⟩, ?_, slotsOk, read, rfl, rfl⟩
  rw [pushValue push, eq]
  rfl

end Nightstream.TerminalStatements
