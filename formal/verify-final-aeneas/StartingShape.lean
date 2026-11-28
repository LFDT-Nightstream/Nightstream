import FreshClaimBinding
import FinalClaimDimensions
import TerminalStatements

open Aeneas Aeneas.Std Result ControlFlow nightstream ns_compress CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression

namespace Nightstream.StartingShape

private def table : Norm → Bool
  | .Table _ => true
  | .BoundByCaller => false

def observed (s : Statement) := (s.claim, table s.norm)

structure SourceRows (st : Slice Statement) (slots : List (ClaimRows.CE × U64)) (fresh : ClaimRows.CE) : Prop where
  ordered : st.val.map observed = slots.map (fun s => (s.1, true)) ++ [(fresh, false)]
  size : st.val.length = slots.length + 1
  dimensions : ∀ s ∈ st.val, ∀ c, Statement.impl.claim s = .ok c → c.eval_a.val.length = 4 ∧ c.m_in.val = 320
  tables : ∀ t, statement_tables Statement.Insts.Ns_compressCheckClaim st = .ok t → t.val = slots.length

private theorem observedSlots {self : BoundedDepth} {slots : List ((ClaimRows.CE × U64) × ℕ)}
    {rows : List Statement} (h : List.Forall₂ (TerminalStatements.Slot self) slots rows) :
    rows.map observed = slots.map (fun s => (s.1.1, true)) := by
  induction h with
  | nil => rfl
  | cons paired _ ih =>
    obtain ⟨_, _, _, _, _, claim, norm⟩ := paired
    simp [observed, claim, norm, table, ih]

private theorem ordered {self : BoundedDepth} {pc fresh} {slots : Slice (ClaimRows.CE × U64)}
    {rows : alloc.vec.Vec Statement} (h : BoundedDepth.compression_statements self pc slots fresh = .ok rows) :
    rows.val.map observed = slots.val.map (fun s => (s.1, true)) ++ [(fresh, false)] := by
  obtain ⟨running, last, eq, source, _, hc, hn⟩ := TerminalStatements.of_source h
  rw [eq, List.map_append, observedSlots source]
  simp [observed, hc, hn, table]
  simpa only [List.map_map, Function.comp_def] using congrArg (List.map (fun s : ClaimRows.CE × U64 => (s.1, true))) (List.zipIdx_map_fst 0 slots.val)

private theorem hasTable (s : Statement) : Statement.Insts.Ns_compressCheckClaim.has_table s = .ok (table s.norm) := by
  cases h : s.norm <;> simp [Statement.Insts.Ns_compressCheckClaim.has_table, Statement.impl.norm, h, table]

private theorem countFrom (st : Slice Statement) (count i out : Usize)
    (bound : count.val ≤ i.val) (h : statement_tables_loop Statement.Insts.Ns_compressCheckClaim st count i = .ok out) :
    out.val = count.val + ((st.val.drop i.val).map (fun s => table s.norm)).count true := by
  unfold statement_tables_loop loop at h
  obtain ⟨step, body, tail⟩ := returned h
  unfold statement_tables_loop.body at body
  dsimp only at body
  split at body
  next guard =>
    change i.val < st.val.length at guard
    obtain ⟨s, read, body⟩ := returned body
    have ix := Slice.index_usize_spec st i guard
    rw [read, WP.spec_ok] at ix
    change s = st.val[i.val] at ix
    rw [hasTable, bind_ok] at body
    have next := sliceNextIndex st i guard
    have countNext : (count.wrapping_add 1#usize).val = count.val + 1 := by
      rw [Usize.wrapping_add_val_eq]
      change (count.val + 1) % _ = count.val + 1
      apply Nat.mod_eq_of_lt
      have lim := UScalar.hSize st.len
      change st.val.length < _ at lim
      exact lt_of_le_of_lt (Nat.succ_le_of_lt (lt_of_le_of_lt bound guard)) lim
    rw [List.drop_eq_getElem_cons guard, ← ix, List.map_cons]
    cases tag : table s.norm <;> simp only [tag, Bool.false_eq_true, ↓reduceIte, lift, bind_ok] at body <;>
      cases Result.ok.injEq.mp body
    · rw [countFrom st count _ out (by omega) tail, next]
      simp
    · rw [countFrom st _ _ out (by omega) tail, countNext, next]
      simp; omega
  next guard =>
    change ¬ i.val < st.val.length at guard
    cases Result.ok.injEq.mp body
    cases Result.ok.injEq.mp tail
    simp [List.drop_eq_nil_of_le (Nat.le_of_not_gt guard)]
termination_by st.val.length - i.val
decreasing_by all_goals omega

theorem source_rows {self : BoundedDepth} {key iteration z0 current steps slots fresh output statements}
    (hs : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots))
    (hf : BoundedDepth.final_fresh_claims self key iteration z0 current steps slots.deref = .ok (.Ok (fresh, output)))
    (hst : BoundedDepth.compression_statements self steps.pc slots.deref output = .ok statements) :
    slots.val = steps.slots.val ∧ SourceRows statements.deref slots.val output := by
  obtain ⟨slotIds, slotDims⟩ := FinalClaimDimensions.slots hs
  obtain ⟨_, _, _, blocks, depths, layout, stateSlots, digest, _, _, _, _, _, _, _, made⟩ := FreshClaimBinding.final_fresh_claims _ _ _ _ _ _ _ _ _ hf
  have freshDims := FinalClaimDimensions.fresh made
  have all : statements.deref.val.map observed = slots.val.map (fun s => (s.1, true)) ++ [(output, false)] := by
    simpa only [alloc.vec.Vec.deref, Slice.from_val] using ordered hst
  have size := congrArg List.length all
  refine ⟨slotIds, all, by simpa using size, ?_, ?_⟩
  · intro s mem c hc
    unfold Statement.impl.claim at hc
    cases Result.ok.injEq.mp hc
    have belongs : observed s ∈ statements.deref.val.map observed := List.mem_map.mpr ⟨s, mem, rfl⟩
    rw [all, List.mem_append] at belongs
    rcases belongs with left | right
    · obtain ⟨slot, inside, same⟩ := List.mem_map.mp left
      have eq : slot.1 = s.claim := congrArg Prod.fst same
      exact eq ▸ ⟨(slotDims _ inside).1.2, (slotDims _ inside).1.1⟩
    · have same := List.mem_singleton.mp right
      have eq : s.claim = output := congrArg Prod.fst same
      exact eq ▸ ⟨freshDims.2, freshDims.1⟩
  · intro count found
    have n := countFrom statements.deref 0#usize 0#usize count (by decide) found
    have tags := congrArg (List.map Prod.snd) all
    have ts : statements.deref.val.map (fun s => table s.norm) = List.replicate slots.val.length true ++ [false] := by
      simpa [observed, List.map_map, Function.comp_def] using tags
    change count.val = 0 + (statements.deref.val.map (fun s => table s.norm)).count true at n
    simpa [ts] using n

end Nightstream.StartingShape
