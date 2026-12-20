import W24LinkedVerifier
import W24ReplayPass

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Hash Point)
open W24Link
open W24Link.Work.Law (Stage)

noncomputable section

variable {Id : Type}

theorem inspect_queries {cfg : Protocol Id} (x : Packet cfg) (fs : Oracle Id) :
    ((inspect x).queries fs).length = 568 := by
  simp only [inspect, Adaptive.Run.queries_bind, List.length_append, first, second,
    Adaptive.Run.gather_queries, Adaptive.Run.queries, List.length_nil]

variable (cfg : Protocol Id) (p : Experiment Id (Raw.Packet Id)) (fs : Oracle Id) (hash : Hash)
  {v : Result cfg}

theorem trace_found (found : (check cfg p).eval fs hash = some v) :
    (check cfg p).trace fs hash = p.trace fs hash ++
      ((inspect v.reading.packet).queries fs).map Sum.inl ++
      [.inr (.inl v.reading.blocks.1), .inr (.inr v.reading.blocks.2)] := by
  rw [check, Digest.Run.eval_follow, verify] at found
  rw [check, Digest.Run.trace_follow, verify]
  cases parsed : parse cfg (p.eval fs hash) with
  | none => simp only [parsed, Digest.Run.eval] at found; contradiction
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges, ask,
      Digest.Run.eval, Option.some.injEq] at found
    subst v
    simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges,
      Adaptive.Run.eval_challenges, ask, Digest.Run.trace, inspected, List.append_assoc]

theorem trace_none (miss : (check cfg p).eval fs hash = none) :
    (check cfg p).trace fs hash = p.trace fs hash := by
  rw [check, Digest.Run.eval_follow, verify] at miss
  rw [check, Digest.Run.trace_follow, verify]
  cases parsed : parse cfg (p.eval fs hash) with
  | none => exact List.append_nil _
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, ask, Digest.Run.eval] at miss
    contradiction

theorem counts_found (found : (check cfg p).eval fs hash = some v) :
    ((check cfg p).trace fs hash).countP Sum.isLeft = (p.trace fs hash).countP Sum.isLeft + 568 ∧
    ((check cfg p).trace fs hash).countP Sum.isRight = (p.trace fs hash).countP Sum.isRight + 2 := by
  rw [trace_found cfg p fs hash found]
  simp [List.countP_map, Function.comp_def, inspect_queries]
  rfl

theorem counts_bound :
    ((check cfg p).trace fs hash).countP Sum.isLeft ≤ (p.trace fs hash).countP Sum.isLeft + 568 ∧
    ((check cfg p).trace fs hash).countP Sum.isRight ≤ (p.trace fs hash).countP Sum.isRight + 2 := by
  cases result : (check cfg p).eval fs hash with
  | none =>
    rw [trace_none cfg p fs hash result]
    exact ⟨Nat.le_add_right .., Nat.le_add_right ..⟩
  | some v =>
    obtain ⟨left, right⟩ := counts_found cfg p fs hash result
    exact ⟨left.le, right.le⟩

theorem calls (found : (check cfg p).eval fs hash = some v) :
    Sum.inr (.inl v.reading.blocks.1) ∈ (check cfg p).trace fs hash ∧
    Sum.inr (.inr v.reading.blocks.2) ∈ (check cfg p).trace fs hash ∧
    (∀ i : Fin 75, ∃ u : Law.Y, (∀ j : Fin 75, j.val < i.val → u j = v.reading.fields j) ∧
      v.reading.fields i = Law.read i (fs (header v.reading.packet i u)).1 ∧
      Sum.inl (header v.reading.packet i u) ∈ (check cfg p).trace fs hash) ∧
    (∀ i : Stage, ∃ u : Coupling.Y, (∀ j : Stage, j.val < i.val → u j = v.reading.opening j) ∧
      v.reading.opening i = (fs (suffix v.reading.packet v.reading.draws i u)).2 i ∧
      Sum.inl (suffix v.reading.packet v.reading.draws i u) ∈ (check cfg p).trace fs hash) := by
  have observed := (original_packet cfg p fs hash found).2.2.1
  let x := v.reading.packet
  have listed (a : Point Id) (mem : a ∈ (inspect x).queries fs) :
      Sum.inl a ∈ (check cfg p).trace fs hash := by
    rw [trace_found cfg p fs hash found]
    exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map_of_mem mem))
  rw [inspected] at observed
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [trace_found cfg p fs hash found]
    exact List.mem_append_right _ List.mem_cons_self
  · rw [trace_found cfg p fs hash found]
    exact List.mem_append_right _ (List.mem_cons_of_mem _ List.mem_cons_self)
  · rw [observed]
    intro i
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (header x)
      (fun i _ (v : Paired.Block) => Law.read i v.1) (fun _ _ => (0, 0)) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind]
    exact List.mem_append_left _ mem
  · rw [observed]
    intro i
    let d := Law.decode ((first x).run fs)
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (suffix x d)
      (fun i _ (v : Paired.Block) => v.2 i) (fun _ => Classical.arbitrary _) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind, Adaptive.Run.queries_bind]
    exact List.mem_append_right _ (List.mem_append_left _ mem)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.inspect_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.trace_found
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.trace_none
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.counts_found
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.counts_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.calls

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier
