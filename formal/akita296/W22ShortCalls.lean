import W22ShortVerifier
import W24ReplayPass

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.W22.Short

open NightstreamFPrime.Spec.Compression.Akita
open Fresh24
open Native
open Native.Timeline (Stage)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

noncomputable section

variable {r : Early.Registered} {X : Type} (cfg : Config r X)

theorem inspect_queries (x : X) (fs : Oracle r) :
    ((inspect cfg x).queries fs).length = 507 := by
  simp only [inspect, Adaptive.Run.queries_bind, List.length_append, first, second,
    Adaptive.Run.gather_queries, Adaptive.Run.queries, List.length_nil]

variable (p : Experiment r Block ByteArray) (fs : Oracle r) (hash : Hash)
  {v : Result X}

theorem trace_found (found : (check cfg p).eval fs hash = some v) :
    (check cfg p).trace fs hash = p.trace fs hash ++
      ((inspect cfg v.reading.packet).queries fs).map Sum.inl ++
      [.inr (.inl (v.reading.blocks cfg).1), .inr (.inr (v.reading.blocks cfg).2)] := by
  obtain ⟨parsed, observed, _⟩ := original cfg p fs hash found
  rw [check, Digest.Run.trace_follow, verify, parsed]
  simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges, Adaptive.Run.eval_challenges,
    ← observed, ask, Digest.Run.trace, List.append_assoc]

theorem trace_none (miss : (check cfg p).eval fs hash = none) :
    (check cfg p).trace fs hash = p.trace fs hash := by
  rw [check, Digest.Run.eval_follow, verify] at miss
  rw [check, Digest.Run.trace_follow, verify]
  cases parsed : cfg.parse (p.eval fs hash) with
  | none => exact List.append_nil _
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, ask, Digest.Run.eval] at miss
    contradiction

theorem counts_found (found : (check cfg p).eval fs hash = some v) :
    ((check cfg p).trace fs hash).countP Sum.isLeft = (p.trace fs hash).countP Sum.isLeft + 507 ∧
    ((check cfg p).trace fs hash).countP Sum.isRight = (p.trace fs hash).countP Sum.isRight + 2 := by
  rw [trace_found cfg p fs hash found]
  simp [List.countP_map, Function.comp_def, inspect_queries]
  rfl

theorem counts_bound :
    ((check cfg p).trace fs hash).countP Sum.isLeft ≤ (p.trace fs hash).countP Sum.isLeft + 507 ∧
    ((check cfg p).trace fs hash).countP Sum.isRight ≤ (p.trace fs hash).countP Sum.isRight + 2 := by
  cases result : (check cfg p).eval fs hash with
  | none =>
    rw [trace_none cfg p fs hash result]
    exact ⟨Nat.le_add_right .., Nat.le_add_right ..⟩
  | some v =>
    obtain ⟨left, right⟩ := counts_found cfg p fs hash result
    exact ⟨left.le, right.le⟩

def Calls (v : Result X) : Prop :=
    Sum.inr (.inl (v.reading.blocks cfg).1) ∈ (check cfg p).trace fs hash ∧
    Sum.inr (.inr (v.reading.blocks cfg).2) ∈ (check cfg p).trace fs hash ∧
    (∀ i : Fin 71, ∃ u : PrefixLaw.Y, (∀ j : Fin 71, j.val < i.val → u j = v.reading.fields j) ∧
      v.reading.fields i = (fs (cfg.header v.reading.packet i u)).1 i ∧
      Sum.inl (cfg.header v.reading.packet i u) ∈ (check cfg p).trace fs hash) ∧
    (∀ i : Stage, ∃ u : Coupling.Y, (∀ j : Stage, j.val < i.val → u j = v.reading.opening j) ∧
      v.reading.opening i = (fs (cfg.suffix v.reading.packet v.reading.fields i u)).2 i ∧
      Sum.inl (cfg.suffix v.reading.packet v.reading.fields i u) ∈ (check cfg p).trace fs hash)

theorem calls (found : (check cfg p).eval fs hash = some v) : Calls cfg p fs hash v := by
  unfold Calls
  have observed := (original cfg p fs hash found).2.1
  let x := v.reading.packet
  have listed (a : Point r) (mem : a ∈ (inspect cfg x).queries fs) :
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
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (cfg.header x)
      (fun i _ (v : Block) => v.1 i) (fun _ _ => 0) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind]
    exact List.mem_append_left _ mem
  · rw [observed]
    intro i
    let d := (first cfg x).run fs
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (cfg.suffix x d)
      (fun i _ (v : Block) => v.2 i) (fun _ => Classical.arbitrary _) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind, Adaptive.Run.queries_bind]
    exact List.mem_append_right _ (List.mem_append_left _ mem)

theorem trace_result (found : (check cfg p).eval fs hash = some v) :
    (∃ bytes, p.eval fs hash = bytes ∧ cfg.parse bytes = some v.reading.packet) ∧
    v.queried cfg hash ∧ Calls cfg p fs hash v := by
  obtain ⟨parsed, _, queried⟩ := original cfg p fs hash found
  exact ⟨⟨_, rfl, parsed⟩, queried, calls cfg p fs hash found⟩

#audit_axioms ProtogaLattice.Akita.W22.Short.trace_result
#audit_axioms ProtogaLattice.Akita.W22.Short.inspect_queries
#audit_axioms ProtogaLattice.Akita.W22.Short.trace_found
#audit_axioms ProtogaLattice.Akita.W22.Short.trace_none
#audit_axioms ProtogaLattice.Akita.W22.Short.counts_found
#audit_axioms ProtogaLattice.Akita.W22.Short.counts_bound
#audit_axioms ProtogaLattice.Akita.W22.Short.calls

end
end ProtogaLattice.Akita.W22.Short
