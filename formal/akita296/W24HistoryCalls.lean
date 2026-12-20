import W24HistoryReader
import W24ReplayPass

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open W24Link
open W24Link.Work.Law (Stage stage)
open ProtogaLattice.Exec
open Starstream (Registration)
open Factored.Small (Submission widths tails)
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Job Point masked Input DigestValue Hash positions resolve back resolves
  select select_fibres Clean)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Factored.Small.read masked resolve Bytes.array

noncomputable section

variable {Id A : Type} [Registration A]

theorem original_packet (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id) (hash : Hash)
    {v : Result cfg} (found : (verify cfg p).eval fs hash = some v) :
    v.reading.packet.entry = p.entry ∧
    v.reading.packet.raw = p.bytes ∧
    v.reading = (inspect v.reading.packet).run fs ∧ v.queried hash := by
  rw [verify, parse] at found
  cases parsed : Factored.Small.read .compact (cfg.rows p.entry) p.bytes with
  | none => simp only [parsed, Option.map_none, Digest.Run.eval] at found; contradiction
  | some a =>
    simp only [parsed, Option.map_some, Digest.Run.eval_follow, Adaptive.Run.eval_challenges,
      ask, Digest.Run.eval, Option.some.injEq] at found
    subst v
    simp only [inspected, Result.queried, Reading.blocks, and_self]

theorem inspect_queries {cfg : Config Id A} (x : Packet cfg) (fs : Oracle Id) :
    ((inspect x).queries fs).length = 568 := by
  simp only [inspect, Adaptive.Run.queries_bind, List.length_append, first, second,
    Adaptive.Run.gather_queries, Adaptive.Run.queries, List.length_nil]

variable (cfg : Config Id A) (p : Raw.Packet Id) (fs : Oracle Id) (hash : Hash)
  {v : Result cfg}

theorem trace_found (found : (verify cfg p).eval fs hash = some v) :
    (verify cfg p).trace fs hash = ((inspect v.reading.packet).queries fs).map Sum.inl ++
      [.inr (.inl v.reading.blocks.1), .inr (.inr v.reading.blocks.2)] := by
  rw [verify] at found
  rw [verify]
  cases parsed : parse cfg p with
  | none => simp only [parsed, Digest.Run.eval] at found; contradiction
  | some x =>
    simp only [parsed, Digest.Run.eval_follow, Adaptive.Run.eval_challenges, ask,
      Digest.Run.eval, Option.some.injEq] at found
    subst v
    simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges,
      Adaptive.Run.eval_challenges, ask, Digest.Run.trace, inspected]

theorem calls (found : (verify cfg p).eval fs hash = some v) :
    Sum.inr (.inl v.reading.blocks.1) ∈ (verify cfg p).trace fs hash ∧
    Sum.inr (.inr v.reading.blocks.2) ∈ (verify cfg p).trace fs hash ∧
    (∀ i : Fin 75, ∃ u : PrefixLaw.Y, (∀ j : Fin 75, j.val < i.val → u j = v.reading.fields j) ∧
      v.reading.fields i = PrefixLaw.read i (fs (header v.reading.packet i u)).1 ∧
      Sum.inl (header v.reading.packet i u) ∈ (verify cfg p).trace fs hash) ∧
    (∀ i : Stage, ∃ u : Coupling.Y, (∀ j : Stage, j.val < i.val → u j = v.reading.opening j) ∧
      v.reading.opening i = (fs (suffix v.reading.packet v.reading.draws i u)).2 i ∧
      Sum.inl (suffix v.reading.packet v.reading.draws i u) ∈ (verify cfg p).trace fs hash) := by
  have observed := (original_packet cfg p fs hash found).2.2.1
  let x := v.reading.packet
  have listed (a : Point Id) (mem : a ∈ (inspect x).queries fs) :
      Sum.inl a ∈ (verify cfg p).trace fs hash := by
    rw [trace_found cfg p fs hash found]
    exact List.mem_append_left _ (List.mem_map_of_mem mem)
  rw [inspected] at observed
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [trace_found cfg p fs hash found]
    exact List.mem_append_right _ List.mem_cons_self
  · rw [trace_found cfg p fs hash found]
    exact List.mem_append_right _ (List.mem_cons_of_mem _ List.mem_cons_self)
  · rw [observed]
    intro i
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (header x)
      (fun i _ (v : Paired.Block) => PrefixLaw.read i v.1) (fun _ _ => (0, 0)) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind]
    exact List.mem_append_left _ mem
  · rw [observed]
    intro i
    let d := PrefixLaw.decode ((first x).run fs)
    obtain ⟨u, same, value, mem⟩ := Adaptive.Run.gather_asked (suffix x d)
      (fun i _ (v : Paired.Block) => v.2 i) (fun _ => Classical.arbitrary _) fs i
    refine ⟨u, same, value, listed _ ?_⟩
    rw [inspect, Adaptive.Run.queries_bind, Adaptive.Run.queries_bind]
    exact List.mem_append_right _ (List.mem_append_left _ mem)

#audit_axioms ProtogaLattice.Akita.Fresh24.History.original_packet
#audit_axioms ProtogaLattice.Akita.Fresh24.History.inspect_queries
#audit_axioms ProtogaLattice.Akita.Fresh24.History.trace_found
#audit_axioms ProtogaLattice.Akita.Fresh24.History.calls
end
end ProtogaLattice.Akita.Fresh24.History
