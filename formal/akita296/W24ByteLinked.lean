import W24ByteProducer
import W24ByteEncoding
import W24LinkedSecurity
import W24LinkedDigest
import W24LinkedCalls
import W24HistoryKernel

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Factored.Small.Ideal
open Starstream.Work.Bytes (play compile)
open Starstream.AtSetup (kernelSuccess matrix_eq_kernel game)
open W24 (SetupVector Index)
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] compact Bytes.array

noncomputable section

abbrev ByteProducer (Id Seed : Type) :=
  Starstream.Work.Producer Seed (Short.Point Id) Paired.Block ByteArray Short.DigestValue (Raw.Packet Id) submittedQueries

variable {Id Seed : Type} (cfg : Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector)

section

variable (seed : Seed) (fs : Oracle Id) (hash : ByteArray → Short.DigestValue)

theorem byte_counts :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((play Short.encoding a (verify cfg) s seed).trace fs hash).length +
        l.onlineOther < 2 ^ 16 + 568 + 2 :=
  Starstream.Work.Bytes.total Short.encoding a (verify cfg) s seed fs hash (verify_bound cfg)

theorem byte_count_exact :
    ((play Short.encoding a (verify cfg) s seed).trace fs hash).length =
      ((a.run s seed).trace fs hash).length +
        (if (parse cfg ((a.run s seed).eval fs hash)).isSome then 568 + 2 else 0) := by
  rw [Starstream.Work.Bytes.queries, List.length_append, List.length_map, verify]
  cases parse cfg ((a.run s seed).eval fs hash) with
  | none => rfl
  | some x =>
    simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges, List.length_append,
      List.length_map, inspect_queries, ask, Digest.Run.trace]
    rfl

def ReadsBytes (p : Raw.Packet Id) (fs : Oracle Id) (hash : ByteArray → Short.DigestValue) : Prop :=
  ∃ body, compact (cfg.registry p.entry) p.bytes = some body ∧
    let x : Packet cfg := ⟨p.entry, p.bytes, body⟩
    let d := Law.decode ((first x).run fs)
    let y := (second x d).run fs
    body.Checked (cfg.registry p.entry) d ∧
      verifyProof ((x.job d).publicFor (fun b => Bytes.array (hash b)) y) (x.job d).proof =
        .verdict .accept

theorem byte_accept_iff :
    (∃ v, (play Short.encoding a (verify cfg) s seed).eval fs hash = some v ∧ v.Accepted) ↔
      ReadsBytes cfg ((a.run s seed).eval fs hash) fs hash := by
  rw [Starstream.Work.Bytes.returned]
  generalize (a.run s seed).eval fs hash = p
  unfold ReadsBytes verify parse
  cases parsed : compact (cfg.registry p.entry) p.bytes with
  | none => simp [Digest.Run.eval]
  | some body =>
    let x : Packet cfg := ⟨p.entry, p.bytes, body⟩
    let d := Law.decode ((first x).run fs)
    let r : Reading cfg := ⟨x, (first x).run fs, (second x d).run fs⟩
    let v : Result cfg := ⟨r, Short.byteHash hash (.inl r.blocks.1), Short.byteHash hash (.inr r.blocks.2)⟩
    have queried : v.queried (Short.byteHash hash) := ⟨rfl, rfl⟩
    change (∃ w, ((inspect x).challenges.follow ask).eval fs (Short.byteHash hash) = some w ∧
      w.Accepted) ↔ _
    rw [Digest.Run.eval_follow, Adaptive.Run.eval_challenges, inspected]
    change (∃ w, some v = some w ∧ w.Accepted) ↔ _
    simp only [Option.some.injEq, exists_eq_left']
    unfold Result.Accepted
    have terminal := v.verify_bytes_iff hash queried
    dsimp only at terminal ⊢
    rw [terminal]
    exact and_iff_right_of_imp (fun _ => parsed)

theorem byte_original {v : Result cfg}
    (found : (play Short.encoding a (verify cfg) s seed).eval fs hash = some v) :
    let p := (a.run s seed).eval fs hash
    v.reading.packet.entry = p.entry ∧ v.reading.packet.raw = p.bytes ∧
      v.reading = (inspect v.reading.packet).run fs ∧ v.queried (Short.byteHash hash) := by
  rw [Starstream.Work.Bytes.returned] at found
  exact original_packet cfg (.done ((a.run s seed).eval fs hash)) fs (Short.byteHash hash) found

theorem byte_bad_iff :
    Bad cfg ((play Short.encoding a (verify cfg) s seed).eval fs hash) ↔
      let p := (a.run s seed).eval fs hash
      ReadsBytes cfg p fs hash ∧ ¬ Starstream.TrueStatement (cfg.registry p.entry) := by
  dsimp only
  rw [← byte_accept_iff]
  constructor
  · rintro ⟨v, found, accepted, wrong⟩
    rw [← (byte_original cfg a s seed fs hash found).1]
    exact ⟨⟨v, found, accepted⟩, wrong⟩
  · rintro ⟨⟨v, found, accepted⟩, wrong⟩
    refine ⟨v, found, accepted, ?_⟩
    rw [(byte_original cfg a s seed fs hash found).1]
    exact wrong

end

variable [Finite Id] [Fintype Seed]

def byteFalseAcceptance : ℝ :=
  Starstream.Work.Bytes.probability Short.encoding a (verify cfg) (Bad cfg) s

theorem byte_eq :
    byteFalseAcceptance cfg a s = falseAcceptance cfg (compile Short.encoding a) s :=
  Starstream.Work.Bytes.probability_eq Short.encoding a (verify cfg) (Bad cfg) s

variable [Nonempty Id] [Nonempty Seed] (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

abbrev byteReduction := reduction cfg (compile Short.encoding a)

theorem byte_ten (pin : Factored.Small.Sealed.Pinned s)
    (msis : ∀ i : Index, kernelSuccess cfg.registry (byteReduction cfg a)
      (extended stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : game cfg.registry (byteReduction cfg a) (extended stream) s
      (Pieces.V2.lane cfg.registry) ≤ 1 / 2 ^ 13)
    (state : game cfg.registry (byteReduction cfg a) (extended stream) s
      (Pieces.V2.state cfg.registry) ≤ 1 / 2 ^ 13)
    (chain : game cfg.registry (byteReduction cfg a) (extended stream) s
      (Pieces.V2.chain cfg.registry) ≤ 1 / 2 ^ 13)
    (eta : game cfg.registry (byteReduction cfg a) (extended stream) s
      (Pieces.V2.eta cfg.registry) ≤ 1 / 2 ^ 13) :
    byteFalseAcceptance cfg a s ≤ missedRecovery cfg (compile Short.encoding a) s ∧
    missedRecovery cfg (compile Short.encoding a) s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    byteFalseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry (byteReduction cfg a) (extended stream) s coins).cost ≤
      extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry (byteReduction cfg a) (extended stream) fees i
      matrix coins).cost ≤ fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  rw [byte_eq]
  exact work_factor pin cfg (compile Short.encoding a) stream fees
    (fun i => (matrix_eq_kernel cfg.registry (byteReduction cfg a) (extended stream) fees s i).le.trans
      (msis i)) lane state chain eta

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_accept_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_original
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.Verifier.byte_ten
