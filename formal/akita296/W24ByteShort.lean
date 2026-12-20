import W24ByteProducer
import W24ByteEncoding
import W24ShortSecurity
import W24ShortCalls
import W24HistoryKernel

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24 (SetupVector Index)
open Starstream.AtSetup (kernelSuccess matrix_eq_kernel game)
open Starstream.Work.Bytes (compile play)
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] compact Bytes.array

noncomputable section

abbrev ByteProducer (Id Seed : Type) :=
  Starstream.Work.Producer Seed (Point Id) Padded.Block ByteArray DigestValue (Raw.Packet Id) submittedQueries

variable {Id Seed : Type} (cfg : Protocol Id) (a : ByteProducer Id Seed) (s : SetupVector)

theorem byte_counts (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((play encoding a (verify cfg) s seed).trace fs hash).length + l.onlineOther < 66106 :=
  Starstream.Work.Bytes.total encoding a (verify cfg) s seed fs hash (verify_bound cfg)

theorem byte_count_exact (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    ((play encoding a (verify cfg) s seed).trace fs hash).length =
      ((a.run s seed).trace fs hash).length +
        (if (parse cfg ((a.run s seed).eval fs hash)).isSome then 568 + 2 else 0) := by
  rw [Starstream.Work.Bytes.queries, List.length_append, List.length_map, verify]
  cases parse cfg ((a.run s seed).eval fs hash) with
  | none => rfl
  | some x =>
    simp only [Digest.Run.trace_follow, Adaptive.Run.trace_challenges, List.length_append,
      List.length_map, inspect_queries, ask, Digest.Run.trace]
    rfl

def ReadsBytes (p : Raw.Packet Id) (fs : Oracle Id) (hash : ByteArray → DigestValue) : Prop :=
  ∃ body, compact (cfg.registry p.entry) p.bytes = some body ∧
    let x : Raw.Input cfg := ⟨p.entry, p.bytes, body⟩
    let d := W24Link.PrefixLaw.decode ((first x).run fs)
    let y := (second x d).run fs
    body.Checked (cfg.registry p.entry).rows d ∧
      verifyProof ((x.publicFor d y).withDigest (fun u => Bytes.array (hash u))) x.proof =
        .verdict .accept

theorem verify_byte_iff (p : Raw.Packet Id) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    (∃ v, (verify cfg p).eval fs (byteHash hash) = some v ∧ v.Accepted) ↔
      ReadsBytes cfg p fs hash := by
  unfold ReadsBytes verify parse
  cases parsed : compact (cfg.registry p.entry) p.bytes with
  | none => simp [Digest.Run.eval]
  | some body =>
    let x : Raw.Input cfg := ⟨p.entry, p.bytes, body⟩
    let d := W24Link.PrefixLaw.decode ((first x).run fs)
    let r : Reading cfg := ⟨x, (first x).run fs, (second x d).run fs⟩
    let v : Result cfg := ⟨r, byteHash hash (.inl r.blocks.1), byteHash hash (.inr r.blocks.2)⟩
    have queried : v.queried (byteHash hash) := ⟨rfl, rfl⟩
    change (∃ w, ((inspect x).challenges.follow ask).eval fs (byteHash hash) = some w ∧
      w.Accepted) ↔ _
    rw [Digest.Run.eval_follow, Adaptive.Run.eval_challenges, inspected]
    change (∃ w, some v = some w ∧ w.Accepted) ↔ _
    simp only [Option.some.injEq, exists_eq_left']
    unfold Result.Accepted
    have terminal := verify_bytes_iff v hash queried
    dsimp only at terminal ⊢
    rw [terminal]
    exact and_iff_right_of_imp (fun _ => parsed)

theorem byte_accept_iff (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    (∃ v, (play encoding a (verify cfg) s seed).eval fs hash = some v ∧ v.Accepted) ↔
      ReadsBytes cfg ((a.run s seed).eval fs hash) fs hash := by
  rw [Starstream.Work.Bytes.returned]
  exact verify_byte_iff cfg _ fs hash

theorem byte_bad_iff (seed : Seed) (fs : Oracle Id) (hash : ByteArray → DigestValue) :
    let p := (a.run s seed).eval fs hash
    Bad ((play encoding a (verify cfg) s seed).eval fs hash) ↔
      ReadsBytes cfg p fs hash ∧ ¬ Compact.InvocationHistory (cfg.registry p.entry).registered := by
  intro p
  rw [← byte_accept_iff cfg a s seed fs hash, Starstream.Work.Bytes.returned]
  have entry (v : Result cfg) (found : (verify cfg p).eval fs (hash ∘ encoding.pack) = some v) :
      v.packet.entry = p.entry :=
    (original cfg (.done p) fs (byteHash hash) found).1
  constructor
  · rintro ⟨v, found, accepted, wrong⟩
    exact ⟨⟨v, found, accepted⟩, (entry v found) ▸ wrong⟩
  · rintro ⟨⟨v, found, accepted⟩, wrong⟩
    exact ⟨v, found, accepted, (entry v found).symm ▸ wrong⟩

variable [Finite Id] [Fintype Seed]

def byteFalseAcceptance : ℝ :=
  Starstream.Work.Bytes.probability encoding a (verify cfg) Bad s

theorem byte_eq : byteFalseAcceptance cfg a s = falseAcceptance cfg (compile encoding a) s :=
  Starstream.Work.Bytes.probability_eq encoding a (verify cfg) Bad s

variable [Nonempty Id] [Nonempty Seed] (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem byte_ten (pin : Sealed.Pinned s)
    (msis : ∀ i : Index, kernelSuccess cfg.registry (reduction cfg (compile encoding a))
      (extended stream) fees s i ≤ 1 / 2 ^ 18)
    (lane : game cfg.registry (reduction cfg (compile encoding a)) (extended stream) s
      (Compact.lane cfg.registry) ≤ 1 / 2 ^ 13)
    (state : game cfg.registry (reduction cfg (compile encoding a)) (extended stream) s
      (Compact.state cfg.registry) ≤ 1 / 2 ^ 13)
    (chain : game cfg.registry (reduction cfg (compile encoding a)) (extended stream) s
      (Compact.chain cfg.registry) ≤ 1 / 2 ^ 13)
    (eta : game cfg.registry (reduction cfg (compile encoding a)) (extended stream) s
      (Compact.eta cfg.registry) ≤ 1 / 2 ^ 13) :
    byteFalseAcceptance cfg a s ≤ missedRecovery cfg (compile encoding a) s ∧
    missedRecovery cfg (compile encoding a) s ≤ 1 / 2 ^ 200 + 189 / 2 ^ 18 ∧
    byteFalseAcceptance cfg a s < 1 / 2 ^ 10 ∧
    (∀ coins, (Starstream.reporter cfg.registry (reduction cfg (compile encoding a))
      (extended stream) s coins).cost ≤ extendedTime stream) ∧
    ∀ i matrix coins, (Starstream.solver cfg.registry (reduction cfg (compile encoding a))
      (extended stream) fees i matrix coins).cost ≤
        fees.embed i + 1 + (fees.report i + 1 + extendedTime stream) := by
  rw [byte_eq]
  refine work_factor pin cfg (compile encoding a) stream fees ?_ lane state chain eta
  intro i
  rw [matrix_eq_kernel]
  exact msis i

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.verify_byte_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_accept_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short.byte_ten

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Short
