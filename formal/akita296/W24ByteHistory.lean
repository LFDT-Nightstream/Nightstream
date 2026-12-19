import W24ByteEncoding
import W24ByteProducer
import W24HistoryDigest
import W24HistoryProbability

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000

namespace ProtogaLattice.Akita.Fresh24.History

open NightstreamFPrime.Spec.Compression.Akita
open Factored.Small.Ideal
open Factored.Small.Ideal.Short (Point DigestValue byteHash encoding)
open Pieces.V2.Linked.Verifier (Oracle Experiment)
open Starstream.Work.Bytes (compile play probability)
open W24 (SetupVector)
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev ByteProducer (Id Seed : Type) (n : ℕ) :=
  Starstream.Work.Producer Seed (Point (SlotId Id n)) Paired.Block ByteArray DigestValue (Bundle Id n)

variable {Id Seed : Type} {n : ℕ} (cfg : Policy Id n) (a : ByteProducer Id Seed n) (s : SetupVector)

def verifyBundle (b : Bundle Id n) : Experiment (SlotId Id n) (Outcome cfg) :=
  check cfg (.done b)

theorem bundle_bound (b : Bundle Id n) :
    (verifyBundle cfg b).Bound (n * 568) (n * 2) := by
  have each : ∀ i, (tests cfg b i).Bound 568 2 := fun _ => verify_bound ..
  exact (Digest.Run.Bound.collect each).follow (r := 0) (s := 0) fun _ => .done _ _ _

variable (seed : Seed) (fs : Oracle (SlotId Id n)) (hash : ByteArray → DigestValue)

theorem byte_counts :
    let l := a.ledger s seed
    l.preparation + l.retainedInput + l.advice +
      ((play encoding a (verifyBundle cfg) s seed).trace fs hash).length + l.onlineOther <
        2 ^ 10 + n * 568 + n * 2 :=
  Starstream.Work.Bytes.total encoding a (verifyBundle cfg) s seed fs hash (bundle_bound cfg)

theorem byte_eval :
    let b := (a.run s seed).eval fs hash
    (play encoding a (verifyBundle cfg) s seed).eval fs hash =
      ⟨b, fun i => (tests cfg b i).eval fs (byteHash hash)⟩ := by
  rw [Starstream.Work.Bytes.returned, verifyBundle, checked]
  rfl

private theorem length_flatten {V : Type} (xs : Fin n → List V)
    (each : ∀ i, (xs i).length = 570) :
    (List.ofFn xs).flatten.length = n * 570 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.ofFn_succ, List.flatten_cons, List.length_append, each,
      ih (fun i => xs i.succ) (fun i => each i.succ)]
    omega

theorem byte_count_exact
    (accepted : ((play encoding a (verifyBundle cfg) s seed).eval fs hash).Accepted) :
    ((play encoding a (verifyBundle cfg) s seed).trace fs hash).length =
      ((a.run s seed).trace fs hash).length + n * 570 := by
  rw [byte_eval] at accepted
  let b := (a.run s seed).eval fs hash
  change ∀ i, ∃ v, (tests cfg b i).eval fs (byteHash hash) = some v ∧ v.Accepted at accepted
  rw [Starstream.Work.Bytes.queries, List.length_append, List.length_map]
  change _ + (((Digest.Run.collect (tests cfg b)).follow
    (fun out => .done (⟨b, out⟩ : Outcome cfg))).trace fs (byteHash hash)).length = _
  rw [Digest.Run.trace_follow, Digest.Run.trace_collect, Digest.Run.trace, List.append_nil]
  apply congrArg (_ + ·)
  apply length_flatten
  intro i
  obtain ⟨v, h, _⟩ := accepted i
  unfold tests at h ⊢
  rw [trace_found cfg.config _ _ _ h, List.length_append, List.length_map, inspect_queries]
  rfl

theorem byte_accept_iff :
    ((play encoding a (verifyBundle cfg) s seed).eval fs hash).Accepted ↔
      ∀ i, ReadsBytes cfg.config (((a.run s seed).eval fs hash).piece i) fs hash := by
  rw [byte_eval]
  exact forall_congr' fun i =>
    verify_bytes_iff cfg.config (((a.run s seed).eval fs hash).piece i) fs hash

theorem byte_bad_iff :
    Bad cfg ((play encoding a (verifyBundle cfg) s seed).eval fs hash) ↔
      let b := (a.run s seed).eval fs hash
      (∀ i, ReadsBytes cfg.config (b.piece i) fs hash) ∧ ¬ Valid cfg b.entry := by
  unfold Bad
  rw [byte_accept_iff, byte_eval]

variable [Finite Id] [Fintype Seed]

def byteFalseAcceptance : ℝ :=
  probability encoding a (verifyBundle cfg) (Bad cfg) s

theorem byte_eq :
    byteFalseAcceptance cfg a s = falseAcceptance cfg (compile encoding a) s :=
  Starstream.Work.Bytes.probability_eq encoding a (verifyBundle cfg) (Bad cfg) s


#audit_axioms ProtogaLattice.Akita.Fresh24.History.bundle_bound
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_count_exact
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_counts
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_eval
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_accept_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_bad_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.History.byte_eq
end
end ProtogaLattice.Akita.Fresh24.History
