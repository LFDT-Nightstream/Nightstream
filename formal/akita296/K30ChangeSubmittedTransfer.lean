import K30ChangeSubmittedChecks
import K30ChangeSerializedAccepted

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Live.Serialized

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Fresh24.Factored.Small.Ideal
open Wire
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) (a : Seed) (s : Supply)
local notation "D" => b.programs.deploy a
local notation "cfg" => config b a s
local notation "pkt" => packet (D) (reader b) s

abbrev Script := Compact.Experiment (D) (Body b) Compact.TypedReply Submission
abbrev Oracle := Compact.Oracle (D) (Body b)
abbrev Table := Key (D) (Body b) → Compact.TypedReply

variable (p : Script b a) (hash : Compact.Hash) (table : Table b a) (aux : Oracle b a)

noncomputable def run := Compact.check cfg p
noncomputable def simulate := Compact.simulated cfg p hash table aux
noncomputable def result := (run b a s p).eval (simulate b a s p hash table aux) hash

noncomputable def compile : Prover (D) Lane.Change.Ends (Body b) :=
  Compact.compile Compact.projection aux hash (run b a s p) (output b a s)

private theorem increase {I V X : Type} {prog : OracleComp I V X} {n m : ℕ}
    (limit : prog.QueryBound n) (le : n ≤ m) : prog.QueryBound m := by
  induction limit generalizing m with
  | done => exact .done _ _
  | query key next q _ ih =>
    cases m with
    | zero => omega
    | succ m => exact .query key _ m fun v => ih v (Nat.le_of_succ_le_succ le)

theorem limit (budget : p.Bound (2^20) (2^20)) :
    (compile b a s p hash aux).QueryBound queries :=
  increase (n := 2^20 + 735) (Compact.compile_bound Compact.projection aux hash (run b a s p) (output b a s)
    (Compact.check_bound cfg budget)) (by decide)

theorem run_eq (t : Coins (D) (Body b)) :
    original (D) (compile b a s p hash aux) t =
      output b a s (result b a s p hash t.1 aux) :=
  Compact.compile_run Compact.projection aux hash (run b a s p) (output b a s) t.1

theorem accepted_iff (w : ℕ → Word (D) (Body b)) :
    (pkt).Accepted s w table ↔ (pkt).Accept s (Pages.frame w table) := by
  change (pkt).Accept s ((NightstreamFPrime.Spec.Compression.Akita.Extract.transcript
    maxStages ((pkt).Accept s)).path w table maxStages) ↔ _
  rw [Pages.path_frame]

theorem transcript {v : Compact.Reading Parsed}
    (found : result b a s p hash table aux = some v)
    (clean : Compact.Clean (run b a s p) (simulate b a s p hash table aux) hash)
    (ok : Verifies b a s v) :
    let proof := v.packet.submission b a s v.answers
    b.registration.guard a proof.state ∧
    (∀ c, (proof.state.steps c).toNat = (D).steps c) ∧
    (∀ c, (proof.state.names c).stateLink) ∧
    (pkt).Accepted s (stream (D) proof) table := by
  let point := Pages.frame (v.packet.page b a s v.answers) table
  have recorded : ∀ k < 735, point.reply k = some (extend v.answers k) := by
    intro k hk
    rw [extend_val _ _ hk]
    exact Compact.recorded cfg p hash table aux (causal b a s) found clean (matched b a s ok) k hk
  have released : ∀ k ≤ 735, point.wire k =
      v.packet.pages b a s (extend v.answers) (v.packet.lastT s v.answers)
        (v.packet.lastE v.answers) v.packet.response k := by
    intro k hk
    exact (Pages.wire _ _ (show k ≤ maxStages by unfold maxStages; omega)).trans
      (v.packet.page_eq b a s v.answers k hk)
  have parsed := (Compact.original_read cfg p (simulate b a s p hash table aux) hash found).1
  obtain ⟨guard, steps, links, ran, key, seen⟩ :=
    v.packet.accepted b a s _ _ _ _ point recorded released parsed ok.1
  exact ⟨guard, steps, links, (accepted_iff b a s table _).mpr
    ⟨v.packet.accepted_opening b a s v.answers point seen ok.2.2.2.2.2, ran, key⟩⟩

theorem accepted (t : Coins (D) (Body b))
    (clean : Compact.Clean (run b a s p) (simulate b a s p hash t.1 aux) hash)
    (ok : verify b a s (result b a s p hash t.1 aux)) :
    Accepted (D) (reader b) (b.registration.guard a) s (compile b a s p hash aux) t := by
  unfold Accepted
  rw [run_eq]
  cases found : result b a s p hash t.1 aux with
  | none => rw [found] at ok; contradiction
  | some v =>
    rw [found] at ok
    exact transcript b a s p hash t.1 aux found clean ok

end
end ProtogaLattice.Akita.K30.Change.Live.Serialized

#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.limit
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.run_eq
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.accepted_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.transcript
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.accepted
