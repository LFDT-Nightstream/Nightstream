import W24MediumRoute
import W24CreateRawExperiment

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 360000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open NightstreamFPrime.Spec.Compression.Akita.Digest (Run)
open Factored.Small.Ideal
open Short (Point DigestValue encoding)
open Pieces.V2.Linked.Verifier (Oracle)
open NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle (addresses lookup mean_table)
open scoped BigOperators
open Starstream.Work.Bytes (play probability)
open W24 (SetupVector)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Producer (l : Ledger) (Seed : Type) :=
  Starstream.Work.Producer Seed (Point (Entry l)) Paired.Block ByteArray DigestValue ByteArray submittedQueries

variable {l : Ledger} {Seed : Type} (r : Registration l) (a : Producer l Seed) (s : SetupVector)

def adapt : Pieces.V2.Linked.Verifier.ByteProducer (Entry l) Seed where
  run setup seed := (a.run setup seed).follow (fun bs => .done (packet r bs))
  ledger := a.ledger
  worst := a.worst
  bound setup seed := total_return (packet r) (a.bound setup seed)

theorem original (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ((adapt r a).run s seed).eval fs hash = packet r ((a.run s seed).eval fs hash) ∧
    ((adapt r a).run s seed).trace fs hash = (a.run s seed).trace fs hash ∧
    (adapt r a).ledger s seed = a.ledger s seed := by
  simp only [adapt, Run.eval_follow, Run.trace_follow, Run.eval, Run.trace, List.append_nil, and_self]

theorem play_eq (seed : Seed) :
    play encoding (adapt r a) (Pieces.V2.Linked.Verifier.verify r.protocol) s seed =
      play encoding a (verify r) s seed := by
  simp only [play, adapt, follow_return, verify_packet]

theorem event_iff (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    Transaction.Linked.BadCreate (fun _ => l.tx) r.protocol ((play encoding a (verify r) s seed).eval fs hash) ↔
      Forgery r ((a.run s seed).eval fs hash) fs hash := by
  rw [← play_eq]
  refine (Transaction.Linked.event_iff (fun _ => l.tx) r.protocol (adapt r a) s seed fs hash).trans ?_
  rw [(original r a s seed fs hash).1, packet_iff]

theorem queries (seed : Seed) (fs : Oracle (Entry l)) (hash : ByteArray → DigestValue) :
    ((play encoding a (verify r) s seed).trace fs hash).length =
      ((a.run s seed).trace fs hash).length + if (checked l ((a.run s seed).eval fs hash)).isSome
        then 570 else 0 := by
  rw [← play_eq, Pieces.V2.Linked.Verifier.byte_count_exact, (original r a s seed fs hash).1,
    (original r a s seed fs hash).2.1]
  generalize (a.run s seed).eval fs hash = raw
  unfold packet
  cases hx : checked l raw with
  | none => rfl
  | some x =>
    have inputs := ((checked_iff l raw x).mp hx).2.1
    obtain ⟨body, parsed⟩ := (proofInputs_iff (r.statement x.entry)).mp inputs
    change Pieces.V2.Linked.compact (r.protocol.registry x.entry) x.bytes = some body at parsed
    have hit : (Pieces.V2.Linked.Verifier.parse r.protocol x).isSome = true := by
      rw [Pieces.V2.Linked.Verifier.parse, Option.isSome_map]
      exact Option.isSome_iff_exists.mpr ⟨_, parsed⟩
    dsimp only [Option.getD]
    rw [ite_eq_left hit]
    rfl

variable [Fintype Seed]

def falseAcceptance : ℝ :=
  probability encoding a (verify r) (Transaction.Linked.BadCreate (fun _ => l.tx) r.protocol) s

theorem probability_eq :
    falseAcceptance r a s =
      Transaction.Linked.falseAcceptance (fun _ => l.tx) r.protocol (adapt r a) s := by
  unfold falseAcceptance Transaction.Linked.falseAcceptance probability
  simp only [play_eq]

def forgeryProbability : ℝ :=
  𝔼 seed : Seed, 𝔼 fs : Oracle (Entry l),
    𝔼 table : ↥(addresses fs (play encoding a (verify r) s seed)) → DigestValue,
      let hash := lookup table
      if Forgery r ((a.run s seed).eval fs hash) fs hash then 1 else 0

theorem forgeryProbability_eq : forgeryProbability r a s = falseAcceptance r a s := by
  unfold forgeryProbability falseAcceptance probability
  refine Finset.expect_congr rfl fun seed _ => Finset.expect_congr rfl fun fs _ => ?_
  rw [mean_table fs _ _ _ (Finset.Subset.refl _)]
  refine Finset.expect_congr rfl fun table _ => ?_
  rw [event_iff]
  rfl

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.play_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.event_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.queries
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.probability_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.forgeryProbability_eq
