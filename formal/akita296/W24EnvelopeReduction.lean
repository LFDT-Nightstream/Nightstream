import W24Envelope
import W24OracleExtension

/-! Akita Definitions 10.15–10.16 and Theorem 10.45. The prover outputs
an identifier and bytes. Reconstruction is charged to the reduction. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open NightstreamFPrime.Spec.Compression.Akita.Extract (Decommits)
open NightstreamFPrime.Spec.Compression.Akita.Replay.Keccak (sha3_256)
open ProtogaLattice.Exec
open Starstream (Oracle Randomness)
open W24 (SetupVector)
open W24Terminal (Pair)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC
attribute [local irreducible] Packet.parse compact Pair.log Packet.verify Input.collect

noncomputable section

structure Producer (Id Seed : Type) where
  run : SetupVector → Seed → Adaptive.Run (Ideal.Key Id) Values (Packet Id)
  ledger : SetupVector → Seed → Starstream.Work.Ledger
  worst : ∀ s seed, (ledger s seed).W < 2 ^ 10
  bound : ∀ s seed, (run s seed).Bound (ledger s seed).onlineQueries

variable {Id Seed : Type} (cfg : Protocol Id) (a : Producer Id Seed) (s : SetupVector)

def attach : Metered Id Seed 568 where
  run setup seed := (a.run setup seed).bind (Packet.verify cfg)
  ledger := a.ledger
  worst := a.worst
  bound setup seed := (a.bound setup seed).bind (Packet.budget cfg)

theorem query_cost (seed : Seed) (fs : Source Id) :
    let prover := a.run s seed
    (((attach cfg a).run s seed).queries fs).length =
      (prover.queries fs).length + if ((prover.run fs).parse cfg).isSome then 568 else 0 := by
  dsimp only [attach]
  rw [Adaptive.Run.queries_bind, List.length_append, Packet.query_count]

def Wrong (p : Packet Id) (fs : Source Id) : Prop :=
  p.Valid cfg fs ∧ ¬ Compact.InvocationHistory (cfg.registry p.entry).registered

def original (sample : Randomness Id (Seed × Source Id)) : Packet Id :=
  (a.run s sample.1.1).run (feed sample.1.2 sample.2.1)

def Opened (x : Input cfg) (ω : root.Weak) : Prop :=
  Decommits (W24.rootKey s) (fun _ => 31) (fun _ => True) x.body.payload (some ω) ∧
  Compact.ClearedRows (cfg.registry x.entry).registered (Starstream.source ω) ∧
  Compact.Invocations (cfg.registry x.entry).registered (Starstream.source ω)

def Recovered (sample : Randomness Id (Seed × Source Id)) (x : Input cfg) : Prop :=
  ∃ ω, Starstream.recover cfg.registry s (program (compiled (attach cfg a)) s sample.1) sample.2 = some ω ∧
    Opened cfg s x ω

def Miss (sample : Randomness Id (Seed × Source Id)) : Prop :=
  let p := original a s sample
  ∃ (x : Input cfg) (pair : Pair), p.parse cfg = some (x, pair) ∧
    x.Verified (pair.log sha3_256) (feed sample.1.2 sample.2.1) ∧ ¬ Recovered cfg a s sample x

variable (sample : Randomness Id (Seed × Source Id))

theorem false_misses (bad : Wrong cfg (original a s sample) (feed sample.1.2 sample.2.1)) :
    Miss cfg a s sample := by
  obtain ⟨⟨x, pair, parsed, ok⟩, wrong⟩ := bad
  refine ⟨x, pair, parsed, ok, ?_⟩
  rintro ⟨ω, _, _, cleared, runs⟩
  have eq := (Packet.parse_sound cfg _ parsed).1
  apply wrong
  rw [← eq]
  exact ⟨Starstream.source ω, cleared, runs⟩

theorem issued :
    (compiled (attach cfg a) s sample.1).run sample.2.1 =
      ((original a s sample).verify cfg).run (feed sample.1.2 sample.2.1) := by
  refine (Ideal.trace (attach cfg a) s sample.1.1 sample.1.2 sample.2.1).1.trans ?_
  exact Adaptive.Run.run_bind _ _ _

theorem recovery {x : Input cfg} {pair : Pair}
    (parsed : (original a s sample).parse cfg = some (x, pair))
    (ok : x.Verified (pair.log sha3_256) (feed sample.1.2 sample.2.1))
    (found : Sealed.Extracted cfg.registry (compiled (attach cfg a)) s sample.1 sample.2) :
    Recovered cfg a s sample x := by
  let fs := feed sample.1.2 sample.2.1
  let y := x.answers (pair.log sha3_256) fs
  let sub := x.restored (x.draws fs) y
  have eq : (compiled (attach cfg a) s sample.1).run sample.2.1 = sub := by
    have obs : (original a s sample).verify cfg = x.collect (pair.log sha3_256) := by
      unfold Packet.verify
      rw [parsed]
    rw [issued, obs]
    exact x.collected _ _
  have checked := x.checked fs y ok.1 ok.2.1
  have linked := prefix_checks cfg.registry sub sample.1.2 sample.2.1 _ _ checked
  unfold Sealed.Extracted at found
  rw [eq] at found
  dsimp only at found
  rw [path_frame] at found
  exact found x.body (x.draws fs) linked

theorem miss_ideal (pin : Sealed.Pinned s) (bad : Miss cfg a s sample) :
    Ideal.Miss cfg (attach cfg a) s sample := by
  obtain ⟨x, pair, parsed, ok, lost⟩ := bad
  refine ⟨?_, fun found => lost (recovery cfg a s sample parsed ok found)⟩
  rw [issued]
  exact (Packet.accepted cfg _ pin ⟨x, pair, parsed, ok⟩).1

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.attach
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.query_cost
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.false_misses
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.issued
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.recovery
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.miss_ideal
end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
